#!/usr/bin/env python3
"""Play a piano score, MusicXML (.musicxml, .xml, .mxl) or quantized MIDI, the way the expression model hears it.

Usage: humanize-piano.py <waves.pt> <notes.pt> <score> <out.mid> [--bpm N] [--take N] [--loudness V]
                         [--rubato R] [--dynamics D] [--detail T] [--imagined N] [--pedal P] [--gravity G]
                         [--section BAR=BPM ...] [--breath breath.npz] [--composer NAME]
                         [--dynamic BAR=LEVEL ...] [--melody BAR-BAR=long|left|right ...]
--bpm counts quarters; without it the tempo written in the score is used. The words of the score
(ritardando, a tempo, appassionato...) and its pedal marks are followed: score_words.py. Every --take is a different interpretation.
--rubato and --dynamics scale the phrase waves, --detail what happens note by note; 1 is as learnt, 0 is none.
--imagined performances are averaged into the phrase waves, so they breathe where most of them would;
with 1 the waves are freer and less certain.
--gravity bends the time of the melody as a ball moves: falling they gather speed and settle on the last
note, rising they set off with impulse and tire; pianists do it clearly in fast runs, faintly elsewhere.
--section sets another tempo from a bar on, over the numbers of the file, as pianists do where nothing is written.
The foot follows harmony and phrases, and the composer first: pedalling.py. --dynamic writes a level (pp ... ff) the file lacks, until the next one; 28.5 is the middle of bar 28.
--melody says who sings from one bar to another (included), where it cannot be told from the notes.
--pedal above 1 pedals more,
below 1 less.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pretty_midi
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from arpeggio import open_chords, read_signs
from breath_model import USUAL_RUBATO, breathe, rubato_of
from foot_model import wish_for_pedal
from forest import read as read_forest
from pedalling import foot
from phrase_waves import beat_tokens, smooth, waves_at_notes
from piano_model import improvise, load
from piano_score import SCORE_FIELDS, chord_index, features, is_midi, load_score
from repetition import tell_apart
from voicing_model import bring_out, sing
from score_words import follow_words, melody_span, pedal_marks, quarters_per_beat, read_words, set_tempos, slur_spans, write_dynamics

GRACE_SECONDS = 0.07
SLURRED = -0.5  # log2 of played against written length inside a slur, in ASAP
QUIET = 18  # velocity under the mean from which softness is halved: only 5% of pianists' notes lie 24 below
MOST_STRETCH = 1.5  # how far the average of several takes is widened back
TOGETHER = 0.025  # seconds between the hands' notes up to which a chord still sounds as one
GRID_BEATS, CONTOUR_BEATS = 0.125, 0.5
SLOPE_SEMITONES, SLOPE_CHORDS = 5, 5  # least height and chords of a fall or a climb
FALL = (0.05, 0.0, -0.03, -0.055, -0.075, -0.07, 0.08)  # log2 of note length along a fall; its form is that of ASAP pianists in fast runs, doubled
CLIMB = (0.02, -0.06, -0.06, -0.04, 0.0, 0.05, 0.10)


def composer_of(path):
    """Named in the file, or in its folders."""
    named = re.search(r'<creator type="composer">([^<]*)', Path(path).read_text(errors="ignore")) if Path(path).suffix != ".mxl" else None
    return f"{named.group(1) if named else ''} {Path(path).resolve()}"


def chord_mean(table, values):
    _, chord = chord_index(table[:, 0])
    return np.bincount(chord, values) / np.bincount(chord)


def strike_together(table, takes):
    """When each note of a chord falls against the others, in TARGETS units: uneven as fingers are, never an arpeggio nobody wrote.

    A few takes that open a chord would drag the average, so most of them must agree; what is widened back stops at TOGETHER."""
    middle = np.median(takes, 0)
    middle = middle - chord_mean(table, middle)[chord_index(table[:, 0])[1]]
    _, chord = chord_index(table[:, 0])
    low, high = np.zeros(chord.max() + 1), np.zeros(chord.max() + 1)
    np.minimum.at(low, chord, middle), np.maximum.at(high, chord, middle)
    stretch = min(takes.std(1).mean() / max(middle.std(), 1e-6), MOST_STRETCH)
    return middle * np.clip(TOGETHER / 0.02 / np.maximum(high - low, 1e-3), 1, max(stretch, 1))[chord]


def legato(table, length, slurs):
    """log2 to add to the length of slurred notes when the model lets go of them sooner than pianists do."""
    staff = table[:, SCORE_FIELDS.index("staff")]
    tied = np.zeros(len(table), bool)
    for first, last, where in slurs:
        tied |= (staff == where) & (table[:, 0] >= first - 1e-3) & (table[:, 0] < last - 1e-3)
    return tied * max(0.0, SLURRED - np.median(length[tied])) if tied.any() else np.zeros(len(table))


def gravity_curve(table):
    """log2 of how much longer each note lasts because the melody is falling or climbing.

    The melody is followed by its contour, so a fall may turn back on itself on the way down.
    """
    onsets, chord = chord_index(table[:, 0])
    top = np.full(len(onsets), -np.inf)
    np.maximum.at(top, chord, table[:, 2])
    grid = np.arange(onsets[0], onsets[-1] + GRID_BEATS, GRID_BEATS)
    contour = gaussian_filter1d(np.interp(grid, onsets, top), CONTOUR_BEATS / GRID_BEATS)
    turns = sorted((k, side) for side in (1, -1) for k in find_peaks(side * contour, prominence=SLOPE_SEMITONES)[0])
    curve = np.zeros(len(onsets))
    for (a, side), (b, other) in zip(turns, turns[1:]):
        inside = (onsets >= grid[a] - 1e-3) & (onsets <= grid[b] + 1e-3)
        if side == other or inside.sum() < SLOPE_CHORDS:
            continue
        shape = FALL if side > 0 else CLIMB
        curve[inside] = np.interp(np.linspace(0, 1, inside.sum()), np.linspace(0, 1, len(shape)), shape)
    return curve[chord]


def interpret(waves_model, notes_model, table, beat_seconds, take=0, rubato=1.0, dynamics=1.0, detail=1.0, imagined=8, gravity=1.0, words=(), quarters=1.0, breath=None, freedom=USUAL_RUBATO, slurs=(), repeats=None, voicing=None, melodies=()):
    """How to play every note, in TARGETS order: phrase waves first, then the detail riding on them."""
    x = features(table, beat_seconds)
    tokens, beats = beat_tokens(x)
    several = np.stack([improvise(waves_model, tokens, seed=take * imagined + k) for k in range(imagined)]).astype(float)
    common = several.mean(0)
    size = several.std(1).mean(0) / common.std(0)  # averaging flattens the waves: give them back a real size
    waves = smooth(common.mean(0) + (common - common.mean(0)) * size, 0.6)
    at_notes = waves_at_notes(waves, beats)
    how = improvise(notes_model, np.c_[x, at_notes].astype(np.float32), seed=take)
    others = [improvise(notes_model, np.c_[x, at_notes].astype(np.float32), seed=take * imagined + 1000 + k) for k in range(1, imagined)]
    if others:  # one take jolts from note to note and hesitates over the pedal; several together know
        every = np.stack([how, *others])
        how = every.mean(0)
        shrunk = every[:, :, :4].std(1).mean(0) / how[:, :4].std(0)
        how[:, :4] = how[:, :4].mean(0) + (how[:, :4] - how[:, :4].mean(0)) * np.minimum(shrunk, MOST_STRETCH)
        how[:, 2] = strike_together(table, every[:, :, 2])
    average = how[:, :4].mean(0)
    how[:, :4] = average * (1, 1, 0, 1) + (how[:, :4] - average) * detail
    how[:, 1] += at_notes[:, 0] * rubato + 2 * gravity * gravity_curve(table)
    how[:, 0] += at_notes[:, 1] * dynamics
    if breath is not None:
        longer, louder = breathe(breath, x, how, freedom)
        how[:, 1] += longer * rubato
        how[:, 0] += louder * dynamics
    if voicing is not None:
        how[:, 0] += bring_out(voicing, table, how[:, 0], quarters)
    for begin, end, who in melodies:
        how[:, 0] += sing(table, how[:, 0], quarters, begin, end, who)
    if repeats is not None:
        how[:, 0] += tell_apart(repeats, table, how[:, 0], beat_seconds) * dynamics
    how[:, 3] += legato(table, how[:, 3], slurs)
    if words:
        onsets, chord = chord_index(table[:, 0])
        per_chord = lambda values: np.bincount(chord, values) / np.bincount(chord)
        slower, louder, width = follow_words(words, onsets, per_chord(how[:, 1]) / 2, per_chord(how[:, 0]) * 16,
                                             per_chord(table[:, SCORE_FIELDS.index("dynamic")]), quarters)
        middle = how[:, :2].mean(0)
        how[:, :2] = middle + (how[:, :2] - middle) * width[chord][:, None]
        how[:, 1] += 2 * slower[chord]
        how[:, 0] += louder[chord] / 16
    return how


def perform(table, how, beat_seconds, loudness):
    """Rows of (pitch, on, off, velocity). `how` holds the model outputs, in TARGETS order."""
    onsets, chord = chord_index(table[:, 0])
    counts = np.bincount(chord)
    tempo = np.bincount(chord, how[:, 1]) / counts / 2
    beat = beat_seconds * 2 ** tempo
    struck = np.insert(np.cumsum(np.diff(onsets) * beat[:-1]), 0, 0)
    smooth = np.array([np.median(beat[max(0, i - 4):i + 5]) for i in range(len(beat))])
    spread = how[:, 2] - (np.bincount(chord, how[:, 2]) / counts)[chord]
    on = struck[chord] + spread * 0.02
    length = np.maximum(table[:, 1], 0.05) * smooth[chord] * 2 ** how[:, 3]
    away = how[:, 0] * 16
    away = np.where(away < -QUIET, -QUIET + (away + QUIET) * 0.5, away)
    velocity = np.clip(np.round(loudness + away), 1, 127)
    return onsets, struck, np.stack([table[:, 2], on, on + np.maximum(length, 0.03), velocity], 1)


def write_midi(notes, pedal, path):
    """Same key struck again cuts the earlier note, as on a real piano."""
    notes = notes[np.lexsort((notes[:, 1], notes[:, 0]))]
    lead_in = 0.5 - min(0.0, notes[:, 1].min())
    notes[:, 1:3] += lead_in
    same = notes[1:, 0] == notes[:-1, 0]
    notes[:-1, 2] = np.where(same, np.minimum(notes[:-1, 2], notes[1:, 1] - 0.005), notes[:-1, 2])
    piano = pretty_midi.Instrument(0)
    piano.notes = [pretty_midi.Note(int(v), int(p), a, b) for p, a, b, v in notes if b > a]
    piano.control_changes = [pretty_midi.ControlChange(64, int(round(depth)), time + lead_in) for time, depth in pedal]
    midi = pretty_midi.PrettyMIDI(resolution=960)
    midi.instruments.append(piano)
    midi.write(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("waves"), parser.add_argument("notes"), parser.add_argument("score"), parser.add_argument("out", type=Path)
    parser.add_argument("--bpm", type=float, help="quarters per minute; without it, the tempo written in the score, or 100")
    parser.add_argument("--take", type=int, default=0)
    for knob in ("--rubato", "--dynamics", "--detail"):
        parser.add_argument(knob, type=float, default=1.0)
    parser.add_argument("--imagined", type=int, default=8)
    parser.add_argument("--pedal", type=float, default=1.0)
    parser.add_argument("--gravity", type=float, default=1.0)
    parser.add_argument("--loudness", type=float, default=64)
    parser.add_argument("--dynamic", action="append", default=[], metavar="BAR=LEVEL")
    parser.add_argument("--melody", action="append", default=[], metavar="BAR-BAR=long|left|right")
    parser.add_argument("--composer", help="how free the tempo is and how much pedal; by default the one named in the score")
    parser.add_argument("--breath", type=Path, help="breath.npz; by default the one beside waves.pt")
    parser.add_argument("--section", action="append", default=[], metavar="BAR=BPM")
    options = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    beside = Path(options.waves).with_name
    part, ids, table = load_score(options.score)
    (words, written_bpm), quarters = read_words(part), quarters_per_beat(part)
    order = np.lexsort((table[:, 2], np.round(table[:, 0], 4)))
    table, signs = table[order], (np.zeros(len(ids)) if is_midi(options.score) else read_signs(options.score, ids))[order]
    is_grace = table[:, SCORE_FIELDS.index("grace")] > 0
    grace, table, signs = table[is_grace], table[~is_grace], signs[~is_grace]
    write_dynamics(part, table, [(float(bar), level) for bar, level in (asked.split("=") for asked in options.dynamic)])
    bpm = options.bpm or written_bpm or 100
    composer = options.composer or composer_of(options.score)
    beat_seconds = 60 / bpm * quarters
    words = set_tempos(part, words, bpm, [(int(bar), float(asked)) for bar, asked in (section.split("=") for section in options.section)])
    how = interpret(load(options.waves, device), load(options.notes, device), table, beat_seconds, options.take,
                    options.rubato, options.dynamics, options.detail, options.imagined, options.gravity, words, quarters,
                    read_forest(options.breath or beside("breath.npz")),
                    rubato_of(composer), slur_spans(part),
                    read_forest(beside("repeats.npz")), read_forest(beside("voicing.npz")),
                    [melody_span(part, asked) for asked in options.melody])
    onsets, struck, notes = perform(table, how, beat_seconds, options.loudness)
    wish = wish_for_pedal(read_forest(beside("foot.npz")), features(table, beat_seconds), composer)
    notes = open_chords(table, struck, notes, signs)
    if len(grace):
        at = struck[np.clip(np.searchsorted(onsets, grace[:, 0] - 1e-3), 0, len(struck) - 1)]
        level = np.interp(at, struck, np.bincount(chord_index(table[:, 0])[1], notes[:, 3]) / np.bincount(chord_index(table[:, 0])[1]))
        notes = np.concatenate([notes, np.stack([grace[:, 2], at - GRACE_SECONDS, at, np.maximum(level - 6, 1)], 1)])
    write_midi(notes, foot(table, struck, wish, options.pedal, *pedal_marks(part)), options.out)
    print(f"{options.out.name}: {len(notes)} notes, {notes[:, 2].max():.0f} s")


if __name__ == "__main__":
    main()
