"""Turn a piano MusicXML score into the numbers the expression model reads.

Training and rendering both go through here, so they always see a score the same way.
"""
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import partitura
import partitura.score as score_types
import symusic

from score_mending import mended, read_mended

DYNAMIC_LEVELS = {"pppp": -4, "ppp": -3.5, "pp": -2.5, "p": -1.5, "mp": -0.5, "mf": 0.5, "f": 1.5, "ff": 2.5,
                  "fff": 3.5, "ffff": 4}
HAIRPINS = {score_types.IncreasingLoudnessDirection: 1.0, score_types.DecreasingLoudnessDirection: -1.0}
TARGETS = ("velocity", "tempo", "deviation", "articulation", "pedal", "pedal_lift")
MARKS = ("staccato", "staccatissimo", "accent", "strong-accent", "tenuto", "detached-legato")
SCORE_FIELDS = ("onset", "duration", "pitch", "staff", "measure_phase", "downbeat", "on_beat", "dynamic", "has_dynamic",
                "hairpin", "impulse", "fermata", "grace", *MARKS)


def one_part(score):
    return score.parts[0] if len(score.parts) == 1 else score_types.merge_parts(score.parts)


def is_midi(path):
    return str(path).lower().endswith((".mid", ".midi"))


def load_part(path):
    if is_midi(path):
        return one_part(partitura.load_score_midi(str(path)))
    return one_part(read_mended(path, partitura.load_musicxml))


def moved_notes(path, ids, table):
    """({id: onset} in the file as it is, {id: onset} once mended), or None when nothing was mended."""
    if mended(path) is None:
        return None
    before_ids, before = read_score(one_part(partitura.load_musicxml(str(path))))
    after = dict(zip(ids, table[:, 0].astype(float)))
    return {**after, **dict(zip(before_ids, before[:, 0].astype(float)))}, after


def loudness_marks(part):
    """(levels, hairpins, impulses) in beats, each sorted by time."""
    levels, hairpins, impulses = [], [], []
    for mark in part.iter_all(score_types.LoudnessDirection, include_subclasses=True):
        start = float(part.beat_map(mark.start.t))
        if isinstance(mark, score_types.ImpulsiveLoudnessDirection):
            impulses.append(start)
        elif isinstance(mark, tuple(HAIRPINS)):
            end = float(part.beat_map(mark.end.t)) if mark.end else start + 4
            hairpins.append((start, end, next(v for k, v in HAIRPINS.items() if isinstance(mark, k))))
        elif (mark.text or "").strip() in DYNAMIC_LEVELS:
            levels.append((start, DYNAMIC_LEVELS[mark.text.strip()]))
    return sorted(levels), hairpins, np.array(sorted(impulses))


def read_score(part):
    """(ids, table): one row of SCORE_FIELDS per written note."""
    notes = part.note_array(include_metrical_position=True, include_staff=True, include_grace_notes=True)
    objects = {note.id: note for note in part.notes_tied}
    levels, hairpins, impulses = loudness_marks(part)
    level_times = np.array([time for time, _ in levels])
    table = np.zeros((len(notes), len(SCORE_FIELDS)), np.float32)
    column = {name: i for i, name in enumerate(SCORE_FIELDS)}
    timed = notes["duration_beat"] > 0
    divisions = float(np.median(notes["duration_div"][timed] / notes["duration_beat"][timed]))  # per beat
    for row, note in zip(table, notes):
        onset = float(note["onset_beat"])
        phase = note["rel_onset_div"] / max(note["tot_measure_div"], 1)
        beats_in = note["rel_onset_div"] / divisions
        current = np.searchsorted(level_times, onset + 1e-3, side="right") - 1
        written = objects.get(note["id"])
        marks = (written.articulations or []) if written is not None else []
        row[:13] = (
            onset, float(note["duration_beat"]), note["pitch"], note["staff"], phase, note["is_downbeat"], abs(beats_in - round(beats_in)) < 1e-3,
            levels[current][1] if current >= 0 else 0, current >= 0,
            sum(way for start, end, way in hairpins if start <= onset <= end),
            bool(len(impulses)) and np.abs(impulses - onset).min() < 1e-3,
            written is not None and written.fermata is not None, note["is_grace"])
        for mark in marks:
            if mark in column:
                row[column[mark]] = 1
    return list(notes["id"]), table


GRIDS = (8, 12)  # places in a quarter where a written note may start
ON_GRID, MOST = 0.01, 0.9  # quarters off it, and share of the notes that must be on it


def read_midi_score(path, part, table):
    """The table of a MIDI score with what its notes say of themselves: strength as written dynamics, track as hand."""
    midi = symusic.Score(str(path))
    tracks = [track.notes.numpy() for track in midi.tracks if len(track.notes) and not track.is_drum]
    if not tracks:
        raise SystemExit("the MIDI file has no notes")
    onsets = np.concatenate([notes["time"] for notes in tracks]) / midi.ticks_per_quarter
    off = np.min([np.abs(onsets - np.round(onsets * grid) / grid) for grid in GRIDS], 0)
    if (off < ON_GRID).mean() < MOST:
        raise SystemExit("this MIDI file looks played by hand: quantize it first, so that notes, beats and bars are where the score has them")
    pitch, strength = (np.concatenate([notes[name] for notes in tracks]).astype(int) for name in ("pitch", "velocity"))
    heights = [notes["pitch"].mean() for notes in tracks]
    hand = np.repeat([1 + (len(tracks) == 2 and height < max(heights)) for height in heights], [len(notes["time"]) for notes in tracks])
    if len(tracks) != 2:
        hand = np.where(pitch >= 60, 1, 2)
    said = {(round(onset * 48), key): (loud, side) for onset, key, loud, side in zip(onsets, pitch, strength, hand)}
    first = part.quarter_map(part.first_point.t)
    at = np.round((part.quarter_map(part.inv_beat_map(table[:, 0])) - first) * 48).astype(int)
    found = [said.get((place, int(key))) for place, key in zip(at, table[:, 2])]
    if sum(f is None for f in found) > 0.02 * len(found):
        raise SystemExit("the bars of this MIDI file could not be read")
    loud = np.array([f[0] if f else 72 for f in found], float)
    column = {name: i for i, name in enumerate(SCORE_FIELDS)}
    table[:, column["staff"]] = [f[1] if f else 1 for f in found]
    table[:, column["dynamic"]] = midi_level(loud)
    table[:, column["has_dynamic"]] = len(np.unique(loud)) > 1
    return table


def midi_level(velocity):
    """Written velocity on the scale of DYNAMIC_LEVELS: score editors give p 49 and f 96."""
    return np.clip((np.asarray(velocity, float) - 72) / 16, -4, 4)


def load_score(path):
    """(part, ids, table) of a MusicXML or MIDI score."""
    part = load_part(path)
    ids, table = read_score(part)
    return part, ids, read_midi_score(path, part, table) if is_midi(path) else table


NEARBY = 8  # chords to each side that count as "around here"
MOTIF = 8  # chords that make a recognisable passage
ANSWER_BEATS = 20  # a passage heard again this soon is an answer, not a distant return


def recall(melody, onsets):
    """Per chord: times this passage was heard before, whether that was moments ago, whether it comes back."""
    before, answer = np.zeros(len(melody)), np.zeros(len(melody))
    heard, keys = {}, []
    for i in range(len(melody) - MOTIF + 1):
        key = melody[i:i + MOTIF].astype(np.int16).tobytes()
        keys.append(key)
        times = heard.setdefault(key, [])
        # a run of equal passages (trills, Alberti basses) overlaps itself: that is not a return
        earlier = [t for t in times if t <= onsets[i] - 2 and t < onsets[max(0, i - MOTIF + 1)]]
        if earlier:
            here = slice(i, i + MOTIF)
            before[here] = np.maximum(before[here], len(earlier))
            answer[here] = np.maximum(answer[here], onsets[i] - earlier[-1] <= ANSWER_BEATS)
        times.append(onsets[i])
    returns = np.zeros(len(melody))
    for i, key in enumerate(keys):
        if heard[key][-1] >= onsets[min(i + MOTIF, len(onsets) - 1)] and heard[key][-1] >= onsets[i] + 2:
            returns[i:i + MOTIF] = 1
    return np.log2(before + 1), answer, returns


def insistence(pitch, melody, chord):
    """Per note: how often its pitch rings on top around here, whether it is the summit, how far above the line."""
    padded = np.pad(melody.astype(float), NEARBY, constant_values=np.nan)
    around = np.stack([padded[NEARBY + k:NEARBY + k + len(melody)] for k in range(-NEARBY, NEARBY + 1)], 1)[chord]
    rings = (around == pitch[:, None]).sum(1) - (melody[chord] == pitch)
    return rings / NEARBY, pitch >= np.nanmax(around, 1), (pitch - np.nanmean(around, 1)) / 12


def features(table, beat_seconds):
    """Model input for notes sorted by (onset, pitch), grace notes already removed."""
    field = {name: table[:, i] for i, name in enumerate(SCORE_FIELDS)}
    onsets, chord, size = np.unique(np.round(field["onset"], 4), return_inverse=True, return_counts=True)
    gaps = np.maximum(np.diff(onsets), 1e-2)
    after, before = np.append(gaps, 1.0)[chord], np.insert(gaps, 0, 1.0)[chord]
    first = np.insert(np.cumsum(size), 0, 0)
    position = np.arange(len(table)) - first[chord]
    top, bottom = position == size[chord] - 1, position == 0
    melody = field["pitch"][first[1:] - 1]
    step = np.diff(melody)
    pitch = field["pitch"]
    log = lambda x: np.log2(np.maximum(x, 1e-2))
    columns = [
        (pitch - 60) / 12, *(pitch.astype(int) % 12 == k for k in range(12)), top, bottom, np.log2(size[chord]),
        (melody[chord] - pitch) / 12, np.append(step, 0)[chord] / 6, np.insert(step, 0, 0)[chord] / 6,
        log(field["duration"]), log(after), log(before), log(after * beat_seconds) + 2, np.full(len(table), np.log2(beat_seconds)),
        np.sin(2 * np.pi * field["measure_phase"]), np.cos(2 * np.pi * field["measure_phase"]), field["downbeat"],
        field["on_beat"], field["staff"] - 1.5, field["dynamic"] / 2, field["has_dynamic"], field["hairpin"],
        field["impulse"], field["fermata"], *(field[mark] for mark in MARKS),
        *(way[chord] for way in recall(melody, onsets)), *insistence(pitch, melody, chord)]
    return np.stack([np.asarray(c, np.float32) for c in columns], 1)


def chord_index(onsets):
    return np.unique(np.round(onsets, 4), return_inverse=True)


def pedalling(table, performance, pedal):
    """Last two TARGETS, -1 up to 1 fully down: pedal at each strike, and its lowest point before the next.

    pedal: (seconds, 0-127) rows sorted by time.
    """
    _, chord = chord_index(table[:, 0])
    struck = np.bincount(chord, performance[:, 0]) / np.bincount(chord)
    times, depth = pedal[:, 0], pedal[:, 1] / 63.5 - 1
    at = np.append(-1.0, depth)[np.searchsorted(times, struck, side="right")]
    lowest = at.copy()
    for i, (start, end) in enumerate(zip(struck, np.append(struck[1:], struck[-1] + 1))):
        inside = depth[np.searchsorted(times, start, side="right"):np.searchsorted(times, end)]
        if len(inside):
            lowest[i] = min(at[i], inside.min())
    return np.stack([at, lowest], 1).astype(np.float32)[chord]


def playing(table, performance):
    """(first four TARGETS per note, median beat in seconds) for notes sorted by (onset, pitch).

    performance rows: on, off, velocity. Tempo and length are relative to the take, velocity to its mean.
    """
    onsets, chord = chord_index(table[:, 0])
    struck = np.bincount(chord, performance[:, 0]) / np.bincount(chord)
    beat = np.diff(struck) / np.diff(onsets)
    good = beat > 0.02
    reference = float(np.median(beat[good]))
    tempo = np.log2(np.clip(np.where(good, beat, reference) / reference, 0.125, 8))
    tempo = np.append(tempo, tempo[-1])
    smooth = np.array([np.median(tempo[max(0, i - 4):i + 5]) for i in range(len(tempo))])
    expected = np.maximum(table[:, 1], 0.05) * reference * 2 ** smooth[chord]
    return np.stack([
        (performance[:, 2] - performance[:, 2].mean()) / 16,
        np.clip(tempo, -2, 2)[chord] * 2,
        np.clip(performance[:, 0] - struck[chord], -0.08, 0.08) / 0.02,
        np.clip(np.log2(np.maximum(performance[:, 1] - performance[:, 0], 0.02) / expected), -3, 2)],
        1).astype(np.float32), reference
