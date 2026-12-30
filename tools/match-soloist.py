#!/usr/bin/env python3
"""Make a sampled bowed or wind soloist imitate a recorded one, and score how close it gets.

Usage: match-soloist.py <reference stem> <instrument> <out-dir> [--dynamics-cc 1] [--expression-cc 11] [--vibrato-cc 21]
                        [--bend-range SEMITONES] [--reference-audio WAV] [--slide-velocity V] [--slur-velocity V] [--attack-velocity V]
                        [--start S] [--seconds S] [--passes N] [--settle S] [--set name=value ...]
                        [--hold CC=value ...]
<reference stem> has .npz and .aligned.json beside it (extract_curves.py, align_notes.py).
The notes keep the player's timing and the way each one is reached: slides and slurs overlap the
note before, and the velocity tells the instrument which of the two; attacks leave a gap.
Dynamics (timbre) and expression (volume) ride the long wave of the phrase together, expression a
little behind as a second hand would be, and it also shapes the notes. Neither moves faster than an arm.
Samples are recorded at uneven levels: that is evened out note by note, only at the joins, and
where a sample starts harder than the player did, its start is softened.
--hold keeps a controller fixed, such as the microphones of a Spitfire library.
After every pass what came out is compared with the player and corrected: loudness and vibrato
as they evolve inside each note, and how late the instrument arrives for each kind of join
(sampled transitions take time), which ends up in the result as "delays".
--bend-range draws slides, vibrato and intonation with the pitch wheel, on samples without vibrato:
sampled slides are few and sampled vibrato keeps its own pace. Give it --reference-audio too: the
stored pitch curve wobbles by several cents of its own.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
from scipy.ndimage import gaussian_filter1d

from extract_curves import extract
from note_measures import HOP, arrival, describe_join, fine_pitch, settle_onsets, vibrato_depth

HOST = os.environ.get("PLUGIN_HOST", "plugin-host")  # built from tools/plugin-host/main.swift
LEAD = 0.5  # silence before the first note
CONTROL_STEP = 2  # frames between controller messages
CONTROL_LEAD = 8  # frames: a sampler glides towards each controller value, so it is told early
OVERLAP = 0.03  # seconds two notes sound together to be joined
ATTACK_GAP = 0.07  # seconds between two notes so that the second is a new stroke; samplers still join at 0.03
SLIDE_REACH = 0.07  # seconds before a slide in which the finger is already moving; longer sounds out of tune
FULL_VIBRATO_CENTS = 25.0
TYPICAL_DELAY = {"attack": 0.05, "slur": 0.08, "slide": 0.20}  # where the search starts
MAX_DELAY = 0.40
BOW_SMOOTHING = 10  # frames
WAVE_SMOOTHING = 60  # frames; what is slower belongs to the phrase
SHORT_NOTE = 0.25  # seconds; sampled slides into or out of shorter notes fail or come out weak
ARM_SPEED = 1.2  # most a controller moves per frame, of 127
DYNAMICS_REST, EXPRESSION_REST = 68, 76  # leaves room above for the weak samples
HAND_LAG = 12  # frames that expression trails dynamics
MOST_LEVELLING = 40
BITE_FRAMES = 12  # the start of a note, where a sample may bite harder than the player
SOFTEST_CONTROL = 25
PITCH_RATE = 22000  # Hz; a whole number of samples per frame
JOIN_FRAMES = 3  # frames beside a join where the pitch is in transit
SLIDE_LEAN = 0.6  # semitones the wheel leans before a slide
WHEEL_SMOOTHING = 1.5  # frames
WHEEL_GLIDE = 0.068  # seconds: samplers smooth the wheel this much (measured on BBC and Kontakt)


def read_reference(stem, start, seconds, audio=None):
    curves, notes = np.load(f"{stem}.npz"), json.loads(Path(f"{stem}.aligned.json").read_text())
    notes = [n for n in notes if start <= n["onset"] and n["onset"] + n["duration"] <= start + seconds and n["duration"] > 0.04]
    begin = int(round((notes[0]["onset"] - LEAD) / HOP))
    end = int(round((notes[-1]["onset"] + notes[-1]["duration"] + 0.3) / HOP))
    cut = {k: np.pad(curves[k][max(0, begin):end], (max(0, -begin), 0), mode="edge") for k in ("midi", "loudness", "voiced")}
    for note in notes:
        note["onset"] = note["onset"] - begin * HOP
    if audio:
        sound, _ = librosa.load(audio, sr=PITCH_RATE)
        sound = np.pad(sound, (max(0, -begin) * PITCH_RATE // 100, 0))[max(0, begin) * PITCH_RATE // 100:]
        cut["midi"] = fine_pitch(sound, PITCH_RATE, cut["midi"], notes)
    if "join" in notes[0]:  # imagined by imagine-soloist.py: everything is already decided
        return cut, notes
    settle_onsets(cut["midi"], notes)
    notes[0]["join"], notes[0]["slid"] = "attack", False
    for note, following in zip(notes, notes[1:]):
        following["join"] = describe_join(cut["midi"], cut["loudness"], note, following)
        following["slid"] = following["join"] == "slide"
        if following["slid"] and min(note["duration"], following["duration"]) < SHORT_NOTE:
            following["join"] = "slur"  # the wheel alone draws this slide
    return cut, notes


def wheel(reference, notes, reach):
    """Where the player's pitch is, in semitones from the written note, as far as the wheel goes.

    A slide starts on the old note, so the wheel leans towards the new one and then lets go while the
    instrument makes its own transition: it never crosses to the other side. Doubtful frames are bridged.
    """
    size = len(reference["midi"])
    away, trusted = np.zeros(size), np.zeros(size, bool)
    for note, following in zip(notes, [*notes[1:], None]):
        start, end = int(note["onset"] / HOP), min(size, int((note["onset"] + note["duration"]) / HOP))
        away[start:end] = reference["midi"][start:end] - note["score_pitch"]
        trusted[start + JOIN_FRAMES:end - JOIN_FRAMES] = True
        trusted[start:end] &= np.abs(away[start:end]) < 0.8
        if following and following["slid"]:
            direction = np.sign(following["score_pitch"] - note["score_pitch"])
            lean = slice(max(start, end - int(SLIDE_REACH / HOP)), end)
            away[lean] = np.where(away[lean] * direction > 0, np.clip(away[lean], -SLIDE_LEAN, SLIDE_LEAN), away[lean])
            trusted[lean] = np.abs(away[lean]) <= SLIDE_LEAN
    trusted &= reference["voiced"]
    frames = np.arange(size)
    wanted = gaussian_filter1d(np.interp(frames, frames[trusted], away[trusted]), WHEEL_SMOOTHING)
    pushed = wanted + WHEEL_GLIDE * np.gradient(wanted, HOP)  # undoes the smoothing, so vibrato arrives whole
    return np.clip(fit(pushed[1:], size), -reach, reach)


def write_midi(notes, controls, delays, velocities, path, bend=None):
    voice = pretty_midi.Instrument(40)
    strikes = [max(0.0, note["onset"] - delays[note["join"]]) for note in notes]
    for i, note in enumerate(notes):
        end = note["onset"] + note["duration"] - delays[note["join"]]
        if i + 1 < len(notes):
            joined = notes[i + 1]["join"] != "attack"
            end = strikes[i + 1] + OVERLAP if joined else min(end, strikes[i + 1] - ATTACK_GAP)
        voice.notes.append(pretty_midi.Note(velocities[note["join"]], note["score_pitch"], strikes[i], max(end, strikes[i] + 0.03)))
    for number, curve in controls.items():
        early = fit(curve[CONTROL_LEAD:], len(curve))
        for frame in range(0, len(early), CONTROL_STEP):
            voice.control_changes.append(pretty_midi.ControlChange(number, int(np.clip(early[frame], 1, 127)), frame * HOP))
    if bend is not None:
        voice.pitch_bends = [pretty_midi.PitchBend(int(np.clip(8191 * x, -8191, 8191)), k * HOP) for k, x in enumerate(bend)]
    midi = pretty_midi.PrettyMIDI(resolution=960)
    midi.instruments.append(voice)
    midi.write(str(path))


def play(instrument, midi, wav, settle, settings):
    fixed = [word for setting in settings for word in ("--set", setting)]
    done = subprocess.run([HOST, "render", instrument, midi, wav, "--settle", str(settle), "--tail", "1", *fixed],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    if done.returncode:
        raise SystemExit(f"{instrument}: {done.stderr[-300:]}")


def centred(level, sounding):
    return level - np.median(level[sounding])


def arm(curve):
    """The nearest curve that never moves faster than ARM_SPEED."""
    ahead, back = curve.copy(), curve.copy()
    for k in range(1, len(curve)):
        ahead[k] = np.clip(curve[k], ahead[k - 1] - ARM_SPEED, ahead[k - 1] + ARM_SPEED)
        back[-k - 1] = np.clip(curve[-k - 1], back[-k] - ARM_SPEED, back[-k] + ARM_SPEED)
    return gaussian_filter1d((ahead + back) / 2, 3)


def frames_of(note):
    start = int(note["onset"] / HOP)
    return slice(start, max(start + 1, int((note["onset"] + note["duration"]) / HOP)))


def level_curve(notes, trim, size):
    """One steady level per note, changing during the joins, where the sample changes too."""
    level = np.full(size, trim[0])
    for note, amount in zip(notes, trim):
        level[frames_of(note).start:] = amount
    return gaussian_filter1d(level, 3)


def bite(loudness, notes):
    """dB by which each note starts above its own body."""
    found = []
    for note in notes:
        span = loudness[frames_of(note)]
        found.append(span[:BITE_FRAMES].max() - np.median(span[BITE_FRAMES:60]) if len(span) > 2 * BITE_FRAMES else 0.0)
    return np.array(found)


def note_levels(loudness, notes):
    """Loudness of each note past its join, not blurred with its neighbours, however short it is."""
    levels = [np.median(loudness[frames_of(note)][min(JOIN_FRAMES, len(loudness[frames_of(note)]) // 3):]) for note in notes]
    return np.array(levels) - np.median(levels)


def softening_curve(notes, soft, size):
    curve = np.zeros(size)
    for note, amount in zip(notes, soft):
        start = frames_of(note).start
        curve[max(0, start - 1):start + BITE_FRAMES] = amount
    return gaussian_filter1d(curve, 3)


def bow_curve(level, sounding, notes):
    """Loudness as an arm would shape it. The dip of a new stroke is the instrument's own business: it is bridged."""
    steady = sounding.copy()
    for note in notes:
        if note["join"] == "attack":
            steady[max(0, int((note["onset"] - 0.05) / HOP)):int((note["onset"] + 0.06) / HOP)] = False
    frames = np.arange(len(level))
    return gaussian_filter1d(np.interp(frames, frames[steady], level[steady]), BOW_SMOOTHING)


def lateness(heard, reference, notes):
    """Seconds the instrument lags behind the player, per kind of join."""
    found = {kind: [] for kind in TYPICAL_DELAY}
    for note, following in zip(notes, notes[1:]):
        _, theirs = arrival(reference["midi"], following["onset"], note["pitch"], following["pitch"])
        _, ours = arrival(heard["midi"], following["onset"], note["score_pitch"], following["score_pitch"])
        if np.isfinite(theirs + ours):
            found[following["join"]].append(ours - theirs)
    return {kind: float(np.median(late)) if len(late) > 1 else 0.0 for kind, late in found.items()}


def on_pitch(heard, reference):
    size = min(len(heard["midi"]), len(reference["midi"]))
    return float(np.mean(np.abs(heard["midi"][:size] - reference["midi"][:size])[reference["voiced"][:size]] < 0.6))


def fit(curve, size):
    return np.pad(curve, (0, max(0, size - len(curve))), mode="edge")[:size]


def score(reference, notes, heard):
    size = min(len(heard["midi"]), len(reference["midi"]))
    sounding = reference["voiced"][:size]
    a, b = (centred(gaussian_filter1d(c["loudness"][:size], 4), sounding)[sounding] for c in (reference, heard))
    theirs, ours = (vibrato_depth(c["midi"], notes)[:size] for c in (reference, heard))
    singing = theirs > 0
    same = [describe_join(heard["midi"], heard["loudness"], {**n, "pitch": n["score_pitch"]}, {**f, "pitch": f["score_pitch"]}) == f["join"]
            for n, f in zip(notes, notes[1:])]
    level = np.maximum(heard["loudness"], heard["loudness"].max() - 45)
    leap = level[6:] - level[:-6]
    falls = np.flatnonzero(np.diff((leap < -9).astype(int)) == 1)
    waves = [gaussian_filter1d(np.interp(np.arange(size), np.flatnonzero(sounding), c["loudness"][:size][sounding]), WAVE_SMOOTHING) for c in (reference, heard)]
    return {"phrase_wave_match": np.corrcoef(*waves)[0, 1], "bounces": sum((leap[i:i + 25] > 9).any() for i in falls), "loudness_error_db": np.median(np.abs(a - b)),
            "loudness_match": np.corrcoef(a, b)[0, 1], "right_pitch_share": on_pitch(heard, reference), "same_join_share": np.mean(same),
            "vibrato_cents": ours[singing].mean(), "their_vibrato_cents": theirs[singing].mean(),
            "vibrato_shape_match": np.corrcoef(ours[singing], theirs[singing])[0, 1]}


def rounded(values):
    return {key: round(value, 2) for key, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference"), parser.add_argument("instrument"), parser.add_argument("out", type=Path)
    parser.add_argument("--dynamics-cc", type=int, default=1)
    parser.add_argument("--expression-cc", type=int, default=11)
    parser.add_argument("--vibrato-cc", type=int)
    parser.add_argument("--bend-range", type=float, default=0)
    parser.add_argument("--reference-audio")
    for kind, velocity in (("slide", 10), ("slur", 60), ("attack", 90)):
        parser.add_argument(f"--{kind}-velocity", type=int, default=velocity)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--passes", type=int, default=4)
    parser.add_argument("--settle", type=float, default=10)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--hold", action="append", default=[], type=lambda text: tuple(map(int, text.split("="))))
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    reference, notes = read_reference(options.reference, options.start, options.seconds, options.reference_audio)
    name = Path(options.instrument).stem.replace(" ", "-") + ("-wheel" if options.bend_range else "")
    midi, wav = options.out / f"{name}.mid", options.out / f"{name}.wav"
    sounding = reference["voiced"]
    size = len(sounding)
    wanted = centred(bow_curve(reference["loudness"], sounding, notes), sounding)
    wave = gaussian_filter1d(wanted, WAVE_SMOOTHING)
    swell, trim, soft = wave.copy(), np.zeros(len(notes)), np.zeros(len(notes))
    their_bite, their_levels = bite(reference["loudness"], notes), note_levels(reference["loudness"], notes)
    detail = 4 * (wanted - wave)
    held = {number: np.full(size, value) for number, value in options.hold}
    trembling = vibrato_depth(reference["midi"], notes)
    vibrato = 127 * np.clip(trembling / FULL_VIBRATO_CENTS, 0, 1)
    velocities = {kind: getattr(options, f"{kind}_velocity") for kind in TYPICAL_DELAY}
    bend = None
    if options.bend_range:
        bend = wheel(reference, notes, options.bend_range) / options.bend_range
    best, delays, controls = None, dict(TYPICAL_DELAY), dict(held)
    for turn in range(options.passes):
        level = level_curve(notes, trim, size) - softening_curve(notes, soft, size)
        trailing = np.concatenate([np.full(HAND_LAG, swell[0]), swell[:-HAND_LAG]])
        controls[options.dynamics_cc] = arm(DYNAMICS_REST + 3.5 * swell) + 0.6 * level
        controls[options.expression_cc] = arm(EXPRESSION_REST + 2.5 * trailing + detail) + level
        for number in (options.dynamics_cc, options.expression_cc):
            controls[number] = np.clip(controls[number], SOFTEST_CONTROL, 127)
        if options.vibrato_cc:
            controls[options.vibrato_cc] = gaussian_filter1d(vibrato, 5) if bend is None else np.zeros(size)
        write_midi(notes, controls, delays, velocities, midi, bend)
        play(options.instrument, midi, wav, options.settle, options.set)
        heard, _ = extract(wav)
        late, right = lateness(heard, reference, notes), on_pitch(heard, reference)
        missing = wanted - centred(bow_curve(fit(heard["loudness"], size), sounding, notes), sounding)
        unshaken = trembling - fit(vibrato_depth(heard["midi"], notes), size)
        steps = np.diff(their_levels) - np.diff(note_levels(fit(heard["loudness"], size), notes))
        error = float(np.median(np.abs(missing[sounding]))) + float(np.percentile(np.abs(steps), 90)) / 2 + 10 * (1 - right) + 0.1 * float(np.abs(unshaken[trembling > 0]).mean())
        print(f"pass {turn + 1}: delays {rounded(delays)}, still late {rounded(late)}, on pitch {right:.2f}, error {error:.2f}", flush=True)
        if best is None or error < best[0]:
            best = (error, midi.read_bytes(), wav.read_bytes(), heard, dict(delays))
        delays = {kind: float(np.clip(delays[kind] + 0.6 * late[kind], 0, MAX_DELAY)) for kind in delays}
        vibrato = np.clip(vibrato + 2.0 * gaussian_filter1d(unshaken, 8) * (trembling > 0), 0, 127)
        slow = gaussian_filter1d(missing, WAVE_SMOOTHING)
        soft = np.clip(soft + 3 * np.clip(bite(fit(heard["loudness"], size), notes) - their_bite - 1, -5, 5), 0, MOST_LEVELLING)
        swell = swell + 0.5 * np.clip(slow, -6, 6)
        uneven = their_levels - note_levels(fit(heard["loudness"], size), notes)
        uneven -= [np.median(slow[span]) for span in map(frames_of, notes)]
        trim = np.clip(trim + 3 * np.clip(uneven, -5, 5), -MOST_LEVELLING, MOST_LEVELLING)
    midi.write_bytes(best[1]), wav.write_bytes(best[2])
    sound, _ = librosa.load(wav, sr=PITCH_RATE)
    best[3]["midi"] = fine_pitch(sound, PITCH_RATE, best[3]["midi"], notes)
    result = {k: round(float(v), 2) for k, v in score(reference, notes, best[3]).items()}
    result["delays"] = rounded(best[4])
    result["joins"] = {kind: sum(n["join"] == kind for n in notes) for kind in TYPICAL_DELAY}
    (options.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(name, len(notes), "notes", result, flush=True)


if __name__ == "__main__":
    main()
