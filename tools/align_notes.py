#!/usr/bin/env python3
"""Find the notes of a known melody in curves made by extract_curves.py.

Usage: align_notes.py <melody.csv> <curves.npz> ...
Melody rows: onset seconds, pitch in Hz, duration seconds. Only the order, the
pitches and the relative lengths are used. Writes <stem>.aligned.json next to
each curves file, one entry per melody note.
"""
import json
import sys
from pathlib import Path

import numpy as np

from note_measures import HOP, describe_note

PITCH_ERROR_CAP = 2.0  # semitones; an octave error must not cost more than a wrong note
UNVOICED_COST = 0.6
OUTSIDE_COST = 0.5  # per frame before the first note and after the last one
ONSET_REWARD = 6.0
LENGTH_WEIGHT = 25.0  # tuned on the exaggerated takes, checked on the normal ones
MIN_NOTE_FRAMES = 5
MAX_STRETCH = 4.0


def read_melody(path):
    rows = np.array([[float(x) for x in line.split(",")[:3]] for line in path.read_text().split()])
    onsets = rows[:, 0]
    lengths = np.append(np.diff(onsets), rows[-1, 2])
    return 69 + 12 * np.log2(rows[:, 1] / 440), lengths


def onset_strength(midi, loudness):
    """0..1 per frame: how much the pitch moves or the level rises there."""
    reach = 4
    pitch_step, rise = np.zeros(len(midi)), np.zeros(len(midi))
    pitch_step[reach:-reach] = np.abs(midi[2 * reach:] - midi[:-2 * reach])
    rise[reach:-reach] = loudness[2 * reach:] - loudness[:-2 * reach]
    return np.maximum(np.clip(pitch_step / 1.0, 0, 1), np.clip(rise / 10.0, 0, 1))


def align(midi, voiced, loudness, pitches, lengths):
    """Start frame of every note plus the end frame of the last one."""
    frames = len(midi)
    sounding = np.flatnonzero(voiced)
    tempo = (sounding[-1] - sounding[0]) / (lengths.sum() / HOP)
    expected = np.maximum(lengths / HOP * tempo, MIN_NOTE_FRAMES)
    reward = ONSET_REWARD * onset_strength(midi, loudness)
    outside = np.append(0, np.cumsum(np.where(voiced, 1.0, 0.0) * OUTSIDE_COST))
    best = outside - np.append(reward, 0)
    origins = []
    for pitch, length in zip(pitches, expected):
        error = np.where(voiced, np.minimum(np.abs(midi - pitch), PITCH_ERROR_CAP), UNVOICED_COST)
        cost = np.append(0, np.cumsum(error))
        entry = best - cost
        reached, origin = np.full(frames + 1, np.inf), np.zeros(frames + 1, int)
        for size in range(MIN_NOTE_FRAMES, min(frames, int(length * MAX_STRETCH) + MIN_NOTE_FRAMES) + 1):
            total = entry[:frames + 1 - size] + LENGTH_WEIGHT * np.log(size / length) ** 2
            better = total < reached[size:]
            reached[size:][better] = total[better]
            origin[size:][better] = np.flatnonzero(better)
        origins.append(origin)
        best = reached + cost - np.append(reward, 0)
    final = best + np.append(reward, 0) + outside[-1] - outside
    cuts = [int(np.argmin(final))]
    for origin in reversed(origins):
        cuts.append(int(origin[cuts[-1]]))
    return cuts[::-1]


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    pitches, lengths = read_melody(Path(sys.argv[1]))
    for name in sys.argv[2:]:
        path = Path(name)
        curves = np.load(path)
        midi, voiced, loudness = curves["midi"], curves["voiced"], curves["loudness"]
        cuts = align(midi, voiced, loudness, pitches, lengths)
        notes = []
        for start, end, pitch in zip(cuts, cuts[1:], pitches):
            heard = np.flatnonzero(voiced[start:end])
            sounding_end = start + heard[-1] + 1 if len(heard) else end
            notes.append({"score_pitch": round(float(pitch)), **describe_note(midi, loudness, start, sounding_end)})
        out = path.with_name(f"{path.stem}.aligned.json")
        out.write_text(json.dumps(notes, indent=1) + "\n")
        print(f"{path.stem}: {len(notes)} notes", flush=True)


if __name__ == "__main__":
    main()
