#!/usr/bin/env python3
"""Pretraining pairs from PianoCoRe, without any piece the ASAP exam uses.

Usage: build-pianocore-data.py <pianocore-dir> <asap-dir> <asap.npz> <out.npz> [takes per piece] [everything]
Scores are compared by their notes, not their titles: a piece sharing over MAX_SHARED of its
note patterns with an ASAP validation or test score is left out, unless "everything" is asked.
"""
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import symusic

from piano_score import SCORE_FIELDS, features, load_part, pedalling, playing, read_score

MAX_SHARED = 0.10
PATTERN = 8
VALIDATION_SHARE = 0.03
FEWEST_MOVES = 10  # a transcription with fewer lacks its pedal
COLUMN = {name: i for i, name in enumerate(SCORE_FIELDS)}


def patterns(pitches):
    """Transposition-proof runs of pitch steps."""
    steps = np.diff(pitches.astype(int))
    return {tuple(steps[i:i + PATTERN]) for i in range(len(steps) - PATTERN + 1)}


def sorted_notes(midi):
    notes = np.concatenate([np.stack([track.notes.numpy()[k] for k in ("time", "duration", "pitch", "velocity")], 1)
                            for track in midi.tracks]).astype(np.int64)
    return notes[np.lexsort((notes[:, 2], notes[:, 0]))]


def score_table(path):
    midi = symusic.Score(str(path))
    notes = sorted_notes(midi)
    signatures = sorted((s.time, s.numerator, s.denominator) for s in midi.time_signatures) or [(0, 4, 4)]
    table = np.zeros((len(notes), len(SCORE_FIELDS)), np.float32)
    beats_before = 0.0
    for (start, upper, lower), end in zip(signatures, [s[0] for s in signatures[1:]] + [np.inf]):
        beat, here = midi.ticks_per_quarter * 4 / lower, (notes[:, 0] >= start) & (notes[:, 0] < end)
        position = (notes[here, 0] - start) / beat
        table[here, COLUMN["onset"]] = beats_before + position
        table[here, COLUMN["duration"]] = notes[here, 1] / beat
        phase = (position % upper) / upper
        table[here, COLUMN["measure_phase"]] = phase
        table[here, COLUMN["downbeat"]] = phase < 1e-3
        table[here, COLUMN["on_beat"]] = np.abs(position - np.round(position)) < 1e-3
        if end < np.inf:
            beats_before += (end - start) / beat
    table[:, COLUMN["pitch"]] = notes[:, 2]
    table[:, COLUMN["staff"]] = np.where(notes[:, 2] >= 60, 1, 2)
    table[:, COLUMN["dynamic"]] = np.clip((notes[:, 3] - 72) / 16, -4, 4)  # MuseScore writes p as 49, f as 96
    table[:, COLUMN["has_dynamic"]] = len(np.unique(notes[:, 3])) > 1
    return table


def read_take(root, table, midi_path, alignment_path):
    aligned = np.load(root / alignment_path)
    midi = symusic.Score(str(root / midi_path)).to("second")
    parts = [track.notes.numpy() for track in midi.tracks]
    played = np.stack([np.concatenate([p[k] for p in parts]).astype(float) for k in ("time", "duration", "pitch", "velocity")], 1)
    played = played[np.lexsort((played[:, 2], played[:, 0]))][aligned["perf_idx"]]
    if len(played) != len(table) or (played[:, 2] != table[:, COLUMN["pitch"]]).mean() > 0.01:
        return None
    performance = np.stack([played[:, 0], played[:, 0] + played[:, 1], played[:, 3]], 1)
    targets, reference = playing(table, performance)
    targets[aligned["interpolated"]] = np.nan
    pedal = sorted(move for track in midi.tracks for p in track.pedals for move in ((p.time, 127), (p.time + p.duration, 0)))
    foot = pedalling(table, performance, np.array(pedal, float)) if len(pedal) >= FEWEST_MOVES else np.full((len(table), 2), np.nan)
    targets = np.concatenate([targets, foot], 1)
    return features(table, reference).astype(np.float16), targets.astype(np.float16)


def read_piece(job):
    root, score, takes = job
    try:
        table = score_table(root / score)
        order = np.lexsort((table[:, COLUMN["pitch"]], np.round(table[:, 0], 4)))
        if (order != np.arange(len(order))).any() or len(table) < 300:
            return patterns(table[:, COLUMN["pitch"]]), []
        found = [read_take(root, table, *take) for take in takes]
        return patterns(table[:, COLUMN["pitch"]]), [f for f in found if f is not None]
    except (RuntimeError, ValueError, OSError, IndexError) as error:
        return set(), [str(error)]


def exam_patterns(job):
    _, table = read_score(load_part(job))
    order = np.lexsort((table[:, COLUMN["pitch"]], np.round(table[:, 0], 4)))
    return patterns(table[order, COLUMN["pitch"]])


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    root, asap, exam_file, out = map(Path, sys.argv[1:5])
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    everything, rng = len(sys.argv) > 6, np.random.default_rng(3)
    exam = sorted({take[1] for take in np.load(exam_file)["takes"] if take[2] != "train" and not everything})
    by_score = defaultdict(list)
    with (root / "metadata.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["tier_a_star"] == "True" and row["is_duplicate"] != "True":
                by_score[row["refined_score_midi_path"]].append((row["refined_performance_midi_path"], row["refined_alignment_path"]))
    files = root / "files/PianoCoRe/refined"
    jobs = [(files, score, [takes[i] for i in rng.permutation(len(takes))[:limit]]) for score, takes in sorted(by_score.items())]
    data, takes, leaked, broken = [], [], 0, []
    with ProcessPoolExecutor(6) as pool:
        forbidden = set().union(*pool.map(exam_patterns, [asap / xml for xml in exam]))
        for (_, score, _), (found, pairs) in zip(jobs, pool.map(read_piece, jobs, chunksize=4)):
            if found and len(found & forbidden) / len(found) > MAX_SHARED:
                leaked += 1
                continue
            side = "validation" if rng.random() < VALIDATION_SHARE else "train"
            broken += [p for p in pairs if isinstance(p, str)]
            good = [p for p in pairs if not isinstance(p, str)]
            data += good
            takes += [(score, score, side)] * len(good)
    lengths = np.array([len(x) for x, _ in data])
    np.savez(out, x=np.concatenate([d[0] for d in data]), y=np.concatenate([d[1] for d in data]),
             start=np.insert(np.cumsum(lengths), 0, 0), takes=np.array(takes))
    print(f"{len(jobs)} scores, {leaked} left out as exam pieces, {len(set(takes))} used, {len(data)} takes, "
          f"{lengths.sum()} notes; errors {len(broken)} {broken[:2]}")


if __name__ == "__main__":
    main()
