#!/usr/bin/env python3
"""Learn where pianists hold the pedal.

Usage: train-foot.py <asap.npz> <pianocore-dir> <pianocore.npz> <out.pkl> [everything]
Only pieces both files keep for training are used, so the ASAP exam stays unseen; "everything" uses all of them.
"""
import csv
import importlib
import pickle
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import symusic
from sklearn.ensemble import HistGradientBoostingClassifier

from foot_model import chord_starts, foot_inputs
from piano_score import features, pedalling, playing

ASAP_TAKES, PIANOCORE_TAKES = 4, 2
CHORDS_KEPT = 0.5  # of PianoCoRe, which is many times larger
FEWEST_MOVES = 10  # a transcription with fewer lacks its pedal


def pianocore_piece(job):
    files, score, takes = job
    build = importlib.import_module("build-pianocore-data")
    found = []
    try:
        table = build.score_table(files / score)
        for midi_path, alignment_path in takes:
            midi = symusic.Score(str(files / midi_path)).to("second")
            parts = [track.notes.numpy() for track in midi.tracks]
            played = np.stack([np.concatenate([p[k] for p in parts]).astype(float) for k in ("time", "duration", "pitch", "velocity")], 1)
            played = played[np.lexsort((played[:, 2], played[:, 0]))][np.load(files / alignment_path)["perf_idx"]]
            pedal = sorted(move for track in midi.tracks for p in track.pedals for move in ((p.time, 127), (p.time + p.duration, 0)))
            if len(played) != len(table) or (played[:, 2] != table[:, build.COLUMN["pitch"]]).mean() > 0.01 or len(pedal) < FEWEST_MOVES:
                continue
            performance = np.stack([played[:, 0], played[:, 0] + played[:, 1], played[:, 3]], 1)
            x = features(table, playing(table, performance)[1])
            first = chord_starts(x)
            kept = np.random.default_rng(len(table)).random(len(first)) < CHORDS_KEPT
            down = pedalling(table, performance, np.array(pedal, float))[first, 0] > 0
            found.append((foot_inputs(x, score)[kept], down[kept]))
    except (RuntimeError, ValueError, OSError, IndexError) as error:
        print(f"{score}: {error}", file=sys.stderr)
    return found


def pianocore_examples(root, used):
    takes = defaultdict(list)
    with (root / "metadata.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["refined_score_midi_path"] in used and row["tier_a_star"] == "True" and row["is_duplicate"] != "True":
                takes[row["refined_score_midi_path"]].append((row["refined_performance_midi_path"], row["refined_alignment_path"]))
    chance = random.Random(0)
    jobs = [(root / "files/PianoCoRe/refined", score, chance.sample(some, min(PIANOCORE_TAKES, len(some)))) for score, some in sorted(takes.items())]
    with ProcessPoolExecutor(8) as pool:
        for found in pool.map(pianocore_piece, jobs, chunksize=8):
            yield from ((x, down, 1 / len(found)) for x, down in found)


def asap_examples(path, everything):
    data = np.load(path)
    x, y, start, takes = data["x"], data["y"][:, 4], data["start"], defaultdict(list)
    for k, (_, score, split) in enumerate(data["takes"]):
        if split == "train" or everything:
            takes[score].append(k)
    for score, some in takes.items():
        for k in some[:ASAP_TAKES]:
            rows = x[start[k]:start[k + 1]]
            down = y[start[k]:start[k + 1]][chord_starts(rows)]
            known = np.isfinite(down)
            yield foot_inputs(rows, score)[known], down[known] > 0, 1 / len(some[:ASAP_TAKES])


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    asap, root, pianocore, out = map(Path, sys.argv[1:5])
    found = [*asap_examples(asap, len(sys.argv) == 6), *pianocore_examples(root, set(np.load(pianocore)["takes"][:, 1]))]
    x, down = np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])
    weight = np.concatenate([np.full(len(f[1]), f[2]) for f in found])
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=200,
                                           l2_regularization=5, max_features=0.3, random_state=0)
    model.fit(x, down, sample_weight=weight)
    with open(out, "wb") as file:
        pickle.dump(model, file)
    print(f"{len(found)} takes, {len(x)} chords")


if __name__ == "__main__":
    main()
