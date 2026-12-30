#!/usr/bin/env python3
"""Learn how pianists tell a repeated phrase apart from the time before.

Usage: train-repetition.py <asap-dir> <asap.npz> <out.pkl> [everything]
"everything" also learns from the pieces kept for the exam.
"""
import importlib
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from piano_score import SCORE_FIELDS, load_part, moved_notes, playing, read_score
from repetition import find_repeats, means, pair_inputs

TAKES, NOTES = 4, 5000


def examples(job):
    """[(inputs, mean step in velocity over the takes, how many takes)] of one score."""
    score, takes = job
    read_match = importlib.import_module("build-piano-data").read_match
    ids, written = read_score(load_part(score))
    at, moved = {name: k for k, name in enumerate(ids)}, moved_notes(score, ids, written)
    found = {}
    for take in takes:
        rows, played = [], []
        for name, (onset, *how) in read_match(take, moved)[0].items():
            k = at.get(name.rsplit("-", 1)[0])
            if k is not None and not written[k, SCORE_FIELDS.index("grace")]:
                rows.append(np.r_[onset, written[k, 1:]]), played.append(how)
        table, played = np.array(rows, np.float32), np.array(played, float)
        order = np.lexsort((table[:, 2], np.round(table[:, 0], 4)))[:NOTES]
        table, played = table[order], played[order]
        beat = playing(table, played)[1]
        for chain in find_repeats(table):
            if chain[0][-1] + chain[1] <= table[-1, 0]:
                key = (round(float(chain[0][0]), 1), len(chain[0]), round(chain[1], 2))
                found.setdefault(key, (pair_inputs(table, chain, beat), []))[1].append(np.diff(means(table, chain, played[:, 2])))
    return [(x, np.mean(steps, 0), len(steps)) for x, steps in found.values()]


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    root, pieces = Path(sys.argv[1]), {}
    for take, score, split in np.load(sys.argv[2])["takes"]:
        if split == "train" or len(sys.argv) == 5:
            pieces.setdefault(root / score, []).append(root / take)
    with ProcessPoolExecutor(6) as pool:
        found = [e for part in pool.map(examples, [(score, takes[:TAKES]) for score, takes in pieces.items()]) for e in part]
    x, y = np.concatenate([e[0] for e in found]), np.concatenate([e[1] for e in found])
    weight = np.concatenate([np.full(len(e[0]), np.sqrt(e[2])) for e in found])
    model = ExtraTreesRegressor(400, min_samples_leaf=6, max_features=0.4, n_jobs=8, random_state=0).fit(x, y, sample_weight=weight)
    with open(sys.argv[3], "wb") as file:
        pickle.dump(model, file)
    print(f"{len(pieces)} pieces, {len(found)} repeated phrases, {len(x)} repetitions")


if __name__ == "__main__":
    main()
