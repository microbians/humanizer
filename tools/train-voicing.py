#!/usr/bin/env python3
"""Learn which notes pianists bring out.

Usage: train-voicing.py <asap-dir> <asap.npz> <out.pkl> [everything]
"everything" also learns from the pieces kept for the exam.
"""
import importlib
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from piano_score import SCORE_FIELDS, load_part, moved_notes, read_score
from score_words import quarters_per_beat
from voicing_model import note_inputs, over_neighbours

TAKES, NOTES = 5, 4000


def examples(job):
    score, takes = job
    read_match = importlib.import_module("build-piano-data").read_match
    part = load_part(score)
    quarters, (ids, written) = quarters_per_beat(part), read_score(part)
    at, moved = {name: k for k, name in enumerate(ids)}, moved_notes(score, ids, written)
    found = {}
    for take in takes:
        for name, (onset, _, _, velocity) in read_match(take, moved)[0].items():
            k = at.get(name.rsplit("-", 1)[0])
            if k is not None and not written[k, SCORE_FIELDS.index("grace")]:
                found.setdefault((k, round(onset, 3)), {})[take] = velocity
    keys = sorted(found, key=lambda key: (round(key[1], 4), written[key[0], 2]))[:NOTES]
    table = np.array([np.r_[onset, written[k, 1:]] for k, onset in keys], np.float32)
    loud = np.array([[found[key].get(take, np.nan) for take in takes] for key in keys])
    known = ~np.isnan(loud)
    loud = np.where(known, loud, np.nanmean(loud, 1, keepdims=True))
    against = np.mean([over_neighbours(table, loud[:, t], quarters) for t in range(len(takes)) if known[:, t].mean() > 0.8] or [loud[:, 0] * 0], 0)
    return note_inputs(table, quarters), against


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    root, pieces = Path(sys.argv[1]), {}
    for take, score, split in np.load(sys.argv[2])["takes"]:
        if split == "train" or len(sys.argv) == 5:
            pieces.setdefault(root / score, []).append(root / take)
    with ProcessPoolExecutor(6) as pool:
        found = list(pool.map(examples, [(score, takes[:TAKES]) for score, takes in pieces.items()]))
    x, y = np.concatenate([f[0] for f in found]), np.concatenate([f[1] for f in found])
    weight = np.concatenate([np.full(len(f[0]), 1 / np.sqrt(len(f[0]))) for f in found])
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5)
    model.fit(x, y, sample_weight=weight / weight.mean())
    with open(sys.argv[3], "wb") as file:
        pickle.dump(model, file)
    print(f"{len(found)} pieces, {len(x)} notes")


if __name__ == "__main__":
    main()
