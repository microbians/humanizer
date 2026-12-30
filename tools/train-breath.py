#!/usr/bin/env python3
"""Learn where the phrases of pianists breathe, in time and loudness.

Usage: train-breath.py <asap.npz> <out.pkl> [everything]
"everything" also learns from the pieces kept for the exam.
"""
import pickle
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from breath_model import beat_inputs, beat_lengths, beat_loudness

if len(sys.argv) not in (3, 4):
    raise SystemExit(__doc__)
data = dict(np.load(sys.argv[1]))
pieces = {}
for (_, piece, split), a, b in zip(data["takes"], data["start"], data["start"][1:]):
    if (split == "train" or len(sys.argv) == 4) and 150 < b - a < 15000:
        pieces.setdefault(piece, []).append((a, b))
inputs, wanted, weight = [], [], []
for spans in pieces.values():
    shape = {}
    for a, b in spans[:12]:
        x = data["x"][a:b]
        x_beats, length = shape.get(b - a), np.clip(beat_lengths(x, data["y"][a:b, 1]), -1.5, 2)
        if x_beats is None:
            x_beats = shape[b - a] = beat_inputs(x)[0]
        loudness = beat_loudness(x, data["y"][a:b, 0])
        size = min(len(x_beats), len(length), len(loudness))
        inputs.append(x_beats[:size]), wanted.append(np.stack([length[:size], loudness[:size] / 3], 1)), weight.append(np.full(size, 1 / np.sqrt(len(spans[:12]) * size)))
x, y, w = map(np.concatenate, (inputs, wanted, weight))
# loudness is divided by 3 so that both weigh alike; it is given back in breath_model.breathe
model = ExtraTreesRegressor(150, min_samples_leaf=15, max_features=0.25, max_samples=0.5, bootstrap=True, n_jobs=8, random_state=0).fit(x, y, sample_weight=w / w.mean())
with open(sys.argv[2], "wb") as file:
    pickle.dump(model, file)
print(f"{len(pieces)} pieces, {len(inputs)} takes, {len(x)} beats, {x.shape[1]} inputs")
