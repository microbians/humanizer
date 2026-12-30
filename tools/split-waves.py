#!/usr/bin/env python3
"""Split a training file into phrase waves (one token per beat) and note detail on top of them.

Usage: split-waves.py <data.npz> <waves.npz> <notes.npz>
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from phrase_waves import beat_tokens, measure_waves, waves_at_notes
from piano_model import WINDOW


def split(take):
    x, y = (part.astype(np.float32) for part in take)
    waves = measure_waves(x, y)
    tokens, beats = beat_tokens(x)
    at_notes = waves_at_notes(waves, beats)
    detail = y.copy()
    detail[:, 1] -= at_notes[:, 0]
    detail[:, 0] -= at_notes[:, 1]
    short = max(0, WINDOW - len(tokens))
    tokens = np.pad(tokens, ((0, short), (0, 0)), mode="edge")
    waves = np.pad(waves, ((0, short), (0, 0)), constant_values=np.nan)
    return tokens.astype(take[0].dtype), waves, np.c_[x, at_notes].astype(take[0].dtype), detail.astype(take[1].dtype)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    data = dict(np.load(sys.argv[1]))
    takes = ((data["x"][a:b], data["y"][a:b]) for a, b in zip(data["start"], data["start"][1:]))
    with ProcessPoolExecutor(6) as pool:
        parts = list(pool.map(split, takes, chunksize=16))
    lengths = [len(part[0]) for part in parts]
    np.savez(sys.argv[2], x=np.concatenate([p[0] for p in parts]), y=np.concatenate([p[1] for p in parts]),
             start=np.insert(np.cumsum(lengths), 0, 0), takes=data["takes"])
    np.savez(sys.argv[3], x=np.concatenate([p[2] for p in parts]), y=np.concatenate([p[3] for p in parts]),
             start=data["start"], takes=data["takes"])
    print(f"{len(parts)} takes, {sum(lengths)} beats, {len(data['x'])} notes")


if __name__ == "__main__":
    main()
