#!/usr/bin/env python3
"""Compare the piano model with real pianists on pieces it never saw.

Usage: evaluate-piano.py <asap.npz> <model.pt> ...
Correlation per take between prediction and pianist, then the median. References: a linear
formula on the same inputs, and how well another pianist of the same piece predicts this one.
"""
import itertools
import sys
from collections import defaultdict

import numpy as np
import torch

from piano_model import load, predict
from piano_score import TARGETS


def correlations(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0) + 1e-9)


def complete(guess):
    """Models without pedal count as pedal always up."""
    return np.pad(guess, ((0, 0), (0, len(TARGETS) - guess.shape[1])), constant_values=-1)


def linear_formula(data):
    parts = [slice(a, b) for take, a, b in zip(data["takes"], data["start"], data["start"][1:]) if take[2] == "train"]
    x = np.concatenate([data["x"][p] for p in parts]).astype(np.float64)
    y = np.concatenate([data["y"][p] for p in parts])
    x = np.c_[x, np.ones(len(x))]
    weights = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ y)
    return lambda rows: np.c_[rows, np.ones(len(rows))] @ weights


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    data = dict(np.load(sys.argv[1]))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    formula = linear_formula(data)
    ways = {"flat score": lambda rows: complete(np.zeros((len(rows), 4))), "linear formula": formula}
    for path in sys.argv[2:]:
        model = load(path, device)
        ways[path.rsplit("/", 1)[-1]] = lambda rows, model=model: complete(predict(model, rows))
    tests = [(i, take[1]) for i, take in enumerate(data["takes"]) if take[2] == "test"]
    span = lambda i: slice(data["start"][i], data["start"][i + 1])
    header = " ".join(f"{name:>13}" for name in TARGETS)
    print(f"{'correlation':22}{header}\n" + "-" * 106)
    errors = {}
    for way, guess in ways.items():
        found, miss = [], []
        for i, _ in tests:
            said, played = guess(data["x"][span(i)]), data["y"][span(i)]
            found.append(correlations(said, played))
            shift = np.median(played, 0) - np.median(said, 0)
            shift[4:] = 0  # level and tempo are the user's choice, the pedal is not
            miss.append(np.abs(said + shift - played).mean(0))
        errors[way] = np.median(miss, 0) * (16, 0.5, 20, 1, 63.5, 63.5)
        print(f"{way:22}" + " ".join(f"{v:13.2f}" for v in np.median(found, 0)))
    pieces = defaultdict(list)
    for i, score in tests:
        pieces[score].append(i)
    pairs = []
    for takes in pieces.values():
        for a, b in itertools.islice(itertools.combinations(takes, 2), 20):
            _, ia, ib = np.intersect1d(data["names"][span(a)], data["names"][span(b)], return_indices=True)
            if len(ia) > 100:
                pairs.append(correlations(data["y"][span(a)][ia], data["y"][span(b)][ib]))
    print(f"{'another pianist':22}" + " ".join(f"{v:13.2f}" for v in np.median(pairs, 0)))
    print(f"\n{len(tests)} takes of {len(pieces)} unseen scores, {len(pairs)} pianist pairs")
    print(f"\n{'mean error':22}{'velocity 0-127':>14}{'tempo octaves':>14}{'deviation ms':>14}{'length log2':>12}{'pedal 0-127':>14}{'lift 0-127':>14}")
    for way, error in errors.items():
        print(f"{way:22}" + " ".join(f"{v:13.2f}" for v in error))


if __name__ == "__main__":
    main()
