#!/usr/bin/env python3
"""Join scores and described takes into the training file of the soloist model.

Usage: build-soloist-data.py <humanizer-dir> <out.npz>
x: piano_score.features, BOW_FIELDS and STYLES; y: TARGETS, NaN where a note tells nothing.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from piano_score import SCORE_FIELDS, features, playing
from soloist_score import BOW_FIELDS, COLUMN, follow, read

STYLES = ("deadpan", "normal", "exaggerated", "bach")
SHAPE = 5
TARGETS = ("tempo", "articulation", "attack", "slide", "level", "bite",
           *(f"loudness{k}" for k in range(SHAPE)), *(f"vibrato{k}" for k in range(SHAPE)), "vibrato_rate")
UNITS = {"level": 6.0, "bite": 6.0, "loudness": 6.0, "vibrato": 15.0}
VIBRATO_SECONDS = 0.35  # shorter notes do not show whether there was vibrato


def takes(root):
    """(name, piece, style, score path or candidates, notes)"""
    solo = root / "datasets/expressive-solo-violin"
    scores = {path: read(path) for path in sorted(solo.glob("*.mscz")) if not path.name.startswith("1128016")}
    for path in sorted((root / "curves/expressive-solo-violin").glob("*.played.json")):
        name = path.name.removesuffix(".played.json")
        notes = json.loads(path.read_text())
        pitches = np.array([note["score_pitch"] for note in notes])
        best = max(scores, key=lambda s: (follow(scores[s], pitches) >= 0).mean())
        yield name, name[:2], name.split("_")[1].lower(), scores[best], notes
    bach, cache = root / "datasets/bach-violin/files", {}
    with (bach / "info.csv").open() as rows:
        info = {row["filename"]: row for row in csv.DictReader(rows)}
    for path in sorted((root / "curves/bach-violin").glob("*.played.json")):
        name = path.name.removesuffix(".played.json")
        piece = info[name]["score_filename"]
        if piece not in cache:
            cache[piece] = read(bach / "scores" / info[name]["work"].lower() / f"{piece}.mxl")
        yield name, piece, "bach", cache[piece], json.loads(path.read_text())


def example(style, score, notes):
    rows = follow(score, np.array([note["score_pitch"] for note in notes]))
    found = rows >= 0
    table, notes, rows = score[rows[found]].copy(), [n for n, ok in zip(notes, found) if ok], rows[found]
    # a repeat plays the same rows again: keep beats growing
    steps = np.diff(table[:, 0])
    follows = np.diff(rows) == 1
    table[:, 0] = np.concatenate([[0], np.cumsum(np.where(follows, steps, np.maximum(table[:-1, COLUMN["duration"]], 0.25)))])
    played = np.array([(n["onset"], n["onset"] + n["duration"], 64.0) for n in notes])
    timing, beat_seconds = playing(table[:, :len(SCORE_FIELDS)], played)
    x = np.concatenate([features(table[:, :len(SCORE_FIELDS)], beat_seconds), table[:, len(SCORE_FIELDS):],
                        np.tile([style == s for s in STYLES], (len(table), 1))], 1)
    y = np.full((len(notes), len(TARGETS)), np.nan, np.float32)
    at = {name: k for k, name in enumerate(TARGETS)}
    y[:, at["tempo"]], y[:, at["articulation"]] = timing[:, 1], timing[:, 3]
    level = np.array([n["level"] for n in notes]) / UNITS["level"]
    y[:, at["level"]] = level - np.median(level)
    y[:, at["attack"]] = [n["join"] == "attack" for n in notes]
    y[:, at["slide"]] = [n["join"] == "slide" for n in notes]
    for k, note in enumerate(notes):
        if note["bite"] is not None:
            y[k, at["bite"]] = np.clip(note["bite"], -18, 18) / UNITS["bite"]
            y[k, at["loudness0"]:at["loudness0"] + SHAPE] = np.clip(note["loudness_shape"], -18, 18) / np.float32(UNITS["loudness"])
        if note["duration"] >= VIBRATO_SECONDS:
            y[k, at["vibrato0"]:at["vibrato0"] + SHAPE] = np.clip(note["vibrato_shape"], 0, 60) / np.float32(UNITS["vibrato"])
            if note["vibrato_rate"]:
                y[k, at["vibrato_rate"]] = note["vibrato_rate"] - 6
    return x.astype(np.float32), y


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    xs, ys, names = [], [], []
    for name, piece, style, score, notes in takes(Path(sys.argv[1])):
        x, y = example(style, score, notes)
        xs.append(x), ys.append(y), names.append((name, piece, style))
        print(f"{name}: {len(x)} of {len(notes)} notes, slurred {score[:, COLUMN['slurred']].mean():.0%}", flush=True)
    np.savez(sys.argv[2], x=np.concatenate(xs), y=np.concatenate(ys), start=np.insert(np.cumsum([len(x) for x in xs]), 0, 0), takes=np.array(names))
    print(f"{len(xs)} takes, {sum(map(len, xs))} notes, {xs[0].shape[1]} inputs, {len(TARGETS)} targets")


if __name__ == "__main__":
    main()
