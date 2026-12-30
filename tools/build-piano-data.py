#!/usr/bin/env python3
"""Pair every written note of ASAP with how it was played.

Usage: build-piano-data.py <asap-dir> <out.npz>
Only takes the dataset marks as reliably aligned are used. Pieces, not takes, are
split into train / validation / test, so test pieces are never seen in training.
"""
import csv
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from piano_score import SCORE_FIELDS, TARGETS, features, load_part, moved_notes, pedalling, playing, read_score
from score_mending import moved_onsets

WRITTEN = re.compile(r"^snote\(([^,]+),\[[^\]]*\],[^,]*,[^,]*,[^,]*,[^,]*,(-?[\d.]+),(-?[\d.]+),\[[^\]]*\]\)-(.*)$")
PLAYED_V1 = re.compile(r"note\([^,]+,\d+,(\d+),(\d+),(\d+),")  # id, midi pitch, on, off, velocity
PLAYED_V5 = re.compile(r"note\([^,]+,\[[^\]]*\],-?\d+,(\d+),(\d+),\d+,(\d+)")  # id, name, octave, on, off, sound off, velocity
PEDAL = re.compile(r"^sustain\((\d+),(\d+)\)", re.MULTILINE)
MIN_NOTES = 100
SHARES = {"test": 0.15, "validation": 0.10}


def read_match(path, moved=None):
    """({written id: (onset beat, on, off, velocity)}, pedal rows) with times in seconds.

    moved: what moved_notes says of its score, for the match counts beats in the file as it was."""
    text = path.read_text(errors="replace")
    tick = int(re.search(r"midiClockRate,(\d+)", text)[1]) / 1e6 / int(re.search(r"midiClockUnits,(\d+)", text)[1])
    notes = {}
    for line in text.splitlines():
        written = WRITTEN.match(line)
        if not written or written[4].startswith("deletion"):
            continue
        played = PLAYED_V1.match(written[4]) or PLAYED_V5.match(written[4])
        if not played:
            raise ValueError(f"{path}: {line}")
        notes[written[1]] = (float(written[2]), int(played[1]) * tick, int(played[2]) * tick, int(played[3]))
    if moved is not None:
        names = [name for name in notes if name.rsplit("-", 1)[0] in moved[1]]
        onsets = moved_onsets([notes[name][0] for name in names], [name.rsplit("-", 1)[0] for name in names], *moved)
        notes.update({name: (round(float(onset), 4), *notes[name][1:]) for name, onset in zip(names, onsets)})
    pedal = np.array([(int(t) * tick, int(v)) for t, v in PEDAL.findall(text)], float).reshape(-1, 2)
    return notes, pedal[np.argsort(pedal[:, 0], kind="stable")]


def pair(ids, table, played, pedal):
    """Features and targets of one take, or None when it is too short."""
    row_of = {name: i for i, name in enumerate(ids)}
    rows, performance, names = [], [], []
    for name, (onset, *how) in played.items():
        base = name.rsplit("-", 1)[0]
        if base in row_of and not table[row_of[base], SCORE_FIELDS.index("grace")]:
            row = table[row_of[base]].copy()
            row[0] = onset  # the match unfolds repeats
            rows.append(row), performance.append(how), names.append(name)
    if len(rows) < MIN_NOTES:
        return None
    rows, performance = np.array(rows), np.array(performance, float)
    order = np.lexsort((rows[:, 2], np.round(rows[:, 0], 4)))
    rows, performance, names = rows[order], performance[order], np.array(names)[order]
    targets, reference = playing(rows, performance)
    targets = np.concatenate([targets, pedalling(rows, performance, pedal)], 1)
    return features(rows, reference), targets, names, reference, float(performance[:, 2].mean())


def read_piece(job):
    root, xml, matches = job
    ids, table = read_score(load_part(root / xml))
    moved = moved_notes(root / xml, ids, table)
    return [(match, pair(ids, table, *read_match(root / match, moved))) for match in matches if (root / match).exists()]


def split_pieces(rows):
    """Same composer and title always land on the same side."""
    titles = sorted({(row["composer"], row["title"]) for row in rows})
    order = np.random.default_rng(7).permutation(len(titles))
    side, start = {}, 0
    for name, share in SHARES.items():
        stop = start + round(share * len(titles))
        side.update({titles[i]: name for i in order[start:stop]})
        start = stop
    return lambda row: side.get((row["composer"], row["title"]), "train")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    with (root / "metadata.csv").open() as handle:
        rows = [row for row in csv.DictReader(handle) if row["robust_note_alignment"] == "1.0"]
    split, by_score = split_pieces(rows), defaultdict(list)
    row_of = {row["match_file"]: row for row in rows}
    for row in rows:
        by_score[row["xml_score"]].append(row["match_file"])
    jobs = [(root, xml, matches) for xml, matches in by_score.items()]
    data, takes = [], []
    with ProcessPoolExecutor(6) as pool:
        for piece in pool.map(read_piece, jobs):
            for match, pairs in piece:
                if pairs is not None:
                    data.append(pairs)
                    takes.append((match, row_of[match]["xml_score"], split(row_of[match])))
    lengths = np.array([len(x) for x, *_ in data])
    np.savez(sys.argv[2], x=np.concatenate([d[0] for d in data]), y=np.concatenate([d[1] for d in data]),
             names=np.concatenate([d[2] for d in data]), start=np.insert(np.cumsum(lengths), 0, 0),
             beat=np.array([d[3] for d in data]), loudness=np.array([d[4] for d in data]), takes=np.array(takes))
    for side in ("train", "validation", "test"):
        chosen = [i for i, take in enumerate(takes) if take[2] == side]
        print(f"{side}: {len({takes[i][1] for i in chosen})} scores, {len(chosen)} takes, {lengths[chosen].sum()} notes")
    y = np.concatenate([d[1] for d in data])
    print("skipped takes:", len(rows) - len(data), "| targets", dict(zip(TARGETS, zip(y.mean(0).round(2), y.std(0).round(2)))))


if __name__ == "__main__":
    main()
