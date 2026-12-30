#!/usr/bin/env python3
"""Describe how a soloist plays every note: join, level, start, loudness shape and vibrato as it grows.

Usage: describe-soloist.py <audio> <curves stem> [--from S --to S]
Reads <stem>.npz and <stem>.aligned.json (extract_curves.py, align_notes.py) and writes <stem>.played.json.
--from/--to cut the audio when the curves were taken from a part of it. Skips takes already described.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from note_measures import HOP, describe_join, fine_pitch, measure_vibrato, settle_onsets, vibrato_depth

RATE = 22000
SHAPE_POINTS = 5  # loudness and vibrato are kept at this many places inside the note
BITE_FRAMES = 12


def read_audio(path, start, end):
    cut = [*(["-ss", str(start)] if start is not None else []), *(["-to", str(end)] if end is not None else [])]
    raw = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def shape(curve):
    """The curve read at the centre of equal parts of the note."""
    return [round(float(part.mean()), 2) for part in np.array_split(curve, SHAPE_POINTS)] if len(curve) >= SHAPE_POINTS \
        else [round(float(curve.mean()), 2)] * SHAPE_POINTS


def describe(midi, loudness, notes):
    depth = vibrato_depth(midi, notes)
    usual = np.median([note["loudness"] for note in notes])
    for before, note in zip([None, *notes], notes):
        start = int(note["onset"] / HOP)
        end = min(len(midi), max(start + 3, int((note["onset"] + note["duration"]) / HOP)))
        level, body = loudness[start:end], midi[start:end]
        typical = float(np.median(level))
        note["join"] = describe_join(midi, loudness, before, note) if before else "attack"
        note["level"] = round(typical - float(usual), 2)
        note["bite"] = round(float(level[:BITE_FRAMES].max() - np.median(level[BITE_FRAMES:60])), 2) if len(level) > 2 * BITE_FRAMES else None
        note["loudness_shape"] = [round(value - typical, 2) for value in shape(level)]
        note["vibrato_shape"] = shape(depth[start:end])
        note["vibrato_rate"] = round(measure_vibrato((body - np.median(body)) * 100)[0], 2)
        note["tuning"] = round(float(np.median(body) - note["score_pitch"]) * 100, 1)
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio"), parser.add_argument("stem")
    parser.add_argument("--from", dest="start", type=float)
    parser.add_argument("--to", dest="end", type=float)
    options = parser.parse_args()
    out = Path(f"{options.stem}.played.json")
    if out.exists():
        return
    curves = np.load(f"{options.stem}.npz")
    notes = json.loads(Path(f"{options.stem}.aligned.json").read_text())
    midi = fine_pitch(read_audio(options.audio, options.start, options.end), RATE, curves["midi"].astype(float), notes)
    settle_onsets(midi, notes)
    describe(midi, curves["loudness"], notes)
    out.write_text(json.dumps(notes) + "\n")
    joins = [note["join"] for note in notes]
    print(f"{out.name}: {len(notes)} notes,", ", ".join(f"{joins.count(kind)} {kind}" for kind in ("attack", "slur", "slide")), flush=True)


if __name__ == "__main__":
    main()
