#!/usr/bin/env python3
"""Measure the nearly chord-free movements of the Bach Violin Dataset, one at a time.

Usage: measure-bach-violin.py <dataset-dir> <out-dir>
Per take: cut the movement, extract its curves under a memory limit, align its score.
Takes already aligned are skipped, so a run that was cut can be started again.
"""
import csv
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

MAX_CHORD_SHARE = 0.05  # pitch tracking follows a single voice
MEMORY_LIMIT_GB = "6"
TOOLS = Path(__file__).resolve().parent


def seconds(clock):
    hours, minutes, rest = clock.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(rest)


def chord_share(notes):
    counts = Counter(note["onset"] for note in notes)
    return sum(n for n in counts.values() if n > 1) / len(notes)


def write_melody(notes, path):
    path.write_text("".join(
        f"{note['onset']},{440 * 2 ** ((int(note['pitch']) - 69) / 12):.3f},{int(note['offset']) - int(note['onset'])}\n"
        for note in notes))


def guarded(tool, *arguments):
    command = [sys.executable, TOOLS / "memory-guard.py", MEMORY_LIMIT_GB, sys.executable, TOOLS / tool, *arguments]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout.strip().replace("\n", " | "), flush=True)
    if result.returncode:
        raise RuntimeError(f"{tool} failed: {result.stderr[-800:]}")


def measure(take, dataset, out):
    name = take["filename"]
    audio = dataset / "audio" / take["collection"] / take["source_filename"]
    notes_file = dataset / "notes" / take["collection"] / f"{name}.csv"
    if not audio.exists() or not notes_file.exists() or (out / f"{name}.aligned.json").exists():
        return
    with notes_file.open() as rows:
        notes = list(csv.DictReader(rows))
    if chord_share(notes) > MAX_CHORD_SHARE:
        return
    with tempfile.TemporaryDirectory() as work:
        cut, melody = Path(work) / f"{name}.wav", Path(work) / "melody.csv"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(seconds(take["start"])), "-to", str(seconds(take["end"])),
                        "-i", audio, "-ac", "1", cut], check=True)
        write_melody(notes, melody)
        guarded("extract_curves.py", out, cut)
        guarded("align_notes.py", melody, out / f"{name}.npz")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    dataset, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with (dataset / "info.csv").open() as rows:
        takes = list(csv.DictReader(rows))
    failed = []
    for take in takes:
        try:
            measure(take, dataset, out)
        except (RuntimeError, subprocess.CalledProcessError) as error:
            failed.append(take["filename"])
            print(f"FAILED {take['filename']}: {error}", flush=True)
    print(f"{len(list(out.glob('*.aligned.json')))} takes measured, failed: {failed or 'none'}")
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
