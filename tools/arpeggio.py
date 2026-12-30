"""Written arpeggio signs: which chords are to be opened, and opening them as pianists do.

Measured on 52 ASAP scores: 96% go upwards, the last note falls on the beat and the others come before it;
the longer until the next chord, the slower.
"""
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

import numpy as np

from piano_score import chord_index

GAP = (0.2, 0.45, 0.8, 1.5, 4.0)  # seconds until the next chord
SPREAD = (0.12, 0.17, 0.28, 0.38, 0.79)  # seconds from the first note to the last
LATE = 0.03  # seconds after the beat at which the last note sounds
UNDER_TOP = 12  # velocity at most under the loudest: opened, every note is heard on its own
EARLIEST = 0.29  # seconds before the beat at which the first one may sound


def read_signs(path, ids):
    """Per note of read_score: 1 opened upwards, -1 downwards, 0 no sign."""
    if Path(path).suffix == ".mxl":
        with zipfile.ZipFile(path) as packed:
            name = next(n for n in packed.namelist() if n.endswith(".xml") and not n.startswith("META-INF"))
            root = ElementTree.fromstring(packed.read(name))
    else:
        root = ElementTree.parse(path).getroot()
    signs = {}
    for note in root.iter("note"):
        sign = note.find("notations/arpeggiate")
        if sign is not None and note.get("id"):
            signs[note.get("id")] = -1 if sign.get("direction") == "down" else 1
    return np.array([signs.get(name, 0) for name in ids])


def open_chords(table, struck, notes, signs):
    """Move the starts (column 1 of notes) of the chords that carry the sign."""
    _, chord = chord_index(table[:, 0])
    for k in np.unique(chord[signs != 0]):
        marked = np.flatnonzero((chord == k) & (signs != 0))
        if len(marked) < 2:
            continue
        marked = marked[np.argsort(table[marked, 2] * signs[marked[0]])]
        gap = struck[k + 1] - struck[k] if k + 1 < len(struck) else GAP[-1]
        spread = np.interp(gap, GAP, SPREAD)
        first = struck[k] + max(LATE - spread, -EARLIEST)
        notes[marked, 1] = first + spread * np.linspace(0, 1, len(marked))
        notes[marked, 3] = np.maximum(notes[marked, 3], notes[marked, 3].max() - UNDER_TOP)
        notes[marked, 2] = np.maximum(notes[marked, 2], notes[marked, 1] + 0.05)
    return notes
