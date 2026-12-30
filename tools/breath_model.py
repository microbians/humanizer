"""Where phrases breathe: how much longer and louder each beat is than those around, learnt from many pianists.

The note and wave models imagine one performance among many and place their rubato loosely. This one learns
what most pianists do, so it knows where a phrase closes.
"""
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter1d

from phrase_waves import beat_tokens, note_beats

# spread of beat lengths (log2) in ASAP performances: every composer asks for his own freedom
RUBATO = {"bach": 0.16, "haydn": 0.16, "mozart": 0.12, "beethoven": 0.20, "schubert": 0.22, "chopin": 0.27,
          "liszt": 0.32, "scriabin": 0.32, "rachmaninoff": 0.35, "schumann": 0.36, "brahms": 0.30, "debussy": 0.35}
USUAL_RUBATO = 0.25
AROUND = (-4, -3, -2, -1, 1, 2, 3, 4)
LOCAL = 8  # beats (twice as many for loudness); slower changes belong to the sections, not to the phrases


def beat_inputs(x):
    """(one row per beat, beat of each note) from piano_score.features."""
    tokens, beats = beat_tokens(x)
    _, chord, gaps = note_beats(x)
    size = len(tokens)
    first = np.insert(np.flatnonzero(np.diff(chord)) + 1, 0, 0)
    slot = np.minimum(np.floor(beats[first] + 1e-3).astype(int), size - 1)
    top = np.full(len(first), -np.inf)
    np.maximum.at(top, chord, x[:, 0])
    longest, count = np.zeros(size), np.bincount(slot, minlength=size)
    np.maximum.at(longest, slot, gaps)
    usual = np.array([np.median(longest[max(0, k - 8):k + 9]) for k in range(size)])
    sounding = np.zeros(size)
    np.maximum.at(sounding, np.minimum(np.floor(beats + 1e-3).astype(int), size - 1), 2.0 ** x[:, 19])
    rest = np.clip(longest - sounding, 0, 4)
    leap = np.zeros(size)
    np.maximum.at(leap, slot, np.abs(np.diff(top, append=top[-1])))
    rhythm = np.stack([count, longest, longest / np.maximum(usual, 1e-3), rest, leap], 1)
    echo = np.zeros((size, 3))  # does what comes next repeat, or differ from, what was just played?
    for column, reach in enumerate((2, 4, 8)):
        for k in range(reach, size - reach):
            echo[k, column] = np.abs(rhythm[k:k + reach, :2] - rhythm[k - reach:k, :2]).mean() + np.abs(tokens[k:k + reach, :13] - tokens[k - reach:k, :13]).mean()
    own = np.c_[tokens, rhythm, echo]
    keep = np.c_[tokens[:, [0, 14, 15, 17, 19, 20, 24, 25, 26, 27, 29, 31]], tokens[:, 46:], rhythm, echo]
    at = [np.clip(np.arange(size) + reach, 0, size - 1) for reach in AROUND]
    return np.concatenate([own, *(keep[rows] for rows in at)], 1).astype(np.float32), beats


def beat_lengths(x, tempo):
    """log2 of how long each beat lasts against those around; tempo: per note, in TARGETS units."""
    _, chord, gaps = note_beats(x)
    counts = np.bincount(chord)
    per_chord = np.bincount(chord, np.nan_to_num(tempo)) / counts / 2
    written = np.insert(np.cumsum(gaps), 0, 0)
    played = np.insert(np.cumsum(gaps * 2 ** per_chord), 0, 0)
    size = int(np.floor(written[-2] + 1e-3)) + 1
    marks = np.interp(np.arange(size + 1), written, played)
    length = np.log2(np.maximum(np.diff(marks), 1e-3))
    return length - gaussian_filter1d(length, LOCAL, mode="nearest")


def beat_loudness(x, velocity):
    """How loud each beat is against those around; velocity: per note, in TARGETS units."""
    beats, _, _ = note_beats(x)
    slot = np.floor(beats + 1e-3).astype(int)
    counts = np.bincount(slot)
    level = np.bincount(slot, np.nan_to_num(velocity)) / np.maximum(counts, 1)
    level = np.interp(np.arange(len(level)), np.flatnonzero(counts), level[counts > 0])
    return level - gaussian_filter1d(level, 2 * LOCAL, mode="nearest")


def rubato_of(composer):
    return next((size for name, size in RUBATO.items() if name in (composer or "").lower()), USUAL_RUBATO)


def breathe(model, x, how, rubato=USUAL_RUBATO, swell=1.2, own=0.5):
    """(tempo, velocity) to add to every note, in TARGETS units, so that beats breathe where most pianists do.

    rubato: spread of beat lengths to reach; swell: size of the loudness against that of `how`; own: how much of what `how` already did is kept."""
    rows, beats = beat_inputs(x)
    guess, out = model.predict(rows), []
    size = (rubato / max(beat_lengths(x, how[:, 1]).std(), 1e-3), swell)
    for column, measure, unit in ((0, beat_lengths(x, how[:, 1]), 2.0), (1, beat_loudness(x, how[:, 0]), 1.0)):
        both = guess[:len(measure), column] * (1, 3)[column] + own * measure
        both = (both - both.mean()) * size[column] * measure.std() / both.std() if both.std() > 0 else both
        change = gaussian_filter1d((both - measure) * unit, 0.4, mode="nearest")
        out.append(np.interp(beats, np.arange(len(change)) + 0.5, change))
    return out


def read(path):
    with open(path, "rb") as file:
        return pickle.load(file)
