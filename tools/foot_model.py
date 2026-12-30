"""How likely pianists are to hold the pedal at each chord, learnt from many of them (train-foot.py).

The note model does not know who wrote the piece and guesses the pedal of one performance; this one reads the
texture around each chord, the pace and the composer, and says what most pianists do.
"""
import pickle

import numpy as np
from scipy.ndimage import uniform_filter1d

from pedalling import habit_of

BOTTOM, PITCH_CLASSES, FIRST, SECONDS = 14, slice(1, 13), 15, 22  # columns of piano_score.features
AROUND, HARMONY, PACE = (9, 33), (5, 13), 101  # chords


def chord_starts(x):
    return np.flatnonzero(x[:, BOTTOM] > 0.5)


def foot_inputs(x, composer):
    """One row per chord from piano_score.features."""
    x, first = x.astype(np.float32), chord_starts(x)
    size = np.diff(np.append(first, len(x)))
    around = lambda values, reach: uniform_filter1d(values, reach, axis=0, mode="nearest")
    own = np.c_[(np.add.reduceat(x, first) / size[:, None])[:, FIRST:], x[first, 0], np.maximum.reduceat(x[:, 0], first)]
    sounding = np.maximum.reduceat(x[:, PITCH_CLASSES], first)
    habit = habit_of(composer)
    return np.c_[own, *(around(own, reach) for reach in AROUND), *(around(sounding, reach) for reach in HARMONY),
                 around(x[first, SECONDS], PACE), np.full(len(first), np.nan if habit is None else habit)].astype(np.float32)


def wish_for_pedal(model, x, composer):
    """-1 to 1 per chord; above 0 most pianists hold it."""
    return 2 * model.predict_proba(foot_inputs(x, composer))[:, 1] - 1


def read(path):
    with open(path, "rb") as file:
        return pickle.load(file)
