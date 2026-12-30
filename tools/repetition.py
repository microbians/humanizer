"""Phrases said again right away: the same rhythm and the same melodic drawing, whatever the exact notes.

Pianists never say them twice alike: they grow, or fade like an echo. The model learns which from how the
phrase moves and what surrounds it.
"""
import pickle

import numpy as np

from piano_score import SCORE_FIELDS, chord_index

DOWNBEAT = SCORE_FIELDS.index("downbeat")
BARS = (4, 2, 1)  # lengths of the phrase looked for, the longest first
SAME_RHYTHM, SAME_DRAWING = 0.8, 0.8
FEWEST, MOST_TIMES = 5, 8  # chords in a phrase; a figure repeated more often is an accompaniment


def find_repeats(table):
    """[(beats where each time starts, beats it lasts, semitones of every time against the first)], none overlapping."""
    onsets, chord = chord_index(table[:, 0])
    top = np.full(len(onsets), -np.inf)
    np.maximum.at(top, chord, table[:, 2])
    bars = np.unique(table[table[:, DOWNBEAT] > 0, 0])
    if len(bars) < 4:
        return []
    bar = float(np.median(np.diff(bars)))
    starts = np.unique(np.round(np.concatenate([bars, bars + bar / 2]), 3))  # phrases may start in the middle of the bar

    def phrase(begin, length):
        a, b = np.searchsorted(onsets, [begin - 1e-3, begin + length - 1e-3])
        return np.round(onsets[a:b] - begin, 2), top[a:b]

    def alike(one, other):
        shared, i, j = np.intersect1d(one[0], other[0], return_indices=True)
        if len(shared) < FEWEST or len(shared) < SAME_RHYTHM * max(len(one[0]), len(other[0])):
            return None
        first, second = one[1][i], other[1][j]
        if first.std() < 1 or second.std() < 1 or np.corrcoef(first, second)[0, 1] < SAME_DRAWING:
            return None
        return float(np.median(second - first))

    found, taken = [], np.zeros(len(onsets), bool)
    for bars_long in BARS:
        length = bars_long * bar
        for begin in starts:
            times, moved, one = [begin], [0.0], phrase(begin, length)
            if len(one[0]) < FEWEST:
                continue
            while True:
                shift = alike(one, phrase(times[-1] + length, length))
                if shift is None:
                    break
                times.append(times[-1] + length), moved.append(shift)
            a, b = np.searchsorted(onsets, [begin - 1e-3, times[-1] + length - 1e-3])
            if 2 <= len(times) <= MOST_TIMES and not taken[a:b].any():
                inner = bars_long > 1 and alike(phrase(begin, bar), phrase(begin + bar, bar)) is not None
                if inner:  # it is a shorter phrase said more times
                    continue
                taken[a:b] = True
                found.append((np.array(times), length, np.array(moved)))
    return sorted(found, key=lambda chain: chain[0][0])


FIELD = {name: k for k, name in enumerate(SCORE_FIELDS)}


def describe(table, begin, end):
    part = table[(table[:, 0] >= begin - 1e-3) & (table[:, 0] < end - 1e-3)]
    if not len(part):
        return np.zeros(9)
    beats = max(end - begin, 1e-3)
    slope = np.polyfit(part[:, 0] - begin, part[:, 2], 1)[0] * beats if np.ptp(part[:, 0]) > 0 else 0
    return np.array([part[:, 2].mean(), part[:, 2].max(), part[:, 2].min(), np.log2(len(part) / beats), part[:, FIELD["dynamic"]].mean(),
                     part[:, FIELD["hairpin"]].mean(), part[:, FIELD["accent"]].mean(), part[:, FIELD["staccato"]].mean(), slope])


def pair_inputs(table, chain, beat_seconds):
    """One row for every time the phrase is said again, comparing it with the time before."""
    times, length, moved = chain
    each = [describe(table, t, t + length) for t in times]
    before, after = describe(table, times[0] - length, times[0]), describe(table, times[-1] + length, times[-1] + 2 * length)
    later = describe(table, times[-1] + length, times[-1] + 5 * length)
    last = len(times) - 1
    rows = []
    for k in range(1, len(times)):
        near = table[(table[:, 0] >= times[k] - 1e-3) & (table[:, 0] < times[k] + length - 1e-3)]
        old = table[(table[:, 0] >= times[k - 1] - 1e-3) & (table[:, 0] < times[k - 1] + length - 1e-3)]
        new = {(round(float(r[0] - times[k]), 2), int(r[2])) for r in near}
        past = {(round(float(r[0] - times[k - 1]), 2), int(r[2])) for r in old}
        rows.append(np.r_[each[k] - each[k - 1], moved[k] - moved[k - 1], len(new & past) / max(len(new | past), 1), each[k], after - each[k],
                          later - each[k], each[0] - before, k, last - k, last, np.log2(length), np.log2(length * beat_seconds),
                          times[k] / max(table[-1, 0], 1), moved[-1] - moved[k]])
    return np.array(rows, np.float32)


def means(table, chain, values):
    """Mean of the values (per note) every time the phrase is said."""
    times, length, _ = chain
    return np.array([values[(table[:, 0] >= t - 1e-3) & (table[:, 0] < t + length - 1e-3)].mean() for t in times])


STRETCH = 2.0  # the model hesitates: its steps are a third of the pianists'
OWN = 0.4  # how much of the difference already played is kept


def tell_apart(model, table, velocity, beat_seconds):
    """Velocity to add to every note, in TARGETS units, so that no repetition is a copy of the one before."""
    louder = np.zeros(len(table))
    for chain in find_repeats(table):
        times, length, _ = chain
        now = means(table, chain, velocity)
        steps = STRETCH * (model.predict(pair_inputs(table, chain, beat_seconds)) / 16 + OWN * np.diff(now))
        wanted = np.insert(np.cumsum(steps), 0, 0)
        for start, change in zip(times, (wanted - wanted.mean()) - (now - now.mean())):
            louder[(table[:, 0] >= start - 1e-3) & (table[:, 0] < start + length - 1e-3)] += change
    return louder


def read(path):
    with open(path, "rb") as file:
        return pickle.load(file)
