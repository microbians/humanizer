"""Which notes sing and which accompany: how loud each note is against those around it, learnt from pianists.

The melody may be on top, in the bass or in the middle; long notes over quick figures, notes that move over
notes that repeat.
"""
import pickle

import numpy as np

from piano_score import SCORE_FIELDS, chord_index

FIELD = {name: k for k, name in enumerate(SCORE_FIELDS)}
AROUND = 1.0  # quarters to each side that a note is weighed against
WIDE = 2.0
MELODY, ACCOMPANIMENT = 16, -5  # velocity against the notes around, as pianists play a theme over turning figures
CONTRAST = 1.12  # the note model sets its voices a little closer together than pianists

# The softer a passage, the further pianists set its melody apart, most of all in a single line of broken chords:
# measured on unseen ASAP pieces, 1.27 of the learnt contrast when soft against 0.95 when loud; 1.12 and 0.98 in chords.
SOFTER_LINE, SOFTER_CHORDS = 0.013, 0.007  # log of the contrast per velocity under the mean of the piece
LINE, CHORDS = 1.3, 2.2  # notes struck together, on average
PASSAGE = 4.0  # quarters to each side
SOFTEST = 20
LINE_REACH = 8.0  # quarters
ENVELOPE = (0.5, 1, 4)


def neighbours(onsets, reach):
    return np.searchsorted(onsets, onsets - reach - 1e-3), np.searchsorted(onsets, onsets + reach + 1e-3)


def over_neighbours(table, values, quarters):
    """Values (per note) against the mean of the notes around, all voices together."""
    start, end = neighbours(table[:, 0], AROUND / quarters)
    total = np.insert(np.cumsum(values, dtype=float), 0, 0)
    return values - (total[end] - total[start]) / (end - start)


def until_passed(onset, pitch, strictly):
    """(quarters until a note goes above each one, or reaches it; by how much)"""
    wait, step, open_notes = np.full(len(pitch), LINE_REACH), np.zeros(len(pitch)), []
    for k in range(len(pitch)):
        while open_notes and onset[k] > onset[open_notes[-1]] + 1e-3 and (
                pitch[k] > pitch[open_notes[-1]] if strictly else pitch[k] >= pitch[open_notes[-1]]):
            j = open_notes.pop()
            wait[j], step[j] = min(onset[k] - onset[j], LINE_REACH), pitch[k] - pitch[j]
        open_notes.append(k)
    return wait, step


def line_inputs(table, quarters):
    """Whether each note belongs to the upper or lower line that broken chords draw, and how that line moves."""
    onset, pitch, staff = table[:, 0] * quarters, table[:, 2].astype(float), table[:, 3]
    log, columns = lambda wait: np.log2(wait + 0.05), []
    for side in (1, -1):
        (after, up), (before, down) = until_passed(onset, side * pitch, True), until_passed(-onset[::-1], side * pitch[::-1], True)
        same_after, same_before = until_passed(onset, side * pitch, False)[0], until_passed(-onset[::-1], side * pitch[::-1], False)[0]
        columns += [log(after), log(before[::-1]), log(np.minimum(after, before[::-1])), up, down[::-1], log(same_after), log(same_before[::-1])]
    for reach in ENVELOPE:
        start, end = neighbours(onset, reach)
        columns += [np.array([pitch[a:b].max() for a, b in zip(start, end)]) - pitch,
                    pitch - np.array([pitch[a:b].min() for a, b in zip(start, end)]), (end - start) / reach]
    steps = np.zeros((len(table), 8))
    for hand in np.unique(staff):
        mine = np.flatnonzero(staff == hand)
        for column, away in enumerate((1, 2, 3, -1, -2, -3)):
            steps[mine, column] = pitch[mine[np.clip(np.arange(len(mine)) + away, 0, len(mine) - 1)]] - pitch[mine]
        steps[mine, 6] = np.diff(onset[mine], append=onset[mine][-1] + 1)
        steps[mine, 7] = np.diff(onset[mine], prepend=onset[mine][0] - 1)
    return np.c_[np.array(columns).T, steps]


def contrast(table, velocity, quarters):
    """How far each passage sets its voices apart, 1 as learnt; velocity in TARGETS units."""
    start, end = neighbours(table[:, 0], PASSAGE / quarters)
    mean = lambda values: np.diff(np.insert(np.cumsum(values, dtype=float), 0, 0)[np.stack([start, end])], axis=0)[0] / (end - start)
    _, chord = chord_index(table[:, 0])
    line = np.clip((CHORDS - mean(np.bincount(chord)[chord])) / (CHORDS - LINE), 0, 1)
    under = np.clip((velocity.mean() - mean(velocity)) * 16, -SOFTEST, SOFTEST)
    return np.exp((SOFTER_CHORDS + (SOFTER_LINE - SOFTER_CHORDS) * line) * under)


def note_inputs(table, quarters):
    onset, length, pitch, staff = table[:, 0], table[:, 1] * quarters, table[:, 2], table[:, 3]
    _, chord = chord_index(onset)
    start, end = neighbours(onset, WIDE / quarters)
    high, low = np.full(chord[-1] + 1, -np.inf), np.full(chord[-1] + 1, np.inf)
    np.maximum.at(high, chord, pitch), np.minimum.at(low, chord, pitch)
    rows = np.zeros((len(table), 22), np.float32)
    last = {}
    for k in range(len(table)):
        a, b = start[k], end[k]
        near_pitch, near_length, near_staff = pitch[a:b], length[a:b], staff[a:b]
        mine = near_staff == staff[k]
        others = ~mine
        same_kind = np.abs(np.log2(np.maximum(near_length, 0.03) / max(length[k], 0.03))) < 0.5
        kind = near_pitch[same_kind]
        rows[k, :18] = (
            np.log2(max(length[k], 0.03)), np.log2(max(length[k], 0.03) / max(np.median(near_length), 0.03)),
            (near_length < 0.9 * length[k]).mean(), (near_length > 1.1 * length[k]).mean(),
            (near_pitch == pitch[k]).mean(), (near_pitch < pitch[k]).mean(), (near_pitch > pitch[k]).mean(),
            near_pitch.max() - pitch[k], pitch[k] - near_pitch.min(), mine.mean(),
            pitch[k] - near_pitch[mine].mean(), pitch[k] - near_pitch[others].mean() if others.any() else 0,
            np.log2(max(length[k], 0.03) / max(np.median(near_length[others]), 0.03)) if others.any() else 0,
            len(np.unique(kind)) / len(kind), kind.max() - pitch[k], np.log2(b - a), same_kind.mean(),
            pitch[k] - last.get(staff[k], pitch[k]))
        last[staff[k]] = pitch[k]
    rows[:, 18], rows[:, 19] = high[chord] - pitch, pitch - low[chord]
    rows[:, 20], rows[:, 21] = pitch, staff
    marks = table[:, [FIELD[n] for n in ("downbeat", "on_beat", "dynamic", "accent", "staccato", "tenuto", "measure_phase")]]
    return np.c_[rows, np.bincount(chord)[chord], marks, line_inputs(table, quarters)].astype(np.float32)


def bring_out(model, table, velocity, quarters, own=0.4):
    """Velocity to add to every note, in TARGETS units, so that what sings is heard over what accompanies."""
    guess = model.predict(note_inputs(table, quarters)) / 16
    done = over_neighbours(table, velocity, quarters)
    both = guess + own * (done - done.mean())
    wanted = (both - both.mean()) * CONTRAST * max(guess.std(), done.std()) / max(both.std(), 1e-6)
    return wanted * contrast(table, velocity, quarters) - done


def sing(table, velocity, quarters, begin, end, who):
    """Velocity to add between two beats where the user says who has the melody: "right", "left" or "long" notes."""
    inside = (table[:, 0] >= begin - 1e-3) & (table[:, 0] < end - 1e-3)
    length = table[:, 1]
    melody = inside & {"right": table[:, 3] == 1, "left": table[:, 3] == 2,
                       "long": length > 1.5 * np.median(length[inside]) if inside.any() else inside}[who]
    done, change = over_neighbours(table, velocity, quarters) * 16, np.zeros(len(table))
    change[melody] = np.maximum(MELODY - done[melody], 0)
    change[inside & ~melody] = np.minimum(ACCOMPANIMENT - done[inside & ~melody], 0)
    return change / 16


def read(path):
    with open(path, "rb") as file:
        return pickle.load(file)
