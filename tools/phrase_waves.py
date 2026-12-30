"""The slow waves of a performance: rubato that yields and recovers, loudness that swells and relaxes.

One token per beat. The waves are split off from the note detail, so one model can shape whole
phrases while another one shapes notes.
"""
import numpy as np

WAVE_SECONDS = 1.0  # smoothing width: anything quicker belongs to the notes
COLUMN = {"pitch": 0, "chroma": 1, "bottom": 14, "after": 20, "beat_seconds": 23, "phase_sin": 24, "phase_cos": 25}  # places in piano_score.features
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])  # Krumhansl key profiles
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
KEY_BEATS = 12  # smoothing width when listening for the key
PHRASE_BARS = (2, 4, 8, 16)


def note_beats(x):
    """Beat position of every note, rebuilt from the gaps between chords."""
    first = x[:, COLUMN["bottom"]] > 0.5
    first[0] = True
    chord = np.cumsum(first) - 1
    gaps = 2.0 ** x[first, COLUMN["after"]].astype(np.float64)
    return np.insert(np.cumsum(gaps[:-1]), 0, 0)[chord], chord, gaps


def smooth(values, width):
    """Gaussian smoothing of (tokens, channels), ignoring NaN."""
    reach = int(np.ceil(width * 3))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    known = ~np.isnan(values)
    padded = np.pad(np.where(known, values, 0), ((reach, reach), (0, 0)))
    weight = np.pad(known.astype(float), ((reach, reach), (0, 0)))
    roll = lambda a: np.stack([np.convolve(a[:, k], kernel, "valid") for k in range(a.shape[1])], 1)
    return roll(padded) / np.maximum(roll(weight), 1e-6)


def harmony(chroma, bass):
    """Per beat: notes and bass counted from the tonic of the moment, minor or major, and how much is changing."""
    profiles = np.stack([np.roll(shape, k) for shape in (MAJOR, MINOR) for k in range(12)])
    profiles = (profiles - profiles.mean(1, keepdims=True)) / profiles.std(1, keepdims=True)
    around = smooth(chroma, KEY_BEATS)
    around = (around - around.mean(1, keepdims=True)) / (around.std(1, keepdims=True) + 1e-6)
    key = (around @ profiles.T).argmax(1)
    turn = (np.arange(12)[None] + (key % 12)[:, None]) % 12
    share = chroma / np.maximum(chroma.sum(1, keepdims=True), 1e-6)
    change = []
    for reach in (2, 8, 16):  # beats compared before and after: chord, bar and section changes
        total = np.cumsum(np.pad(share, ((reach + 1, reach), (0, 0)), mode="edge"), 0)
        here = np.arange(len(share)) + reach
        before, after = total[here] - total[here - reach], total[here + reach] - total[here]
        cosine = (before * after).sum(1) / np.maximum(np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1e-6)
        change.append(1 - cosine)
    return np.c_[np.take_along_axis(share, turn, 1), np.take_along_axis(bass, turn, 1), key >= 12, np.stack(change, 1)]


def bars(x, slot, size):
    """Per beat: place within groups of 2, 4, 8 and 16 bars."""
    phase = np.arctan2(x[:, COLUMN["phase_sin"]], x[:, COLUMN["phase_cos"]]) / (2 * np.pi) % 1
    phase[phase > 0.995] = 0
    bar = np.insert(np.cumsum(np.diff(phase) < -1e-3), 0, 0) + phase
    place = np.interp(np.arange(size), slot, bar)
    return np.concatenate([[np.sin(2 * np.pi * place / n), np.cos(2 * np.pi * place / n)] for n in PHRASE_BARS]).T


def beat_tokens(x):
    """What the wave model reads: (tokens, beat of each note). Averages, peaks, harmony and phrase place per beat."""
    beats, _, _ = note_beats(x)
    slot = np.floor(beats + 1e-3).astype(int)
    size = slot[-1] + 1
    count = np.bincount(slot, minlength=size)[:, None]
    mean = np.stack([np.bincount(slot, x[:, k], size) for k in range(x.shape[1])], 1) / np.maximum(count, 1)
    peak, floor = np.full(size, -np.inf), np.full(size, np.inf)
    np.maximum.at(peak, slot, x[:, 0])
    np.minimum.at(floor, slot, x[:, 0])
    silent = count[:, 0] == 0
    peak[silent], floor[silent] = 0, 0
    first = COLUMN["chroma"]
    bass = np.zeros((size, 12))
    low = x[:, COLUMN["pitch"]] <= floor[slot] + 1e-3
    np.maximum.at(bass, slot[low], x[low, first:first + 12])
    chords = harmony(mean[:, first:first + 12], bass)
    contour = np.stack([peak, floor], 1)
    moves = np.concatenate([contour - smooth(contour, 4), np.diff(contour, axis=0, append=contour[-1:])], 1)
    place = np.linspace(0, 1, size)
    return np.c_[mean, peak, floor, np.log2(count + 1), silent, place, place > 0.97,
                 chords, bars(x, slot, size), moves].astype(np.float32), beats


def measure_waves(x, y):
    """(tokens, 2): smooth tempo and loudness, in the units of TARGETS tempo and velocity."""
    beats, chord, gaps = note_beats(x)
    size = int(np.floor(beats[-1] + 1e-3)) + 1
    slot = np.floor(beats + 1e-3).astype(int)
    first = np.insert(np.flatnonzero(np.diff(chord)) + 1, 0, 0)
    y = y.astype(np.float64)
    tempo = np.array([np.nanmean(part) if not np.isnan(part).all() else np.nan for part in np.split(y[:, 1], first[1:])])
    known = ~np.isnan(tempo)
    spent = np.bincount(slot[first][known], (2.0 ** (tempo / 2) * gaps)[known], size)  # real time against written time
    written = np.bincount(slot[first][known], gaps[known], size)
    heard = ~np.isnan(y[:, 0])
    notes = np.bincount(slot[heard], minlength=size)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.stack([2 * np.log2(spent / written), np.bincount(slot[heard], y[heard, 0], size) / notes], 1)
    raw[~np.isfinite(raw)] = np.nan
    return smooth(raw, wave_width(x)).astype(np.float32)


def wave_width(x):
    return max(0.75, WAVE_SECONDS / 2.0 ** float(x[0, COLUMN["beat_seconds"]]))


def waves_at_notes(waves, beats):
    """Read the waves at every note, flowing from one beat centre to the next."""
    centre = np.arange(len(waves)) + 0.5
    return np.stack([np.interp(beats, centre, waves[:, k]) for k in range(2)], 1).astype(np.float32)
