"""What is measured on one note and on the join between two, whichever way their limits were found."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

HOP = 0.01  # seconds between curve frames
VIBRATO_HZ = (4.0, 9.0)
MIN_VIBRATO_SECONDS = 0.35
MIN_VIBRATO_CENTS = 6
SLIDE_SECONDS = 0.055  # slower than this from pitch to pitch is heard as a slide
SLIDE_FRAMES = 4  # and it has to be heard on the way, not only leave and arrive
SILENCE_SECONDS = 0.06  # a longer gap between two notes separates them
ATTACK_DIP_DB = -6.0  # a deeper dip between two notes is a new bow stroke, or a new breath


def measure_vibrato(cents):
    """Rate in Hz and half peak-to-peak extent in cents; zeros when there is none."""
    if len(cents) * HOP < MIN_VIBRATO_SECONDS:
        return 0.0, 0.0
    trim = len(cents) // 10
    body = cents[trim:len(cents) - trim]
    x = np.arange(len(body))
    body = body - np.polyval(np.polyfit(x, body, 2), x)
    window = np.hanning(len(body))
    size = 4096
    spectrum = np.abs(np.fft.rfft(body * window, size)) * 2 / window.sum()
    rates = np.fft.rfftfreq(size, HOP)
    band = (rates >= VIBRATO_HZ[0]) & (rates <= VIBRATO_HZ[1])
    peak = np.argmax(np.where(band, spectrum, 0))
    outside = spectrum[(rates > 1.5) & ~band].max(initial=0)
    if spectrum[peak] < max(MIN_VIBRATO_CENTS, outside):
        return 0.0, 0.0
    return float(rates[peak]), float(spectrum[peak])


def describe_note(midi, loudness, start, end):
    center = float(np.median(midi[start:end]))
    rate, extent = measure_vibrato((midi[start:end] - center) * 100)
    level = loudness[start:end]
    return {
        "onset": round(start * HOP, 3), "duration": round((end - start) * HOP, 3),
        "pitch": round(center, 2), "loudness": round(float(np.percentile(level, 75)), 2),
        "peak_position": round(float(np.argmax(level) / len(level)), 2),
        "vibrato_rate": round(rate, 2), "vibrato_cents": round(extent, 1)}


def arrival(midi, onset, before, after, reach=0.30):
    """(seconds from leaving one pitch to reaching the next, moment it is reached), NaN when it cannot be told."""
    start, end = max(0, int((onset - reach) / HOP)), min(len(midi), int((onset + reach) / HOP))
    if abs(after - before) < 0.5 or end - start < 5:
        return np.nan, np.nan
    travelled = (midi[start:end] - before) / (after - before)
    there = (travelled > 0.8) & (travelled < 1.3)
    held = np.flatnonzero(there[:-2] & there[1:-1] & there[2:])
    held = held[held >= np.argmin(np.abs(np.arange(start, end) * HOP - onset + reach * 0.6))]
    if not len(held):
        return np.nan, np.nan
    left = np.flatnonzero(np.abs(travelled[:held[0]]) < 0.2)
    slide = (held[0] - left[-1]) * HOP if len(left) else np.nan
    return slide, (start + held[0]) * HOP


def settle_onsets(midi, notes):
    """Move each onset to where the pitch really arrives; the alignment misses some by over a tenth of a second."""
    for note, following in zip(notes, notes[1:]):
        _, reached = arrival(midi, following["onset"], note["pitch"], following["pitch"])
        if abs(reached - following["onset"]) > 0.05 and note["onset"] + 0.05 < reached < following["onset"] + following["duration"] - 0.05:
            touching = following["onset"] - note["onset"] - note["duration"] < 0.03
            following["duration"] += following["onset"] - reached
            following["onset"] = reached
            if touching or note["onset"] + note["duration"] > reached:
                note["duration"] = reached - note["onset"]


def heard_on_the_way(midi, moment, before, after, reach=0.20):
    """Frames spent between two pitches around the moment the second one is reached."""
    travelled = (midi[max(0, int((moment - reach) / HOP)):int(moment / HOP) + 1] - before) / (after - before)
    return int(((travelled > 0.15) & (travelled < 0.85)).sum())


def join_dip(loudness, onset):
    """dB that the sound falls between two notes."""
    level = lambda a, b: loudness[max(0, int((onset + a) / HOP)):int((onset + b) / HOP)]
    return float(level(-0.08, 0.08).min() - min(np.median(level(-0.30, -0.08)), np.median(level(0.08, 0.30))))


def describe_join(midi, loudness, note, following):
    """How a player goes from one note to the next: "slide", "slur" or "attack"."""
    onset, step = following["onset"], abs(following["score_pitch"] - note["score_pitch"])
    dip = join_dip(loudness, onset)
    silent = onset - note["onset"] - note["duration"] > SILENCE_SECONDS
    if silent or step == 0:
        return "attack"
    slide, moment = arrival(midi, onset, note["pitch"], following["pitch"])
    if step > 1 and slide >= SLIDE_SECONDS and dip > 1.5 * ATTACK_DIP_DB \
            and heard_on_the_way(midi, moment, note["pitch"], following["pitch"]) >= SLIDE_FRAMES:
        return "slide"
    return "attack" if dip < ATTACK_DIP_DB else "slur"


def fine_pitch(audio, sample_rate, midi, notes):
    """Pitch curve with its small movements right: a search around each written note, where a tracker cannot jump away.

    Between notes, and where the search hears nothing, the given curve stays.
    """
    import librosa
    step, fine = int(round(sample_rate * HOP)), midi.copy()
    for note in notes:
        centre = librosa.midi_to_hz(note["score_pitch"])
        start, end = int(note["onset"] / HOP), min(len(midi), int((note["onset"] + note["duration"]) / HOP))
        if end - start < 10:
            continue
        sound = audio[max(0, start * step - 512):end * step + 512]
        found, _, _ = librosa.pyin(sound, sr=sample_rate, fmin=centre * 0.87, fmax=centre * 1.15, frame_length=1024,
                                   hop_length=step, resolution=0.03, center=False)
        found = librosa.hz_to_midi(found[:end - start])
        heard = np.flatnonzero(~np.isnan(found))
        fine[start + heard] = found[heard]
    return fine


def vibrato_depth(midi, notes):
    """Cents of vibrato at every frame: when it starts inside each note and how it grows."""
    depth = np.zeros(len(midi))
    band = butter(2, VIBRATO_HZ, "bandpass", fs=1 / HOP, output="sos")
    for note in notes:
        start, end = int((note["onset"] + 0.04) / HOP), min(len(midi), int((note["onset"] + note["duration"] - 0.03) / HOP))
        if (end - start) * HOP < MIN_VIBRATO_SECONDS:
            continue
        cents = (midi[start:end] - np.median(midi[start:end])) * 100
        wave = sosfiltfilt(band, np.clip(cents, -80, 80), padlen=min(30, end - start - 1))
        depth[start:end] = gaussian_filter1d(np.abs(hilbert(wave)), 6)
    return depth
