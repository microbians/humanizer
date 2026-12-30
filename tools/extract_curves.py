#!/usr/bin/env python3
"""Measure how a monophonic recording was played: pitch, loudness, notes, vibrato.

Usage: extract_curves.py <out-dir> <audio-file> ...
Writes <out-dir>/<stem>.npz (curves every HOP seconds) and <stem>.notes.json.
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import penn
import torch
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from note_measures import HOP, describe_note

FFT_SIZE = 2048
PITCH_BATCH_FRAMES = 32  # PENN needs ~20 MB per frame: 32 peaks at 1.2 GB, 2048 would need ~40 GB
VOICED_PERIODICITY = 0.25
GATE_BELOW_PEAK_DB = 45
MIN_NOTE_SECONDS = 0.06
PITCH_SMOOTHING_SECONDS = 0.21  # longer than one vibrato cycle, so vibrato does not split notes
PITCH_STEP_SEMITONES = 0.6
REATTACK_DIP_DB = 5


def pitch_curve(audio, sample_rate, fmin, fmax):
    audio = audio * (0.7 / max(np.abs(audio).max(), 1e-6)).astype(np.float32)  # quiet sound makes the tracker jump octaves
    pitch, periodicity = penn.from_audio(
        torch.from_numpy(audio)[None], sample_rate, hopsize=HOP, fmin=fmin, fmax=fmax,
        batch_size=PITCH_BATCH_FRAMES, center="half-hop")
    return librosa.hz_to_midi(pitch[0].numpy()), periodicity[0].numpy()


def loudness_curve(audio, sample_rate, frames):
    """A-weighted level in dB, sampled at the centre of each hop."""
    times = (np.arange(frames) + 0.5) * HOP
    hop = int(round(sample_rate * HOP / 2))
    power = np.abs(librosa.stft(audio, n_fft=FFT_SIZE, hop_length=hop)) ** 2
    weights = librosa.db_to_power(librosa.A_weighting(librosa.fft_frequencies(sr=sample_rate, n_fft=FFT_SIZE)))
    level = librosa.power_to_db(weights @ power, ref=1.0, amin=1e-12, top_db=None)
    return np.interp(times, np.arange(len(level)) * hop / sample_rate, level)


def segment_notes(midi, voiced, loudness):
    """Frame ranges of single notes: split on silence, pitch steps and re-attacks."""
    smooth = median_filter(midi, int(round(PITCH_SMOOTHING_SECONDS / HOP)) | 1)
    reach = int(round(0.04 / HOP))
    step = np.zeros(len(midi))
    step[reach:-reach] = np.abs(smooth[2 * reach:] - smooth[:-2 * reach])
    changes, _ = find_peaks(step, height=PITCH_STEP_SEMITONES, distance=int(MIN_NOTE_SECONDS / HOP), plateau_size=1)
    dips, _ = find_peaks(-loudness, prominence=REATTACK_DIP_DB, distance=int(MIN_NOTE_SECONDS / HOP))
    edges = np.flatnonzero(np.diff(voiced.astype(int))) + 1
    cuts = np.unique(np.concatenate([[0], edges, changes, dips, [len(midi)]]))
    minimum = int(round(MIN_NOTE_SECONDS / HOP))
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b - a >= minimum and voiced[a:b].mean() > 0.7]


def extract(path, fmin=180.0, fmax=3600.0):
    audio, sample_rate = librosa.load(path, sr=None, mono=True)
    midi, periodicity = pitch_curve(audio, sample_rate, fmin, fmax)
    loudness = loudness_curve(audio, sample_rate, len(midi))
    voiced = (periodicity > VOICED_PERIODICITY) & (loudness > np.percentile(loudness, 99) - GATE_BELOW_PEAK_DB)
    notes = [describe_note(midi, loudness, start, end) for start, end in segment_notes(midi, voiced, loudness)]
    return {"midi": midi, "periodicity": periodicity, "loudness": loudness, "voiced": voiced}, notes


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        path = Path(name)
        curves, notes = extract(path)
        np.savez_compressed(out / f"{path.stem}.npz", hop=HOP, **curves)
        (out / f"{path.stem}.notes.json").write_text(json.dumps(notes, indent=1) + "\n")
        print(f"{path.stem}: {len(notes)} notes, {len(curves['midi']) * HOP:.1f} s", flush=True)


if __name__ == "__main__":
    main()
