#!/usr/bin/env python3
"""Imagine how a soloist would play a score, as if a recording had been measured.

Usage: imagine-soloist.py <model.pkl> <piano phrases.pt> <score.mscz|.mxl|.musicxml> <out stem> [--bpm N]
                          [--style normal|exaggerated|deadpan] [--contrast C] [--flat]
Writes <stem>.npz and <stem>.aligned.json, which match-soloist.py makes an instrument play.
--bpm counts quarters. --contrast widens every nuance: a model that hesitates plays flatter than people.
--flat plays what is written and nothing else.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

import soloist_model
from note_measures import HOP
from piano_model import load
from piano_score import SCORE_FIELDS, features
from soloist_score import COLUMN, read

STYLES, UNITS, SHAPE = soloist_model.data.STYLES, soloist_model.data.UNITS, soloist_model.data.SHAPE
LEAD = 0.5
GRACE_SECONDS = 0.09
SLIDE_SHARE = 0.05  # of the notes that could be slid into, how many are
SLIDE_SECONDS = 0.07  # the median of the romantic takes
ATTACK_DIP_DB = 9.0
USUAL_RATE = 5.8  # vibrato cycles per second


def widen(values, contrast):
    return values.mean() + (values - values.mean()) * contrast


def imagine(guess, table, beat, contrast):
    """Notes as align_notes.py would give them, with the join and the vibrato already decided."""
    size, pitch = len(table), table[:, COLUMN["pitch"]].astype(int)
    grace = table[:, COLUMN["grace"]] > 0
    tempo = gaussian_filter1d(widen(guess["tempo"], contrast), 1.0) / 2
    tempo -= np.median(tempo)
    steps = np.append(np.diff(table[:, 0]), table[-1, COLUMN["duration"]])
    seconds = np.where(grace, GRACE_SECONDS, steps * beat * 2 ** tempo)
    onsets = LEAD + np.concatenate([[0], np.cumsum(seconds)[:-1]])
    sounding = np.where(grace, GRACE_SECONDS, table[:, COLUMN["duration"]] * beat * 2 ** tempo)
    rest_after = np.append(table[1:, COLUMN["rest_before"]], 0) > 0.01
    step = np.abs(np.diff(pitch, prepend=pitch[0]))
    joins = np.where(guess["attack"] > 0.5, "attack", "slur").astype(object)
    joins[(step == 0) | (table[:, COLUMN["rest_before"]] > 0.01)] = "attack"
    joins[0] = "attack"
    could = (step > 1) & (joins == "slur") & ~grace
    if could.any():
        bar = np.quantile(guess["slide"][could], 1 - SLIDE_SHARE / could.mean()) if could.mean() > SLIDE_SHARE else -1
        joins[could & (guess["slide"] >= bar)] = "slide"
    level = widen(guess["level"], contrast) * UNITS["level"]
    notes = []
    for k in range(size):
        length = sounding[k] * (0.92 if rest_after[k] else 1.0)
        shape = np.array([guess[f"loudness{i}"][k] for i in range(SHAPE)]) * UNITS["loudness"] * contrast
        shake = np.clip([guess[f"vibrato{i}"][k] for i in range(SHAPE)], 0, None) * UNITS["vibrato"]
        notes.append({"score_pitch": int(pitch[k]), "onset": float(onsets[k]), "duration": float(max(length, 0.06)), "pitch": float(pitch[k]),
                      "join": str(joins[k]), "slid": joins[k] == "slide", "level": float(level[k]), "loudness_shape": shape.tolist(),
                      "vibrato_shape": (shake if length >= 0.3 else shake * 0).tolist(),
                      "vibrato_rate": float(np.clip(USUAL_RATE + guess["vibrato_rate"][k] * contrast, 4.8, 7.0))})
    return notes


def curves(notes):
    size = int((notes[-1]["onset"] + notes[-1]["duration"] + 0.6) / HOP)
    midi, loudness, voiced = np.full(size, float(notes[0]["score_pitch"])), np.full(size, -40.0), np.zeros(size, bool)
    places = (np.arange(SHAPE) + 0.5) / SHAPE
    phase = 0.0
    for before, note in zip([None, *notes], notes):
        start, end = int(note["onset"] / HOP), int((note["onset"] + note["duration"]) / HOP)
        end = max(end, start + 3)
        inside = (np.arange(end - start) + 0.5) / (end - start)
        turns = phase + np.cumsum(np.full(end - start, note["vibrato_rate"] * HOP))
        phase = turns[-1]
        depth = np.interp(inside, [0, *places, 1], [0, *note["vibrato_shape"], 0])
        midi[start:end] = note["score_pitch"] + depth / 100 * np.sin(2 * np.pi * turns)
        midi[end:] = note["score_pitch"]
        loudness[start:end] = note["level"] + np.interp(inside, places, note["loudness_shape"])
        voiced[start:end] = True
        if before and note["join"] == "slide":
            # the old finger travels over half of the way and the new one lands
            frames = int(SLIDE_SECONDS / HOP)
            way = note["score_pitch"] - before["score_pitch"]
            midi[start - frames:start] += 0.6 * way * np.linspace(0, 1, frames) ** 1.5
    loudness = gaussian_filter1d(np.interp(np.arange(size), np.flatnonzero(voiced), loudness[voiced]), 4)
    for note in notes:
        if note["join"] == "attack":
            at = int(note["onset"] / HOP)
            around = np.arange(max(0, at - 6), min(size, at + 7))
            loudness[around] -= ATTACK_DIP_DB * np.exp(-0.5 * ((around - at) / 2.5) ** 2)
    loudness[~voiced] -= 25
    return {"hop": HOP, "midi": midi, "periodicity": voiced.astype(float), "loudness": loudness, "voiced": voiced}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model"), parser.add_argument("waves"), parser.add_argument("score"), parser.add_argument("out")
    parser.add_argument("--bpm", type=float, default=84)
    parser.add_argument("--style", choices=STYLES, default="normal")
    parser.add_argument("--contrast", type=float, default=1.4)
    parser.add_argument("--flat", action="store_true")
    options = parser.parse_args()
    table, beat = read(options.score), 60 / options.bpm
    x = np.concatenate([features(table[:, :len(SCORE_FIELDS)], beat), table[:, len(SCORE_FIELDS):],
                        np.tile([options.style == s for s in STYLES], (len(table), 1))], 1).astype(np.float32)
    if options.flat:
        guess = {name: np.zeros(len(table)) for name in soloist_model.data.TARGETS}
        guess["attack"] = (table[:, COLUMN["slurred"]] == 0).astype(float)
    else:
        guess = soloist_model.predict(soloist_model.read(options.model), x, load(options.waves))
    notes = imagine(guess, table, beat, options.contrast)
    if options.flat:
        for note in notes:
            if note["join"] == "slide":
                note["join"], note["slid"] = "slur", False
    np.savez(f"{options.out}.npz", **curves(notes))
    with open(f"{options.out}.aligned.json", "w") as file:
        json.dump(notes, file)
    kinds = [note["join"] for note in notes]
    print(f"{options.out}: {len(notes)} notes, {notes[-1]['onset'] + notes[-1]['duration']:.0f} s,",
          ", ".join(f"{kinds.count(kind)} {kind}" for kind in ("attack", "slur", "slide")))


if __name__ == "__main__":
    main()
