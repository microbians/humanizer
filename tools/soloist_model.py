"""What a soloist would do with every note of a score, learnt from described takes."""
import importlib
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from phrase_waves import beat_tokens, waves_at_notes
from piano_model import improvise, load

data = importlib.import_module("build-soloist-data")
PIANO_INPUTS = 46  # how many of the inputs come from piano_score.features
NEIGHBOURS = (-4, -3, -2, -1, 1, 2, 3, 4)
NEIGHBOUR_COLUMNS = (0, 15, 16, 17, 18, 19, 20, 21, 46, 47, 48, 49)
IMAGINED = 6  # piano performances averaged into the phrase waves
BACH_WEIGHT = 0.15  # many quick notes of another style


def inputs(x, waves_model):
    """The features of one piece with those of its neighbours and the phrase waves a pianist would make."""
    tokens, beats = beat_tokens(x[:, :PIANO_INPUTS])
    waves = np.mean([improvise(waves_model, tokens, seed=k, steps=16) for k in range(IMAGINED)], 0)
    at = [np.clip(np.arange(len(x)) + reach, 0, len(x) - 1) for reach in NEIGHBOURS]
    return np.concatenate([x, *(x[rows][:, NEIGHBOUR_COLUMNS] for rows in at), waves_at_notes(waves, beats)], 1)


def train(path, waves_path, without=()):
    """One regressor per target. `without`: pieces kept aside to be judged on."""
    stored, waves_model = dict(np.load(path)), load(waves_path)
    spans = list(zip(stored["start"], stored["start"][1:]))
    used = [k for k, (_, piece, _) in enumerate(stored["takes"]) if piece not in without]
    x = np.concatenate([inputs(stored["x"][slice(*spans[k])], waves_model) for k in used])
    y = np.concatenate([stored["y"][slice(*spans[k])] for k in used])
    weight = np.concatenate([np.full(spans[k][1] - spans[k][0], BACH_WEIGHT if stored["takes"][k][2] == "bach" else 1.0) for k in used])
    models, spread = [], []
    for column in range(y.shape[1]):
        known = ~np.isnan(y[:, column])
        model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=30, l2_regularization=5)
        models.append(model.fit(x[known], y[known, column], sample_weight=weight[known]))
        spread.append(float(np.sqrt(np.cov(y[known, column], aweights=weight[known]))))
    return {"models": models, "spread": spread, "targets": data.TARGETS, "without": tuple(without)}


def save(model, path):
    with open(path, "wb") as file:
        pickle.dump(model, file)


def read(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def predict(model, x, waves_model):
    """{target: value per note}"""
    x = inputs(x, waves_model)
    return {name: regressor.predict(x) for name, regressor in zip(model["targets"], model["models"])}
