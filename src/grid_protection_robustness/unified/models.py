"""Published model settings, applied to every task.

rf   RandomForestClassifier defaults (EUSIPCO); for localization RandomForestRegressor
     defaults with max_features="sqrt", the classifier's feature sampling.
mlp  DPSP settings from MODELS.json (a byte copy of the DPSP supplement's
     NOMINAL_MODELS.json): the classification MLP ("fc") for fd, fli and fc; the
     localization MLP ("fl") for fl.
"""

import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from .targets import REGRESSION

NOMINAL = json.loads(
    Path(__file__).with_name("MODELS.json").read_text()
)
SMOKE_TREES = 5


def make(model, task, seed, jobs=1, smoke=False):
    regression = task in REGRESSION
    if model == "rf":
        settings = {"n_jobs": jobs, "random_state": int(seed)}
        if regression:
            settings["max_features"] = "sqrt"
        if smoke:
            settings["n_estimators"] = SMOKE_TREES
        return (RandomForestRegressor if regression else RandomForestClassifier)(**settings)
    if model == "mlp":
        settings = dict(NOMINAL["fl" if regression else "fc"])
        settings["hidden_layer_sizes"] = tuple(settings["hidden_layer_sizes"])
        settings["random_state"] = int(seed)
        if smoke:
            settings.update(hidden_layer_sizes=(16,), max_iter=2)
        return (MLPRegressor if regression else MLPClassifier)(
            activation="relu", solver="adam", validation_fraction=0.1, **settings
        )
    raise ValueError(f"Unknown model {model}")
