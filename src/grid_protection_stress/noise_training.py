"""Episode-disjoint training primitives for the exploratory noise pilot.

This path deliberately does not alter the archived DPSP training procedure.
"""

from __future__ import annotations

import copy

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler


def grouped_inner_split(groups, *, seed=42, validation_fraction=0.1):
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(np.unique(groups)) < 2:
        raise ValueError("at least two episode groups are required")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=validation_fraction,
                                       random_state=seed).split(groups, groups=groups))
    if np.intersect1d(groups[train], groups[val]).size:
        raise AssertionError("episode leakage")
    return train, val


def fit_grouped(x_train, y_train, x_val, y_val, *, task, seed=42,
                max_epochs=2000, patience=20, hidden_layers=None):
    """Fit fresh MLP using explicit held-out validation and training-only scaling.

    Classification follows the archived classifier's default architecture;
    localization uses the archived regressor architecture and learning rate.
    Validation uses macro F1 or negative MAE, respectively; this differs from
    the historical regressor's built-in random-window early stopping.
    """
    x_train, x_val = np.asarray(x_train), np.asarray(x_val)
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    if x_train.ndim < 2 or x_val.ndim != x_train.ndim or x_train.shape[1:] != x_val.shape[1:]:
        raise ValueError("train and validation feature shapes must match")
    if len(x_train) != len(y_train) or len(x_val) != len(y_val) or not len(x_train) or not len(x_val):
        raise ValueError("train and validation arrays must be nonempty and aligned")
    if max_epochs < 1 or patience < 1 or not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("invalid training inputs")
    x_train = x_train.reshape(len(x_train), -1)
    x_val = x_val.reshape(len(x_val), -1)
    scaler = StandardScaler().fit(x_train)
    a, b = scaler.transform(x_train), scaler.transform(x_val)
    if task == "fc":
        model = MLPClassifier(hidden_layer_sizes=hidden_layers or (100,), random_state=seed,
                              max_iter=1, early_stopping=False)
        classes = np.unique(y_train)
        if len(classes) < 2:
            raise ValueError("classification training needs at least two classes")
    elif task == "fl":
        model = MLPRegressor(hidden_layer_sizes=hidden_layers or (511, 309),
                             learning_rate_init=0.000138, random_state=seed,
                             max_iter=1, early_stopping=False)
    else:
        raise ValueError("task must be fc or fl")
    best, best_score, best_epoch, wait = None, -np.inf, 0, 0
    for epoch in range(1, max_epochs + 1):
        if task == "fc":
            model.partial_fit(a, y_train, classes=classes)
            score = f1_score(y_val, model.predict(b), average="macro", zero_division=0)
        else:
            model.partial_fit(a, y_train)
            score = -mean_absolute_error(y_val, model.predict(b))
        if score > best_score:
            best, best_score, best_epoch, wait = copy.deepcopy(model), float(score), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return scaler, best, {"best_epoch": best_epoch, "epochs": epoch,
                          "validation_score": best_score, "task": task}
