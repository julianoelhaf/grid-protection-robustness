"""Two independent trip rules with the same causal adapter."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rms(window):
    return np.sqrt(np.mean(np.square(window, dtype=np.float64), axis=0))


class CurrentPickup:
    name = "current_pickup"

    def __init__(self, pickup_a):
        self.pickup_a = pickup_a

    def reset_episode(self):
        pass

    def decide(self, window):
        return bool(rms(window[:, :3]).max() >= self.pickup_a)

    def settings(self):
        return {"pickup_a_rms": self.pickup_a}


class LearnedDetector:
    name = "learned_detector"

    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=500))

    def fit(self, examples, targets):
        self.model.fit(examples, targets)

    def reset_episode(self):
        pass

    def decide(self, window):
        return bool(self.model.predict(rms(window)[None, :])[0])

    def settings(self):
        scaler = self.model.named_steps["standardscaler"]
        model = self.model.named_steps["logisticregression"]
        return {
            "features": "per-channel RMS in current-first order",
            "solver": model.solver,
            "max_iter": model.max_iter,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]),
        }


def iter_decisions(algorithm, windows):
    """Reset the detector and yield assertions on the causal sample clock."""
    algorithm.reset_episode()
    for decision_sample, window in windows:
        yield decision_sample, bool(algorithm.decide(window))


def first_trip(algorithm, windows):
    """Return the first assertion sample, stopping replay at that decision."""
    return next((sample for sample, asserted in iter_decisions(algorithm, windows) if asserted), None)
