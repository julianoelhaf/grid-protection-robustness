"""Deterministic episode-level measurement stresses."""

import hashlib

import numpy as np


CONDITIONS = ("clean", "l1_current_dropout", "measurement_gap", "additive_noise")


def stressed_signals(signal, sample_id, plan, *, gap_start_sample=None):
    for condition in plan.conditions:
        if condition == "clean":
            yield condition, signal
            continue
        if condition == "l1_current_dropout":
            stressed = signal.copy()
            stressed[:, 0] = 0
        elif condition == "measurement_gap":
            stressed = signal.copy()
            gap_start = plan.gap_start_sample if gap_start_sample is None else gap_start_sample
            start = gap_start - plan.observation_start_sample
            stressed[start:start + plan.gap_samples] = 0
        else:
            seed_key = f"{plan.seed}:{sample_id}:additive_noise".encode()
            seed = int.from_bytes(hashlib.sha256(seed_key).digest(), "big")
            rng = np.random.default_rng(seed)
            sigma = plan.noise_std * np.asarray(plan.channel_scales)
            stressed = (signal + rng.normal(0, sigma, size=signal.shape)).astype(np.float32)
            if not np.isfinite(stressed).all():
                raise ValueError(f"Noise produced nonfinite samples for episode {sample_id}")
        stressed.setflags(write=False)
        yield condition, stressed


def waveform_sha256(signal):
    return hashlib.sha256(np.ascontiguousarray(signal, dtype="<f4").tobytes()).hexdigest()
