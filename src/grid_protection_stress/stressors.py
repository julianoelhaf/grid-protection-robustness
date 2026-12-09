"""Deterministic episode-level measurement stresses."""

import hashlib

import numpy as np


CONDITIONS = ("clean", "l1_current_dropout", "measurement_gap", "additive_noise")


def stressed_signals(signal, sample_id, plan, *, gap_start_sample=None):
    yield "clean", signal

    dropout = signal.copy()
    dropout[:, 0] = 0
    dropout.setflags(write=False)
    yield "l1_current_dropout", dropout

    gap = signal.copy()
    gap_start = plan.gap_start_sample if gap_start_sample is None else gap_start_sample
    start = gap_start - plan.observation_start_sample
    gap[start:start + plan.gap_samples] = 0
    gap.setflags(write=False)
    yield "measurement_gap", gap

    seed = int.from_bytes(hashlib.sha256(f"{plan.seed}:{sample_id}:additive_noise".encode()).digest(), "big")
    rng = np.random.default_rng(seed)
    sigma = plan.noise_std * np.asarray(plan.channel_scales)
    noisy = (signal + rng.normal(0, sigma, size=signal.shape)).astype(np.float32)
    if not np.isfinite(noisy).all():
        raise ValueError(f"Noise produced nonfinite samples for episode {sample_id}")
    noisy.setflags(write=False)
    yield "additive_noise", noisy


def waveform_sha256(signal):
    return hashlib.sha256(np.ascontiguousarray(signal, dtype="<f4").tobytes()).hexdigest()
