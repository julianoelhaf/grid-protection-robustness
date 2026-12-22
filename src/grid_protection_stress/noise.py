"""Episode-level synthetic measurement noise for the exploratory noise study.

Noise is generated once for each episode so overlapping windows see the same
samples. Values describe a sensitivity study, not a calibrated relay model.
"""

from __future__ import annotations

import hashlib

import numpy as np


def episode_noise(signal, *, reference_samples, sample_rate, snr_db, kind,
                  seed, episode_id, stream, beta=None, frequency_hz=None,
                  zero_floor=None, reference_offset=0):
    """Return a perturbed copy and its per-channel reference and noise RMS.

    ``reference_offset`` and ``reference_samples`` select the calibration
    interval, which must precede the event and first evaluated decision. ``zero_floor`` is a vector in channel
    units; channels with zero reference are rejected when no floor is provided.
    Streams must differ for training, validation and evaluation.
    """
    x = np.asarray(signal)
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all() or x.shape[0] < 4:
        raise ValueError("signal must be a finite (samples, channels) array")
    if not isinstance(reference_samples, int) or not isinstance(reference_offset, int) or reference_offset < 0 or not 1 <= reference_samples <= len(x) - reference_offset:
        raise ValueError("reference_samples must specify a nonempty prefix")
    if not np.isfinite(sample_rate) or sample_rate <= 0 or not np.isfinite(snr_db):
        raise ValueError("sample rate and SNR must be finite; sample rate must be positive")
    if not isinstance(stream, str) or not stream:
        raise ValueError("stream must be a nonempty string")
    reference = np.sqrt(np.mean(np.asarray(x[reference_offset:reference_offset + reference_samples], dtype=np.float64) ** 2, axis=0))
    replaced = reference <= 0
    if replaced.any():
        if zero_floor is None:
            raise ValueError("zero reference requires an explicit channel floor")
        floor = np.asarray(zero_floor, dtype=float)
        if floor.shape != reference.shape or not np.isfinite(floor).all() or (floor[replaced] <= 0).any():
            raise ValueError("zero_floor must supply positive finite values for zero channels")
        reference[replaced] = floor[replaced]
    key = f"{seed}|{episode_id}|{stream}|{kind}|{beta}|{frequency_hz}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:16], "big"))
    n, channels = x.shape
    if kind in ("white", "power_law"):
        exponent = 0.0 if kind == "white" else beta
        if exponent is None or not np.isfinite(exponent) or exponent < 0:
            raise ValueError("power-law beta must be finite and nonnegative")
        f = np.fft.rfftfreq(n, 1 / sample_rate)
        shape = np.zeros_like(f)
        shape[1:] = (f[1:] / f[1]) ** (-float(exponent) / 2)
        noise = np.fft.irfft(np.fft.rfft(rng.standard_normal((n, channels)), axis=0) * shape[:, None], n=n, axis=0)
    elif kind == "narrowband":
        if frequency_hz is None or not np.isfinite(frequency_hz) or not 0 < frequency_hz < sample_rate / 2:
            raise ValueError("narrowband frequency must be inside the Nyquist interval")
        phase = rng.uniform(0, 2 * np.pi, size=channels)
        noise = np.sin(2 * np.pi * frequency_hz * np.arange(n)[:, None] / sample_rate + phase)
    else:
        raise ValueError(f"unknown noise kind: {kind}")
    rms = np.sqrt(np.mean(noise ** 2, axis=0))
    if not np.isfinite(rms).all() or (rms == 0).any():
        raise ValueError("degenerate noise realization")
    target = reference / (10.0 ** (float(snr_db) / 20.0))
    noise *= target / rms
    out = (x.astype(np.float64) + noise).astype(x.dtype)
    if not np.isfinite(out).all():
        raise ValueError("noise produced nonfinite output")
    return out, {"reference_rms": reference, "noise_rms": target,
                 "substituted_channels": np.flatnonzero(replaced)}
