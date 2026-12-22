"""Reconstruct a continuous recording before adding episode-level noise."""

from __future__ import annotations

import numpy as np

from .noise import episode_noise


def corrupt_episode_windows(windows, starts, *, reference_samples, **noise_args):
    """Return noisy windows from a contiguous, overlap-consistent episode.

    Starts are zero-based integer sample offsets relative to the first window.
    Any missing or inconsistent samples cause an error rather than synthesizing
    data. The reference prefix must be supplied by the caller after checking the
    recorded event timestamp; this function does not infer a fault boundary.
    """
    x, offsets = np.asarray(windows), np.asarray(starts)
    if x.ndim != 3 or len(x) == 0 or not np.issubdtype(x.dtype, np.floating):
        raise ValueError("windows must be a nonempty floating (rows, samples, channels) array")
    if offsets.ndim != 1 or len(offsets) != len(x) or offsets.dtype.kind not in "iu":
        raise ValueError("starts must contain one integer offset per window")
    if offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("starts must begin at zero and increase strictly")
    width = x.shape[1]
    if width == 0 or np.any(np.diff(offsets) > width):
        raise ValueError("episode windows have a gap")
    signal = np.empty((int(offsets[-1]) + width, x.shape[2]), dtype=x.dtype)
    filled = 0
    for start, row in zip(offsets, x, strict=True):
        start = int(start)
        overlap = filled - start
        if overlap and not np.array_equal(signal[start:filled], row[:overlap]):
            raise ValueError("conflicting overlapping samples")
        signal[filled:start + width] = row[overlap:]
        filled = start + width
    if not np.isfinite(signal).all():
        raise ValueError("episode contains nonfinite samples")
    noisy, info = episode_noise(signal, reference_samples=reference_samples, **noise_args)
    return np.stack([noisy[int(start):int(start) + width] for start in offsets]), info
