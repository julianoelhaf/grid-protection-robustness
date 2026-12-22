"""Read checksum-pinned PROTECT-90 episodes for the noise pilot."""

from __future__ import annotations

import hashlib
import io
import zipfile

import numpy as np
import pandas as pd

from fcl_robustness.constants import FAULT_CLASSES, MIN_DELTA
from .noise import episode_noise


RATE = 6400
WIDTH = 320
STRIDE = 32
TOPOLOGY = "hv_double_line_90kv"


def load_episode(archive: zipfile.ZipFile, sample_id: int, expected_sha256: str):
    """Read a trusted release member; expected digest must come from trusted_ledger.

    Pickle is unsafe for untrusted data. Never pass a digest from an
    unauthenticated ledger or accept an untrusted source archive.
    """
    member = f"{TOPOLOGY}_preprocessed_data/{sample_id}_sample_{TOPOLOGY}.pkl"
    raw = archive.read(member)
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"waveform checksum mismatch: {sample_id}")
    frame = pd.read_pickle(io.BytesIO(raw))
    if frame.shape[1] != 49 or frame.columns[0] != "time_s":
        raise ValueError(f"unexpected recording format: {sample_id}")
    return frame


def windows_for_episode(frame, label, sample_id, *, condition=None, stream="test", topology_aware=False):
    """Return DPSP-style windows/targets using original recorded timestamps.

    Scale noise from the 50 ms interval ending 31 ms before inception.
    The legacy default substitutes a same-quantity reference for zero channels.
    With topology_aware=True, flagged-off B-line current channels are left
    unchanged; voltage and all other channels retain the original noise.
    """
    timestamps = frame["time_s"].to_numpy(dtype=np.float64)
    signal = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    if not np.isfinite(signal).all() or not np.isfinite(timestamps).all():
        raise ValueError("nonfinite episode")
    if (np.any(np.diff(timestamps) <= 0) or not np.allclose(
        timestamps, timestamps[0] + np.arange(len(timestamps)) / RATE, rtol=0, atol=1e-6
    )):
        raise ValueError("unexpected sampling intervals")
    onset = float(label["t_evnt_start"])
    reference = (timestamps >= onset - 0.081) & (timestamps < onset - 0.031)
    if reference.sum() < 2:
        raise ValueError("insufficient pre-fault reference samples")
    reference_rms = np.sqrt(np.mean(signal[reference] ** 2, axis=0))
    reference_end = int(np.flatnonzero(reference)[-1]) + 1
    reference_start = int(np.flatnonzero(reference)[0])
    info = {"substituted_channels": [], "excluded_channels": []}
    if condition is not None:
        excluded = []
        if topology_aware:
            names = list(frame.columns[1:])
            for flag, line in (("line_1_2_b_on", "Line_01_02B_cur_"),
                               ("line_2_3_b_on", "Line_02_03B_cur_")):
                value = label[flag]
                if not isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"{flag} must be a boolean")
                matched = [i for i, name in enumerate(names) if line in str(name)]
                if len(matched) != 6 or len({names[i] for i in matched}) != 6:
                    raise ValueError(f"expected six distinct current channels for {flag}")
                if not value:
                    excluded.extend(matched)
        # Generate across the complete episode while calibrating on the chosen
        # pre-fault reference interval.
        floor = reference_rms.copy()
        for quantity in (np.array([i for i in range(48) if i % 6 < 3]),
                         np.array([i for i in range(48) if i % 6 >= 3])):
            nonzero = floor[quantity][floor[quantity] > 0]
            if not len(nonzero):
                raise ValueError("no nonzero reference for measurement quantity")
            floor[quantity[floor[quantity] <= 0]] = np.median(nonzero)
        changed, info = episode_noise(signal,
            reference_offset=reference_start, reference_samples=reference_end-reference_start, sample_rate=RATE,
            episode_id=sample_id, stream=stream, zero_floor=floor, **condition)
        if excluded:
            changed[:, excluded] = signal[:, excluded]
            info["noise_rms"][excluded] = 0.0
            info["reference_rms"][excluded] = reference_rms[excluded]
        info["excluded_channels"] = sorted(excluded)
        info["substituted_channels"] = [int(i) for i in info["substituted_channels"] if i not in excluded]
        signal = changed
    crop = np.flatnonzero((timestamps >= onset - 0.08) & (timestamps <= onset + 0.08))
    if len(crop) < WIDTH or np.any(np.diff(crop) != 1):
        raise ValueError("invalid DPSP crop")
    indices = [int(crop[0]) + i for i in range(0, len(crop) - WIDTH + 1, STRIDE)]
    windows = np.stack([signal[i:i + WIDTH] for i in indices]).astype(np.float32)
    fault = np.array([timestamps[i] < onset - MIN_DELTA and
                      timestamps[i + WIDTH - 1] > onset + MIN_DELTA for i in indices])
    key = (int(label["sc_type"]), int(label["phase_select"]))
    if key not in FAULT_CLASSES:
        raise ValueError(f"unknown fault class: {key}")
    classes = np.where(fault, FAULT_CLASSES[key], 0)
    locations = np.full(len(indices), float(label["sc_location"]))
    return windows, classes, locations, fault, info
