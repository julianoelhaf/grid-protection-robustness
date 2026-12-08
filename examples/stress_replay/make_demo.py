"""Generate the synthetic input partition and a complete stress-replay plan."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from gridwaveforms import sidecars_for
from gridwaveforms.contract_check import contract_version
from gridwaveforms.io.feature_meta import build_channels_descriptor, save_feature_metadata
from gridwaveforms.windows.manifest import feature_hash_from_meta


RATE = 6400
SAMPLES = 1280
LENGTH = 128
STRIDE = 32
ONSET = 640
CUBICLE = "Bus_1_Line_01_02A"
SCENARIOS = ("healthy", "external_fault", "required_trip")


def signal(scenario, variant):
    sample = np.arange(SAMPLES)
    angle = 2 * np.pi * 50 * sample[:, None] / RATE + np.arange(3) * 2 * np.pi / 3
    angle += variant * 0.13
    phased = np.sqrt(2) * np.sin(angle)
    current = np.full((SAMPLES, 3), 40.0 + variant)
    voltage = np.full((SAMPLES, 3), 1000.0)
    if scenario == "external_fault":
        current[ONSET:] = 72.0 + variant
        voltage[ONSET:] = 900.0
    if scenario == "required_trip":
        current[ONSET:, 0] = 160.0 + variant
        voltage[ONSET:, 0] = 650.0
    return np.concatenate((phased * current, phased * voltage), axis=1).astype("float32")


def label_row(sample_id, window_idx, start, scenario):
    has_fault = scenario != "healthy"
    overlap = max(0, min(LENGTH, start + LENGTH - ONSET)) if has_fault else 0
    status = "clean"
    if has_fault:
        if overlap == 0:
            status = "pre_fault"
        elif overlap < LENGTH:
            status = "fault_start"
        else:
            status = "in_fault"
    line = {"external_fault": "Line_02_03A", "required_trip": "Line_01_02A"}.get(scenario)
    return {
        "sample_id": sample_id,
        "window_idx": window_idx,
        "window_start_time": start / RATE,
        "window_duration": LENGTH / RATE,
        "event_type": "flt_1phg_shc" if has_fault else "no_event",
        "event_family": "fault" if has_fault else "normal",
        "status": status,
        "overlap_ratio": overlap / LENGTH,
        "y_event_present": int(overlap > 0),
        "y_fault_present": int(overlap > 0),
        "y_phase_A": int(has_fault),
        "y_phase_B": 0,
        "y_phase_C": 0,
        "y_is_grounded": int(has_fault),
        "y_fault_line": line,
        "y_fault_location": 50.0 if has_fault else None,
    }


def make_demo(out):
    out.mkdir(parents=True)
    rows, waveforms, episodes = [], [], []
    for index, scenario in enumerate(SCENARIOS):
        for variant in range(6):
            sample_id = 100 + index * 6 + variant
            episode = signal(scenario, variant)
            for window_idx, start in enumerate(range(0, SAMPLES - LENGTH + 1, STRIDE)):
                waveforms.append(episode[start:start + LENGTH])
                rows.append(label_row(sample_id, window_idx, start, scenario))
            episodes.append({
                "sample_id": sample_id,
                "scenario": scenario,
                "split": "train" if variant < 4 else "evaluation",
                "time_origin_s": 0.0,
                "onset_sample": ONSET if scenario == "required_trip" else None,
            })
    waveforms = np.asarray(waveforms, dtype=np.float32)
    raw = out / "X_demo.raw"
    waveforms.tofile(raw)
    names = [f"{CUBICLE}_{quantity}_L{phase}_{unit}"
             for quantity, unit in (("cur", "A"), ("vol", "V")) for phase in (1, 2, 3)]
    save_feature_metadata(raw, shape=waveforms.shape, dtype="float32", feature_names=names,
                          channels=build_channels_descriptor(names))
    files = sidecars_for(raw)
    files["manifest"].write_text(json.dumps({
        "status": "complete",
        "shape": dict(zip(("n", "l", "f"), waveforms.shape)),
        "config_fingerprint": {
            "contract_version": contract_version(),
            "profile": "Core",
            "topology": "synthetic_relay",
            "sampling_frequency": RATE,
            "window_length": LENGTH / RATE,
            "step_length_seconds": STRIDE / RATE,
        },
        "feature_hash": feature_hash_from_meta(str(raw)),
    }, indent=2) + "\n")
    pd.DataFrame(rows).to_parquet(files["y"], index=False)
    plan = {
        "partition": raw.name,
        "relay": CUBICLE,
        "sampling_frequency_hz": RATE,
        "stride_samples": STRIDE,
        "observation": {"start_sample": 0, "end_sample": SAMPLES - 1},
        "deadline_samples": 128,
        "pickup_a": 100,
        "seed": 2026,
        "stress": {
            "gap": {"start_sample": ONSET - 16, "samples": 32},
            "noise": {"relative_std": 0.01, "channel_scales": [100] * 3 + [1000] * 3},
        },
        "episodes": episodes,
    }
    path = out / "plan.json"
    path.write_text(json.dumps(plan, indent=2) + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(make_demo(parser.parse_args().out))
