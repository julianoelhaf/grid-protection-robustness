"""Shared test data: the real PROTECT-90 channel names and small synthetic window caches."""

import json

import numpy as np
import pandas as pd

RELAYS = [f"Bus_{b}_Line_{line}{c}"
          for b, line in ((1, "01_02"), (2, "01_02"), (2, "02_03"), (3, "02_03")) for c in "AB"]
# Same order as cache/<ms>/meta.json of the EUSIPCO v2 run.
NAMES = [f"{r}_{q}_L{p}_{u}" for r in RELAYS for q, u in (("cur", "A"), ("vol", "V"))
         for p in (1, 2, 3)]
RELAY_BUSES = {"1": [0, 1], "2": [2, 3, 4, 5], "3": [6, 7]}
LINES = ["Line_1_2_a", "Line_1_2_b", "Line_2_3_a", "Line_2_3_b"]
EPISODES = 20  # four fault families x five folds, as in the pinned smoke episodes
PER_EPISODE = 12  # six windows without onset, six with


def episode_labels():
    rng = np.random.default_rng(7)
    rows = []
    for episode in range(EPISODES):
        rows.append({
            "sample_id": episode, "sc_type": episode % 4, "phase_select": episode % 3,
            "fault_target": LINES[(episode // 4 + episode) % 4],
            "sc_location": float(rng.uniform(1, 99)), "t_evnt_start": 0.4,
            "fault_resistance": float(rng.uniform(0, 50)), "line_1_2_b_on": episode % 2,
            "line_2_3_b_on": 1, "ext_grid_3_on": episode % 2,
            "ext_grid_1_short_circuit_power": float(rng.uniform(500, 3000)),
            "fold": episode // 4 + 1,
        })
    return pd.DataFrame(rows)


def write_cache(root, window_ms, spare_rows=3):
    """A cache in the EUSIPCO layout whose signals carry the labels, so models can learn."""
    labels = episode_labels()
    samples = round(window_ms * 6400 / 1000)
    rng = np.random.default_rng(window_ms)
    frames, arrays = [], []
    for episode in labels.itertuples():
        for k in range(PER_EPISODE):
            onset = int(k >= PER_EPISODE // 2)
            frames.append({"fault": onset, "fault_target": episode.fault_target,
                           "sc_location": episode.sc_location, "phase_select": episode.phase_select,
                           "sample_id": episode.sample_id, "start_time": 0.37 + 0.005 * k,
                           "sc_type": episode.sc_type, "fold": episode.fold})
            x = rng.normal(0, 0.1, size=(samples, 48)).astype(np.float32)
            if onset:
                x[:, 6 * (LINES.index(episode.fault_target) * 2)] += 2.0
                x[:, 3 + episode.phase_select] += 1.0 + episode.sc_type
                x[:, 1] += episode.sc_location / 50
            arrays.append(x)
    frame = pd.DataFrame(frames)
    cache = root / str(window_ms)
    cache.mkdir(parents=True)
    array = np.lib.format.open_memmap(cache / "x.npy", mode="w+", dtype=np.float32,
                                      shape=(len(frame) + spare_rows, samples, 48))
    array[: len(frame)] = np.stack(arrays)
    array.flush()
    del array
    frame.to_csv(cache / "windows.csv", index=False)
    (cache / "meta.json").write_text(json.dumps({
        "window_ms": window_ms, "rows": len(frame), "names": NAMES, "relay_buses": RELAY_BUSES,
    }))
    return cache


EUSIPCO_NAMES = {"complete_input": "complete", "missing_current": "current_loss",
                 "missing_voltage": "voltage_loss", "phase_loss": "phase", "relay_loss": "relay",
                 "bus_loss": "bus", "decimation": "decimation", "gap_ms": "gap_ms"}


def dpsp_cell(condition):
    """(condition, value) of the unified grid for one DPSP CONDITIONS.json entry."""
    name = condition["name"]
    fixed = {"baseline": ("complete", ""), "current_loss_all": ("current_loss", ""),
             "voltage_loss_all": ("voltage_loss", "")}
    if name in fixed:
        return fixed[name]
    for prefix, unified in (("downsampling_", "decimation"), ("relay_failure_", "relay"),
                            ("bus_failure_", "bus"), ("phase_failure_", "phase")):
        if name.startswith(prefix):
            return unified, name[len(prefix):]
    assert name.startswith("temporal_loss_"), name
    return "gap_ms", str(round(float(name[len("temporal_loss_"):]) * 1000))
