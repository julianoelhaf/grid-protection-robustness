"""Open and validate episode replay inputs on an integer sample clock."""

import hashlib
import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np


from .stressors import CONDITIONS


SCENARIOS = {"healthy", "external_fault", "required_trip", "switching_restraint"}
PARENT_EPISODE_COLUMNS = ("graph_id", "result_id")
PARTITION_FILES = ("x", "y", "meta", "manifest")


def integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def number(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class Episode:
    sample_id: int
    split: str
    scenario: str
    time_origin_s: float
    onset_sample: int | None
    gap_start_sample: int

    @property
    def should_trip(self):
        return self.scenario == "required_trip"


@dataclass(frozen=True)
class Plan:
    source_bytes: bytes
    partition: Path
    relay: str
    sampling_frequency_hz: int
    stride_samples: int
    observation_start_sample: int
    observation_end_sample: int
    deadline_samples: int
    pickup_a: float
    seed: int
    gap_start_sample: int
    gap_samples: int
    noise_std: float
    channel_scales: tuple
    episodes: tuple
    conditions: tuple = CONDITIONS
    partition_sha256: dict[str, str] | None = None


def read_plan(path):
    source_bytes = path.read_bytes()
    data = json.loads(source_bytes)
    conditions = data.get("conditions", list(CONDITIONS))
    if (not isinstance(conditions, list) or "clean" not in conditions
            or any(condition not in CONDITIONS for condition in conditions)
            or len(set(conditions)) != len(conditions)):
        raise ValueError("Conditions must be a unique list of known conditions including clean")
    partition_sha256 = None
    if "partition_sha256" in data:
        partition_sha256 = data["partition_sha256"]
        if (not isinstance(partition_sha256, dict) or set(partition_sha256) != set(PARTITION_FILES)
                or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                       for digest in partition_sha256.values())):
            raise ValueError("partition_sha256 must contain SHA-256 digests for x, y, meta, and manifest")
    observed = data["observation"]
    start = integer(observed["start_sample"], "observation start")
    end = integer(observed["end_sample"], "observation end", start + 1)
    deadline = integer(data["deadline_samples"], "deadline_samples", 1)
    pickup = number(data["pickup_a"], "pickup_a")
    gap = data["stress"]["gap"]
    gap_start = integer(gap["start_sample"], "gap start", start)
    gap_samples = integer(gap["samples"], "gap samples", 1)
    noise = (data["stress"]["noise"] if "additive_noise" in conditions
             else {"channel_scales": [1] * 6, "relative_std": 1})
    scales = tuple(number(x, "channel reference scale") for x in noise["channel_scales"])
    noise_std = number(noise["relative_std"], "noise relative_std")
    if len(scales) != 6 or min(scales) <= 0 or noise_std <= 0:
        raise ValueError("Noise requires six positive channel reference scales and positive relative_std")
    if pickup <= 0:
        raise ValueError("pickup_a must be positive")
    if gap_start + gap_samples - 1 > end:
        raise ValueError("Measurement gap extends beyond the observation")

    episodes = []
    ids = set()
    for entry in data["episodes"]:
        sample_id = integer(entry["sample_id"], "sample_id")
        if sample_id in ids:
            raise ValueError(f"Episode {sample_id} occurs more than once in the split")
        ids.add(sample_id)
        split, scenario = entry["split"], entry["scenario"]
        if split not in ("train", "evaluation") or scenario not in SCENARIOS:
            raise ValueError(f"Invalid split or scenario for episode {sample_id}")
        onset = entry.get("onset_sample")
        if scenario == "required_trip":
            onset = integer(onset, f"episode {sample_id} onset", start + 1)
            if onset + deadline > end:
                raise ValueError(f"Episode {sample_id} observation does not reach the deadline")
        elif onset is not None:
            raise ValueError(f"Episode {sample_id} should remain restrained and needs no onset")
        episode_gap = integer(entry.get("gap_start_sample", gap_start),
                              f"episode {sample_id} gap start", start)
        if episode_gap + gap_samples - 1 > end:
            raise ValueError(f"Episode {sample_id} measurement gap extends beyond the observation")
        episodes.append(Episode(sample_id, split, scenario,
                                number(entry["time_origin_s"], "time_origin_s"), onset, episode_gap))
    for split in ("train", "evaluation"):
        if {ep.should_trip for ep in episodes if ep.split == split} != {False, True}:
            raise ValueError(f"The {split} split needs required-trip and restraint episodes")

    return Plan(
        source_bytes,
        (path.parent / text(data["partition"], "partition")).absolute(),
        text(data["relay"], "relay"),
        integer(data["sampling_frequency_hz"], "sampling_frequency_hz", 1),
        integer(data["stride_samples"], "stride_samples", 1),
        start, end, deadline, pickup, integer(data["seed"], "seed"),
        gap_start, gap_samples, noise_std, scales,
        tuple(sorted(episodes, key=lambda ep: ep.sample_id)),
        tuple(conditions),
        partition_sha256,
    )


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_state(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class Recordings:
    """A read-only window partition and its validated, common decision schedule."""

    def __init__(self, plan):
        try:
            from gridwaveforms import open_windows, sidecars_for
            from gridwaveforms.contract_check import find_window_files
        except ModuleNotFoundError as exc:
            if exc.name == "gridwaveforms":
                raise ValueError("Install the GridWaveforms extra with pip install '.[gridwaveforms]'") from exc
            raise

        files = (find_window_files(plan.partition) if plan.partition.is_dir()
                 else sidecars_for(plan.partition))
        self._source_files = files
        self._source_states = {name: file_state(path) for name, path in files.items()}
        windows = open_windows(files["x"])
        self.relay = windows.relay(plan.relay, order="current-first")
        self.plan = plan
        self.window_samples = self.relay.x.shape[1]
        timing = windows.timing
        recorded_rate = timing["sampling_frequency_hz"]
        if recorded_rate is not None and recorded_rate != plan.sampling_frequency_hz:
            raise ValueError("Partition and plan sampling frequencies differ")
        if timing.get("mode") == "onset_anchored" or (
            timing.get("step_samples") is not None and timing["step_samples"] != plan.stride_samples
        ):
            raise ValueError("Partition must use the planned sliding-window stride")
        start, end = plan.observation_start_sample, plan.observation_end_sample
        first_decision = start + self.window_samples - 1
        if (plan.stride_samples > self.window_samples or first_decision > end
                or (end - first_decision) % plan.stride_samples):
            raise ValueError("Observation must have contiguous windows and a decision at its final sample")
        self.decisions = np.arange(first_decision, end + 1, plan.stride_samples)
        self.starts = self.decisions - self.window_samples + 1

        labels = windows.labels
        required_columns = {"sample_id", "window_idx", "window_start_time"}
        if not required_columns.issubset(labels):
            raise ValueError("Partition labels need sample_id, window_idx, and window_start_time")
        if labels["sample_id"].isna().any() or labels["sample_id"].dtype.kind not in "iu":
            raise ValueError("Partition sample_id values must be integers")
        has_parent_ids = set(PARENT_EPISODE_COLUMNS).issubset(labels)
        manifest = json.loads(files["manifest"].read_bytes())
        if not has_parent_ids and (
            manifest.get("view") == "double_line" or manifest.get("parent_episode_columns")
        ):
            raise ValueError("Grouped partitions need graph_id and result_id labels")
        parent_splits = {}
        groups = labels.groupby("sample_id", sort=False).indices
        self.indices = {}
        for episode in plan.episodes:
            if episode.onset_sample is not None and first_decision >= episode.onset_sample:
                raise ValueError(f"Episode {episode.sample_id} needs a pre-onset decision")
            if episode.sample_id not in groups:
                raise ValueError(f"Missing episode {episode.sample_id} in the partition")
            rows = labels.iloc[groups[episode.sample_id]].sort_values("window_idx")
            if has_parent_ids:
                parent_rows = rows.loc[:, list(PARENT_EPISODE_COLUMNS)].drop_duplicates()
                if len(parent_rows) != 1 or parent_rows.isna().any().any():
                    raise ValueError(f"Episode {episode.sample_id} needs one complete source episode key")
                parent = next(parent_rows.itertuples(index=False, name=None))
                if parent_splits.setdefault(parent, episode.split) != episode.split:
                    raise ValueError(f"Source episode {parent!r} spans train and evaluation")
            exact_grid = (rows["window_start_time"].to_numpy(dtype=float)
                          - episode.time_origin_s) * plan.sampling_frequency_hz
            if (rows["window_idx"].dtype.kind not in "iu"
                    or not np.array_equal(rows["window_idx"], np.arange(len(self.starts)))
                    or not np.isfinite(exact_grid).all()
                    or not np.all(np.abs(exact_grid - self.starts) <= 0.1)):
                raise ValueError(f"Episode {episode.sample_id} has an ambiguous or incomplete window schedule")
            self.indices[episode.sample_id] = rows.index.to_numpy()
        self.input_digests = {name: file_sha256(path) for name, path in files.items()}
        self._check_file_states()
        if plan.partition_sha256 is not None:
            for name, digest in plan.partition_sha256.items():
                if self.input_digests.get(name) != digest:
                    raise ValueError(f"Prepared partition checksum mismatch for {name}. "
                                     "Restore the prepared partition or regenerate the plan.")

    def _check_file_states(self):
        for name, path in self._source_files.items():
            try:
                unchanged = file_state(path) == self._source_states[name]
            except FileNotFoundError:
                unchanged = False
            if not unchanged:
                raise ValueError(f"Input partition changed during replay: {path}")

    def verify_input_files(self):
        """Check the partition again after its last read and before publishing evidence."""
        self._check_file_states()
        # Shared mmap writes can change bytes without advancing a file timestamp.
        for name, path in self._source_files.items():
            if file_sha256(path) != self.input_digests[name]:
                raise ValueError(f"Input partition changed during replay: {path}")
        self._check_file_states()

    def signal(self, episode):
        origin = self.plan.observation_start_sample
        length = self.plan.observation_end_sample - origin + 1
        signal = np.empty((length, 6), dtype=np.float32)
        filled = 0
        for start, row in zip(self.starts - origin, self.indices[episode.sample_id], strict=True):
            end = start + self.window_samples
            window = self.relay.x[int(row)]
            overlap = filled - start
            if not np.isfinite(window).all():
                raise ValueError(f"Nonfinite waveform in episode {episode.sample_id}")
            if overlap and not np.array_equal(window[:overlap], signal[start:filled]):
                raise ValueError(f"Conflicting overlapping samples in episode {episode.sample_id}")
            signal[filled:end] = window[overlap:]
            filled = end
        signal.setflags(write=False)
        return signal

    def windows(self, signal):
        for start, decision in zip(self.starts, self.decisions, strict=True):
            offset = start - self.plan.observation_start_sample
            yield int(decision), signal[offset:offset + self.window_samples]
