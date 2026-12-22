"""Frozen experiment matrix for the PROTECT-90 noise study.

This module describes work; it neither submits jobs nor evaluates test data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import hashlib
import json

FOLDS = (1, 2, 3, 4, 5)
MODEL_SEEDS = (42, 43, 44)
REALIZATIONS = (0, 1, 2)
TASKS = ("fc", "fl")
FAMILIES = ("white", "power_law", "narrowband")
LEVELS = (30, 20, 10)
TRAIN_CONDITIONS = ("clean", *FAMILIES)


@dataclass(frozen=True)
class Fit:
    fold: int
    model_seed: int
    task: str
    train_condition: str


@dataclass(frozen=True)
class Evaluation:
    fit: Fit
    condition: str
    snr_db: int | None
    realization: int | None


def fits():
    """Return the 120 independent model fits in deterministic order."""
    return tuple(Fit(*values) for values in product(FOLDS, MODEL_SEEDS, TASKS, TRAIN_CONDITIONS))


def evaluations():
    """Return the 1,740 predeclared paired test evaluations."""
    result = []
    for fit in fits():
        result.append(Evaluation(fit, "clean", None, None))
        levels = LEVELS if fit.train_condition == "clean" else (20,)
        for family, level, realization in product(FAMILIES, levels, REALIZATIONS):
            result.append(Evaluation(fit, family, level, realization))
    return tuple(result)


def bounded_topology_evaluations():
    """One-fold/one-seed 10 and 20 dB sweep, including retrained models."""
    result = []
    for fit in fits():
        if fit.fold != 1 or fit.model_seed != 42:
            continue
        result.append(Evaluation(fit, "clean", None, None))
        for family, level, realization in product(FAMILIES, (20, 10), REALIZATIONS):
            result.append(Evaluation(fit, family, level, realization))
    return tuple(result)


def noise_seed(*, fold, realization, stream):
    """Derive stable independent train, validation and test seed namespaces.

    Severity and model seed are intentionally excluded: evaluations at different
    severities and across fitted models use paired episode-noise realizations.
    The episode generator additionally keys by episode ID and noise family.
    """
    if fold not in FOLDS or realization not in REALIZATIONS:
        raise ValueError("unknown fold or realization")
    if stream not in ("train", "validation", "test"):
        raise ValueError("unknown noise stream")
    key = f"protect90-noise-study-v1|{fold}|{realization}|{stream}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def manifest():
    """Return the complete design in a JSON-serializable representation."""
    return {"design_version": 1, "fits": [asdict(item) for item in fits()],
            "evaluations": [asdict(item) for item in evaluations()]}


def main():
    print(json.dumps(manifest(), indent=2))



def episode_split(ledger, *, fold):
    """Assign episodes to the saved outer test fold and grouped inner split.

    ``ledger`` rows must contain ``episode_id`` and ``fold``. Grouping and
    validation fraction match the pilot; no waveform or test data are read.
    """
    import numpy as np
    from .noise_training import grouped_inner_split

    if fold not in FOLDS:
        raise ValueError("unknown outer fold")
    rows = list(ledger)
    ids = np.asarray([int(row["episode_id"]) for row in rows], dtype=np.int64)
    folds = np.asarray([int(row["fold"]) for row in rows], dtype=np.int64)
    if len(ids) != len(np.unique(ids)) or not np.isin(folds, FOLDS).all():
        raise ValueError("duplicate episodes or unknown ledger folds")
    test_ids = ids[folds == fold]
    remaining = ids[folds != fold]
    if not len(test_ids):
        raise ValueError("outer test fold is empty")
    train, validation = grouped_inner_split(remaining)
    return {"train": remaining[train], "validation": remaining[validation], "test": test_ids}


if __name__ == "__main__":
    main()
