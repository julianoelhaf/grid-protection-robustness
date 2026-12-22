"""Behavioral checks for the frozen noise-study experiment design."""

from collections import Counter

import pytest

from grid_protection_stress.noise_study_design import (
    FAMILIES, LEVELS, REALIZATIONS, evaluations, fits, noise_seed,
)


def test_fits_cover_all_folds_tasks_seeds_and_training_conditions():
    items = fits()
    assert len(items) == len(set(items)) == 120
    assert Counter(item.fold for item in items) == {fold: 24 for fold in range(1, 6)}
    assert Counter(item.task for item in items) == {"fc": 60, "fl": 60}
    assert Counter(item.train_condition for item in items) == {
        "clean": 30, "white": 30, "power_law": 30, "narrowband": 30,
    }


def test_evaluations_cover_sweep_and_cross_family_ablation():
    items = evaluations()
    assert len(items) == len(set(items)) == 1740
    for fit in fits():
        cases = [item for item in items if item.fit == fit]
        clean = [item for item in cases if item.condition == "clean"]
        assert len(clean) == 1 and clean[0].snr_db is None and clean[0].realization is None
        levels = LEVELS if fit.train_condition == "clean" else (20,)
        assert {(item.condition, item.snr_db, item.realization) for item in cases[1:]} == {
            (family, level, realization) for family in FAMILIES
            for level in levels for realization in REALIZATIONS
        }


def test_seed_streams_are_repeatable_distinct_and_paired():
    seeds = {noise_seed(fold=fold, realization=realization, stream=stream)
             for fold in range(1, 6) for realization in REALIZATIONS
             for stream in ("train", "validation", "test")}
    assert len(seeds) == 45
    assert noise_seed(fold=1, realization=0, stream="test") == noise_seed(
        fold=1, realization=0, stream="test")
    with pytest.raises(ValueError):
        noise_seed(fold=1, realization=0, stream="unknown")


def test_five_folds_keep_episode_splits_disjoint():
    from grid_protection_stress.noise_study_design import episode_split

    ledger = [{"episode_id": str(i), "fold": str(i % 5 + 1)} for i in range(100)]
    all_test = []
    for fold in range(1, 6):
        split = episode_split(ledger, fold=fold)
        train, val, test = (set(split[k]) for k in ("train", "validation", "test"))
        assert not (train & val or train & test or val & test)
        assert train | val | test == set(range(100))
        all_test.extend(test)
    assert sorted(all_test) == list(range(100))
    with pytest.raises(ValueError, match="duplicate"):
        episode_split(ledger + ledger[:1], fold=1)


def test_topology_rehearsal_covers_both_levels_for_retrained_models():
    from grid_protection_stress.noise_study_design import bounded_topology_evaluations
    cases = bounded_topology_evaluations()
    assert len(cases) == len(set(cases)) == 152
    assert {case.fit.fold for case in cases} == {1}
    assert {case.fit.model_seed for case in cases} == {42}
    for fit in {case.fit for case in cases}:
        noisy = [case for case in cases if case.fit == fit and case.condition != "clean"]
        assert len(noisy) == 18
        assert {case.snr_db for case in noisy} == {10, 20}
