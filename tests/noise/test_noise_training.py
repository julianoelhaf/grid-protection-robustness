import numpy as np
import pytest
from grid_protection_stress.noise_training import fit_grouped, grouped_inner_split


def test_grouped_split_keeps_episodes_disjoint():
    groups = np.repeat(np.arange(20), 3)
    a, b = grouped_inner_split(groups)
    assert not set(groups[a]) & set(groups[b])
    assert len(a) + len(b) == len(groups)


@pytest.mark.parametrize("task", ["fc", "fl"])
def test_explicit_validation_and_train_only_scaler(task):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4))
    y = (x[:, 0] > 0).astype(int) if task == "fc" else x[:, 0]
    val = x[:8] + 100
    scaler, model, report = fit_grouped(x, y, val, y[:8], task=task,
                                        max_epochs=3, patience=2, hidden_layers=(4,))
    np.testing.assert_allclose(scaler.mean_, x.mean(axis=0))
    assert np.isfinite(model.predict(scaler.transform(val))).all()
    assert 1 <= report["best_epoch"] <= report["epochs"] <= 3
