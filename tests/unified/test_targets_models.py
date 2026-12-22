import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from grid_protection_robustness.unified.models import make
from grid_protection_robustness.unified.targets import fault_classes, target

FRAME = pd.DataFrame({
    "fault": [0, 1, 1, 0, 1],
    "fault_target": ["Line_1_2_a", "Line_1_2_a", "Line_2_3_b", "Line_2_3_b", "Line_1_2_b"],
    "sc_location": [12.3456789, 12.3456789, 77.7, 77.7, 50.0],
    "phase_select": [0, 0, 1, 1, 2],
    "sc_type": [2, 2, 3, 3, 0],
})


def test_tasks_use_all_or_onset_windows():
    rows, y = target(FRAME, "fd")
    assert rows.tolist() == [0, 1, 2, 3, 4] and y.tolist() == [0, 1, 1, 0, 1]
    rows, y = target(FRAME, "fli")
    assert rows.tolist() == [1, 2, 4] and y.tolist() == ["Line_1_2_a", "Line_2_3_b", "Line_1_2_b"]
    rows, y = target(FRAME, "fc")
    # SLG L1-E = 5, LLG L2-L3-E = 9, three-phase = 1; no onset = 0
    assert rows.tolist() == [0, 1, 2, 3, 4] and y.tolist() == [0, 5, 9, 0, 1]
    rows, y = target(FRAME, "fl")
    assert rows.tolist() == [1, 2, 4]
    assert y[0] == float(np.float32(12.3456789)) and y.dtype == np.float64
    with pytest.raises(ValueError):
        target(FRAME, "xx")


def test_fault_classes_cover_the_dpsp_mapping():
    from fcl_robustness.constants import FAULT_CLASSES

    families, phases = zip(*FAULT_CLASSES)
    classes = fault_classes(np.ones(len(families)), families, phases)
    assert classes.tolist() == list(FAULT_CLASSES.values())
    assert sorted(set(classes)) == list(range(1, 11))


def test_random_forest_settings_match_eusipco():
    published = RandomForestClassifier(n_jobs=-1, random_state=42).get_params()
    ours = make("rf", "fd", 42, jobs=8)
    assert isinstance(ours, RandomForestClassifier)
    assert {**ours.get_params(), "n_jobs": -1} == published
    assert make("rf", "fc", 43).random_state == 43
    regressor = make("rf", "fl", 44)
    assert isinstance(regressor, RandomForestRegressor)
    assert regressor.max_features == "sqrt" and regressor.n_estimators == 100
    assert make("rf", "fli", 42, smoke=True).n_estimators == 5


def test_mlp_settings_match_dpsp():
    classifier = make("mlp", "fd", 45)
    assert isinstance(classifier, MLPClassifier)
    assert {**classifier.get_params(), "random_state": 42} == MLPClassifier(random_state=42).get_params()
    regressor = make("mlp", "fl", 42)
    assert isinstance(regressor, MLPRegressor)
    expected = dict(hidden_layer_sizes=(511, 309), activation="relu", solver="adam",
                    learning_rate_init=0.000138, max_iter=2000, early_stopping=True,
                    n_iter_no_change=20, validation_fraction=0.1, random_state=42)
    assert {k: regressor.get_params()[k] for k in expected} == expected
    assert make("mlp", "fc", 42, smoke=True).max_iter == 2
    with pytest.raises(ValueError):
        make("svm", "fd", 42)


def test_mlp_settings_match_the_dpsp_factory():
    pytest.importorskip("omegaconf")
    from omegaconf import OmegaConf

    from fcl_robustness.models.model_utils import create_model_from_name

    base = {"training": {"random_state": 42}}
    fc = OmegaConf.create({**base, "model": {"model_name": "mlp_classifier"},
                           "training": {"random_state": 42, "fault_target": "fault_class"}})
    model = create_model_from_name(fc)
    assert model.get_params() == make("mlp", "fc", 42).get_params()
    fl_model = OmegaConf.load(
        __import__("pathlib").Path(__import__("fcl_robustness").__file__).parent
        / "hydra_config" / "model" / "default.yaml")
    fl = OmegaConf.create({"model": OmegaConf.to_container(fl_model),
                           "training": {"random_state": 42, "fault_target": "fault_location"}})
    fl.model.model_name = "mlp_regressor"
    fl.model.verbose = False
    reference = create_model_from_name(fl).get_params()
    ours = make("mlp", "fl", 42).get_params()
    assert {**reference, "hidden_layer_sizes": tuple(reference["hidden_layer_sizes"])} == ours
