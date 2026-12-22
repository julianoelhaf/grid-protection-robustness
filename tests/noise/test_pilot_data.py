import numpy as np
import pandas as pd
import pytest
from grid_protection_stress.noise_pilot_data import windows_for_episode


def test_source_adapter_preserves_windows_and_noisy_overlap():
    t = np.arange(6400, dtype=float) / 6400
    values = np.column_stack([np.sin(2 * np.pi * 50 * t + i) for i in range(48)])
    frame = pd.DataFrame(values, columns=[f"c{i}" for i in range(48)])
    frame.insert(0, "time_s", t)
    label = dict(t_evnt_start=.5, sc_type=2, phase_select=0, sc_location=30.)
    clean, classes, locations, fault, _ = windows_for_episode(frame, label, 0)
    assert clean.shape == (23, 320, 48)
    assert set(classes) == {0, 5}
    assert fault.sum() > 0 and np.all(locations == 30)
    condition = dict(kind="power_law", beta=1., seed=42, snr_db=20.)
    noisy, _, _, _, info = windows_for_episode(frame, label, 0, condition=condition)
    assert np.array_equal(noisy[0, 32:], noisy[1, :-32])
    assert not np.array_equal(noisy[0], clean[0])
    assert info["substituted_channels"] == []


def test_rejects_bad_sample_clock():
    t = np.arange(6400) / 6400
    t[100] += .001
    frame = pd.DataFrame(np.ones((6400, 48)))
    frame.insert(0, "time_s", t)
    with pytest.raises(ValueError, match="sampling"):
        windows_for_episode(frame, dict(t_evnt_start=.5), 0)


def test_noise_reference_precedes_first_decision():
    t = np.arange(6400, dtype=float) / 6400
    values = np.ones((6400, 48))
    values[t >= .469] = 100
    frame = pd.DataFrame(values)
    frame.insert(0, "time_s", t)
    label = dict(t_evnt_start=.5, sc_type=2, phase_select=0, sc_location=30.)
    _, _, _, _, info = windows_for_episode(frame, label, 0,
        condition=dict(kind="white", seed=42, snr_db=20.))
    np.testing.assert_allclose(info["reference_rms"], np.ones(48))


@pytest.mark.parametrize("line12_on,line23_on", [(False, True), (True, False), (False, False), (True, True)])
def test_topology_aware_masks_only_off_b_currents_and_preserves_pairing(line12_on, line23_on):
    groups = (("Bus_1", "01_02A"), ("Bus_1", "01_02B"),
              ("Bus_2", "01_02A"), ("Bus_2", "01_02B"),
              ("Bus_2", "02_03A"), ("Bus_2", "02_03B"),
              ("Bus_3", "02_03A"), ("Bus_3", "02_03B"))
    names = [f"{bus}_Line_{line}_{quantity}_L{phase}_{unit}"
             for bus, line in groups for quantity, unit in (("cur", "A"), ("vol", "V"))
             for phase in (1, 2, 3)]
    t = np.arange(6400, dtype=float) / 6400
    values = np.column_stack([np.sin(2 * np.pi * 50 * t + i) for i in range(48)])
    indices = [i for i, name in enumerate(names) if
               (not line12_on and "Line_01_02B_cur_" in name) or
               (not line23_on and "Line_02_03B_cur_" in name)]
    values[:, indices] = 0
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, "time_s", t)
    label = dict(t_evnt_start=.5, sc_type=2, phase_select=0, sc_location=30.,
                 line_1_2_b_on=line12_on, line_2_3_b_on=line23_on)
    condition = dict(kind="power_law", beta=1., seed=42, snr_db=20.)
    clean, cls, loc, fault, _ = windows_for_episode(frame, label, 0)
    legacy, _, _, _, _ = windows_for_episode(frame, label, 0, condition=condition)
    masked, cls2, loc2, fault2, info = windows_for_episode(
        frame, label, 0, condition=condition, topology_aware=True)
    assert info["excluded_channels"] == indices
    assert info["substituted_channels"] == []
    assert np.all(info["noise_rms"][indices] == 0)
    assert np.all(info["reference_rms"][indices] == 0)
    assert np.array_equal(masked[:, :, indices], clean[:, :, indices])
    others = [i for i in range(48) if i not in indices]
    assert np.array_equal(masked[:, :, others], legacy[:, :, others])
    assert np.array_equal(masked[0, 32:], masked[1, :-32])
    assert np.array_equal(cls, cls2) and np.array_equal(loc, loc2) and np.array_equal(fault, fault2)
    label["line_2_3_b_on"] = "False"
    with pytest.raises(ValueError, match="boolean"):
        windows_for_episode(frame, label, 0, condition=condition, topology_aware=True)
