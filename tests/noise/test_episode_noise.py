import numpy as np
import pytest

from grid_protection_stress.noise import episode_noise


def make(**overrides):
    args = dict(reference_samples=64, sample_rate=6400, snr_db=20,
                kind="white", seed=42, episode_id=11, stream="test")
    args.update(overrides)
    return episode_noise(np.ones((320, 2)), **args)


@pytest.mark.parametrize("kind,kwargs", [("white", {}), ("power_law", {"beta": 1}),
                                         ("narrowband", {"frequency_hz": 250})])
def test_power_and_reproducibility(kind, kwargs):
    a, meta = make(kind=kind, **kwargs)
    b, _ = make(kind=kind, **kwargs)
    assert np.array_equal(a, b)
    np.testing.assert_allclose(np.sqrt(np.mean((a - 1) ** 2, axis=0)), 0.1, rtol=1e-12)
    np.testing.assert_allclose(meta["reference_rms"], [1, 1])
    assert np.array_equal(a[20:120][50:], a[70:170][:50])


def test_streams_are_independent():
    assert not np.array_equal(make(stream="train")[0], make(stream="test")[0])


def test_rejects_invalid_and_zero_reference():
    with pytest.raises(ValueError):
        make(kind="narrowband", frequency_hz=3200)
    with pytest.raises(ValueError):
        episode_noise(np.zeros((320, 1)), reference_samples=20, sample_rate=6400,
                      snr_db=20, kind="white", seed=1, episode_id=1, stream="test")


def test_episode_windows_share_noise_and_reject_conflicts():
    from grid_protection_stress.noise_windows import corrupt_episode_windows

    signal = np.arange(60, dtype=np.float64).reshape(30, 2) + 1
    windows = np.stack([signal[:20], signal[5:25], signal[10:30]])
    options = dict(reference_samples=5, sample_rate=6400, snr_db=20,
                   kind="white", seed=42, episode_id=11, stream="test")
    noisy, _ = corrupt_episode_windows(windows, np.array([0, 5, 10]), **options)
    assert np.array_equal(noisy[0, 5:], noisy[1, :15])
    assert np.array_equal(noisy[1, 5:], noisy[2, :15])
    windows[1, 0, 0] += 1
    with pytest.raises(ValueError, match="conflicting"):
        corrupt_episode_windows(windows, np.array([0, 5, 10]), **options)


def test_invalid_dtype_and_noise_floor_handling():
    with pytest.raises(ValueError):
        episode_noise(np.ones((320, 1), dtype=np.int64), reference_samples=20,
                      sample_rate=6400, snr_db=20, kind="white", seed=1,
                      episode_id=1, stream="test")
    signal = np.column_stack((np.ones(320), np.zeros(320)))
    out, info = episode_noise(signal, reference_samples=50, sample_rate=6400,
                              snr_db=20, kind="white", seed=1, episode_id=1,
                              stream="test", zero_floor=np.array([1., 2.]))
    assert info["substituted_channels"].tolist() == [1]
    np.testing.assert_allclose(np.sqrt(np.mean(out[:, 1] ** 2)), 0.2)


def test_reference_offset_uses_only_selected_samples():
    x = np.concatenate([np.full(30, 2.), np.full(20, 3.), np.full(270, 100.)])[:, None]
    _, info = episode_noise(x, reference_offset=30, reference_samples=20,
                            sample_rate=6400, snr_db=20, kind="white", seed=1,
                            episode_id=1, stream="test")
    np.testing.assert_allclose(info["reference_rms"], [3.])
    np.testing.assert_allclose(info["noise_rms"], [0.3])
