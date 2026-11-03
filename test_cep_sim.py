import numpy as np
import pytest

from cep_sim import SensorConfig, one_pixel, simulate, sensor_step, chip_offset

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


def test_hand_calculated_table():
    bits = one_pixel(
        intensities=[1, 1, 1, 1],
        exposure=[1, 1, 0, 1],
        reset=[0, 0, 0, 1],
        vref=[0.15, 0.15, 0.15, 0.15],
        cfg=TEST_CFG,
    )
    assert bits == [0, 1, 1, 0]


def test_simulate_matches_one_pixel():
    rng = np.random.default_rng(0)
    T, H, W = 6, 2, 3
    video = rng.random((T, H, W))
    exposure = rng.integers(0, 2, (T, H, W))
    reset = rng.integers(0, 2, (T, H, W))
    vref = rng.random((T, H, W))

    bits = simulate(video, exposure, reset, vref, TEST_CFG)

    for i in range(H):
        for j in range(W):
            expected = one_pixel(video[:, i, j], exposure[:, i, j],
                                 reset[:, i, j], vref[:, i, j], TEST_CFG)
            assert list(bits[:, i, j]) == expected


def test_pixels_are_independent():
    video = np.ones((4, 1, 2))
    exposure = np.zeros((4, 1, 2)); exposure[:, 0, 0] = 1
    reset = np.zeros((4, 1, 2))
    vref = np.full((4, 1, 2), 0.15)

    bits = simulate(video, exposure, reset, vref, TEST_CFG)
    assert list(bits[:, 0, 0]) == [0, 1, 1, 1]
    assert list(bits[:, 0, 1]) == [0, 0, 0, 0]


def test_higher_vref_needs_more_charge():
    bits = one_pixel([1] * 5, [1] * 5, [0] * 5, [0.45] * 5, TEST_CFG)
    assert bits == [0, 0, 0, 0, 1]


def test_each_pixel_can_have_its_own_vref():
    video = np.ones((5, 1, 2))
    vref = np.zeros((5, 1, 2)); vref[:, 0, 0] = 0.15; vref[:, 0, 1] = 0.45
    bits = simulate(video, np.ones_like(video), np.zeros_like(video), vref, TEST_CFG)
    assert list(bits[:, 0, 0]) == [0, 1, 1, 1, 1]
    assert list(bits[:, 0, 1]) == [0, 0, 0, 0, 1]


def test_full_well_caps_charge():
    bits = one_pixel([1] * 15, [1] * 15, [0] * 15, [1.0] * 15, TEST_CFG)
    assert bits == [0] * 15


def test_vref_out_of_range_raises():
    video = np.ones((2, 1, 1))
    with pytest.raises(ValueError):
        simulate(video, np.ones_like(video), np.zeros_like(video),
                 np.full((2, 1, 1), 1.5), TEST_CFG)


def test_non_square_image():
    video = np.ones((3, 4, 8))
    bits = simulate(video, np.ones_like(video), np.zeros_like(video),
                    np.full_like(video, 0.15), TEST_CFG)
    assert bits.shape == (3, 4, 8)


# ---- noise ----

def test_same_seed_gives_same_bits():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000,
                       shot_noise=True, read_noise_std=20, offset_std=10)
    video = np.full((5, 8, 8), 0.5)
    args = (video, np.ones_like(video), np.zeros_like(video), np.full_like(video, 0.1), cfg)
    assert np.array_equal(simulate(*args, seed=1), simulate(*args, seed=1))
    assert not np.array_equal(simulate(*args, seed=1), simulate(*args, seed=2))


def test_shot_noise_flips_bits_near_threshold():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, shot_noise=True)
    video = np.ones((1, 100, 100))
    bits = simulate(video, np.ones_like(video), np.zeros_like(video),
                    np.full_like(video, 0.1), cfg, seed=0)
    assert 0.35 < bits.mean() < 0.6


def test_read_noise_fires_without_light():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, read_noise_std=20)
    video = np.ones((10, 50, 50))
    bits = simulate(video, np.zeros_like(video), np.zeros_like(video),
                    np.zeros_like(video), cfg, seed=0)
    assert 0.4 < bits.mean() < 0.6
    assert (bits.min(axis=0) != bits.max(axis=0)).any()


def test_offset_is_fixed_over_time():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, offset_std=20)
    video = np.ones((10, 50, 50))
    bits = simulate(video, np.zeros_like(video), np.zeros_like(video),
                    np.zeros_like(video), cfg, seed=0)
    assert 0.4 < bits.mean() < 0.6
    assert (bits.min(axis=0) == bits.max(axis=0)).all()


def test_offset_is_same_chip_across_frames():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, offset_std=20)
    video = np.ones((1, 50, 50))
    args = (video, np.zeros_like(video), np.zeros_like(video), np.zeros_like(video))
    frame1 = simulate(*args, cfg, seed=1)
    frame2 = simulate(*args, cfg, seed=2)
    other_chip = simulate(*args, SensorConfig(electrons_per_step=100, full_well=1000,
                                              offset_std=20, offset_seed=7), seed=1)
    assert np.array_equal(frame1, frame2)
    assert not np.array_equal(frame1, other_chip)


def test_stepping_one_by_one_matches_simulate():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000,
                       shot_noise=True, read_noise_std=20, offset_std=10)
    rng = np.random.default_rng(0)
    T, H, W = 6, 4, 8
    video = rng.random((T, H, W))
    exposure = rng.integers(0, 2, (T, H, W))
    reset = rng.integers(0, 2, (T, H, W))
    vref = rng.random((T, H, W))

    expected = simulate(video, exposure, reset, vref, cfg, seed=5)

    step_rng = np.random.default_rng(5)
    charge = np.zeros((H, W))
    offset = chip_offset(cfg, H, W)
    for t in range(T):
        charge, bits = sensor_step(charge, video[t], exposure[t], reset[t],
                                   vref[t], cfg, offset, step_rng)
        assert np.array_equal(bits, expected[t])
