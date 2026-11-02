import numpy as np
import pytest

from cep_sim import SensorConfig, one_pixel, simulate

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
