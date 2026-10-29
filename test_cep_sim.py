import numpy as np

from cep_sim import one_pixel, simulate


def test_hand_calculated_table():
    bits = one_pixel(
        intensities=[1, 1, 1, 1],
        exposure=[1, 1, 0, 1],
        reset=[0, 0, 0, 1],
        vref=[150, 150, 150, 150],
    )
    assert bits == [0, 1, 1, 0]


def test_simulate_matches_one_pixel():
    # Random 2x3 image over 6 steps; every pixel has its own codes.
    rng = np.random.default_rng(0)
    T, H, W = 6, 2, 3
    video = rng.random((T, H, W))
    exposure = rng.integers(0, 2, (T, H, W))
    reset = rng.integers(0, 2, (T, H, W))
    vref = rng.choice([50, 150, 300], (T, H, W))

    bits = simulate(video, exposure, reset, vref)

    # Check each pixel against the trusted single-pixel version.
    for i in range(H):
        for j in range(W):
            expected = one_pixel(video[:, i, j], exposure[:, i, j],
                                 reset[:, i, j], vref[:, i, j])
            assert list(bits[:, i, j]) == expected


def test_pixels_are_independent():
    # Left pixel exposes, right pixel never does.
    video = np.ones((4, 1, 2))
    exposure = np.zeros((4, 1, 2)); exposure[:, 0, 0] = 1
    reset = np.zeros((4, 1, 2))
    vref = np.full((4, 1, 2), 150)

    bits = simulate(video, exposure, reset, vref)
    assert list(bits[:, 0, 0]) == [0, 1, 1, 1]
    assert list(bits[:, 0, 1]) == [0, 0, 0, 0]
