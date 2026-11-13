import numpy as np
import pytest
import torch

from cep_sim import SensorConfig, one_pixel, simulate, sensor_step, chip_offset

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


def clip(values):
    """(T, H, W) -> (1, T, 1, H, W): one clip in I2Dataset batch shape."""
    return torch.as_tensor(np.asarray(values, dtype=np.float32))[None, :, None]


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
    B, T, H, W = 2, 6, 2, 3
    frames = rng.random((B, T, 1, H, W))
    exposure = rng.integers(0, 2, (B, T, 1, H, W))
    reset = rng.integers(0, 2, (B, T, 1, H, W))
    vref = rng.random((B, T, 1, H, W))

    bits = simulate(frames, exposure, reset, vref, TEST_CFG)

    for b in range(B):
        for i in range(H):
            for j in range(W):
                expected = one_pixel(frames[b, :, 0, i, j], exposure[b, :, 0, i, j],
                                     reset[b, :, 0, i, j], vref[b, :, 0, i, j], TEST_CFG)
                assert bits[b, :, 0, i, j].tolist() == expected


def test_output_shape_matches_dataloader_batch():
    frames = torch.rand(4, 65, 1, 16, 32)
    bits = simulate(frames, 1, 0, 0.5, TEST_CFG)
    assert bits.shape == (4, 65, 1, 16, 32)
    assert set(bits.unique().tolist()) <= {0.0, 1.0}


def test_global_codes_broadcast():
    frames = torch.ones(2, 5, 1, 4, 4)
    vref = torch.full((1, 5, 1, 1, 1), 0.15)
    bits = simulate(frames, 1, 0, vref, TEST_CFG)
    assert bits[:, 0].max() == 0 and bits[:, 1:].min() == 1


def test_pixels_are_independent():
    frames = clip(np.ones((4, 1, 2)))
    exposure = clip(np.zeros((4, 1, 2))); exposure[0, :, 0, 0, 0] = 1
    bits = simulate(frames, exposure, 0, 0.15, TEST_CFG)
    assert bits[0, :, 0, 0, 0].tolist() == [0, 1, 1, 1]
    assert bits[0, :, 0, 0, 1].tolist() == [0, 0, 0, 0]


def test_higher_vref_needs_more_charge():
    bits = one_pixel([1] * 5, [1] * 5, [0] * 5, [0.45] * 5, TEST_CFG)
    assert bits == [0, 0, 0, 0, 1]


def test_each_pixel_can_have_its_own_vref():
    frames = clip(np.ones((5, 1, 2)))
    vref = clip(np.zeros((5, 1, 2))); vref[0, :, 0, 0, 0] = 0.15; vref[0, :, 0, 0, 1] = 0.45
    bits = simulate(frames, 1, 0, vref, TEST_CFG)
    assert bits[0, :, 0, 0, 0].tolist() == [0, 1, 1, 1, 1]
    assert bits[0, :, 0, 0, 1].tolist() == [0, 0, 0, 0, 1]


def test_full_well_caps_charge():
    bits = one_pixel([1] * 15, [1] * 15, [0] * 15, [1.0] * 15, TEST_CFG)
    assert bits == [0] * 15


def test_vref_out_of_range_raises():
    with pytest.raises(ValueError):
        simulate(torch.ones(1, 2, 1, 1, 1), 1, 0, 1.5, TEST_CFG)


def test_wrong_frame_shape_raises():
    with pytest.raises(ValueError):
        simulate(torch.ones(2, 4, 4), 1, 0, 0.5, TEST_CFG)


def test_code_shape_mismatch_raises():
    with pytest.raises(ValueError):
        simulate(torch.ones(1, 3, 1, 4, 4), torch.ones(1, 3, 1, 5, 5), 0, 0.5, TEST_CFG)


def test_non_square_image():
    bits = simulate(torch.ones(1, 3, 1, 4, 8), 1, 0, 0.15, TEST_CFG)
    assert bits.shape == (1, 3, 1, 4, 8)


# ---- noise ----

def test_same_seed_gives_same_bits():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000,
                       shot_noise=True, read_noise_std=20, offset_std=10)
    frames = torch.full((2, 5, 1, 8, 8), 0.5)
    args = (frames, 1, 0, 0.1, cfg)
    assert torch.equal(simulate(*args, seed=1), simulate(*args, seed=1))
    assert not torch.equal(simulate(*args, seed=1), simulate(*args, seed=2))


def test_shot_noise_flips_bits_near_threshold():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, shot_noise=True)
    bits = simulate(torch.ones(1, 1, 1, 100, 100), 1, 0, 0.1, cfg, seed=0)
    assert 0.35 < bits.mean() < 0.6


def test_read_noise_fires_without_light():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, read_noise_std=20)
    bits = simulate(torch.ones(1, 10, 1, 50, 50), 0, 0, 0.0, cfg, seed=0)
    assert 0.4 < bits.mean() < 0.6
    assert (bits.amin(dim=1) != bits.amax(dim=1)).any()


def test_offset_is_fixed_over_time():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, offset_std=20)
    bits = simulate(torch.ones(1, 10, 1, 50, 50), 0, 0, 0.0, cfg, seed=0)
    assert 0.4 < bits.mean() < 0.6
    assert (bits.amin(dim=1) == bits.amax(dim=1)).all()


def test_offset_is_same_chip_across_frames_and_batch():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000, offset_std=20)
    frames = torch.ones(2, 1, 1, 50, 50)
    frame1 = simulate(frames, 0, 0, 0.0, cfg, seed=1)
    frame2 = simulate(frames, 0, 0, 0.0, cfg, seed=2)
    other_chip = simulate(frames, 0, 0, 0.0,
                          SensorConfig(electrons_per_step=100, full_well=1000,
                                       offset_std=20, offset_seed=7), seed=1)
    assert torch.equal(frame1, frame2)
    assert torch.equal(frame1[0], frame1[1])
    assert not torch.equal(frame1, other_chip)


def test_stepping_one_by_one_matches_simulate():
    cfg = SensorConfig(electrons_per_step=100, full_well=1000,
                       shot_noise=True, read_noise_std=20, offset_std=10)
    torch.manual_seed(0)
    B, T, H, W = 2, 6, 4, 8
    frames = torch.rand(B, T, 1, H, W)
    exposure = torch.randint(0, 2, (B, T, 1, H, W)).float()
    reset = torch.randint(0, 2, (B, T, 1, H, W)).float()
    vref = torch.rand(B, T, 1, H, W)

    expected = simulate(frames, exposure, reset, vref, cfg, seed=5)

    gen = torch.Generator().manual_seed(5)
    charge = torch.zeros(B, 1, H, W)
    offset = chip_offset(cfg, H, W)
    for t in range(T):
        charge, bits = sensor_step(charge, frames[:, t], exposure[:, t], reset[:, t],
                                   vref[:, t], cfg, offset, gen)
        assert torch.equal(bits, expected[:, t])
