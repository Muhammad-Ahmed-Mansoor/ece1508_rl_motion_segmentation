import csv

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from cep_sim import SensorConfig
from cep_env import CEPEnv, iou

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


class FakeDataset:
    """Same items as I2Dataset, built in memory for tests."""

    def __init__(self, frames, magnitude, n=1):
        self.frames = torch.as_tensor(frames, dtype=torch.float32)
        self.magnitude = torch.as_tensor(magnitude, dtype=torch.float32)
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"frames": self.frames, "motion_magnitude": self.magnitude}


def random_dataset(T=8, H=16, W=32, n=3):
    torch.manual_seed(0)
    return FakeDataset(torch.rand(T, 1, H, W), torch.zeros(1, H, W), n)


def make_env(dataset=None, **kw):
    return CEPEnv(dataset or random_dataset(), motion_threshold=0.5, cfg=TEST_CFG,
                  tile=8, **kw)


def test_passes_gymnasium_checker():
    check_env(make_env(), skip_render_check=True)


def test_episode_length_and_shapes():
    env = make_env(random_dataset(T=8, H=16, W=32))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (7, 16, 32)
    assert env.action_space.shape == (3, 2, 4)
    steps, done = 0, False
    while not done:
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        steps += 1
    assert steps == 8


def test_num_frames_shortens_the_episode():
    env = make_env(random_dataset(T=65), num_frames=32)
    env.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 32


def test_tile_action_covers_its_block():
    env = make_env()
    action = np.zeros((3, 2, 4))
    action[2, 0, 1] = 0.7
    _, _, vref = env.decode_action(action)
    assert np.all(vref[0:8, 8:16] == 0.7)
    assert np.all(vref[8:, :] == 0.0)


def test_exposure_and_reset_are_thresholded():
    env = make_env()
    action = np.full((3, 2, 4), 0.6)
    action[0] = 0.4
    exposure, reset, _ = env.decode_action(action)
    assert exposure.max() == 0 and reset.min() == 1


def test_vref_only_control_uses_defaults():
    env = make_env(control=("vref",))
    assert env.action_space.shape == (1, 2, 4)
    exposure, reset, vref = env.decode_action(np.full((1, 2, 4), 0.3))
    assert exposure.min() == 1 and reset.max() == 0 and np.allclose(vref, 0.3)


def test_tile_must_divide_image():
    with pytest.raises(ValueError):
        make_env(random_dataset(H=16, W=30))


def test_env_bits_match_sensor_physics():
    env = make_env(FakeDataset(torch.ones(4, 1, 8, 8), torch.zeros(1, 8, 8)))
    env.reset(seed=0)
    action = np.array([[[1.0]], [[0.0]], [[0.15]]])
    firsts = []
    for _ in range(4):
        obs, *_ = env.step(action)
        firsts.append(obs[0, 0, 0])
    assert firsts == [0, 1, 1, 1]


def test_motion_threshold_decides_the_mask():
    magnitude = torch.zeros(1, 8, 16)
    magnitude[:, :, :8] = 2.0
    magnitude[:, :, 8:12] = 0.05
    data = FakeDataset(torch.ones(4, 1, 8, 16), magnitude)
    strict = CEPEnv(data, motion_threshold=0.5, cfg=TEST_CFG, tile=8)
    loose = CEPEnv(data, motion_threshold=0.01, cfg=TEST_CFG, tile=8)
    strict.reset(seed=0); loose.reset(seed=0)
    assert strict.mask[:, :8].all() and not strict.mask[:, 8:].any()
    assert loose.mask[:, :12].all() and not loose.mask[:, 12:].any()


# ---- segmentation reward ----

class FixedSegmenter:
    """Fake segmenter for tests: always predicts the same mask, in torch format."""

    def __init__(self, mask):
        self.mask = torch.as_tensor(mask, dtype=torch.float32)[None, None]
        self.calls = 0
        self.input_shapes = []

    def reset(self):
        self.calls = 0

    def update(self, bits, exposure, reset, vref):
        self.calls += 1
        self.input_shapes = [tuple(x.shape) for x in (bits, exposure, reset, vref)]
        return self.mask


def masked_dataset():
    magnitude = torch.zeros(1, 8, 16)
    magnitude[:, :, :8] = 1.0
    return FakeDataset(torch.ones(4, 1, 8, 16), magnitude)


def left_half():
    mask = np.zeros((8, 16), bool)
    mask[:, :8] = True
    return mask


def test_iou():
    a = np.zeros((4, 4), bool); a[:2] = True
    b = np.zeros((4, 4), bool); b[1:3] = True
    assert iou(a, b) == 4 / 12
    assert iou(a, a) == 1.0
    assert iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0


def test_no_segmenter_means_zero_reward():
    env = make_env(masked_dataset())
    env.reset(seed=0)
    done = False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        assert reward == 0.0 and "iou" not in info


def test_segmenter_gets_torch_inputs():
    seg = FixedSegmenter(left_half())
    env = make_env(masked_dataset(), segmenter=seg)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert seg.input_shapes == [(1, 1, 8, 16)] * 4


def test_terminal_reward_is_final_iou():
    perfect = FixedSegmenter(left_half())
    env = make_env(masked_dataset(), segmenter=perfect)
    env.reset(seed=0)
    rewards, done = [], False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        rewards.append(reward)
    assert rewards == [0.0, 0.0, 0.0, 1.0]
    assert perfect.calls == 4


def test_delta_reward_adds_up_to_final_iou():
    half_right = np.zeros((8, 16), bool); half_right[:, :4] = True
    env = make_env(masked_dataset(), segmenter=FixedSegmenter(half_right),
                   reward_mode="delta")
    env.reset(seed=0)
    total, done = 0.0, False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        total += reward
    assert abs(total - 0.5) < 1e-9 and info["iou"] == 0.5


def test_prediction_is_in_observation():
    env = make_env(masked_dataset(), segmenter=FixedSegmenter(left_half()))
    env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    assert np.array_equal(obs[6], left_half().astype(float))


def test_checker_passes_with_segmenter():
    check_env(make_env(masked_dataset(), segmenter=FixedSegmenter(left_half())),
              skip_render_check=True)


# ---- the real I2Dataset class, on a tiny fake dataset on disk ----

def test_works_with_i2dataset(tmp_path):
    from dataset_prep.i2_dataset import I2Dataset

    (tmp_path / "clips").mkdir()
    with open(tmp_path / "train.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "clip_id", "alias", "source_file",
                                               "first_frame", "p90_motion"])
        writer.writeheader()
        for i in range(2):
            name = f"clips/clip_{i}.npz"
            magnitude = np.zeros((16, 32), np.float32)
            magnitude[:, :8] = 2.0
            np.savez_compressed(tmp_path / name,
                                frames=np.full((65, 16, 32), 255, np.uint8),
                                motion_magnitude=magnitude,
                                flow_uv=np.zeros((16, 32, 2), np.float32))
            writer.writerow({"file": name, "clip_id": i, "alias": "fake",
                             "source_file": "fake.mp4", "first_frame": 0,
                             "p90_motion": 2.0})

    dataset = I2Dataset(split="train", data_dir=tmp_path)
    env = CEPEnv(dataset, motion_threshold=0.5, cfg=TEST_CFG, tile=8, num_frames=8)
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    assert env.mask[:, :8].all() and not env.mask[:, 8:].any()
    steps, done = 0, False
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 8
