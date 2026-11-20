import csv

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from cep_sim import SensorConfig
from cep_env import CEPEnv, epe

TEST_CFG = SensorConfig(electrons_per_step=100, full_well=1000)


class FakeDataset:
    def __init__(self, frames, flow, n=1):
        self.frames = torch.as_tensor(frames, dtype=torch.float32)
        self.flow = torch.as_tensor(flow, dtype=torch.float32)
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {"frames": self.frames, "flow_uv": self.flow}


def random_dataset(T=8, H=16, W=32, n=3):
    torch.manual_seed(0)
    return FakeDataset(torch.rand(T, 1, H, W), torch.zeros(2, H, W), n)


def make_env(dataset=None, **kw):
    return CEPEnv(dataset or random_dataset(), cfg=TEST_CFG, tile=8, **kw)


def test_passes_gymnasium_checker():
    check_env(make_env(), skip_render_check=True)


def test_episode_length_and_shapes():
    env = make_env(random_dataset(T=8, H=16, W=32))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8, 16, 32)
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
    env = make_env(FakeDataset(torch.ones(4, 1, 8, 8), torch.zeros(2, 8, 8)))
    env.reset(seed=0)
    action = np.array([[[1.0]], [[0.0]], [[0.15]]])
    firsts = []
    for _ in range(4):
        obs, *_ = env.step(action)
        firsts.append(obs[0, 0, 0])
    assert firsts == [0, 1, 1, 1]


def test_target_is_the_clip_flow():
    flow = torch.zeros(2, 8, 16)
    flow[0, :, :8] = 2.0
    env = make_env(FakeDataset(torch.ones(4, 1, 8, 16), flow))
    _, info = env.reset(seed=0)
    assert np.array_equal(env.target, flow.numpy())
    assert info["zero_epe"] == pytest.approx(1.0)


class FixedFlowModel:
    def __init__(self, flow):
        self.flow = torch.as_tensor(flow, dtype=torch.float32)[None]
        self.calls = 0
        self.input_shapes = []

    def reset(self):
        self.calls = 0

    def update(self, bits, exposure, reset, vref):
        self.calls += 1
        self.input_shapes = [tuple(x.shape) for x in (bits, exposure, reset, vref)]
        return self.flow


def moving_dataset():
    flow = torch.zeros(2, 8, 16)
    flow[0, :, :8] = 2.0
    return FakeDataset(torch.ones(4, 1, 8, 16), flow)


def true_flow():
    return moving_dataset().flow.numpy()


def half_right_flow():
    flow = np.zeros((2, 8, 16), np.float32)
    flow[0, :, :8] = 1.0
    return flow


def run_episode(env):
    env.reset(seed=0)
    rewards, done = [], False
    while not done:
        _, reward, done, _, info = env.step(env.action_space.sample())
        rewards.append(reward)
    return rewards, info


def test_epe():
    a = np.zeros((2, 2, 2))
    b = np.zeros((2, 2, 2)); b[0] = 3.0; b[1] = 4.0
    assert epe(a, b) == pytest.approx(5.0)
    assert epe(a, a) == 0.0


def test_no_flow_model_means_zero_reward():
    rewards, info = run_episode(make_env(moving_dataset()))
    assert rewards == [0.0] * 4 and "epe" not in info


def test_flow_model_gets_torch_inputs():
    model = FixedFlowModel(true_flow())
    env = make_env(moving_dataset(), flow_model=model)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    assert model.input_shapes == [(1, 1, 8, 16)] * 4


def test_anytime_reward_is_minus_epe_every_step():
    env = make_env(moving_dataset(), flow_model=FixedFlowModel(half_right_flow()))
    rewards, info = run_episode(env)
    assert rewards == pytest.approx([-0.5] * 4)
    assert info["epe"] == pytest.approx(0.5)


def test_perfect_prediction_gets_zero_penalty():
    model = FixedFlowModel(true_flow())
    rewards, _ = run_episode(make_env(moving_dataset(), flow_model=model))
    assert rewards == [0.0] * 4 and model.calls == 4


def test_terminal_reward_only_at_last_step():
    env = make_env(moving_dataset(), flow_model=FixedFlowModel(half_right_flow()),
                   reward_mode="terminal")
    rewards, _ = run_episode(env)
    assert rewards[:3] == [0.0] * 3 and rewards[3] == pytest.approx(-0.5)


def test_delta_reward_adds_up_to_total_improvement():
    env = make_env(moving_dataset(), flow_model=FixedFlowModel(half_right_flow()),
                   reward_mode="delta")
    rewards, info = run_episode(env)
    assert sum(rewards) == pytest.approx(info["zero_epe"] - info["epe"]) == pytest.approx(0.5)


def test_prediction_is_in_observation():
    env = make_env(moving_dataset(), flow_model=FixedFlowModel(true_flow()))
    env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    assert np.array_equal(obs[6:], true_flow())


def test_bad_reward_mode_raises():
    with pytest.raises(ValueError):
        make_env(reward_mode="iou")


def test_checker_passes_with_flow_model():
    check_env(make_env(moving_dataset(), flow_model=FixedFlowModel(true_flow())),
              skip_render_check=True)


def test_works_with_i2dataset(tmp_path):
    from dataset_prep.i2_dataset import I2Dataset

    (tmp_path / "clips").mkdir()
    with open(tmp_path / "train.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "clip_id", "alias", "source_file",
                                               "first_frame", "p90_motion"])
        writer.writeheader()
        for i in range(2):
            name = f"clips/clip_{i}.npz"
            flow = np.zeros((16, 32, 2), np.float32)
            flow[:, :8, 0] = 2.0
            np.savez_compressed(tmp_path / name,
                                frames=np.full((65, 16, 32), 255, np.uint8),
                                motion_magnitude=np.linalg.norm(flow, axis=2),
                                flow_uv=flow)
            writer.writerow({"file": name, "clip_id": i, "alias": "fake",
                             "source_file": "fake.mp4", "first_frame": 0,
                             "p90_motion": 2.0})

    dataset = I2Dataset(split="train", data_dir=tmp_path)
    env = CEPEnv(dataset, cfg=TEST_CFG, tile=8, num_frames=8)
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    assert np.all(env.target[0, :, :8] == 2.0) and np.all(env.target[:, :, 8:] == 0)
    steps, done = 0, False
    while not done:
        _, _, done, _, _ = env.step(env.action_space.sample())
        steps += 1
    assert steps == 8


def test_large_predictions_are_clipped_in_observation_only():
    big = true_flow() * 100
    env = make_env(moving_dataset(), flow_model=FixedFlowModel(big), flow_limit=10.0)
    env.reset(seed=0)
    obs, reward, *_ = env.step(env.action_space.sample())
    assert obs[6:].max() == 10.0
    assert reward == pytest.approx(-epe(big, true_flow()))