from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from estimator import DEFAULT_PKG

if not (Path(DEFAULT_PKG) / "src" / "simulator.py").is_file():
    pytest.skip("estimator package not found", allow_module_level=True)

from cep_env import CEPEnv, NoiseConfig, mag_bal, to_action, to_fraction
from cep_rl import ToyDataset
from estimator import A1Estimator, V2Dataset, simulator


class FakeEstimator:
    tau = 0.1

    def reset(self):
        self.inputs = []
        self.total = None

    def step(self, x_t):
        self.inputs.append(x_t.clone())
        self.total = x_t[0, 0] if self.total is None else self.total + x_t[0, 0]
        mag = self.total / len(self.inputs)
        return torch.stack([torch.zeros_like(mag), torch.zeros_like(mag), mag])


def make_env(T=8, **kw):
    return CEPEnv(ToyDataset(n=2, T=T), FakeEstimator(), tile=16, **kw)


def run_episode(env, action_fn, seed=0):
    env.reset(seed=seed, options={"index": 0})
    rewards, infos, done = [], [], False
    while not done:
        _, reward, done, _, info = env.step(action_fn())
        rewards.append(reward)
        infos.append(info)
    return rewards, infos


def test_passes_gymnasium_checker():
    check_env(make_env(), skip_render_check=True)


def test_episode_length_and_shapes():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (9, 32, 64)
    assert env.action_space.shape == (3, 2, 4)
    rewards, _ = run_episode(env, env.action_space.sample)
    assert len(rewards) == 8


def test_num_frames_shortens_the_episode():
    env = make_env(T=16, num_frames=5)
    rewards, _ = run_episode(env, env.action_space.sample)
    assert len(rewards) == 5


def test_decode_action_sets_per_tile_statistics():
    env = make_env()
    env.reset(seed=0)
    action = np.full(env.action_space.shape, -1.0, np.float32)
    action[0, 0, 0] = 1.0
    action[1] = 1.0
    action[2, 1, 3] = 1.0
    reset, exposure, frac = env.decode_action(action)
    assert reset.shape == exposure.shape == frac.shape == (32, 64)
    assert 0.35 < reset[:16, :16].mean() < 0.65
    assert not reset[16:].any() and not reset[:, 16:].any()
    assert exposure.all()
    assert (frac[16:, 48:] <= 2.0 ** -4 + 1e-6).all()
    assert (frac[:16, :48] >= 2.0 ** -4 - 1e-6).all()


def test_zero_action_is_the_middle_of_the_training_policy():
    env = make_env(T=8)
    env.reset(seed=0)
    reset, exposure, frac = env.decode_action(np.zeros(env.action_space.shape, np.float32))
    assert 0.2 < reset.mean() < 0.3
    assert 0.7 < exposure.mean() < 0.8
    u = to_action(frac)
    assert u.min() < 0.05 and u.max() > 0.95 and 0.45 < u.mean() < 0.55


def test_codes_are_drawn_per_pixel():
    env = make_env()
    env.reset(seed=0)
    action = np.zeros(env.action_space.shape, np.float32)
    first, second = env.decode_action(action), env.decode_action(action)
    assert not np.array_equal(first[0], second[0])
    assert 0 < first[0][:16, :16].mean() < 1


def test_tile_zero_uses_one_setting_for_the_whole_frame():
    env = CEPEnv(ToyDataset(n=2, T=8), FakeEstimator(), tile=0)
    env.reset(seed=0)
    assert env.action_space.shape == (3, 1, 1)
    action = np.array([1.0, 1.0, -1.0], np.float32).reshape(3, 1, 1)
    reset, exposure, frac = env.decode_action(action)
    assert reset.shape == (32, 64) and 0.4 < reset.mean() < 0.6 and exposure.all()
    assert (to_action(frac) <= 0.5 + 1e-6).all()
    check_env(env, skip_render_check=True)


def test_threshold_only_control_uses_defaults():
    env = make_env(control=("threshold",))
    env.reset(seed=0)
    assert env.action_space.shape == (1, 2, 4)
    reset, exposure, frac = env.decode_action(np.ones((1, 2, 4), np.float32))
    assert not reset.any() and exposure.all()
    assert (to_action(frac) >= 0.5 - 1e-6).all()


def test_fraction_and_action_are_inverse():
    a = np.linspace(0, 1, 9)
    assert np.allclose(to_action(to_fraction(a)), a, atol=1e-6)


def test_mag_bal():
    target = np.zeros((2, 4), np.float32)
    target[0] = 1.0
    assert mag_bal(np.zeros_like(target), target, 0.1) == pytest.approx(0.5)
    assert mag_bal(np.ones_like(target), target, 0.1) == pytest.approx(0.5)
    assert mag_bal(target, target, 0.1) == 0.0
    assert mag_bal(np.full((2, 4), 0.2), np.zeros((2, 4)), 0.1) == pytest.approx(0.2)


def test_reset_reports_zero_prediction_error():
    env = make_env()
    _, info = env.reset(seed=0)
    assert info["zero_mag_bal"] == pytest.approx(0.5)


def test_anytime_reward_is_minus_error_every_step():
    env = make_env()
    rewards, infos = run_episode(env, env.action_space.sample)
    assert rewards == pytest.approx([-i["mag_bal"] for i in infos])


def test_terminal_reward_only_at_the_end():
    env = make_env(reward_mode="terminal")
    rewards, infos = run_episode(env, env.action_space.sample)
    assert all(r == 0 for r in rewards[:-1])
    assert rewards[-1] == pytest.approx(-infos[-1]["mag_bal"])


def test_delta_rewards_sum_to_total_improvement():
    env = make_env(reward_mode="delta")
    rewards, infos = run_episode(env, env.action_space.sample)
    assert sum(rewards) == pytest.approx(infos[0]["zero_mag_bal"] - infos[-1]["mag_bal"])


def test_matches_package_simulator():
    env = make_env()
    env.reset(seed=0, options={"index": 1})
    codes = []
    for _ in range(env.T):
        codes.append(env.decode_action(env.action_space.sample()))
        env.apply_codes(*codes[-1])
    R, E, F = (torch.as_tensor(np.stack(c))[None] for c in zip(*codes))
    expected = simulator().simulate(env.L[None], R, E, F.float())
    assert torch.equal(torch.stack(env.estimator.inputs, 1), expected)


def test_a1_closed_loop_matches_batched_forward():
    est = A1Estimator()
    env = CEPEnv(ToyDataset(n=1, T=8), est, tile=16)
    env.reset(seed=0, options={"index": 0})
    xs, preds, done = [], [], False
    while not done:
        codes = env.decode_action(env.action_space.sample())
        _, _, done, _, _ = env.apply_codes(*codes)
        preds.append(torch.as_tensor(env.pred))
        R, E, F = (torch.as_tensor(np.asarray(c))[None] for c in codes)
        xs.append((R, E, F))
    from src.models.common import raw_to_uvm
    R, E, F = (torch.stack(c, 1) for c in zip(*xs))
    x = simulator().simulate(env.L[None], R, E, F.float())
    with torch.inference_mode():
        full = raw_to_uvm(est.model.predict(x, list(range(8))), est.head)[0] * est.scale
    assert torch.allclose(full, torch.stack(preds), atol=1e-4)


def test_clean_sensor_is_deterministic():
    env = make_env()
    codes = env.decode_action(np.full(env.action_space.shape, 0.3, np.float32))
    bits = []
    for seed in (0, 1):
        env.reset(seed=seed, options={"index": 0})
        bits.append([env.apply_codes(*codes)[0][0] for _ in range(4)])
    assert np.array_equal(bits[0], bits[1])


def test_noise_changes_bits():
    clean, noisy = make_env(), make_env(noise=NoiseConfig())
    codes = clean.decode_action(np.full(clean.action_space.shape, 0.3, np.float32))
    out = []
    for env in (clean, noisy):
        env.reset(seed=0, options={"index": 0})
        out.append(np.stack([env.apply_codes(*codes)[0][0] for _ in range(8)]))
    assert out[0].shape == out[1].shape
    assert not np.array_equal(out[0], out[1])


def test_fixed_offset_is_the_same_chip_every_episode():
    env = make_env(noise=NoiseConfig(offset_std=10.0))
    env.reset(seed=0)
    first = env.offset.clone()
    env.reset(seed=5)
    assert torch.equal(first, env.offset)


def test_v2_dataset_reads_clips_and_skips_exclusions(tmp_path):
    rows = []
    for i in range(3):
        np.savez(tmp_path / f"c{i}.npz", frames=np.full((65, 4, 8), i, np.uint8),
                 motion_magnitude=np.full((4, 8), i, np.float16),
                 flow_uv=np.zeros((4, 8, 2), np.float16))
        rows.append({"file": f"c{i}.npz", "clip_id": f"c{i}", "alias": "a", "split": "train"})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"clip_id": ["c1"], "reason": ["x"]}).to_csv(tmp_path / "ex.csv", index=False)
    ds = V2Dataset("train", processed=tmp_path, exclusions=tmp_path / "ex.csv")
    assert len(ds) == 2 and ds.clip_ids == ["c0", "c2"]
    item = ds[1]
    assert item["frames"].shape == (65, 4, 8) and item["frames"].dtype == np.uint8
    assert item["magnitude"].dtype == np.float32 and item["magnitude"][0, 0] == 2
    assert item["flow_uv"].shape == (2, 4, 8)


def test_relative_reward_is_zero_for_the_middle_action():
    env = make_env(relative=True)
    rewards, infos = run_episode(env, lambda: np.zeros(env.action_space.shape, np.float32))
    assert rewards == pytest.approx([0.0] * len(rewards), abs=1e-12)
    assert all(i["mag_bal"] == i["ref_mag_bal"] for i in infos)


def test_relative_reward_is_improvement_over_middle():
    env = make_env(relative=True)
    rewards, infos = run_episode(env, env.action_space.sample)
    assert rewards == pytest.approx([i["ref_mag_bal"] - i["mag_bal"] for i in infos])


def test_reference_does_not_change_the_agent_episode():
    errors = []
    for relative in (False, True):
        env = make_env(relative=relative, noise=NoiseConfig())
        actions = np.random.default_rng(0).uniform(-1, 1, (env.T, *env.action_space.shape))
        it = iter(actions.astype(np.float32))
        _, infos = run_episode(env, lambda: next(it))
        errors.append([i["mag_bal"] for i in infos])
    assert errors[0] == errors[1]


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        make_env(control=("vref",))
    with pytest.raises(ValueError):
        make_env(reward_mode="iou")
    with pytest.raises(ValueError):
        CEPEnv(ToyDataset(n=1), FakeEstimator(), tile=24)


def test_noise_list_draws_one_level_per_episode():
    levels = [None, NoiseConfig(electrons_per_step=50.0)]
    env = make_env(noise=levels)
    seen = set()
    for seed in range(12):
        env.reset(seed=seed, options={"index": 0})
        seen.add(env.noise is None)
    assert seen == {True, False}
    env.reset(seed=3, options={"index": 0})
    first = env.noise
    env.reset(seed=3, options={"index": 0})
    assert env.noise is first