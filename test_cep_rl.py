from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from estimator import DEFAULT_PKG

if not (Path(DEFAULT_PKG) / "src" / "simulator.py").is_file():
    pytest.skip("estimator package not found", allow_module_level=True)

from cep_env import CEPEnv, to_action
from cep_rl import AgentPolicy, Baseline, CEPFeatureExtractor, ToyDataset, run_policy
from test_cep_env import FakeEstimator


def toy_env(**kw):
    return CEPEnv(ToyDataset(n=2, T=8), FakeEstimator(), tile=16, **kw)


def small_ppo(env):
    return PPO("CnnPolicy", env, n_steps=16, batch_size=16, n_epochs=1, seed=0, device="cpu",
               policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                                  normalize_images=False))


def test_feature_extractor_output_size():
    env = toy_env()
    extractor = CEPFeatureExtractor(env.observation_space, features_dim=128)
    obs = torch.as_tensor(env.reset(seed=0)[0])[None]
    assert extractor(obs).shape == (1, 128)


def test_toy_dataset_left_half_moves_right():
    item = ToyDataset(n=1, T=8)[0]
    f = item["frames"]
    assert f.shape == (8, 32, 64) and f.dtype == np.uint8
    assert np.array_equal(f[1, :, 1:32], f[0, :, 0:31])
    assert np.array_equal(f[0, :, 32:], f[7, :, 32:])
    assert (item["magnitude"][:, :32] == 1).all() and (item["magnitude"][:, 32:] == 0).all()


def test_baselines_give_pixel_codes():
    env = toy_env()
    obs, _ = env.reset(seed=0)
    for kind in Baseline.KINDS:
        reset, exposure, frac = Baseline(env, kind)(obs)
        assert reset.shape == exposure.shape == frac.shape == (32, 64)
        assert reset.dtype == exposure.dtype == bool
        assert ((frac > 0) & (frac <= 1)).all()


def test_random_baseline_is_reproducible():
    env = toy_env()
    a, b = Baseline(env, "random"), Baseline(env, "random")
    a.reset(3)
    b.reset(3)
    assert all(np.array_equal(x, y) for x, y in zip(a(None), b(None)))


def test_ref8_resets_every_8_steps_and_stays_exposed():
    env = toy_env()
    policy = Baseline(env, "ref8")
    steps = [policy(None) for _ in range(16)]
    resets = [s[0].all() for s in steps]
    assert resets == [t % 8 == 0 for t in range(16)]
    assert all(s[1].all() for s in steps)
    assert np.array_equal(steps[0][2], steps[8][2])


def test_sweep_and_fixed_never_turn_exposure_off():
    env = toy_env()
    for kind in ("sweep", "fixed"):
        policy = Baseline(env, kind)
        assert all(policy(None)[1].all() for _ in range(8))
    reset, _, frac = Baseline(env, "fixed", threshold=0.25)(None)
    assert not reset.any() and np.allclose(frac, 2.0 ** -2)


def test_middle_baseline_matches_the_zero_action_statistics():
    env = toy_env()
    reset, exposure, _ = Baseline(env, "middle")(None)
    assert 0.2 < reset.mean() < 0.3 and 0.7 < exposure.mean() < 0.8


def test_middle_baseline_takes_custom_statistics():
    env = toy_env()
    reset, exposure, frac = Baseline(env, "middle", p=0.0, q=1.0, c=1.0)(None)
    assert not reset.any() and exposure.all()
    assert (to_action(frac) >= 0.5 - 1e-6).all()


def test_unknown_baseline_raises():
    with pytest.raises(ValueError):
        Baseline(toy_env(), "smart")


def test_clip_indices_spread_over_the_dataset():
    from cep_rl import clip_indices
    assert clip_indices(100, 4) == [0, 25, 50, 75]
    assert clip_indices(3, 5) == [0, 1, 2, 3, 4]


def test_run_policy_reports_return_and_curve():
    env = toy_env()
    ret, curve = run_policy(env, Baseline(env, "random"), episodes=2)
    assert curve.shape == (8,)
    assert ret == pytest.approx(-curve.sum())


def test_ppo_trains_and_agent_policy_gives_codes():
    env = toy_env()
    model = small_ppo(env).learn(total_timesteps=32)
    policy = AgentPolicy(model, env)
    reset, exposure, frac = policy(env.reset(seed=0)[0])
    assert reset.shape == (32, 64)
    ret, curve = run_policy(env, policy, episodes=1)
    assert np.isfinite(ret) and curve.shape == (8,)
