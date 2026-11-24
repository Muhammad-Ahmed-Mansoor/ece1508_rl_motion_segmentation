import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from cep_env import CEPEnv
from cep_rl import CEPFeatureExtractor, BitRateFlowModel, ToyDataset, Baseline, run_policy


def toy_env(**kw):
    return CEPEnv(ToyDataset(n=2, T=8, H=32, W=64), tile=16,
                  flow_model=BitRateFlowModel(), **kw)


def test_feature_extractor_output_size():
    env = toy_env()
    extractor = CEPFeatureExtractor(env.observation_space, features_dim=128)
    obs = torch.as_tensor(env.reset(seed=0)[0])[None]
    assert extractor(obs).shape == (1, 128)


def test_feature_extractor_works_for_any_resolution():
    for H, W in [(32, 64), (64, 128)]:
        env = CEPEnv(ToyDataset(n=1, T=4, H=H, W=W), tile=16)
        extractor = CEPFeatureExtractor(env.observation_space)
        assert extractor(torch.zeros(2, 8, H, W)).shape == (2, 256)


def test_bit_rate_flow_model():
    model = BitRateFlowModel(scale=2.0)
    model.reset()
    ones, zeros = torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)
    assert torch.equal(model.update(ones, ones, zeros, zeros)[:, 0], torch.full((1, 2, 2), 2.0))
    flow = model.update(zeros, ones, zeros, zeros)
    assert flow.shape == (1, 2, 2, 2)
    assert torch.equal(flow[:, 0], torch.full((1, 2, 2), 1.0))
    assert flow[:, 1].abs().sum() == 0


def test_toy_dataset_matches_env_format():
    item = ToyDataset(n=1, T=8, H=32, W=64)[0]
    assert item["frames"].shape == (8, 1, 32, 64)
    assert item["flow_uv"].shape == (2, 32, 64)
    assert (item["flow_uv"][0, :, :32] == 1).all() and (item["flow_uv"][:, :, 32:] == 0).all()


def test_run_policy_reports_return_and_epe_curve():
    env = toy_env(control=("vref",))
    good = np.zeros(env.action_space.shape, np.float32)
    good[0, :, 2:] = 1.0
    bad = np.ones(env.action_space.shape, np.float32)
    good_return, good_curve = run_policy(env, lambda o: good, episodes=2)
    bad_return, _ = run_policy(env, lambda o: bad, episodes=2)
    assert good_curve.shape == (8,)
    assert good_return > bad_return


def test_ppo_trains_on_env():
    env = toy_env(control=("vref",))
    model = PPO("CnnPolicy", env, n_steps=32, batch_size=32, n_epochs=1, seed=0,
                device="cpu",
                policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                                   normalize_images=False))
    model.learn(total_timesteps=64)
    action, _ = model.predict(env.reset(seed=0)[0], deterministic=True)
    assert action.shape == env.action_space.shape


def test_baselines_give_valid_actions():
    for control in [("vref",), ("exposure", "reset", "vref")]:
        env = toy_env(control=control)
        obs, _ = env.reset(seed=0)
        for kind in ("fixed", "cyclic", "random"):
            action = Baseline(env, kind)(obs)
            assert action.shape == env.action_space.shape
            assert env.action_space.contains(action)


def test_baselines_keep_exposure_on_and_reset_off():
    env = toy_env()
    obs, _ = env.reset(seed=0)
    exposure, reset, _ = env.decode_action(Baseline(env, "random")(obs))
    assert exposure.min() == 1 and reset.max() == 0


def test_fixed_baseline_uses_one_vref():
    env = toy_env(control=("vref",))
    obs, _ = env.reset(seed=0)
    assert np.all(Baseline(env, "fixed", vref=0.3)(obs) == np.float32(0.3))


def test_cyclic_baseline_steps_through_levels():
    env = toy_env(control=("vref",))
    policy = Baseline(env, "cyclic", levels=(0.2, 0.6))
    obs, _ = env.reset(seed=0)
    seen = []
    for _ in range(4):
        action = policy(obs)
        seen.append(float(action[0, 0, 0]))
        obs, *_ = env.step(action)
    assert seen == pytest.approx([0.2, 0.6, 0.2, 0.6])


def test_baselines_run_through_run_policy():
    env = toy_env(control=("vref",))
    for kind in ("fixed", "cyclic", "random"):
        ret, curve = run_policy(env, Baseline(env, kind), episodes=2)
        assert np.isfinite(ret) and curve.shape == (8,)


def test_unknown_baseline_raises():
    with pytest.raises(ValueError):
        Baseline(toy_env(), "smart")
