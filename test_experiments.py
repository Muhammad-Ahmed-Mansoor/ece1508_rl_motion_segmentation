import argparse

from stable_baselines3 import A2C, PPO

from cep_env import CEPEnv
from cep_rl import CEPFeatureExtractor, BitRateFlowModel, ToyDataset
from evaluate import CONDITIONS, evaluate_all, plot_curves
from train import build_env


def make_env(cfg):
    return CEPEnv(ToyDataset(n=2, T=8, H=32, W=64), cfg=cfg, tile=16, control=("vref",),
                  flow_model=BitRateFlowModel())


def tiny_model(algo):
    kwargs = dict(n_steps=16, batch_size=16, n_epochs=1) if algo is PPO else dict(n_steps=8)
    model = algo("CnnPolicy", make_env(None), seed=0, device="cpu",
                 policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                                    normalize_images=False), **kwargs)
    return model.learn(total_timesteps=16)


def test_build_env_from_train_args():
    args = argparse.Namespace(toy=True, resolution="128x64", num_frames=8, vref_only=True,
                              noise=True, tile=16, reward_mode="anytime", sim_device="cpu")
    env = build_env(args)
    assert env.control == ("vref",) and env.T == 8 and env.cfg.shot_noise


def test_evaluate_all_covers_baselines_agents_and_conditions():
    agents = {"PPO": tiny_model(PPO), "A2C": tiny_model(A2C)}
    results = evaluate_all(make_env, agents, episodes=2)
    assert set(results) == set(CONDITIONS)
    for res in results.values():
        assert set(res["methods"]) == {"fixed", "cyclic", "random", "PPO", "A2C"}
        assert all(len(m["epe_curve"]) == 8 for m in res["methods"].values())
        assert res["zero_epe"] > 0


def test_plot_curves_writes_png(tmp_path):
    results = evaluate_all(make_env, {}, episodes=1)
    plot_curves(results, tmp_path / "curves.png")
    assert (tmp_path / "curves.png").stat().st_size > 0
