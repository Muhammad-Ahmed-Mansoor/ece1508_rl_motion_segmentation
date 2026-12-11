import argparse
from pathlib import Path

import pytest
from stable_baselines3 import A2C, PPO

from estimator import A1_CKPT, DEFAULT_PKG

if not (Path(DEFAULT_PKG) / "src" / "simulator.py").is_file():
    pytest.skip("estimator package not found", allow_module_level=True)

from cep_env import CEPEnv
from cep_rl import Baseline, CEPFeatureExtractor, ToyDataset
from evaluate import CONDITIONS, evaluate_all, plot_curves
from test_cep_env import FakeEstimator
from train import build_env


def make_env(noise):
    return CEPEnv(ToyDataset(n=2, T=8), FakeEstimator(), tile=16, noise=noise)


def tiny_model(algo):
    kwargs = dict(n_steps=16, batch_size=16, n_epochs=1) if algo is PPO else dict(n_steps=8)
    model = algo("CnnPolicy", make_env(None), seed=0, device="cpu",
                 policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                                    normalize_images=False), **kwargs)
    return model.learn(total_timesteps=16)


def test_build_env_uses_the_a1_estimator():
    args = argparse.Namespace(toy=True, pkg=DEFAULT_PKG, ckpt=A1_CKPT, env_device="cpu",
                              tile=16, control="threshold", reward_mode="anytime", num_frames=4)
    env = build_env(args)
    assert env.control == ("threshold",) and env.T == 4
    assert type(env.estimator).__name__ == "A1Estimator"
    env.reset(seed=0)
    _, reward, *_ = env.step(env.action_space.sample())
    assert reward < 0


def test_evaluate_all_covers_baselines_agents_and_conditions():
    agents = {"PPO": tiny_model(PPO), "A2C": tiny_model(A2C)}
    results = evaluate_all(make_env, agents, episodes=2)
    assert set(results) == set(CONDITIONS)
    for res in results.values():
        assert set(res["methods"]) == set(Baseline.KINDS) | {"PPO", "A2C"}
        assert all(len(m["curve"]) == 8 for m in res["methods"].values())
        assert res["zero_mag_bal"] > 0


def test_plot_curves_writes_png(tmp_path):
    results = evaluate_all(make_env, {}, episodes=1)
    plot_curves(results, tmp_path / "curves.png")
    assert (tmp_path / "curves.png").stat().st_size > 0


def test_sweep_changes_one_statistic_at_a_time(tmp_path):
    from sweep import MIDDLE, configs, plot_sweep, run_sweep
    cfgs = configs()
    assert len(cfgs) == 8 and MIDDLE in cfgs
    assert all(sum(c[k] != MIDDLE[k] for k in MIDDLE) <= 1 for c in cfgs)
    results = run_sweep(make_env(None), episodes=1)
    assert len(results["configs"]) == 8 and results["random"] > 0
    plot_sweep(results, tmp_path / "sweep.png")
    assert (tmp_path / "sweep.png").stat().st_size > 0


def test_apply_settings_uses_the_trained_tile_and_control(tmp_path):
    import json
    from train import apply_settings
    (tmp_path / "args.json").write_text(json.dumps({"tile": 0, "control": "threshold", "seed": 3}))
    args = argparse.Namespace(tile=16, control="all", seed=0)
    apply_settings(args, [str(tmp_path / "model.zip"), None])
    assert args.tile == 0 and args.control == "threshold" and args.seed == 0


def test_plot_training_reads_monitor_logs(tmp_path):
    from plot_training import episode_returns, parse_groups, plot_groups
    for seed in range(2):
        monitor = tmp_path / f"run{seed}" / "monitor"
        monitor.mkdir(parents=True)
        for env in range(2):
            rows = "\n".join(f"{-1 + 0.01 * k},65,{k + env * 0.5}" for k in range(30))
            (monitor / f"{env}.monitor.csv").write_text('#{"t_start": 0}\nr,l,t\n' + rows + "\n")
    steps, returns = episode_returns(tmp_path / "run0")
    assert len(steps) == 60 and steps[-1] == 60 * 65 and returns[0] == -1
    groups = parse_groups([f"PPO={tmp_path / 'run0'},{tmp_path / 'run1'}"])
    plot_groups(groups, tmp_path / "curve.png", window=5)
    assert (tmp_path / "curve.png").stat().st_size > 0


def test_plot_policy_records_frame_average_statistics(tmp_path):
    from plot_policy import plot_policy, record_policy
    env = CEPEnv(ToyDataset(n=2, T=8), FakeEstimator(), tile=0)
    model = PPO("CnnPolicy", env, n_steps=16, batch_size=16, n_epochs=1, seed=0, device="cpu",
                policy_kwargs=dict(features_extractor_class=CEPFeatureExtractor,
                                   normalize_images=False)).learn(total_timesteps=16)
    stats = record_policy(env, model, episodes=2)
    assert stats.shape == (2, 8, 3)
    assert (stats[..., 0] <= 0.5).all() and (stats[..., 1] >= 0.5).all()
    plot_policy(stats, tmp_path / "policy.png")
    assert (tmp_path / "policy.png").stat().st_size > 0


def test_noise_level_scales_light_and_keeps_clean_at_zero():
    from cep_rl import NOISY_SENSOR, noise_level
    assert noise_level(0) is None
    assert noise_level(1) == NOISY_SENSOR
    assert noise_level(4).electrons_per_step == NOISY_SENSOR.electrons_per_step / 4


def test_noise_eval_covers_levels_and_methods(tmp_path):
    from noise_eval import FIXED, evaluate, plot
    results = evaluate(make_env, {"ppo_s0": tiny_model(PPO), "ppo_s1": tiny_model(PPO)}, [0, 4], episodes=2)
    assert list(results) == ["0", "4"]
    assert set(results["4"]) == set(FIXED) | {"ppo_s0", "ppo_s1"}
    assert len(results["0"]["middle"]["isnr_curve"]) == 8
    assert results["0"]["middle"] != results["4"]["middle"]
    plot(results, tmp_path / "noise.png")
    assert (tmp_path / "noise.png").is_file()


def test_noise_eval_grid_finds_best_fixed_codes(tmp_path):
    from noise_eval import FIXED, evaluate, grid_codes, plot, summarize
    fixed = {**FIXED, **dict(list(grid_codes().items())[:3])}
    results = evaluate(make_env, {"ppo_s0": tiny_model(PPO)}, [0, 4], episodes=2, fixed=fixed)
    summary = summarize(results)
    assert summary["best_single_fixed"] in fixed
    assert set(summary["per_level_fixed"]) == {"0", "4"}
    assert "ppo_s0" in summary["mean_over_levels"]
    for res in results["0"].values():
        assert 0.0 <= res["reset"] <= 1.0 and 0.0 <= res["threshold"] <= 1.0
    plot(results, tmp_path / "noise.png", summary=summary)
    assert (tmp_path / "noise.png").is_file()