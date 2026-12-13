"""
Compare baselines and trained agents on a clean and a noisy sensor.
python evaluate.py --toy --ppo runs/ppo/model.zip --a2c runs/a2c/model.zip
Writes results.json and mag_bal_curves.png to --out.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import A2C, PPO

from cep_rl import AgentPolicy, Baseline, NOISY_SENSOR, clip_indices, run_policy
from train import add_env_args, apply_settings, build_env

CONDITIONS = {"clean sensor": None, "noisy sensor": NOISY_SENSOR}
COLORS = {"random": "#2a78d6", "ref8": "#eb6834", "sweep": "#1baf7a", "fixed": "#7a6fd0", "middle": "#8a8f98",
          "PPO": "#eda100", "A2C": "#e87ba4"}


def evaluate_all(make_env, agents, episodes):
    """make_env(noise) -> env; agents: {name: model}. Returns nested results dict."""
    results = {}
    for condition, noise in CONDITIONS.items():
        env = make_env(noise)
        policies = {kind: Baseline(env, kind) for kind in Baseline.KINDS}
        for name, model in agents.items():
            policies[name] = AgentPolicy(model, env)
        zero = [env.reset(options={"index": i})[1]["zero_mag_bal"]
                for i in clip_indices(len(env.dataset), episodes)]
        results[condition] = {"zero_mag_bal": float(np.mean(zero)), "methods": {}}
        for name, policy in policies.items():
            ret, curve = run_policy(env, policy, episodes=episodes)
            results[condition]["methods"][name] = {
                "return": ret, "auc": float(curve.mean()), "final": float(curve[-1]),
                "curve": curve.tolist()}
    return results


def plot_curves(results, path):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 3.6),
                             sharey=True, constrained_layout=True)
    for ax, (condition, res) in zip(np.atleast_1d(axes), results.items()):
        for name, m in res["methods"].items():
            steps = np.arange(1, len(m["curve"]) + 1)
            ax.plot(steps, m["curve"], color=COLORS.get(name, "#52514e"), lw=2,
                    ls="--" if name in Baseline.KINDS else "-", label=name)
        ax.axhline(res["zero_mag_bal"], color="#52514e", lw=1, ls=":", label="predict no motion")
        ax.set_title(condition, color="#0b0b0b")
        ax.set_xlabel("Subexposure step")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Balanced magnitude error (px per frame)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--split", default="val")
    p.add_argument("--ppo", default=None, help="path to a trained PPO model.zip")
    p.add_argument("--a2c", default=None, help="path to a trained A2C model.zip")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", default="runs/eval")
    args = p.parse_args()
    apply_settings(args, [args.ppo, args.a2c])

    agents = {}
    if args.ppo:
        agents["PPO"] = PPO.load(args.ppo, device="cpu")
    if args.a2c:
        agents["A2C"] = A2C.load(args.a2c, device="cpu")

    results = evaluate_all(lambda noise: build_env(args, args.split, noise), agents, args.episodes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot_curves(results, out / "mag_bal_curves.png")

    for condition, res in results.items():
        print(f"\n{condition}  (predict no motion: {res['zero_mag_bal']:.4f})")
        for name, m in res["methods"].items():
            print(f"  {name:8s} return {m['return']:8.3f}   AUC {m['auc']:.4f}   final {m['final']:.4f}")
    print(f"\nsaved {out / 'results.json'} and {out / 'mag_bal_curves.png'}")


if __name__ == "__main__":
    main()
