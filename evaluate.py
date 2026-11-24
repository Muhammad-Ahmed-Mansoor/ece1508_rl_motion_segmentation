"""
Compare baselines and trained agents on a clean and a noisy sensor.
python evaluate.py --toy --vref-only --ppo runs/ppo/model.zip --a2c runs/a2c/model.zip
Writes results.json and epe_curves.png to --out.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import A2C, PPO

from cep_env import CEPEnv
from cep_sim import SensorConfig
from cep_rl import Baseline, BitRateFlowModel, NOISY_SENSOR, load_dataset, run_policy

CONDITIONS = {"clean sensor": SensorConfig(), "noisy sensor": NOISY_SENSOR}
COLORS = {"fixed": "#2a78d6", "cyclic": "#eb6834", "random": "#1baf7a",
          "PPO": "#eda100", "A2C": "#e87ba4"}


def evaluate_all(make_env, agents, episodes):
    """make_env(cfg) -> env; agents: {name: model}. Returns nested results dict."""
    results = {}
    for condition, cfg in CONDITIONS.items():
        env = make_env(cfg)
        policies = {kind: Baseline(env, kind) for kind in ("fixed", "cyclic", "random")}
        for name, model in agents.items():
            policies[name] = lambda o, m=model: m.predict(o, deterministic=True)[0]
        zero = [env.reset(seed=k)[1]["zero_epe"] for k in range(episodes)]
        results[condition] = {"zero_epe": float(np.mean(zero)), "methods": {}}
        for name, act in policies.items():
            ret, curve = run_policy(env, act, episodes=episodes)
            results[condition]["methods"][name] = {
                "return": ret, "final_epe": float(curve[-1]),
                "mean_epe": float(curve.mean()), "epe_curve": curve.tolist()}
    return results


def plot_curves(results, path):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 3.6),
                             sharey=True, constrained_layout=True)
    for ax, (condition, res) in zip(np.atleast_1d(axes), results.items()):
        for name, m in res["methods"].items():
            steps = np.arange(1, len(m["epe_curve"]) + 1)
            ax.plot(steps, m["epe_curve"], color=COLORS.get(name, "#52514e"), lw=2,
                    ls="--" if name in ("fixed", "cyclic", "random") else "-", label=name)
        ax.axhline(res["zero_epe"], color="#52514e", lw=1, ls=":", label="predict no motion")
        ax.set_title(condition, color="#0b0b0b")
        ax.set_xlabel("Subexposure step")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Mean EPE (px per frame)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--toy", action="store_true")
    p.add_argument("--split", default="val")
    p.add_argument("--resolution", default="128x64")
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--vref-only", action="store_true")
    p.add_argument("--num-frames", type=int, default=None)
    p.add_argument("--ppo", default=None, help="path to a trained PPO model.zip")
    p.add_argument("--a2c", default=None, help="path to a trained A2C model.zip")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", default="runs/eval")
    args = p.parse_args()

    dataset = load_dataset(args.toy, args.split, args.resolution, args.num_frames)
    control = ("vref",) if args.vref_only else ("exposure", "reset", "vref")

    def make_env(cfg):
        return CEPEnv(dataset, cfg=cfg, tile=args.tile, control=control,
                      flow_model=BitRateFlowModel(), num_frames=args.num_frames)

    agents = {}
    if args.ppo:
        agents["PPO"] = PPO.load(args.ppo, device="cpu")
    if args.a2c:
        agents["A2C"] = A2C.load(args.a2c, device="cpu")

    results = evaluate_all(make_env, agents, args.episodes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot_curves(results, out / "epe_curves.png")

    for condition, res in results.items():
        print(f"\n{condition}  (predict no motion: EPE {res['zero_epe']:.3f})")
        for name, m in res["methods"].items():
            print(f"  {name:8s} return {m['return']:8.3f}   mean EPE {m['mean_epe']:.3f}"
                  f"   final EPE {m['final_epe']:.3f}")
    print(f"\nsaved {out / 'results.json'} and {out / 'epe_curves.png'}")


if __name__ == "__main__":
    main()
