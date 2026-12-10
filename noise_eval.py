"""
Robustness to sensor noise: fixed codes and trained agents at several noise levels, no retraining.
Level k = NOISY_SENSOR with k times less light; 0 = clean.
python noise_eval.py --tile 0 --env-device cuda --model ppo_s0=runs/ppo_main_s0/model.zip \
    --model a2c_s1=runs/a2c_main_s1/model.zip --levels 0 1 4 16 --episodes 54 --out runs/noise
Writes results.json and noise_isnr65.png to --out.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import A2C, PPO

from cep_rl import AgentPolicy, Baseline, clip_indices, noise_level
from train import add_env_args, apply_settings, build_env

FIXED = {"random": dict(kind="random"),
         "middle": dict(kind="middle"),
         "best_fixed": dict(kind="middle", p=0.5, q=1.0, c=0.7)}
COLORS = {"random": "#2a78d6", "middle": "#8a8f98", "best_fixed": "#7a6fd0", "ppo": "#eda100",
          "ppo_abs": "#c47a00", "a2c": "#e87ba4"}
SEED = re.compile(r"^(.*)_s(\d+)$")


def rollout(env, policy, episodes):
    """Per-step MSE of the predicted magnitude, the zero-prediction MSE, and mag_bal, averaged over clips."""
    mse, zero, bal = [], [], []
    for k, index in enumerate(clip_indices(len(env.dataset), episodes)):
        obs, _ = env.reset(seed=k, options={"index": index})
        policy.reset(k)
        curve_mse, curve_bal, done = [], [], False
        while not done:
            obs, _, done, _, info = env.apply_codes(*policy(obs))
            curve_mse.append(float(np.mean((env.pred[2] - env.target) ** 2)))
            curve_bal.append(info["mag_bal"])
        mse.append(curve_mse)
        bal.append(curve_bal)
        zero.append(float(np.mean(env.target ** 2)))
    mse = np.mean(mse, axis=0)
    isnr = 10 * np.log10(np.mean(zero) / mse)
    bal = np.mean(bal, axis=0)
    return {"isnr65": float(isnr[-1]), "isnr": float(isnr.mean()), "mag_bal": float(bal.mean()),
            "isnr_curve": isnr.tolist()}


def evaluate(make_env, models, levels, episodes):
    results = {}
    for level in levels:
        env = make_env(noise_level(level))
        policies = {name: Baseline(env, **kw) for name, kw in FIXED.items()}
        for name, model in models.items():
            policies[name] = AgentPolicy(model, env)
        results[str(level)] = {}
        for name, policy in policies.items():
            res = rollout(env, policy, episodes)
            results[str(level)][name] = res
            print(f"level {level:g}  {name:12s} ISNR65 {res['isnr65']:5.2f}  ISNR {res['isnr']:5.2f}  "
                  f"mag_bal {res['mag_bal']:.4f}", flush=True)
    return results


def group(names):
    out = {}
    for name in names:
        m = SEED.match(name)
        out.setdefault(m.group(1) if m else name, []).append(name)
    return out


def plot(results, path, metric="isnr65"):
    levels = list(results)
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, names in group(results[levels[0]]).items():
        vals = np.array([[results[lv][n][metric] for n in names] for lv in levels])
        color = COLORS.get(method, "#52514e")
        ax.plot(x, vals.mean(1), "o-", color=color, lw=2, ms=7, label=method)
        if vals.shape[1] > 1:
            ax.fill_between(x, vals.min(1), vals.max(1), color=color, alpha=0.2, lw=0)
    ax.set_xticks(x, ["clean" if float(lv) == 0 else f"{float(lv):g}x" for lv in levels])
    ax.set_xlabel("Noise level (times less light)")
    ax.set_ylabel("ISNR at step 65 (dB)" if metric == "isnr65" else metric)
    ax.grid(color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def load_models(specs):
    models, paths = {}, []
    for spec in specs:
        name, path = spec.split("=", 1)
        algo = A2C if name.startswith("a2c") else PPO
        models[name] = algo.load(path, device="cpu")
        paths.append(path)
    return models, paths


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--split", default="val")
    p.add_argument("--model", action="append", default=[], help="name=path/to/model.zip; a2c* names load A2C")
    p.add_argument("--levels", type=float, nargs="+", default=[0, 1, 4, 16])
    p.add_argument("--episodes", type=int, default=54)
    p.add_argument("--out", default="runs/noise")
    args = p.parse_args()

    models, paths = load_models(args.model)
    apply_settings(args, paths)
    results = evaluate(lambda noise: build_env(args, args.split, noise), models, args.levels, args.episodes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    plot(results, out / "noise_isnr65.png")
    print(f"saved {out / 'results.json'} and {out / 'noise_isnr65.png'}")


if __name__ == "__main__":
    main()
