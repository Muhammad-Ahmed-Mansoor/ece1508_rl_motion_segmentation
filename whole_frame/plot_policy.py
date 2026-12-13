"""
What a trained agent chooses: its reset probability, exposure probability and threshold
centre at every step, averaged over the frame, for a few validation clips.
python plot_policy.py --ppo runs/ppo_main_s0/model.zip --episodes 5 --out runs/policy.png
"""

import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import A2C, PPO

from cep_env import MIDDLE
from cep_rl import clip_indices
from train import add_env_args, apply_settings, build_env

LABELS = ("Reset probability p", "Exposure probability q", "Threshold centre c")
BEST_FIXED = (0.5, 0.5, 0.3)


def record_policy(env, model, episodes):
    """(episodes, steps, 3) frame-averaged p, q, c chosen at every step."""
    runs = []
    for k, index in enumerate(clip_indices(len(env.dataset), episodes)):
        obs, _ = env.reset(seed=k, options={"index": index})
        stats, done = [], False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            stats.append([float(np.mean(v)) for v in env.action_stats(action)])
            obs, _, done, _, _ = env.apply_codes(*env.decode_action(action))
        runs.append(stats)
    return np.array(runs)


def plot_policy(stats, path):
    steps = np.arange(1, stats.shape[1] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for i, ax in enumerate(axes):
        for run in stats:
            ax.plot(steps, run[:, i], color="#eda100", lw=1, alpha=0.35)
        ax.plot(steps, stats[:, :, i].mean(0), color="#eda100", lw=2.5, label="agent (mean)")
        ax.axhline(MIDDLE[i], color="#52514e", lw=1, ls="--", label="middle")
        ax.axhline(BEST_FIXED[i], color="#2a78d6", lw=1, ls=":", label="best fixed")
        ax.set_title(LABELS[i], fontsize=10)
        ax.set_xlabel("Subexposure step")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--split", default="val")
    p.add_argument("--ppo", default=None)
    p.add_argument("--a2c", default=None)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--out", default="runs/policy.png")
    args = p.parse_args()
    path = args.ppo or args.a2c
    if path is None:
        p.error("give --ppo or --a2c")
    apply_settings(args, [path])
    model = (PPO if args.ppo else A2C).load(path, device="cpu")
    stats = record_policy(build_env(args, args.split), model, args.episodes)
    plot_policy(stats, args.out)
    mean = stats.mean(axis=(0, 1))
    print(f"mean p={mean[0]:.3f} q={mean[1]:.3f} c={mean[2]:.3f}; saved {args.out}")


if __name__ == "__main__":
    main()
