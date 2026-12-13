"""
Training curves from the monitor logs of one or more runs.
python plot_training.py --runs PPO=runs/ppo_main_s0,runs/ppo_main_s1,runs/ppo_main_s2 --out runs/training.png
Each group is plotted as its mean over runs with the min-max range shaded.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#eda100", "#e87ba4", "#2a78d6", "#1baf7a", "#7a6fd0"]


def episode_returns(run_dir):
    """(timesteps at the end of each episode, episode return), in the order episodes ended."""
    frames = [pd.read_csv(f, skiprows=1) for f in sorted(Path(run_dir, "monitor").glob("*.monitor.csv"))]
    if not frames:
        raise FileNotFoundError(f"no monitor files in {run_dir}/monitor")
    df = pd.concat(frames).sort_values("t")
    return df["l"].cumsum().to_numpy(), df["r"].to_numpy()


def smoothed_curve(run_dir, grid, window=50):
    steps, returns = episode_returns(run_dir)
    smooth = pd.Series(returns).rolling(window, min_periods=1).mean().to_numpy()
    return np.interp(grid, steps, smooth, left=np.nan, right=np.nan)


def plot_groups(groups, path, window=50, ylabel="Episode return"):
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for color, (name, runs) in zip(COLORS, groups.items()):
        logs = [episode_returns(r)[0] for r in runs]
        grid = np.linspace(max(s[0] for s in logs), min(s[-1] for s in logs), 200)
        curves = np.array([smoothed_curve(r, grid, window) for r in runs])
        ax.plot(grid, np.nanmean(curves, 0), color=color, lw=2, label=f"{name} (n={len(runs)})")
        if len(runs) > 1:
            ax.fill_between(grid, np.nanmin(curves, 0), np.nanmax(curves, 0), color=color, alpha=0.2)
    ax.axhline(0, color="#52514e", lw=1, ls=":")
    ax.set_xlabel("Training steps")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_groups(specs):
    groups = {}
    for spec in specs:
        name, _, runs = spec.partition("=")
        groups[name] = runs.split(",")
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="NAME=run_dir,run_dir,...")
    p.add_argument("--window", type=int, default=50, help="episodes in the moving average")
    p.add_argument("--ylabel", default="Episode return (relative to middle)")
    p.add_argument("--out", default="runs/training.png")
    args = p.parse_args()
    plot_groups(parse_groups(args.runs), args.out, args.window, args.ylabel)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
