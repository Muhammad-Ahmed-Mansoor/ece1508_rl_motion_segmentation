"""
Fixed code statistics: change one of reset probability p, exposure probability q and
threshold centre c at a time (the others stay at the middle values) and compare with random.
python sweep.py --episodes 20 --out runs/sweep
Writes results.json and sweep.png to --out.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cep_rl import Baseline, run_policy
from train import add_env_args, build_env

MIDDLE = {"p": 0.25, "q": 0.75, "c": 0.5}
VALUES = {"p": (0.0, 0.125, 0.25, 0.5), "q": (0.5, 0.75, 1.0), "c": (0.3, 0.5, 0.7)}
LABELS = {"p": "Reset probability p", "q": "Exposure probability q", "c": "Threshold centre c"}


def configs():
    seen = []
    for name, values in VALUES.items():
        for v in values:
            stats = dict(MIDDLE, **{name: v})
            if stats not in seen:
                seen.append(stats)
    return seen


def run_sweep(env, episodes):
    _, curve = run_policy(env, Baseline(env, "random"), episodes=episodes)
    results = {"random": float(curve.mean()), "configs": []}
    for stats in configs():
        _, curve = run_policy(env, Baseline(env, "middle", **stats), episodes=episodes)
        results["configs"].append({**stats, "auc": float(curve.mean()), "final": float(curve[-1])})
        print(f"  p={stats['p']:.3f}  q={stats['q']:.2f}  c={stats['c']:.1f}   AUC {curve.mean():.4f}")
    return results


def plot_sweep(results, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True, constrained_layout=True)
    for ax, name in zip(axes, VALUES):
        rows = [r for r in results["configs"]
                if all(r[k] == MIDDLE[k] for k in MIDDLE if k != name)]
        rows.sort(key=lambda r: r[name])
        ax.plot([r[name] for r in rows], [r["auc"] for r in rows], "o-", color="#2a78d6",
                lw=2, ms=8, label="fixed statistics")
        ax.axhline(results["random"], color="#52514e", lw=1, ls="--", label="random")
        ax.set_xlabel(LABELS[name])
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Mean balanced magnitude error (AUC)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    add_env_args(p)
    p.add_argument("--split", default="val")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--out", default="runs/sweep")
    args = p.parse_args()

    results = run_sweep(build_env(args, args.split), args.episodes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    plot_sweep(results, out / "sweep.png")
    best = min(results["configs"], key=lambda r: r["auc"])
    print(f"\nrandom AUC {results['random']:.4f}; best p={best['p']} q={best['q']} c={best['c']} "
          f"AUC {best['auc']:.4f}")
    print(f"saved {out / 'results.json'} and {out / 'sweep.png'}")


if __name__ == "__main__":
    main()
