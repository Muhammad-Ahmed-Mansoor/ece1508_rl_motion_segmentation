"""
Summary plots from the unified evaluation JSONs.
python plot_summary.py --dir results/eval_val_full --out results/figures
Seeds named <method>_s<k> are grouped; large dots show the seed mean, small dots each seed.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "fixed_p0.5_q1_c0.7": "Best fixed (p.5 q1 c.7)",
    "best_p0.5_q1_c0.5": "Fixed (p.5 q1 c.5)",
    "middle_p0.25_q0.75_c0.5": "Middle",
    "ppo": "PPO (relative reward)",
    "ppo_abs": "PPO (absolute reward)",
    "a2c": "A2C",
    "random_stats_whole": "Random (whole frame)",
    "val_random_log": "Random (training codes)",
}
COLORS = {
    "fixed_p0.5_q1_c0.7": "#7a6fd0", "best_p0.5_q1_c0.5": "#b3abe6", "middle_p0.25_q0.75_c0.5": "#8a8f98",
    "ppo": "#eda100", "ppo_abs": "#c47a00", "a2c": "#e87ba4",
    "random_stats_whole": "#2a78d6", "val_random_log": "#7fb0ea",
}
METRICS = {"isnr65": "ISNR at step 65 (dB)", "score65": "Score at step 65",
           "isnr": "ISNR, mean over steps (dB)", "score": "Score, mean over steps"}
CURVES = {"isnr_curve": "ISNR (dB)", "score_curve": "Score"}
SEED = re.compile(r"^(.*)_s(\d+)$")


def load_groups(folder):
    """{method: [result, ...]} with seeds of one method grouped together."""
    groups = {}
    for path in sorted(Path(folder).glob("*.json")):
        m = SEED.match(path.stem)
        name = m.group(1) if m else path.stem
        groups.setdefault(name, []).append(json.loads(path.read_text()))
    return groups


def summarize(groups, metrics):
    rows = []
    for name, runs in groups.items():
        row = {"method": name, "label": LABELS.get(name, name), "n": len(runs)}
        for k in metrics:
            vals = np.array([r[k] for r in runs])
            row[k] = vals.tolist()
            row[k + "_mean"] = float(vals.mean())
            row[k + "_std"] = float(vals.std())
        rows.append(row)
    return rows


def plot_bars(rows, metric, out):
    rows = sorted(rows, key=lambda r: r[metric + "_mean"])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        vals = r[metric]
        color = COLORS.get(r["method"], "#52514e")
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [i, i], color=color, lw=2, alpha=0.6)
            ax.scatter(vals, [i] * len(vals), s=22, color="white", edgecolor=color, lw=1.5, zorder=3)
        ax.scatter([r[metric + "_mean"]], [i], s=90, color=color, edgecolor="white", lw=2, zorder=4)
        ax.text(r[metric + "_mean"], i + 0.38, f"{r[metric + '_mean']:.2f}", ha="center", va="center",
                fontsize=8, color="#2b2b2b")
    ax.set_yticks(y, [f"{r['label']}" + (f"  (n={r['n']})" if r["n"] > 1 else "") for r in rows])
    lo = min(min(r[metric]) for r in rows)
    hi = max(max(r[metric]) for r in rows)
    pad = 0.15 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(METRICS.get(metric, metric))
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_curves(groups, key, methods, out):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in methods:
        if name not in groups:
            continue
        runs = groups[name]
        curves = np.array([r[key] for r in runs])
        steps = runs[0]["steps"]
        mean = curves.mean(0)
        ax.plot(steps, mean, color=COLORS.get(name, "#52514e"), lw=2, label=LABELS.get(name, name))
        if len(runs) > 1:
            ax.fill_between(steps, curves.min(0), curves.max(0), color=COLORS.get(name, "#52514e"),
                            alpha=0.2, lw=0)
    ax.set_xlabel("Sensor step")
    ax.set_ylabel(CURVES.get(key, key))
    ax.grid(color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def write_table(rows, metrics, out):
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n"] + [f"{k}_{s}" for k in metrics for s in ("mean", "std")])
        for r in sorted(rows, key=lambda r: -r[metrics[0] + "_mean"]):
            w.writerow([r["method"], r["n"]] + [f"{r[f'{k}_{s}']:.4f}" for k in metrics for s in ("mean", "std")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/eval_val_full")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--metrics", nargs="+", default=["isnr65", "score65", "isnr", "score"])
    ap.add_argument("--curve-methods", nargs="+",
                    default=["fixed_p0.5_q1_c0.7", "ppo", "a2c", "middle_p0.25_q0.75_c0.5", "random_stats_whole"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = load_groups(args.dir)
    rows = summarize(groups, args.metrics)
    for k in args.metrics:
        plot_bars(rows, k, out / f"summary_{k}.png")
    for key in CURVES:
        plot_curves(groups, key, args.curve_methods, out / f"curves_{key.replace('_curve', '')}.png")
    write_table(rows, args.metrics, out / "summary.csv")
    for r in sorted(rows, key=lambda r: -r[args.metrics[0] + "_mean"]):
        print(f"{r['label']:28s} n={r['n']}  " +
              "  ".join(f"{k} {r[k + '_mean']:6.2f}±{r[k + '_std']:.2f}" for k in args.metrics))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
