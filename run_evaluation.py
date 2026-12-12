"""Evaluate the provided checkpoints: every reported row, on the validation or the test split.

Each method is scored with its own network, on all 65 steps of every clip of the split:
  random_codes        checkpoints/random_codes_network.pt with seeded random codes, 2 draws
  best_fixed          the same network with fixed statistics p 0.5, q 1, c 0.4, 2 draws
  learned_tile_seedK  checkpoints/learned_tile_seedK.pt: its network and its exact codes, 1 draw
  ppo_dice_seedK      checkpoints/ppo_dice_seedK.pt: the policy (sampled, 2 draws) in closed loop
  ppo_mse_seedK       checkpoints/ppo_mse_seedK.pt, the same
plus, for the learned tiles and for each PPO reward, the mean and standard deviation over seeds.

Outputs, in --out (default results/<split>/):
  table.csv     one line per row: dice_time (with the standard deviation for means), ISNR65, score
  results.json  every metric of every row, including the soft Dice curve over the 65 steps
  anytime.png   soft Dice against step for the rows in ANYTIME_ROWS

Usage:
  python run_evaluation.py --split val
  python run_evaluation.py --split test --data /path/to/processed/dataset
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch

import codes
import config
import plots
from dataset import ClipSet, linear_lut
from evaluate import evaluate_codes, evaluate_policy, load_ppo, load_tile
from network import load_network, set_tf32
from ppo_env import ClosedLoop

# Every reported row, evaluated on the validation split.
VAL_ROWS = ("random_codes", "best_fixed",
            "learned_tile_seed0", "learned_tile_seed1", "learned_tile_seed2",
            "ppo_dice_seed0", "ppo_dice_seed1", "ppo_dice_seed2",
            "ppo_mse_seed0", "ppo_mse_seed1", "ppo_mse_seed2")
# The test split was evaluated only once, after the reward had been chosen on validation ("mse":
# the higher mean final dice_time over the 3 seeds). Only the rows of that single test pass are
# evaluated on test, so no other method is ever compared on it.
TEST_ROWS = ("random_codes", "best_fixed",
             "learned_tile_seed0", "learned_tile_seed1", "learned_tile_seed2",
             "ppo_mse_seed0", "ppo_mse_seed1", "ppo_mse_seed2")
# Means over seeds: (name of the mean row, prefix of the rows it averages).
MEAN_ROWS = (("learned_tile_mean", "learned_tile_seed"), ("ppo_dice_mean", "ppo_dice_seed"),
             ("ppo_mse_mean", "ppo_mse_seed"))
# Curves of the anytime figure. The best learned tile and the best PPO policy were chosen on
# validation (highest dice_time); random codes and best fixed are the references.
ANYTIME_ROWS = ("random_codes", "best_fixed", "learned_tile_seed1", "ppo_mse_seed2")
TABLE_COLUMNS = ("row", "dice_time", "dice_time_sd", "isnr65", "score")


def evaluate_row(name, clips, device):
    """Evaluate one row (a name from VAL_ROWS) with its checkpoint; returns the metrics dict."""
    if name in ("random_codes", "best_fixed"):
        model = load_network(config.CHECKPOINT_DIR / "random_codes_network.pt", device)
        if name == "random_codes":
            code_fn = codes.seeded_random_codes
        else:
            p, q, c = config.BEST_FIXED
            code_fn = codes.fixed_statistics_code_fn(p, q, c)
        res, _ = evaluate_codes(model, clips, code_fn, config.EVAL_DRAWS)
    elif name.startswith("learned_tile"):
        model, reset, expose, level = load_tile(config.CHECKPOINT_DIR / f"{name}.pt", device)
        res, _ = evaluate_codes(model, clips, codes.fixed_tile_code_fn(reset, expose, level), 1)
    else:
        model, policy = load_ppo(config.CHECKPOINT_DIR / f"{name}.pt", device)
        loop = ClosedLoop(model, linear_lut(device), bf16=True)
        res, _ = evaluate_policy(policy, loop, clips)
    return res


def mean_row(results, prefix):
    """Mean over the seeds of the rows starting with prefix (None if there are none)."""
    names = [name for name in results if name.startswith(prefix)]
    if not names:
        return None
    dice = [results[name]["dice_time"] for name in names]
    row = {"dice_time": statistics.mean(dice), "dice_time_sd": statistics.stdev(dice)}
    for key in ("isnr65", "score"):
        row[key] = statistics.mean([results[name][key] for name in names])
    row["seeds"] = len(names)
    return row


def table_lines(results, means):
    """The table as a list of dicts with TABLE_COLUMNS."""
    lines = []
    for name, res in results.items():
        lines.append({"row": name, "dice_time": res["dice_time"], "dice_time_sd": "", "isnr65": res["isnr65"],
                      "score": res["score"]})
    for name, res in means.items():
        lines.append({"row": name, "dice_time": res["dice_time"], "dice_time_sd": res["dice_time_sd"],
                      "isnr65": res["isnr65"], "score": res["score"]})
    return lines


def print_table(lines, split):
    """The table on the terminal."""
    print(f"\n{split}:")
    print(f"{'row':<22} {'dice_time':>18} {'ISNR65':>8} {'score':>8}")
    for line in lines:
        dice = f"{line['dice_time']:.4f}"
        if line["dice_time_sd"] != "":
            dice = f"{dice} +- {line['dice_time_sd']:.4f}"
        print(f"{line['row']:<22} {dice:>18} {line['isnr65']:>8.2f} {line['score']:>8.2f}")


def write_outputs(results, means, lines, out_dir, split):
    """table.csv, results.json and anytime.png in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "table.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        writer.writeheader()
        writer.writerows(lines)
    (out_dir / "results.json").write_text(json.dumps({"rows": results, "means": means}, indent=1))
    curves = []
    for name in ANYTIME_ROWS:
        if name in results:
            curves.append((name, results[name]["dice_curve"]))
    plots.anytime_figure(curves, out_dir / "anytime.png", f"Soft Dice score against step ({split})")


def main():
    """Evaluate every row of the split, then print and write the table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/<split>/)")
    ap.add_argument("--data", type=Path, default=config.PROCESSED_DIR, help="the processed dataset folder")
    args = ap.parse_args()
    config.PROCESSED_DIR = args.data        # every module reads the dataset location from config
    out_dir = args.out or config.RESULTS_DIR / args.split
    rows = VAL_ROWS if args.split == "val" else TEST_ROWS

    set_tf32(False)
    device = torch.device("cuda")
    clips = ClipSet(args.split, device, allow_test=args.split == "test")
    print(f"{args.split}: {len(clips)} clips, {len(clips.groups)} scenes", flush=True)
    results = {}
    for name in rows:
        results[name] = evaluate_row(name, clips, device)
        print(f"{name}: dice_time {results[name]['dice_time']:.4f} ({results[name]['seconds']:.0f} s)", flush=True)
    means = {}
    for mean_name, prefix in MEAN_ROWS:
        row = mean_row(results, prefix)
        if row is not None:
            means[mean_name] = row
    lines = table_lines(results, means)
    print_table(lines, args.split)
    write_outputs(results, means, lines, out_dir, args.split)
    print(f"\nwrote {out_dir / 'table.csv'}, {out_dir / 'results.json'} and {out_dir / 'anytime.png'}")


if __name__ == "__main__":
    main()
