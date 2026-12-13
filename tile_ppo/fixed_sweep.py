"""Stage 2: find the best fixed code statistics p, q, c for the random-codes network. A coarse pass
tries all 275 settings on a subset of training clips, then the top 5 are scored again on more
training clips and on validation. The winner is chosen on training clips; validation is only
reported. An interrupted sweep skips the settings already in its CSVs when started again.
"""

import csv
import json

import torch

import codes
import config
from dataset import ClipSet
from evaluate import evaluate_codes, write_result
from network import load_network, set_tf32
from runlog import CsvLog, log_line, open_run

METRICS = ("dice_time", "isnr65", "score", "isnr", "score65")
FIELDS = ("split", "p", "q", "c", "draws", "clips", "seconds") + METRICS


def done_keys(path):
    """The settings already in a sweep CSV."""
    if not path.exists():
        return set()
    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            keys.add((row["split"], float(row["p"]), float(row["q"]), float(row["c"])))
    return keys


def read_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def run_setting(model, clips, split_name, p, q, c, draws, out_dir, log, figure):
    """Evaluate one setting and append its row; with figure=True also write its JSON and figure."""
    res, example = evaluate_codes(model, clips, codes.fixed_statistics_code_fn(p, q, c), draws)
    row = {"split": split_name, "p": p, "q": q, "c": c, "draws": draws, "clips": len(clips), "seconds": res["seconds"]}
    for m in METRICS:
        row[m] = res[m]
    log.write(row)
    if figure:
        write_result(res, example, out_dir, f"{split_name}_p{p:g}_q{q:g}_c{c:g}",
                     f"fixed p {p:g} q {q:g} c {c:g} ({split_name})")
    return row


def run_sweep(network_path, cfg, out_dir):
    """Coarse pass, top settings, then the winner. cudnn.benchmark is turned off because an earlier
    stage in the same process may have turned it on."""
    cfg = open_run(out_dir, cfg)
    set_tf32(False)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    model = load_network(network_path, device)
    coarse_name = f"train{cfg.coarse_clips}"
    top_name = f"train{cfg.top_clips}"

    coarse_path = out_dir / "coarse.csv"
    done = done_keys(coarse_path)
    coarse_log = CsvLog(coarse_path, FIELDS)
    coarse_clips = ClipSet("train", device, max_clips=cfg.coarse_clips)
    for p in cfg.p_levels:
        for q in cfg.q_levels:
            for c in cfg.c_levels:
                if (coarse_name, p, q, c) in done:
                    continue
                row = run_setting(model, coarse_clips, coarse_name, p, q, c, 1, out_dir, coarse_log, False)
                log_line(f"coarse p {p} q {q} c {c}: dice_time {row['dice_time']:.4f}")
    del coarse_clips

    coarse = sorted(read_rows(coarse_path), key=lambda r: -float(r["dice_time"]))
    top = []
    for r in coarse[:cfg.top_k]:
        top.append((float(r["p"]), float(r["q"]), float(r["c"])))
    top_path = out_dir / "top.csv"
    done = done_keys(top_path)
    top_log = CsvLog(top_path, FIELDS)
    top_clips = ClipSet("train", device, max_clips=cfg.top_clips)
    val = ClipSet("val", device, max_clips=cfg.val_clips)
    for p, q, c in top:
        if (top_name, p, q, c) not in done:
            run_setting(model, top_clips, top_name, p, q, c, config.EVAL_DRAWS, out_dir, top_log, False)
        if ("val", p, q, c) not in done:
            run_setting(model, val, "val", p, q, c, config.EVAL_DRAWS, out_dir, top_log, True)

    rows = read_rows(top_path)
    train_rows = [r for r in rows if r["split"] == top_name]
    best = max(train_rows, key=lambda r: float(r["dice_time"]))
    key = (best["p"], best["q"], best["c"])
    val_row = [r for r in rows if r["split"] == "val" and (r["p"], r["q"], r["c"]) == key][0]
    winner = {"p": float(best["p"]), "q": float(best["q"]), "c": float(best["c"]), top_name: best, "val": val_row,
              "chosen_on": f"dice_time on {cfg.top_clips} training clips, {config.EVAL_DRAWS} draws"}
    (out_dir / "winner.json").write_text(json.dumps(winner, indent=1))
    log_line(f"best fixed statistics: p {winner['p']:g} q {winner['q']:g} c {winner['c']:g}, "
             f"validation dice_time {float(val_row['dice_time']):.4f}")
    return winner