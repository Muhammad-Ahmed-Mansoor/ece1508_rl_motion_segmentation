"""Evaluation on the validation or test split, all 65 steps, every metric of metrics.py.

Open loop (codes fixed in advance): random codes, fixed statistics, a learned tile. Each clip gets
its codes from a seeded code function (codes.py), so every method sees the same clips with
reproducible codes; random codes and fixed statistics use 2 code draws, a learned tile is
deterministic (1 draw).
Closed loop: a PPO policy chooses each step's tile from the network's current features. Its actions
are sampled from the policy, 2 draws; the generator of each batch of 8 clips is seeded with
POLICY_EVAL_SEED + DRAW_SEED_STRIDE * draw + (row of the batch's first clip). The closed loop also
records the codes it issued: rates, mean level, the rate of unreachable levels and the code
diversity (standard deviation across the 256 positions of each position's rate, and across the 65
steps of each step's rate).

run_evaluation.py and the validations during training call these functions; this module has no
command line.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

import config
import plots
import sensor
from config import T
from dataset import linear_lut, linearize
from metrics import EvalLog
from network import MotionNet, magnitude_px
from ppo_env import N_POS, OBS_CHANNELS, TILE, split_actions
from ppo_policy import CodePolicy

ALL_STEPS0 = list(range(T))             # 0-based steps


def example_maps(mag, labels, idx):
    """The figure clip's true magnitude and its predictions at FIGURE_STEPS, as numpy arrays."""
    j = idx.index(config.FIGURE_CLIP)
    preds = []
    for t in config.FIGURE_STEPS:
        preds.append(mag[j, t - 1].cpu().numpy())
    return {"true": labels[j, 2].cpu().numpy(), "pred": preds, "steps": list(config.FIGURE_STEPS)}


@torch.no_grad()
def evaluate_codes(model, clips, code_fn, draws, bf16=True, batch=config.EVAL_BATCH):
    """Open loop. code_fn(rows, draw, device, shape) -> R, E, threshold, each (B or 1, T, H, W).
    Returns (metrics dict, example maps)."""
    t0 = time.time()
    lut = linear_lut(clips.device)
    log = EvalLog()
    example = None
    for draw in range(draws):
        for start in range(0, len(clips), batch):
            idx = list(range(start, min(start + batch, len(clips))))
            rows = [clips.rows[i] for i in idx]
            frames = clips.frames[idx]
            labels = clips.labels[idx]
            R, E, threshold = code_fn(rows, draw, clips.device, frames.shape[1:])
            x = sensor.simulate(linearize(frames, lut), R, E, threshold)       # (B, T, 4, H, W)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                raw = model.predict_steps(x, ALL_STEPS0, config.STEP_CHUNK)    # (B, T, 3, H, W)
            mag = magnitude_px(raw)
            log.add(mag, labels[:, 2], idx)
            if draw == 0 and config.FIGURE_CLIP in idx:
                example = example_maps(mag, labels, idx)
    res = log.summary(clips)
    res["draws"] = draws
    res["seconds"] = time.time() - t0
    return res, example


class CodeStats:
    """Codes issued in a closed-loop evaluation: rates, unreachable levels and code diversity."""

    def __init__(self, device):
        """Empty sums on `device`."""
        self.pos_sum = torch.zeros(3, TILE, TILE, device=device)
        self.step_sum = torch.zeros(3, T, device=device)
        self.unreachable = torch.zeros((), device=device)
        self.n_clips = 0

    def add(self, t, reset, expose, level, unreachable):
        """The codes of step t (0-based), each (B, 16, 16), and the unreachable fraction (B,)."""
        step_codes = torch.stack((reset.float(), expose.float(), level.float()), 1)    # (B, 3, 16, 16)
        self.pos_sum += step_codes.sum(0)
        self.step_sum[:, t] += step_codes.mean((2, 3)).sum(0)
        self.unreachable += unreachable.sum()
        if t == 0:
            self.n_clips += reset.shape[0]

    def result(self):
        """Rates, mean level, unreachable rate, and the std over positions and over steps."""
        per_pos = self.pos_sum / (self.n_clips * T)                       # (3, 16, 16)
        per_step = self.step_sum / self.n_clips                           # (3, T)
        out = {"unreachable_rate": (self.unreachable / (self.n_clips * T)).item()}
        for k, name in enumerate(("reset", "exposure", "level")):
            key = "mean_level" if name == "level" else f"{name}_rate"
            out[key] = per_step[k].mean().item()
            out[f"pos_std_{name}"] = per_pos[k].std(unbiased=False).item()
            out[f"step_std_{name}"] = per_step[k].std(unbiased=False).item()
        return out


@torch.no_grad()
def evaluate_policy(policy, loop, clips, batch=config.EVAL_BATCH):
    """Closed loop with a CodePolicy and the ClosedLoop `loop` (which holds the network); actions are
    sampled, EVAL_DRAWS seeded draws. Returns (metrics dict, example)."""
    t0 = time.time()
    draws = config.EVAL_DRAWS
    gen = torch.Generator(device=clips.device)
    stats = CodeStats(clips.device)
    log = EvalLog()
    example = None
    for draw in range(draws):
        for start in range(0, len(clips), batch):
            idx = list(range(start, min(start + batch, len(clips))))
            gen.manual_seed(config.POLICY_EVAL_SEED + config.DRAW_SEED_STRIDE * draw + clips.rows[idx[0]])
            loop.reset(clips.frames[idx], clips.labels[idx])
            obs, _ = loop.observe()
            mags = []
            for t in range(T):
                actions = policy.get_distribution(obs).sample(gen)
                reset, expose, level = split_actions(actions, len(idx))
                unreachable = loop.step(reset, expose, level)
                stats.add(t, reset, expose, level, unreachable)
                obs, mag = loop.observe()
                mags.append(mag)
            mag = torch.stack(mags, 1)                                    # (B, T, H, W)
            log.add(mag, loop.true_mag, idx)
            if draw == 0 and config.FIGURE_CLIP in idx:
                example = example_maps(mag, clips.labels[idx], idx)
    res = log.summary(clips)
    res.update(stats.result())
    res.update({"draws": draws, "seconds": time.time() - t0})
    return res, example


def write_result(res, example, out_dir, name, title):
    """<out_dir>/<name>.json and the example figure <out_dir>/<name>.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
    if example is not None:
        label = f"{title}: dice_time {res['dice_time']:.4f}, ISNR65 {res['isnr65']:.2f} dB"
        plots.magnitude_figure(example["true"], example["pred"], example["steps"], out_dir / f"{name}.png", label)


# ---- checkpoints ---------------------------------------------------------------------------------------------
def load_tile(path, device):
    """A learned tile checkpoint: its network and its codes (reset, expose, level), each (T, 16, 16)."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    return model, state["reset"], state["expose"], state["level"]


def make_policy(hidden, critic_hidden, device):
    """An untrained CodePolicy for the code environment's spaces."""
    obs_space = spaces.Box(-np.inf, np.inf, (OBS_CHANNELS, TILE, TILE), np.float32)
    act_space = spaces.MultiDiscrete(np.tile(np.array(config.ACTION_DIMS), N_POS))
    policy = CodePolicy(obs_space, act_space, lambda _: 0.0, hidden=hidden, critic_hidden=critic_hidden)
    return policy.to(device)


def load_ppo(path, device):
    """A PPO checkpoint: its co-trained network and its policy, both in eval mode."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    policy = make_policy(state["hidden"], state["critic_hidden"], device)
    policy.load_state_dict(state["policy"])
    policy.set_training_mode(False)
    return model, policy
