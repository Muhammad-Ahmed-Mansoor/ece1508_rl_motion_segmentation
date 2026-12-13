"""Evaluation on the validation or test split, over all 65 steps. Open loop means the codes are fixed
in advance; closed loop means a PPO policy picks each step's tile as it goes. Every method sees the
same clips with seeded, reproducible codes.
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

ALL_STEPS0 = list(range(T))


def example_maps(mag, labels, idx):
    """The true magnitude and predictions of the clip shown in the example figure."""
    j = idx.index(config.FIGURE_CLIP)
    preds = []
    for t in config.FIGURE_STEPS:
        preds.append(mag[j, t - 1].cpu().numpy())
    return {"true": labels[j, 2].cpu().numpy(), "pred": preds, "steps": list(config.FIGURE_STEPS)}


@torch.no_grad()
def evaluate_codes(model, clips, code_fn, draws, bf16=True, batch=config.EVAL_BATCH):
    """Open-loop evaluation with a seeded code function from codes.py. Random codes and fixed
    statistics use 2 draws; a learned tile is deterministic, so 1 draw."""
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
            x = sensor.simulate(linearize(frames, lut), R, E, threshold)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                raw = model.predict_steps(x, ALL_STEPS0, config.STEP_CHUNK)
            mag = magnitude_px(raw)
            log.add(mag, labels[:, 2], idx)
            if draw == 0 and config.FIGURE_CLIP in idx:
                example = example_maps(mag, labels, idx)
    res = log.summary(clips)
    res["draws"] = draws
    res["seconds"] = time.time() - t0
    return res, example


class CodeStats:
    """What the policy issued: rates, mean level, unreachable levels, and how much the codes vary
    across positions and across steps."""

    def __init__(self, device):
        self.pos_sum = torch.zeros(3, TILE, TILE, device=device)
        self.step_sum = torch.zeros(3, T, device=device)
        self.unreachable = torch.zeros((), device=device)
        self.n_clips = 0

    def add(self, t, reset, expose, level, unreachable):
        step_codes = torch.stack((reset.float(), expose.float(), level.float()), 1)
        self.pos_sum += step_codes.sum(0)
        self.step_sum[:, t] += step_codes.mean((2, 3)).sum(0)
        self.unreachable += unreachable.sum()
        if t == 0:
            self.n_clips += reset.shape[0]

    def result(self):
        per_pos = self.pos_sum / (self.n_clips * T)
        per_step = self.step_sum / self.n_clips
        out = {"unreachable_rate": (self.unreachable / (self.n_clips * T)).item()}
        for k, name in enumerate(("reset", "exposure", "level")):
            key = "mean_level" if name == "level" else f"{name}_rate"
            out[key] = per_step[k].mean().item()
            out[f"pos_std_{name}"] = per_pos[k].std(unbiased=False).item()
            out[f"step_std_{name}"] = per_step[k].std(unbiased=False).item()
        return out


@torch.no_grad()
def evaluate_policy(policy, loop, clips, batch=config.EVAL_BATCH):
    """Closed-loop evaluation. Actions are sampled over 2 draws, and each batch's generator is seeded
    from the draw and the row of its first clip."""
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
            mag = torch.stack(mags, 1)
            log.add(mag, loop.true_mag, idx)
            if draw == 0 and config.FIGURE_CLIP in idx:
                example = example_maps(mag, clips.labels[idx], idx)
    res = log.summary(clips)
    res.update(stats.result())
    res.update({"draws": draws, "seconds": time.time() - t0})
    return res, example


def write_result(res, example, out_dir, name, title):
    """Write <name>.json and the example figure <name>.png."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1))
    if example is not None:
        label = f"{title}: dice_time {res['dice_time']:.4f}, ISNR65 {res['isnr65']:.2f} dB"
        plots.magnitude_figure(example["true"], example["pred"], example["steps"], out_dir / f"{name}.png", label)


def load_tile(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    return model, state["reset"], state["expose"], state["level"]


def make_policy(hidden, critic_hidden, device):
    obs_space = spaces.Box(-np.inf, np.inf, (OBS_CHANNELS, TILE, TILE), np.float32)
    act_space = spaces.MultiDiscrete(np.tile(np.array(config.ACTION_DIMS), N_POS))
    policy = CodePolicy(obs_space, act_space, lambda _: 0.0, hidden=hidden, critic_hidden=critic_hidden)
    return policy.to(device)


def load_ppo(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    policy = make_policy(state["hidden"], state["critic_hidden"], device)
    policy.load_state_dict(state["policy"])
    policy.set_training_mode(False)
    return model, policy