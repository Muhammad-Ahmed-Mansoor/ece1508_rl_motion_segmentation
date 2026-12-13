"""Metrics: the soft Dice score, ISNR and score, with magnitudes in px/frame. Every metric is
averaged over a clip's code draws, then within each scene, then across scenes, so every scene
counts equally.
"""

import numpy as np
import torch

import config
from config import T

N_DICE = len(config.DICE_THRESHOLDS)


def membership(x, tau):
    """Soft "moving at threshold tau": a ramp from 0 at tau/2 to 1 at 3 tau/2."""
    return ((x - 0.5 * tau) / tau).clamp(0.0, 1.0)


def dice_terms(pred_px, true_px):
    """Soft Dice at each threshold, whether each threshold is used, and the fraction of false
    motion at the lowest threshold."""
    dice = []
    used = []
    for tau in config.DICE_THRESHOLDS:
        m_pred = membership(pred_px.float(), tau)
        m_true = membership(true_px.float(), tau)
        tp = torch.minimum(m_pred, m_true).sum((-2, -1))
        fp = (m_pred - m_true).clamp(min=0.0).sum((-2, -1))
        fn = (m_true - m_pred).clamp(min=0.0).sum((-2, -1))
        dice.append(2.0 * tp / (2.0 * tp + fp + fn).clamp(min=config.DICE_EPS))
        enough_true = m_true.sum((-2, -1)) >= config.DICE_MIN_COUNT
        enough_pred = m_pred.sum((-2, -1)) >= config.DICE_MIN_COUNT
        used.append(enough_true | enough_pred)
    false_motion = membership(pred_px.float(), config.DICE_THRESHOLDS[0]).mean((-2, -1))
    return torch.stack(dice, 1), torch.stack(used, 1), false_motion


def label_has_motion(true_px):
    m_true = membership(true_px.float(), config.DICE_THRESHOLDS[0])
    return m_true.sum((-2, -1)) >= config.DICE_MIN_COUNT


def combine(dice, used, false_motion, has_motion):
    """Combine the thresholds into one score. A threshold is skipped when both the prediction and
    the label have less than one pixel of motion, and the rest are averaged with weights 0.6, 0.2, 0.2.
    If every threshold is skipped the score is 1; if only the prediction has motion, the score is 1
    minus the false-motion fraction."""
    weights = torch.tensor(config.DICE_WEIGHTS, device=dice.device).view(1, -1) * used.float()
    total = weights.sum(1)
    score = (weights * dice).sum(1) / total.clamp(min=config.DICE_EPS)
    score = torch.where(total > 0, score, torch.ones_like(score))
    only_false_motion = ~has_motion & used.any(1)
    return torch.where(only_false_motion, 1.0 - false_motion, score)


def prediction_score(pred_px, true_px):
    dice, used, false_motion = dice_terms(pred_px, true_px)
    return combine(dice, used, false_motion, label_has_motion(true_px))


def time_weight_values():
    """Time weights w(t), piecewise linear through TIME_WEIGHT_KNOTS and summing to 1."""
    steps = np.arange(1, T + 1, dtype=float)
    knot_steps = [k[0] for k in config.TIME_WEIGHT_KNOTS]
    knot_values = [k[1] for k in config.TIME_WEIGHT_KNOTS]
    w = np.interp(steps, knot_steps, knot_values)
    return w / w.sum()


def time_weights(device):
    return torch.tensor(time_weight_values(), dtype=torch.float32, device=device)


@torch.no_grad()
def score_terms(pred_mag, true_mag):
    """The score and the Dice of each threshold for every clip and step, NaN where a threshold
    is skipped."""
    b, s, h, w = pred_mag.shape
    pred = pred_mag.reshape(b * s, h, w)
    true = true_mag.unsqueeze(1).expand(b, s, h, w).reshape(b * s, h, w)
    dice, used, false_motion = dice_terms(pred, true)
    score = combine(dice, used, false_motion, label_has_motion(true))
    dice = torch.where(used, dice, torch.full_like(dice, float("nan")))
    return score.view(b, s).double().cpu(), dice.view(b, s, N_DICE).double().cpu()


@torch.no_grad()
def squared_error_sums(pred_mag, true_mag):
    target = true_mag.unsqueeze(1).expand_as(pred_mag)
    diff = pred_mag.float() - target
    sums = torch.stack([(diff * diff).sum((-2, -1)), torch.ones_like(diff).sum((-2, -1))], -1)
    return sums.double().cpu()


def zero_rmse_per_clip(true_mag):
    """RMSE of predicting no motion, per clip. This is the reference for score and ISNR."""
    mse = (true_mag.double() ** 2).mean((-2, -1))
    return torch.sqrt(mse).cpu().numpy()


def mean_over_draws(values, seq_clip, n_clips):
    out = np.zeros((n_clips,) + values.shape[1:])
    for c in range(n_clips):
        out[c] = values[seq_clip == c].mean(0)
    return out


def macro_mean(clip_values, clip_group, n_groups):
    group_means = []
    for g in range(n_groups):
        group_means.append(clip_values[clip_group == g].mean(0))
    return np.mean(np.stack(group_means), 0)


def nan_macro_mean(values, seq_clip, clip_group, n_groups):
    """Like macro_mean, but ignores NaN at every level."""
    clip_means = []
    clip_groups = []
    for c in range(len(clip_group)):
        v = values[seq_clip == c]
        v = v[~np.isnan(v)]
        if len(v):
            clip_means.append(v.mean())
            clip_groups.append(clip_group[c])
    clip_means = np.array(clip_means)
    clip_groups = np.array(clip_groups)
    group_means = []
    for g in range(n_groups):
        v = clip_means[clip_groups == g]
        if len(v):
            group_means.append(v.mean())
    if not group_means:
        return float("nan")
    return float(np.mean(group_means))


def score(rmse_model, rmse_zero):
    return 100.0 * (1.0 - rmse_model / rmse_zero)


def isnr_db(mse_model, mse_zero):
    return 10.0 * np.log10(mse_zero / mse_model)


def summarize_errors(sums, seq_clip, clip_group, n_groups, zero_clip_rmse):
    """Score and ISNR over the 65 steps. ISNR averages MSE rather than RMSE; score65 and isnr65
    are at the last step."""
    n_clips = len(clip_group)
    rmse = np.sqrt(sums[..., 0] / sums[..., 1])
    clip_rmse = mean_over_draws(rmse, seq_clip, n_clips)
    rmse_curve = macro_mean(clip_rmse, clip_group, n_groups)
    rmse_zero = float(macro_mean(zero_clip_rmse, clip_group, n_groups))
    rmse_mean = float(rmse_curve.mean())
    clip_mse = mean_over_draws(rmse ** 2, seq_clip, n_clips)
    mse_curve = macro_mean(clip_mse, clip_group, n_groups)
    mse_zero = float(macro_mean(zero_clip_rmse ** 2, clip_group, n_groups))
    isnr_curve = isnr_db(mse_curve, mse_zero)
    return {"rmse_zero": rmse_zero, "rmse_mean": rmse_mean, "rmse_last": float(rmse_curve[-1]),
            "score": score(rmse_mean, rmse_zero), "score65": score(float(rmse_curve[-1]), rmse_zero),
            "isnr": float(isnr_curve.mean()), "isnr65": float(isnr_curve[-1]),
            "rmse_curve": rmse_curve.tolist(), "isnr_curve": isnr_curve.tolist()}


def summarize_dice(scores, dice, seq_clip, clip_group, n_groups):
    """dice_time, the time-weighted mean of the score curve, plus the Dice of each threshold at
    DICE_REPORT_STEPS."""
    n_clips = len(clip_group)
    clip_scores = mean_over_draws(scores, seq_clip, n_clips)
    curve = macro_mean(clip_scores, clip_group, n_groups)
    w = time_weight_values()
    res = {"dice_time": float((w * curve).sum() / w.sum()), "dice_curve": curve.tolist(),
           "dice_score65": float(curve[-1])}
    for step in config.DICE_REPORT_STEPS:
        for k, tau in enumerate(config.DICE_THRESHOLDS):
            res[f"dice_t{step}_tau{tau:g}"] = nan_macro_mean(dice[:, step - 1, k], seq_clip, clip_group, n_groups)
    return res


class EvalLog:
    """Collects the results of an evaluation batch by batch and summarizes them at the end."""

    def __init__(self):
        self.error_sums = []
        self.scores = []
        self.dice = []
        self.seq_clip = []

    def add(self, pred_mag, true_mag, clip_indices):
        self.error_sums.append(squared_error_sums(pred_mag, true_mag))
        score_values, dice = score_terms(pred_mag, true_mag)
        self.scores.append(score_values)
        self.dice.append(dice)
        self.seq_clip.extend(clip_indices)

    def summary(self, clips):
        clip_group = clips.group_idx.cpu().numpy()
        n_groups = len(clips.groups)
        seq_clip = np.asarray(self.seq_clip)
        sums = torch.cat(self.error_sums).numpy()
        res = summarize_errors(sums, seq_clip, clip_group, n_groups, zero_rmse_per_clip(clips.labels[:, 2]))
        scores = torch.cat(self.scores).numpy()
        dice = torch.cat(self.dice).numpy()
        res.update(summarize_dice(scores, dice, seq_clip, clip_group, n_groups))
        return res