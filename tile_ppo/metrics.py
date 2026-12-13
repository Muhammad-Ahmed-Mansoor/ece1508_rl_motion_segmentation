"""Metrics: the soft Dice score (the headline metric and the "dice" reward), ISNR and the score.

All magnitudes are in px/frame. Every metric is first computed per (clip, code draw, step), then
averaged over a clip's draws, over the clips of a scene, and over scenes ("macro" mean), so every
scene counts equally however many clips it has.

Soft Dice score of one prediction:
  - soft membership at threshold tau: m(x) = clamp((x - tau/2) / tau, 0, 1), a ramp from tau/2 to
    3 tau/2, for both prediction and label; thresholds 0.1, 0.4 and 1.6 px/frame
  - soft counts: TP = sum(min(m_pred, m_true)), FP = sum(max(m_pred - m_true, 0)),
    FN = sum(max(m_true - m_pred, 0)); Dice = 2 TP / (2 TP + FP + FN), so a perfect prediction scores 1
  - a threshold is skipped when both soft sums are below one pixel; the other Dice values are
    averaged with weights 0.6 / 0.2 / 0.2 renormalized; every threshold skipped: score 1
  - a label without motion but a prediction with some: score 1 - (fraction of false motion)
dice_time: the score curve over steps t = 1..65 weighted by the time weights w(t) (sum 1).

ISNR(t) = 10 log10(MSE_zero / MSE_model(t)) in dB, with MSEs (not RMSEs) averaged; isnr65 at t = 65.
score = 100 (1 - RMSE_model / RMSE_zero), the RMSE averaged over steps; score65 at t = 65.
The zero predictor (no motion anywhere) is the reference of both.
"""

import numpy as np
import torch

import config
from config import T

N_DICE = len(config.DICE_THRESHOLDS)


# ---- soft Dice score ----------------------------------------------------------------------------------
def membership(x, tau):
    """Soft membership of magnitude x in "moving at threshold tau"."""
    return ((x - 0.5 * tau) / tau).clamp(0.0, 1.0)


def dice_terms(pred_px, true_px):
    """pred_px, true_px (N, H, W). Returns Dice (N, 3), used (N, 3) bool (False = skipped) and the
    false-motion fraction (N,), the mean prediction membership at the lowest threshold."""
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
    """(N, H, W) -> (N,) bool: at least one pixel's worth of motion at the lowest threshold (the
    membership falls with tau, so the lowest threshold decides)."""
    m_true = membership(true_px.float(), config.DICE_THRESHOLDS[0])
    return m_true.sum((-2, -1)) >= config.DICE_MIN_COUNT


def combine(dice, used, false_motion, has_motion):
    """The score rules on precomputed terms: dice, used (N, 3), false_motion, has_motion (N,) -> (N,)."""
    weights = torch.tensor(config.DICE_WEIGHTS, device=dice.device).view(1, -1) * used.float()   # (N, 3)
    total = weights.sum(1)
    score = (weights * dice).sum(1) / total.clamp(min=config.DICE_EPS)
    score = torch.where(total > 0, score, torch.ones_like(score))        # every threshold skipped
    only_false_motion = ~has_motion & used.any(1)
    return torch.where(only_false_motion, 1.0 - false_motion, score)


def prediction_score(pred_px, true_px):
    """Soft Dice score of each prediction: (N, H, W) -> (N,) in [0, 1]."""
    dice, used, false_motion = dice_terms(pred_px, true_px)
    return combine(dice, used, false_motion, label_has_motion(true_px))


def time_weight_values():
    """(T,) numpy weights w(t) for t = 1..65, piecewise linear through the knots, summing to 1."""
    steps = np.arange(1, T + 1, dtype=float)
    knot_steps = [k[0] for k in config.TIME_WEIGHT_KNOTS]
    knot_values = [k[1] for k in config.TIME_WEIGHT_KNOTS]
    w = np.interp(steps, knot_steps, knot_values)
    return w / w.sum()


def time_weights(device):
    """The time weights as a float32 tensor (T,)."""
    return torch.tensor(time_weight_values(), dtype=torch.float32, device=device)


@torch.no_grad()
def score_terms(pred_mag, true_mag):
    """pred_mag (B, S, H, W), true_mag (B, H, W). Returns the score (B, S) and the Dice of each
    threshold (B, S, 3), NaN where skipped, both float64 on the CPU."""
    b, s, h, w = pred_mag.shape
    pred = pred_mag.reshape(b * s, h, w)
    true = true_mag.unsqueeze(1).expand(b, s, h, w).reshape(b * s, h, w)
    dice, used, false_motion = dice_terms(pred, true)
    score = combine(dice, used, false_motion, label_has_motion(true))
    dice = torch.where(used, dice, torch.full_like(dice, float("nan")))
    return score.view(b, s).double().cpu(), dice.view(b, s, N_DICE).double().cpu()


# ---- squared errors ----------------------------------------------------------------------------------
@torch.no_grad()
def squared_error_sums(pred_mag, true_mag):
    """pred_mag (B, S, H, W), true_mag (B, H, W) -> per (clip, step) sum of squared errors and pixel
    count, (B, S, 2) float64 on the CPU."""
    target = true_mag.unsqueeze(1).expand_as(pred_mag)              # (B, S, H, W)
    diff = pred_mag.float() - target
    sums = torch.stack([(diff * diff).sum((-2, -1)), torch.ones_like(diff).sum((-2, -1))], -1)
    return sums.double().cpu()


def zero_rmse_per_clip(true_mag):
    """RMSE of predicting no motion, per clip: (N,) numpy."""
    mse = (true_mag.double() ** 2).mean((-2, -1))
    return torch.sqrt(mse).cpu().numpy()


# ---- averaging over draws, clips and scenes --------------------------------------------------------------
def mean_over_draws(values, seq_clip, n_clips):
    """values (N_seq, ...) -> (n_clips, ...), averaging the code draws of each clip."""
    out = np.zeros((n_clips,) + values.shape[1:])
    for c in range(n_clips):
        out[c] = values[seq_clip == c].mean(0)
    return out


def macro_mean(clip_values, clip_group, n_groups):
    """(n_clips, ...) -> mean over the clips of each scene, then over scenes."""
    group_means = []
    for g in range(n_groups):
        group_means.append(clip_values[clip_group == g].mean(0))
    return np.mean(np.stack(group_means), 0)


def nan_macro_mean(values, seq_clip, clip_group, n_groups):
    """values (N_seq,) with NaN where undefined -> the macro mean, ignoring NaN at every level."""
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
    """100 (1 - RMSE_model / RMSE_zero)."""
    return 100.0 * (1.0 - rmse_model / rmse_zero)


def isnr_db(mse_model, mse_zero):
    """10 log10(MSE_zero / MSE_model)."""
    return 10.0 * np.log10(mse_zero / mse_model)


def summarize_errors(sums, seq_clip, clip_group, n_groups, zero_clip_rmse):
    """Score and ISNR from the squared-error sums (N_seq, S, 2) over all 65 steps."""
    n_clips = len(clip_group)
    rmse = np.sqrt(sums[..., 0] / sums[..., 1])                      # (N_seq, S)
    clip_rmse = mean_over_draws(rmse, seq_clip, n_clips)             # (n_clips, S)
    rmse_curve = macro_mean(clip_rmse, clip_group, n_groups)         # (S,)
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
    """dice_time, the score curve and the Dice of each threshold at DICE_REPORT_STEPS, from the
    per-(sequence, step) scores (N_seq, 65) and Dice (N_seq, 65, 3)."""
    n_clips = len(clip_group)
    clip_scores = mean_over_draws(scores, seq_clip, n_clips)        # (n_clips, S)
    curve = macro_mean(clip_scores, clip_group, n_groups)            # (S,)
    w = time_weight_values()
    res = {"dice_time": float((w * curve).sum() / w.sum()), "dice_curve": curve.tolist(),
           "dice_score65": float(curve[-1])}
    for step in config.DICE_REPORT_STEPS:
        for k, tau in enumerate(config.DICE_THRESHOLDS):
            res[f"dice_t{step}_tau{tau:g}"] = nan_macro_mean(dice[:, step - 1, k], seq_clip, clip_group, n_groups)
    return res


class EvalLog:
    """Collects the per-(clip, draw, step) terms of an evaluation over all 65 steps."""

    def __init__(self):
        """An empty log."""
        self.error_sums = []
        self.scores = []
        self.dice = []
        self.seq_clip = []

    def add(self, pred_mag, true_mag, clip_indices):
        """pred_mag (B, 65, H, W), true_mag (B, H, W) for the clips clip_indices (list of B)."""
        self.error_sums.append(squared_error_sums(pred_mag, true_mag))
        score_values, dice = score_terms(pred_mag, true_mag)
        self.scores.append(score_values)
        self.dice.append(dice)
        self.seq_clip.extend(clip_indices)

    def summary(self, clips):
        """All metrics (a JSON-ready dict) for the ClipSet `clips`."""
        clip_group = clips.group_idx.cpu().numpy()
        n_groups = len(clips.groups)
        seq_clip = np.asarray(self.seq_clip)
        sums = torch.cat(self.error_sums).numpy()
        res = summarize_errors(sums, seq_clip, clip_group, n_groups, zero_rmse_per_clip(clips.labels[:, 2]))
        scores = torch.cat(self.scores).numpy()
        dice = torch.cat(self.dice).numpy()
        res.update(summarize_dice(scores, dice, seq_clip, clip_group, n_groups))
        return res
