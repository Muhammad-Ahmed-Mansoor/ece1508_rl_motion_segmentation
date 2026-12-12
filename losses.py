"""The training loss of the motion network.

Per prediction: Charbonnier on the magnitude plus uv_weight times a vector Charbonnier on (u, v), in
scaled units (labels / TARGET_SCALE). Per step t the per-pixel loss is averaged separately over
moving pixels (true magnitude > TAU) and static pixels, pooled over the batch, and the two means are
added, so the many static pixels do not drown the moving ones. Steps are weighted by a linear ramp
w_t proportional to t (later predictions matter more), normalized to sum to 65.
"""

import torch

import config
from config import T
from network import raw_to_uvm


def charbonnier(sq, eps):
    """sqrt(squared error + eps^2): L1-like for large errors, smooth at zero."""
    return torch.sqrt(sq + eps * eps)


def linear_step_weights(device):
    """(T,) weights w_t proportional to t (t = 1..65), summing to 65."""
    w = torch.arange(1, T + 1, device=device, dtype=torch.float32)
    return w * (T / w.sum())


def motion_loss(pred_uvm, target_uvm, t0, uv_weight):
    """pred_uvm, target_uvm (M, 3, H, W) in scaled units; t0 (M,) 0-based steps of the predictions.

    Returns (loss, per-step loss (T,) detached, present (T,) bool).
    """
    tau_scaled = config.TAU / config.TARGET_SCALE
    d = pred_uvm - target_uvm                                       # (M, 3, H, W)
    per_pixel = charbonnier(d[:, 2] ** 2, config.CHARB_EPS)         # (M, H, W)
    uv_sq = d[:, 0] ** 2 + d[:, 1] ** 2
    per_pixel = per_pixel + uv_weight * charbonnier(uv_sq, config.CHARB_EPS)
    moving = (target_uvm[:, 2] > tau_scaled).float()
    static = 1.0 - moving

    # Per-sample sums, then pooled per step.
    stats = torch.stack(((per_pixel * moving).sum((1, 2)), moving.sum((1, 2)),
                         (per_pixel * static).sum((1, 2)), static.sum((1, 2))), 1)    # (M, 4)
    per_step = torch.zeros(T, 4, device=per_pixel.device)
    per_step = per_step.index_add(0, t0, stats)                                       # (T, 4)
    moving_mean = per_step[:, 0] / per_step[:, 1].clamp(min=1)
    static_mean = per_step[:, 2] / per_step[:, 3].clamp(min=1)
    l_t = moving_mean + static_mean                                                    # (T,)
    present = (per_step[:, 1] + per_step[:, 3]) > 0

    w = linear_step_weights(per_pixel.device)
    loss = (w * l_t * present).sum() / present.sum().clamp(min=1)
    return loss, l_t.detach(), present


def supervised_step(model, opt, x, labels, k, uv_weight, grad_clip, bf16, gen):
    """One update of the network on code histories x (B, T, 4, H, W) and labels (B, 3, H, W),
    with the loss at k random steps per clip. Returns (loss, grad norm) as tensors."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        raw, t0, sample = model.train_forward(x, k, gen)
    pred = raw_to_uvm(raw)                                       # (B*k, 3, H, W), scaled units
    target = labels[sample] / config.TARGET_SCALE
    loss, _, _ = motion_loss(pred, target, t0, uv_weight)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return loss.detach(), grad_norm.detach()
