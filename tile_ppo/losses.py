"""The training loss: Charbonnier on the magnitude and on (u, v). Moving and static pixels are
averaged separately so the static ones do not drown out the moving ones, and later steps weigh more.
"""

import torch

import config
from config import T
from network import raw_to_uvm


def charbonnier(sq, eps):
    """sqrt(squared error + eps^2): like L1 for large errors, but smooth at zero."""
    return torch.sqrt(sq + eps * eps)


def linear_step_weights(device):
    w = torch.arange(1, T + 1, device=device, dtype=torch.float32)
    return w * (T / w.sum())


def motion_loss(pred_uvm, target_uvm, t0, uv_weight):
    """The loss over predictions made at steps t0. Also returns the loss of each step and which
    steps were present in the batch."""
    tau_scaled = config.TAU / config.TARGET_SCALE
    d = pred_uvm - target_uvm
    per_pixel = charbonnier(d[:, 2] ** 2, config.CHARB_EPS)
    uv_sq = d[:, 0] ** 2 + d[:, 1] ** 2
    per_pixel = per_pixel + uv_weight * charbonnier(uv_sq, config.CHARB_EPS)
    moving = (target_uvm[:, 2] > tau_scaled).float()
    static = 1.0 - moving
    stats = torch.stack(((per_pixel * moving).sum((1, 2)), moving.sum((1, 2)),
                         (per_pixel * static).sum((1, 2)), static.sum((1, 2))), 1)
    per_step = torch.zeros(T, 4, device=per_pixel.device)
    per_step = per_step.index_add(0, t0, stats)
    moving_mean = per_step[:, 0] / per_step[:, 1].clamp(min=1)
    static_mean = per_step[:, 2] / per_step[:, 3].clamp(min=1)
    l_t = moving_mean + static_mean
    present = (per_step[:, 1] + per_step[:, 3]) > 0

    w = linear_step_weights(per_pixel.device)
    loss = (w * l_t * present).sum() / present.sum().clamp(min=1)
    return loss, l_t.detach(), present


def supervised_step(model, opt, x, labels, k, uv_weight, grad_clip, bf16, gen):
    """One update of the network, with the loss at k random steps per clip."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        raw, t0, sample = model.train_forward(x, k, gen)
    pred = raw_to_uvm(raw)
    target = labels[sample] / config.TARGET_SCALE
    loss, _, _ = motion_loss(pred, target, t0, uv_weight)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return loss.detach(), grad_norm.detach()