"""Per-batch augmentation on the GPU (training only, never in evaluation).

Only augmentations that keep the labels exact:
  flips          per clip one of identity, horizontal flip, vertical flip, 180 degree rotation
  time reversal  per clip with probability 0.5: frames played backwards, u and v negated
  static clips   per clip with probability 0.1: one frame repeated 65 times, label all zero
Modes (config.AUGMENT_MODES): "flips_reverse" = flips and time reversal (PPO rollouts);
"full" = all three (training the network and the learned tiles).

frames (B, T, H, W) uint8; labels (B, 3, H, W) = (u, v, magnitude) in px/frame.
"""

import torch

import config


def random_flips(frames, labels, gen):
    """A horizontal flip negates u, a vertical flip negates v; the magnitude is unchanged."""
    b = frames.shape[0]
    op = torch.randint(0, 4, (b,), device=frames.device, generator=gen)
    hflip = (op % 2) == 1
    vflip = op >= 2
    return apply_flips(frames, labels, hflip, vflip)


def apply_flips(frames, labels, hflip, vflip):
    """Flip the clips where hflip / vflip (B,) are True and fix the signs of u and v."""
    hf = hflip.view(-1, 1, 1, 1)
    vf = vflip.view(-1, 1, 1, 1)
    frames = torch.where(hf, frames.flip(-1), frames)
    frames = torch.where(vf, frames.flip(-2), frames)
    labels = torch.where(hf, labels.flip(-1), labels)
    labels = torch.where(vf, labels.flip(-2), labels)
    u_sign = 1.0 - 2.0 * hflip.float()                      # (B,)
    v_sign = 1.0 - 2.0 * vflip.float()
    labels = labels.clone()
    labels[:, 0] = labels[:, 0] * u_sign.view(-1, 1, 1)
    labels[:, 1] = labels[:, 1] * v_sign.view(-1, 1, 1)
    return frames, labels


def apply_reversal(frames, labels, reverse):
    """Reverse the frame order of the clips where reverse (B,) is True. Played backwards, every
    pixel moves the other way: u and v change sign, the magnitude stays."""
    rf = reverse.view(-1, 1, 1, 1)
    frames = torch.where(rf, frames.flip(1), frames)
    sign = 1.0 - 2.0 * reverse.float()                       # (B,)
    labels = labels.clone()
    labels[:, 0] = labels[:, 0] * sign.view(-1, 1, 1)
    labels[:, 1] = labels[:, 1] * sign.view(-1, 1, 1)
    return frames, labels


def time_reversal(frames, labels, gen):
    """Reverse each clip with probability config.TIME_REVERSAL_PROB."""
    reverse = torch.rand(frames.shape[0], device=frames.device, generator=gen) < config.TIME_REVERSAL_PROB
    return apply_reversal(frames, labels, reverse)


def apply_static(frames, labels, static, frame_index):
    """Clips where static (B,) is True become frame frame_index (B,) repeated for all steps, with a
    zero label (nothing moves)."""
    b, steps = frames.shape[:2]
    one_frame = frames[torch.arange(b, device=frames.device), frame_index]       # (B, H, W)
    repeated = one_frame.unsqueeze(1).expand(-1, steps, -1, -1)                  # (B, T, H, W)
    sf = static.view(-1, 1, 1, 1)
    frames = torch.where(sf, repeated, frames)
    labels = torch.where(sf, torch.zeros_like(labels), labels)
    return frames, labels


def static_clips(frames, labels, gen):
    """Make each clip static with probability config.STATIC_CLIP_FRACTION, so the network also
    learns to predict no motion."""
    b, steps = frames.shape[:2]
    static = torch.rand(b, device=frames.device, generator=gen) < config.STATIC_CLIP_FRACTION
    frame_index = torch.randint(0, steps, (b,), device=frames.device, generator=gen)
    return apply_static(frames, labels, static, frame_index)


def augment_batch(frames, labels, gen, mode):
    """Apply the augmentations of `mode` (config.AUGMENT_MODES) in a fixed order."""
    if mode not in config.AUGMENT_MODES:
        raise ValueError(f"augment mode must be one of {config.AUGMENT_MODES}")
    frames, labels = random_flips(frames, labels, gen)
    frames, labels = time_reversal(frames, labels, gen)
    if mode == "full":
        frames, labels = static_clips(frames, labels, gen)
    return frames, labels
