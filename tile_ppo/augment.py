"""Per-batch augmentation on the GPU, used only in training. Every augmentation keeps the labels exact:
  flips          per clip: identity, horizontal, vertical or 180 degree rotation
  time reversal  with probability 0.5: frames played backwards, u and v negated
  static clips   with probability 0.1: one frame repeated 65 times, label all zero
Mode "flips_reverse" uses the first two, for PPO rollouts; "full" uses all three, for training the
network and the learned tiles.

frames (B, T, H, W) uint8; labels (B, 3, H, W) = (u, v, magnitude) in px/frame.
"""

import torch

import config


def random_flips(frames, labels, gen):
    """A horizontal flip negates u, a vertical flip negates v."""
    b = frames.shape[0]
    op = torch.randint(0, 4, (b,), device=frames.device, generator=gen)
    hflip = (op % 2) == 1
    vflip = op >= 2
    return apply_flips(frames, labels, hflip, vflip)


def apply_flips(frames, labels, hflip, vflip):
    """Flip the clips where hflip or vflip is True and fix the signs of u and v."""
    hf = hflip.view(-1, 1, 1, 1)
    vf = vflip.view(-1, 1, 1, 1)
    frames = torch.where(hf, frames.flip(-1), frames)
    frames = torch.where(vf, frames.flip(-2), frames)
    labels = torch.where(hf, labels.flip(-1), labels)
    labels = torch.where(vf, labels.flip(-2), labels)
    u_sign = 1.0 - 2.0 * hflip.float()
    v_sign = 1.0 - 2.0 * vflip.float()
    labels = labels.clone()
    labels[:, 0] = labels[:, 0] * u_sign.view(-1, 1, 1)
    labels[:, 1] = labels[:, 1] * v_sign.view(-1, 1, 1)
    return frames, labels


def apply_reversal(frames, labels, reverse):
    """Play the clips where reverse is True backwards; u and v change sign."""
    rf = reverse.view(-1, 1, 1, 1)
    frames = torch.where(rf, frames.flip(1), frames)
    sign = 1.0 - 2.0 * reverse.float()
    labels = labels.clone()
    labels[:, 0] = labels[:, 0] * sign.view(-1, 1, 1)
    labels[:, 1] = labels[:, 1] * sign.view(-1, 1, 1)
    return frames, labels


def time_reversal(frames, labels, gen):
    """Reverse each clip with probability config.TIME_REVERSAL_PROB."""
    reverse = torch.rand(frames.shape[0], device=frames.device, generator=gen) < config.TIME_REVERSAL_PROB
    return apply_reversal(frames, labels, reverse)


def apply_static(frames, labels, static, frame_index):
    """Clips where static is True become one frame repeated for all steps, with a zero label."""
    b, steps = frames.shape[:2]
    one_frame = frames[torch.arange(b, device=frames.device), frame_index]
    repeated = one_frame.unsqueeze(1).expand(-1, steps, -1, -1)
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
    """Apply the augmentations of `mode` in a fixed order."""
    if mode not in config.AUGMENT_MODES:
        raise ValueError(f"augment mode must be one of {config.AUGMENT_MODES}")
    frames, labels = random_flips(frames, labels, gen)
    frames, labels = time_reversal(frames, labels, gen)
    if mode == "full":
        frames, labels = static_clips(frames, labels, gen)
    return frames, labels