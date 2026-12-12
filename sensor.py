"""The coded-exposure sensor: 16x16 code tiles, 8 absolute threshold levels.

Per pixel and step t the sensor gets a reset R, an exposure E and a threshold (one of the 8 levels
of config.LEVELS). With L the linear light of frame t and S the stored charge:
    S = S * (1 - R) + L * E          # reset first (multiply by 0), then expose
    bit = [S >= 65 * threshold]      # charge is in units where 65 full-scale frames give 65
The network sees, per step, the bit and the codes: channels (bit, R, E, threshold).

Codes are given as one 16x16 tile per step, repeated over the frame (repeat_tile).

Reachability: after n exposures since its last reset a pixel holds at most n frames of light, so a
level above n / 65 can never fire. Random codes only issue reachable levels (reachable_levels): the
target n * 2^(-8u) is moved to the nearest level (in log distance) that is not above n / 65, and to
the lowest level when no level is reachable.
"""

import torch

import config
from config import T


def levels(device):
    """The 8 threshold levels as a float32 tensor (8,)."""
    return torch.tensor(config.LEVELS, dtype=torch.float32, device=device)


def level_threshold(level):
    """Level indices (any shape, long) -> thresholds (same shape, float32)."""
    return levels(level.device)[level]


def repeat_tile(x, h, w):
    """(..., tile, tile) -> (..., h, w): pixel (y, z) gets tile entry (y % tile, z % tile)."""
    tile = x.shape[-1]
    reps = [1] * (x.dim() - 2) + [h // tile, w // tile]
    return x.repeat(*reps)


@torch.no_grad()
def simulate(L, R, E, threshold):
    """A whole exposure.

    L (B, T, H, W) linear light; R, E (bool or 0/1 float) and threshold (float): (B, T, H, W), or
    (T, H, W) shared by every clip. Returns x (B, T, 4, H, W) with channels (bit, R, E, threshold).
    """
    b, steps, h, w = L.shape
    R = R.float().expand(b, steps, h, w)
    E = E.float().expand(b, steps, h, w)
    threshold = threshold.float().expand(b, steps, h, w)
    S = L.new_zeros(b, h, w)
    x = torch.empty(b, steps, 4, h, w, device=L.device)
    for t in range(steps):
        S = S * (1 - R[:, t]) + L[:, t] * E[:, t]
        x[:, t, 0] = (S >= threshold[:, t] * T).float()
    x[:, :, 1] = R
    x[:, :, 2] = E
    x[:, :, 3] = threshold
    return x


@torch.no_grad()
def sensor_step(S, L_t, R_t, E_t, threshold_t):
    """One step, for the closed loop. S (B, H, W) charge; L_t, threshold_t float (B, H, W); R_t, E_t
    bool (B, H, W). Returns x_t (B, 4, H, W) and the new S. Same arithmetic as simulate()."""
    R = R_t.float()
    E = E_t.float()
    S = S * (1 - R) + L_t * E
    bit = (S >= threshold_t * T).float()
    return torch.stack((bit, R, E, threshold_t), 1), S


def nearest_level(target, cap, marks):
    """For each target, the nearer (in log distance) of the two neighbouring marks, the upper one
    only if it is <= cap; if no mark qualifies, the lowest mark. marks (K,) sorted ascending."""
    k = marks.numel()
    idx = torch.searchsorted(marks, target.contiguous(), right=True)    # number of marks <= target
    lo = marks[(idx - 1).clamp(min=0)]
    hi = marks[idx.clamp(max=k - 1)]
    hi_ok = (idx < k) & (hi <= cap)
    # In log distance, hi is nearer when target / lo > hi / target, i.e. target^2 > lo * hi.
    use_hi = hi_ok & ((idx == 0) | (target * target > lo * hi))
    return torch.where(use_hi, hi, lo)


def exposures_since_reset(r, e):
    """n per position after each step's reset and exposure: r, e bool (..., T, h, w) -> float32."""
    steps = r.shape[-3]
    n = torch.zeros_like(r[..., 0, :, :], dtype=torch.float32)
    out = []
    for t in range(steps):
        keep = (~r[..., t, :, :]).float()
        n = n * keep + e[..., t, :, :].float()
        out.append(n)
    return torch.stack(out, -3)


def reachable_levels(r, e, frac):
    """Levels for random codes: target = frac * n (in the units of 65 * level), moved to the nearest
    reachable level. r, e bool and frac float (..., T, h, w) -> level long, same shape."""
    marks65 = levels(r.device) * T
    n = exposures_since_reset(r, e)
    chosen = nearest_level(frac * n, n, marks65)           # exactly one of the entries of marks65
    return (chosen.unsqueeze(-1) == marks65).float().argmax(-1)


def highest_reachable_level(n):
    """The highest level whose threshold is <= n / 65, or 0 if none. n float (...) -> long (...)."""
    marks65 = levels(n.device) * T
    count = (marks65 <= n.unsqueeze(-1)).sum(-1)
    return (count - 1).clamp(min=0)


def levels_of(threshold):
    """Thresholds that are exactly levels -> level indices (long). Raises if one is not a level."""
    marks = levels(threshold.device)
    match = threshold.unsqueeze(-1) == marks                 # (..., 8)
    if not bool(match.any(-1).all()):
        raise ValueError("a threshold is not one of the 8 levels")
    return match.float().argmax(-1)
