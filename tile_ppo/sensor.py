"""The coded-exposure sensor. At each step every pixel gets a reset R, an exposure E and one of 8
threshold levels, then:
    S = S * (1 - R) + L * E
    bit = [S >= 65 * threshold]
where L is the light and S the stored charge. The codes are a 16x16 tile repeated across the frame.
A pixel exposed n times since its last reset can never reach a level above n / 65.
"""

import torch

import config
from config import T


def levels(device):
    """The 8 threshold levels as a tensor."""
    return torch.tensor(config.LEVELS, dtype=torch.float32, device=device)


def level_threshold(level):
    """Turn level indices into threshold values."""
    return levels(level.device)[level]


def repeat_tile(x, h, w):
    """Repeat a 16x16 tile across the frame until it is h by w."""
    tile = x.shape[-1]
    reps = [1] * (x.dim() - 2) + [h // tile, w // tile]
    return x.repeat(*reps)


@torch.no_grad()
def simulate(L, R, E, threshold):
    """Run the sensor over whole clips. Returns the bit and the codes of every step, (B, T, 4, H, W).
    The codes can be shared by every clip."""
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
    """Run the sensor for one step, for the closed loop. Returns the network input and the new charge."""
    R = R_t.float()
    E = E_t.float()
    S = S * (1 - R) + L_t * E
    bit = (S >= threshold_t * T).float()
    return torch.stack((bit, R, E, threshold_t), 1), S


def nearest_level(target, cap, marks):
    """Pick the mark closest to each target on a log scale, but never one above cap. If none fits,
    use the lowest mark."""
    k = marks.numel()
    idx = torch.searchsorted(marks, target.contiguous(), right=True)
    lo = marks[(idx - 1).clamp(min=0)]
    hi = marks[idx.clamp(max=k - 1)]
    hi_ok = (idx < k) & (hi <= cap)
    use_hi = hi_ok & ((idx == 0) | (target * target > lo * hi))
    return torch.where(use_hi, hi, lo)


def exposures_since_reset(r, e):
    """Count how many times each pixel has been exposed since its last reset, at every step."""
    steps = r.shape[-3]
    n = torch.zeros_like(r[..., 0, :, :], dtype=torch.float32)
    out = []
    for t in range(steps):
        keep = (~r[..., t, :, :]).float()
        n = n * keep + e[..., t, :, :].float()
        out.append(n)
    return torch.stack(out, -3)


def reachable_levels(r, e, frac):
    """Levels for random codes: aim for frac * n and take the closest level the pixel can reach."""
    marks65 = levels(r.device) * T
    n = exposures_since_reset(r, e)
    chosen = nearest_level(frac * n, n, marks65)
    return (chosen.unsqueeze(-1) == marks65).float().argmax(-1)


def highest_reachable_level(n):
    """The highest level a pixel with n exposures can reach, or 0 if none can."""
    marks65 = levels(n.device) * T
    count = (marks65 <= n.unsqueeze(-1)).sum(-1)
    return (count - 1).clamp(min=0)


def levels_of(threshold):
    """Turn threshold values back into level indices. Raises if a value is not one of the levels."""
    marks = levels(threshold.device)
    match = threshold.unsqueeze(-1) == marks
    if not bool(match.any(-1).all()):
        raise ValueError("a threshold is not one of the 8 levels")
    return match.float().argmax(-1)