"""Code generators: random codes, fixed statistics and one fixed tile. Each returns full-frame R, E
and threshold, each (B, T, H, W), from one 16x16 tile per step repeated over the frame.

Random codes draw p, q and c per clip; fixed statistics use the same p, q and c for every clip.
Evaluation code functions code_fn(rows, draw, device, shape) seed each clip row and draw separately,
so a clip's codes never depend on the batch.
"""

import torch

import config
import sensor
from config import H, T, W


def random_pq(b, gen, device):
    """Per-clip rates: p = 0 w.p. 0.2 else U(0, 0.5); q = 1 w.p. 0.5 else U(0.5, 1)."""
    u = torch.rand(4, b, device=device, generator=gen)
    p_uniform = config.P_MAX * u[1]
    p = torch.where(u[0] < config.P_ZERO_RESET, 0.0, p_uniform)
    q_uniform = config.Q_MIN + (1.0 - config.Q_MIN) * u[3]
    q = torch.where(u[2] < config.P_FULL_EXPOSURE, 1.0, q_uniform)
    return p, q


def u_to_frac(u):
    """Log-uniform target fraction 2^(-8u) of the reachable charge."""
    return torch.exp2(-config.LOG_OCTAVES * u)


def tile_codes(p, q, c, gen, steps):
    """Tiles from statistics p, q, c: R ~ Bern(p), E ~ Bern(q) and u = clip(c + U(0, 1) - 0.5, 0, 1),
    drawn in this order, then the reachable level nearest to 2^(-8u) of the charge.
    Returns R and E as bool and level as long, each (B, steps, 16, 16)."""
    b = p.shape[0]
    device = p.device
    shape = (b, steps, config.TILE, config.TILE)
    r = torch.rand(shape, device=device, generator=gen) < p.view(-1, 1, 1, 1)
    e = torch.rand(shape, device=device, generator=gen) < q.view(-1, 1, 1, 1)
    u = torch.rand(shape, device=device, generator=gen) + c.view(-1, 1, 1, 1) - 0.5
    level = sensor.reachable_levels(r, e, u_to_frac(u.clamp(0.0, 1.0)))
    return r, e, level


def full_frame(r, e, level, h, w):
    """Tile codes (..., 16, 16) -> full-frame R, E and threshold (..., h, w)."""
    threshold = sensor.level_threshold(level)
    return sensor.repeat_tile(r, h, w), sensor.repeat_tile(e, h, w), sensor.repeat_tile(threshold, h, w)


def random_codes(b, gen, device, shape=(T, H, W)):
    """Random codes for a training batch."""
    steps, h, w = shape
    p, q = random_pq(b, gen, device)
    c_lo, c_hi = config.C_RANGE
    c = c_lo + (c_hi - c_lo) * torch.rand(b, device=device, generator=gen)
    r, e, level = tile_codes(p, q, c, gen, steps)
    return full_frame(r, e, level, h, w)


def seeded_random_codes(rows, draw, device, shape=(T, H, W)):
    """Code function: random codes, one seed per clip row and draw."""
    gen = torch.Generator(device=device)
    parts = ([], [], [])
    for row in rows:
        gen.manual_seed(config.RANDOM_CODES_SEED_BASE + config.DRAW_SEED_STRIDE * draw + int(row))
        codes = random_codes(1, gen, device, shape)
        for part, code in zip(parts, codes):
            part.append(code)
    return torch.cat(parts[0]), torch.cat(parts[1]), torch.cat(parts[2])


def fixed_statistics_code_fn(p, q, c):
    """Code function for fixed statistics p, q, c, seeded per clip row and draw. Every setting uses
    the same seeds, so settings are compared on the same random numbers."""
    def code_fn(rows, draw, device, shape):
        steps, h, w = shape
        gen = torch.Generator(device=device)
        parts = ([], [], [])
        for row in rows:
            gen.manual_seed(config.FIXED_CODES_SEED_BASE + config.DRAW_SEED_STRIDE * draw + int(row))
            stats = [torch.full((1,), float(v), device=device) for v in (p, q, c)]
            r, e, level = tile_codes(stats[0], stats[1], stats[2], gen, steps)
            codes = full_frame(r, e, level, h, w)
            for part, code in zip(parts, codes):
                part.append(code)
        return torch.cat(parts[0]), torch.cat(parts[1]), torch.cat(parts[2])
    return code_fn


def fixed_tile_code_fn(r, e, level):
    """Code function for one deterministic tile (T, 16, 16), the same for every clip and draw."""
    def code_fn(rows, draw, device, shape):
        """The tile repeated over the frame, with a batch dimension of 1 shared by all clips."""
        _, h, w = shape
        R, E, threshold = full_frame(r.to(device), e.to(device), level.to(device), h, w)
        return R.unsqueeze(0), E.unsqueeze(0), threshold.unsqueeze(0)
    return code_fn