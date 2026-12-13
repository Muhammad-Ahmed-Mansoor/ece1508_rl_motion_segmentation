"""A 16x16 code tile learned together with the network by gradient descent. The forward pass is the
exact binary sensor; the backward pass uses smooth sigmoid stand-ins for the hard steps.
"""

import math

import torch
from torch import nn

import config
import sensor
from config import T

TILE_SEED = 7_000_000
LOGIT_INIT = 2.0
LOGIT_CLAMP = 4.0
EPS = 1e-7


def sum_to_shape(g, shape):
    """Sum a broadcast gradient back over its leading dimensions."""
    while g.dim() > len(shape):
        g = g.sum(0)
    return g


class HardST(torch.autograd.Function):
    """Forward: [logit > 0]. Backward: the slope of sigmoid(logit / temp)."""

    @staticmethod
    def forward(ctx, logit, temp):
        ctx.save_for_backward(logit)
        ctx.temp = temp
        return (logit > 0).to(logit.dtype)

    @staticmethod
    def backward(ctx, g):
        (logit,) = ctx.saved_tensors
        sg = torch.sigmoid(logit / ctx.temp)
        return g * sg * (1 - sg) / ctx.temp, None


class CompareST(torch.autograd.Function):
    """Forward: the exact comparator bit. Backward: the slope of sigmoid((ln(S / 65) - phi) / s),
    which sends gradient to both the charge S and phi = ln(threshold)."""

    @staticmethod
    def forward(ctx, S, phi, s, threshold):
        ctx.save_for_backward(S, phi)
        ctx.s = s
        return (S >= threshold * T).to(S.dtype)

    @staticmethod
    def backward(ctx, g):
        S, phi = ctx.saved_tensors
        q = S / T + EPS
        sg = torch.sigmoid((torch.log(q) - phi) / ctx.s)
        d = g * sg * (1 - sg) / ctx.s
        return d / (q * T), sum_to_shape(-d, phi.shape), None, None


def simulate_straight_through(L, R, E, threshold, phi, s):
    """Like sensor.simulate, with the same forward output, but gradients flow back to the tile."""
    b, steps, h, w = L.shape
    S = L.new_zeros(b, h, w)
    bits = []
    for t in range(steps):
        S = S * (1 - R[t]) + L[:, t] * E[t]
        bits.append(CompareST.apply(S, phi[t], s, threshold[t].detach()))
    code_channels = torch.stack((R, E, threshold), 1).unsqueeze(0).expand(b, steps, 3, h, w)
    return torch.cat((torch.stack(bits, 1).unsqueeze(2), code_channels), 2)


def reachable_charge(R, E):
    """The highest charge each pixel can hold, n / 65 with n the exposures since the last reset."""
    n = torch.zeros_like(R[0], dtype=torch.float32)
    out = []
    for t in range(R.shape[0]):
        n = n * (~R[t]) + E[t]
        out.append(n / T)
    return torch.stack(out)


class LearnedTile(nn.Module):
    """The tile's parameters: reset and exposure logits and phi = ln(threshold) for every step and
    position. The initial logits are +/-2 to match a random draw, seeded by TILE_SEED + run seed."""

    def __init__(self, size=config.TILE):
        super().__init__()
        shape = (T, size, size)
        self.r_logit = nn.Parameter(torch.zeros(shape))
        self.e_logit = nn.Parameter(torch.zeros(shape))
        self.phi = nn.Parameter(torch.zeros(shape))
        self.register_buffer("r0", torch.zeros(shape, dtype=torch.bool))
        self.register_buffer("e0", torch.zeros(shape, dtype=torch.bool))
        self.register_buffer("phi0", torch.zeros(shape))
        self.register_buffer("marks", torch.tensor(config.LEVELS, dtype=torch.float32))
        self.log_min = math.log(config.LEVELS[0])
        self.log_max = math.log(config.LEVELS[-1])

    def snap(self, threshold):
        """The nearest level on a log scale."""
        return sensor.nearest_level(threshold, torch.full_like(threshold, math.inf), self.marks)

    @torch.no_grad()
    def init_random_draw(self, seed, p, q):
        """Start from one random draw at rates p and q, with reachable levels."""
        device = self.phi.device
        g = torch.Generator(device=device)
        g.manual_seed(TILE_SEED + seed)
        r = torch.rand(self.phi.shape, device=device, generator=g) < p
        e = torch.rand(self.phi.shape, device=device, generator=g) < q
        u = torch.rand(self.phi.shape, device=device, generator=g)
        cap = reachable_charge(r, e)
        threshold = sensor.nearest_level(cap * torch.exp2(-config.LOG_OCTAVES * u), cap, self.marks)
        self.r_logit.copy_(torch.where(r, LOGIT_INIT, -LOGIT_INIT))
        self.e_logit.copy_(torch.where(e, LOGIT_INIT, -LOGIT_INIT))
        self.phi.copy_(torch.log(threshold))
        self.r0.copy_(r)
        self.e0.copy_(e)
        self.phi0.copy_(self.phi)

    @torch.no_grad()
    def clamp_(self):
        """Keep the logits in [-4, 4] so the surrogate gradient never vanishes, and phi between the
        lowest and highest level."""
        self.r_logit.clamp_(-LOGIT_CLAMP, LOGIT_CLAMP)
        self.e_logit.clamp_(-LOGIT_CLAMP, LOGIT_CLAMP)
        self.phi.clamp_(self.log_min, self.log_max)

    def hard(self):
        """The tile's actual codes: reset, exposure and level."""
        threshold = self.snap(torch.exp(self.phi.detach()))
        return self.r_logit.detach() > 0, self.e_logit.detach() > 0, sensor.levels_of(threshold)

    def straight_through(self, temp):
        """Codes for training: exact values going forward, with surrogate gradients going back."""
        threshold = torch.exp(self.phi)
        threshold = self.snap(threshold.detach()) + (threshold - threshold.detach())
        return HardST.apply(self.r_logit, temp), HardST.apply(self.e_logit, temp), threshold, self.phi


@torch.no_grad()
def tile_stats(tile):
    """Statistics of the tile: rates, level histogram and how much changed since the initial draw."""
    r, e, level = tile.hard()
    level0 = sensor.levels_of(tile.snap(torch.exp(tile.phi0)))
    hist = torch.bincount(level.flatten(), minlength=config.N_LEVELS).float()
    hist = hist / hist.sum()
    out = {"r_rate": r.float().mean().item(), "e_rate": e.float().mean().item(),
           "r_flip": (r != tile.r0).float().mean().item(), "e_flip": (e != tile.e0).float().mean().item(),
           "level_changed": (level != level0).float().mean().item()}
    for k in range(config.N_LEVELS):
        out[f"level_{k}"] = hist[k].item()
    return out