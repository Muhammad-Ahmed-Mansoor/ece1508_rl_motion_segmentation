"""The motion network: a U-Net that reads the coded sensor output and predicts the motion map.

Input for a prediction after `seen` steps: all 65 step slots x (bit, R, E, threshold, valid), with the
slots of steps not yet seen set to zero: 325 channels. seen = 0 is the empty history.

U-Net: four encoder levels (widths 28, 56, 112, 224; each level two 3x3 conv + GroupNorm + SiLU
blocks, stride 2 between levels) and three decoder levels with skip connections and bilinear
upsampling. The final decoder features (B, 28, H, W) feed the motion head, a 1x1 conv to
(u, v, r): the direction (u, v) and the magnitude softplus(r), in units of px/frame / TARGET_SCALE.

The same final features, averaged over the repetitions of each tile position, are the PPO
policy's observation (policy_observation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from config import N_CODE_CHANNELS, T

N_MOTION_CHANNELS = 3                       # u, v, r
GROUPS_DIVISIBLE = 8
GROUPS_OTHER = 4


def group_norm(c):
    """GroupNorm with 8 groups (4 when c is not a multiple of 8)."""
    groups = GROUPS_DIVISIBLE if c % GROUPS_DIVISIBLE == 0 else GROUPS_OTHER
    return nn.GroupNorm(groups, c)


class ConvGN(nn.Sequential):
    """3x3 conv (no bias), GroupNorm, SiLU. GroupNorm never mixes clips."""

    def __init__(self, cin, cout, stride=1):
        """A block from cin to cout channels; stride 2 halves the resolution."""
        super().__init__(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), group_norm(cout), nn.SiLU(inplace=True))


def up2(x):
    """Bilinear upsampling by 2."""
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def raw_to_uvm(raw):
    """Raw motion output (..., 3, H, W) -> (u, v, magnitude) in scaled units, magnitude = softplus(r)."""
    raw = raw.float()
    u = raw[..., 0, :, :]
    v = raw[..., 1, :, :]
    mag = F.softplus(raw[..., 2, :, :])
    return torch.stack((u, v, mag), -3)


def magnitude_px(raw):
    """Raw motion output (..., 3, H, W) -> predicted magnitude (..., H, W) in px/frame. Rewards and
    evaluation both use this one function, so their units cannot drift apart."""
    return raw_to_uvm(raw)[..., 2, :, :] * config.TARGET_SCALE


def set_tf32(enabled):
    """TF32 for float32 matmuls and convolutions (the bf16 parts are not affected)."""
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


class MotionNet(nn.Module):
    """U-Net trunk and motion head."""

    def __init__(self, base=config.BASE_WIDTH):
        """Widths base, 2 base, 4 base, 8 base."""
        super().__init__()
        w0, w1, w2, w3 = base, 2 * base, 4 * base, 8 * base
        cin = (N_CODE_CHANNELS + 1) * T
        self.e0 = nn.Sequential(ConvGN(cin, w0), ConvGN(w0, w0))
        self.e1 = nn.Sequential(ConvGN(w0, w1, 2), ConvGN(w1, w1))
        self.e2 = nn.Sequential(ConvGN(w1, w2, 2), ConvGN(w2, w2))
        self.e3 = nn.Sequential(ConvGN(w2, w3, 2), ConvGN(w3, w3))
        self.d2 = nn.Sequential(ConvGN(w3 + w2, w2), ConvGN(w2, w2))
        self.d1 = nn.Sequential(ConvGN(w2 + w1, w1), ConvGN(w1, w1))
        self.d0 = nn.Sequential(ConvGN(w1 + w0, w0), ConvGN(w0, w0))
        self.head = nn.Conv2d(w0, N_MOTION_CHANNELS, 1)

    @staticmethod
    def masked_input(x, seen):
        """x (B, T, 4, H, W) code history; seen (B,) steps observed so far (0..65) -> (B, 5T, H, W)."""
        b, steps, _, h, w = x.shape
        slot = torch.arange(steps, device=x.device)                 # (T,)
        valid = (slot[None, :] < seen[:, None]).to(x.dtype)         # (B, T)
        valid = valid.view(b, steps, 1, 1, 1)
        inp = torch.cat((x * valid, valid.expand(b, steps, 1, h, w)), 2)   # (B, T, 5, H, W)
        return inp.reshape(b, steps * (N_CODE_CHANNELS + 1), h, w)

    def trunk(self, inp):
        """(B, 5T, H, W) -> final decoder features (B, 28, H, W)."""
        e0 = self.e0(inp)
        e1 = self.e1(e0)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        y = self.d2(torch.cat((up2(e3), e2), 1))
        y = self.d1(torch.cat((up2(y), e1), 1))
        y = self.d0(torch.cat((up2(y), e0), 1))
        return y

    def motion(self, feat):
        """Raw motion output (B, 3, H, W) from the features."""
        return self.head(feat)

    def query(self, x, seen):
        """Raw motion output after `seen` steps: (B, 3, H, W)."""
        return self.motion(self.trunk(self.masked_input(x, seen)))

    def train_forward(self, x, k, gen):
        """k random query steps per clip (the same codes for all k).

        Returns raw (B*k, 3, H, W), the 0-based query step (B*k,) and the clip index (B*k,).
        """
        b, steps = x.shape[:2]
        t0 = torch.randint(0, steps, (b * k,), device=x.device, generator=gen)
        sample = torch.arange(b, device=x.device).repeat_interleave(k)
        raw = self.query(x[sample], t0 + 1)
        return raw, t0, sample

    def predict_steps(self, x, steps0, chunk):
        """Raw motion outputs at the 0-based steps `steps0`, `chunk` steps per pass: (B, S, 3, H, W)."""
        b = x.shape[0]
        outs = []
        for i in range(0, len(steps0), chunk):
            part = steps0[i:i + chunk]
            n = len(part)
            seen = torch.tensor(part, device=x.device).repeat_interleave(b) + 1   # (n*B,), step-major
            xs = x.repeat(n, 1, 1, 1, 1)                                         # (n*B, T, 4, H, W)
            raw = self.query(xs, seen)                                           # (n*B, 3, H, W)
            raw = raw.view(n, b, *raw.shape[1:]).transpose(0, 1)                 # (B, n, 3, H, W)
            outs.append(raw)
        return torch.cat(outs, 1)


def phase_pool(feat, tile):
    """(B, C, H, W) -> (B, C, tile, tile): position (i, j) averages the pixels (a * tile + i,
    b * tile + j) over all blocks a, b, i.e. the pixels that share its codes."""
    b, c, h, w = feat.shape
    blocks = feat.reshape(b, c, h // tile, tile, w // tile, tile)
    return blocks.mean((2, 4))


def policy_observation(feat, seen, tile=config.TILE):
    """Features -> PPO observation (B, 2C + 1, tile, tile), float32: the phase-pooled features, the
    globally pooled features as constant planes, and seen / 65."""
    feat = feat.detach().float()
    b, c = feat.shape[:2]
    phase = phase_pool(feat, tile)                                      # (B, C, tile, tile)
    glob = feat.mean((2, 3)).view(b, c, 1, 1).expand(b, c, tile, tile)
    plane = (seen.float() / T).view(b, 1, 1, 1).expand(b, 1, tile, tile)
    return torch.cat((phase, glob, plane), 1)


def load_network(path, device):
    """A MotionNet from a checkpoint file holding {"network": state_dict, ...}; in eval mode."""
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    return model


def n_params(module):
    """Number of parameters."""
    total = 0
    for p in module.parameters():
        total += p.numel()
    return total
