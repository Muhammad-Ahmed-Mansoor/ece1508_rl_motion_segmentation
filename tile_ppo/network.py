"""The motion network: a U-Net that reads the coded sensor output and predicts the motion map.

To predict after `seen` steps, the network gets all 65 step slots, each with (bit, R, E, threshold,
valid), and the slots not seen yet are zero, so 325 input channels in total. The U-Net has four
encoder levels of width 28, 56, 112 and 224 and three decoder levels with skip connections. Its head
outputs (u, v, r): the direction and the magnitude softplus(r), divided by TARGET_SCALE.

The final features, averaged over each tile position, are also what the PPO policy observes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from config import N_CODE_CHANNELS, T

N_MOTION_CHANNELS = 3
GROUPS_DIVISIBLE = 8
GROUPS_OTHER = 4


def group_norm(c):
    groups = GROUPS_DIVISIBLE if c % GROUPS_DIVISIBLE == 0 else GROUPS_OTHER
    return nn.GroupNorm(groups, c)


class ConvGN(nn.Sequential):
    """3x3 conv, GroupNorm and SiLU. GroupNorm never mixes clips."""

    def __init__(self, cin, cout, stride=1):
        super().__init__(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), group_norm(cout), nn.SiLU(inplace=True))


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def raw_to_uvm(raw):
    raw = raw.float()
    u = raw[..., 0, :, :]
    v = raw[..., 1, :, :]
    mag = F.softplus(raw[..., 2, :, :])
    return torch.stack((u, v, mag), -3)


def magnitude_px(raw):
    """The predicted magnitude in px/frame. Rewards and evaluation both use this function, so
    their units always agree."""
    return raw_to_uvm(raw)[..., 2, :, :] * config.TARGET_SCALE


def set_tf32(enabled):
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


class MotionNet(nn.Module):
    def __init__(self, base=config.BASE_WIDTH):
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
        """Build the network input from the code history, with the steps not seen yet zeroed out."""
        b, steps, _, h, w = x.shape
        slot = torch.arange(steps, device=x.device)
        valid = (slot[None, :] < seen[:, None]).to(x.dtype)
        valid = valid.view(b, steps, 1, 1, 1)
        inp = torch.cat((x * valid, valid.expand(b, steps, 1, h, w)), 2)
        return inp.reshape(b, steps * (N_CODE_CHANNELS + 1), h, w)

    def trunk(self, inp):
        e0 = self.e0(inp)
        e1 = self.e1(e0)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        y = self.d2(torch.cat((up2(e3), e2), 1))
        y = self.d1(torch.cat((up2(y), e1), 1))
        y = self.d0(torch.cat((up2(y), e0), 1))
        return y

    def motion(self, feat):
        return self.head(feat)

    def query(self, x, seen):
        return self.motion(self.trunk(self.masked_input(x, seen)))

    def train_forward(self, x, k, gen):
        """Query k random steps per clip for training, all on the same codes. Returns the raw outputs,
        the 0-based query steps and which clip each output belongs to."""
        b, steps = x.shape[:2]
        t0 = torch.randint(0, steps, (b * k,), device=x.device, generator=gen)
        sample = torch.arange(b, device=x.device).repeat_interleave(k)
        raw = self.query(x[sample], t0 + 1)
        return raw, t0, sample

    def predict_steps(self, x, steps0, chunk):
        """Raw outputs at the given 0-based steps, `chunk` steps per forward pass, (B, S, 3, H, W)."""
        b = x.shape[0]
        outs = []
        for i in range(0, len(steps0), chunk):
            part = steps0[i:i + chunk]
            n = len(part)
            seen = torch.tensor(part, device=x.device).repeat_interleave(b) + 1
            xs = x.repeat(n, 1, 1, 1, 1)
            raw = self.query(xs, seen)
            raw = raw.view(n, b, *raw.shape[1:]).transpose(0, 1)
            outs.append(raw)
        return torch.cat(outs, 1)


def phase_pool(feat, tile):
    """Average the pixels at each tile position; these pixels all get the same codes."""
    b, c, h, w = feat.shape
    blocks = feat.reshape(b, c, h // tile, tile, w // tile, tile)
    return blocks.mean((2, 4))


def policy_observation(feat, seen, tile=config.TILE):
    """The PPO observation: the features averaged per tile position, the features averaged over the
    whole frame, and seen / 65."""
    feat = feat.detach().float()
    b, c = feat.shape[:2]
    phase = phase_pool(feat, tile)
    glob = feat.mean((2, 3)).view(b, c, 1, 1).expand(b, c, tile, tile)
    plane = (seen.float() / T).view(b, 1, 1, 1).expand(b, 1, tile, tile)
    return torch.cat((phase, glob, plane), 1)


def load_network(path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model = MotionNet().to(device)
    model.load_state_dict(state["network"])
    model.eval()
    return model


def n_params(module):
    total = 0
    for p in module.parameters():
        total += p.numel()
    return total