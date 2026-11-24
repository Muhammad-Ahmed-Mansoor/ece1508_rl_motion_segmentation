import numpy as np
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from cep_sim import SensorConfig

# Placeholder noise levels for the robustness experiments (electrons)
NOISY_SENSOR = SensorConfig(shot_noise=True, read_noise_std=20.0, offset_std=10.0)


class CEPFeatureExtractor(BaseFeaturesExtractor):
    """Small CNN that turns the (8, H, W) observation into a feature vector."""

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 8)),
            nn.Flatten(),
        )
        self.linear = nn.Sequential(nn.Linear(64 * 4 * 8, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs))


class BitRateFlowModel:
    """Placeholder flow model until the real one is ready.

    Predicts u = scale * (fraction of 1-bits so far) and v = 0. It has no
    learning; it only gives the agent a reward that depends on its codes,
    so the training pipeline can be tested end to end.
    """

    def __init__(self, scale=1.0):
        self.scale = scale

    def reset(self):
        self.count = None
        self.ones = None

    def update(self, bits, exposure, reset, vref):
        if self.ones is None:
            self.ones = torch.zeros_like(bits)
            self.count = 0
        self.ones = self.ones + bits
        self.count += 1
        u = self.scale * self.ones / self.count
        return torch.cat([u, torch.zeros_like(u)], dim=1)


class ToyDataset:
    """Synthetic clips for testing the pipeline: the left half of the image
    moves right at 1 px per frame, the right half is still."""

    def __init__(self, n=8, T=16, H=32, W=64, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.items = []
        for _ in range(n):
            frames = torch.rand(T, 1, H, W, generator=gen) * 0.5 + 0.25
            flow = torch.zeros(2, H, W)
            flow[0, :, : W // 2] = 1.0
            self.items.append({"frames": frames, "flow_uv": flow})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def run_policy(env, act, episodes=5, seed=0):
    """Run act(obs) -> action for a few episodes.

    Returns the mean episode return and the mean EPE at every step.
    """
    returns, epes = [], []
    for k in range(episodes):
        obs, _ = env.reset(seed=seed + k)
        total, per_step, done = 0.0, [], False
        while not done:
            obs, reward, done, _, info = env.step(act(obs))
            total += reward
            per_step.append(info.get("epe", np.nan))
        returns.append(total)
        epes.append(per_step)
    return float(np.mean(returns)), np.mean(epes, axis=0)



class Baseline:
    """Hand-designed code schedule, used as act(obs) in run_policy.

    Exposure is always on and reset always off; only Vref changes:
      "fixed":  the same Vref everywhere, every step
      "cyclic": Vref steps through `levels` one step at a time, then repeats
      "random": every tile gets a random Vref every step
    """

    def __init__(self, env, kind, vref=0.5, levels=(0.1, 0.3, 0.5, 0.7, 0.9), seed=0):
        if kind not in ("fixed", "cyclic", "random"):
            raise ValueError("kind must be 'fixed', 'cyclic' or 'random'")
        self.kind, self.vref, self.levels = kind, vref, levels
        self.T = env.T
        self.control = env.control
        self.grid = env.action_space.shape[1:]
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        if self.kind == "fixed":
            vref = np.full(self.grid, self.vref)
        elif self.kind == "cyclic":
            t = int(round(obs[5, 0, 0] * self.T))
            vref = np.full(self.grid, self.levels[t % len(self.levels)])
        else:
            vref = self.rng.random(self.grid)
        codes = {"exposure": np.ones(self.grid), "reset": np.zeros(self.grid), "vref": vref}
        return np.stack([codes[name] for name in self.control]).astype(np.float32)


def load_dataset(toy=False, split="train", resolution="128x64", num_frames=None):
    """ToyDataset for quick checks, otherwise I2Dataset."""
    if toy:
        return ToyDataset(n=8, T=num_frames or 16)
    from dataset_prep.i2_dataset import I2Dataset
    return I2Dataset(split=split, resolution=resolution)
