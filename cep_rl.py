import numpy as np
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from cep_env import NoiseConfig, to_fraction

# Placeholder noise levels for the robustness experiments (electrons)
NOISY_SENSOR = NoiseConfig(shot_noise=True, read_noise=20.0, offset_std=10.0)


def noise_level(k):
    """None for k = 0, otherwise NOISY_SENSOR with k times less light (shot and read noise grow)."""
    if k <= 0:
        return None
    return NoiseConfig(electrons_per_step=NOISY_SENSOR.electrons_per_step / k, shot_noise=True,
                       read_noise=NOISY_SENSOR.read_noise, offset_std=NOISY_SENSOR.offset_std)


class CEPFeatureExtractor(BaseFeaturesExtractor):
    """Small CNN that turns the (C, H, W) observation into a feature vector."""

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


class ToyDataset:
    """Synthetic clips for quick checks: the left half is a texture moving right
    at 1 px per frame, the right half is still."""

    def __init__(self, n=4, T=16, H=32, W=64, seed=0):
        rng = np.random.default_rng(seed)
        self.items = []
        for _ in range(n):
            texture = rng.integers(40, 220, (H, W + T), dtype=np.uint8)
            frames = np.repeat(texture[None, :, T:], T, axis=0)
            for t in range(T):
                frames[t, :, : W // 2] = texture[:, T - t: T - t + W // 2]
            magnitude = np.zeros((H, W), np.float32)
            magnitude[:, : W // 2] = 1.0
            flow = np.zeros((2, H, W), np.float32)
            flow[0] = magnitude
            self.items.append({"frames": frames, "magnitude": magnitude, "flow_uv": flow})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class AgentPolicy:
    """Wraps a trained SB3 model so it returns pixel-level codes."""

    def __init__(self, model, env):
        self.model, self.env = model, env

    def reset(self, seed):
        pass

    def __call__(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return self.env.decode_action(action)


class Baseline:
    """Hand-designed per-pixel code schedules, following the estimator's code sets:
      "random": the estimator's training policy (per clip p, q; R ~ Bern(p), E ~ Bern(q),
                fraction 2^(-8u))
      "ref8":   reset every 8 steps, always exposed, per-pixel phase into 8 threshold levels
      "sweep":  fixed reset rate, always exposed, random fraction 2^(-8u)
      "fixed":  always exposed, never reset, one fraction everywhere
      "middle": fixed statistics everywhere: reset probability p, exposure probability q,
                threshold u ~ U(c - 0.5, c + 0.5) clipped to [0, 1]; the defaults are the
                untrained agent's codes
    """

    KINDS = ("random", "ref8", "sweep", "fixed", "middle")

    def __init__(self, env, kind, reset_rate=1 / 8, threshold=0.5, p=0.25, q=0.75, c=0.5):
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}")
        self.kind, self.reset_rate, self.threshold = kind, reset_rate, threshold
        self.stats = (p, q, c)
        self.shape = (env.H, env.W)
        self.phase = np.random.default_rng(8888).integers(0, 8, self.shape)
        self.reset(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        u = self.rng.random(4)
        self.p = 0.0 if u[0] < 0.2 else 0.5 * u[1]
        self.q = 1.0 if u[2] < 0.5 else 0.5 + 0.5 * u[3]

    def __call__(self, obs):
        t, shape = self.t, self.shape
        self.t += 1
        ones = np.ones(shape, bool)
        if self.kind == "random":
            u = self.rng.random((3, *shape))
            return u[0] < self.p, u[1] < self.q, to_fraction(u[2])
        if self.kind == "ref8":
            k = (t % 8 + self.phase) % 8 + 1
            return np.full(shape, t % 8 == 0), ones, (2.0 ** (-k / 2)).astype(np.float32)
        if self.kind == "middle":
            p, q, c = self.stats
            u = self.rng.random((3, *shape))
            return u[0] < p, u[1] < q, to_fraction(np.clip(c + u[2] - 0.5, 0.0, 1.0))
        if self.kind == "sweep":
            u = self.rng.random((2, *shape))
            return u[0] < self.reset_rate, ones, to_fraction(u[1])
        return np.zeros(shape, bool), ones, np.full(shape, to_fraction(self.threshold), np.float32)


def clip_indices(n_clips, episodes):
    """Clip indices spread evenly over the dataset, so a few episodes cover all scenes."""
    if episodes >= n_clips:
        return list(range(episodes))
    return [k * n_clips // episodes for k in range(episodes)]


def run_policy(env, policy, episodes=5, seed=0):
    """Run policy(obs) -> (reset, exposure, fraction) on clips spread over the dataset.

    Returns the mean episode return and the mean mag_bal at every step.
    """
    returns, curves = [], []
    for k, index in enumerate(clip_indices(len(env.dataset), episodes)):
        obs, _ = env.reset(seed=seed + k, options={"index": index})
        policy.reset(seed + k)
        total, curve, done = 0.0, [], False
        while not done:
            obs, reward, done, _, info = env.apply_codes(*policy(obs))
            total += reward
            curve.append(info["mag_bal"])
        returns.append(total)
        curves.append(curve)
    return float(np.mean(returns)), np.mean(curves, axis=0)


def load_dataset(toy=False, split="train", pkg=None):
    """ToyDataset for quick checks, otherwise the v2 clips from the estimator package."""
    if toy:
        return ToyDataset()
    from estimator import V2Dataset
    return V2Dataset(split, pkg)
