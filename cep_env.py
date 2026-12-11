import copy
from dataclasses import dataclass

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

from estimator import simulator

CODES = ("reset", "exposure", "threshold")
REWARD_MODES = ("anytime", "terminal", "delta")
LOG_OCTAVES = 8.0
MIDDLE = (0.25, 0.75, 0.5)
GAMMA = 2.2


def to_fraction(a):
    """Threshold action in [0, 1] -> fraction 2^(-8a), the scale the estimator was trained on."""
    return 2.0 ** (-LOG_OCTAVES * np.asarray(a, dtype=np.float32))


def to_action(frac):
    return np.clip(-np.log2(np.maximum(frac, 1e-12)) / LOG_OCTAVES, 0.0, 1.0)


def mag_bal(pred, target, tau):
    """Balanced magnitude error: mean of the moving-pixel and static-pixel MAE."""
    err = np.abs(np.asarray(pred, float) - np.asarray(target, float))
    moving = target > tau
    if not moving.any() or moving.all():
        return float(err.mean())
    return float(0.5 * (err[moving].mean() + err[~moving].mean()))


@dataclass
class NoiseConfig:
    """Sensor noise, in electrons. Light at full scale for one step = electrons_per_step."""
    electrons_per_step: float = 500.0
    shot_noise: bool = True
    read_noise: float = 20.0
    offset_std: float = 10.0
    offset_seed: int = 0


class CEPEnv(gym.Env):
    """Coded-exposure sensor environment. One episode = one clip, one step per subexposure.

    dataset:   items with "frames" uint8 (T, H, W) and "magnitude" (H, W)
    estimator: reset() per clip; step(x_t) takes (1, 4, H, W) and returns (u, v, mag) as (3, H, W)
    control:   codes the agent picks; others use reset=0, exposure=1 and the estimator's
               training threshold distribution
    reward_mode: "anytime" = -mag_bal every step, "terminal" = -mag_bal at the end,
                 "delta" = drop in mag_bal every step
    relative:  if True, the reward is the agent's reward minus that of the middle policy
               (p, q, c = 0.25, 0.75, 0.5) run on the same clip with the same random draws
               and its own sensor and estimator state

    Action: (len(control), H // tile, W // tile) in [-1, 1], or (len(control), 1, 1) with
            tile=0 (one setting for the whole frame). Per tile it sets the code
            statistics, and every pixel then draws its own codes, as in the estimator's
            training policy: reset probability in [0, 0.5], exposure probability in [0.5, 1],
            and threshold u ~ U(c - 0.5, c + 0.5) clipped to [0, 1], fraction 2^(-8u).
            An all-zero action gives p = 0.25, q = 0.75, c = 0.5.
    Observation (9, H, W): latest bits, mean bits, last reset, exposure, threshold action,
            progress t/T, predicted magnitude, u, v (clipped).
    """

    def __init__(self, dataset, estimator, tile=16, control=CODES,
                 reward_mode="anytime", relative=False, noise=None, num_frames=None, device="cpu",
                 tau=None, pkg=None, mag_limit=4.0, flow_limit=4.0):
        super().__init__()
        if len(dataset) == 0:
            raise ValueError("dataset is empty")
        bad = set(control) - set(CODES)
        if bad or not control:
            raise ValueError(f"control must be a non-empty subset of {CODES}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")

        self.sim = simulator(pkg)
        self.dataset = dataset
        self.estimator = estimator
        self.tile = tile
        self.control = tuple(c for c in CODES if c in control)
        self.reward_mode = reward_mode
        self.relative = relative
        self.ref_estimator = copy.copy(estimator) if relative else None
        self.noise_choices = list(noise) if isinstance(noise, (list, tuple)) else None
        self.noise = self.noise_choices[0] if self.noise_choices else noise
        self.device = torch.device(device)
        self.tau = tau if tau is not None else getattr(estimator, "tau", 0.10)
        self.mag_limit, self.flow_limit = mag_limit, flow_limit
        self.lut = (torch.arange(256, dtype=torch.float64) / 255).pow(GAMMA).float().to(self.device)

        T, self.H, self.W = dataset[0]["frames"].shape
        self.T = T if num_frames is None else min(T, num_frames)
        if tile == 0:
            self.grid = (1, 1)
        elif self.H % tile or self.W % tile:
            raise ValueError(f"tile {tile} must divide the image size {self.H}x{self.W}")
        else:
            self.grid = (self.H // tile, self.W // tile)

        self.action_space = spaces.Box(-1.0, 1.0, (len(self.control), *self.grid), np.float32)
        low = np.zeros((9, self.H, self.W), np.float32)
        high = np.ones((9, self.H, self.W), np.float32)
        high[6] = mag_limit
        low[7:], high[7:] = -flow_limit, flow_limit
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def _draw(self, p, q, c, u):
        threshold = np.clip(c + u[2] - 0.5, 0.0, 1.0)
        return u[0] < p, u[1] < q, to_fraction(threshold)

    def action_stats(self, action):
        """Action -> per-tile (reset probability, exposure probability, threshold centre)."""
        s = (np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) + 1) / 2
        stats = {"reset": np.zeros(self.grid), "exposure": np.ones(self.grid),
                 "threshold": np.full(self.grid, 0.5)}
        scale = {"reset": (0.0, 0.5), "exposure": (0.5, 0.5), "threshold": (0.0, 1.0)}
        for i, name in enumerate(self.control):
            low, width = scale[name]
            stats[name] = low + width * s[i]
        return tuple(stats[k] for k in CODES)

    def decode_action(self, action, u=None):
        """Action -> per-pixel (reset, exposure, fraction), each (H, W), drawn from the
        per-tile statistics the action sets. u: optional (3, H, W) uniform draws."""
        # expand each tile value to its tile x tile pixels
        block = np.ones((self.H // self.grid[0], self.W // self.grid[1]))
        p, q, c = (np.kron(v, block) for v in self.action_stats(action))
        if u is None:
            u = self.np_random.random((3, self.H, self.W))
        return self._draw(p, q, c, u)

    def _obs(self):
        obs = np.zeros(self.observation_space.shape, np.float32)
        if self.t > 0:
            obs[0] = self.last_bits
            obs[1] = self.bit_sum / self.t
            obs[2], obs[3], obs[4] = self.last_codes
        obs[5] = self.t / self.T
        obs[6] = np.clip(self.pred[2], 0.0, self.mag_limit)
        obs[7:] = np.clip(self.pred[:2], -self.flow_limit, self.flow_limit)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "index" in options:
            index = int(options["index"]) % len(self.dataset)
        else:
            index = int(self.np_random.integers(len(self.dataset)))
        item = self.dataset[index]
        frames = torch.as_tensor(np.asarray(item["frames"][:self.T]), device=self.device)
        self.L = self.lut[frames.long()]
        self.target = np.asarray(item["magnitude"], np.float32)

        if self.noise_choices:
            self.noise = self.noise_choices[int(self.np_random.integers(len(self.noise_choices)))]
        self.t = 0
        self.state = self.sim.sensor_init(1, self.H, self.W, self.device)
        noise_seed = int(self.np_random.integers(2**31))
        self.generator = torch.Generator(device=self.device).manual_seed(noise_seed)
        if self.noise is not None:
            g = torch.Generator().manual_seed(self.noise.offset_seed)
            offset = torch.randn(1, self.H, self.W, generator=g) * self.noise.offset_std
            self.offset = (offset / self.noise.electrons_per_step).to(self.device)
        self.bit_sum = np.zeros((self.H, self.W), np.float32)
        self.last_bits, self.last_codes = None, None
        self.pred = np.zeros((3, self.H, self.W), np.float32)
        self.zero_error = mag_bal(self.pred[2], self.target, self.tau)  # error of predicting no motion
        self.last_error = self.zero_error
        self.estimator.reset()
        if self.relative:
            self.ref_state = self.sim.sensor_init(1, self.H, self.W, self.device)
            self.ref_generator = torch.Generator(device=self.device).manual_seed(noise_seed)
            self.ref_last_error = self.zero_error
            self.ref_estimator.reset()
        return self._obs(), {"zero_mag_bal": self.zero_error, "index": index}

    def _sense(self, codes, state, generator):
        dev = self.device
        R = torch.as_tensor(np.asarray(codes[0], bool), device=dev)[None]
        E = torch.as_tensor(np.asarray(codes[1], bool), device=dev)[None]
        frac = torch.as_tensor(np.asarray(codes[2], np.float32), device=dev)[None]
        L_t = self.L[self.t][None]
        if self.noise is not None and self.noise.shot_noise:
            e = self.noise.electrons_per_step
            L_t = torch.poisson(L_t * e, generator=generator) / e
        x_t, state = self.sim.sensor_step(state, L_t, R, E, frac)
        if self.noise is not None:
            S, n = state
            read = torch.randn(S.shape, generator=generator, device=dev)
            read = read * self.noise.read_noise / self.noise.electrons_per_step
            x_t[:, 0] = (S + self.offset + read >= frac * n).float()
        return x_t, state

    def _reward(self, error, last_error, terminated):
        if self.reward_mode == "anytime":
            return -error
        if self.reward_mode == "delta":
            return last_error - error
        return -error if terminated else 0.0

    def apply_codes(self, reset, exposure, frac):
        """One step with pixel-level codes (H, W): reset/exposure bool, threshold fraction."""
        x_t, self.state = self._sense((reset, exposure, frac), self.state, self.generator)
        self.pred = self.estimator.step(x_t).float().cpu().numpy()

        self.last_bits = x_t[0, 0].cpu().numpy()
        self.bit_sum += self.last_bits
        self.last_codes = (np.asarray(reset, np.float32), np.asarray(exposure, np.float32),
                           to_action(np.asarray(frac, np.float32)))
        self.t += 1

        terminated = self.t >= self.T
        error = mag_bal(self.pred[2], self.target, self.tau)
        reward = self._reward(error, self.last_error, terminated)
        self.last_error = error
        info = {"mag_bal": error, "zero_mag_bal": self.zero_error}
        return self._obs(), float(reward), terminated, False, info

    def step(self, action):
        if not self.relative:
            return self.apply_codes(*self.decode_action(action))
        u = self.np_random.random((3, self.H, self.W))
        x_ref, self.ref_state = self._sense(self._draw(*MIDDLE, u), self.ref_state, self.ref_generator)
        ref_pred = self.ref_estimator.step(x_ref).float().cpu().numpy()
        ref_error = mag_bal(ref_pred[2], self.target, self.tau)
        ref_reward = self._reward(ref_error, self.ref_last_error, self.t + 1 >= self.T)
        self.ref_last_error = ref_error

        obs, reward, terminated, truncated, info = self.apply_codes(*self.decode_action(action, u))
        info["ref_mag_bal"] = ref_error
        return obs, reward - ref_reward, terminated, truncated, info