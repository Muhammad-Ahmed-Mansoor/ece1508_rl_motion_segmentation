import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

from cep_sim import SensorConfig, chip_offset, sensor_step

CODES = ("exposure", "reset", "vref")
REWARD_MODES = ("anytime", "terminal", "delta")


def epe(pred, target):
    """Mean endpoint error between two (2, H, W) flow fields."""
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    return float(np.sqrt(((pred - target) ** 2).sum(axis=0)).mean())


class CEPEnv(gym.Env):
    """CEP sensor environment. One episode = one clip, one step per frame.

    dataset:    items with "frames" (T, 1, H, W) and "flow_uv" (2, H, W), e.g. I2Dataset
    tile:       agent controls tile x tile pixel blocks
    control:    codes the agent picks; others use exposure=1, reset=0, vref=default_vref
    flow_model: reset() per clip; update(bits, exposure, reset, vref) takes (1, 1, H, W)
                tensors and returns flow (1, 2, H, W). Without it the reward is 0.
    reward_mode: "anytime" = -EPE every step, "terminal" = -EPE at the end,
                 "delta" = drop in EPE every step

    Action: (len(control), H // tile, W // tile) in [0, 1]; exposure/reset are on if > 0.5.
    Observation (8, H, W): latest bits, mean bits, last exposure, reset, vref,
                 progress t/T, predicted flow u, v (clipped to +-flow_limit).
    """

    def __init__(self, dataset, cfg=None, tile=8, control=CODES, default_vref=0.5,
                 flow_model=None, reward_mode="anytime", num_frames=None, device="cpu",
                 flow_limit=10.0):
        super().__init__()
        if len(dataset) == 0:
            raise ValueError("dataset is empty")
        bad = set(control) - set(CODES)
        if bad or not control:
            raise ValueError(f"control must be a non-empty subset of {CODES}")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")

        self.dataset = dataset
        self.num_frames = num_frames
        self.cfg = cfg or SensorConfig()
        self.tile = tile
        self.control = tuple(c for c in CODES if c in control)
        self.default_vref = default_vref
        self.flow_model = flow_model
        self.reward_mode = reward_mode
        self.device = torch.device(device)
        self.flow_limit = flow_limit

        T, _, self.H, self.W = dataset[0]["frames"].shape
        self.T = T if num_frames is None else min(T, num_frames)

        if self.H % tile or self.W % tile:
            raise ValueError(f"tile {tile} must divide the image size {self.H}x{self.W}")
        self.grid = (self.H // tile, self.W // tile)

        self.action_space = spaces.Box(0.0, 1.0, (len(self.control), *self.grid), np.float32)
        low = np.zeros((8, self.H, self.W), np.float32)
        high = np.ones((8, self.H, self.W), np.float32)
        low[6:], high[6:] = -flow_limit, flow_limit
        self.observation_space = spaces.Box(low, high, dtype=np.float32)

    def decode_action(self, action):
        """Action -> pixel-level (exposure, reset, vref), each (H, W)."""
        codes = {"exposure": np.ones((self.H, self.W)),
                 "reset": np.zeros((self.H, self.W)),
                 "vref": np.full((self.H, self.W), self.default_vref)}

        action = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)

        for i, name in enumerate(self.control):
            # expand each tile value to its tile x tile pixels
            values = np.kron(action[i], np.ones((self.tile, self.tile)))
            codes[name] = values if name == "vref" else (values > 0.5).astype(float)
        return codes["exposure"], codes["reset"], codes["vref"]

    def _to_device(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)[None, None]

    def _obs(self):
        obs = np.zeros(self.observation_space.shape, np.float32)

        if self.t > 0:
            obs[0] = self.bits[self.t - 1]
            obs[1] = self.bits[:self.t].mean(axis=0)
            obs[2], obs[3], obs[4] = self.last_codes
        obs[5] = self.t / self.T
        obs[6:] = np.clip(self.pred, -self.flow_limit, self.flow_limit)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        item = self.dataset[int(self.np_random.integers(len(self.dataset)))]
        frames = torch.as_tensor(item["frames"], dtype=torch.float32)[:self.T]
        self.frames = frames.to(self.device)
        flow = torch.as_tensor(item["flow_uv"], dtype=torch.float32)
        self.target = flow.reshape(2, self.H, self.W).cpu().numpy()

        self.t = 0
        self.charge = torch.zeros((1, 1, self.H, self.W), device=self.device)
        self.offset = chip_offset(self.cfg, self.H, self.W, self.device)
        self.generator = torch.Generator(device=self.device).manual_seed(
            int(self.np_random.integers(2**31)))
        self.bits = np.zeros((self.T, self.H, self.W), dtype=np.uint8)
        self.last_codes = None
        self.pred = np.zeros((2, self.H, self.W), np.float32)
        self.zero_epe = epe(self.pred, self.target)   # error of predicting no motion
        self.last_epe = self.zero_epe
        if self.flow_model is not None:
            self.flow_model.reset()
        return self._obs(), {"zero_epe": self.zero_epe}

    def step(self, action):
        exposure, reset, vref = self.decode_action(action)
        e, r, v = self._to_device(exposure), self._to_device(reset), self._to_device(vref)
        frame = self.frames[self.t][None]
        self.charge, bit = sensor_step(self.charge, frame, e, r, v,
                                       self.cfg, self.offset, self.generator)
        self.bits[self.t] = bit[0, 0].cpu().numpy().astype(np.uint8)
        self.last_codes = (exposure, reset, vref)
        self.t += 1

        terminated = self.t >= self.T
        reward = 0.0
        info = {}
        if self.flow_model is not None:
            with torch.no_grad():
                pred = self.flow_model.update(bit, e, r, v)
            self.pred = torch.as_tensor(pred).reshape(2, self.H, self.W).cpu().numpy()
            error = epe(self.pred, self.target)
            if self.reward_mode == "anytime":
                reward = -error
            elif self.reward_mode == "delta":
                reward = self.last_epe - error
            elif terminated:
                reward = -error
            self.last_epe = error
            info["epe"] = error
            info["zero_epe"] = self.zero_epe
        return self._obs(), float(reward), terminated, False, info