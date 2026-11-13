import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

from cep_sim import SensorConfig, chip_offset, sensor_step

CODES = ("exposure", "reset", "vref")


def iou(pred, target):
    """Intersection over union of two boolean masks (1.0 if both are empty)."""
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    union = np.logical_or(pred, target).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, target).sum() / union)


class CEPEnv(gym.Env):
    """Gymnasium environment around the CEP sensor simulator.

    One episode = one sensor frame of T subexposures.
    Each step the agent picks the codes for the next subexposure, the sensor
    integrates one video frame, and the agent sees the new 1-bit image.

    clips:   list of (video (T, H, W) in [0, 1], mask (H, W) bool)
    tile:    agent controls tile x tile blocks of pixels (1 = every pixel)
    control: which codes the agent picks; the rest use fixed defaults
             (exposure = 1, reset = 0, vref = default_vref)

    Action: Box in [0, 1], shape (len(control), H // tile, W // tile).
            exposure and reset are 1 where the action is > 0.5;
            vref is used as is (normalized threshold).

    Observation: Box in [0, 1], shape (7, H, W):
            0 latest bits, 1 mean of bits so far, 2 last exposure, 3 last reset, 4 last vref, 5 progress t / T,
            6 segmenter's predicted motion mask (0 if there is no segmenter)

    segmenter:  optional motion segmentation model (e.g. the frozen ConvGRU).
                It needs a reset() method, called at the start of each frame, and an
                update(bits, exposure, reset, vref) method that returns the motion
                probability map (H, W). If no segmenter is given, the reward is 0.

    reward_mode:  "terminal" gives the final IoU at the last step only. 
                  "delta" gives the IoU change at every step, which adds up to the same final IoU.
    """

    def __init__(self, clips, cfg=None, tile=8, control=CODES, default_vref=0.5,
                 segmenter=None, reward_mode="terminal"):
        super().__init__()
        if not clips:
            raise ValueError("need at least one clip")
        bad = set(control) - set(CODES)

        if bad or not control:
            raise ValueError(f"control must be a non-empty subset of {CODES}")
        if reward_mode not in ("terminal", "delta"):
            raise ValueError('reward_mode must be "terminal" or "delta"')

        self.clips = clips
        self.cfg = cfg or SensorConfig()
        self.tile = tile
        self.control = tuple(c for c in CODES if c in control)
        self.default_vref = default_vref
        self.segmenter = segmenter
        self.reward_mode = reward_mode

        self.T, self.H, self.W = np.asarray(clips[0][0]).shape

        if self.H % tile or self.W % tile:
            raise ValueError(f"tile {tile} must divide the image size {self.H}x{self.W}")
        self.grid = (self.H // tile, self.W // tile)

        self.action_space = spaces.Box(0.0, 1.0, (len(self.control), *self.grid), np.float32)
        self.observation_space = spaces.Box(0.0, 1.0, (7, self.H, self.W), np.float32)

    def decode_action(self, action):
        """Action -> pixel-level (exposure, reset, vref), each (H, W)."""
        codes = {"exposure": np.ones((self.H, self.W)),
                 "reset": np.zeros((self.H, self.W)),
                 "vref": np.full((self.H, self.W), self.default_vref)}
        
        action = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)

        for i, name in enumerate(self.control):
            values = np.kron(action[i], np.ones((self.tile, self.tile)))
            codes[name] = values if name == "vref" else (values > 0.5).astype(float)
        return codes["exposure"], codes["reset"], codes["vref"]

    def _obs(self):
        obs = np.zeros(self.observation_space.shape, np.float32)

        if self.t > 0:
            obs[0] = self.bits[self.t - 1]
            obs[1] = self.bits[:self.t].mean(axis=0)
            obs[2], obs[3], obs[4] = self.last_codes
        obs[5] = self.t / self.T
        obs[6] = self.pred
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        video, mask = self.clips[self.np_random.integers(len(self.clips))]
        self.video = np.asarray(video, dtype=float)
        self.mask = np.asarray(mask, dtype=bool)
        self.t = 0
        self.charge = torch.zeros((1, 1, self.H, self.W))
        self.offset = chip_offset(self.cfg, self.H, self.W)
        self.generator = torch.Generator().manual_seed(int(self.np_random.integers(2**31)))
        self.bits = np.zeros((self.T, self.H, self.W), dtype=np.uint8)
        self.last_codes = None
        self.pred = np.zeros((self.H, self.W))
        self.last_iou = 0.0
        if self.segmenter is not None:
            self.segmenter.reset()
        return self._obs(), {}

    def step(self, action):
        exposure, reset, vref = self.decode_action(action)
        as_batch = lambda x: torch.as_tensor(x, dtype=torch.float32)[None, None]
        self.charge, bit = sensor_step(self.charge, as_batch(self.video[self.t]),
                                       as_batch(exposure), as_batch(reset), as_batch(vref),
                                       self.cfg, self.offset, self.generator)
        bit = bit[0, 0].numpy().astype(np.uint8)
        self.bits[self.t] = bit
        self.last_codes = (exposure, reset, vref)
        self.t += 1

        terminated = self.t >= self.T
        reward = 0.0
        info = {}
        if self.segmenter is not None:
            self.pred = np.clip(self.segmenter.update(bit, exposure, reset, vref), 0.0, 1.0)
            score = iou(self.pred > 0.5, self.mask)
            if self.reward_mode == "delta":
                reward = score - self.last_iou
            elif terminated:
                reward = score
            self.last_iou = score
            info["iou"] = score
        return self._obs(), reward, terminated, False, info
