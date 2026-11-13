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

    One episode = one sensor frame: one clip from the dataset, one step per
    video frame. Each step the agent picks the codes for the next subexposure,
    the sensor integrates one video frame, and the agent sees the new 1-bit image.

    dataset:          I2Dataset from dataset_prep/i2_dataset.py:
                      dataset[i]["frames"]           (T, 1, H, W) in [0, 1]
                      dataset[i]["motion_magnitude"] (1, H, W), px per frame

    motion_threshold: a pixel counts as moving if motion_magnitude is above this
    num_frames:       use only the first num_frames frames of each clip (None = all)
    tile:    agent controls tile x tile blocks of pixels (1 = every pixel)
    control: which codes the agent picks; the rest use fixed defaults
             (exposure = 1, reset = 0, vref = default_vref)
    device:  where the simulator and segmenter run ("cpu" or "cuda")

    Action: Box in [0, 1], shape (len(control), H // tile, W // tile).
            exposure and reset are 1 where the action is > 0.5;
            vref is used as is (normalized threshold).

    Observation: Box in [0, 1], shape (7, H, W):
            0 latest bits, 1 mean of bits so far, 2 last exposure,
            3 last reset, 4 last vref, 5 progress t / T,
            6 segmenter's predicted motion mask (0 if there is no segmenter)

    segmenter:  optional motion segmentation model.
                It needs a reset() method, called at the start of each frame, and an
                update(bits, exposure, reset, vref) method. All four inputs are torch
                tensors of shape (1, 1, H, W) on `device`; it returns the motion
                probability, shape (1, 1, H, W). If no segmenter is given, the reward is 0.

    reward_mode:  "terminal" gives the final IoU at the last step only.
                  "delta" gives the IoU change at every step, which adds up to
                  the same final IoU.
    """

    def __init__(self, dataset, motion_threshold, cfg=None, tile=8, control=CODES,
                 default_vref=0.5, segmenter=None, reward_mode="terminal",
                 num_frames=None, device="cpu"):
        super().__init__()
        if len(dataset) == 0:
            raise ValueError("dataset is empty")
        bad = set(control) - set(CODES)
        if bad or not control:
            raise ValueError(f"control must be a non-empty subset of {CODES}")
        if reward_mode not in ("terminal", "delta"):
            raise ValueError('reward_mode must be "terminal" or "delta"')

        self.dataset = dataset
        self.motion_threshold = motion_threshold
        self.num_frames = num_frames
        self.cfg = cfg or SensorConfig()
        self.tile = tile
        self.control = tuple(c for c in CODES if c in control)
        self.default_vref = default_vref
        self.segmenter = segmenter
        self.reward_mode = reward_mode
        self.device = torch.device(device)

        T, _, self.H, self.W = dataset[0]["frames"].shape
        self.T = T if num_frames is None else min(T, num_frames)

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

    def _to_device(self, x):
        """(H, W) numpy -> (1, 1, H, W) float tensor on self.device."""
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)[None, None]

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
        item = self.dataset[int(self.np_random.integers(len(self.dataset)))]
        frames = torch.as_tensor(item["frames"], dtype=torch.float32)[:self.T]
        self.frames = frames.to(self.device)
        magnitude = torch.as_tensor(item["motion_magnitude"]).reshape(self.H, self.W)
        self.mask = (magnitude > self.motion_threshold).cpu().numpy()

        self.t = 0
        self.charge = torch.zeros((1, 1, self.H, self.W), device=self.device)
        self.offset = chip_offset(self.cfg, self.H, self.W, self.device)
        self.generator = torch.Generator(device=self.device).manual_seed(
            int(self.np_random.integers(2**31)))
        self.bits = np.zeros((self.T, self.H, self.W), dtype=np.uint8)
        self.last_codes = None
        self.pred = np.zeros((self.H, self.W))
        self.last_iou = 0.0
        if self.segmenter is not None:
            self.segmenter.reset()
        return self._obs(), {}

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
        if self.segmenter is not None:
            with torch.no_grad():
                prob = self.segmenter.update(bit, e, r, v)
            prob = torch.as_tensor(prob).reshape(self.H, self.W).clamp(0.0, 1.0)
            self.pred = prob.cpu().numpy()
            score = iou(self.pred > 0.5, self.mask)
            if self.reward_mode == "delta":
                reward = score - self.last_iou
            elif terminated:
                reward = score
            self.last_iou = score
            info["iou"] = score
        return self._obs(), reward, terminated, False, info
