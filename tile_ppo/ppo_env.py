"""Choosing codes as a stable-baselines3 VecEnv. 16 training clips run together on the GPU, and one
episode is the 65 steps of one clip. At each step the agent picks a reset, an exposure and a level
for each of the 256 tile positions. The motion network lives in the environment and is co-trained
after every rollout.
"""

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import config
import metrics
import sensor
from augment import augment_batch
from config import T
from dataset import linearize, sample_indices, scene_balanced_weights
from losses import supervised_step
from network import magnitude_px, policy_observation

TILE = config.TILE
N_POS = TILE * TILE
OBS_CHANNELS = 2 * config.BASE_WIDTH + 1


def step_terms(mag_px, true_mag_px):
    """Soft Dice and MSE of one step, before the time weight."""
    dice = metrics.prediction_score(mag_px, true_mag_px)
    diff = mag_px - true_mag_px
    mse = (diff * diff).mean((1, 2))
    return dice, mse


def step_reward(kind, weight, dice, mse):
    """w(t) * Dice for "dice", -w(t) * MSE for "mse"."""
    if kind == "dice":
        return weight * dice
    if kind == "mse":
        return -weight * mse
    raise ValueError(f"unknown reward {kind!r}; expected one of {config.REWARDS}")


def split_actions(actions, b):
    """Turn stable-baselines3 actions, three per tile position, into reset, exposure and level tiles."""
    a = actions.long().view(b, N_POS, len(config.ACTION_DIMS))
    reset = a[:, :, 0].view(b, TILE, TILE).bool()
    expose = a[:, :, 1].view(b, TILE, TILE).bool()
    level = a[:, :, 2].view(b, TILE, TILE)
    return reset, expose, level


class ClosedLoop:
    """The network sees the codes so far, the agent picks the next codes, and the sensor takes a step.
    Used by both training and evaluation."""

    def __init__(self, model, lut, bf16):
        self.model = model
        self.lut = lut
        self.bf16 = bf16

    def reset(self, frames_u8, labels):
        b, steps, h, w = frames_u8.shape
        device = frames_u8.device
        self.batch = b
        self.labels = labels
        self.L = linearize(frames_u8, self.lut)
        self.true_mag = labels[:, 2]
        self.S = torch.zeros(b, h, w, device=device)
        self.n = torch.zeros(b, TILE, TILE, device=device)
        self.history = torch.zeros(b, steps, config.N_CODE_CHANNELS, h, w, device=device)
        self.seen = 0

    @torch.no_grad()
    def observe(self):
        """The policy observation and the predicted magnitude after the steps seen so far."""
        seen = torch.full((self.batch,), self.seen, device=self.history.device, dtype=torch.long)
        inp = self.model.masked_input(self.history, seen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            feat = self.model.trunk(inp)
            raw = self.model.motion(feat)
        obs = policy_observation(feat.float(), seen)
        return obs, magnitude_px(raw)

    @torch.no_grad()
    def step(self, reset, expose, level):
        """Run one sensor step with the given tile. Returns the fraction of positions given a level they
        cannot reach; this is only logged, it is not part of the reward."""
        self.n = self.n * (~reset).float() + expose.float()
        unreachable = level > sensor.highest_reachable_level(self.n)
        h, w = self.true_mag.shape[-2:]
        R = sensor.repeat_tile(reset, h, w)
        E = sensor.repeat_tile(expose, h, w)
        threshold = sensor.repeat_tile(sensor.level_threshold(level), h, w)
        x_t, self.S = sensor.sensor_step(self.S, self.L[:, self.seen], R, E, threshold)
        self.history[:, self.seen] = x_t
        self.seen += 1
        return unreachable.float().mean((1, 2))


class CodeEnv(VecEnv):
    def __init__(self, model, net_opt, train, lut, cfg, gen):
        obs_space = spaces.Box(-np.inf, np.inf, (OBS_CHANNELS, TILE, TILE), np.float32)
        act_space = spaces.MultiDiscrete(np.tile(np.array(config.ACTION_DIMS), N_POS))
        super().__init__(cfg.n_envs, obs_space, act_space)
        self.model = model
        self.net_opt = net_opt
        self.train = train
        self.cfg = cfg
        self.gen = gen
        self.device = train.frames.device
        self.weights = scene_balanced_weights(train.group_idx)
        self.loop = ClosedLoop(model, lut, cfg.bf16)
        self.time_weights = metrics.time_weights(self.device)
        self.last_episode = None
        self._actions = None

    def reset(self):
        """Start new episodes on scene-balanced, augmented clips."""
        idx = sample_indices(self.weights, self.num_envs, self.gen)
        frames, labels = augment_batch(self.train.frames[idx], self.train.labels[idx], self.gen, self.cfg.augment)
        self.loop.reset(frames, labels)
        self.t = 0
        self.dice_sum = torch.zeros(self.num_envs, device=self.device)
        self.mse_sum = torch.zeros(self.num_envs, device=self.device)
        self.reward_sum = torch.zeros(self.num_envs, device=self.device)
        self.unreachable_sum = torch.zeros(self.num_envs, device=self.device)
        self.code_sums = torch.zeros(3, device=self.device)
        obs, _ = self.loop.observe()
        return obs.cpu().numpy()

    def current_obs(self):
        """Recompute the current observation after the network has changed."""
        obs, _ = self.loop.observe()
        return obs.cpu().numpy()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        """One sensor step for all clips. Returns observations, rewards, dones and infos."""
        actions = torch.as_tensor(self._actions, device=self.device)
        reset, expose, level = split_actions(actions, self.num_envs)
        unreachable = self.loop.step(reset, expose, level)
        obs, mag = self.loop.observe()
        weight = self.time_weights[self.t]
        dice, mse = step_terms(mag, self.loop.true_mag)
        rew = step_reward(self.cfg.reward, weight, dice, mse)
        self.dice_sum += weight * dice
        self.mse_sum += weight * mse
        self.reward_sum += rew
        self.unreachable_sum += unreachable
        self.code_sums += torch.stack((reset.float().mean(), expose.float().mean(), level.float().mean()))
        self.t += 1
        obs_np = obs.cpu().numpy()
        rewards = rew.float().cpu().numpy()
        done = self.t == T
        dones = np.full(self.num_envs, done)
        infos = [{} for _ in range(self.num_envs)]
        if done:
            returns = self.reward_sum.cpu().numpy()
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs_np[i]
                infos[i]["episode"] = {"r": float(returns[i]), "l": T, "t": 0.0}
            self.last_episode = self.episode_summary(mag)
            obs_np = self.reset()
        return obs_np, rewards, dones, infos

    def episode_summary(self, final_mag):
        """The finished episode: code histories and labels for co-training, plus statistics."""
        rates = self.code_sums / T
        return {"history": self.loop.history, "labels": self.loop.labels,
                "reward_return": self.reward_sum.mean().item(), "dice_return": self.dice_sum.mean().item(),
                "mse_return": self.mse_sum.mean().item(),
                "unreachable_rate": (self.unreachable_sum / T).mean().item(),
                "final_score": metrics.prediction_score(final_mag, self.loop.true_mag).mean().item(),
                "reset_rate": rates[0].item(), "exposure_rate": rates[1].item(), "mean_level": rates[2].item()}

    def close(self):
        """Nothing to close."""

    def get_attr(self, attr_name, indices=None):
        """All clips share one environment object."""
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self, method_name)(*method_args, **method_kwargs)] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def cotrain_step(self):
        """One AdamW step of the network on the last episode's code histories."""
        ep = self.last_episode
        self.model.train()
        loss, grad_norm = supervised_step(self.model, self.net_opt, ep["history"], ep["labels"], self.cfg.k_train,
                                          self.cfg.uv_weight, self.cfg.net_grad_clip, self.cfg.bf16, self.gen)
        self.model.eval()
        return loss.item(), grad_norm.item()