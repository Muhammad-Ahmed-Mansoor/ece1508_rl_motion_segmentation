"""The PPO policy: a stable-baselines3 ActorCriticPolicy for the code environment (ppo_env.py).

Network on the observation (B, 57, 16, 16):
  body    two 3x3 convs with circular padding (the tile repeats, so its edges wrap), SiLU
  actor   a 3x3 circular conv -> 12 logits per tile position: reset (2), exposure (2), level (8)
  critic  a 3x3 circular conv and SiLU, global average pooling, a linear layer -> one value
The actor's last layer starts with weights 0 and biases (0, 0) for reset, (0, logit(0.75)) for
exposure and 0 for the levels, so the untrained policy issues random codes: P(R) 0.5, P(E) 0.75 and
uniform levels at every position, whatever it observes.

The logits are flattened position-major, 12 per position, which is stable-baselines3's MultiDiscrete order for the
action space [2, 2, 8] x 256. CodeDistribution computes exactly what stable-baselines3's
MultiCategoricalDistribution computes for that space (the joint log-probability and entropy are sums
over the 768 categoricals), with three batched categoricals instead of 768 separate ones, which is
several times faster.
"""

import math

import torch
import torch.nn.functional as F
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

import config

N_LOGITS = sum(config.ACTION_DIMS)          # 12 per position


def circular_conv(c_in, c_out):
    """3x3 conv with circular padding."""
    return nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="circular")


class CodeDistribution(Distribution):
    """Product of categoricals: per position reset (2), exposure (2), level (8). Logits (B, 256 * 12)
    and actions (B, 256 * 3), both position-major."""

    def proba_distribution_net(self, *args, **kwargs):
        """Not used: the actor is built by CodePolicy."""
        raise NotImplementedError("the actor is built by CodePolicy")

    def proba_distribution(self, action_logits):
        """Set the distribution from the logits; returns itself (stable-baselines3 convention)."""
        b = action_logits.shape[0]
        logits = action_logits.view(b, -1, N_LOGITS)                    # (B, 256, 12)
        d_r, d_e, _ = config.ACTION_DIMS
        self.log_probs = (F.log_softmax(logits[..., :d_r], -1),
                          F.log_softmax(logits[..., d_r:d_r + d_e], -1),
                          F.log_softmax(logits[..., d_r + d_e:], -1))
        return self

    def log_prob(self, actions):
        """Joint log-probability of the actions (B, 768): the sum over the 768 categoricals."""
        b = actions.shape[0]
        a = actions.long().view(b, -1, len(config.ACTION_DIMS))          # (B, 256, 3)
        total = torch.zeros(b, device=actions.device)
        for k, lp in enumerate(self.log_probs):
            total = total + lp.gather(-1, a[..., k:k + 1]).squeeze(-1).sum(1)
        return total

    def entropy(self):
        """Joint entropy (B,): the sum over the 768 categoricals."""
        total = 0.0
        for lp in self.log_probs:
            total = total - (lp.exp() * lp).sum(-1).sum(1)
        return total

    def sample(self, generator=None):
        """Random actions (B, 768); an optional torch.Generator makes the draw reproducible."""
        parts = []
        for lp in self.log_probs:
            b, n, k = lp.shape
            draw = torch.multinomial(lp.exp().view(b * n, k), 1, generator=generator)
            parts.append(draw.view(b, n))
        return torch.stack(parts, -1).view(parts[0].shape[0], -1)

    def mode(self):
        """The most likely action of every categorical. Required by stable-baselines3's Distribution
        interface (deterministic=True); training and evaluation here always sample."""
        parts = []
        for lp in self.log_probs:
            parts.append(lp.argmax(-1))
        return torch.stack(parts, -1).view(parts[0].shape[0], -1)

    def actions_from_params(self, action_logits, deterministic=False):
        """stable-baselines3 interface: actions straight from logits."""
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        """stable-baselines3 interface: actions and their log-probabilities straight from logits."""
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


class CodePolicy(ActorCriticPolicy):
    """Actor and critic on a shared body of circular convolutions."""

    def __init__(self, observation_space, action_space, lr_schedule, hidden=64, critic_hidden=32, **kwargs):
        """hidden: channels of the body; critic_hidden: channels of the critic's conv."""
        self.hidden = hidden
        self.critic_hidden = critic_hidden
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
        """Called by stable-baselines3's constructor: the layers, the distribution and the optimizer."""
        c_in = self.observation_space.shape[0]
        self.body = nn.Sequential(circular_conv(c_in, self.hidden), nn.SiLU(),
                                  circular_conv(self.hidden, self.hidden), nn.SiLU())
        self.actor = circular_conv(self.hidden, N_LOGITS)
        self.critic = nn.Sequential(circular_conv(self.hidden, self.critic_hidden), nn.SiLU())
        self.value_out = nn.Linear(self.critic_hidden, 1)
        self.init_actor()
        self.action_dist = CodeDistribution()
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    @torch.no_grad()
    def init_actor(self):
        """Weights 0; biases logit(0.5) = 0 for reset, logit(0.75) for exposure, 0 for the levels."""
        self.actor.weight.zero_()
        bias = torch.zeros(N_LOGITS)
        bias[1] = math.log(config.POLICY_RESET_PROB / (1.0 - config.POLICY_RESET_PROB))
        bias[3] = math.log(config.POLICY_EXPOSURE_PROB / (1.0 - config.POLICY_EXPOSURE_PROB))
        self.actor.bias.copy_(bias)

    def action_logits(self, obs):
        """obs (B, 57, 16, 16) -> logits (B, 256 * 12), position-major (row-major over the tile)."""
        h = self.body(obs.float())
        logits = self.actor(h)                                            # (B, 12, 16, 16)
        return logits.permute(0, 2, 3, 1).reshape(obs.shape[0], -1)

    def values_and_logits(self, obs):
        """Values (B, 1) and logits (B, 256 * 12) in one pass through the body."""
        h = self.body(obs.float())
        logits = self.actor(h).permute(0, 2, 3, 1).reshape(obs.shape[0], -1)
        pooled = self.critic(h).mean((2, 3))                              # (B, critic_hidden)
        return self.value_out(pooled), logits

    def forward(self, obs, deterministic=False):
        """stable-baselines3 rollout step: actions, values and log-probabilities."""
        values, logits = self.values_and_logits(obs)
        dist = self.action_dist.proba_distribution(logits)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        """stable-baselines3 PPO update: values, log-probabilities and entropy of the stored actions."""
        values, logits = self.values_and_logits(obs)
        dist = self.action_dist.proba_distribution(logits)
        return values, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        """A fresh CodeDistribution for the observations."""
        return CodeDistribution().proba_distribution(self.action_logits(obs))

    def predict_values(self, obs):
        """stable-baselines3 bootstrap values (B, 1)."""
        values, _ = self.values_and_logits(obs)
        return values

    def _predict(self, observation, deterministic=False):
        """stable-baselines3 predict(): actions for observations."""
        return self.get_distribution(observation).get_actions(deterministic=deterministic)
