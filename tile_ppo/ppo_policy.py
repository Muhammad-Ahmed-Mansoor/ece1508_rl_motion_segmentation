"""The PPO policy for the code environment. A small body of circular convs, since the tile wraps
around, feeds an actor with 12 logits per tile position and a critic with one value. At the start
the policy issues random codes, P(R) 0.5 and P(E) 0.75 with uniform levels, whatever it sees.
"""

import math

import torch
import torch.nn.functional as F
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn

import config

N_LOGITS = sum(config.ACTION_DIMS)


def circular_conv(c_in, c_out):
    return nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="circular")


class CodeDistribution(Distribution):
    """Reset, exposure and level per tile position, ordered position by position as stable-baselines3
    expects. It gives exactly what stable-baselines3's MultiCategoricalDistribution gives for this
    action space, but runs three batched categoricals instead of 768 separate ones, which is several
    times faster."""

    def proba_distribution_net(self, *args, **kwargs):
        raise NotImplementedError("the actor is built by CodePolicy")

    def proba_distribution(self, action_logits):
        b = action_logits.shape[0]
        logits = action_logits.view(b, -1, N_LOGITS)
        d_r, d_e, _ = config.ACTION_DIMS
        self.log_probs = (F.log_softmax(logits[..., :d_r], -1),
                          F.log_softmax(logits[..., d_r:d_r + d_e], -1),
                          F.log_softmax(logits[..., d_r + d_e:], -1))
        return self

    def log_prob(self, actions):
        b = actions.shape[0]
        a = actions.long().view(b, -1, len(config.ACTION_DIMS))
        total = torch.zeros(b, device=actions.device)
        for k, lp in enumerate(self.log_probs):
            total = total + lp.gather(-1, a[..., k:k + 1]).squeeze(-1).sum(1)
        return total

    def entropy(self):
        total = 0.0
        for lp in self.log_probs:
            total = total - (lp.exp() * lp).sum(-1).sum(1)
        return total

    def sample(self, generator=None):
        """Random actions; pass a torch.Generator to make the draw reproducible."""
        parts = []
        for lp in self.log_probs:
            b, n, k = lp.shape
            draw = torch.multinomial(lp.exp().view(b * n, k), 1, generator=generator)
            parts.append(draw.view(b, n))
        return torch.stack(parts, -1).view(parts[0].shape[0], -1)

    def mode(self):
        """The most likely actions. stable-baselines3 requires it, but training and evaluation here
        always sample."""
        parts = []
        for lp in self.log_probs:
            parts.append(lp.argmax(-1))
        return torch.stack(parts, -1).view(parts[0].shape[0], -1)

    def actions_from_params(self, action_logits, deterministic=False):
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(self, action_logits):
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)


class CodePolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, hidden=64, critic_hidden=32, **kwargs):
        self.hidden = hidden
        self.critic_hidden = critic_hidden
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule):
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
        """Start the actor at random codes: zero weights, and biases that give P(R) 0.5 and P(E) 0.75."""
        self.actor.weight.zero_()
        bias = torch.zeros(N_LOGITS)
        bias[1] = math.log(config.POLICY_RESET_PROB / (1.0 - config.POLICY_RESET_PROB))
        bias[3] = math.log(config.POLICY_EXPOSURE_PROB / (1.0 - config.POLICY_EXPOSURE_PROB))
        self.actor.bias.copy_(bias)

    def action_logits(self, obs):
        h = self.body(obs.float())
        logits = self.actor(h)
        return logits.permute(0, 2, 3, 1).reshape(obs.shape[0], -1)

    def values_and_logits(self, obs):
        """Values and logits in one pass through the body."""
        h = self.body(obs.float())
        logits = self.actor(h).permute(0, 2, 3, 1).reshape(obs.shape[0], -1)
        pooled = self.critic(h).mean((2, 3))
        return self.value_out(pooled), logits

    def forward(self, obs, deterministic=False):
        values, logits = self.values_and_logits(obs)
        dist = self.action_dist.proba_distribution(logits)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        values, logits = self.values_and_logits(obs)
        dist = self.action_dist.proba_distribution(logits)
        return values, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        return CodeDistribution().proba_distribution(self.action_logits(obs))

    def predict_values(self, obs):
        values, _ = self.values_and_logits(obs)
        return values

    def _predict(self, observation, deterministic=False):
        return self.get_distribution(observation).get_actions(deterministic=deterministic)