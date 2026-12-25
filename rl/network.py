"""The network: one scorer, used for each of the four tokens.

A plain MLP has to learn "capturing is good" four times, once per token. Here
the same weights score every token, so each lesson counts for all of them, and
the order of the tokens cannot matter.
"""

from __future__ import annotations

import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from .layout import CONTEXT, TOKENS


class TokenNet(nn.Module):
    latent_dim_pi = 4

    def __init__(self, token_size: int = 64, context_size: int = 128, hidden: int = 128, value_hidden: int = 256):
        super().__init__()
        self.register_buffer("token_index", torch.as_tensor(TOKENS))
        self.register_buffer("context_index", torch.as_tensor(CONTEXT))
        self.latent_dim_vf = value_hidden
        self.token = nn.Linear(TOKENS.shape[1], token_size)
        self.context = nn.Linear(len(CONTEXT), context_size)
        self.score1 = nn.Linear(2 * token_size + context_size, hidden)
        self.score2 = nn.Linear(hidden, hidden)
        self.score3 = nn.Linear(hidden, 1)
        # The value has its own layers, so its errors do not disturb the scorer.
        self.value_token = nn.Linear(TOKENS.shape[1], token_size)
        self.value = nn.Sequential(
            nn.Linear(token_size + len(CONTEXT), value_hidden), nn.ReLU(),
            nn.Linear(value_hidden, value_hidden), nn.ReLU(),
        )

    def forward(self, obs):
        return self.forward_actor(obs), self.forward_critic(obs)

    def forward_actor(self, obs):
        tokens = torch.relu(self.token(obs[:, self.token_index]))
        context = torch.relu(self.context(obs[:, self.context_index]))
        shared = torch.cat([tokens.mean(1), context], dim=1).unsqueeze(1).expand(-1, 4, -1)
        x = torch.relu(self.score1(torch.cat([tokens, shared], dim=2)))
        return self.score3(torch.relu(self.score2(x))).squeeze(2)

    def forward_critic(self, obs):
        tokens = torch.relu(self.value_token(obs[:, self.token_index])).mean(1)
        return self.value(torch.cat([tokens, obs[:, self.context_index]], dim=1))


class TokenPolicy(MaskableActorCriticPolicy):
    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = TokenNet().to(self.device)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()  # the scores already are the logits
        nn.init.orthogonal_(self.mlp_extractor.score3.weight, gain=0.01)  # start near even odds
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )
