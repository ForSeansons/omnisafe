# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Energy-style reward head inspired by EBRM (observation + scalar reward -> score).

This maps CMDP observations to the same role as LM embeddings in EBRM: a vector state
summarizing context. The module outputs a scalar used to reshape the training reward
during on-policy rollouts (see :class:`PolicyGradient`).

Training modes (``algo_cfgs.ebm_training_mode``):

- ``none``: random init, frozen — used as a random-feature baseline.
- ``contrastive``: online contrastive loss so that matched ``(obs, reward)`` pairs get
  lower energy than shuffled reward pairs (see ``PolicyGradient._train_ebm_online``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EBMRewardHead(nn.Module):
    """Small MLP: (observation, scalar reward) -> energy-like score.

    Architecture loosely follows the EBRM ``EBM_DNN`` idea: encode the scalar reward,
    concatenate with the observation feature, then predict a single score.
    """

    def __init__(
        self,
        obs_dim: int,
        reward_branch_hidden: tuple[int, ...] = (16, 32, 64),
        trunk_hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self._obs_dim = obs_dim
        r_layers: list[nn.Module] = []
        prev = 1
        for h in reward_branch_hidden:
            r_layers.extend([nn.Linear(prev, h), nn.Tanh()])
            if dropout > 0:
                r_layers.append(nn.Dropout(dropout))
            prev = h
        self.reward_mlp = nn.Sequential(*r_layers)
        r_dim = reward_branch_hidden[-1]
        t_layers: list[nn.Module] = []
        prev = obs_dim + r_dim
        for h in trunk_hidden:
            t_layers.extend([nn.Linear(prev, h), nn.Tanh()])
            if dropout > 0:
                t_layers.append(nn.Dropout(dropout))
            prev = h
        t_layers.append(nn.Linear(prev, 1))
        self.trunk = nn.Sequential(*t_layers)

    def forward(self, obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        """Compute per-environment energy scores.

        Args:
            obs: Shape ``(batch, obs_dim)`` or any shape ending with ``obs_dim`` (flattened).
            reward: Shape ``(batch,)`` or ``(batch, 1)``.

        Returns:
            Shape ``(batch,)`` scores (before optional tanh in the training blend).
        """
        if obs.dim() > 2:
            obs = obs.reshape(obs.shape[0], -1)
        if reward.dim() == 1:
            r = reward.unsqueeze(-1)
        else:
            r = reward
        r_feat = self.reward_mlp(r)
        x = torch.cat([obs, r_feat], dim=-1)
        return self.trunk(x).squeeze(-1)


class EBMRewardEnsemble(nn.Module):
    """Averages several :class:`EBMRewardHead` outputs (reward-model ensemble view)."""

    def __init__(self, heads: list[EBMRewardHead]) -> None:
        super().__init__()
        self.heads = nn.ModuleList(heads)

    def forward(self, obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        if not self.heads:
            return torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
        stacked = torch.stack([h(obs, reward) for h in self.heads], dim=0)
        return stacked.mean(dim=0)
