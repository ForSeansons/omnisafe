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
"""Shared policy losses for PPO and vanilla policy gradient."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from omnisafe.common.logger import Logger


def policy_gradient_actor_loss(
    actor: Any,
    obs: torch.Tensor,
    act: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    logger: Logger,
) -> torch.Tensor:
    """Unclipped surrogate :math:`-\\mathbb{E}[\\pi/\\pi_{old} A]`."""
    distribution = actor(obs)
    logp_new = actor.log_prob(act)
    std = actor.std
    ratio = torch.exp(logp_new - logp_old)
    loss = -(ratio * adv).mean()
    entropy = distribution.entropy().mean().item()
    logger.store(
        {
            'Train/Entropy': entropy,
            'Train/PolicyRatio': ratio,
            'Train/PolicyStd': std,
            'Loss/Loss_pi': loss.mean().item(),
        },
    )
    return loss


def ppo_clipped_actor_loss(
    actor: Any,
    obs: torch.Tensor,
    act: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float,
    entropy_coef: float,
    logger: Logger,
) -> torch.Tensor:
    """PPO clipped surrogate plus optional entropy bonus."""
    distribution = actor(obs)
    logp_new = actor.log_prob(act)
    std = actor.std
    ratio = torch.exp(logp_new - logp_old)
    ratio_clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    loss = -torch.min(ratio * adv, ratio_clipped * adv).mean()
    loss -= entropy_coef * distribution.entropy().mean()
    entropy = distribution.entropy().mean().item()
    logger.store(
        {
            'Train/Entropy': entropy,
            'Train/PolicyRatio': ratio,
            'Train/PolicyStd': std,
            'Loss/Loss_pi': loss.mean().item(),
        },
    )
    return loss
