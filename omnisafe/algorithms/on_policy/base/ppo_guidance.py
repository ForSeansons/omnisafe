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
"""PPO with optional observation guidance channel (GuidanceFusion + reward shaping hooks)."""

from __future__ import annotations

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.base.ppo import PPO


@registry.register
class PPOGuidance(PPO):
    """Proximal Policy Optimization with an explicit **guidance** interface.

    This class is identical to :class:`PPO` in optimization; it exists so experiments and configs
    can target a single entry point for:

    - **Observation tail**: ``env_cfgs.guidance_dim > 0`` enables :class:`GuidanceFusion` (after
      observation normalization); the environment may supply ``info[guidance_key]``, else zeros.
    - **Optional reward term**: ``algo_cfgs.guidance_reward_coef`` and
      ``algo_cfgs.guidance_reward_mode`` (``off`` / ``l2`` / ``residual_energy``); cost is still
      from the environment and unchanged by this term.

    Use ``configs/on-policy/PPOGuidance.yaml`` as the default hyperparameter file.
    """
