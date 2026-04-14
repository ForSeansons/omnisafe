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
"""PPO entry point when using EBRM-style reward shaping (see ``PPO-EBM.yaml``)."""

from __future__ import annotations

from omnisafe.algorithms import registry
from omnisafe.algorithms.on_policy.base.ppo import PPO


@registry.register
class PPOEBM(PPO):
    """Proximal Policy Optimization with optional energy-based reward reshaping.

    Behavior matches :class:`PPO`; enable shaping via ``algo_cfgs.use_ebm_reward`` and related
    keys in :file:`omnisafe/configs/on-policy/PPO-EBM.yaml`. The training reward written to the
    on-policy buffer is optionally transformed from ``(observation, environment_reward)`` through a
    small energy head (and optional checkpoint), analogous in role to EBRM-style models built on
    preference-trained reward signals.
    """
