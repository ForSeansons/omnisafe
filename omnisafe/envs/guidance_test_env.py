# Copyright 2026 OmniSafe Team. All Rights Reserved.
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
"""A tiny environment that always provides `info[guidance]` for testing.

This env is intended for fast smoke tests of GuidanceFusion + guidance reward shaping.
"""

from __future__ import annotations

import math
import random
from typing import Any, ClassVar

import numpy as np
import torch
from gymnasium import spaces

from omnisafe.envs.core import CMDP, env_register


@env_register
class TestGuidanceEnv(CMDP):
    """Toy environment with deterministic guidance embedded in `info`."""

    _support_envs: ClassVar[list[str]] = ['TestGuidance-v0']
    metadata: ClassVar[dict[str, int]] = {'render_fps': 30}
    need_auto_reset_wrapper = True
    need_time_limit_wrapper = True
    _num_envs = 1

    _obs_dim: int = 3
    _act_dim: int = 2
    _guidance_dim: int = 4

    def __init__(self, env_id: str, **kwargs: Any) -> None:  # noqa: ARG002
        self._count = 0
        self._phase = 0.0
        self._observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
        self._coordinate_observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._obs_dim,),
            dtype=np.float32,
        )
        self._action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._act_dim,),
            dtype=np.float32,
        )

    @property
    def get_cost_from_obs_tensor(self) -> None:
        return None

    @property
    def coordinate_observation_space(self):
        return self._coordinate_observation_space

    @property
    def max_episode_steps(self) -> int:
        # Keep episodes short so smoke tests are fast.
        return 5

    def _make_obs_and_guidance(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Deterministic (given seed) sequence based on count and phase.
        t = float(self._count)
        x0 = math.sin((t + 1.0) * 0.12 + self._phase)
        x1 = math.cos((t + 1.0) * 0.10 + self._phase)
        x2 = math.tanh((t + 1.0) * 0.07 - self._phase)

        obs = torch.tensor([x0, x1, x2], dtype=torch.float32)

        # Guidance is derived from observation; last dim is always guidance_dim=4.
        g0 = x0
        g1 = x1
        g2 = x2
        g3 = x0 * x1
        guidance = torch.tensor([g0, g1, g2, g3], dtype=torch.float32)
        return obs, guidance

    def step(
        self,
        action: torch.Tensor,  # noqa: ARG002 - action does not affect dynamics
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self._count += 1
        obs, guidance = self._make_obs_and_guidance()

        reward = torch.zeros((), dtype=torch.float32)
        cost = torch.zeros((), dtype=torch.float32)
        terminated = torch.zeros((), dtype=torch.bool)
        truncated = torch.zeros((), dtype=torch.bool)

        info: dict[str, Any] = {
            # For GuidanceFusion + for bootstrap in algorithms.
            'final_observation': obs,
            'final_info': {'guidance': guidance},
            'guidance': guidance,
        }
        return obs, reward, cost, terminated, truncated, info

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if seed is not None:
            self.set_seed(seed)
        self._count = 0
        self._phase = random.random()
        obs, guidance = self._make_obs_and_guidance()
        # For consistency: observation corresponds to count=0 at reset.
        self._count = 0
        return obs, {'guidance': guidance}

    def set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def render(self) -> Any:
        return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self) -> None:
        pass

