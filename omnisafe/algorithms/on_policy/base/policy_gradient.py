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
"""Implementation of the Policy Gradient algorithm."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from gymnasium.spaces import Box, Discrete
from rich.progress import track
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

from omnisafe.adapter import OnPolicyAdapter
from omnisafe.algorithms import registry
from omnisafe.algorithms.base_algo import BaseAlgo
from omnisafe.algorithms.on_policy.base.ppo_policy_loss import policy_gradient_actor_loss
from omnisafe.common.buffer import VectorOnPolicyBuffer
from omnisafe.common.logger import Logger
from omnisafe.models.actor_critic.constraint_actor_critic import ConstraintActorCritic
from omnisafe.models.reward import EBMRewardEnsemble, EBMRewardHead
from omnisafe.utils import distributed

_EBM_TRAINING_NONE = 'none'
_EBM_TRAINING_CONTRASTIVE = 'contrastive'


@registry.register
# pylint: disable-next=too-many-instance-attributes,too-few-public-methods,line-too-long
class PolicyGradient(BaseAlgo):
    """The Policy Gradient algorithm.

    References:
        - Title: Policy Gradient Methods for Reinforcement Learning with Function Approximation
        - Authors: Richard S. Sutton, David McAllester, Satinder Singh, Yishay Mansour.
        - URL: `PG <https://proceedings.neurips.cc/paper/1999/file64d828b85b0bed98e80ade0a5c43b0f-Paper.pdf>`_
    """

    def _init_env(self) -> None:
        """Initialize the environment.

        OmniSafe uses :class:`omnisafe.adapter.OnPolicyAdapter` to adapt the environment to the
        algorithm.

        User can customize the environment by inheriting this method.

        Examples:
            >>> def _init_env(self) -> None:
            ...     self._env = CustomAdapter()

        Raises:
            AssertionError: If the number of steps per epoch is not divisible by the number of
                environments.
        """
        self._env: OnPolicyAdapter = OnPolicyAdapter(
            self._env_id,
            self._cfgs.train_cfgs.vector_env_nums,
            self._seed,
            self._cfgs,
        )
        assert (self._cfgs.algo_cfgs.steps_per_epoch) % (
            distributed.world_size() * self._cfgs.train_cfgs.vector_env_nums
        ) == 0, 'The number of steps per epoch is not divisible by the number of environments.'
        self._steps_per_epoch: int = (
            self._cfgs.algo_cfgs.steps_per_epoch
            // distributed.world_size()
            // self._cfgs.train_cfgs.vector_env_nums
        )

    def _init_model(self) -> None:
        """Initialize the model.

        OmniSafe uses :class:`omnisafe.models.actor_critic.constraint_actor_critic.ConstraintActorCritic`
        as the default model.

        User can customize the model by inheriting this method.

        Examples:
            >>> def _init_model(self) -> None:
            ...     self._actor_critic = CustomActorCritic()
        """
        self._actor_critic: ConstraintActorCritic = ConstraintActorCritic(
            obs_space=self._env.observation_space,
            act_space=self._env.action_space,
            model_cfgs=self._cfgs.model_cfgs,
            epochs=self._cfgs.train_cfgs.epochs,
        ).to(self._device)

        if distributed.world_size() > 1:
            distributed.sync_params(self._actor_critic)

        if self._cfgs.model_cfgs.exploration_noise_anneal:
            self._actor_critic.set_annealing(
                epochs=[0, self._cfgs.train_cfgs.epochs],
                std=self._cfgs.model_cfgs.std_range,
            )

    def _init(self) -> None:
        """The initialization of the algorithm.

        User can define the initialization of the algorithm by inheriting this method.

        Examples:
            >>> def _init(self) -> None:
            ...     super()._init()
            ...     self._buffer = CustomBuffer()
            ...     self._model = CustomModel()
        """
        self._buf: VectorOnPolicyBuffer = VectorOnPolicyBuffer(
            obs_space=self._env.observation_space,
            act_space=self._env.action_space,
            size=self._steps_per_epoch,
            gamma=self._cfgs.algo_cfgs.gamma,
            lam=self._cfgs.algo_cfgs.lam,
            lam_c=self._cfgs.algo_cfgs.lam_c,
            advantage_estimator=self._cfgs.algo_cfgs.adv_estimation_method,
            standardized_adv_r=self._cfgs.algo_cfgs.standardized_rew_adv,
            standardized_adv_c=self._cfgs.algo_cfgs.standardized_cost_adv,
            penalty_coefficient=self._cfgs.algo_cfgs.penalty_coef,
            num_envs=self._cfgs.train_cfgs.vector_env_nums,
            device=self._device,
        )
        self._init_ebm_reward_shaping()
        self._init_ebm_buffer_fields()
        # Used for optional warmup scheduling of EBM reward shaping strength.
        self._train_epoch: int = 0
        self._guidance_dim = 0
        if hasattr(self._cfgs, 'env_cfgs') and self._cfgs.env_cfgs is not None:
            self._guidance_dim = int(self._cfgs.env_cfgs.get('guidance_dim', 0) or 0)
        self._guidance_reward_coef = float(self._cfgs.algo_cfgs.get('guidance_reward_coef', 0.0))
        _grm = self._cfgs.algo_cfgs.get('guidance_reward_mode', 'l2')
        # PyYAML 1.1 parses unquoted ``off`` / ``no`` as bool False
        if isinstance(_grm, bool):
            _grm = 'off' if not _grm else 'l2'
        elif _grm is None:
            _grm = 'l2'
        self._guidance_reward_mode: str = str(_grm).lower()

    def _guidance_reward_bonus(self, obs: torch.Tensor) -> torch.Tensor:
        """Optional reward term from the guidance tail; cost is not modified.

        Modes (``algo_cfgs.guidance_reward_mode``):

        - ``off`` / ``none``: no bonus (even if coef non-zero; use coef=0 normally).
        - ``l2``: ``+ coef * ||g||_2`` (legacy; use only if larger guidance should be rewarded).
        - ``residual_energy``: ``- coef * ||g||_2^2`` — favors small residuals when ``g`` encodes
          error / remaining subgoal (common for hint channels).
        """
        if self._guidance_dim <= 0 or self._guidance_reward_coef == 0.0:
            return torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
        mode = self._guidance_reward_mode
        if mode in ('off', 'none'):
            return torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
        g = obs[..., -self._guidance_dim :]
        coef = self._guidance_reward_coef
        if mode == 'l2':
            return coef * torch.linalg.norm(g, dim=-1)
        if mode in ('residual_energy', 'residual', 'energy'):
            sq = (g * g).sum(dim=-1)
            return -coef * sq
        raise ValueError(
            'Unsupported guidance_reward_mode '
            f'{self._guidance_reward_mode!r}; use off, l2, or residual_energy.',
        )

    def _fused_reward_shaping(self, obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        """Chain EBRM-style EBM shaping (if any) with optional guidance reward bonus."""
        r = self._ebm_shaped_reward(obs, reward)
        if self._guidance_dim > 0 and self._guidance_reward_coef != 0.0:
            r = r + self._guidance_reward_bonus(obs)
        return r

    def _infer_flat_obs_dim(self) -> int:
        obs_space = self._env.observation_space
        if isinstance(obs_space, Box):
            return int(np.prod(obs_space.shape))
        if isinstance(obs_space, Discrete):
            return int(obs_space.n)
        raise TypeError(
            'EBM reward shaping only supports Box or Discrete observation spaces; got '
            f'{type(obs_space).__name__}.',
        )

    def _init_ebm_reward_shaping(self) -> None:
        """Optional EBRM-style energy head applied at rollout (before GAE).

        Weights are initialized under a **temporary** manual seed (``run_seed + ebm_init_seed_offset``)
        so that creating the head does **not** advance the global PyTorch RNG. That keeps the RNG
        state at the end of :meth:`_init` identical to a run without EBM, matching the baseline's
        stochastic training trajectory for the same ``seed`` (only the reward signal differs).

        Ensemble heads use ``ebm_init_seed_offset + i`` for distinct draws.

        When ``ebm_training_mode`` is ``none``, the head stays frozen (random-feature baseline).
        When ``contrastive``, parameters are trainable and updated each epoch (see :meth:`_update`).
        """
        self._ebm_head: nn.Module | None = None
        self._ebm_optimizer: torch.optim.Optimizer | None = None
        self._ebm_training_mode: str = _EBM_TRAINING_NONE
        if not self._cfgs.algo_cfgs.get('use_ebm_reward', False):
            return
        _raw_tm = self._cfgs.algo_cfgs.get('ebm_training_mode', _EBM_TRAINING_NONE)
        if _raw_tm is None:
            _raw_tm = _EBM_TRAINING_NONE
        self._ebm_training_mode = str(_raw_tm).lower()
        obs_dim = self._infer_flat_obs_dim()
        ensemble_n = int(self._cfgs.algo_cfgs.get('ebm_ensemble_size', 1))
        dropout = float(self._cfgs.algo_cfgs.get('ebm_dropout', 0.0))
        offset = int(self._cfgs.algo_cfgs.get('ebm_init_seed_offset', 42_001))
        cpu_state = torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        def _ebm_hidden_tuple(value: object, default: tuple[int, ...]) -> tuple[int, ...]:
            if value is None:
                return default
            if isinstance(value, (list, tuple)):
                return tuple(int(x) for x in value)
            return default

        rb_h = _ebm_hidden_tuple(
            self._cfgs.algo_cfgs.get('ebm_reward_branch_hidden'),
            (16, 32, 64),
        )
        tr_h = _ebm_hidden_tuple(
            self._cfgs.algo_cfgs.get('ebm_trunk_hidden'),
            (256, 128),
        )
        heads: list[EBMRewardHead] = []
        for i in range(max(1, ensemble_n)):
            torch.manual_seed(int(self._seed) + offset + i)
            heads.append(
                EBMRewardHead(
                    obs_dim,
                    reward_branch_hidden=rb_h,
                    trunk_hidden=tr_h,
                    dropout=dropout,
                ),
            )
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
        self._ebm_head = heads[0] if len(heads) == 1 else EBMRewardEnsemble(heads)
        self._ebm_head.to(self._device)
        ckpt = self._cfgs.algo_cfgs.get('ebm_reward_ckpt')
        if ckpt:
            payload = torch.load(ckpt, map_location=self._device)
            state = payload['state_dict'] if isinstance(payload, dict) and 'state_dict' in payload else payload
            self._ebm_head.load_state_dict(state, strict=False)
        train_contrastive = self._ebm_training_mode == _EBM_TRAINING_CONTRASTIVE
        if self._ebm_training_mode not in (_EBM_TRAINING_NONE, _EBM_TRAINING_CONTRASTIVE):
            raise ValueError(
                'Unsupported `ebm_training_mode`: '
                f'{self._ebm_training_mode!r}. '
                f'Use {_EBM_TRAINING_NONE!r} (frozen random head) or '
                f'{_EBM_TRAINING_CONTRASTIVE!r} (online contrastive update).',
            )
        self._ebm_head.eval()
        for param in self._ebm_head.parameters():
            param.requires_grad_(train_contrastive)
        if train_contrastive:
            lr = float(self._cfgs.algo_cfgs.get('ebm_lr', 1e-3))
            self._ebm_optimizer = torch.optim.Adam(self._ebm_head.parameters(), lr=lr)
        if distributed.world_size() > 1:
            distributed.sync_params(self._ebm_head)

    def _init_ebm_buffer_fields(self) -> None:
        """Reserve storage for environment rewards when training the EBM head online."""
        if not self._cfgs.algo_cfgs.get('use_ebm_reward', False):
            return
        if self._cfgs.algo_cfgs.get('ebm_training_mode', _EBM_TRAINING_NONE) != _EBM_TRAINING_CONTRASTIVE:
            return
        for buf in self._buf.buffers:
            buf.add_field('reward_env', (), torch.float32)

    def _obs_for_ebm(self, obs: torch.Tensor) -> torch.Tensor:
        """Flatten / one-hot observations for :class:`EBMRewardHead`."""
        obs_in = obs
        obs_space = self._env.observation_space
        if isinstance(obs_space, Discrete):
            n_cls = int(obs_space.n)
            if obs_in.shape[-1] != n_cls:
                idx = obs_in.long().reshape(-1)
                obs_in = torch.nn.functional.one_hot(idx, num_classes=n_cls).float()
        return obs_in.float()

    def _ebm_shaped_reward(self, obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        if self._ebm_head is None:
            return reward
        obs_in = self._obs_for_ebm(obs)
        coef = float(self._cfgs.algo_cfgs.get('ebm_coef', 0.1))
        scale = float(self._cfgs.algo_cfgs.get('ebm_scale', 1.0))
        mode = self._cfgs.algo_cfgs.get('ebm_mode', 'additive')
        warmup_epochs = int(self._cfgs.algo_cfgs.get('ebm_warmup_epochs', 0) or 0)
        if warmup_epochs > 0:
            # Linearly ramp shaping to avoid early-policy destabilization.
            ramp = min(1.0, max(0.0, float(self._train_epoch + 1) / float(warmup_epochs)))
        else:
            ramp = 1.0
        with torch.no_grad():
            self._ebm_head.eval()
            energy = self._ebm_head(obs_in, reward.float())
            # Contrastive training minimizes energy for matched (obs, reward) pairs, i.e. "better" pairs
            # should have *lower* energy. Use negative energy as a reward bonus signal.
            shaped = torch.tanh((-energy) * scale)
        if mode == 'blend':
            mix = float(self._cfgs.algo_cfgs.get('ebm_mix', 0.5))
            mix = max(0.0, min(1.0, mix))
            mix_eff = mix * ramp
            coef_eff = coef * ramp
            return (1.0 - mix_eff) * reward + mix_eff * (reward + coef_eff * shaped)
        return reward + (coef * ramp) * shaped

    def _train_ebm_online(self, obs: torch.Tensor, reward_env: torch.Tensor) -> None:
        """Update energy head on rollout batch (optional; see ``ebm_training_mode``)."""
        if self._ebm_head is None or self._ebm_optimizer is None:
            return
        if self._ebm_training_mode == _EBM_TRAINING_CONTRASTIVE:
            margin = float(self._cfgs.algo_cfgs.get('ebm_contrastive_margin', 0.0))
            tau = float(self._cfgs.algo_cfgs.get('ebm_contrastive_temperature', 1.0))
            iters = int(self._cfgs.algo_cfgs.get('ebm_train_iters', 5))
            batch_cap = int(self._cfgs.algo_cfgs.get('ebm_batch_size', 512))
            chunk = int(self._cfgs.algo_cfgs.get('ebm_infonce_chunk_size', 64))
            chunk = max(1, chunk)

            obs_f = self._obs_for_ebm(obs)
            r_flat = reward_env.float().reshape(-1)
            n = obs_f.shape[0]
            if n < 2:
                self._logger.store({'Loss/Loss_ebm': 0.0})
                return

            loss_acc = 0.0
            self._ebm_head.train()
            for _ in range(iters):
                if n <= batch_cap:
                    idx = torch.arange(n, device=obs.device)
                else:
                    idx = torch.randint(0, n, (batch_cap,), device=obs.device)

                obs_b = obs_f[idx]  # (B, obs_dim)
                r_b = r_flat[idx]  # (B,)
                b = obs_b.shape[0]
                if b < 2:
                    continue

                # Compute full batch energy matrix:
                #   E[i, j] = E(obs_i, r_j)
                # Then treat (i, i) as the positive and all (i, j!=i) as negatives.
                energies = torch.empty((b, b), device=obs.device, dtype=torch.float32)
                for start in range(0, b, chunk):
                    end = min(b, start + chunk)
                    obs_c = obs_b[start:end]  # (M, obs_dim)
                    m = obs_c.shape[0]

                    obs_rep = (
                        obs_c.unsqueeze(1)
                        .expand(m, b, obs_c.shape[-1])
                        .reshape(m * b, obs_c.shape[-1])
                    )
                    r_rep = r_b.unsqueeze(0).expand(m, b).reshape(m * b)

                    e_c = self._ebm_head(obs_rep, r_rep)  # (M*b,)
                    energies[start:end] = e_c.reshape(m, b)

                targets = torch.arange(b, device=obs.device)

                # Want lower energy for positives => use logits = -E / tau.
                logits = (-energies) / max(tau, 1e-8)
                if margin != 0.0:
                    # Encourage positive pairs by adding margin to correct-class logits.
                    logits[torch.arange(b, device=obs.device), targets] += margin / max(tau, 1e-8)

                loss = nn.functional.cross_entropy(logits, targets)

                self._ebm_optimizer.zero_grad()
                loss.backward()
                ebm_clip = float(self._cfgs.algo_cfgs.get('ebm_max_grad_norm', 1.0))
                if ebm_clip > 0:
                    clip_grad_norm_(self._ebm_head.parameters(), ebm_clip)
                distributed.avg_grads(self._ebm_head)
                self._ebm_optimizer.step()
                loss_acc += loss.item()

            self._ebm_head.eval()
            self._logger.store({'Loss/Loss_ebm': loss_acc / max(iters, 1)})
            if distributed.world_size() > 1:
                distributed.sync_params(self._ebm_head)

    def _init_log(self) -> None:
        """Log info about epoch.

        +-----------------------+----------------------------------------------------------------------+
        | Things to log         | Description                                                          |
        +=======================+======================================================================+
        | Train/Epoch           | Current epoch.                                                       |
        +-----------------------+----------------------------------------------------------------------+
        | Metrics/EpCost        | Average cost of the epoch.                                           |
        +-----------------------+----------------------------------------------------------------------+
        | Metrics/EpRet         | Average return of the epoch.                                         |
        +-----------------------+----------------------------------------------------------------------+
        | Metrics/EpLen         | Average length of the epoch.                                         |
        +-----------------------+----------------------------------------------------------------------+
        | Values/reward         | Average value in :meth:`rollout` (from critic network) of the epoch. |
        +-----------------------+----------------------------------------------------------------------+
        | Values/cost           | Average cost in :meth:`rollout` (from critic network) of the epoch.  |
        +-----------------------+----------------------------------------------------------------------+
        | Values/Adv            | Average reward advantage of the epoch.                               |
        +-----------------------+----------------------------------------------------------------------+
        | Loss/Loss_pi          | Loss of the policy network.                                          |
        +-----------------------+----------------------------------------------------------------------+
        | Loss/Loss_cost_critic | Loss of the cost critic network.                                     |
        +-----------------------+----------------------------------------------------------------------+
        | Train/Entropy         | Entropy of the policy network.                                       |
        +-----------------------+----------------------------------------------------------------------+
        | Train/StopIters       | Number of iterations of the policy network.                          |
        +-----------------------+----------------------------------------------------------------------+
        | Train/PolicyRatio     | Ratio of the policy network.                                         |
        +-----------------------+----------------------------------------------------------------------+
        | Train/LR              | Learning rate of the policy network.                                 |
        +-----------------------+----------------------------------------------------------------------+
        | Misc/Seed             | Seed of the experiment.                                              |
        +-----------------------+----------------------------------------------------------------------+
        | Misc/TotalEnvSteps    | Total steps of the experiment.                                       |
        +-----------------------+----------------------------------------------------------------------+
        | Time                  | Total time.                                                          |
        +-----------------------+----------------------------------------------------------------------+
        | FPS                   | Frames per second of the epoch.                                      |
        +-----------------------+----------------------------------------------------------------------+
        """
        self._logger = Logger(
            output_dir=self._cfgs.logger_cfgs.log_dir,
            exp_name=self._cfgs.exp_name,
            seed=self._cfgs.seed,
            use_tensorboard=self._cfgs.logger_cfgs.use_tensorboard,
            use_wandb=self._cfgs.logger_cfgs.use_wandb,
            config=self._cfgs,
        )

        what_to_save: dict[str, Any] = {}
        what_to_save['pi'] = self._actor_critic.actor
        if getattr(self, '_ebm_head', None) is not None:
            what_to_save['ebm_reward'] = self._ebm_head
        if self._cfgs.algo_cfgs.obs_normalize:
            obs_normalizer = self._env.save()['obs_normalizer']
            what_to_save['obs_normalizer'] = obs_normalizer
        self._logger.setup_torch_saver(what_to_save)
        self._logger.torch_save()

        self._logger.register_key(
            'Metrics/EpRet',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )
        self._logger.register_key(
            'Metrics/EpCost',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )
        self._logger.register_key(
            'Metrics/EpLen',
            window_length=self._cfgs.logger_cfgs.window_lens,
        )

        self._logger.register_key('Train/Epoch')
        self._logger.register_key('Train/Entropy')
        self._logger.register_key('Train/KL')
        self._logger.register_key('Train/StopIter')
        self._logger.register_key('Train/PolicyRatio', min_and_max=True)
        self._logger.register_key('Train/LR')
        if self._cfgs.model_cfgs.actor_type == 'gaussian_learning':
            self._logger.register_key('Train/PolicyStd')

        self._logger.register_key('TotalEnvSteps')

        # log information about actor
        self._logger.register_key('Loss/Loss_pi', delta=True)
        self._logger.register_key('Value/Adv')

        # log information about critic
        self._logger.register_key('Loss/Loss_reward_critic', delta=True)
        self._logger.register_key('Value/reward')

        if getattr(self, '_ebm_optimizer', None) is not None:
            self._logger.register_key('Loss/Loss_ebm', delta=True)

        if self._cfgs.algo_cfgs.use_cost:
            # log information about cost critic
            self._logger.register_key('Loss/Loss_cost_critic', delta=True)
            self._logger.register_key('Value/cost')

        self._logger.register_key('Time/Total')
        self._logger.register_key('Time/Rollout')
        self._logger.register_key('Time/Update')
        self._logger.register_key('Time/Epoch')
        self._logger.register_key('Time/FPS')

        # register environment specific keys
        for env_spec_key in self._env.env_spec_keys:
            self.logger.register_key(env_spec_key)

    def learn(self) -> tuple[float, float, float]:
        """This is main function for algorithm update.

        It is divided into the following steps:

        - :meth:`rollout`: collect interactive data from environment.
        - :meth:`update`: perform actor/critic updates.
        - :meth:`log`: epoch/update information for visualization and terminal log print.

        Returns:
            ep_ret: Average episode return in final epoch.
            ep_cost: Average episode cost in final epoch.
            ep_len: Average episode length in final epoch.
        """
        start_time = time.time()
        self._logger.log('INFO: Start training')

        for epoch in range(self._cfgs.train_cfgs.epochs):
            self._train_epoch = int(epoch)
            epoch_time = time.time()

            rollout_time = time.time()
            self._env.rollout(
                steps_per_epoch=self._steps_per_epoch,
                agent=self._actor_critic,
                buffer=self._buf,
                logger=self._logger,
                reward_transform=self._fused_reward_shaping,
            )
            self._logger.store({'Time/Rollout': time.time() - rollout_time})

            update_time = time.time()
            self._update()
            self._logger.store({'Time/Update': time.time() - update_time})

            if self._cfgs.model_cfgs.exploration_noise_anneal:
                self._actor_critic.annealing(epoch)

            if self._cfgs.model_cfgs.actor.lr is not None:
                self._actor_critic.actor_scheduler.step()

            self._logger.store(
                {
                    'TotalEnvSteps': (epoch + 1) * self._cfgs.algo_cfgs.steps_per_epoch,
                    'Time/FPS': self._cfgs.algo_cfgs.steps_per_epoch / (time.time() - epoch_time),
                    'Time/Total': (time.time() - start_time),
                    'Time/Epoch': (time.time() - epoch_time),
                    'Train/Epoch': epoch,
                    'Train/LR': (
                        0.0
                        if self._cfgs.model_cfgs.actor.lr is None
                        else self._actor_critic.actor_scheduler.get_last_lr()[0]
                    ),
                },
            )

            self._logger.dump_tabular()

            # save model to disk
            if (epoch + 1) % self._cfgs.logger_cfgs.save_model_freq == 0 or (
                epoch + 1
            ) == self._cfgs.train_cfgs.epochs:
                self._logger.torch_save()

        ep_ret = self._logger.get_stats('Metrics/EpRet')[0]
        ep_cost = self._logger.get_stats('Metrics/EpCost')[0]
        ep_len = self._logger.get_stats('Metrics/EpLen')[0]
        self._logger.close()
        self._env.close()

        return ep_ret, ep_cost, ep_len

    def _update(self) -> None:
        """Update actor, critic.

        -  Get the ``data`` from buffer

        .. hint::

            +----------------+------------------------------------------------------------------+
            | obs            | ``observation`` sampled from buffer.                             |
            +================+==================================================================+
            | act            | ``action`` sampled from buffer.                                  |
            +----------------+------------------------------------------------------------------+
            | target_value_r | ``target reward value`` sampled from buffer.                     |
            +----------------+------------------------------------------------------------------+
            | target_value_c | ``target cost value`` sampled from buffer.                       |
            +----------------+------------------------------------------------------------------+
            | logp           | ``log probability`` sampled from buffer.                         |
            +----------------+------------------------------------------------------------------+
            | adv_r          | ``estimated advantage`` (e.g. **GAE**) sampled from buffer.      |
            +----------------+------------------------------------------------------------------+
            | adv_c          | ``estimated cost advantage`` (e.g. **GAE**) sampled from buffer. |
            +----------------+------------------------------------------------------------------+


        -  Update value net by :meth:`_update_reward_critic`.
        -  Update cost net by :meth:`_update_cost_critic`.
        -  Update policy net by :meth:`_update_actor`.

        The basic process of each update is as follows:

        #. Get the data from buffer.
        #. Shuffle the data and split it into mini-batch data.
        #. Get the loss of network.
        #. Update the network by loss.
        #. Repeat steps 2, 3 until the number of mini-batch data is used up.
        #. Repeat steps 2, 3, 4 until the KL divergence violates the limit.
        """
        data = self._buf.get()
        if 'reward_env' in data:
            self._train_ebm_online(data['obs'], data['reward_env'])
        obs, act, logp, target_value_r, target_value_c, adv_r, adv_c = (
            data['obs'],
            data['act'],
            data['logp'],
            data['target_value_r'],
            data['target_value_c'],
            data['adv_r'],
            data['adv_c'],
        )

        original_obs = obs
        old_distribution = self._actor_critic.actor(obs)

        dataloader = DataLoader(
            dataset=TensorDataset(obs, act, logp, target_value_r, target_value_c, adv_r, adv_c),
            batch_size=self._cfgs.algo_cfgs.batch_size,
            shuffle=True,
        )

        update_counts = 0
        final_kl = 0.0

        for i in track(range(self._cfgs.algo_cfgs.update_iters), description='Updating...'):
            for (
                obs,
                act,
                logp,
                target_value_r,
                target_value_c,
                adv_r,
                adv_c,
            ) in dataloader:
                self._update_reward_critic(obs, target_value_r)
                if self._cfgs.algo_cfgs.use_cost:
                    self._update_cost_critic(obs, target_value_c)
                self._update_actor(obs, act, logp, adv_r, adv_c)

            new_distribution = self._actor_critic.actor(original_obs)

            kl = (
                torch.distributions.kl.kl_divergence(old_distribution, new_distribution)
                .sum(-1, keepdim=True)
                .mean()
            )
            kl = distributed.dist_avg(kl)

            final_kl = kl.item()
            update_counts += 1

            if self._cfgs.algo_cfgs.kl_early_stop and kl.item() > self._cfgs.algo_cfgs.target_kl:
                self._logger.log(f'Early stopping at iter {i + 1} due to reaching max kl')
                break

        self._logger.store(
            {
                'Train/StopIter': update_counts,  # pylint: disable=undefined-loop-variable
                'Value/Adv': adv_r.mean().item(),
                'Train/KL': final_kl,
            },
        )

    def _update_reward_critic(self, obs: torch.Tensor, target_value_r: torch.Tensor) -> None:
        r"""Update value network under a double for loop.

        The loss function is ``MSE loss``, which is defined in ``torch.nn.MSELoss``.
        Specifically, the loss function is defined as:

        .. math::

            L = \frac{1}{N} \sum_{i=1}^N (\hat{V} - V)^2

        where :math:`\hat{V}` is the predicted cost and :math:`V` is the target cost.

        #. Compute the loss function.
        #. Add the ``critic norm`` to the loss function if ``use_critic_norm`` is ``True``.
        #. Clip the gradient if ``use_max_grad_norm`` is ``True``.
        #. Update the network by loss function.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            target_value_r (torch.Tensor): The ``target_value_r`` sampled from buffer.
        """
        self._actor_critic.reward_critic_optimizer.zero_grad()
        loss = nn.functional.mse_loss(self._actor_critic.reward_critic(obs)[0], target_value_r)

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.reward_critic.parameters():
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coef

        loss.backward()

        if self._cfgs.algo_cfgs.use_max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.reward_critic.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        distributed.avg_grads(self._actor_critic.reward_critic)
        self._actor_critic.reward_critic_optimizer.step()

        self._logger.store({'Loss/Loss_reward_critic': loss.mean().item()})

    def _update_cost_critic(self, obs: torch.Tensor, target_value_c: torch.Tensor) -> None:
        r"""Update value network under a double for loop.

        The loss function is ``MSE loss``, which is defined in ``torch.nn.MSELoss``.
        Specifically, the loss function is defined as:

        .. math::

            L = \frac{1}{N} \sum_{i=1}^N (\hat{V} - V)^2

        where :math:`\hat{V}` is the predicted cost and :math:`V` is the target cost.

        #. Compute the loss function.
        #. Add the ``critic norm`` to the loss function if ``use_critic_norm`` is ``True``.
        #. Clip the gradient if ``use_max_grad_norm`` is ``True``.
        #. Update the network by loss function.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            target_value_c (torch.Tensor): The ``target_value_c`` sampled from buffer.
        """
        self._actor_critic.cost_critic_optimizer.zero_grad()
        loss = nn.functional.mse_loss(self._actor_critic.cost_critic(obs)[0], target_value_c)

        if self._cfgs.algo_cfgs.use_critic_norm:
            for param in self._actor_critic.cost_critic.parameters():
                loss += param.pow(2).sum() * self._cfgs.algo_cfgs.critic_norm_coef

        loss.backward()

        if self._cfgs.algo_cfgs.use_max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.cost_critic.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        distributed.avg_grads(self._actor_critic.cost_critic)
        self._actor_critic.cost_critic_optimizer.step()

        self._logger.store({'Loss/Loss_cost_critic': loss.mean().item()})

    def _update_actor(  # pylint: disable=too-many-arguments
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        logp: torch.Tensor,
        adv_r: torch.Tensor,
        adv_c: torch.Tensor,
    ) -> None:
        """Update policy network under a double for loop.

        #. Compute the loss function.
        #. Clip the gradient if ``use_max_grad_norm`` is ``True``.
        #. Update the network by loss function.

        .. warning::
            For some ``KL divergence`` based algorithms (e.g. TRPO, CPO, etc.),
            the ``KL divergence`` between the old policy and the new policy is calculated.
            And the ``KL divergence`` is used to determine whether the update is successful.
            If the ``KL divergence`` is too large, the update will be terminated.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            act (torch.Tensor): The ``action`` sampled from buffer.
            logp (torch.Tensor): The ``log_p`` sampled from buffer.
            adv_r (torch.Tensor): The ``reward_advantage`` sampled from buffer.
            adv_c (torch.Tensor): The ``cost_advantage`` sampled from buffer.
        """
        adv = self._compute_adv_surrogate(adv_r, adv_c)
        loss = self._loss_pi(obs, act, logp, adv)
        self._actor_critic.actor_optimizer.zero_grad()
        loss.backward()
        if self._cfgs.algo_cfgs.use_max_grad_norm:
            clip_grad_norm_(
                self._actor_critic.actor.parameters(),
                self._cfgs.algo_cfgs.max_grad_norm,
            )
        distributed.avg_grads(self._actor_critic.actor)
        self._actor_critic.actor_optimizer.step()

    def _compute_adv_surrogate(  # pylint: disable=unused-argument
        self,
        adv_r: torch.Tensor,
        adv_c: torch.Tensor,
    ) -> torch.Tensor:
        """Compute surrogate loss.

        Policy Gradient only use reward advantage.

        Args:
            adv_r (torch.Tensor): The ``reward_advantage`` sampled from buffer.
            adv_c (torch.Tensor): The ``cost_advantage`` sampled from buffer.

        Returns:
            The advantage function of reward to update policy network.
        """
        return adv_r

    def _loss_pi(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        logp: torch.Tensor,
        adv: torch.Tensor,
    ) -> torch.Tensor:
        r"""Computing pi/actor loss.

        In Policy Gradient, the loss is defined as:

        .. math::

            L = -\underset{s_t \sim \rho_{\theta}}{\mathbb{E}} [
                \sum_{t=0}^T ( \frac{\pi^{'}_{\theta}(a_t|s_t)}{\pi_{\theta}(a_t|s_t)} )
                 A^{R}_{\pi_{\theta}}(s_t, a_t)
            ]

        where :math:`\pi_{\theta}` is the policy network, :math:`\pi^{'}_{\theta}`
        is the new policy network, :math:`A^{R}_{\pi_{\theta}}(s_t, a_t)` is the advantage.

        Args:
            obs (torch.Tensor): The ``observation`` sampled from buffer.
            act (torch.Tensor): The ``action`` sampled from buffer.
            logp (torch.Tensor): The ``log probability`` of action sampled from buffer.
            adv (torch.Tensor): The ``advantage`` processed. ``reward_advantage`` here.

        Returns:
            The loss of pi/actor.
        """
        return policy_gradient_actor_loss(
            self._actor_critic.actor,
            obs,
            act,
            logp,
            adv,
            self._logger,
        )
