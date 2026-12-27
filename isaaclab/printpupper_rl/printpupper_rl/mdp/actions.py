"""Delayed & optionally low-pass/slew-rate-limited joint position action term."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """JointPositionAction with optional EMA low-pass filter, slew-rate limit, and random delay.

    Pipeline per control step (identical order to real Pi 5 deployment):
      raw policy target -> EMA low-pass filter -> per-step slew-rate clip -> random delay buffer -> PhysX.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._max_delay = max(0, int(cfg.max_delay))
        self._min_delay = max(0, min(int(cfg.min_delay), self._max_delay))
        self._ema_alpha = float(cfg.ema_alpha)
        self._max_delta = float(cfg.max_delta_per_step)

        self._filtered_targets = torch.zeros_like(self._processed_actions)
        self._history = torch.zeros(
            (self.num_envs, self._max_delay + 1, self.action_dim),
            device=self.device,
            dtype=torch.float32,
        )
        self._delays = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._env_indices = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._delayed_targets = torch.zeros_like(self._processed_actions)
        self._sample_delays(None)

    def _sample_delays(self, env_ids: Sequence[int] | None) -> None:
        if self._max_delay == 0:
            if env_ids is None:
                self._delays.zero_()
            else:
                self._delays[env_ids] = 0
            return
        if env_ids is None:
            self._delays = torch.randint(
                self._min_delay,
                self._max_delay + 1,
                (self.num_envs,),
                device=self.device,
                dtype=torch.long,
            )
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self._delays[ids] = torch.randint(
                self._min_delay,
                self._max_delay + 1,
                (len(ids),),
                device=self.device,
                dtype=torch.long,
            )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        default_pos = self._asset.data.default_joint_pos[:, self._joint_ids]
        if env_ids is None:
            self._filtered_targets[:] = default_pos
            self._history[:] = default_pos.unsqueeze(1)
            self._delayed_targets[:] = default_pos
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self._filtered_targets[ids] = default_pos[ids]
            self._history[ids] = default_pos[ids].unsqueeze(1)
            self._delayed_targets[ids] = default_pos[ids]
        self._sample_delays(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        target = self._processed_actions

        # 1. Optional 1st-order EMA low-pass filter
        if 0.0 < self._ema_alpha < 1.0:
            target = self._ema_alpha * target + (1.0 - self._ema_alpha) * self._filtered_targets

        # 2. Optional per-step slew-rate limit [rad/step]
        if self._max_delta > 0.0:
            delta = torch.clamp(target - self._filtered_targets, -self._max_delta, self._max_delta)
            target = self._filtered_targets + delta

        self._filtered_targets = target

        # 3. Random control-step delay buffer
        if self._max_delay > 0:
            self._history[:, 1:, :] = self._history[:, :-1, :].clone()
        self._history[:, 0, :] = self._filtered_targets
        self._delayed_targets = self._history[self._env_indices, self._delays, :]

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._delayed_targets, joint_ids=self._joint_ids)


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for DelayedJointPositionAction."""

    class_type: type[DelayedJointPositionAction] = DelayedJointPositionAction

    min_delay: int = 0
    """Minimum delay in control steps (at 50 Hz, 1 step = 20 ms)."""

    max_delay: int = 0
    """Maximum delay in control steps (at 50 Hz, 2 steps = 40 ms)."""

    ema_alpha: float = 1.0
    """1st-order EMA smoothing factor in (0, 1]. 1.0 disables filtering."""

    max_delta_per_step: float = 0.0
    """Maximum target angle change per control step [rad]. 0.0 disables slew-rate clipping."""
