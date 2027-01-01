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
        self._clamp_to_limits = bool(cfg.clamp_to_joint_limits)
        self._max_link_diff = float(cfg.max_link_diff_rad)
        self._max_pin_dist = float(cfg.max_pin_dist_m)
        self._min_pin_dist = float(cfg.min_pin_dist_m)
        self._max_lr_sh_sum = float(cfg.max_lr_sh_sum_rad)

        # Cache per-joint limits, (thigh, upperknee) pairs, and (L/R shoulder, thigh) pairs for physical guards
        self._j_lows = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, 0]
        self._j_highs = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, 1]
        name_to_idx = {n: i for i, n in enumerate(self._joint_names)}
        self._thigh_knee_pairs = [
            (name_to_idx[f"{leg}_thigh_joint"], name_to_idx[f"{leg}_upperknee_joint"])
            for leg in ("fl", "fr", "bl", "br")
            if f"{leg}_thigh_joint" in name_to_idx and f"{leg}_upperknee_joint" in name_to_idx
        ]
        self._lr_sh_th_pairs = [
            (
                name_to_idx[f"{l}_shoulder_joint"],
                name_to_idx[f"{r}_shoulder_joint"],
                name_to_idx[f"{l}_thigh_joint"],
                name_to_idx[f"{r}_thigh_joint"],
                sgn,
            )
            for l, r, sgn in (("fl", "fr", +1.0), ("bl", "br", -1.0))
            if all(
                k in name_to_idx
                for k in (f"{l}_shoulder_joint", f"{r}_shoulder_joint", f"{l}_thigh_joint", f"{r}_thigh_joint")
            )
        ]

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

    def _apply_physical_guards(self, q: torch.Tensor) -> torch.Tensor:
        if self._clamp_to_limits:
            q = torch.clamp(q, self._j_lows, self._j_highs)
        if self._max_link_diff > 0.0 and self._thigh_knee_pairs:
            q = q.clone()
            half = 0.5 * self._max_link_diff
            for th_i, uk_i in self._thigh_knee_pairs:
                th = q[:, th_i]
                uk = q[:, uk_i]
                diff = uk - th
                over = diff.abs() > self._max_link_diff
                if torch.any(over):
                    mid = 0.5 * (th + uk)
                    sgn = torch.sign(diff)
                    q[:, th_i] = torch.where(over, mid - sgn * half, th)
                    q[:, uk_i] = torch.where(over, mid + sgn * half, uk)
            if self._clamp_to_limits:
                q = torch.clamp(q, self._j_lows, self._j_highs)
        if self._max_pin_dist > 0.0 and self._thigh_knee_pairs:
            # Exact batched PrintPupper 4-bar pin distance projection |P1(uk) - Kc(th)| <= max_pin_dist_m
            q = q.clone()
            tx, tz = -0.077966, -0.077597
            ux, uz = 0.035283, -0.035428
            ox, oz = -0.005, -0.025
            for th_i, uk_i in self._thigh_knee_pairs:
                th = q[:, th_i]
                uk = q[:, uk_i]
                th_lo, th_hi = self._j_lows[:, th_i], self._j_highs[:, th_i]
                uk_lo, uk_hi = self._j_lows[:, uk_i], self._j_highs[:, uk_i]
                for _ in range(6):
                    ct, st = torch.cos(th), torch.sin(th)
                    cu, su = torch.cos(uk), torch.sin(uk)
                    ax = tx * ct + tz * st
                    az = -tx * st + tz * ct
                    bx = ox + ux * cu + uz * su
                    bz = oz - ux * su + uz * cu
                    dx, dz = bx - ax, bz - az
                    d = torch.sqrt(dx * dx + dz * dz + 1e-12)
                    over = d > self._max_pin_dist
                    under = (self._min_pin_dist > 0.0) & (d < self._min_pin_dist)
                    bad = over | under
                    if not torch.any(bad):
                        break
                    dd_dth = -(dx * az - dz * ax) / d
                    dd_duk = +(dx * (bz - oz) - dz * (bx - ox)) / d
                    err = torch.where(over, d - self._max_pin_dist, d - self._min_pin_dist)
                    g2 = torch.clamp(dd_dth * dd_dth + dd_duk * dd_duk, min=1e-8)
                    step = torch.where(bad, 1.05 * err / g2, torch.zeros_like(err))
                    th = torch.clamp(th - step * dd_dth, th_lo, th_hi)
                    uk = torch.clamp(uk - step * dd_duk, uk_lo, uk_hi)
                q[:, th_i] = th
                q[:, uk_i] = uk
        if self._max_lr_sh_sum > 0.0 and self._lr_sh_th_pairs:
            # Dorsal left-right leg cross-collision guard (identical to Pi 5 joint_mapping.py):
            # Cap sh_out_L + sh_out_R <= max_lr_sh_sum_rad smoothly over min(th_L, th_R) in [0.55, 0.80] rad!
            q = q.clone()
            for sh_l, sh_r, th_l, th_r, sgn in self._lr_sh_th_pairs:
                min_th = torch.minimum(q[:, th_l], q[:, th_r])
                ramp = torch.clamp((min_th - 0.55) / 0.25, min=0.0, max=1.0)
                if not torch.any(ramp > 0.0):
                    continue
                out_l = sgn * q[:, sh_l]
                out_r = sgn * q[:, sh_r]
                lo_out_l = torch.minimum(sgn * self._j_lows[:, sh_l], sgn * self._j_highs[:, sh_l])
                hi_out_l = torch.maximum(sgn * self._j_lows[:, sh_l], sgn * self._j_highs[:, sh_l])
                lo_out_r = torch.minimum(sgn * self._j_lows[:, sh_r], sgn * self._j_highs[:, sh_r])
                hi_out_r = torch.maximum(sgn * self._j_lows[:, sh_r], sgn * self._j_highs[:, sh_r])
                cap = (1.0 - ramp) * (hi_out_l + hi_out_r) + ramp * self._max_lr_sh_sum
                excess = torch.clamp((out_l + out_r) - cap, min=0.0)
                if torch.any(excess > 0.0):
                    # Avoid BOTH (+0.75, +0.75) symmetric training wheels AND (+1.45, +0.05) flush retraction:
                    new_l = torch.maximum(lo_out_l, out_l - 0.5 * excess)
                    new_r = torch.maximum(lo_out_r, out_r - 0.5 * excess)
                    rem = torch.clamp((new_l + new_r) - cap, min=0.0)
                    l_has_room = (new_l - lo_out_l) > (new_r - lo_out_r)
                    new_l = torch.where(l_has_room, torch.maximum(lo_out_l, new_l - rem), new_l)
                    new_r = torch.where(~l_has_room, torch.maximum(lo_out_r, new_r - rem), new_r)
                    # Break exact bilateral training-wheel symmetry -> unilateral peak-protrusion (+0.70, -0.15)
                    sym_trap = (excess > 0.0) & ((out_l - out_r).abs() < 0.08) & (torch.minimum(out_l, out_r) > 0.70) & (cap >= 1.48)
                    if torch.any(sym_trap):
                        bl_l = torch.clamp(torch.full_like(new_l, 0.70), lo_out_l, hi_out_l)
                        bl_r = torch.clamp(torch.minimum(torch.full_like(new_r, -0.15), cap - bl_l), lo_out_r, hi_out_r)
                        new_l = torch.where(sym_trap, bl_l, new_l)
                        new_r = torch.where(sym_trap, bl_r, new_r)
                    q[:, sh_l] = sgn * new_l
                    q[:, sh_r] = sgn * new_r
        return q

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        target = self._apply_physical_guards(self._processed_actions)

        # 1. Optional 1st-order EMA low-pass filter
        if 0.0 < self._ema_alpha < 1.0:
            target = self._ema_alpha * target + (1.0 - self._ema_alpha) * self._filtered_targets

        # 2. Optional per-step slew-rate limit [rad/step]
        if self._max_delta > 0.0:
            delta = torch.clamp(target - self._filtered_targets, -self._max_delta, self._max_delta)
            target = self._filtered_targets + delta

        self._filtered_targets = self._apply_physical_guards(target)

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

    clamp_to_joint_limits: bool = False
    """If True, clamp both raw and filtered targets to joint limits each step (anti-windup)."""

    max_link_diff_rad: float = 0.0
    """If > 0, symmetrically clamp |upperknee - thigh| <= max_link_diff_rad on all 4 legs."""

    max_pin_dist_m: float = 0.0
    """If > 0, project (thigh, upperknee) so exact 4-bar pin distance |P1(uk)-Kc(th)| <= max_pin_dist_m."""

    min_pin_dist_m: float = 0.058
    """Minimum 4-bar pin distance [m] when max_pin_dist_m > 0 (prevents compression binding)."""

    max_lr_sh_sum_rad: float = 0.0
    """If > 0, cap dorsal outward shoulder sum sh_out_L + sh_out_R <= max_lr_sh_sum_rad at high thigh."""
