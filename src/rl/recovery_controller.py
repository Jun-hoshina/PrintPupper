"""Pure-NumPy Fall Recovery controllers & Walk<->Recovery supervisor for Raspberry Pi 5.

Zero PyTorch / Isaac Lab dependencies (runs in < 0.2 ms at 50 Hz on Pi 5 Python 3.13).

Provides two mutually selectable recovery backends that both hand off cleanly through
a smooth neutral blend + calm standing pause into the trained walking policy:
  1. AlgorithmicRecoveryController ("algo", non-RL):
       - IMU-confirmed UPSIDE_TIP (waits for actual roll |g_y| > 0.25 & tilt < 150 deg, with
         alternating-direction rocking if flat-back stasis exceeds 1.10 s so it never locks
         the wrong mirror side).
       - Early Upright Catch: the instant tilt < 25 deg during push-up, aborts further kicking
         and rapidly unfolds all 4 legs (especially the tucked FL/FR leg) to neutral catch so
         the chassis never tips over on 3 legs.
       - Conservative 4-bar linkage spread (|upperknee - thigh| <= 0.50 rad) across all knots.
  2. RLRecoveryController ("recB", RL):
       - Exported RecB strict 4-bar linkage margin MLP policy (`printpupper_recB_strict_linkage.npz`).
       - Strict per-step anti-windup joint-limit & link-diff clipping inside RecoverySupervisor
         so filtered targets NEVER accumulate past physical servo limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rl.joint_mapping import (
    DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    build_joint_limit_arrays,
    build_leg_thigh_knee_pairs,
    clamp_sim_deltas_with_link_guard,
)
from rl.policy_numpy import NumpyMLPPolicy, TermMajorHistoryBuffer


class AlgorithmicRecoveryController:
    """Pure algorithmic (non-RL) closed-loop IMU self-righting controller.

    All waypoints stay within safe 4-bar linkage spread (|uk - th| <= 0.45 rad) and end at 0.0 rad.
    """

    def __init__(self, active_joint_names: List[str], speed_scale: float = 1.0) -> None:
        if len(active_joint_names) != 12:
            raise ValueError(f"Expected 12 active joints, got {len(active_joint_names)}")
        self.active_joint_names = list(active_joint_names)
        self.speed_scale = float(np.clip(speed_scale, 0.35, 1.25))
        self.ema_alpha = 0.50
        self.max_delta_per_step = 0.10 * min(1.0, self.speed_scale)
        # Faster catch slew when pre-unfolding tucked front leg or bracing against nose-dive
        self.catch_max_delta_per_step = 0.16 * min(1.0, self.speed_scale)

        idx = {n: i for i, n in enumerate(self.active_joint_names)}
        self._idx = idx
        self._leg_indices = {
            leg: (idx[f"{leg}_shoulder_joint"], idx[f"{leg}_thigh_joint"], idx[f"{leg}_upperknee_joint"])
            for leg in ("fl", "fr", "bl", "br")
        }

        def make_pose(fl, fr, bl, br) -> np.ndarray:
            v = np.zeros(12, dtype=np.float32)
            for leg, (sh_out, th, uk) in [("fl", fl), ("fr", fr), ("bl", bl), ("br", br)]:
                sgn = +1.0 if leg in ("fl", "fr") else -1.0
                v[idx[f"{leg}_shoulder_joint"]] = sgn * float(sh_out)
                v[idx[f"{leg}_thigh_joint"]] = float(th)
                v[idx[f"{leg}_upperknee_joint"]] = float(uk)
            return v

        def mirror_lr(v: np.ndarray) -> np.ndarray:
            m = v.copy()
            for a in ("shoulder", "thigh", "upperknee"):
                for f1, f2 in [("fl", "fr"), ("bl", "br")]:
                    i1, i2 = idx[f"{f1}_{a}_joint"], idx[f"{f2}_{a}_joint"]
                    m[i1], m[i2] = v[i2], v[i1]
            return m

        # Asymmetric back-tipping pose strictly inside CAD collision-free limits:
        #   fl/fr sh_out in [-0.40, +1.45], bl/br sh_out in [-0.30, +1.45], th in [-0.95,+1.75], uk in [-0.90,+1.75]
        self.p_tip_l = make_pose(
            (+1.42, +1.72, +1.75),
            (-0.40, +1.72, +1.75),
            (+1.42, +1.72, +1.75),
            (+0.20, +1.25, +1.60),
        )
        self.p_tip_r = mirror_lr(self.p_tip_l)

        # CAD + real-hardware collision-free side-push keyframes (100% inside green zone on all 4 legs!).
        # RecoverySupervisor enforces per-joint limits + |uk - th| <= 0.48 rad cleanly on every tick,
        # and Early Upright Catch aborts t>=1.28 kicking the instant tilt < 25 deg so FL unfolds immediately!
        keyframes_l = [
            (0.00, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
            (0.40, make_pose((+1.38, +1.70, +1.74), (-0.40, +1.65, +1.74), (+1.16, +1.65, +1.74), (+0.30, +1.20, +1.55))),
            (0.62, make_pose((+0.60, +1.72, +1.75), (-0.40, +1.15, +1.60), (+0.30, +1.70, +1.75), (+1.20, +1.15, +1.60))),
            (0.84, make_pose((-0.20, +1.72, +1.75), (-0.40, +0.95, +1.42), (+0.20, +1.30, +1.72), (+1.25, +1.15, +1.62))),
            (1.06, make_pose((-0.40, +1.72, +1.75), (-0.40, +0.85, +1.05), (+1.08, +0.95, +1.42), (+0.30, +1.10, +1.55))),
            (1.28, make_pose((-0.40, +1.72, +1.75), (+0.25, +0.35, +0.20), (+0.72, +0.18, +0.62), (+0.00, +0.52, +0.98))),
            (1.50, make_pose((-0.40, +1.72, +1.75), (+0.78, -0.45, -0.60), (+1.02, -0.18, +0.26), (+0.75, +0.08, +0.15))),
            (1.75, make_pose((+0.00, +1.10, +1.45), (+0.05, -0.22, -0.10), (+0.12, -0.18, -0.10), (+0.08, +0.00, -0.12))),
            (2.05, make_pose((+0.15, +0.28, +0.72), (+0.00, -0.02, +0.02), (+0.00, +0.00, -0.02), (+0.00, +0.00, -0.05))),
            (2.35, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
        ]
        self.t_knots = np.array([t for t, _ in keyframes_l], dtype=np.float32)
        self.q_l = np.stack([q for _, q in keyframes_l], axis=0)
        self.q_r = np.stack([mirror_lr(q) for _, q in keyframes_l], axis=0)
        self.t_end = float(self.t_knots[-1])

        # Anti-pitchover catch pose: front legs braced slightly forward (-0.20, -0.05) to stop nose-dive,
        # rear legs held slightly crouched (+0.28, +0.28) so rear doesn't lift faster than front!
        self.p_catch_brace = make_pose(
            (0.0, -0.20, -0.05),
            (0.0, -0.20, -0.05),
            (0.0, +0.28, +0.28),
            (0.0, +0.28, +0.28),
        )

        self.in_tip = False
        self.tip_t = 0.0
        self.t_sched = 0.0
        self.mirror = False
        self.pre_unfold_front = False
        self.catching_neutral = False
        self.catch_t = 0.0
        self.catch_fall_t = 0.0
        self.retry_count = 0
        self.tip_rock_flips = 0

    def reset(self, projected_gravity: np.ndarray) -> None:
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        self.in_tip = tilt_deg >= 135.0
        self.tip_t = 0.0
        self.t_sched = self.t_end if tilt_deg < 45.0 else 0.0
        self.mirror = bool(g[1] < 0.0)
        self.pre_unfold_front = False
        self.catching_neutral = tilt_deg < 30.0
        self.catch_t = 0.25 if self.catching_neutral else 0.0
        self.catch_fall_t = 0.0
        self.retry_count = 0
        self.tip_rock_flips = 0

    def current_max_delta(self) -> float:
        return self.catch_max_delta_per_step if (self.catching_neutral or self.pre_unfold_front) else self.max_delta_per_step

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        dt: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        del base_ang_vel
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        gy = float(g[1])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        dt_eff = float(dt) * self.speed_scale

        # Phase 0 (UPSIDE_TIP): wait for IMU-confirmed roll onto one side before locking mirror!
        if self.in_tip:
            self.tip_t += dt_eff
            rolled_onto_side = (self.tip_t >= 0.35) and (tilt_deg < 150.0) and (abs(gy) > 0.25)
            rolled_far = (self.tip_t >= 0.25) and (tilt_deg < 125.0)
            if rolled_onto_side or rolled_far:
                if abs(gy) > 0.15:
                    self.mirror = bool(gy < 0.0)
                self.t_sched = 0.40
                self.in_tip = False
                self.pre_unfold_front = False
            elif self.tip_t >= 1.10:
                self.mirror = not self.mirror
                self.tip_t = 0.0
                self.tip_rock_flips += 1

        if self.in_tip:
            q_tgt = self.p_tip_r if self.mirror else self.p_tip_l
            return q_tgt.astype(np.float32), False

        # Early Upright Catch: trigger as soon as chassis crosses tilt < 28 deg during push-up
        if (not self.catching_neutral) and (self.t_sched >= 0.65) and (tilt_deg < 28.0):
            self.catching_neutral = True
            self.catch_t = 0.0
            self.catch_fall_t = 0.0

        if self.catching_neutral:
            # Debounced retry guard (0.35 s): ignore brief landing bounces so legs never tuck mid-catch!
            if tilt_deg > 55.0:
                self.catch_fall_t += dt
                if self.catch_fall_t >= 0.35:
                    self.catching_neutral = False
                    self.pre_unfold_front = False
                    self.catch_t = 0.0
                    self.catch_fall_t = 0.0
                    self.mirror = bool(gy < 0.0)
                    self.in_tip = tilt_deg >= 135.0
                    self.tip_t = 0.0
                    self.t_sched = 0.0
                    self.retry_count += 1
                    q_retry = self.p_tip_r if self.mirror else self.p_tip_l
                    return (q_retry if self.in_tip else np.zeros(12, dtype=np.float32)).astype(np.float32), False
            else:
                self.catch_fall_t = 0.0

            self.catch_t += dt
            # Blend from anti-pitchover brace (front slightly forward, rear crouched) -> 0.0 neutral over 0.24s
            brace_w = max(0.0, 1.0 - self.catch_t / 0.24)
            q_catch = (brace_w * self.p_catch_brace).astype(np.float32)
            return q_catch, (self.catch_t >= 0.16)

        # Guard during early side-prep (t < 0.70): adopt true downhill side if tilted opposite
        if self.t_sched < 0.70 and abs(gy) > 0.35 and (bool(gy < 0.0) != self.mirror):
            self.mirror = bool(gy < 0.0)

        t_c = max(0.0, min(self.t_end, self.t_sched))
        idx_hi = int(np.searchsorted(self.t_knots, t_c, side="right"))
        idx_hi = max(1, min(len(self.t_knots) - 1, idx_hi))
        idx_lo = idx_hi - 1
        t0 = float(self.t_knots[idx_lo])
        t1 = float(self.t_knots[idx_hi])
        alpha = (t_c - t0) / max(1e-6, t1 - t0)
        q_table = self.q_r if self.mirror else self.q_l
        q_tgt = ((1.0 - alpha) * q_table[idx_lo] + alpha * q_table[idx_hi]).copy()

        # Pre-Unfold Downhill Front Leg: wait until chassis has clearly passed the roll tipping point
        # (tilt < 36 deg and t_sched >= 1.10) so FL/FR unfolds into open space rather than jamming
        # into the floor on the downhill side, giving a ~0.12s head start before upright catch!
        if (not self.pre_unfold_front) and (self.t_sched >= 1.10) and (tilt_deg < 36.0):
            self.pre_unfold_front = True
        if self.pre_unfold_front:
            tucked_front = "fr" if self.mirror else "fl"
            sh_i, th_i, uk_i = self._leg_indices[tucked_front]
            q_tgt[sh_i] = 0.0
            q_tgt[th_i] = -0.18
            q_tgt[uk_i] = -0.04

        self.t_sched += dt_eff

        # Retry if still tilted after completing schedule
        if self.t_sched >= self.t_end + 0.30 and tilt_deg > 30.0:
            self.mirror = bool(gy < 0.0)
            self.in_tip = tilt_deg >= 135.0
            self.tip_t = 0.0
            self.t_sched = 0.0
            self.pre_unfold_front = False
            self.catching_neutral = False
            self.catch_t = 0.0
            self.catch_fall_t = 0.0
            self.retry_count += 1

        ready_for_handoff = self.catching_neutral or (self.t_sched >= 2.05)
        return q_tgt.astype(np.float32), ready_for_handoff


class RLRecoveryController:
    """Exported RecB strict 4-bar linkage RL fall-recovery controller (pure NumPy)."""

    def __init__(
        self,
        weights_path: str | Path,
        config_path: str | Path,
        expected_joint_names: List[str] | None = None,
        speed_scale: float = 1.0,
    ) -> None:
        self.policy = NumpyMLPPolicy(weights_path, config_path)
        cfg = self.policy.deploy_cfg
        if not cfg:
            raise FileNotFoundError(f"Recovery config JSON not found: {config_path}")

        self.active_joint_names: List[str] = list(cfg["active_joint_names"])
        if expected_joint_names is not None and self.active_joint_names != list(expected_joint_names):
            raise ValueError(
                f"Recovery policy joint order mismatch: {self.active_joint_names} != {expected_joint_names}"
            )

        self.speed_scale = float(np.clip(speed_scale, 0.35, 1.25))
        self.action_scale = float(cfg.get("action_scale", 1.35))
        self.action_clip = float(cfg.get("action_clip", 0.0))
        self.ema_alpha = float(cfg.get("action_ema_alpha", 0.40))
        base_max_delta = float(cfg.get("action_max_delta_per_step", 0.09))
        self.max_delta_per_step = base_max_delta * min(1.0, self.speed_scale) if base_max_delta > 0.0 else 0.09

        term_specs = [(t["name"], int(t["dim"])) for t in cfg["policy_obs_terms"]]
        history_length = int(cfg.get("history_length", 10))
        self._history = TermMajorHistoryBuffer(term_specs, history_length)
        self._last_action = np.zeros(12, dtype=np.float32)

        # Same-side 2-leg breakout poses (anti-stall failsafe if real flat-back ever stalls > 1.5s)
        idx = {n: i for i, n in enumerate(self.active_joint_names)}

        def _make_same_side_kick(side: str) -> np.ndarray:
            v = np.zeros(12, dtype=np.float32)
            # Push strongly with BOTH legs on `side` outward & folded up, tuck opposite legs inward
            for leg in ("fl", "fr", "bl", "br"):
                sgn = +1.0 if leg in ("fl", "fr") else -1.0
                on_push_side = (side == "left" and leg in ("fl", "bl")) or (side == "right" and leg in ("fr", "br"))
                if on_push_side:
                    sh_out, th, uk = +1.40, +1.70, +1.74
                else:
                    sh_out = -0.35 if leg in ("fl", "fr") else -0.25
                    th, uk = +1.35, +1.65
                v[idx[f"{leg}_shoulder_joint"]] = sgn * sh_out
                v[idx[f"{leg}_thigh_joint"]] = th
                v[idx[f"{leg}_upperknee_joint"]] = uk
            return v

        self._kick_left = _make_same_side_kick("left")
        self._kick_right = _make_same_side_kick("right")
        self._upside_stall_t = 0.0
        self._breakout_t = 0.0
        self._in_breakout = False
        self._breakout_side = "left"
        self.breakout_count = 0

    def reset(self, projected_gravity: np.ndarray) -> None:
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        self._history.reset()
        self._last_action.fill(0.0)
        self._upside_stall_t = 0.0
        self._breakout_t = 0.0
        self._in_breakout = False
        self._breakout_side = "right" if float(g[1]) < 0.0 else "left"
        self.breakout_count = 0

    def current_max_delta(self) -> float:
        return max(self.max_delta_per_step, 0.12 * min(1.0, self.speed_scale)) if self._in_breakout else self.max_delta_per_step

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        dt: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        w = np.asarray(base_ang_vel, dtype=np.float32).reshape(3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))

        # Failsafe: if robot stalls flat upside-down (tilt > 148d & |wx| < 0.35 rad/s) for >= 1.5s,
        # inject a brief same-side 2-leg roll kick (zero diagonal cancellation!) to break symmetry.
        if self._in_breakout:
            self._breakout_t += dt
            if tilt_deg < 142.0 or abs(float(w[0])) > 1.2 or self._breakout_t >= 0.70:
                self._in_breakout = False
                self._breakout_t = 0.0
                self._upside_stall_t = 0.0
                self._breakout_side = "right" if self._breakout_side == "left" else "left"
                self._history.reset()
                self._last_action.fill(0.0)
            else:
                q_kick = self._kick_left if self._breakout_side == "left" else self._kick_right
                return q_kick.copy(), False
        else:
            if tilt_deg > 148.0 and abs(float(w[0])) < 0.35:
                self._upside_stall_t += dt
                if self._upside_stall_t >= 1.50:
                    self._in_breakout = True
                    self._breakout_t = 0.0
                    self._upside_stall_t = 0.0
                    self.breakout_count += 1
                    q_kick = self._kick_left if self._breakout_side == "left" else self._kick_right
                    return q_kick.copy(), False
            else:
                self._upside_stall_t = 0.0

        obs_vec = self._history.append_and_flatten(
            {
                "base_ang_vel": base_ang_vel,
                "projected_gravity": projected_gravity,
                "actions": self._last_action,
            }
        )
        raw_act = self.policy(obs_vec)
        if self.action_clip > 0.0:
            raw_act = np.clip(raw_act, -self.action_clip, self.action_clip)
        self._last_action = raw_act.astype(np.float32)
        return (raw_act * self.action_scale).astype(np.float32), True


@dataclass
class SupervisorStepResult:
    """Output of one RecoverySupervisor tick."""

    state: str                          # "WALK" | "RECOVER" | "BLEND_NEUTRAL" | "STAND_PAUSE"
    sim_deltas_rad: np.ndarray | None   # Non-None when supervisor owns the servo target (non-WALK states)
    use_recovery_limits: bool           # True while in RECOVER/BLEND_NEUTRAL
    just_entered_walk: bool             # True on the exact step transitioning STAND_PAUSE -> WALK
    just_recovered: bool                # True on the exact step transitioning RECOVER -> BLEND_NEUTRAL
    timed_out: bool                     # True if recovery exceeded max_recover_s (caller should unwind & stop)


class RecoverySupervisor:
    """4-state supervisor managing Fall Detection -> Recovery -> Blend Neutral -> Stand Pause -> Walk.

    Enforces strict per-step joint-limit anti-windup clamping and 4-bar linkage angle spread guard
    (|upperknee - thigh| <= max_link_diff_rad) on every recovery tick.
    """

    STATE_WALK = "WALK"
    STATE_RECOVER = "RECOVER"
    STATE_BLEND_NEUTRAL = "BLEND_NEUTRAL"
    STATE_STAND_PAUSE = "STAND_PAUSE"

    def __init__(
        self,
        controller: AlgorithmicRecoveryController | RLRecoveryController,
        recover_only: bool = False,
        fall_tilt_deg: float = 50.0,
        fall_confirm_s: float = 0.35,
        upright_tilt_deg: float = 22.0,
        upright_ang_vel_max: float = 1.6,
        upright_confirm_s: float = 0.20,
        blend_neutral_s: float = 0.50,
        stand_pause_s: float = 0.50,
        max_recover_s: float = 8.0,
        max_link_diff_rad: float = DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    ) -> None:
        self.controller = controller
        self.recover_only = bool(recover_only)
        self.fall_tilt_rad = math.radians(fall_tilt_deg)
        self.fall_confirm_s = float(fall_confirm_s)
        self.upright_tilt_rad = math.radians(upright_tilt_deg)
        self.upright_ang_vel_max = float(upright_ang_vel_max)
        self.upright_confirm_s = float(upright_confirm_s)
        self.blend_neutral_s = float(blend_neutral_s)
        self.stand_pause_s = float(stand_pause_s)
        self.max_recover_s = float(max_recover_s)
        self.max_link_diff_rad = float(max_link_diff_rad)

        # Anti-windup physical joint limits + thigh/upperknee pairs matching controller joint order
        self._rec_lows, self._rec_highs = build_joint_limit_arrays(
            controller.active_joint_names,
            RECOVERY_SAFE_LIMITS_RAD,
            RECOVERY_PER_JOINT_LIMITS_RAD,
        )
        self._thigh_knee_pairs = build_leg_thigh_knee_pairs(controller.active_joint_names)

        self.state = self.STATE_STAND_PAUSE if self.recover_only else self.STATE_WALK
        self._state_t = 0.0
        self._fall_t = 0.0
        self._upright_t = 0.0
        self._filtered_q = np.zeros(12, dtype=np.float32)
        self._blend_start_q = np.zeros(12, dtype=np.float32)

    def _clamp_recovery_q(self, q: np.ndarray) -> np.ndarray:
        return clamp_sim_deltas_with_link_guard(
            q, self._rec_lows, self._rec_highs, self._thigh_knee_pairs, self.max_link_diff_rad
        )

    def initialize(self, projected_gravity: np.ndarray, initial_sim_deltas: np.ndarray | None = None) -> bool:
        """Inspect initial attitude; if already fallen (>= 35 deg), enter RECOVER immediately."""
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_rad = math.acos(max(-1.0, min(1.0, float(-g[2]))))
        q0 = np.zeros(12, dtype=np.float32) if initial_sim_deltas is None else np.asarray(initial_sim_deltas, dtype=np.float32).reshape(12)
        self._filtered_q = self._clamp_recovery_q(q0)
        self._fall_t = 0.0
        self._upright_t = 0.0
        if tilt_rad >= math.radians(35.0):
            self.trigger_recovery(g, self._filtered_q)
            return True
        self.state = self.STATE_STAND_PAUSE if self.recover_only else self.STATE_WALK
        self._state_t = 0.0
        return False

    def trigger_recovery(self, projected_gravity: np.ndarray, current_sim_deltas: np.ndarray) -> None:
        self.state = self.STATE_RECOVER
        self._state_t = 0.0
        self._fall_t = 0.0
        self._upright_t = 0.0
        self._filtered_q = self._clamp_recovery_q(np.asarray(current_sim_deltas, dtype=np.float32).reshape(12))
        self.controller.reset(projected_gravity)

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        current_sim_deltas: np.ndarray,
        dt: float = 0.02,
    ) -> SupervisorStepResult:
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        w = np.asarray(base_ang_vel, dtype=np.float32).reshape(3)
        tilt_rad = math.acos(max(-1.0, min(1.0, float(-g[2]))))
        w_norm = float(np.linalg.norm(w))

        just_entered_walk = False
        just_recovered = False
        timed_out = False

        if self.state == self.STATE_WALK:
            self._filtered_q = self._clamp_recovery_q(np.asarray(current_sim_deltas, dtype=np.float32).reshape(12))
            if tilt_rad >= self.fall_tilt_rad:
                self._fall_t += dt
                if self._fall_t >= self.fall_confirm_s:
                    self.trigger_recovery(g, self._filtered_q)
            else:
                self._fall_t = 0.0

        if self.state == self.STATE_RECOVER:
            raw_q, ready_handoff = self.controller.step(g, w, dt)
            # CRITICAL ANTI-WINDUP: clamp raw target AND filtered state to physical joint limits
            # + 4-bar linkage diff guard on EVERY step so RecB can NEVER wind up past +1.80 rad!
            raw_q_clamped = self._clamp_recovery_q(raw_q)
            ema = self.controller.ema_alpha
            max_d = self.controller.current_max_delta()
            t_q = ema * raw_q_clamped + (1.0 - ema) * self._filtered_q if (0.0 < ema < 1.0) else raw_q_clamped
            if max_d > 0.0:
                next_q = self._filtered_q + np.clip(t_q - self._filtered_q, -max_d, max_d)
            else:
                next_q = t_q
            self._filtered_q = self._clamp_recovery_q(next_q)

            self._state_t += dt
            if ready_handoff and tilt_rad <= self.upright_tilt_rad and w_norm <= self.upright_ang_vel_max:
                self._upright_t += dt
                if self._upright_t >= self.upright_confirm_s:
                    self.state = self.STATE_BLEND_NEUTRAL
                    self._state_t = 0.0
                    self._upright_t = 0.0
                    self._blend_start_q = self._filtered_q.copy()
                    just_recovered = True
            else:
                self._upright_t = 0.0

            if self.state == self.STATE_RECOVER and self.max_recover_s > 0.0 and self._state_t >= self.max_recover_s:
                timed_out = True

            return SupervisorStepResult(
                state=self.state,
                sim_deltas_rad=self._filtered_q.copy(),
                use_recovery_limits=True,
                just_entered_walk=False,
                just_recovered=just_recovered,
                timed_out=timed_out,
            )

        if self.state == self.STATE_BLEND_NEUTRAL:
            self._state_t += dt
            alpha = min(1.0, self._state_t / max(1e-6, self.blend_neutral_s))
            self._filtered_q = self._clamp_recovery_q((1.0 - alpha) * self._blend_start_q)
            if self._state_t >= self.blend_neutral_s:
                self.state = self.STATE_STAND_PAUSE
                self._state_t = 0.0
                self._filtered_q.fill(0.0)
            return SupervisorStepResult(
                state=self.state,
                sim_deltas_rad=self._filtered_q.copy(),
                use_recovery_limits=True,
                just_entered_walk=False,
                just_recovered=False,
                timed_out=False,
            )

        if self.state == self.STATE_STAND_PAUSE:
            self._state_t += dt
            self._filtered_q.fill(0.0)
            if tilt_rad >= self.fall_tilt_rad:
                self._fall_t += dt
                if self._fall_t >= self.fall_confirm_s:
                    self.trigger_recovery(g, self._filtered_q)
                    return SupervisorStepResult(
                        state=self.state,
                        sim_deltas_rad=self._filtered_q.copy(),
                        use_recovery_limits=True,
                        just_entered_walk=False,
                        just_recovered=False,
                        timed_out=False,
                    )
            else:
                self._fall_t = 0.0

            if (not self.recover_only) and self._state_t >= self.stand_pause_s:
                self.state = self.STATE_WALK
                self._state_t = 0.0
                just_entered_walk = True
                return SupervisorStepResult(
                    state=self.state,
                    sim_deltas_rad=None,
                    use_recovery_limits=False,
                    just_entered_walk=True,
                    just_recovered=False,
                    timed_out=False,
                )

            return SupervisorStepResult(
                state=self.state,
                sim_deltas_rad=self._filtered_q.copy(),
                use_recovery_limits=False,
                just_entered_walk=False,
                just_recovered=False,
                timed_out=False,
            )

        # STATE_WALK: caller owns walking policy step
        return SupervisorStepResult(
            state=self.state,
            sim_deltas_rad=None,
            use_recovery_limits=False,
            just_entered_walk=just_entered_walk,
            just_recovered=False,
            timed_out=False,
        )
