"""Pure-NumPy Fall Recovery controllers & Walk<->Recovery supervisor for Raspberry Pi 5.

Zero PyTorch / Isaac Lab dependencies (runs in < 0.2 ms at 50 Hz on Pi 5 Python 3.13).

Provides two mutually selectable recovery backends that both hand off cleanly through
a 0.6 s smooth neutral blend + 0.5 s calm standing pause into the trained walking policy:
  1. AlgorithmicRecoveryController ("algo", non-RL):
       IMU downhill sign(g_y) auto-mirroring + UPSIDE_TIP pre-phase + 10-knot piecewise-linear
       singularity-free trajectory + retry guard. Safest option for initial real-robot tests.
  2. RLRecoveryController ("recB", RL):
       Exported RecB strict 4-bar linkage margin MLP policy (`printpupper_recB_strict_linkage.npz`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rl.policy_numpy import NumpyMLPPolicy, TermMajorHistoryBuffer


class AlgorithmicRecoveryController:
    """Pure algorithmic (non-RL) IMU-driven self-righting controller (exact NumPy port).

    Uses only IMU projected_gravity to pick downhill roll direction and retry if needed.
    All 10 waypoints stay on the singularity-free 4-bar linkage diagonal and end at 0.0 rad.
    """

    def __init__(self, active_joint_names: List[str], speed_scale: float = 1.0) -> None:
        if len(active_joint_names) != 12:
            raise ValueError(f"Expected 12 active joints, got {len(active_joint_names)}")
        self.active_joint_names = list(active_joint_names)
        self.speed_scale = float(np.clip(speed_scale, 0.35, 1.25))
        self.ema_alpha = 0.50
        self.max_delta_per_step = 0.10 * min(1.0, self.speed_scale)

        idx = {n: i for i, n in enumerate(self.active_joint_names)}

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

        self.p_tip_l = make_pose(
            (+1.55, +1.75, +1.78),
            (-0.55, +1.75, +1.78),
            (+1.45, +1.75, +1.78),
            (+0.20, +1.25, +1.60),
        )
        self.p_tip_r = mirror_lr(self.p_tip_l)

        keyframes_l = [
            (0.00, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
            (0.40, make_pose((+1.38, +1.70, +1.74), (-0.55, +1.65, +1.74), (+1.16, +1.65, +1.74), (+0.30, +1.20, +1.55))),
            (0.62, make_pose((+0.60, +1.75, +1.78), (-0.55, +1.10, +1.65), (+0.30, +1.70, +1.78), (+1.20, +1.00, +1.65))),
            (0.84, make_pose((-0.20, +1.75, +1.78), (-0.55, +0.75, +1.45), (+0.20, +1.30, +1.75), (+1.25, +0.95, +1.70))),
            (1.06, make_pose((-0.55, +1.75, +1.78), (-0.55, +0.85, +1.05), (+1.08, +0.88, +1.45), (+0.30, +0.95, +1.60))),
            (1.28, make_pose((-0.55, +1.75, +1.78), (+0.25, +0.35, +0.20), (+0.72, +0.12, +0.65), (+0.00, +0.50, +1.00))),
            (1.50, make_pose((-0.55, +1.75, +1.78), (+0.78, -0.45, -0.60), (+1.02, -0.22, +0.28), (+0.75, +0.08, +0.15))),
            (1.75, make_pose((+0.00, +1.10, +1.45), (+0.05, -0.22, -0.10), (+0.12, -0.18, -0.10), (+0.08, +0.00, -0.12))),
            (2.05, make_pose((+0.15, +0.28, +0.75), (+0.00, -0.02, +0.02), (+0.00, +0.00, -0.02), (+0.00, +0.00, -0.05))),
            (2.35, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
        ]
        self.t_knots = np.array([t for t, _ in keyframes_l], dtype=np.float32)
        self.q_l = np.stack([q for _, q in keyframes_l], axis=0)
        self.q_r = np.stack([mirror_lr(q) for _, q in keyframes_l], axis=0)
        self.t_end = float(self.t_knots[-1])

        self.in_tip = False
        self.tip_t = 0.0
        self.t_sched = 0.0
        self.mirror = False
        self.retry_count = 0

    def reset(self, projected_gravity: np.ndarray) -> None:
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        self.in_tip = tilt_deg >= 135.0
        self.tip_t = 0.0
        self.t_sched = self.t_end if tilt_deg < 45.0 else 0.0
        self.mirror = bool(g[1] < 0.0)
        self.retry_count = 0

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        dt: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        del base_ang_vel
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        dt_eff = float(dt) * self.speed_scale

        # Phase 0 (UPSIDE_TIP): kick legs asymmetrically to roll off flat back onto side
        if self.in_tip:
            self.tip_t += dt_eff
            if self.tip_t >= 0.42 or (self.tip_t >= 0.28 and tilt_deg < 152.0):
                if abs(float(g[1])) > 0.15:
                    self.mirror = bool(g[1] < 0.0)
                self.t_sched = 0.40
                self.in_tip = False

        if self.in_tip:
            q_tgt = self.p_tip_r if self.mirror else self.p_tip_l
        else:
            t_c = max(0.0, min(self.t_end, self.t_sched))
            idx_hi = int(np.searchsorted(self.t_knots, t_c, side="right"))
            idx_hi = max(1, min(len(self.t_knots) - 1, idx_hi))
            idx_lo = idx_hi - 1
            t0 = float(self.t_knots[idx_lo])
            t1 = float(self.t_knots[idx_hi])
            alpha = (t_c - t0) / max(1e-6, t1 - t0)
            q_table = self.q_r if self.mirror else self.q_l
            q_tgt = (1.0 - alpha) * q_table[idx_lo] + alpha * q_table[idx_hi]
            self.t_sched += dt_eff

            # Retry from start if still tilted after completing schedule
            if self.t_sched >= self.t_end + 0.30 and tilt_deg > 30.0:
                self.mirror = bool(g[1] < 0.0)
                self.in_tip = tilt_deg >= 135.0
                self.tip_t = 0.0
                self.t_sched = 0.0
                self.retry_count += 1

        ready_for_handoff = (not self.in_tip) and (self.t_sched >= 2.15)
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

    def reset(self, projected_gravity: np.ndarray) -> None:
        del projected_gravity
        self._history.reset()
        self._last_action.fill(0.0)

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        dt: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        del dt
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
    timed_out: bool                     # True if recovery exceeded max_recover_s (caller should E-STOP)


class RecoverySupervisor:
    """4-state supervisor managing Fall Detection -> Recovery -> Blend Neutral -> Stand Pause -> Walk."""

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
        upright_tilt_deg: float = 20.0,
        upright_ang_vel_max: float = 1.2,
        upright_confirm_s: float = 0.30,
        blend_neutral_s: float = 0.60,
        stand_pause_s: float = 0.50,
        max_recover_s: float = 8.0,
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

        self.state = self.STATE_STAND_PAUSE if self.recover_only else self.STATE_WALK
        self._state_t = 0.0
        self._fall_t = 0.0
        self._upright_t = 0.0
        self._filtered_q = np.zeros(12, dtype=np.float32)
        self._blend_start_q = np.zeros(12, dtype=np.float32)

    def initialize(self, projected_gravity: np.ndarray, initial_sim_deltas: np.ndarray | None = None) -> bool:
        """Inspect initial attitude; if already fallen (>= 35 deg), enter RECOVER immediately."""
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_rad = math.acos(max(-1.0, min(1.0, float(-g[2]))))
        q0 = np.zeros(12, dtype=np.float32) if initial_sim_deltas is None else np.asarray(initial_sim_deltas, dtype=np.float32).reshape(12)
        self._filtered_q = q0.copy()
        self._fall_t = 0.0
        self._upright_t = 0.0
        if tilt_rad >= math.radians(35.0):
            self.trigger_recovery(g, q0)
            return True
        self.state = self.STATE_STAND_PAUSE if self.recover_only else self.STATE_WALK
        self._state_t = 0.0
        return False

    def trigger_recovery(self, projected_gravity: np.ndarray, current_sim_deltas: np.ndarray) -> None:
        self.state = self.STATE_RECOVER
        self._state_t = 0.0
        self._fall_t = 0.0
        self._upright_t = 0.0
        self._filtered_q = np.asarray(current_sim_deltas, dtype=np.float32).reshape(12).copy()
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
            self._filtered_q = np.asarray(current_sim_deltas, dtype=np.float32).reshape(12).copy()
            if tilt_rad >= self.fall_tilt_rad:
                self._fall_t += dt
                if self._fall_t >= self.fall_confirm_s:
                    self.trigger_recovery(g, self._filtered_q)
            else:
                self._fall_t = 0.0

        if self.state == self.STATE_RECOVER:
            raw_q, ready_handoff = self.controller.step(g, w, dt)
            ema = self.controller.ema_alpha
            max_d = self.controller.max_delta_per_step
            t_q = ema * raw_q + (1.0 - ema) * self._filtered_q if (0.0 < ema < 1.0) else raw_q
            if max_d > 0.0:
                self._filtered_q = self._filtered_q + np.clip(t_q - self._filtered_q, -max_d, max_d)
            else:
                self._filtered_q = t_q.astype(np.float32)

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
            self._filtered_q = ((1.0 - alpha) * self._blend_start_q).astype(np.float32)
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
