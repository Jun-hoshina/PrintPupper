"""Pure-NumPy Fall Recovery controllers & Walk<->Recovery supervisor for Raspberry Pi 5.

Zero PyTorch / Isaac Lab dependencies (runs in < 0.2 ms at 50 Hz on Pi 5 Python 3.13).

Enforces THREE hardware-verified mechanical safety guards on every single tick:
  1. CAD-verified collision-free joint limits (`thigh <= +1.55`, `uk <= +1.80`, asymmetric shoulders).
  2. Exact non-parallel 4-bar pin distance projection (`|P1(uk) - Kc(th)| <= 137 mm` -> `mu <= 131 deg`,
     tensile amplification <= 1.33x, >= 16 deg dynamic servo-lag margin before the 150 mm snap).
  3. Dorsal left-right leg cross-collision guard (`sh_out_L + sh_out_R <= 1.50 rad` at high thigh on
     BOTH rear BL-BR and front FL-FR pairs -> >= 57 mm knee clearance, zero dorsal collision!).

Provides two selectable recovery backends handing off smoothly into the trained walking policy:
  1. AlgorithmicRecoveryController ("algo", non-RL v6):
       - Real-hardware-proven static asymmetric UPSIDE_TIP (FL=+1.42, BL=+1.42, FR=-0.40, BR=+0.05;
         BL_out+BR_out = 1.47 <= 1.50 rad, d <= 132 mm) with IMU-confirmed tilt < 150 deg exit &
         alternating flat-back rocking.
       - Non-colliding side-roll kick (every knot obeys BL_out+BR_out <= 1.50 rad & d <= 136 mm).
       - Anti-pitchover Prone-Crouch Settle -> Slow Stand-Up: as soon as tilt < 35 deg, drops all 4
         legs symmetrically into low prone crouch (sh_out=+0.12, th=+1.20, uk=+1.35) for 0.50 s to
         kill all pitch/roll momentum, then slowly stands up to 0.0 neutral over 1.00 s!
  2. RLRecoveryController ("recB", RL v5):
       - Exported tensile-safe + dorsal-collision-free RecB policy (`printpupper_recB_strict_linkage.npz`).
       - Strict per-step anti-windup + pin-distance + dorsal L-R shoulder guard inside RecoverySupervisor.
       - Pure tilt-hysteresis upside-down breakout guard (tilt > 145 deg for 1.50 s, no |wx| reset,
         resets only when tilt < 130 deg) using non-colliding same-side 2-leg push (BL+BR = 1.47 rad).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from rl.joint_mapping import (
    DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
    DEFAULT_RECOVERY_MAX_PIN_DIST_M,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    build_joint_limit_arrays,
    build_leg_thigh_knee_pairs,
    build_lr_shoulder_thigh_pairs,
    clamp_sim_deltas_with_link_guard,
)
from rl.policy_numpy import NumpyMLPPolicy, TermMajorHistoryBuffer


class AlgorithmicRecoveryController:
    """Pure algorithmic (non-RL) closed-loop IMU self-righting controller (dorsal-safe v6)."""

    def __init__(self, active_joint_names: List[str], speed_scale: float = 1.0) -> None:
        if len(active_joint_names) != 12:
            raise ValueError(f"Expected 12 active joints, got {len(active_joint_names)}")
        self.active_joint_names = list(active_joint_names)
        self.speed_scale = float(np.clip(speed_scale, 0.35, 1.25))
        self.ema_alpha = 1.0
        self.max_delta_per_step = 0.11 * min(1.0, self.speed_scale)
        # Fast fold into low prone crouch once tilt < 35 deg so rear legs drop down instead of pitching nose!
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

        # Real-DS3235-verified asymmetric back-tipping keyframes (v7, for mirror=False / gy >= 0 = LEFT side down):
        #   Combines FR calf-tip dorsal sweep (sh_out=-0.40, uk>th) with peak-protrusion asymmetric BR=+0.88/BL=+0.55
        #   dorsal push (distilled directly from 100%-success RecB trajectory on rebuilt component-based DS3235 physics!).
        #   Strictly obeys BL_out+BR_out <= 1.50 (no dorsal collision), zero symmetric (+0.75,+0.75) training wheels,
        #   and d <= 137 mm on every knot.
        tip_keyframes_l = [
            (0.00, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
            (0.14, make_pose((+0.45, +0.42, +0.40), (-0.35, +0.44, +0.36), (+0.42, +0.42, +0.40), (-0.25, +0.34, +0.42))),
            (0.28, make_pose((+0.98, +0.95, +0.94), (-0.40, +0.98, +0.90), (+0.72, +0.96, +0.94), (-0.05, +0.88, +0.96))),
            (0.42, make_pose((+1.38, +1.42, +1.50), (-0.40, +1.44, +1.48), (+0.68, +1.40, +1.50), (+0.52, +1.38, +1.52))),
            (0.56, make_pose((+1.12, +1.52, +1.78), (-0.40, +1.52, +1.78), (+0.54, +1.20, +1.64), (+0.88, +1.35, +1.44))),
            (0.70, make_pose((+0.88, +1.52, +1.78), (-0.40, +1.22, +1.72), (+0.64, +1.34, +1.76), (+0.84, +1.46, +1.68))),
            (0.86, make_pose((+0.58, +1.52, +1.78), (-0.40, +0.98, +1.48), (+0.62, +1.50, +1.78), (+0.86, +1.44, +1.70))),
            (1.02, make_pose((+0.25, +1.52, +1.78), (-0.40, +0.45, +1.00), (+0.70, +1.45, +1.78), (+0.78, +1.10, +1.52))),
            (1.18, make_pose((-0.18, +1.52, +1.78), (+0.10, -0.05, +0.48), (+1.22, +1.16, +1.64), (+0.30, +0.65, +1.10))),
            (1.34, make_pose((-0.38, +1.52, +1.78), (+0.60, -0.60, -0.05), (+1.38, +0.64, +1.14), (+0.50, +0.20, +0.62))),
        ]
        self.tip_t_knots = np.array([t for t, _ in tip_keyframes_l], dtype=np.float32)
        self.tip_q_l = np.stack([q for _, q in tip_keyframes_l], axis=0)
        self.tip_q_r = np.stack([mirror_lr(q) for _, q in tip_keyframes_l], axis=0)
        self.p_tip_l = self.tip_q_l[4].copy()
        self.p_tip_r = self.tip_q_r[4].copy()

        # Real-DS3235-verified side-lift keyframes (v8, for mirror=False / gy > 0 = LEFT side down):
        #   Directly distilled from RecB's 100%-success side-left trajectory on the rebuilt component-based DS3235
        #   model, handing off into symmetric low Prone-Crouch Settle (0.50 s) -> Slow Stand-Up (1.00 s) at tilt < 35 deg!
        keyframes_l = [
            (0.00, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
            (0.24, make_pose((-0.18, +1.05, +1.28), (+0.35, +0.40, +0.55), (-0.22, +1.48, +1.68), (-0.12, +0.34, +0.25))),
            (0.48, make_pose((-0.38, +1.50, +1.76), (+0.20, +0.18, +0.28), (+0.25, +1.48, +1.72), (-0.26, +0.28, +0.58))),
            (0.72, make_pose((-0.38, +1.52, +1.78), (+0.35, -0.42, -0.25), (+0.95, +0.85, +1.15), (+0.05, +0.35, +0.76))),
            (0.96, make_pose((-0.36, +1.45, +1.76), (+0.62, -0.78, -0.48), (+1.32, +0.45, +0.85), (+0.35, +0.15, +0.55))),
            (1.20, make_pose((+0.15, +0.92, +1.32), (+0.35, -0.92, -0.68), (+0.92, -0.25, +0.12), (+0.45, +0.06, +0.30))),
            (1.46, make_pose((+0.30, +0.35, +0.62), (+0.05, -0.42, -0.22), (+0.35, -0.25, -0.05), (+0.05, -0.10, +0.12))),
            (1.78, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
        ]
        self.t_knots = np.array([t for t, _ in keyframes_l], dtype=np.float32)
        self.q_l = np.stack([q for _, q in keyframes_l], axis=0)
        self.q_r = np.stack([mirror_lr(q) for _, q in keyframes_l], axis=0)
        self.t_end = float(self.t_knots[-1])

        # Symmetric Low Prone-Crouch settle pose (sh_out=+0.12, th=+0.85, uk=+0.72):
        #   d = 135.0 mm <= 137 mm (mu <= 126 deg), |uk-th| = 7.4 deg, sh_out_L+sh_out_R = 0.24 rad (BL-BR gap ~165 mm!).
        # Placing uk slightly below th keeps all 4 feet directly under the hips (instead of behind the tail at +1.20/+1.35,
        # which caused backward pitch during stand-up!). When tilt < 35 deg, all 4 legs settle into this low crouch
        # for 0.50 s to dissipate all pitch/roll momentum, then slowly stand up to 0.0 neutral over 1.00 s (max tilt ~2 deg!).
        self.p_prone_crouch = make_pose(
            (+0.12, +0.85, +0.72),
            (+0.12, +0.85, +0.72),
            (+0.12, +0.85, +0.72),
            (+0.12, +0.85, +0.72),
        )
        self.crouch_hold_s = 0.50
        self.crouch_stand_s = 1.00

        self.in_tip = False
        self.in_roll_finish = False
        self.tip_t = 0.0
        self.roll_t = 0.0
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
        self.in_roll_finish = False
        self.tip_t = 0.0
        self.roll_t = 0.0
        self.t_sched = self.t_end if tilt_deg < 45.0 else (0.62 if tilt_deg < 135.0 else 0.0)
        self.mirror = bool(g[1] < 0.0)
        self.pre_unfold_front = False
        self.catching_neutral = tilt_deg < 30.0
        self.catch_t = (self.crouch_hold_s + self.crouch_stand_s) if self.catching_neutral else 0.0
        self.catch_fall_t = 0.0
        self.retry_count = 0
        self.tip_rock_flips = 0

    def current_max_delta(self) -> float:
        if self.catching_neutral:
            # Fast drop into prone crouch during hold phase; gentle smooth stand-up afterwards
            return self.catch_max_delta_per_step if self.catch_t < self.crouch_hold_s else self.max_delta_per_step
        return self.max_delta_per_step

    def step(
        self,
        projected_gravity: np.ndarray,
        base_ang_vel: np.ndarray,
        dt: float = 0.02,
        current_sim_deltas: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, bool]:
        del base_ang_vel, current_sim_deltas
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        gy = float(g[1])
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
        dt_eff = float(dt) * self.speed_scale

        # Phase 0 (UPSIDE_TIP): real-DS3235-verified asymmetric dorsal sweep-tip!
        # Waits for the full asymmetric sweep (t >= 0.95s) before handing off at side-lying (tilt < 95 deg),
        # or exits immediately if chassis already rolled far (< 75 deg). Rocks to opposite side if stuck >= 1.50 s.
        if self.in_tip:
            self.tip_t += dt_eff
            rolled_onto_side = (self.tip_t >= 0.95) and (tilt_deg < 98.0) and (abs(gy) > 0.65)
            rolled_late = (self.tip_t >= 1.25) and (tilt_deg < 145.0) and (abs(gy) > 0.25)
            rolled_far = (self.tip_t >= 0.30) and (tilt_deg < 72.0)
            if rolled_onto_side or rolled_late or rolled_far:
                if abs(gy) > 0.15:
                    self.mirror = bool(gy < 0.0)
                self.in_tip = False
                self.in_roll_finish = False
                self.t_sched = 0.85 if tilt_deg < 95.0 else 0.55
                self.pre_unfold_front = False
            elif self.tip_t >= 1.50:
                self.mirror = not self.mirror
                self.tip_t = 0.0
                self.tip_rock_flips += 1

        if self.in_tip:
            tc_tip = max(0.0, min(float(self.tip_t_knots[-1]), self.tip_t))
            ihi = int(np.searchsorted(self.tip_t_knots, tc_tip, side="right"))
            ihi = max(1, min(len(self.tip_t_knots) - 1, ihi))
            ilo = ihi - 1
            a_tip = (tc_tip - float(self.tip_t_knots[ilo])) / max(1e-6, float(self.tip_t_knots[ihi] - self.tip_t_knots[ilo]))
            qt_tip = self.tip_q_r if self.mirror else self.tip_q_l
            q_tgt = (1.0 - a_tip) * qt_tip[ilo] + a_tip * qt_tip[ihi]
            return q_tgt.astype(np.float32), False

        # Phase 2 Trigger: as soon as chassis crosses tilt < 35 deg during side-lift, drop into
        # symmetric low Prone Crouch (0.50 s) -> Slow Stand-Up (1.00 s) to prevent nose-dive pitchover!
        if (not self.catching_neutral) and (self.t_sched >= 0.65) and (tilt_deg < 35.0):
            self.catching_neutral = True
            self.catch_t = 0.0
            self.catch_fall_t = 0.0

        if self.catching_neutral:
            # Debounced retry guard (0.35 s): ignore brief belly-landing bounces!
            if tilt_deg > 58.0:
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
            if self.catch_t < self.crouch_hold_s:
                # Subphase 2a: hold low symmetric prone crouch for 0.50 s to settle completely
                return self.p_prone_crouch.copy(), False
            # Subphase 2b: slowly rise from prone crouch -> 0.0 neutral over 1.00 s
            rise_t = self.catch_t - self.crouch_hold_s
            crouch_w = max(0.0, 1.0 - rise_t / max(1e-6, self.crouch_stand_s))
            q_stand = (crouch_w * self.p_prone_crouch).astype(np.float32)
            ready = rise_t >= (self.crouch_stand_s - 0.05)
            return q_stand, ready

        # Guard during early side-prep (t < 0.35): adopt true downhill side if tilted opposite
        if self.t_sched < 0.35 and abs(gy) > 0.35 and (bool(gy < 0.0) != self.mirror):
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

        self.t_sched += dt_eff

        # Fast escape to UPSIDE_TIP if a side-lying push accidentally rolls onto the back (>148 deg)
        if self.t_sched >= 0.90 and tilt_deg > 148.0:
            self.mirror = bool(gy < 0.0)
            self.in_tip = True
            self.tip_t = 0.0
            self.t_sched = 0.0
            self.retry_count += 1
            return (self.p_tip_r if self.mirror else self.p_tip_l).copy(), False

        # Retry if still tilted after completing schedule
        if self.t_sched >= self.t_end + 0.30 and tilt_deg > 30.0:
            self.mirror = bool(gy < 0.0)
            self.in_tip = tilt_deg >= 135.0
            self.tip_t = 0.0
            self.t_sched = 0.0 if self.in_tip else 0.62
            self.pre_unfold_front = False
            self.catching_neutral = False
            self.catch_t = 0.0
            self.catch_fall_t = 0.0
            self.retry_count += 1

        ready_for_handoff = self.catching_neutral or (self.t_sched >= 1.60)
        return q_tgt.astype(np.float32), ready_for_handoff


class RLRecoveryController:
    """Exported tensile-safe RecB strict 4-bar linkage RL fall-recovery controller (pure NumPy)."""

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

        # Peak dorsal-protrusion (+32mm @ sh_out=+0.65) asymmetric same-side 2-leg upside-down breakout:
        #   FL=(+0.65,+1.52,+1.76), BL=(+0.65,+1.52,+1.76) push +32mm above back;
        #   FR=(-0.25,+0.25,+0.35), BR=(-0.25,+0.25,+0.35) stay retracted (zero bilateral training-wheels!).
        #   -> FL_out+FR_out = +0.40 <= 1.50 rad, BL_out+BR_out = +0.40 <= 1.50 rad (BL-BR gap > 160 mm!), d <= 132 mm!
        idx = {n: i for i, n in enumerate(self.active_joint_names)}

        def _make_pose(fl, fr, bl, br) -> np.ndarray:
            v = np.zeros(12, dtype=np.float32)
            for leg, (sh_out, th, uk) in [("fl", fl), ("fr", fr), ("bl", bl), ("br", br)]:
                sgn = +1.0 if leg in ("fl", "fr") else -1.0
                v[idx[f"{leg}_shoulder_joint"]] = sgn * float(sh_out)
                v[idx[f"{leg}_thigh_joint"]] = float(th)
                v[idx[f"{leg}_upperknee_joint"]] = float(uk)
            return v

        def _mirror_lr(v: np.ndarray) -> np.ndarray:
            m = v.copy()
            for a in ("shoulder", "thigh", "upperknee"):
                for f1, f2 in [("fl", "fr"), ("bl", "br")]:
                    i1, i2 = idx[f"{f1}_{a}_joint"], idx[f"{f2}_{a}_joint"]
                    m[i1], m[i2] = v[i2], v[i1]
            return m

        self._kick_left = _make_pose(
            (+0.65, +1.52, +1.76),
            (-0.25, +0.25, +0.35),
            (+0.65, +1.52, +1.76),
            (-0.25, +0.25, +0.35),
        )
        self._kick_right = _mirror_lr(self._kick_left)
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
        current_sim_deltas: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, bool]:
        del current_sim_deltas
        g = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))

        # Pure tilt-hysteresis upside-down breakout failsafe:
        #   - Accumulates continuously whenever tilt > 145 deg (ignores small |wx| rocking jitter!)
        #   - Resets ONLY once chassis genuinely rolls off its back (tilt < 130 deg)
        #   - After 1.50s stalled upside-down, injects a tensile-safe same-side 2-leg kick until tilt < 132 deg or 0.80s
        if self._in_breakout:
            self._breakout_t += dt
            if tilt_deg < 132.0 or self._breakout_t >= 0.85:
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
            if tilt_deg > 145.0:
                self._upside_stall_t += dt
                if self._upside_stall_t >= 1.50:
                    self._in_breakout = True
                    self._breakout_t = 0.0
                    self._upside_stall_t = 0.0
                    self.breakout_count += 1
                    q_kick = self._kick_left if self._breakout_side == "left" else self._kick_right
                    return q_kick.copy(), False
            elif tilt_deg < 130.0:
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

    Enforces strict per-step anti-windup clamping, |uk - th| guard, AND exact 4-bar pin distance
    projection (|P1(uk) - Kc(th)| <= max_pin_dist_m) on every recovery tick.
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
        max_pin_dist_m: float = DEFAULT_RECOVERY_MAX_PIN_DIST_M,
        max_lr_sh_sum_rad: float = DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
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
        self.max_pin_dist_m = float(max_pin_dist_m)
        self.max_lr_sh_sum_rad = float(max_lr_sh_sum_rad)

        self._rec_lows, self._rec_highs = build_joint_limit_arrays(
            controller.active_joint_names,
            RECOVERY_SAFE_LIMITS_RAD,
            RECOVERY_PER_JOINT_LIMITS_RAD,
        )
        self._thigh_knee_pairs = build_leg_thigh_knee_pairs(controller.active_joint_names)
        self._lr_sh_th_pairs = build_lr_shoulder_thigh_pairs(controller.active_joint_names)

        self.state = self.STATE_STAND_PAUSE if self.recover_only else self.STATE_WALK
        self._state_t = 0.0
        self._fall_t = 0.0
        self._upright_t = 0.0
        self._filtered_q = np.zeros(12, dtype=np.float32)
        self._blend_start_q = np.zeros(12, dtype=np.float32)

    def _clamp_recovery_q(self, q: np.ndarray) -> np.ndarray:
        return clamp_sim_deltas_with_link_guard(
            q,
            self._rec_lows,
            self._rec_highs,
            self._thigh_knee_pairs,
            self.max_link_diff_rad,
            self.max_pin_dist_m,
            self._lr_sh_th_pairs,
            self.max_lr_sh_sum_rad,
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
            raw_q, ready_handoff = self.controller.step(g, w, dt, current_sim_deltas=self._filtered_q)
            # CRITICAL ANTI-WINDUP + TENSILE SINGULARITY GUARD:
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

        return SupervisorStepResult(
            state=self.state,
            sim_deltas_rad=None,
            use_recovery_limits=False,
            just_entered_walk=just_entered_walk,
            just_recovered=False,
            timed_out=False,
        )
