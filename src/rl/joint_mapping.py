"""Mapping between Isaac Lab 12 active joints and PrintPupper HardwareInterface (3x4 array).

Because PrintPupper Sim2Real trains directly on the closed-loop 4-bar linkage model,
the policy outputs direct servo target offsets relative to the calibrated neutral pose
(src/ServoCalibration.py NEUTRAL_ANGLE_DEGREES) — bypassing extrapolation_unparallel_actuator_positions().

HardwareInterface matrix layout (shape 3x4):
  axis_index: 0=shoulder(abduction), 1=thigh(hip), 2=upperknee(knee servo)
  leg_index:  0=FR, 1=FL, 2=BR, 3=BL
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# HardwareInterface leg indices: FR=0, FL=1, BR=2, BL=3
LEG_TO_INDEX: Dict[str, int] = {"fr": 0, "fl": 1, "br": 2, "bl": 3}
AXIS_TO_INDEX: Dict[str, int] = {"shoulder": 0, "thigh": 1, "upperknee": 2}

# Ideal physical neutral angles (rad) corresponding to Isaac Lab joint_pos = 0.0.
# Passing this (NOT ServoParams.neutral_angles) into HardwareInterface.angle_to_pwmdutycycle()
# ensures angle_deviation = (DEFAULT - ServoCalibration.NEUTRAL + sim_delta) * multi,
# properly applying the per-servo calibration offsets from src/ServoCalibration.py.
DEFAULT_CALIB_REF_ANGLES_RAD: np.ndarray = np.deg2rad(
    np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [45.0, 45.0, 45.0, 45.0],
            [-45.0, -45.0, -45.0, -45.0],
        ],
        dtype=np.float64,
    )
)

# Geometrically derived signs mapping Isaac Lab joint delta (+rad) -> HardwareInterface angle delta (+rad)
# Verified against printpupper_clean.urdf + Kinematics.py + compute_unparallel_link_knee.py:
#   - shoulder: +outward on FL(+1)/FR(-1), +inward on BL(-1)/BR(+1)
#   - thigh:    +rad swings thigh BACKWARD (matches HardwareInterface axis 1 +)
#   - upperknee:+rad in URDF extends foot DOWN/BACKWARD, which is MINUS in HardwareInterface axis 2 (-1)
DEFAULT_SIM_TO_HW_SIGNS: Dict[str, float] = {
    "fl_shoulder_joint": +1.0,
    "fr_shoulder_joint": -1.0,
    "bl_shoulder_joint": -1.0,
    "br_shoulder_joint": +1.0,
    "fl_thigh_joint": +1.0,
    "fr_thigh_joint": +1.0,
    "bl_thigh_joint": +1.0,
    "br_thigh_joint": +1.0,
    "fl_upperknee_joint": -1.0,
    "fr_upperknee_joint": -1.0,
    "bl_upperknee_joint": -1.0,
    "br_upperknee_joint": -1.0,
}

DEFAULT_SAFE_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "shoulder": (-0.45, 0.45),
    "thigh": (-0.80, 0.80),
    "upperknee": (-0.80, 0.80),
}

# CAD + real-hardware verified inward shoulder bounds for walking (prevents BL/BR hitting base_link at +21 deg):
WALK_PER_JOINT_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "fl_shoulder_joint": (-0.40, 0.45),
    "fr_shoulder_joint": (-0.40, 0.45),
    "bl_shoulder_joint": (-0.45, 0.30),
    "br_shoulder_joint": (-0.45, 0.30),
}

# Collision-free AND tensile-singularity-safe limits used ONLY during fall recovery:
#   - fl/fr_shoulder: [-0.40, +1.45] rad (-22.9..+83.1 deg; clears -27d inward & +87d outward base hits)
#   - bl/br_shoulder: [-1.45, +0.30] rad (-83.1..+17.2 deg; clears +21d BL/BR inward base hit)
#   - thigh:          [-0.95, +1.55] rad (-54.4..+88.8 deg; strong +91mm reach while uk leads thigh!)
#   - upperknee:      [-0.90, +1.80] rad (-51.6..+103.1 deg; clears -60d thigh-servo stop & gives >=20 deg lag margin!)
RECOVERY_SAFE_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "shoulder": (-1.45, 1.45),
    "thigh": (-0.95, 1.55),
    "upperknee": (-0.90, 1.80),
}

RECOVERY_PER_JOINT_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "fl_shoulder_joint": (-0.40, 1.45),
    "fr_shoulder_joint": (-0.40, 1.45),
    "bl_shoulder_joint": (-1.45, 0.30),
    "br_shoulder_joint": (-1.45, 0.30),
}

# Maximum allowed |upperknee - thigh| spread [rad] during recovery (~0.48 rad = 27.5 deg).
DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD: float = 0.48

# Exact PrintPupper v0.2 non-parallel 4-bar planar geometry (m, shoulder frame XZ):
#   thigh shaft -> upperknee shaft offset: (-0.005, -0.025) m (25.5 mm offset!)
#   thigh -> calf pin vector (at th=0):    (-0.07797, -0.07760) m (L_th = 110.0 mm)
#   upperknee -> lowerknee pin (at uk=0):  (+0.03528, -0.03543) m (L_uk = 50.0 mm)
#   closed-loop link lengths: r_calf = 60.0 mm, r_lowerknee = 90.0 mm -> max geometric reach = 150.0 mm.
# Enforcing pin distance |P1(uk) - Kc(th)| <= 137.0 mm guarantees mu <= 131 deg (tensile force <= 1.33x)
# and >= 16 deg dynamic servo-lag margin before the 150 mm snap singularity, protecting 3D-printed lowerknee!
FOURBAR_OFFSET_XZ_M: Tuple[float, float] = (-0.005, -0.025)
FOURBAR_THIGH_VEC_XZ_M: Tuple[float, float] = (-0.077966, -0.077597)
FOURBAR_UKNEE_VEC_XZ_M: Tuple[float, float] = (0.035283, -0.035428)
DEFAULT_RECOVERY_MAX_PIN_DIST_M: float = 0.137
DEFAULT_RECOVERY_MIN_PIN_DIST_M: float = 0.058

# Dorsal left-right leg cross-collision guard:
# At high thigh (th > +0.80 rad), each knee rises up to +80 mm ABOVE the shoulder axis, so swinging
# BOTH left and right shoulders outward (sh_out > 0) drives both knees inward across Y=0 to collide!
# Enforcing sh_out_L + sh_out_R <= 1.50 rad (smoothly ramped over min(th_L, th_R) in [0.55, 0.80] rad)
# guarantees >= 57 mm center-to-center knee clearance (symmetric 0.75+0.75 -> 57 mm, asym 1.45+0.05 -> 65 mm)
# on BOTH rear (BL-BR) and front (FL-FR) pairs.
DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD: float = 1.50
DORSAL_THIGH_RAMP_LO_RAD: float = 0.55
DORSAL_THIGH_RAMP_HI_RAD: float = 0.80


def compute_4bar_pin_distance_m(th: float, uk: float) -> float:
    """Exact 2D XZ distance |P1(uk) - Kc(th)| [m] between calf pivot and lowerknee pivot."""
    ct, st = float(np.cos(th)), float(np.sin(th))
    cu, su = float(np.cos(uk)), float(np.sin(uk))
    tx, tz = FOURBAR_THIGH_VEC_XZ_M
    ux, uz = FOURBAR_UKNEE_VEC_XZ_M
    ox, oz = FOURBAR_OFFSET_XZ_M
    # Ry(angle) on (x, z): x' = x*c + z*s, z' = -x*s + z*c
    ax = tx * ct + tz * st
    az = -tx * st + tz * ct
    bx = ox + ux * cu + uz * su
    bz = oz - ux * su + uz * cu
    return float(np.hypot(bx - ax, bz - az))


def project_4bar_pin_distance(
    th: float,
    uk: float,
    th_lo: float,
    th_hi: float,
    uk_lo: float,
    uk_hi: float,
    max_pin_dist_m: float = DEFAULT_RECOVERY_MAX_PIN_DIST_M,
    min_pin_dist_m: float = DEFAULT_RECOVERY_MIN_PIN_DIST_M,
) -> Tuple[float, float]:
    """Project (th, uk) into the tensile-safe 4-bar pin-distance envelope [min_pin_dist_m, max_pin_dist_m].

    Uses fast damped gradient projection along exact analytic partials (dd/dth, dd/duk),
    strictly respecting [th_lo, th_hi] and [uk_lo, uk_hi]. Converges in <= 6 tiny iterations (< 10 us).
    """
    th = max(th_lo, min(th_hi, float(th)))
    uk = max(uk_lo, min(uk_hi, float(uk)))
    tx, tz = FOURBAR_THIGH_VEC_XZ_M
    ux, uz = FOURBAR_UKNEE_VEC_XZ_M
    ox, oz = FOURBAR_OFFSET_XZ_M

    for _ in range(8):
        ct, st = float(np.cos(th)), float(np.sin(th))
        cu, su = float(np.cos(uk)), float(np.sin(uk))
        ax = tx * ct + tz * st
        az = -tx * st + tz * ct
        bx = ox + ux * cu + uz * su
        bz = oz - ux * su + uz * cu
        dx, dz = bx - ax, bz - az
        d = float(np.hypot(dx, dz))
        if min_pin_dist_m <= d <= max_pin_dist_m or d < 1e-6:
            break
        # Analytic derivatives of A(th) and B(uk):
        # dA/dth = (az, -ax), dB/duk = (bz - oz, -(bx - ox))
        dax_dth, daz_dth = az, -ax
        dbx_duk, dbz_duk = (bz - oz), -(bx - ox)
        dd_dth = -(dx * dax_dth + dz * daz_dth) / d
        dd_duk = +(dx * dbx_duk + dz * dbz_duk) / d
        err = (d - max_pin_dist_m) if d > max_pin_dist_m else (d - min_pin_dist_m)
        g_norm_sq = dd_dth * dd_dth + dd_duk * dd_duk
        if g_norm_sq < 1e-10:
            break
        # Prefer moving uk first (lighter knee crank) + th together along minimum-norm projection
        step = 1.05 * err / g_norm_sq
        th = max(th_lo, min(th_hi, th - step * dd_dth))
        uk = max(uk_lo, min(uk_hi, uk - step * dd_duk))
    return th, uk


def build_joint_limit_arrays(
    joint_names: List[str],
    limits_rad: Dict[str, Tuple[float, float]],
    per_joint_limits_rad: Dict[str, Tuple[float, float]] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lows, highs) float32 arrays of shape (12,) matching `joint_names` order."""
    lows = np.zeros(len(joint_names), dtype=np.float32)
    highs = np.zeros(len(joint_names), dtype=np.float32)
    for i, name in enumerate(joint_names):
        _, axis = parse_joint_name(name)
        if per_joint_limits_rad and name in per_joint_limits_rad:
            lo, hi = per_joint_limits_rad[name]
        else:
            lo, hi = limits_rad[axis]
        lows[i] = float(lo)
        highs[i] = float(hi)
    return lows, highs


def build_leg_thigh_knee_pairs(joint_names: List[str]) -> List[Tuple[int, int]]:
    """Return list of (thigh_idx, upperknee_idx) pairs for all 4 legs."""
    idx = {n: i for i, n in enumerate(joint_names)}
    pairs: List[Tuple[int, int]] = []
    for leg in ("fl", "fr", "bl", "br"):
        th_name = f"{leg}_thigh_joint"
        uk_name = f"{leg}_upperknee_joint"
        if th_name in idx and uk_name in idx:
            pairs.append((idx[th_name], idx[uk_name]))
    return pairs


def build_lr_shoulder_thigh_pairs(joint_names: List[str]) -> List[Tuple[int, int, int, int, float]]:
    """Return (sh_L_idx, sh_R_idx, th_L_idx, th_R_idx, outward_sign) for (fl,fr) and (bl,br)."""
    idx = {n: i for i, n in enumerate(joint_names)}
    pairs: List[Tuple[int, int, int, int, float]] = []
    for leg_l, leg_r, sgn in (("fl", "fr", +1.0), ("bl", "br", -1.0)):
        keys = (f"{leg_l}_shoulder_joint", f"{leg_r}_shoulder_joint", f"{leg_l}_thigh_joint", f"{leg_r}_thigh_joint")
        if all(k in idx for k in keys):
            pairs.append((idx[keys[0]], idx[keys[1]], idx[keys[2]], idx[keys[3]], sgn))
    return pairs


def compute_lr_knee_gap_m(sim_deltas_rad: np.ndarray, joint_names: List[str]) -> Tuple[float, float]:
    """Return (fl_fr_knee_dist_m, bl_br_knee_dist_m) 3D center-to-center knee distances in body frame."""
    q = np.asarray(sim_deltas_rad, dtype=np.float64).reshape(-1)
    idx = {n: i for i, n in enumerate(joint_names)}

    def _knee_pos_body(leg: str) -> np.ndarray:
        is_front = leg in ("fl", "fr")
        is_left = leg in ("fl", "bl")
        sgn_sh = +1.0 if is_front else -1.0
        sh_out = sgn_sh * float(q[idx[f"{leg}_shoulder_joint"]])
        th = float(q[idx[f"{leg}_thigh_joint"]])
        # Calf pivot in thigh frame rotated by Ry(th)
        tx, tz = FOURBAR_THIGH_VEC_XZ_M
        ct, st = float(np.cos(th)), float(np.sin(th))
        kx = tx * ct + tz * st
        kz = -tx * st + tz * ct
        # Shoulder-frame local position (hip_x_off + thigh_x_off, hip_y_off + knee_y_off, kz)
        x_sh = 0.067018 if is_front else -0.065582
        y_sh = +0.045682 if is_left else -0.044218
        x_th = 0.02365 if is_front else -0.04385
        y_off = 0.0325 + 0.016
        cs, ss = float(np.cos(sh_out)), float(np.sin(sh_out))
        y_loc = y_off * cs - kz * ss
        z_loc = y_off * ss + kz * cs
        y_b = y_sh + y_loc if is_left else y_sh - y_loc
        return np.array([x_sh + x_th + kx, y_b, 0.015 + z_loc], dtype=np.float64)

    fl_fr = float(np.linalg.norm(_knee_pos_body("fl") - _knee_pos_body("fr")))
    bl_br = float(np.linalg.norm(_knee_pos_body("bl") - _knee_pos_body("br")))
    return fl_fr, bl_br


def clamp_sim_deltas_with_link_guard(
    sim_deltas_rad: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    thigh_knee_pairs: List[Tuple[int, int]],
    max_link_diff_rad: float = 0.0,
    max_pin_dist_m: float = 0.0,
    lr_shoulder_thigh_pairs: List[Tuple[int, int, int, int, float]] | None = None,
    max_lr_sh_sum_rad: float = 0.0,
) -> np.ndarray:
    """Clip joint deltas to [lows, highs], enforce 4-bar |uk-th| & pin-distance guards, and prevent dorsal L-R leg cross-collision."""
    q = np.clip(np.asarray(sim_deltas_rad, dtype=np.float32), lows, highs).copy()
    if max_link_diff_rad > 0.0:
        for th_i, uk_i in thigh_knee_pairs:
            diff = float(q[uk_i] - q[th_i])
            if abs(diff) > max_link_diff_rad:
                mid = 0.5 * float(q[th_i] + q[uk_i])
                half = 0.5 * max_link_diff_rad
                if diff > 0.0:
                    q[th_i] = mid - half
                    q[uk_i] = mid + half
                else:
                    q[th_i] = mid + half
                    q[uk_i] = mid - half
        q = np.clip(q, lows, highs)
    if max_pin_dist_m > 0.0:
        for th_i, uk_i in thigh_knee_pairs:
            th_new, uk_new = project_4bar_pin_distance(
                float(q[th_i]),
                float(q[uk_i]),
                float(lows[th_i]),
                float(highs[th_i]),
                float(lows[uk_i]),
                float(highs[uk_i]),
                max_pin_dist_m=max_pin_dist_m,
            )
            q[th_i] = th_new
            q[uk_i] = uk_new
    if max_lr_sh_sum_rad > 0.0 and lr_shoulder_thigh_pairs:
        for sh_l, sh_r, th_l, th_r, sgn in lr_shoulder_thigh_pairs:
            min_th = min(float(q[th_l]), float(q[th_r]))
            if min_th <= DORSAL_THIGH_RAMP_LO_RAD:
                continue
            out_l = sgn * float(q[sh_l])
            out_r = sgn * float(q[sh_r])
            lo_out_l = min(sgn * float(lows[sh_l]), sgn * float(highs[sh_l]))
            hi_out_l = max(sgn * float(lows[sh_l]), sgn * float(highs[sh_l]))
            lo_out_r = min(sgn * float(lows[sh_r]), sgn * float(highs[sh_r]))
            hi_out_r = max(sgn * float(lows[sh_r]), sgn * float(highs[sh_r]))
            max_unconstrained = hi_out_l + hi_out_r
            ramp = min(1.0, (min_th - DORSAL_THIGH_RAMP_LO_RAD) / (DORSAL_THIGH_RAMP_HI_RAD - DORSAL_THIGH_RAMP_LO_RAD))
            cap = (1.0 - ramp) * max_unconstrained + ramp * max_lr_sh_sum_rad
            excess = (out_l + out_r) - cap
            if excess > 0.0:
                # Avoid BOTH (+0.75, +0.75) symmetric training wheels AND (+1.45, +0.05) flush retraction:
                # - If nearly symmetric & high, break symmetry cleanly to unilateral peak-protrusion push (+0.70)
                #   vs retracted opposite side (-0.15), eliminating bilateral training wheels!
                # - Otherwise subtract 50/50 preserving existing asymmetry & staying in the dorsal push band!
                if abs(out_l - out_r) < 0.08 and min(out_l, out_r) > 0.70 and cap >= 1.48:
                    new_l = max(lo_out_l, min(hi_out_l, 0.70))
                    new_r = max(lo_out_r, min(hi_out_r, min(-0.15, cap - new_l)))
                else:
                    new_l = max(lo_out_l, out_l - 0.5 * excess)
                    new_r = max(lo_out_r, out_r - 0.5 * excess)
                    rem = (new_l + new_r) - cap
                    if rem > 1e-6:
                        if new_l - lo_out_l > new_r - lo_out_r:
                            new_l = max(lo_out_l, new_l - rem)
                        else:
                            new_r = max(lo_out_r, new_r - rem)
                q[sh_l] = sgn * new_l
                q[sh_r] = sgn * new_r
    return q

SIGNS_OVERRIDE_PATH = Path(__file__).resolve().parent / "joint_signs.json"


def parse_joint_name(joint_name: str) -> Tuple[str, str]:
    """Return (leg, axis) from joint name like 'fl_upperknee_joint'."""
    parts = joint_name.split("_")
    if len(parts) < 3 or parts[0] not in LEG_TO_INDEX or parts[1] not in AXIS_TO_INDEX:
        raise ValueError(f"Unrecognized PrintPupper joint name: {joint_name}")
    return parts[0], parts[1]


def load_sim_to_hw_signs(path: Path = SIGNS_OVERRIDE_PATH) -> Dict[str, float]:
    signs = dict(DEFAULT_SIM_TO_HW_SIGNS)
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        for k, v in raw.items():
            if k in signs:
                signs[k] = float(v)
    return signs


@dataclass
class JointMapper:
    """Converts Isaac Lab 12D joint delta vector into HardwareInterface (3, 4) absolute angles."""

    joint_names: List[str]
    neutral_angles_rad: np.ndarray  # shape (3, 4) from ServoParams.neutral_angles
    sim_to_hw_signs: Dict[str, float]
    limits_rad: Dict[str, Tuple[float, float]]
    max_step_rad: float = 0.15      # Per-step (20ms @ 50Hz) rate limit (~7.5 rad/s < 9.0 rad/s servo max)
    per_joint_limits_rad: Dict[str, Tuple[float, float]] | None = None
    max_link_diff_rad: float = 0.0  # Optional |upperknee - thigh| guard [rad] (0 = disabled)
    max_pin_dist_m: float = 0.0     # Optional 4-bar pin distance guard |P1(uk)-Kc(th)| [m] (0 = disabled)
    max_lr_sh_sum_rad: float = 0.0  # Optional dorsal L-R shoulder sum cap at high thigh [rad] (0 = disabled)

    def __post_init__(self) -> None:
        if len(self.joint_names) != 12:
            raise ValueError(f"Expected 12 active joints, got {len(self.joint_names)}")
        self._coords: List[Tuple[int, int]] = []
        self._signs = np.zeros(12, dtype=np.float32)
        for i, name in enumerate(self.joint_names):
            leg, axis = parse_joint_name(name)
            self._coords.append((AXIS_TO_INDEX[axis], LEG_TO_INDEX[leg]))
            self._signs[i] = float(self.sim_to_hw_signs[name])
        self._lows, self._highs = build_joint_limit_arrays(
            self.joint_names, self.limits_rad, self.per_joint_limits_rad
        )
        self._thigh_knee_pairs = build_leg_thigh_knee_pairs(self.joint_names)
        self._lr_sh_th_pairs = build_lr_shoulder_thigh_pairs(self.joint_names)
        self._prev_sim_deltas = np.zeros(12, dtype=np.float32)

    def reset(self) -> None:
        self._prev_sim_deltas.fill(0.0)

    def set_prev_sim_deltas(self, sim_deltas_rad: np.ndarray) -> None:
        self._prev_sim_deltas = clamp_sim_deltas_with_link_guard(
            np.asarray(sim_deltas_rad, dtype=np.float32).reshape(12),
            self._lows,
            self._highs,
            self._thigh_knee_pairs,
            self.max_link_diff_rad,
            self.max_pin_dist_m,
            self._lr_sh_th_pairs,
            self.max_lr_sh_sum_rad,
        )

    def sim_deltas_to_hw_angles(self, sim_deltas_rad: np.ndarray, apply_rate_limit: bool = True) -> np.ndarray:
        """Clip, enforce optional 4-bar & dorsal L-R guards, rate-limit, apply sign mapping, and add calibrated neutral."""
        deltas = clamp_sim_deltas_with_link_guard(
            np.asarray(sim_deltas_rad, dtype=np.float32),
            self._lows,
            self._highs,
            self._thigh_knee_pairs,
            self.max_link_diff_rad,
            self.max_pin_dist_m,
            self._lr_sh_th_pairs,
            self.max_lr_sh_sum_rad,
        )
        if apply_rate_limit and self.max_step_rad > 0.0:
            step = np.clip(deltas - self._prev_sim_deltas, -self.max_step_rad, self.max_step_rad)
            deltas = self._prev_sim_deltas + step
        self._prev_sim_deltas = deltas.copy()

        hw_angles = np.array(self.neutral_angles_rad, dtype=np.float64, copy=True)
        for i, (axis_idx, leg_idx) in enumerate(self._coords):
            hw_angles[axis_idx, leg_idx] += float(deltas[i] * self._signs[i])
        return hw_angles
