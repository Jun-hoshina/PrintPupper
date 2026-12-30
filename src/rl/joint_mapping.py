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

# Collision-free limits used ONLY during fall recovery (matches CAD 3D scan + real hardware verification):
#   - fl/fr_shoulder: [-0.40, +1.45] rad (-22.9..+83.1 deg; clears -27d inward & +87d outward base hits)
#   - bl/br_shoulder: [-1.45, +0.30] rad (-83.1..+17.2 deg; clears +21d BL/BR inward base hit!)
#   - thigh:          [-0.95, +1.75] rad (-54.4..+100.3 deg; clears -58d lowerknee<->thigh)
#   - upperknee:      [-0.90, +1.75] rad (-51.6..+100.3 deg; clears -60d upperknee<->thigh-servo hard stop!)
RECOVERY_SAFE_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "shoulder": (-1.45, 1.45),
    "thigh": (-0.95, 1.75),
    "upperknee": (-0.90, 1.75),
}

RECOVERY_PER_JOINT_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "fl_shoulder_joint": (-0.40, 1.45),
    "fr_shoulder_joint": (-0.40, 1.45),
    "bl_shoulder_joint": (-1.45, 0.30),
    "br_shoulder_joint": (-1.45, 0.30),
}

# Maximum allowed |upperknee - thigh| spread [rad] during recovery to clear BOTH lowerknee<->thigh (+58 deg)
# and calf rubber-cover screw <-> lowerknee (-41 deg) with ample margin (~0.48 rad = 27.5 deg).
DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD: float = 0.48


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


def clamp_sim_deltas_with_link_guard(
    sim_deltas_rad: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    thigh_knee_pairs: List[Tuple[int, int]],
    max_link_diff_rad: float = 0.0,
) -> np.ndarray:
    """Clip joint deltas to [lows, highs] and symmetrically cap |upperknee - thigh| <= max_link_diff_rad."""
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
        )

    def sim_deltas_to_hw_angles(self, sim_deltas_rad: np.ndarray, apply_rate_limit: bool = True) -> np.ndarray:
        """Clip, enforce optional 4-bar link diff guard, rate-limit, apply sign mapping, and add calibrated neutral."""
        deltas = clamp_sim_deltas_with_link_guard(
            np.asarray(sim_deltas_rad, dtype=np.float32),
            self._lows,
            self._highs,
            self._thigh_knee_pairs,
            self.max_link_diff_rad,
        )
        if apply_rate_limit and self.max_step_rad > 0.0:
            step = np.clip(deltas - self._prev_sim_deltas, -self.max_step_rad, self.max_step_rad)
            deltas = self._prev_sim_deltas + step
        self._prev_sim_deltas = deltas.copy()

        hw_angles = np.array(self.neutral_angles_rad, dtype=np.float64, copy=True)
        for i, (axis_idx, leg_idx) in enumerate(self._coords):
            hw_angles[axis_idx, leg_idx] += float(deltas[i] * self._signs[i])
        return hw_angles
