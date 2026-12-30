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

# Wider limits used ONLY during fall recovery (matches isaaclab/assets/robot_params_recover.yaml):
#   - thigh/upperknee [-1.57, +1.80] rad (+103 deg, well inside DS3235 270 deg +/-135 deg)
#   - asymmetric shoulder limits allow full outward throw (+1.65 rad) while preventing inward torso collision (-0.55 rad)
RECOVERY_SAFE_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "shoulder": (-1.65, 1.65),
    "thigh": (-1.57, 1.80),
    "upperknee": (-1.57, 1.80),
}

RECOVERY_PER_JOINT_LIMITS_RAD: Dict[str, Tuple[float, float]] = {
    "fl_shoulder_joint": (-0.55, 1.65),
    "fr_shoulder_joint": (-0.55, 1.65),
    "bl_shoulder_joint": (-1.65, 0.55),
    "br_shoulder_joint": (-1.65, 0.55),
}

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

    def __post_init__(self) -> None:
        if len(self.joint_names) != 12:
            raise ValueError(f"Expected 12 active joints, got {len(self.joint_names)}")
        self._coords: List[Tuple[int, int]] = []
        self._signs = np.zeros(12, dtype=np.float32)
        self._lows = np.zeros(12, dtype=np.float32)
        self._highs = np.zeros(12, dtype=np.float32)
        for i, name in enumerate(self.joint_names):
            leg, axis = parse_joint_name(name)
            self._coords.append((AXIS_TO_INDEX[axis], LEG_TO_INDEX[leg]))
            self._signs[i] = float(self.sim_to_hw_signs[name])
            if self.per_joint_limits_rad and name in self.per_joint_limits_rad:
                lo, hi = self.per_joint_limits_rad[name]
            else:
                lo, hi = self.limits_rad[axis]
            self._lows[i] = float(lo)
            self._highs[i] = float(hi)
        self._prev_sim_deltas = np.zeros(12, dtype=np.float32)

    def reset(self) -> None:
        self._prev_sim_deltas.fill(0.0)

    def set_prev_sim_deltas(self, sim_deltas_rad: np.ndarray) -> None:
        self._prev_sim_deltas = np.clip(
            np.asarray(sim_deltas_rad, dtype=np.float32).reshape(12), self._lows, self._highs
        ).copy()

    def sim_deltas_to_hw_angles(self, sim_deltas_rad: np.ndarray, apply_rate_limit: bool = True) -> np.ndarray:
        """Clip, rate-limit, apply sign mapping, and add calibrated neutral angles."""
        deltas = np.clip(np.asarray(sim_deltas_rad, dtype=np.float32), self._lows, self._highs)
        if apply_rate_limit and self.max_step_rad > 0.0:
            step = np.clip(deltas - self._prev_sim_deltas, -self.max_step_rad, self.max_step_rad)
            deltas = self._prev_sim_deltas + step
        self._prev_sim_deltas = deltas.copy()

        hw_angles = np.array(self.neutral_angles_rad, dtype=np.float64, copy=True)
        for i, (axis_idx, leg_idx) in enumerate(self._coords):
            hw_angles[axis_idx, leg_idx] += float(deltas[i] * self._signs[i])
        return hw_angles
