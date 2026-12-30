"""Adapter converting existing rp1_pio_pwm.mpu6050_imu.MPU6050IMU readings into Isaac Lab frame.

Coordinate conventions verified against rp1_pio_pwm/mpu6050_imu.py & imu_config.json:
  - Isaac Lab body frame (right-handed): +X forward, +Y left, +Z up.
    * Level static robot: projected_gravity = [0, 0, -1].
    * Upside-down robot:  projected_gravity = [0, 0, +1].
    * Nose pitched UP (+X higher): projected_gravity.x < 0, ang_vel.y < 0.
    * Left side DOWN (+Y lower):  projected_gravity.y > 0, ang_vel.x < 0.
    * Yaw left (CCW from above):  ang_vel.z > 0.
  - Existing Controller.py convention (verified on real Pi 5 PrintPupper):
    * imu.pitch > 0 when nose pitched UP.
    * imu.roll  > 0 when left side tilted DOWN.

Uses a singularity-free 3D SO(3) gravity-vector complementary filter so upside-down
and 90-deg side-lying attitudes (needed for fall recovery) have zero +/-180 deg Euler
wraparound artifacts.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEG_TO_RAD = math.pi / 180.0


@dataclass
class IMUReading:
    """Observation tensors in Isaac Lab body frame (+X forward, +Y left, +Z up)."""

    base_ang_vel: np.ndarray       # shape (3,), rad/s
    projected_gravity: np.ndarray  # shape (3,), unit vector (~[0, 0, -1] when level, [0, 0, +1] upside-down)
    roll_rad: float                # Controller.py convention (+ = left down, in [-pi, pi])
    pitch_rad: float               # Controller.py convention (+ = nose up, in [-pi/2, pi/2])
    tilt_rad: float = 0.0          # Angle from upright [0, pi] (0=level, pi/2=side, pi=upside-down)


def controller_rp_to_isaac_gravity(roll_ctrl: float, pitch_ctrl: float) -> np.ndarray:
    """Convert Controller.py (roll, pitch) to Isaac Lab body-frame unit gravity vector."""
    gx = -math.sin(pitch_ctrl)
    gy = math.sin(roll_ctrl) * math.cos(pitch_ctrl)
    gz = -math.cos(roll_ctrl) * math.cos(pitch_ctrl)
    vec = np.array([gx, gy, gz], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)


def isaac_gravity_to_rp_tilt(g: np.ndarray) -> Tuple[float, float, float]:
    """Derive Controller.py (roll_rad, pitch_rad) and total tilt_rad from unit gravity vector."""
    gx = float(g[0])
    gy = float(g[1])
    gz = float(g[2])
    pitch_rad = -math.asin(max(-1.0, min(1.0, gx)))
    roll_rad = math.atan2(gy, -gz)
    tilt_rad = math.acos(max(-1.0, min(1.0, -gz)))
    return roll_rad, pitch_rad, tilt_rad


def acc_to_isaac_gravity(acc: np.ndarray, roll_sign: float = -1.0, pitch_sign: float = -1.0) -> np.ndarray:
    """Map MPU6050IMU body-mapped accelerometer [ax, ay, az] (in g) to Isaac Lab unit gravity vector.

    Consistent with rp1_pio_pwm/mpu6050_imu.py `_accel_angles()` for any roll_sign/pitch_sign in {-1, +1}.
    For real Pi 5 imu_config.json (roll_sign=-1, pitch_sign=-1), this is exact physical `-acc / |acc|`.
    """
    vec = np.array(
        [float(pitch_sign) * float(acc[0]), float(roll_sign) * float(acc[1]), -float(acc[2])],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)


def _rodrigues_rotate(v: np.ndarray, rot_vec: np.ndarray) -> np.ndarray:
    """Rotate 3D vector `v` by rotation vector `rot_vec` (axis * angle [rad]) on SO(3)."""
    theta = float(np.linalg.norm(rot_vec))
    if theta < 1e-8:
        return v + np.cross(rot_vec, v)
    k = rot_vec / theta
    c = math.cos(theta)
    s = math.sin(theta)
    return v * c + np.cross(k, v) * s + k * (float(np.dot(k, v)) * (1.0 - c))


class GravityVectorFilter:
    """Singularity-free 3D SO(3) complementary filter tracking unit gravity vector in body frame.

    Unlike 2-axis Euler complementary filters, this has no gimbal lock and no +/-180 deg
    wraparound discontinuity when rolling upside-down during fall recovery.
    """

    def __init__(self, alpha: float = 0.98, impact_alpha: float = 0.995) -> None:
        self.alpha = float(alpha)
        self.impact_alpha = float(impact_alpha)
        self._g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._initialized = False

    def reset(self, g_init: np.ndarray | None = None) -> None:
        if g_init is not None:
            v = np.asarray(g_init, dtype=np.float32).reshape(3)
            n = float(np.linalg.norm(v))
            self._g = (v / n) if n > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
            self._initialized = True
        else:
            self._g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            self._initialized = False

    @property
    def gravity(self) -> np.ndarray:
        return self._g.copy()

    def update(
        self,
        acc: np.ndarray,
        ang_vel_isaac: np.ndarray,
        dt: float,
        roll_sign: float = -1.0,
        pitch_sign: float = -1.0,
    ) -> np.ndarray:
        acc_arr = np.asarray(acc, dtype=np.float64).reshape(3)
        w_arr = np.asarray(ang_vel_isaac, dtype=np.float64).reshape(3)
        acc_norm = float(np.linalg.norm(acc_arr))
        g_acc = acc_to_isaac_gravity(acc_arr, roll_sign=roll_sign, pitch_sign=pitch_sign).astype(np.float64)

        if not self._initialized:
            if acc_norm > 0.2:
                self._g = g_acc.astype(np.float32)
                self._initialized = True
            return self._g.copy()

        # Rigid-body gravity kinematics in body frame: dg/dt = -w x g -> rotate by -w * dt
        g_pred = _rodrigues_rotate(self._g.astype(np.float64), -w_arr * float(dt))

        # Gate accelerometer correction during landing impacts (|a| far from 1g)
        if 0.75 <= acc_norm <= 1.25:
            a = self.alpha
        elif acc_norm > 0.2:
            a = self.impact_alpha
        else:
            a = 1.0

        g_fused = a * g_pred + (1.0 - a) * g_acc
        norm = float(np.linalg.norm(g_fused))
        if norm > 1e-6:
            self._g = (g_fused / norm).astype(np.float32)
        return self._g.copy()


class PrintPupperIMUAdapter:
    """Wraps rp1_pio_pwm.mpu6050_imu.MPU6050IMU for Isaac Lab walking & fall-recovery policies."""

    def __init__(self, calibrate: bool = True, yaw_gyro_sign: float = 1.0) -> None:
        from rp1_pio_pwm.mpu6050_imu import MPU6050IMU, load_imu_config

        cfg = load_imu_config()
        self.imu = MPU6050IMU(cfg, calibrate=calibrate)
        self.yaw_gyro_sign = float(yaw_gyro_sign)
        self._g_filter = GravityVectorFilter(alpha=float(cfg.get("complementary_alpha", 0.98)))
        self._last_read_t: float | None = None

    def reset_filter(self) -> None:
        """Re-initialize 3D gravity vector from the next accelerometer sample (e.g., after calibration)."""
        self._g_filter.reset()
        self._last_read_t = None

    def read(self) -> IMUReading:
        now = time.monotonic()
        if self._last_read_t is None:
            dt = 0.02
        else:
            dt = now - self._last_read_t
            if dt <= 0.0 or dt > 0.25:
                dt = 0.02
        self._last_read_t = now

        self.imu.update()

        # Controller.py rate signs: +roll_rate = left-down (-X right-hand), +pitch_rate = nose-up (-Y right-hand)
        wx = -float(self.imu.last_rate_roll_rad_s)
        wy = -float(self.imu.last_rate_pitch_rad_s)
        wz = float(self.imu.last_gyro_dps[2]) * DEG_TO_RAD * self.yaw_gyro_sign
        ang_vel = np.array([wx, wy, wz], dtype=np.float32)

        proj_g = self._g_filter.update(
            acc=self.imu.last_acc,
            ang_vel_isaac=ang_vel,
            dt=dt,
            roll_sign=float(self.imu.roll_sign),
            pitch_sign=float(self.imu.pitch_sign),
        )
        roll_ctrl, pitch_ctrl, tilt_rad = isaac_gravity_to_rp_tilt(proj_g)

        return IMUReading(
            base_ang_vel=ang_vel,
            projected_gravity=proj_g,
            roll_rad=roll_ctrl,
            pitch_rad=pitch_ctrl,
            tilt_rad=tilt_rad,
        )

    def close(self) -> None:
        self.imu.close()


class MockIMUAdapter:
    """Synthetic IMU for dry-run testing on desktop PCs without I2C hardware."""

    def __init__(
        self,
        roll_rad: float = 0.0,
        pitch_rad: float = 0.0,
        gravity: np.ndarray | None = None,
        ang_vel: np.ndarray | None = None,
    ) -> None:
        self.roll_rad = float(roll_rad)
        self.pitch_rad = float(pitch_rad)
        self.gravity = None if gravity is None else np.asarray(gravity, dtype=np.float32).reshape(3)
        self.ang_vel = np.zeros(3, dtype=np.float32) if ang_vel is None else np.asarray(ang_vel, dtype=np.float32).reshape(3)

    def reset_filter(self) -> None:
        pass

    def read(self) -> IMUReading:
        if self.gravity is not None:
            n = float(np.linalg.norm(self.gravity))
            proj_g = (self.gravity / n).astype(np.float32) if n > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
            roll_rad, pitch_rad, tilt_rad = isaac_gravity_to_rp_tilt(proj_g)
        else:
            proj_g = controller_rp_to_isaac_gravity(self.roll_rad, self.pitch_rad)
            roll_rad, pitch_rad, tilt_rad = isaac_gravity_to_rp_tilt(proj_g)
        return IMUReading(
            base_ang_vel=self.ang_vel.copy(),
            projected_gravity=proj_g,
            roll_rad=roll_rad,
            pitch_rad=pitch_rad,
            tilt_rad=tilt_rad,
        )

    def close(self) -> None:
        pass
