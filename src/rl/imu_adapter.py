"""Adapter converting existing rp1_pio_pwm.mpu6050_imu.MPU6050IMU readings into Isaac Lab frame.

Coordinate conventions verified against rp1_pio_pwm/mpu6050_imu.py & imu_config.json:
  - Isaac Lab body frame (right-handed): +X forward, +Y left, +Z up.
    * Level static robot: projected_gravity = [0, 0, -1].
    * Nose pitched UP (+X higher): projected_gravity.x < 0, ang_vel.y < 0.
    * Left side DOWN (+Y lower):  projected_gravity.y > 0, ang_vel.x < 0.
    * Yaw left (CCW from above):  ang_vel.z > 0.
  - Existing Controller.py convention (verified on real Pi 5 PrintPupper):
    * imu.pitch > 0 when nose pitched UP.
    * imu.roll  > 0 when left side tilted DOWN.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEG_TO_RAD = math.pi / 180.0


@dataclass
class IMUReading:
    """Observation tensors in Isaac Lab body frame (+X forward, +Y left, +Z up)."""

    base_ang_vel: np.ndarray       # shape (3,), rad/s
    projected_gravity: np.ndarray  # shape (3,), unit vector (~[0, 0, -1] when level)
    roll_rad: float                # Controller.py convention (+ = left down)
    pitch_rad: float               # Controller.py convention (+ = nose up)


def controller_rp_to_isaac_gravity(roll_ctrl: float, pitch_ctrl: float) -> np.ndarray:
    """Convert Controller.py (roll, pitch) to Isaac Lab body-frame unit gravity vector."""
    gx = -math.sin(pitch_ctrl)
    gy = math.sin(roll_ctrl) * math.cos(pitch_ctrl)
    gz = -math.cos(roll_ctrl) * math.cos(pitch_ctrl)
    vec = np.array([gx, gy, gz], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)


class PrintPupperIMUAdapter:
    """Wraps rp1_pio_pwm.mpu6050_imu.MPU6050IMU for Isaac Lab policies."""

    def __init__(self, calibrate: bool = True, yaw_gyro_sign: float = 1.0) -> None:
        from rp1_pio_pwm.mpu6050_imu import MPU6050IMU, load_imu_config

        cfg = load_imu_config()
        self.imu = MPU6050IMU(cfg, calibrate=calibrate)
        self.yaw_gyro_sign = float(yaw_gyro_sign)

    def read(self) -> IMUReading:
        self.imu.update()
        roll_ctrl = float(self.imu.roll)
        pitch_ctrl = float(self.imu.pitch)

        proj_g = controller_rp_to_isaac_gravity(roll_ctrl, pitch_ctrl)

        # Controller.py rate signs: +roll_rate = left-down (-X right-hand), +pitch_rate = nose-up (-Y right-hand)
        wx = -float(self.imu.last_rate_roll_rad_s)
        wy = -float(self.imu.last_rate_pitch_rad_s)
        wz = float(self.imu.last_gyro_dps[2]) * DEG_TO_RAD * self.yaw_gyro_sign
        ang_vel = np.array([wx, wy, wz], dtype=np.float32)

        return IMUReading(
            base_ang_vel=ang_vel,
            projected_gravity=proj_g,
            roll_rad=roll_ctrl,
            pitch_rad=pitch_ctrl,
        )

    def close(self) -> None:
        self.imu.close()


class MockIMUAdapter:
    """Synthetic IMU for dry-run testing on desktop PCs without I2C hardware."""

    def __init__(self, roll_rad: float = 0.0, pitch_rad: float = 0.0) -> None:
        self.roll_rad = float(roll_rad)
        self.pitch_rad = float(pitch_rad)

    def read(self) -> IMUReading:
        return IMUReading(
            base_ang_vel=np.zeros(3, dtype=np.float32),
            projected_gravity=controller_rp_to_isaac_gravity(self.roll_rad, self.pitch_rad),
            roll_rad=self.roll_rad,
            pitch_rad=self.pitch_rad,
        )

    def close(self) -> None:
        pass
