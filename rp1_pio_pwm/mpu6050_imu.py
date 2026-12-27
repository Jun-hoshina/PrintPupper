#!/usr/bin/env python3
"""MPU-6050 / MPU-6500 (I2C) attitude estimator for PrintPupper on Raspberry Pi 5.

Features:
  - Supports MPU-6050 (WHO_AM_I=0x68), MPU-6500 (0x70), MPU-9250 (0x71), MPU-9255 (0x73).
  - 100 Hz complementary filter fusing +/-4g accelerometer and +/-500 dps gyroscope.
  - Configurable axis mapping and roll/pitch sign in rp1_pio_pwm/imu_config.json.
  - Outputs quaternion [w, x, y, z] directly compatible with Controller.py quat2euler().
  - Built-in --monitor mode to verify roll/pitch polarity BEFORE enabling servo feedback.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import smbus2
from transforms3d.euler import euler2quat

IMU_CONFIG_PATH = Path(__file__).resolve().parent / "imu_config.json"

# MPU-6050 / MPU-6500 compatible register addresses
REG_SMPLRT_DIV = 0x19
REG_CONFIG = 0x1A
REG_GYRO_CONFIG = 0x1B
REG_ACCEL_CONFIG = 0x1C
REG_ACCEL_XOUT_H = 0x3B
REG_PWR_MGMT_1 = 0x6B
REG_WHO_AM_I = 0x75

KNOWN_WHO_AM_I = {
    0x68: "MPU-6050",
    0x70: "MPU-6500",
    0x71: "MPU-9250",
    0x73: "MPU-9255",
    0x98: "MPU-6050-compat",
}

ACCEL_LSB_PER_G = 8192.0       # +/- 4 g (ACCEL_CONFIG = 0x08)
GYRO_LSB_PER_DPS = 65.5        # +/- 500 deg/s (GYRO_CONFIG = 0x08)
DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi


def load_imu_config(path: Path = IMU_CONFIG_PATH) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "i2c_bus": 1,
        "i2c_addr": 0x68,
        "sample_hz": 100,
        "complementary_alpha": 0.98,
        "axis_map": {"x": ["x", 1], "y": ["y", 1], "z": ["z", 1]},
        "roll_sign": -1,
        "pitch_sign": 1,
        "correction_factor": 0.50,
        "kd_damping": 0.025,
        "deadband_deg": 1.0,
        "gyro_lpf_alpha": 0.45,
        "max_tilt_rad": 0.40,
        "enable_in_rest": True,
        "enable_in_trot": True,
        "auto_damp_oscillation": True,
        "auto_damp_min_scale": 0.30,
        "gyro_calib_samples": 120,
        "zero_tilt_on_startup": False,
    }
    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        for k in cfg:
            if k in raw:
                cfg[k] = raw[k]
    return cfg


class MPU6050IMU:
    """Thread-safe / pollable I2C IMU driver producing PrintPupper quaternions."""

    def __init__(self, cfg: Dict[str, Any] | None = None, calibrate: bool = True) -> None:
        self.cfg = cfg if cfg is not None else load_imu_config()
        self.bus_num = int(self.cfg["i2c_bus"])
        self.addr = int(self.cfg["i2c_addr"])
        self.alpha = float(self.cfg["complementary_alpha"])
        self.roll_sign = float(self.cfg["roll_sign"])
        self.pitch_sign = float(self.cfg["pitch_sign"])
        self.axis_map = self.cfg["axis_map"]

        self.bus = smbus2.SMBus(self.bus_num)
        self.who_am_i = self.bus.read_byte_data(self.addr, REG_WHO_AM_I)
        self.chip_name = KNOWN_WHO_AM_I.get(self.who_am_i, f"Unknown(0x{self.who_am_i:02x})")

        # Wake up & configure DLPF (~42 Hz), +/-500 dps, +/-4 g, 100 Hz
        self.bus.write_byte_data(self.addr, REG_PWR_MGMT_1, 0x01)
        time.sleep(0.05)
        div = max(0, min(255, int(round(1000.0 / max(10, int(self.cfg["sample_hz"])))) - 1))
        self.bus.write_byte_data(self.addr, REG_SMPLRT_DIV, div)
        self.bus.write_byte_data(self.addr, REG_CONFIG, 0x03)        # DLPF ~42 Hz
        self.bus.write_byte_data(self.addr, REG_GYRO_CONFIG, 0x08)   # +/- 500 dps
        self.bus.write_byte_data(self.addr, REG_ACCEL_CONFIG, 0x08)  # +/- 4 g
        time.sleep(0.05)

        self.gyro_bias = np.zeros(3, dtype=float)
        self.roll_offset = 0.0
        self.pitch_offset = 0.0

        self.roll = 0.0
        self.pitch = 0.0
        self.last_acc = np.array([0.0, 0.0, 1.0], dtype=float)
        self.last_gyro_dps = np.zeros(3, dtype=float)
        self.last_rate_roll_rad_s = 0.0
        self.last_rate_pitch_rad_s = 0.0
        self.last_update_t = time.monotonic()
        self.consecutive_errors = 0

        if calibrate:
            self.calibrate_stationary(int(self.cfg.get("gyro_calib_samples", 120)))
        else:
            self._init_from_accel()

    def close(self) -> None:
        try:
            self.bus.close()
        except Exception:
            pass

    def _read_raw_mapped(self) -> Tuple[np.ndarray, np.ndarray]:
        raw = bytes(self.bus.read_i2c_block_data(self.addr, REG_ACCEL_XOUT_H, 14))
        ax, ay, az, _temp, gx, gy, gz = struct.unpack(">hhhhhhh", raw)
        a_sensor = {"x": ax / ACCEL_LSB_PER_G, "y": ay / ACCEL_LSB_PER_G, "z": az / ACCEL_LSB_PER_G}
        g_sensor = {"x": gx / GYRO_LSB_PER_DPS, "y": gy / GYRO_LSB_PER_DPS, "z": gz / GYRO_LSB_PER_DPS}

        def map_vec(src: Dict[str, float]) -> np.ndarray:
            out = []
            for axis in ("x", "y", "z"):
                src_axis, sign = self.axis_map[axis]
                out.append(src[src_axis] * float(sign))
            return np.array(out, dtype=float)

        return map_vec(a_sensor), map_vec(g_sensor)

    def _accel_angles(self, acc: np.ndarray) -> Tuple[float, float]:
        ax, ay, az = float(acc[0]), float(acc[1]), float(acc[2])
        # Standard right-handed body frame (+X forward, +Y left, +Z up):
        #   raw_roll  = atan2(ay, az)      (> 0 when tilted right-side down)
        #   raw_pitch = atan2(-ax, sqrt(ay^2 + az^2)) (> 0 when nose pitched up)
        raw_roll = math.atan2(ay, az)
        raw_pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
        return raw_roll * self.roll_sign, raw_pitch * self.pitch_sign

    def _init_from_accel(self) -> None:
        acc, _ = self._read_raw_mapped()
        r, p = self._accel_angles(acc)
        self.roll = r - self.roll_offset
        self.pitch = p - self.pitch_offset
        self.last_update_t = time.monotonic()

    def calibrate_stationary(self, num_samples: int = 120) -> None:
        """Estimate gyroscope bias while robot is stationary (~1.2s)."""
        gyro_sum = np.zeros(3, dtype=float)
        roll_sum = 0.0
        pitch_sum = 0.0
        valid = 0
        for _ in range(max(10, num_samples)):
            try:
                acc, gyro = self._read_raw_mapped()
                r, p = self._accel_angles(acc)
                gyro_sum += gyro
                roll_sum += r
                pitch_sum += p
                valid += 1
            except OSError:
                pass
            time.sleep(0.008)

        if valid > 0:
            self.gyro_bias = gyro_sum / valid
            avg_roll = roll_sum / valid
            avg_pitch = pitch_sum / valid
            if self.cfg.get("zero_tilt_on_startup", False):
                self.roll_offset = avg_roll
                self.pitch_offset = avg_pitch
                self.roll = 0.0
                self.pitch = 0.0
            else:
                self.roll_offset = 0.0
                self.pitch_offset = 0.0
                self.roll = avg_roll
                self.pitch = avg_pitch
        self.last_update_t = time.monotonic()

    def update(self) -> np.ndarray:
        """Read IMU, update complementary filter, and return quaternion [w, x, y, z]."""
        now = time.monotonic()
        dt = now - self.last_update_t
        self.last_update_t = now
        if dt <= 0.0 or dt > 0.25:
            dt = 0.01

        try:
            acc, gyro = self._read_raw_mapped()
            self.consecutive_errors = 0
        except OSError:
            self.consecutive_errors += 1
            if self.consecutive_errors >= 10:
                # Fail-safe: smoothly return to level quaternion if I2C bus drops
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
            return self.get_quaternion()

        gyro_corr = gyro - self.gyro_bias
        self.last_acc = acc
        self.last_gyro_dps = gyro_corr

        acc_roll, acc_pitch = self._accel_angles(acc)
        acc_roll -= self.roll_offset
        acc_pitch -= self.pitch_offset

        # Gyro rates around X (roll) and Y (pitch) in rad/s with matching signs
        gx_rad = gyro_corr[0] * DEG_TO_RAD * self.roll_sign
        gy_rad = gyro_corr[1] * DEG_TO_RAD * self.pitch_sign
        self.last_rate_roll_rad_s = gx_rad
        self.last_rate_pitch_rad_s = gy_rad

        # Guard accelerometer fusion against heavy landing impacts (|a| far from 1g)
        acc_norm = float(np.linalg.norm(acc))
        if 0.75 <= acc_norm <= 1.25:
            a = self.alpha
        else:
            a = 0.995  # Trust gyro more during impact spikes

        self.roll = a * (self.roll + gx_rad * dt) + (1.0 - a) * acc_roll
        self.pitch = a * (self.pitch + gy_rad * dt) + (1.0 - a) * acc_pitch

        return self.get_quaternion()

    def get_quaternion(self) -> np.ndarray:
        # transforms3d.euler.euler2quat returns [w, x, y, z] matching Controller.py quat2euler()
        return np.array(euler2quat(self.roll, self.pitch, 0.0), dtype=float)

    def get_roll_pitch_deg(self) -> Tuple[float, float]:
        return self.roll * RAD_TO_DEG, self.pitch * RAD_TO_DEG

    def get_rates_rad_s(self) -> Tuple[float, float]:
        return self.last_rate_roll_rad_s, self.last_rate_pitch_rad_s


def run_monitor() -> int:
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda s, f: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__("flag", True))

    cfg = load_imu_config()
    print("Initializing MPU IMU (keep robot still for ~1s for gyro bias calibration)...")
    imu = MPU6050IMU(cfg, calibrate=True)
    print(f"Detected {imu.chip_name} at I2C bus {imu.bus_num} addr 0x{imu.addr:02x} (WHO_AM_I=0x{imu.who_am_i:02x})")
    print(f"Gyro bias (dps): x={imu.gyro_bias[0]:+.2f}, y={imu.gyro_bias[1]:+.2f}, z={imu.gyro_bias[2]:+.2f}")
    print("-" * 78)
    print("Controller.py polarity check (tilt robot by hand, servos OFF):")
    print("  * Tilt NOSE UP  (front higher) -> pitch should become POSITIVE (+)")
    print("  * Tilt LEFT DOWN (right higher) -> roll  should become POSITIVE (+)")
    print("  If either sign or axis is swapped, adjust rp1_pio_pwm/imu_config.json.")
    print("Press Ctrl+C to exit.")
    print("-" * 78)

    try:
        while not stop["flag"]:
            q = imu.update()
            r_deg, p_deg = imu.get_roll_pitch_deg()
            ax, ay, az = imu.last_acc
            sys.stdout.write(
                f"\rroll={r_deg:+6.2f} deg  pitch={p_deg:+6.2f} deg  |  "
                f"acc=({ax:+.2f},{ay:+.2f},{az:+.2f})g  quat=({q[0]:+.2f},{q[1]:+.2f},{q[2]:+.2f},{q[3]:+.2f})   "
            )
            sys.stdout.flush()
            time.sleep(0.02)
    finally:
        print("\nMonitor stopped.")
        imu.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MPU-6050/6500 IMU Monitor for PrintPupper")
    parser.add_argument("--monitor", action="store_true", help="Print live roll/pitch/acc/quat")
    args = parser.parse_args()
    raise SystemExit(run_monitor())
