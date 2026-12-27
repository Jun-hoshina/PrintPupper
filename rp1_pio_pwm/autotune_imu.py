#!/usr/bin/env python3
"""Automatic IMU PD gain tuner for PrintPupper on Raspberry Pi 5.

Place the robot standing on a FLAT FLOOR (NOT on a stand — feet must touch the
ground so body tilt responds to leg motion) with clear space around it.

Algorithm (safety-limited ultimate-gain search + PD verification):
  1. Calibrates MPU gyro bias while stationary, then rises gently to REST.
  2. Sweeps Kp from 0.15 upward in 0.05 steps, applying a small 2.5 deg virtual
     roll disturbance pulse at each step and recording 1.5 s of MPU response.
  3. Stops immediately when sustained/growing oscillation is detected (Ku, Tu)
     or when any safety limit (|tilt| > 15 deg or |rate| > 120 deg/s) triggers.
  4. Computes conservative PD gains (Kp ~ 0.55 * Ku, Kd ~ 0.08 * Kp * Tu) and
     runs a final verification pulse on both roll and pitch; if residual
     oscillation appears, steps Kp down automatically until clean damping.
  5. Saves tuned gains to rp1_pio_pwm/imu_config.json (with .bak backup).

Usage:
  ./.venv/bin/python rp1_pio_pwm/autotune_imu.py
  ./.venv/bin/python rp1_pio_pwm/autotune_imu.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from transforms3d.euler import euler2quat

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SRC_DIR))

from rp1_pio_pwm.imu_stabilizer import apply_smooth_deadband, detect_oscillation
from rp1_pio_pwm.mpu6050_imu import IMU_CONFIG_PATH, MPU6050IMU, load_imu_config

DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi

SAFETY_MAX_TILT_DEG = 15.0
SAFETY_MAX_RATE_DPS = 120.0


def evaluate_response(
    roll_rates: List[float],
    pitch_rates: List[float],
    max_tilt_deg: float,
    dt: float = 0.01,
) -> Dict[str, float | bool]:
    """Analyze a recorded step-disturbance response for oscillation & damping."""
    dq_r = deque(roll_rates, maxlen=len(roll_rates))
    dq_p = deque(pitch_rates, maxlen=len(pitch_rates))
    osc_r, late_r, cr_r = detect_oscillation(dq_r, min_crossings=4, rms_threshold=0.13, min_growth_ratio=0.70)
    osc_p, late_p, cr_p = detect_oscillation(dq_p, min_crossings=4, rms_threshold=0.13, min_growth_ratio=0.70)

    # Estimate oscillation period Tu from zero-crossings on the dominant axis
    dom_rates = roll_rates if late_r >= late_p else pitch_rates
    cross_times: List[float] = []
    last_s = 0
    for i, v in enumerate(dom_rates):
        if v > 0.04:
            s = 1
        elif v < -0.04:
            s = -1
        else:
            continue
        if last_s != 0 and s != last_s:
            cross_times.append(i * dt)
        last_s = s

    if len(cross_times) >= 3:
        half_periods = np.diff(cross_times)
        tu = float(np.median(half_periods) * 2.0)
        tu = max(0.15, min(tu, 1.2))
    else:
        tu = 0.40

    late_rms = max(late_r, late_p)
    crossings = max(cr_r, cr_p)
    tripped = max_tilt_deg > SAFETY_MAX_TILT_DEG
    return {
        "oscillating": bool(osc_r or osc_p or tripped),
        "tripped": bool(tripped),
        "late_rms": float(late_rms),
        "crossings": int(crossings),
        "tu_sec": float(tu),
        "max_tilt_deg": float(max_tilt_deg),
    }


def compute_recommended_pd(ku: float, tu: float) -> Tuple[float, float]:
    """Compute conservative PD gains from ultimate gain Ku and period Tu."""
    kp = round(max(0.20, min(0.65, 0.55 * ku)), 2)
    # Mild derivative damping tuned for hobby servo latency
    kd = round(max(0.015, min(0.055, 0.08 * kp * tu)), 3)
    return kp, kd


def save_imu_config(cfg: Dict, path: Path = IMU_CONFIG_PATH) -> Path:
    bak = path.with_suffix(".json.bak")
    if path.is_file():
        shutil.copy2(path, bak)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return bak


def run_step_trial(
    controller,
    hardware_interface,
    state,
    imu: MPU6050IMU,
    kp: float,
    kd: float,
    deadband_rad: float,
    max_tilt_rad: float,
    disturb_axis: str,
    stop_flag: Dict[str, bool],
    disturb_deg: float = 2.5,
    settle_sec: float = 0.35,
    pulse_sec: float = 0.16,
    observe_sec: float = 1.40,
) -> Dict[str, float | bool]:
    from Command import Command

    dt = controller.config.dt
    lpf_gx = 0.0
    lpf_gy = 0.0
    a_lpf = 0.45

    roll_rates: List[float] = []
    pitch_rates: List[float] = []
    max_tilt_deg = 0.0

    total_ticks = int((settle_sec + pulse_sec + observe_sec) / dt)
    pulse_start = int(settle_sec / dt)
    pulse_end = int((settle_sec + pulse_sec) / dt)

    for tick in range(total_ticks):
        if stop_flag["stop"]:
            break
        t0 = time.monotonic()

        imu.update()
        r_deg, p_deg = imu.get_roll_pitch_deg()
        gx, gy = imu.get_rates_rad_s()
        lpf_gx = a_lpf * gx + (1.0 - a_lpf) * lpf_gx
        lpf_gy = a_lpf * gy + (1.0 - a_lpf) * lpf_gy

        cur_tilt = max(abs(r_deg), abs(p_deg))
        cur_rate_dps = max(abs(gx), abs(gy)) * RAD_TO_DEG

        if tick >= pulse_end:
            roll_rates.append(lpf_gx)
            pitch_rates.append(lpf_gy)
            max_tilt_deg = max(max_tilt_deg, cur_tilt)

        # Hard safety cutoff
        if cur_tilt > SAFETY_MAX_TILT_DEG or cur_rate_dps > SAFETY_MAX_RATE_DPS:
            print(
                f"  [SAFETY] Limit reached (tilt={cur_tilt:.1f} deg, rate={cur_rate_dps:.1f} dps) -> stopping trial!"
            )
            max_tilt_deg = max(max_tilt_deg, SAFETY_MAX_TILT_DEG + 1.0)
            break

        r_db = apply_smooth_deadband(imu.roll, deadband_rad)
        p_db = apply_smooth_deadband(imu.pitch, deadband_rad)
        u_roll = float(np.clip(kp * r_db + kd * lpf_gx, -max_tilt_rad, max_tilt_rad))
        u_pitch = float(np.clip(kp * p_db + kd * lpf_gy, -max_tilt_rad, max_tilt_rad))

        cmd = Command()
        if pulse_start <= tick < pulse_end:
            if disturb_axis == "roll":
                cmd.roll = disturb_deg * DEG_TO_RAD
            else:
                cmd.pitch = disturb_deg * DEG_TO_RAD

        state.quat_orientation = np.array(euler2quat(u_roll, u_pitch, 0.0), dtype=float)
        controller.run(state, cmd)
        hardware_interface.set_actuator_positions(state.joint_angles.copy())

        elapsed = time.monotonic() - t0
        if dt - elapsed >= 0.002:
            time.sleep(dt - elapsed)

    # Smoothly return to neutral REST (kp=0) for 0.3s between trials
    for _ in range(30):
        if stop_flag["stop"]:
            break
        imu.update()
        state.quat_orientation = np.array([1.0, 0.0, 0.0, 0.0])
        controller.run(state, Command())
        hardware_interface.set_actuator_positions(state.joint_angles.copy())
        time.sleep(dt)

    return evaluate_response(roll_rates, pitch_rates, max_tilt_deg, dt=dt)


def main() -> int:
    parser = argparse.ArgumentParser(description="PrintPupper Automatic IMU PD Gain Tuner")
    parser.add_argument("--dry-run", action="store_true", help="DummyPigpio (no servo output)")
    parser.add_argument("--kp-min", type=float, default=0.15, help="Starting Kp (default: 0.15)")
    parser.add_argument("--kp-max", type=float, default=0.85, help="Max Kp to test (default: 0.85)")
    parser.add_argument("--kp-step", type=float, default=0.05, help="Kp increment (default: 0.05)")
    parser.add_argument("--yes", action="store_true", help="Auto-save without confirmation prompt")
    args = parser.parse_args()

    if args.dry_run:
        os.environ["PRINTPUPPER_PWM_BACKEND"] = "dummy"

    from Command import Command
    from Config import Configuration
    from Controller import Controller
    from HardwareInterface import HardwareInterface
    from Kinematics import four_legs_inverse_kinematics
    from State import State

    stop_flag = {"stop": False}
    signal.signal(signal.SIGINT, lambda s, f: stop_flag.__setitem__("flag" if False else "stop", True))
    signal.signal(signal.SIGTERM, lambda s, f: stop_flag.__setitem__("stop", True))

    imu_cfg = load_imu_config()

    print("=" * 72)
    print("  PrintPupper Automatic IMU Gain Tuner (Floor REST Mode)")
    print("=" * 72)
    print("  1. Place robot standing on a FLAT FLOOR (NOT on a stand).")
    print("  2. Keep area clear and stay ready to catch/press Ctrl+C if needed.")
    print("  3. Servos are currently OFF.")
    print("-" * 72)

    if not args.dry_run and not args.yes:
        try:
            ans = input("Ready to begin automatic IMU tuning? Press [Enter] to start (or type q to quit): ").strip().lower()
        except EOFError:
            return 0
        if ans in ("q", "quit", "n", "no"):
            return 0

    config = Configuration()
    config.imu_correction_factor = 1.0  # Stabilizer computes exact PD output angle
    config.imu_max_tilt = float(imu_cfg.get("max_tilt_rad", 0.40))
    config.imu_enable_in_rest = True
    config.imu_enable_in_trot = True

    print("Calibrating MPU gyro bias (keep robot stationary ~1.2s)...")
    imu = MPU6050IMU(imu_cfg, calibrate=True)
    hw = HardwareInterface(config)
    controller = Controller(config, four_legs_inverse_kinematics)
    state = State()

    deadband_rad = float(imu_cfg.get("deadband_deg", 1.0)) * DEG_TO_RAD
    max_tilt_rad = float(imu_cfg.get("max_tilt_rad", 0.40))

    try:
        # Rise smoothly to REST stance (no IMU feedback yet)
        print("Rising to REST stance (stabilizing 1.0s)...")
        for _ in range(100):
            if stop_flag["stop"]:
                return 0
            imu.update()
            state.quat_orientation = np.array([1.0, 0.0, 0.0, 0.0])
            controller.run(state, Command())
            hw.set_actuator_positions(state.joint_angles.copy())
            time.sleep(config.dt)

        # Phase 1: Sweep Kp (with Kd=0) to locate ultimate gain Ku
        print("\n[Phase 1] Searching ultimate gain Ku (roll disturbance 2.5 deg)...")
        print("   Kp  | late_rms(rad/s) | crossings | Tu(s) | max_tilt(deg) | status")
        print("  -----+-----------------+-----------+-------+---------------+------------")

        ku: Optional[float] = None
        tu: float = 0.40
        best_clean_kp = args.kp_min

        kp = args.kp_min
        while kp <= args.kp_max + 1e-6 and not stop_flag["stop"]:
            res = run_step_trial(
                controller, hw, state, imu,
                kp=kp, kd=0.0,
                deadband_rad=deadband_rad,
                max_tilt_rad=max_tilt_rad,
                disturb_axis="roll",
                stop_flag=stop_flag,
            )
            status = "OSCILLATION" if res["oscillating"] else "CLEAN"
            print(
                f"  {kp:4.2f} | {res['late_rms']:15.3f} | {res['crossings']:9d} | "
                f"{res['tu_sec']:5.2f} | {res['max_tilt_deg']:13.1f} | {status}"
            )
            if res["oscillating"]:
                ku = kp
                tu = float(res["tu_sec"])
                break
            best_clean_kp = kp
            kp = round(kp + args.kp_step, 2)

        if stop_flag["stop"]:
            print("\nAborted by user.")
            return 0

        if ku is not None:
            rec_kp, rec_kd = compute_recommended_pd(ku, tu)
            print(f"\n-> Detected ultimate gain Ku={ku:.2f}, Tu={tu:.2f}s")
            print(f"-> Initial conservative PD candidate: Kp={rec_kp:.2f}, Kd={rec_kd:.3f}")
        else:
            rec_kp = round(max(0.20, min(0.65, best_clean_kp * 0.75)), 2)
            rec_kd = 0.025
            print(f"\n-> No oscillation up to Kp={args.kp_max:.2f}; using conservative Kp={rec_kp:.2f}, Kd={rec_kd:.3f}")

        # Phase 2: Verify recommended PD gains on both roll and pitch, stepping down if needed
        print("\n[Phase 2] Verifying recommended PD gains on roll & pitch...")
        verified = False
        for _attempt in range(5):
            if stop_flag["stop"]:
                return 0
            res_r = run_step_trial(
                controller, hw, state, imu,
                kp=rec_kp, kd=rec_kd,
                deadband_rad=deadband_rad,
                max_tilt_rad=max_tilt_rad,
                disturb_axis="roll",
                stop_flag=stop_flag,
            )
            res_p = run_step_trial(
                controller, hw, state, imu,
                kp=rec_kp, kd=rec_kd,
                deadband_rad=deadband_rad,
                max_tilt_rad=max_tilt_rad,
                disturb_axis="pitch",
                stop_flag=stop_flag,
            )
            print(
                f"  Verify Kp={rec_kp:.2f}, Kd={rec_kd:.3f} -> "
                f"roll_rms={res_r['late_rms']:.3f} ({'OSC' if res_r['oscillating'] else 'OK'}), "
                f"pitch_rms={res_p['late_rms']:.3f} ({'OSC' if res_p['oscillating'] else 'OK'})"
            )
            if not res_r["oscillating"] and not res_p["oscillating"]:
                verified = True
                break
            rec_kp = round(max(0.15, rec_kp - 0.05), 2)
            rec_kd = round(max(0.010, rec_kd * 0.85), 3)

        print("\n" + "=" * 72)
        print(f"  TUNING COMPLETE ({'VERIFIED CLEAN' if verified else 'BEST SAFE CANDIDATE'})")
        print(f"  Recommended: correction_factor (Kp) = {rec_kp:.2f}, kd_damping (Kd) = {rec_kd:.3f}")
        print("=" * 72)

        if not args.dry_run:
            save_now = args.yes
            if not save_now:
                try:
                    ans = input(f"Save to {IMU_CONFIG_PATH.name}? [Y/n]: ").strip().lower()
                    save_now = ans in ("", "y", "yes")
                except EOFError:
                    save_now = False
            if save_now:
                imu_cfg["correction_factor"] = rec_kp
                imu_cfg["kd_damping"] = rec_kd
                bak = save_imu_config(imu_cfg, IMU_CONFIG_PATH)
                print(f"Saved tuned gains to {IMU_CONFIG_PATH} (backup: {bak.name})")
    finally:
        print("\n[SHUTDOWN] Stopping all 12 servos safely...")
        imu.close()
        hw.close()
        print("[SHUTDOWN] Done. All servo outputs are LOW.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
