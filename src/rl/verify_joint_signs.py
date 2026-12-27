#!/usr/bin/env python3
"""Safely verify all 12 joint signs on the stand before running any RL policy.

Place PrintPupper on its calibration stand (all 4 legs hanging freely).
Each joint smoothly moves by +10 deg in Isaac Lab convention and returns to neutral,
printing the expected physical direction so you can confirm or flip each sign interactively
and save overrides to src/rl/joint_signs.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from Config import Configuration
from HardwareInterface import HardwareInterface
from rl.joint_mapping import (
    DEFAULT_SAFE_LIMITS_RAD,
    JointMapper,
    SIGNS_OVERRIDE_PATH,
    load_sim_to_hw_signs,
)

EXPECTED_DIRECTION_DESC = {
    "fl_shoulder_joint": "FL leg swings OUTWARD / UP (abduction, +X right-hand)",
    "fr_shoulder_joint": "FR leg swings OUTWARD / UP (abduction, -X right-hand)",
    "bl_shoulder_joint": "BL leg swings INWARD / DOWN (adduction, -X right-hand)",
    "br_shoulder_joint": "BR leg swings INWARD / DOWN (adduction, +X right-hand)",
    "fl_thigh_joint": "FL upper leg swings BACKWARD (-X, +Y right-hand)",
    "fr_thigh_joint": "FR upper leg swings BACKWARD (-X, +Y right-hand)",
    "bl_thigh_joint": "BL upper leg swings BACKWARD (-X, +Y right-hand)",
    "br_thigh_joint": "BR upper leg swings BACKWARD (-X, +Y right-hand)",
    "fl_upperknee_joint": "FL knee servo horn rotates CW viewed from left (+Y right-hand, foot extends/moves back)",
    "fr_upperknee_joint": "FR knee servo horn rotates CW viewed from left (+Y right-hand, foot extends/moves back)",
    "bl_upperknee_joint": "BL knee servo horn rotates CW viewed from left (+Y right-hand, foot extends/moves back)",
    "br_upperknee_joint": "BR knee servo horn rotates CW viewed from left (+Y right-hand, foot extends/moves back)",
}


def smooth_move(hw: HardwareInterface, mapper: JointMapper, start: np.ndarray, end: np.ndarray, dur_s: float = 0.6) -> None:
    steps = max(1, int(dur_s / 0.02))
    for k in range(1, steps + 1):
        alpha = k / steps
        deltas = (1.0 - alpha) * start + alpha * end
        angles = mapper.sim_deltas_to_hw_angles(deltas, apply_rate_limit=False)
        hw.send_servo_commands(angles)
        time.sleep(0.02)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PrintPupper 12 joint directions on stand.")
    parser.add_argument("--angle-deg", type=float, default=10.0, help="Test deflection in degrees (default: 10).")
    args = parser.parse_args()

    joint_names = list(EXPECTED_DIRECTION_DESC.keys())
    signs = load_sim_to_hw_signs()
    config = Configuration()
    hw = HardwareInterface(config)
    mapper = JointMapper(
        joint_names=joint_names,
        neutral_angles_rad=hw.servo_params.neutral_angles,
        sim_to_hw_signs=signs,
        limits_rad=DEFAULT_SAFE_LIMITS_RAD,
    )

    test_rad = math.radians(abs(args.angle_deg))
    zeros = np.zeros(12, dtype=np.float32)

    print("\n=== PrintPupper 12-Joint Sign Verification (STAND ONLY!) ===")
    print("Make sure the robot is on its stand with all 4 feet off the ground.")
    input("Press ENTER to move smoothly to neutral pose (Ctrl+C to abort)...")

    try:
        hw.send_servo_commands(mapper.sim_deltas_to_hw_angles(zeros, apply_rate_limit=False))
        time.sleep(0.8)

        for idx, jname in enumerate(joint_names):
            while True:
                print(f"\n[{idx+1:02d}/12] {jname} (current sign={signs[jname]:+.0f})")
                print(f"  Expected for +{args.angle_deg:.1f} deg: {EXPECTED_DIRECTION_DESC[jname]}")
                target = zeros.copy()
                target[idx] = test_rad
                smooth_move(hw, mapper, zeros, target, 0.5)
                time.sleep(0.4)
                smooth_move(hw, mapper, target, zeros, 0.5)

                ans = input("  Matches expected? [y=OK / f=Flip sign & retry / r=Repeat / q=Quit]: ").strip().lower()
                if ans in ("", "y"):
                    break
                if ans == "f":
                    signs[jname] = -signs[jname]
                    mapper = JointMapper(
                        joint_names=joint_names,
                        neutral_angles_rad=hw.servo_params.neutral_angles,
                        sim_to_hw_signs=signs,
                        limits_rad=DEFAULT_SAFE_LIMITS_RAD,
                    )
                    print(f"  -> Flipped {jname} sign to {signs[jname]:+.0f}, retrying...")
                elif ans == "r":
                    continue
                elif ans == "q":
                    return 0

        with SIGNS_OVERRIDE_PATH.open("w", encoding="utf-8") as f:
            json.dump(signs, f, indent=2)
        print(f"\nSaved verified signs to {SIGNS_OVERRIDE_PATH}")
    finally:
        hw.deactivate()
        if hasattr(hw.pigpio, "stop"):
            hw.pigpio.stop()
        print("Servos deactivated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
