#!/usr/bin/env python3
"""Interactive verifier for Isaac Lab IMU observation polarity on real PrintPupper Pi 5.

Servos remain OFF. Tilt and rotate the robot by hand and check:
  1. Level & still        -> projected_gravity ≈ [ 0.00,  0.00, -1.00], ang_vel ≈ [0, 0, 0]
  2. Tilt NOSE UP         -> projected_gravity.x < 0 (e.g., -0.50 at 30 deg), wy < 0 while pitching up
  3. Tilt LEFT SIDE DOWN  -> projected_gravity.y > 0 (e.g., +0.50 at 30 deg), wx < 0 while rolling left-down
  4. Rotate YAW LEFT(CCW) -> ang_vel.z > 0 while turning counter-clockwise viewed from above
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

from imu_adapter import PrintPupperIMUAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify IMU frame conversion for Isaac Lab Sim2Real.")
    parser.add_argument("--yaw-sign", type=float, default=1.0, help="Sign multiplier for yaw gyro (+1 or -1).")
    args = parser.parse_args()

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda s, f: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__("flag", True))

    print("Initializing MPU-6500 IMU (keep robot still & level for ~1.2 s)...")
    imu = PrintPupperIMUAdapter(calibrate=True, yaw_gyro_sign=args.yaw_sign)
    print("Expected Isaac Lab body-frame polarity (+X forward, +Y left, +Z up):")
    print("  * Level:          proj_g ≈ ( 0.00,  0.00, -1.00)")
    print("  * Nose UP:        proj_g.x < 0,  wy < 0 while pitching up")
    print("  * Left side DOWN: proj_g.y > 0,  wx < 0 while rolling left-down")
    print("  * Yaw LEFT (CCW): wz > 0 while turning left")
    print("Press Ctrl+C to stop.\n")

    try:
        while not stop["flag"]:
            r = imu.read()
            gx, gy, gz = r.projected_gravity
            wx, wy, wz = r.base_ang_vel
            sys.stdout.write(
                f"\rproj_g=({gx:+.3f}, {gy:+.3f}, {gz:+.3f})  "
                f"ang_vel=({wx:+.2f}, {wy:+.2f}, {wz:+.2f}) rad/s  "
                f"[ctrl roll={r.roll_rad*57.2958:+5.1f}°, pitch={r.pitch_rad*57.2958:+5.1f}°]   "
            )
            sys.stdout.flush()
            time.sleep(0.02)
    finally:
        print("\nStopped.")
        imu.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
