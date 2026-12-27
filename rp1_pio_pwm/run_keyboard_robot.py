#!/usr/bin/env python3
"""Interactive keyboard control mode for PrintPupper on Raspberry Pi 5 (RP1 PIO).

Usage:
  ./.venv/bin/python rp1_pio_pwm/run_keyboard_robot.py
  ./.venv/bin/python rp1_pio_pwm/run_keyboard_robot.py --dry-run   # no hardware output
  ./.venv/bin/python rp1_pio_pwm/run_keyboard_robot.py --stdin     # force TTY input (SSH)
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SRC_DIR))


def print_help_banner(backend: str, dry_run: bool, imu_status: str) -> None:
    print("=" * 72)
    print("  PrintPupper Raspberry Pi 5 (RP1 PIO) - Keyboard Control Mode")
    print("=" * 72)
    print(f"  Input backend : {backend}")
    print(f"  PWM backend   : {'DUMMY (dry-run)' if dry_run else 'RP1 PIO (/dev/pio0)'}")
    print(f"  IMU (MPU)     : {imu_status}")
    print("-" * 72)
    print("  [Enter / Space] : Activate / Deactivate servos (starts DEACTIVATED)")
    print("  [T / Tab]       : Toggle TROT (walk) / REST")
    print("  [M] / [[ / ]]   : Toggle IMU ON/OFF / Adjust IMU gain (-0.05 / +0.05)")
    print("  [W / S]         : Forward / Backward")
    print("  [A / D]         : Strafe Left / Right")
    print("  [Q / E]         : Turn Left / Right")
    print("  [Up/Down, I/K]  : Body Pitch")
    print("  [R / F]         : Body Height Up / Down")
    print("  [1 / 2]         : Paw (Right / Left)")
    print("  [0 / X]         : Stop movement & return to REST")
    print("  [Esc / Ctrl+C]  : Stop all servos safely and exit")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="PrintPupper Pi 5 Keyboard Controller")
    parser.add_argument("--dry-run", action="store_true", help="Use DummyPigpio (no PIO output)")
    parser.add_argument("--stdin", action="store_true", help="Force terminal stdin instead of /dev/input/event*")
    parser.add_argument("--device", type=str, default=None, help="Explicit /dev/input/eventX path")
    parser.add_argument("--servo-deg", type=float, default=None, help="Override servo range in degrees (180 or 270)")
    parser.add_argument("--imu", action="store_true", help="Enable MPU-6050/6500 IMU attitude stabilization")
    parser.add_argument("--imu-gain", type=float, default=None, help="Override IMU correction_factor (e.g. 0.35)")
    args = parser.parse_args()

    if args.dry_run:
        os.environ["PRINTPUPPER_PWM_BACKEND"] = "dummy"
    if args.servo_deg is not None:
        os.environ["PRINTPUPPER_SERVO_DEG"] = str(args.servo_deg)

    import numpy as np
    from Config import Configuration
    from Controller import Controller
    from HardwareInterface import HardwareInterface
    from Kinematics import four_legs_inverse_kinematics
    from State import RState, State
    from rp1_pio_pwm.keyboard_controller import KeyboardJoystickInterface

    stop_flag = {"stop": False}

    def _on_signal(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    config = Configuration()

    imu = None
    stabilizer = None
    imu_enabled = False
    imu_status = "DISABLED (pass --imu to enable)"
    if args.imu:
        from rp1_pio_pwm.imu_stabilizer import IMUStabilizer
        from rp1_pio_pwm.mpu6050_imu import MPU6050IMU, load_imu_config

        imu_cfg = load_imu_config()
        if args.imu_gain is not None:
            imu_cfg["correction_factor"] = float(args.imu_gain)

        stabilizer = IMUStabilizer(imu_cfg)
        # IMUStabilizer already applies Kp/Kd/deadband/auto-damp; Controller uses factor=1.0
        config.imu_correction_factor = 1.0
        config.imu_max_tilt = float(imu_cfg["max_tilt_rad"])
        config.imu_enable_in_rest = bool(imu_cfg["enable_in_rest"])
        config.imu_enable_in_trot = bool(imu_cfg["enable_in_trot"])

        print("Calibrating MPU IMU (keep robot stationary ~1s)...", flush=True)
        imu = MPU6050IMU(imu_cfg, calibrate=True)
        imu_enabled = True
        imu_status = (
            f"ON ({imu.chip_name} @ 0x{imu.addr:02x}, Kp={stabilizer.kp_base:.2f}, "
            f"Kd={stabilizer.kd_base:.3f}, db={imu_cfg['deadband_deg']:.1f}deg, "
            f"auto-damp={'ON' if stabilizer.auto_damp else 'OFF'})"
        )

    hardware_interface = HardwareInterface(config)
    print("Loaded NEUTRAL_ANGLE_DEGREES (src/ServoCalibration.py):")
    print(hardware_interface.servo_params.neutral_angle_degrees)
    controller = Controller(config, four_legs_inverse_kinematics)
    state = State()
    kbd = KeyboardJoystickInterface(
        config,
        prefer_evdev=not args.stdin,
        device_path=args.device,
    )

    print_help_banner(kbd.backend_name, args.dry_run, imu_status)

    try:
        while not stop_flag["stop"] and not kbd.exit_requested:
            # --- DEACTIVATED WAIT LOOP ---
            hardware_interface.deactivate()
            hardware_interface.set_led_blue(False)
            print("\r[STATUS] DEACTIVATED (servos OFF) - Press [Enter/Space] to Activate, [Esc/Ctrl+C] to Exit", flush=True)

            led_tick = 0
            while not stop_flag["stop"] and not kbd.exit_requested:
                if led_tick % 50 == 0:
                    hardware_interface.set_led_green(bool((led_tick // 50) % 2))
                led_tick += 1

                if imu is not None:
                    imu.update()  # Keep filter warm while waiting
                if kbd.consume_imu_toggle() and imu is not None:
                    imu_enabled = not imu_enabled
                    if imu_enabled and stabilizer is not None:
                        stabilizer.reset_adaptation()
                    print(f"\n[IMU] Stabilization {'ON' if imu_enabled else 'OFF'}", flush=True)
                gain_delta = kbd.consume_imu_gain_delta()
                if gain_delta != 0.0 and stabilizer is not None:
                    stabilizer.set_base_kp(round(stabilizer.kp_base + gain_delta, 2))
                    print(f"\n[IMU] Kp -> {stabilizer.kp_base:.2f} (auto-damp reset)", flush=True)

                command = kbd.get_command(state)
                if command.activate_event == 1:
                    break
                time.sleep(0.01)

            if stop_flag["stop"] or kbd.exit_requested:
                break

            # --- ACTIVATED CONTROL LOOP ---
            print("\r[STATUS] ACTIVATED (REST) - Press [T] for TROT, [M] for IMU ON/OFF, [WASD/QE] to move", flush=True)
            hardware_interface.set_led_green(True)
            last_print = 0.0

            while not stop_flag["stop"] and not kbd.exit_requested:
                t0 = time.monotonic()
                command = kbd.get_command(state)

                if kbd.consume_imu_toggle() and imu is not None:
                    imu_enabled = not imu_enabled
                    if imu_enabled and stabilizer is not None:
                        stabilizer.reset_adaptation()
                    print(f"\n[IMU] Stabilization {'ON' if imu_enabled else 'OFF'}", flush=True)
                gain_delta = kbd.consume_imu_gain_delta()
                if gain_delta != 0.0 and stabilizer is not None:
                    stabilizer.set_base_kp(round(stabilizer.kp_base + gain_delta, 2))
                    print(f"\n[IMU] Kp -> {stabilizer.kp_base:.2f} (auto-damp reset)", flush=True)

                if imu is not None and stabilizer is not None:
                    imu.update()
                    if imu_enabled:
                        gx, gy = imu.get_rates_rad_s()
                        quat, damped = stabilizer.compute(
                            imu.roll,
                            imu.pitch,
                            gx,
                            gy,
                            is_trot=(state.now_state == RState.TROT),
                        )
                        if damped:
                            print(f"\n[IMU AUTO-DAMP] {stabilizer.last_event_msg}", flush=True)
                        state.quat_orientation = quat
                    else:
                        state.quat_orientation = np.array([1.0, 0.0, 0.0, 0.0])
                else:
                    state.quat_orientation = np.array([1.0, 0.0, 0.0, 0.0])

                if command.activate_event and state.now_state == RState.REST:
                    hardware_interface.set_led_blue(False)
                    break

                if command.trot_event:
                    if state.now_state == RState.REST:
                        hardware_interface.set_led_blue(True)
                        print("\n[MODE] TROT ON", flush=True)
                    else:
                        hardware_interface.set_led_blue(False)
                        print("\n[MODE] REST", flush=True)

                controller.run(state, command)
                hardware_interface.set_actuator_positions(state.joint_angles)

                now = time.monotonic()
                if now - last_print >= 0.25:
                    last_print = now
                    mode_name = state.now_state.name
                    vx, vy = command.horizontal_velocity
                    if imu is not None and stabilizer is not None:
                        r_deg, p_deg = imu.get_roll_pitch_deg()
                        kp_tag = (
                            f"Kp={stabilizer.effective_kp:.2f}*"
                            if stabilizer.gain_scale < 0.999
                            else f"Kp={stabilizer.effective_kp:.2f}"
                        )
                        imu_str = (
                            f"IMU:{'ON ' if imu_enabled else 'OFF'}({kp_tag}) "
                            f"r={r_deg:+5.1f} p={p_deg:+5.1f}"
                        )
                    else:
                        imu_str = "IMU:N/A"
                    sys.stdout.write(
                        f"\r[{mode_name:5s}] vx={vx:+.2f} vy={vy:+.2f} yaw={command.yaw_rate:+.2f} "
                        f"z={command.height:+.3f} | {imu_str}   "
                    )
                    sys.stdout.flush()

                dt = time.monotonic() - t0
                sleep_time = config.dt - dt
                if sleep_time >= config.dt_min_sleep:
                    time.sleep(sleep_time)
    finally:
        print("\n[SHUTDOWN] Stopping all 12 servos safely...", flush=True)
        kbd.close()
        if imu is not None:
            imu.close()
        hardware_interface.deactivate()
        hardware_interface.set_led_green(False)
        hardware_interface.set_led_blue(False)
        hardware_interface.close()
        print("[SHUTDOWN] Done. All servo outputs are LOW.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
