#!/usr/bin/env python3
"""50 Hz RL policy runner for PrintPupper v0.2 on Raspberry Pi 5.

Integrates directly with the Pi 5 RP1 PIO hardware stack:
  - IMU:  rp1_pio_pwm.mpu6050_imu.MPU6050IMU (via src/rl/imu_adapter.py)
  - PWM:  src/HardwareInterface.py (RP1 PIO 100 Hz, 270-deg servo_profile.json, ServoCalibration.py)
  - MLP:  src/rl/policy_numpy.py (zero-dependency NumPy inference, < 0.2 ms on Pi 5)

Observation ordering matches Isaac Lab ObservationManager EXACTLY:
  Term-major history flattening:
    [base_ang_vel(t-(H-1)..t0), projected_gravity(t-(H-1)..t0),
     velocity_commands(t-(H-1)..t0), last_action(t-(H-1)..t0)]
  On startup/reset, all H slots are filled with the initial reading (matching CircularBuffer).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import select
import signal
import sys
import termios
import time
import tty
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1])
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Config import Configuration
from HardwareInterface import HardwareInterface
from rl.imu_adapter import MockIMUAdapter, PrintPupperIMUAdapter
from rl.joint_mapping import (
    DEFAULT_CALIB_REF_ANGLES_RAD,
    DEFAULT_SAFE_LIMITS_RAD,
    JointMapper,
    load_sim_to_hw_signs,
)
from rl.policy_numpy import NumpyMLPPolicy

DEFAULT_POLICY_DIR = Path(__file__).resolve().parent / "policies"


class TermMajorHistoryBuffer:
    """Exact NumPy replica of Isaac Lab ObservationManager's per-term CircularBuffer."""

    def __init__(self, term_specs: List[tuple[str, int]], history_length: int) -> None:
        self.term_specs = list(term_specs)
        self.history_length = max(1, int(history_length))
        self._buffers: Dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=self.history_length) for name, _ in self.term_specs
        }
        self._initialized = False

    def reset(self) -> None:
        for buf in self._buffers.values():
            buf.clear()
        self._initialized = False

    def append_and_flatten(self, term_values: Dict[str, np.ndarray]) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for name, dim in self.term_specs:
            val = np.asarray(term_values[name], dtype=np.float32).reshape(dim)
            buf = self._buffers[name]
            if not self._initialized:
                buf.clear()
                for _ in range(self.history_length):
                    buf.append(val.copy())
            else:
                buf.append(val.copy())
            # Oldest -> newest flattened per term (matches CircularBuffer.buffer.reshape(N, -1))
            chunks.append(np.concatenate(list(buf), axis=0))
        self._initialized = True
        return np.concatenate(chunks, axis=0)


class NonBlockingKeyboard:
    """Optional non-blocking terminal reader for WASD/QE velocity control + Space stop."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled and sys.stdin.isatty()
        self._orig_settings = None

    def __enter__(self) -> "NonBlockingKeyboard":
        if self.enabled:
            self._orig_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled and self._orig_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._orig_settings)

    def poll_key(self) -> str | None:
        if not self.enabled:
            return None
        rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not rlist:
            return None
        return sys.stdin.read(1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run exported PrintPupper Sim2Real RL policy on Pi 5.")
    parser.add_argument(
        "--policy",
        type=Path,
        default=DEFAULT_POLICY_DIR / "printpupper_candC_rough_v2.npz",
        help="Path to exported .npz policy weights.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to deploy_config.json (auto-detected next to --policy if omitted).",
    )
    parser.add_argument("--vx", type=float, default=0.0, help="Initial forward velocity command [m/s].")
    parser.add_argument("--vy", type=float, default=0.0, help="Initial lateral velocity command [m/s].")
    parser.add_argument("--wz", type=float, default=0.0, help="Initial yaw rate command [rad/s].")
    parser.add_argument("--keyboard", action="store_true", help="Enable WASD/QE keyboard velocity control.")
    parser.add_argument(
        "--stand-test",
        action="store_true",
        help="Disable tilt emergency cutoff so you can tilt the robot by hand on its stand.",
    )
    parser.add_argument("--mock-imu", action="store_true", help="Use synthetic IMU (for PC dry-run).")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = infinite).")
    parser.add_argument("--soft-start-s", type=float, default=1.5, help="Ramp duration to neutral pose [s].")
    parser.add_argument("--max-tilt-deg", type=float, default=45.0, help="Emergency cutoff roll/pitch [deg].")
    parser.add_argument("--action-scale-mult", type=float, default=1.0, help="Optional extra safety scale (0..1).")
    parser.add_argument("--log-csv", type=Path, default=None, help="Optional CSV path for telemetry logging.")
    args = parser.parse_args()

    policy = NumpyMLPPolicy(args.policy, args.config)
    cfg = policy.deploy_cfg
    if not cfg:
        raise FileNotFoundError(f"deploy_config.json not found next to {args.policy}")

    control_dt = float(cfg.get("control_dt", 0.02))
    action_scale = float(cfg.get("action_scale", 0.35)) * float(args.action_scale_mult)
    action_clip = float(cfg.get("action_clip", 2.0))
    action_ema_alpha = float(cfg.get("action_ema_alpha", 1.0))
    action_max_delta = float(cfg.get("action_max_delta_per_step", 0.0))
    gait_clock_hz = float(cfg.get("gait_clock_hz", 0.0))
    history_length = int(cfg.get("history_length", 10))
    joint_names: List[str] = list(cfg["active_joint_names"])
    term_specs = [(t["name"], int(t["dim"])) for t in cfg["policy_obs_terms"]]
    cmd_limits = cfg.get(
        "command_limits",
        {"vx": [-0.15, 0.30], "vy": [-0.12, 0.12], "wz": [-1.0, 1.0]},
    )

    robot_cfg = Configuration()
    hw = HardwareInterface(robot_cfg)
    signs = load_sim_to_hw_signs()
    calib_ofst_deg = np.rad2deg(DEFAULT_CALIB_REF_ANGLES_RAD) - hw.servo_params.neutral_angle_degrees
    print(f"[RL] Applied calibration offsets (deg) [FR, FL, BR, BL]:\n{np.round(calib_ofst_deg, 2)}")
    mapper = JointMapper(
        joint_names=joint_names,
        neutral_angles_rad=DEFAULT_CALIB_REF_ANGLES_RAD,
        sim_to_hw_signs=signs,
        limits_rad=DEFAULT_SAFE_LIMITS_RAD,
        max_step_rad=action_max_delta if action_max_delta > 0.0 else 0.15,
    )

    imu = MockIMUAdapter() if args.mock_imu else PrintPupperIMUAdapter(calibrate=False)
    if not args.mock_imu:
        print("[RL] Keep robot completely STILL for MPU gyro bias calibration (~1.2 s)...", flush=True)
        for attempt in range(5):
            imu.imu.calibrate_stationary(140)
            time.sleep(0.05)
            chk = imu.read()
            w_norm = float(np.linalg.norm(chk.base_ang_vel))
            if w_norm < 0.08:
                print(
                    f"[RL] IMU calibrated OK (attempt {attempt + 1}): "
                    f"w=({chk.base_ang_vel[0]:+.3f},{chk.base_ang_vel[1]:+.3f},{chk.base_ang_vel[2]:+.3f}) rad/s, "
                    f"g=({chk.projected_gravity[0]:+.3f},{chk.projected_gravity[1]:+.3f},{chk.projected_gravity[2]:+.3f})",
                    flush=True,
                )
                break
            print(
                f"[RL] Robot moved during IMU calibration (|w|={w_norm:.2f} rad/s); retrying...",
                flush=True,
            )
    history = TermMajorHistoryBuffer(term_specs, history_length)

    stop = {"flag": False, "reason": "user"}
    signal.signal(signal.SIGINT, lambda s, f: stop.update(flag=True, reason="SIGINT"))
    signal.signal(signal.SIGTERM, lambda s, f: stop.update(flag=True, reason="SIGTERM"))

    cmd = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
    last_action = np.zeros(12, dtype=np.float32)
    filtered_sim_deltas = np.zeros(12, dtype=np.float32)
    max_tilt_rad = math.radians(args.max_tilt_deg)

    csv_file = None
    csv_writer = None
    if args.log_csv is not None:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        csv_file = args.log_csv.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            ["t_s", "vx", "vy", "wz", "wx", "wy", "wz_imu", "gx", "gy", "gz", "infer_ms"]
            + [f"act_{n}" for n in joint_names]
        )

    print(
        f"[RL] Policy loaded: {args.policy.name} | obs_dim={policy.obs_dim} | "
        f"dt={control_dt*1000:.1f}ms ({1.0/control_dt:.0f}Hz) | scale={action_scale:.3f} | H={history_length}"
    )
    if args.keyboard:
        print("[RL] Keyboard: W/S=vx, A/D=vy, Q/E=yaw, SPACE=zero cmd, X/ESC=E-STOP")

    try:
        # 1. Soft-start to calibrated neutral pose
        neutral_hw = mapper.sim_deltas_to_hw_angles(np.zeros(12, dtype=np.float32), apply_rate_limit=False)
        hw.send_servo_commands(neutral_hw)
        if args.soft_start_s > 0.0:
            t_soft_end = time.monotonic() + args.soft_start_s
            while not stop["flag"] and time.monotonic() < t_soft_end:
                imu.read()
                time.sleep(min(0.02, control_dt))

        # 2. Main 50 Hz RL control loop
        t0 = time.monotonic()
        step_count = 0
        infer_ms_accum = 0.0
        with NonBlockingKeyboard(args.keyboard) as kb:
            while not stop["flag"]:
                loop_start = time.monotonic()
                elapsed = loop_start - t0
                if args.duration > 0.0 and elapsed >= args.duration:
                    stop.update(flag=True, reason="duration_complete")
                    break

                key = kb.poll_key()
                if key is not None:
                    k = key.lower()
                    if k == "w":
                        cmd[0] = np.clip(cmd[0] + 0.05, cmd_limits["vx"][0], cmd_limits["vx"][1])
                    elif k == "s":
                        cmd[0] = np.clip(cmd[0] - 0.05, cmd_limits["vx"][0], cmd_limits["vx"][1])
                    elif k == "a":
                        cmd[1] = np.clip(cmd[1] + 0.04, cmd_limits["vy"][0], cmd_limits["vy"][1])
                    elif k == "d":
                        cmd[1] = np.clip(cmd[1] - 0.04, cmd_limits["vy"][0], cmd_limits["vy"][1])
                    elif k == "q":
                        cmd[2] = np.clip(cmd[2] + 0.20, cmd_limits["wz"][0], cmd_limits["wz"][1])
                    elif k == "e":
                        cmd[2] = np.clip(cmd[2] - 0.20, cmd_limits["wz"][0], cmd_limits["wz"][1])
                    elif k == " ":
                        cmd[:] = 0.0
                    elif k in ("x", "\x1b"):
                        stop.update(flag=True, reason="keyboard_estop")
                        break

                reading = imu.read()
                if not args.stand_test and (
                    abs(reading.roll_rad) > max_tilt_rad or abs(reading.pitch_rad) > max_tilt_rad
                ):
                    stop.update(
                        flag=True,
                        reason=f"tilt_cutoff(roll={math.degrees(reading.roll_rad):.1f}deg, pitch={math.degrees(reading.pitch_rad):.1f}deg)",
                    )
                    break

                obs_terms = {
                    "base_ang_vel": reading.base_ang_vel,
                    "projected_gravity": reading.projected_gravity,
                    "velocity_commands": cmd,
                    "actions": last_action,
                }
                if gait_clock_hz > 0.0:
                    is_moving = (np.linalg.norm(cmd[:2]) > 0.03) or (abs(float(cmd[2])) > 0.06)
                    if is_moving:
                        ph = 2.0 * math.pi * gait_clock_hz * (step_count * control_dt)
                        obs_terms["gait_clock"] = np.array([math.sin(ph), math.cos(ph)], dtype=np.float32)
                    else:
                        obs_terms["gait_clock"] = np.zeros(2, dtype=np.float32)
                obs_vec = history.append_and_flatten(obs_terms)

                t_inf0 = time.perf_counter()
                raw_action = policy(obs_vec)
                infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                infer_ms_accum += infer_ms

                clipped_action = np.clip(raw_action, -action_clip, action_clip)
                sim_deltas = clipped_action * action_scale
                if 0.0 < action_ema_alpha < 1.0:
                    target_deltas = action_ema_alpha * sim_deltas + (1.0 - action_ema_alpha) * filtered_sim_deltas
                else:
                    target_deltas = sim_deltas
                if action_max_delta > 0.0:
                    step_delta = np.clip(target_deltas - filtered_sim_deltas, -action_max_delta, action_max_delta)
                    filtered_sim_deltas = filtered_sim_deltas + step_delta
                else:
                    filtered_sim_deltas = target_deltas
                hw_angles = mapper.sim_deltas_to_hw_angles(filtered_sim_deltas, apply_rate_limit=False)
                hw.send_servo_commands(hw_angles)
                last_action = clipped_action

                if csv_writer is not None:
                    csv_writer.writerow(
                        [f"{elapsed:.4f}", f"{cmd[0]:.3f}", f"{cmd[1]:.3f}", f"{cmd[2]:.3f}"]
                        + [f"{v:.4f}" for v in reading.base_ang_vel]
                        + [f"{v:.4f}" for v in reading.projected_gravity]
                        + [f"{infer_ms:.3f}"]
                        + [f"{v:.4f}" for v in clipped_action]
                    )

                step_count += 1
                if step_count % 25 == 0:
                    print(
                        f"\rt={elapsed:5.1f}s | cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) | "
                        f"g=({reading.projected_gravity[0]:+.2f},{reading.projected_gravity[1]:+.2f},{reading.projected_gravity[2]:+.2f}) | "
                        f"infer={infer_ms_accum/step_count:.2f}ms   ",
                        end="",
                        flush=True,
                    )

                sleep_s = control_dt - (time.monotonic() - loop_start)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
    finally:
        print(f"\n[RL] Stopping ({stop['reason']}). Deactivating servos...")
        hw.deactivate()
        if hasattr(hw.pigpio, "stop"):
            hw.pigpio.stop()
        imu.close()
        if csv_file is not None:
            csv_file.close()
        print("[RL] Shutdown complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
