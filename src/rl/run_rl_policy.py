#!/usr/bin/env python3
"""50 Hz RL policy & Fall-Recovery runner for PrintPupper v0.2 on Raspberry Pi 5.

Integrates directly with the Pi 5 RP1 PIO hardware stack:
  - IMU:  rp1_pio_pwm.mpu6050_imu.MPU6050IMU (via 3D SO(3) gravity filter in src/rl/imu_adapter.py)
  - PWM:  src/HardwareInterface.py (RP1 PIO 100 Hz, 270-deg servo_profile.json, ServoCalibration.py)
  - MLP:  src/rl/policy_numpy.py (zero-dependency NumPy inference, < 0.2 ms on Pi 5)
  - REC:  src/rl/recovery_controller.py (--recover algo | recB -> neutral -> CandC-Rough walk)

Observation ordering matches Isaac Lab ObservationManager EXACTLY:
  Term-major history flattening (oldest -> newest per term).
  On startup/reset, all H slots are filled with the initial reading (matching CircularBuffer).
"""

from __future__ import annotations

import argparse
import csv
import math
import select
import signal
import sys
import termios
import time
import tty
from pathlib import Path
from typing import List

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
    DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
    DEFAULT_RECOVERY_MAX_PIN_DIST_M,
    DEFAULT_SAFE_LIMITS_RAD,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    WALK_PER_JOINT_LIMITS_RAD,
    JointMapper,
    load_sim_to_hw_signs,
)
from rl.policy_numpy import NumpyMLPPolicy, TermMajorHistoryBuffer  # noqa: F401
from rl.recovery_controller import (
    AlgorithmicRecoveryController,
    RecoverySupervisor,
    RLRecoveryController,
)

DEFAULT_POLICY_DIR = Path(__file__).resolve().parent / "policies"


class NonBlockingKeyboard:
    """Optional non-blocking terminal reader for WASD/QE velocity control + R recovery + Space stop."""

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


def widen_pwm_window_for_recovery(hw: HardwareInterface) -> tuple[int, int]:
    """Safely widen software PWM clamp for DS3235 270-deg recovery range (still inside [500, 2500] us).

    Legacy rp1_pio_pwm/servo_profile.json keeps model_span_deg=180.0 ([833, 2167] us = +/-90 deg)
    for run_robot.py safety. Fall recovery requires thigh/upperknee up to +1.80 rad (+103 deg)
    plus calibration offsets, which fits comfortably inside [550, 2450] us on DS3235 270-deg servos.
    """
    span_us = int(round(2.05 * float(hw.servo_params.pwm_usec_per_rad)))
    neutral_us = int(hw.servo_params.pwm_usec_neutral)
    new_min = max(550, neutral_us - span_us)
    new_max = min(2450, neutral_us + span_us)
    hw.servo_params.pwm_usec_min = min(int(hw.servo_params.pwm_usec_min), new_min)
    hw.servo_params.pwm_usec_max = max(int(hw.servo_params.pwm_usec_max), new_max)
    return int(hw.servo_params.pwm_usec_min), int(hw.servo_params.pwm_usec_max)


def safe_unwind_before_deactivate(
    hw: HardwareInterface,
    mapper: JointMapper,
    start_sim_deltas: np.ndarray,
    duration_s: float = 0.75,
    dt: float = 0.02,
    skip_sleep: bool = False,
) -> np.ndarray:
    """Smoothly relax all 12 joints to low-stress neutral (0 rad, uk==th==0) before PWM off.

    DS3235 digital servos continue holding their last commanded angle after PWM drops to 0 V
    until power is removed. Leaving a servo at an extreme recovery angle (+1.80 rad) or large
    4-bar linkage spread (|uk - th| > 30 deg) causes stall overheating. Unwinding gently to
    neutral (0.0 rad) first minimizes linkage stress and holding current.
    """
    q0 = np.asarray(start_sim_deltas, dtype=np.float32).reshape(12).copy()
    if float(np.max(np.abs(q0))) < 0.05 or duration_s <= 0.0:
        return q0
    n_steps = max(2, int(round(duration_s / max(1e-3, dt))))
    print(
        f"[RL] DS3235 thermal guard: unwinding joints to low-stress neutral over {duration_s:.2f}s "
        "(press Ctrl+C again to skip)...",
        flush=True,
    )
    prev_handler = signal.getsignal(signal.SIGINT)
    abort = {"flag": False}

    def _abort_unwind(sig, frame) -> None:
        del sig, frame
        abort["flag"] = True

    signal.signal(signal.SIGINT, _abort_unwind)
    last_q = q0
    try:
        for i in range(1, n_steps + 1):
            if abort["flag"]:
                print("[RL] Unwind interrupted by second Ctrl+C.", flush=True)
                break
            alpha = i / float(n_steps)
            last_q = ((1.0 - alpha) * q0).astype(np.float32)
            hw_angles = mapper.sim_deltas_to_hw_angles(last_q, apply_rate_limit=False)
            hw.send_servo_commands(hw_angles)
            if not skip_sleep:
                time.sleep(dt)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
    return last_q


def main() -> int:
    parser = argparse.ArgumentParser(description="Run exported PrintPupper Sim2Real RL policy on Pi 5.")
    parser.add_argument(
        "--policy",
        type=Path,
        default=DEFAULT_POLICY_DIR / "printpupper_candC_rough_v2.npz",
        help="Path to exported .npz walking policy weights.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to walking deploy_config.json (auto-detected next to --policy if omitted).",
    )
    parser.add_argument(
        "--recover",
        type=str,
        choices=["none", "algo", "recB"],
        default="none",
        help="Enable fall recovery backend: 'none' (default), 'algo' (non-RL, recommended first), or 'recB' (RL).",
    )
    parser.add_argument(
        "--recover-policy",
        type=Path,
        default=DEFAULT_POLICY_DIR / "printpupper_recB_strict_linkage.npz",
        help="Path to exported RecB .npz weights (used when --recover recB).",
    )
    parser.add_argument(
        "--recover-config",
        type=Path,
        default=DEFAULT_POLICY_DIR / "recover_recB_config.json",
        help="Path to recover_recB_config.json (used when --recover recB).",
    )
    parser.add_argument(
        "--recover-only",
        action="store_true",
        help="Stay calmly in neutral stand after recovery instead of transitioning into walking.",
    )
    parser.add_argument(
        "--recover-speed",
        type=float,
        default=1.0,
        help="Speed scale for recovery motion (e.g. 0.75 for gentler first floor test; range 0.35..1.25).",
    )
    parser.add_argument(
        "--max-recover-secs",
        type=float,
        default=8.0,
        help="Safety timeout [s] for a single recovery attempt before safe unwind & stop.",
    )
    parser.add_argument(
        "--max-link-diff-deg",
        type=float,
        default=round(math.degrees(DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD), 1),
        help="Max allowed |upperknee - thigh| spread [deg] during recovery (default 27.5 deg = 0.48 rad).",
    )
    parser.add_argument(
        "--max-pin-dist-mm",
        type=float,
        default=round(DEFAULT_RECOVERY_MAX_PIN_DIST_M * 1000.0, 1),
        help="Max allowed 4-bar pin distance |P1(uk)-Kc(th)| [mm] (default 137.0 mm / 150 mm -> mu<=131 deg).",
    )
    parser.add_argument(
        "--max-lr-sh-sum-rad",
        type=float,
        default=DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
        help="Max dorsal L-R outward shoulder sum sh_out_L + sh_out_R [rad] at high thigh (default 1.50 rad -> >=57mm gap).",
    )
    parser.add_argument(
        "--unwind-s",
        type=float,
        default=0.75,
        help="Duration [s] to relax joints to neutral before PWM off (DS3235 thermal protection).",
    )
    parser.add_argument("--vx", type=float, default=0.0, help="Initial forward velocity command [m/s].")
    parser.add_argument("--vy", type=float, default=0.0, help="Initial lateral velocity command [m/s].")
    parser.add_argument("--wz", type=float, default=0.0, help="Initial yaw rate command [rad/s].")
    parser.add_argument("--keyboard", action="store_true", help="Enable WASD/QE velocity control (+ R for recovery).")
    parser.add_argument(
        "--stand-test",
        action="store_true",
        help="Disable tilt emergency cutoff so you can tilt the robot by hand on its stand.",
    )
    parser.add_argument("--mock-imu", action="store_true", help="Use synthetic IMU (for PC dry-run).")
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = infinite).")
    parser.add_argument("--soft-start-s", type=float, default=1.5, help="Ramp/countdown duration before control [s].")
    parser.add_argument("--max-tilt-deg", type=float, default=45.0, help="Emergency cutoff tilt [deg] when --recover none.")
    parser.add_argument("--action-scale-mult", type=float, default=1.0, help="Optional extra safety scale (0..1) for walking.")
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

    walk_mapper = JointMapper(
        joint_names=joint_names,
        neutral_angles_rad=DEFAULT_CALIB_REF_ANGLES_RAD,
        sim_to_hw_signs=signs,
        limits_rad=DEFAULT_SAFE_LIMITS_RAD,
        per_joint_limits_rad=WALK_PER_JOINT_LIMITS_RAD,
        max_step_rad=action_max_delta if action_max_delta > 0.0 else 0.15,
    )

    recover_enabled = args.recover != "none"
    max_link_diff_rad = math.radians(max(5.0, float(args.max_link_diff_deg)))
    max_pin_dist_m = max(0.110, min(0.142, float(args.max_pin_dist_mm) / 1000.0))
    max_lr_sh_sum_rad = max(0.50, min(2.90, float(args.max_lr_sh_sum_rad)))
    recover_mapper: JointMapper | None = None
    supervisor: RecoverySupervisor | None = None
    if recover_enabled:
        pmin, pmax = widen_pwm_window_for_recovery(hw)
        print(
            f"[RL] Fall recovery enabled: mode={args.recover} | recover_only={args.recover_only} | "
            f"speed={args.recover_speed:.2f} | max_link_diff={args.max_link_diff_deg:.1f}deg | "
            f"max_pin_dist={max_pin_dist_m*1000:.1f}mm | max_lr_sh_sum={max_lr_sh_sum_rad:.2f}rad | "
            f"PWM clamp=[{pmin}, {pmax}] us"
        )
        recover_mapper = JointMapper(
            joint_names=joint_names,
            neutral_angles_rad=DEFAULT_CALIB_REF_ANGLES_RAD,
            sim_to_hw_signs=signs,
            limits_rad=RECOVERY_SAFE_LIMITS_RAD,
            per_joint_limits_rad=RECOVERY_PER_JOINT_LIMITS_RAD,
            max_step_rad=0.15,
            max_link_diff_rad=max_link_diff_rad,
            max_pin_dist_m=max_pin_dist_m,
            max_lr_sh_sum_rad=max_lr_sh_sum_rad,
        )
        if args.recover == "algo":
            rec_ctrl = AlgorithmicRecoveryController(joint_names, speed_scale=args.recover_speed)
        else:
            rec_ctrl = RLRecoveryController(
                weights_path=args.recover_policy,
                config_path=args.recover_config,
                expected_joint_names=joint_names,
                speed_scale=args.recover_speed,
            )
        supervisor = RecoverySupervisor(
            controller=rec_ctrl,
            recover_only=args.recover_only,
            max_recover_s=args.max_recover_secs,
            max_link_diff_rad=max_link_diff_rad,
            max_pin_dist_m=max_pin_dist_m,
            max_lr_sh_sum_rad=max_lr_sh_sum_rad,
        )

    imu = MockIMUAdapter() if args.mock_imu else PrintPupperIMUAdapter(calibrate=False)
    if not args.mock_imu:
        print("[RL] Keep robot completely STILL for MPU gyro bias calibration (~1.2 s)...", flush=True)
        for attempt in range(5):
            imu.imu.calibrate_stationary(140)
            imu.reset_filter()
            time.sleep(0.05)
            chk = imu.read()
            w_norm = float(np.linalg.norm(chk.base_ang_vel))
            if w_norm < 0.08:
                print(
                    f"[RL] IMU calibrated OK (attempt {attempt + 1}): "
                    f"w=({chk.base_ang_vel[0]:+.3f},{chk.base_ang_vel[1]:+.3f},{chk.base_ang_vel[2]:+.3f}) rad/s, "
                    f"g=({chk.projected_gravity[0]:+.3f},{chk.projected_gravity[1]:+.3f},{chk.projected_gravity[2]:+.3f}), "
                    f"tilt={math.degrees(chk.tilt_rad):.1f}deg",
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
            + ["state"]
        )

    print(
        f"[RL] Walk policy: {args.policy.name} | obs_dim={policy.obs_dim} | "
        f"dt={control_dt*1000:.1f}ms ({1.0/control_dt:.0f}Hz) | scale={action_scale:.3f} | H={history_length}"
    )
    if args.keyboard:
        rec_hint = ", R=manual recover" if recover_enabled else ""
        print(f"[RL] Keyboard: W/S=vx, A/D=vy, Q/E=yaw, SPACE=zero cmd{rec_hint}, X/ESC=E-STOP")

    servos_energized = False
    try:
        # 1. Inspect initial pose & perform safe soft-start
        init_reading = imu.read()
        starts_fallen = False
        if supervisor is not None:
            starts_fallen = supervisor.initialize(init_reading.projected_gravity)

        if starts_fallen:
            print(
                f"[RL] Robot starts tilted ({math.degrees(init_reading.tilt_rad):.1f} deg) — "
                f"keeping servos OFF for {args.soft_start_s:.1f}s countdown before RECOVER ({args.recover})...",
                flush=True,
            )
            if args.soft_start_s > 0.0:
                t_soft_end = time.monotonic() + args.soft_start_s
                while not stop["flag"] and time.monotonic() < t_soft_end:
                    init_reading = imu.read()
                    time.sleep(min(0.02, control_dt))
            if supervisor is not None and not stop["flag"]:
                supervisor.trigger_recovery(init_reading.projected_gravity, np.zeros(12, dtype=np.float32))
        else:
            neutral_hw = walk_mapper.sim_deltas_to_hw_angles(np.zeros(12, dtype=np.float32), apply_rate_limit=False)
            hw.send_servo_commands(neutral_hw)
            servos_energized = True
            if args.soft_start_s > 0.0:
                t_soft_end = time.monotonic() + args.soft_start_s
                while not stop["flag"] and time.monotonic() < t_soft_end:
                    imu.read()
                    time.sleep(min(0.02, control_dt))

        # 2. Main 50 Hz control loop
        t0 = time.monotonic()
        step_count = 0
        walk_step_count = 0
        infer_ms_accum = 0.0
        prev_state = supervisor.state if supervisor is not None else RecoverySupervisor.STATE_WALK

        with NonBlockingKeyboard(args.keyboard) as kb:
            while not stop["flag"]:
                loop_start = time.monotonic()
                elapsed = loop_start - t0
                if args.duration > 0.0 and elapsed >= args.duration:
                    stop.update(flag=True, reason="duration_complete")
                    break

                reading = imu.read()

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
                    elif k == "r" and supervisor is not None:
                        supervisor.trigger_recovery(reading.projected_gravity, filtered_sim_deltas)
                        print(f"\n[RL] Manual recovery triggered ({args.recover})!", flush=True)
                    elif k in ("x", "\x1b"):
                        stop.update(flag=True, reason="keyboard_estop")
                        break

                # Tilt emergency cutoff applies ONLY when fall recovery is disabled
                if (not recover_enabled) and (not args.stand_test) and (
                    abs(reading.roll_rad) > max_tilt_rad or abs(reading.pitch_rad) > max_tilt_rad
                ):
                    stop.update(
                        flag=True,
                        reason=f"tilt_cutoff(roll={math.degrees(reading.roll_rad):.1f}deg, pitch={math.degrees(reading.pitch_rad):.1f}deg)",
                    )
                    break

                t_inf0 = time.perf_counter()
                cur_state = RecoverySupervisor.STATE_WALK
                log_action = np.zeros(12, dtype=np.float32)

                if supervisor is not None:
                    res = supervisor.step(
                        projected_gravity=reading.projected_gravity,
                        base_ang_vel=reading.base_ang_vel,
                        current_sim_deltas=filtered_sim_deltas,
                        dt=control_dt,
                    )
                    cur_state = res.state
                    if res.timed_out:
                        stop.update(flag=True, reason=f"recovery_timeout({args.max_recover_secs:.1f}s)")
                        break
                    if cur_state != prev_state:
                        print(
                            f"\n[RL] State: {prev_state} -> {cur_state} "
                            f"(tilt={math.degrees(reading.tilt_rad):.1f}deg)",
                            flush=True,
                        )
                        prev_state = cur_state
                    if res.just_entered_walk:
                        history.reset()
                        last_action.fill(0.0)
                        filtered_sim_deltas.fill(0.0)
                        walk_mapper.reset()
                        walk_step_count = 0

                    if res.sim_deltas_rad is not None:
                        filtered_sim_deltas = res.sim_deltas_rad
                        active_mapper = recover_mapper if (res.use_recovery_limits and recover_mapper is not None) else walk_mapper
                        hw_angles = active_mapper.sim_deltas_to_hw_angles(filtered_sim_deltas, apply_rate_limit=False)
                        hw.send_servo_commands(hw_angles)
                        servos_energized = True
                        log_action = filtered_sim_deltas
                        infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                        infer_ms_accum += infer_ms

                if cur_state == RecoverySupervisor.STATE_WALK:
                    obs_terms = {
                        "base_ang_vel": reading.base_ang_vel,
                        "projected_gravity": reading.projected_gravity,
                        "velocity_commands": cmd,
                        "actions": last_action,
                    }
                    if gait_clock_hz > 0.0:
                        is_moving = (np.linalg.norm(cmd[:2]) > 0.03) or (abs(float(cmd[2])) > 0.06)
                        if is_moving:
                            ph = 2.0 * math.pi * gait_clock_hz * (walk_step_count * control_dt)
                            obs_terms["gait_clock"] = np.array([math.sin(ph), math.cos(ph)], dtype=np.float32)
                        else:
                            obs_terms["gait_clock"] = np.zeros(2, dtype=np.float32)
                    obs_vec = history.append_and_flatten(obs_terms)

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
                    hw_angles = walk_mapper.sim_deltas_to_hw_angles(filtered_sim_deltas, apply_rate_limit=False)
                    hw.send_servo_commands(hw_angles)
                    servos_energized = True
                    last_action = clipped_action
                    log_action = clipped_action
                    walk_step_count += 1

                if csv_writer is not None:
                    csv_writer.writerow(
                        [f"{elapsed:.4f}", f"{cmd[0]:.3f}", f"{cmd[1]:.3f}", f"{cmd[2]:.3f}"]
                        + [f"{v:.4f}" for v in reading.base_ang_vel]
                        + [f"{v:.4f}" for v in reading.projected_gravity]
                        + [f"{infer_ms:.3f}"]
                        + [f"{v:.4f}" for v in log_action]
                        + [cur_state]
                    )

                step_count += 1
                if step_count % 25 == 0:
                    print(
                        f"\rt={elapsed:5.1f}s [{cur_state:13s}] | tilt={math.degrees(reading.tilt_rad):5.1f}d | "
                        f"cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}) | "
                        f"g=({reading.projected_gravity[0]:+.2f},{reading.projected_gravity[1]:+.2f},{reading.projected_gravity[2]:+.2f}) | "
                        f"infer={infer_ms_accum/step_count:.2f}ms   ",
                        end="",
                        flush=True,
                    )

                sleep_s = control_dt - (time.monotonic() - loop_start)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
    finally:
        print(f"\n[RL] Stopping ({stop['reason']}).")
        if servos_energized and args.unwind_s > 0.0:
            unwind_mapper = recover_mapper if recover_mapper is not None else walk_mapper
            safe_unwind_before_deactivate(
                hw=hw,
                mapper=unwind_mapper,
                start_sim_deltas=filtered_sim_deltas,
                duration_s=args.unwind_s,
                dt=control_dt,
            )
        print("[RL] Deactivating servos...")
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
