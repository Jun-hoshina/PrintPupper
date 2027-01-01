#!/usr/bin/env python3
"""Unit tests for PrintPupper Pi 5 RL & Fall Recovery deployment modules (runs without hardware or PyTorch)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rl.imu_adapter import (
    GravityVectorFilter,
    acc_to_isaac_gravity,
    controller_rp_to_isaac_gravity,
    isaac_gravity_to_rp_tilt,
)
from rl.joint_mapping import (
    DEFAULT_CALIB_REF_ANGLES_RAD,
    DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
    DEFAULT_RECOVERY_MAX_PIN_DIST_M,
    DEFAULT_SAFE_LIMITS_RAD,
    DEFAULT_SIM_TO_HW_SIGNS,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    WALK_PER_JOINT_LIMITS_RAD,
    JointMapper,
    build_joint_limit_arrays,
    build_leg_thigh_knee_pairs,
    build_lr_shoulder_thigh_pairs,
    clamp_sim_deltas_with_link_guard,
    compute_4bar_pin_distance_m,
    compute_lr_knee_gap_m,
)
from rl.policy_numpy import NumpyMLPPolicy
from rl.recovery_controller import (
    AlgorithmicRecoveryController,
    RecoverySupervisor,
    RLRecoveryController,
)
from rl.run_rl_policy import TermMajorHistoryBuffer, safe_unwind_before_deactivate, widen_pwm_window_for_recovery

POLICIES_DIR = Path(__file__).resolve().parents[1] / "policies"


class TestIMUAdapter(unittest.TestCase):
    def test_level_gravity(self) -> None:
        g = controller_rp_to_isaac_gravity(0.0, 0.0)
        np.testing.assert_allclose(g, [0.0, 0.0, -1.0], atol=1e-6)

    def test_nose_up_positive_controller_pitch(self) -> None:
        g = controller_rp_to_isaac_gravity(0.0, math.radians(30.0))
        self.assertLess(g[0], -0.49)
        self.assertAlmostEqual(g[1], 0.0, places=6)
        self.assertAlmostEqual(g[2], -math.cos(math.radians(30.0)), places=5)
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=6)

    def test_left_down_positive_controller_roll(self) -> None:
        g = controller_rp_to_isaac_gravity(math.radians(30.0), 0.0)
        self.assertAlmostEqual(g[0], 0.0, places=6)
        self.assertGreater(g[1], 0.49)
        self.assertAlmostEqual(g[2], -math.cos(math.radians(30.0)), places=5)
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=6)

    def test_acc_mapping_matches_controller_rp_for_all_signs(self) -> None:
        """Verify acc_to_isaac_gravity agrees with mpu6050_imu _accel_angles across roll/pitch signs."""
        for roll_sign in (-1.0, 1.0):
            for pitch_sign in (-1.0, 1.0):
                # Level: acc = [0, 0, +1] -> g = [0, 0, -1]
                np.testing.assert_allclose(
                    acc_to_isaac_gravity(np.array([0.0, 0.0, 1.0]), roll_sign, pitch_sign),
                    [0.0, 0.0, -1.0],
                    atol=1e-6,
                )
                # Upside-down: acc = [0, 0, -1] -> g = [0, 0, +1]
                np.testing.assert_allclose(
                    acc_to_isaac_gravity(np.array([0.0, 0.0, -1.0]), roll_sign, pitch_sign),
                    [0.0, 0.0, 1.0],
                    atol=1e-6,
                )
                # Nose up +30 deg: raw_pitch = atan2(-ax, az) = 30deg * pitch_sign -> ax = -pitch_sign * sin(30)
                s30, c30 = math.sin(math.radians(30.0)), math.cos(math.radians(30.0))
                acc_nose_up = np.array([-pitch_sign * s30, 0.0, c30])
                np.testing.assert_allclose(
                    acc_to_isaac_gravity(acc_nose_up, roll_sign, pitch_sign),
                    controller_rp_to_isaac_gravity(0.0, math.radians(30.0)),
                    atol=1e-5,
                )
                # Left down +30 deg: raw_roll = atan2(ay, az) = 30deg * roll_sign -> ay = roll_sign * sin(30)
                acc_left_down = np.array([0.0, roll_sign * s30, c30])
                np.testing.assert_allclose(
                    acc_to_isaac_gravity(acc_left_down, roll_sign, pitch_sign),
                    controller_rp_to_isaac_gravity(math.radians(30.0), 0.0),
                    atol=1e-5,
                )

    def test_gravity_vector_filter_no_180deg_wraparound(self) -> None:
        """SO(3) filter must smoothly track full 0 -> 90 -> 180 -> 360 deg roll with zero wrap glitch."""
        filt = GravityVectorFilter(alpha=0.98)
        dt = 0.02
        omega = math.pi  # 180 deg/s roll rate around +X
        w_isaac = np.array([omega, 0.0, 0.0], dtype=np.float32)

        # Initialize upright: acc = [0, 0, +1] -> g = [0, 0, -1]
        g = filt.update(np.array([0.0, 0.0, 1.0]), np.zeros(3), dt)
        np.testing.assert_allclose(g, [0.0, 0.0, -1.0], atol=1e-5)

        # Roll continuously through 360 deg (2.0 s = 100 steps)
        # True gravity under +X angular velocity: g(t) = [0, -sin(theta), -cos(theta)]
        # With roll_sign=-1, pitch_sign=-1: acc_true = -g_true = [0, +sin(theta), +cos(theta)]
        max_err = 0.0
        for step in range(1, 101):
            theta = omega * step * dt
            g_true = np.array([0.0, -math.sin(theta), -math.cos(theta)], dtype=np.float32)
            acc_meas = -g_true
            g_est = filt.update(acc_meas, w_isaac, dt, roll_sign=-1.0, pitch_sign=-1.0)
            err = float(np.linalg.norm(g_est - g_true))
            max_err = max(max_err, err)
            if step == 50:  # Exact 180 deg upside-down!
                self.assertGreater(g_est[2], 0.999)
                _, _, tilt = isaac_gravity_to_rp_tilt(g_est)
                self.assertAlmostEqual(math.degrees(tilt), 180.0, delta=0.5)
        self.assertLess(max_err, 1e-3)

    def test_gravity_vector_filter_starts_upside_down(self) -> None:
        filt = GravityVectorFilter(alpha=0.98)
        g = filt.update(np.array([0.0, 0.0, -1.0]), np.zeros(3), 0.02, roll_sign=-1.0, pitch_sign=-1.0)
        np.testing.assert_allclose(g, [0.0, 0.0, 1.0], atol=1e-5)
        _, _, tilt = isaac_gravity_to_rp_tilt(g)
        self.assertAlmostEqual(math.degrees(tilt), 180.0, delta=0.1)


class TestTermMajorHistoryBuffer(unittest.TestCase):
    def test_initial_fill_and_fifo_order(self) -> None:
        buf = TermMajorHistoryBuffer([("a", 2), ("b", 1)], history_length=3)
        v0 = buf.append_and_flatten({"a": np.array([1.0, 2.0]), "b": np.array([10.0])})
        np.testing.assert_allclose(v0, [1, 2, 1, 2, 1, 2, 10, 10, 10])

        v1 = buf.append_and_flatten({"a": np.array([3.0, 4.0]), "b": np.array([20.0])})
        np.testing.assert_allclose(v1, [1, 2, 1, 2, 3, 4, 10, 10, 20])

        v2 = buf.append_and_flatten({"a": np.array([5.0, 6.0]), "b": np.array([30.0])})
        np.testing.assert_allclose(v2, [1, 2, 3, 4, 5, 6, 10, 20, 30])


class TestJointMapper(unittest.TestCase):
    def test_clipping_rate_limit_and_signs(self) -> None:
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        neutral = np.zeros((3, 4), dtype=np.float64)
        mapper = JointMapper(
            joint_names=names,
            neutral_angles_rad=neutral,
            sim_to_hw_signs=DEFAULT_SIM_TO_HW_SIGNS,
            limits_rad=DEFAULT_SAFE_LIMITS_RAD,
            max_step_rad=0.10,
        )
        hw = mapper.sim_deltas_to_hw_angles(np.ones(12, dtype=np.float32), apply_rate_limit=True)
        self.assertAlmostEqual(hw[0, 1], +0.10, places=5)
        self.assertAlmostEqual(hw[0, 0], -0.10, places=5)
        hw_clip = mapper.sim_deltas_to_hw_angles(np.full(12, 2.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_clip[0, 1], +0.45, places=5)
        self.assertAlmostEqual(hw_clip[1, 1], +0.80, places=5)

    def test_asymmetric_recovery_limits(self) -> None:
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        neutral = np.zeros((3, 4), dtype=np.float64)
        mapper = JointMapper(
            joint_names=names,
            neutral_angles_rad=neutral,
            sim_to_hw_signs=DEFAULT_SIM_TO_HW_SIGNS,
            limits_rad=RECOVERY_SAFE_LIMITS_RAD,
            per_joint_limits_rad=RECOVERY_PER_JOINT_LIMITS_RAD,
        )
        # Positive saturation: fl_shoulder (+1.45 * +1), bl_shoulder (+0.30 * -1), thigh (+1.55 * +1)
        hw_pos = mapper.sim_deltas_to_hw_angles(np.full(12, +3.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_pos[0, 1], +1.45, places=5)  # FL shoulder outward (clears +87d base hit)
        self.assertAlmostEqual(hw_pos[0, 3], -0.30, places=5)  # BL shoulder inward capped at +0.30 (clears +21d base hit!)
        self.assertAlmostEqual(hw_pos[1, 1], +1.55, places=5)  # FL thigh +1.55 (tensile-safe upper bound)
        # Negative saturation: fl_shoulder (-0.40 * +1), bl_shoulder (-1.45 * -1 = +1.45), upperknee (-0.90 * -1 = +0.90)
        hw_neg = mapper.sim_deltas_to_hw_angles(np.full(12, -3.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_neg[0, 1], -0.40, places=5)  # FL shoulder inward capped at -0.40 (clears -27d base hit)
        self.assertAlmostEqual(hw_neg[0, 3], +1.45, places=5)  # BL shoulder outward
        self.assertAlmostEqual(hw_neg[2, 1], +0.90, places=5)  # FL upperknee lower limit -0.90 (clears -60d thigh-servo stop!)

        # Walking mapper with WALK_PER_JOINT_LIMITS_RAD must also protect BL/BR inward (<= +0.30 rad)
        walk_mapper = JointMapper(
            joint_names=names,
            neutral_angles_rad=neutral,
            sim_to_hw_signs=DEFAULT_SIM_TO_HW_SIGNS,
            limits_rad=DEFAULT_SAFE_LIMITS_RAD,
            per_joint_limits_rad=WALK_PER_JOINT_LIMITS_RAD,
        )
        hw_walk_pos = walk_mapper.sim_deltas_to_hw_angles(np.full(12, +1.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_walk_pos[0, 3], -0.30, places=5)  # BL shoulder inward <= +0.30 rad

    def test_calibration_offset_matches_calibrate_keyboard(self) -> None:
        os.environ["PRINTPUPPER_PWM_BACKEND"] = "dummy"
        from Config import Configuration
        from HardwareInterface import HardwareInterface

        hw = HardwareInterface(Configuration())
        mapper = JointMapper(
            joint_names=list(DEFAULT_SIM_TO_HW_SIGNS.keys()),
            neutral_angles_rad=DEFAULT_CALIB_REF_ANGLES_RAD,
            sim_to_hw_signs=DEFAULT_SIM_TO_HW_SIGNS,
            limits_rad=DEFAULT_SAFE_LIMITS_RAD,
        )
        zero_hw = mapper.sim_deltas_to_hw_angles(np.zeros(12, dtype=np.float32), apply_rate_limit=False)
        expected_ofst_rad = DEFAULT_CALIB_REF_ANGLES_RAD - hw.servo_params.neutral_angles
        for leg in range(4):
            for axis in range(3):
                us_rl = hw.angle_to_pwmdutycycle(zero_hw[axis, leg], axis, leg)
                us_calib = hw.angle_to_pwmdutycycle_noncab(expected_ofst_rad[axis, leg], axis, leg)
                self.assertEqual(us_rl, us_calib)
        hw.close()

    def test_recovery_pwm_window_reaches_1p80_rad_safely(self) -> None:
        os.environ["PRINTPUPPER_PWM_BACKEND"] = "dummy"
        from Config import Configuration
        from HardwareInterface import HardwareInterface

        hw = HardwareInterface(Configuration())
        pmin, pmax = widen_pwm_window_for_recovery(hw)
        self.assertGreaterEqual(pmin, 550)
        self.assertLessEqual(pmax, 2450)
        # +1.80 rad thigh delta (~764 us away from 1500 us -> ~736 or ~2264 us depending on servo multiplier)
        # must NOT be clipped at legacy [833, 2167] us (+/-667 us)!
        us_pos = hw.angle_to_pwmdutycycle(DEFAULT_CALIB_REF_ANGLES_RAD[1, 0] + 1.80, 1, 0)
        us_neg = hw.angle_to_pwmdutycycle(DEFAULT_CALIB_REF_ANGLES_RAD[1, 0] - 1.57, 1, 0)
        self.assertGreater(abs(us_pos - 1500), 700)
        self.assertGreaterEqual(us_pos, 550)
        self.assertLessEqual(us_pos, 2450)
        self.assertGreaterEqual(us_neg, 550)
        self.assertLessEqual(us_neg, 2450)
        hw.close()

    def test_upperknee_sign_matches_leg_extension(self) -> None:
        for leg in ("fl", "fr", "bl", "br"):
            self.assertEqual(DEFAULT_SIM_TO_HW_SIGNS[f"{leg}_upperknee_joint"], -1.0)
            self.assertEqual(DEFAULT_SIM_TO_HW_SIGNS[f"{leg}_thigh_joint"], +1.0)


class TestNumpyMLPPolicy(unittest.TestCase):
    def test_forward_with_obs_norm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.npz"
            w0 = np.eye(4, dtype=np.float32)
            b0 = np.zeros(4, dtype=np.float32)
            w1 = np.ones((2, 4), dtype=np.float32)
            b1 = np.array([0.5, -0.5], dtype=np.float32)
            np.savez(
                p,
                activation=np.array("elu"),
                use_obs_norm=np.array(1, dtype=np.int32),
                obs_mean=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                obs_std=np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32),
                obs_eps=np.array(0.0, dtype=np.float32),
                num_layers=np.array(2, dtype=np.int32),
                w_0=w0,
                b_0=b0,
                w_1=w1,
                b_1=b1,
            )
            pol = NumpyMLPPolicy(p)
            out = pol(np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float32))
            np.testing.assert_allclose(out, [4.5, 3.5], atol=1e-6)


class TestRecoveryControllers(unittest.TestCase):
    def test_algorithmic_controller_upside_down_and_mirroring(self) -> None:
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        ctrl = AlgorithmicRecoveryController(names, speed_scale=1.0)
        # Left side down (gy > 0) -> mirror = False
        ctrl.reset(np.array([0.0, 1.0, 0.0], dtype=np.float32))
        self.assertFalse(ctrl.in_tip)
        self.assertFalse(ctrl.mirror)
        # Right side down (gy < 0) -> mirror = True
        ctrl.reset(np.array([0.0, -1.0, 0.0], dtype=np.float32))
        self.assertTrue(ctrl.mirror)
        # Upside-down -> enters UPSIDE_TIP, waits for IMU-confirmed roll (|gy| > 0.25 & tilt < 150),
        # then finishes schedule at neutral (0.0 rad)
        ctrl.reset(np.array([0.0, 0.05, 0.998], dtype=np.float32))
        self.assertTrue(ctrl.in_tip)
        q = np.zeros(12, dtype=np.float32)
        ready = False
        for step in range(180):
            if step < 25:
                g = np.array([0.0, 0.05, 0.998], dtype=np.float32)      # still on back
            elif step < 40:
                g = np.array([0.0, 0.55, 0.835], dtype=np.float32)      # rolled onto left side (tilt ~146 deg)
            else:
                g = np.array([0.0, 0.0, -1.0], dtype=np.float32)        # upright
            q, ready = ctrl.step(g, np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertTrue(ready)
        np.testing.assert_allclose(q, np.zeros(12, dtype=np.float32), atol=1e-5)

    def test_algo_early_upright_catch_aborts_kick(self) -> None:
        """Reaching tilt < 35 deg enters 0.50 s low prone-crouch settle (+0.12,+0.85,+0.72) -> 1.00 s slow stand-up."""
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        ctrl = AlgorithmicRecoveryController(names, speed_scale=1.0)
        ctrl.reset(np.array([0.0, 0.969, -0.247], dtype=np.float32))  # left side tilt=75.7 deg
        for _ in range(36):  # 0.72 s of side push-up
            q, _ = ctrl.step(np.array([0.0, 0.969, -0.247], dtype=np.float32), np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertFalse(ctrl.catching_neutral)

        # Cross tilt=34 deg -> enters symmetric prone-crouch settle (holds 0.50 s with ready=False)!
        for _ in range(10):
            q_crouch, ready = ctrl.step(
                np.array([0.0, 0.559, -0.829], dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                dt=0.02,
            )
            self.assertTrue(ctrl.catching_neutral)
            self.assertFalse(ready)
            self.assertAlmostEqual(float(q_crouch[names.index("fl_thigh_joint")]), 0.85, places=5)
            self.assertAlmostEqual(float(q_crouch[names.index("bl_thigh_joint")]), 0.85, places=5)
            self.assertAlmostEqual(float(q_crouch[names.index("bl_upperknee_joint")]), 0.72, places=5)

        # Brief 0.20 s landing bounce (tilt=60 deg) must NOT abort catching_neutral!
        for _ in range(10):
            ctrl.step(
                np.array([0.0, 0.866, -0.500], dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                dt=0.02,
            )
        self.assertTrue(ctrl.catching_neutral)
        self.assertEqual(ctrl.retry_count, 0)

        # After 0.50 s hold + 1.00 s slow stand-up -> reaches 0.0 neutral & signals ready!
        q_end = np.zeros(12, dtype=np.float32)
        ready = False
        for _ in range(60):
            q_end, ready = ctrl.step(
                np.array([0.0, 0.0, -1.0], dtype=np.float32),
                np.zeros(3, dtype=np.float32),
                dt=0.02,
            )
        self.assertTrue(ready)
        np.testing.assert_allclose(q_end, np.zeros(12, dtype=np.float32), atol=1e-5)

    def test_recB_upside_down_anti_stall_breakout(self) -> None:
        """Tilt > 145 deg for 1.5s MUST trigger dorsal-safe same-side breakout EVEN WITH large |wx| rocking jitter!"""
        npz = POLICIES_DIR / "printpupper_recB_strict_linkage.npz"
        cfg = POLICIES_DIR / "recover_recB_config.json"
        ctrl = RLRecoveryController(npz, cfg)
        g_up = np.array([0.0, 0.18, 0.983], dtype=np.float32)  # tilt ~169.5 deg
        ctrl.reset(g_up)
        # 74 steps (1.48s) WITH continuous +/-2.5 rad/s roll jitter (exact rec_recB_v3_2 failure mode!)
        for k in range(74):
            w_jit = np.array([2.5 if (k % 2 == 0) else -2.5, 0.2, 0.1], dtype=np.float32)
            _, _ = ctrl.step(g_up, w_jit, dt=0.02)
        self.assertEqual(ctrl.breakout_count, 0)
        # Step 75 (1.50s) -> MUST trigger same-side 2-leg breakout despite |wx|=2.5 rad/s!
        q_brk, ready = ctrl.step(g_up, np.array([2.5, 0.0, 0.0], dtype=np.float32), dt=0.02)
        self.assertEqual(ctrl.breakout_count, 1)
        self.assertFalse(ready)
        # Verify same-side left push, tensile-safe pin distance (<= 137 mm), AND dorsal BL-BR / FL-FR clearance (>= 60 mm)!
        idx = {n: i for i, n in enumerate(ctrl.active_joint_names)}
        # Peak dorsal-protrusion (+32mm @ sh_out=+0.65) asymmetric push: left pushes (+0.65), right retracts (-0.25)
        self.assertGreaterEqual(float(q_brk[idx["fl_shoulder_joint"]]), 0.50)
        self.assertLessEqual(float(q_brk[idx["fl_shoulder_joint"]]), 0.80)
        self.assertGreaterEqual(float(-q_brk[idx["bl_shoulder_joint"]]), 0.50)
        self.assertLessEqual(float(-q_brk[idx["bl_shoulder_joint"]]), 0.80)
        self.assertLessEqual(float(q_brk[idx["fr_shoulder_joint"]]), 0.0)
        self.assertLessEqual(float(-q_brk[idx["br_shoulder_joint"]]), 0.0)
        self.assertLessEqual(
            float(-q_brk[idx["bl_shoulder_joint"]] - q_brk[idx["br_shoulder_joint"]]),
            DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD + 1e-4,
        )
        flfr_m, blbr_m = compute_lr_knee_gap_m(q_brk, ctrl.active_joint_names)
        self.assertGreaterEqual(blbr_m, 0.060)
        self.assertGreaterEqual(flfr_m, 0.060)
        for leg in ("fl", "fr", "bl", "br"):
            d_m = compute_4bar_pin_distance_m(
                float(q_brk[idx[f"{leg}_thigh_joint"]]), float(q_brk[idx[f"{leg}_upperknee_joint"]])
            )
            self.assertLessEqual(d_m, DEFAULT_RECOVERY_MAX_PIN_DIST_M + 1e-4)
        # As soon as chassis rolls past tilt < 132 deg -> exits breakout back to RL!
        _, ready2 = ctrl.step(np.array([0.0, 0.78, 0.62], dtype=np.float32), np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertFalse(ctrl._in_breakout)
        self.assertTrue(ready2)

    def test_algo_upside_tip_waits_for_imu_roll_and_rocks(self) -> None:
        """UPSIDE_TIP must NOT exit early at 0.42s on noise (gy=-0.09, tilt=174 deg); must rock & lock true roll side."""
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        ctrl = AlgorithmicRecoveryController(names, speed_scale=1.0)
        ctrl.reset(np.array([0.0, -0.09, 0.995], dtype=np.float32))
        self.assertTrue(ctrl.in_tip)
        initial_mirror = ctrl.mirror

        # Verify static asymmetric tip pose obeys BL+BR <= 1.50 rad & >= 65 mm dorsal clearance!
        flfr_m, blbr_m = compute_lr_knee_gap_m(ctrl.p_tip_l, names)
        self.assertGreaterEqual(blbr_m, 0.065)
        self.assertGreaterEqual(flfr_m, 0.065)

        # After 0.50 s still nearly flat upside-down (tilt=174 deg, gy=-0.09) -> must STAY in UPSIDE_TIP!
        for _ in range(25):
            ctrl.step(np.array([0.0, -0.09, 0.995], dtype=np.float32), np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertTrue(ctrl.in_tip)

        # After 1.60 s total stuck flat upside-down -> must flip mirror to rock the opposite way!
        for _ in range(55):
            ctrl.step(np.array([0.0, -0.09, 0.995], dtype=np.float32), np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertTrue(ctrl.in_tip)
        self.assertGreaterEqual(ctrl.tip_rock_flips, 1)
        self.assertNotEqual(ctrl.mirror, initial_mirror)

        # Once chassis genuinely rolls onto the left side (gy=+0.999, tilt=88 deg) -> exit UPSIDE_TIP & lock mirror=False!
        for _ in range(55):
            ctrl.step(np.array([0.0, 0.999, -0.035], dtype=np.float32), np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertFalse(ctrl.in_tip)
        self.assertFalse(ctrl.mirror)

    def test_dorsal_lr_shoulder_collision_guard(self) -> None:
        """At high thigh (>=0.80 rad), BL-BR and FL-FR outward shoulder sums MUST be capped <= 1.50 rad (>=55 mm knee gap)."""
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        lows, highs = build_joint_limit_arrays(names, RECOVERY_SAFE_LIMITS_RAD, RECOVERY_PER_JOINT_LIMITS_RAD)
        tk_pairs = build_leg_thigh_knee_pairs(names)
        lr_pairs = build_lr_shoulder_thigh_pairs(names)
        idx = {n: i for i, n in enumerate(names)}

        # Case 1: Symmetric worst-case dorsal collision (both BL & BR and FL & FR wide open +1.45 at th=+1.55)
        q_bad = np.zeros(12, dtype=np.float32)
        q_bad[idx["fl_shoulder_joint"]] = +1.45
        q_bad[idx["fr_shoulder_joint"]] = +1.45
        q_bad[idx["bl_shoulder_joint"]] = -1.45
        q_bad[idx["br_shoulder_joint"]] = -1.45
        for leg in ("fl", "fr", "bl", "br"):
            q_bad[idx[f"{leg}_thigh_joint"]] = +1.55
            q_bad[idx[f"{leg}_upperknee_joint"]] = +1.80
        q_safe = clamp_sim_deltas_with_link_guard(
            q_bad, lows, highs, tk_pairs, DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD, DEFAULT_RECOVERY_MAX_PIN_DIST_M,
            lr_pairs, DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
        )
        self.assertLessEqual(float(q_safe[idx["fl_shoulder_joint"]] + q_safe[idx["fr_shoulder_joint"]]), 1.5001)
        self.assertLessEqual(float(-q_safe[idx["bl_shoulder_joint"]] - q_safe[idx["br_shoulder_joint"]]), 1.5001)
        # Symmetric excess must break cleanly into unilateral peak-protrusion (+0.70) vs retracted (-0.15)
        self.assertAlmostEqual(float(-q_safe[idx["bl_shoulder_joint"]]), 0.70, places=3)
        self.assertAlmostEqual(float(-q_safe[idx["br_shoulder_joint"]]), -0.15, places=3)
        flfr_m, blbr_m = compute_lr_knee_gap_m(q_safe, names)
        self.assertGreaterEqual(flfr_m, 0.055)
        self.assertGreaterEqual(blbr_m, 0.055)

        # Case 2: Low thigh (th=+0.20 rad -> knees below shoulder axis) must NOT unnecessarily cap outward shoulders!
        q_low = q_bad.copy()
        for leg in ("fl", "fr", "bl", "br"):
            q_low[idx[f"{leg}_thigh_joint"]] = +0.20
            q_low[idx[f"{leg}_upperknee_joint"]] = +0.20
        q_low_out = clamp_sim_deltas_with_link_guard(
            q_low, lows, highs, tk_pairs, DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD, DEFAULT_RECOVERY_MAX_PIN_DIST_M,
            lr_pairs, DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
        )
        self.assertAlmostEqual(float(-q_low_out[idx["bl_shoulder_joint"]]), 1.45, places=4)
        self.assertAlmostEqual(float(-q_low_out[idx["br_shoulder_joint"]]), 1.45, places=4)

    def test_recB_anti_windup_and_link_diff_guard(self) -> None:
        """Supervisor must never allow filtered_q to wind up past physical limits or violate |uk - th| <= 0.50 rad."""
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())

        class _SaturatedDummyController:
            active_joint_names = names
            ema_alpha = 0.40
            max_delta_per_step = 0.09

            def __init__(self) -> None:
                self.target = np.full(12, 10.0, dtype=np.float32)

            def reset(self, g) -> None:
                del g

            def current_max_delta(self) -> float:
                return self.max_delta_per_step

            def step(self, g, w, dt=0.02, current_sim_deltas=None):
                del g, w, dt, current_sim_deltas
                return self.target.copy(), False

        dummy = _SaturatedDummyController()
        sup = RecoverySupervisor(
            dummy,
            recover_only=True,
            max_recover_s=20.0,
            max_link_diff_rad=DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
            max_pin_dist_m=DEFAULT_RECOVERY_MAX_PIN_DIST_M,
        )
        sup.initialize(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        cur_q = np.zeros(12, dtype=np.float32)
        # Drive +10.0 rad everywhere for 100 steps (2.0s) -> must stay strictly within limits AND d <= 137 mm!
        for _ in range(100):
            res = sup.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), np.zeros(3, dtype=np.float32), cur_q, dt=0.02)
            cur_q = res.sim_deltas_rad
        self.assertLessEqual(float(np.max(cur_q)), 1.8001)
        self.assertGreaterEqual(float(np.min(cur_q)), -1.4501)
        for leg in ("fl", "fr", "bl", "br"):
            d_m = compute_4bar_pin_distance_m(
                float(cur_q[names.index(f"{leg}_thigh_joint")]),
                float(cur_q[names.index(f"{leg}_upperknee_joint")]),
            )
            self.assertLessEqual(d_m, DEFAULT_RECOVERY_MAX_PIN_DIST_M + 5e-4)

        # Explicitly test the high-angle tensile snap corner (th=+1.40, uk=+1.20 -> 149mm raw!):
        # supervisor MUST project it back to d <= 137.0 mm!
        th_i = names.index("fl_thigh_joint")
        uk_i = names.index("fl_upperknee_joint")
        dummy.target = np.zeros(12, dtype=np.float32)
        dummy.target[th_i] = 1.40
        dummy.target[uk_i] = 1.20
        for _ in range(40):
            res_t = sup.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), np.zeros(3, dtype=np.float32), cur_q, dt=0.02)
            cur_q = res_t.sim_deltas_rad
            d_m = compute_4bar_pin_distance_m(float(cur_q[th_i]), float(cur_q[uk_i]))
            self.assertLessEqual(d_m, DEFAULT_RECOVERY_MAX_PIN_DIST_M + 5e-4)

        # Now reverse command to 0.0 -> must respond IMMEDIATELY on the very next step (zero windup lag!)
        q_before = cur_q.copy()
        dummy.target = np.zeros(12, dtype=np.float32)
        res_rev = sup.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), np.zeros(3, dtype=np.float32), cur_q, dt=0.02)
        self.assertLess(float(np.linalg.norm(res_rev.sim_deltas_rad)), float(np.linalg.norm(q_before)) - 0.01)

        # Test link-diff guard: drive thigh=-0.95, upperknee=+1.5 -> |uk - th| must be <= 0.48 rad
        th_i = names.index("bl_thigh_joint")
        uk_i = names.index("bl_upperknee_joint")
        dummy.target = np.zeros(12, dtype=np.float32)
        dummy.target[th_i] = -0.95
        dummy.target[uk_i] = +1.5
        for _ in range(30):
            res_l = sup.step(np.array([0.0, 0.0, 1.0], dtype=np.float32), np.zeros(3, dtype=np.float32), cur_q, dt=0.02)
            cur_q = res_l.sim_deltas_rad
            self.assertLessEqual(abs(float(cur_q[uk_i] - cur_q[th_i])), DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD + 5e-4)

    def test_safe_unwind_before_deactivate_relaxes_to_neutral(self) -> None:
        os.environ["PRINTPUPPER_PWM_BACKEND"] = "dummy"
        from Config import Configuration
        from HardwareInterface import HardwareInterface

        hw = HardwareInterface(Configuration())
        mapper = JointMapper(
            joint_names=list(DEFAULT_SIM_TO_HW_SIGNS.keys()),
            neutral_angles_rad=DEFAULT_CALIB_REF_ANGLES_RAD,
            sim_to_hw_signs=DEFAULT_SIM_TO_HW_SIGNS,
            limits_rad=RECOVERY_SAFE_LIMITS_RAD,
            per_joint_limits_rad=RECOVERY_PER_JOINT_LIMITS_RAD,
            max_link_diff_rad=0.50,
        )
        stressed_q = np.full(12, 1.75, dtype=np.float32)
        end_q = safe_unwind_before_deactivate(hw, mapper, stressed_q, duration_s=0.40, dt=0.02, skip_sleep=True)
        np.testing.assert_allclose(end_q, np.zeros(12, dtype=np.float32), atol=1e-5)
        hw.close()

    def test_rl_recB_controller_loads_exported_policy(self) -> None:
        npz = POLICIES_DIR / "printpupper_recB_strict_linkage.npz"
        cfg = POLICIES_DIR / "recover_recB_config.json"
        self.assertTrue(npz.is_file(), f"Missing exported RecB weights: {npz}")
        self.assertTrue(cfg.is_file(), f"Missing exported RecB config: {cfg}")
        ctrl = RLRecoveryController(npz, cfg)
        ctrl.reset(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        q, ready = ctrl.step(
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            dt=0.02,
        )
        self.assertEqual(q.shape, (12,))
        self.assertTrue(np.all(np.isfinite(q)))
        self.assertTrue(ready)

    def test_supervisor_full_lifecycle_and_recover_only(self) -> None:
        names = list(DEFAULT_SIM_TO_HW_SIGNS.keys())
        ctrl = AlgorithmicRecoveryController(names)
        sup = RecoverySupervisor(ctrl, recover_only=False)

        # Start upside-down -> enters RECOVER immediately
        self.assertTrue(sup.initialize(np.array([0.0, 0.0, 1.0], dtype=np.float32)))
        self.assertEqual(sup.state, RecoverySupervisor.STATE_RECOVER)

        # Simulate rolling onto left side then upright -> BLEND_NEUTRAL -> STAND_PAUSE -> WALK
        entered_blend = False
        entered_walk = False
        cur_q = np.zeros(12, dtype=np.float32)
        for step in range(250):
            if step < 25:
                g = np.array([0.0, 0.05, 0.998], dtype=np.float32)
            elif step < 45:
                g = np.array([0.0, 0.55, 0.835], dtype=np.float32)
            else:
                g = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            res = sup.step(g, np.zeros(3, dtype=np.float32), cur_q, dt=0.02)
            self.assertFalse(res.timed_out)
            if res.sim_deltas_rad is not None:
                cur_q = res.sim_deltas_rad
            if res.just_recovered:
                entered_blend = True
            if res.just_entered_walk:
                entered_walk = True
                break
        self.assertTrue(entered_blend)
        self.assertTrue(entered_walk)
        self.assertEqual(sup.state, RecoverySupervisor.STATE_WALK)

        # Verify recover_only stays in STAND_PAUSE indefinitely
        sup_only = RecoverySupervisor(AlgorithmicRecoveryController(names), recover_only=True)
        sup_only.initialize(np.array([0.0, 0.0, -1.0], dtype=np.float32))
        self.assertEqual(sup_only.state, RecoverySupervisor.STATE_STAND_PAUSE)
        for _ in range(60):
            res = sup_only.step(np.array([0.0, 0.0, -1.0], dtype=np.float32), np.zeros(3, dtype=np.float32), np.zeros(12, dtype=np.float32), dt=0.02)
            self.assertEqual(res.state, RecoverySupervisor.STATE_STAND_PAUSE)
            self.assertFalse(res.just_entered_walk)


if __name__ == "__main__":
    unittest.main()
