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
    DEFAULT_SAFE_LIMITS_RAD,
    DEFAULT_SIM_TO_HW_SIGNS,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    JointMapper,
)
from rl.policy_numpy import NumpyMLPPolicy
from rl.recovery_controller import (
    AlgorithmicRecoveryController,
    RecoverySupervisor,
    RLRecoveryController,
)
from rl.run_rl_policy import TermMajorHistoryBuffer, widen_pwm_window_for_recovery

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
        # Positive saturation: fl_shoulder (+1.65 * +1), bl_shoulder (+0.55 * -1), thigh (+1.80 * +1)
        hw_pos = mapper.sim_deltas_to_hw_angles(np.full(12, +3.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_pos[0, 1], +1.65, places=5)  # FL shoulder outward
        self.assertAlmostEqual(hw_pos[0, 3], -0.55, places=5)  # BL shoulder inward capped at 0.55
        self.assertAlmostEqual(hw_pos[1, 1], +1.80, places=5)  # FL thigh +1.80
        # Negative saturation: fl_shoulder (-0.55 * +1), bl_shoulder (-1.65 * -1 = +1.65)
        hw_neg = mapper.sim_deltas_to_hw_angles(np.full(12, -3.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_neg[0, 1], -0.55, places=5)  # FL shoulder inward capped at -0.55
        self.assertAlmostEqual(hw_neg[0, 3], +1.65, places=5)  # BL shoulder outward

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
        # Upside-down -> enters UPSIDE_TIP, then finishes schedule at neutral (0.0 rad)
        ctrl.reset(np.array([0.0, 0.05, 0.998], dtype=np.float32))
        self.assertTrue(ctrl.in_tip)
        q = np.zeros(12, dtype=np.float32)
        ready = False
        for step in range(150):
            g = np.array([0.0, 0.0, 1.0 if step < 25 else -1.0], dtype=np.float32)
            q, ready = ctrl.step(g, np.zeros(3, dtype=np.float32), dt=0.02)
        self.assertTrue(ready)
        np.testing.assert_allclose(q, np.zeros(12, dtype=np.float32), atol=1e-5)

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

        # Simulate rolling upright & completing schedule -> BLEND_NEUTRAL -> STAND_PAUSE -> WALK
        entered_blend = False
        entered_walk = False
        cur_q = np.zeros(12, dtype=np.float32)
        for step in range(250):
            g = np.array([0.0, 0.0, 1.0 if step < 25 else -1.0], dtype=np.float32)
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
