#!/usr/bin/env python3
"""Unit tests for PrintPupper Pi 5 RL deployment modules (runs without hardware or PyTorch)."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rl.imu_adapter import controller_rp_to_isaac_gravity
from rl.joint_mapping import (
    DEFAULT_CALIB_REF_ANGLES_RAD,
    DEFAULT_SAFE_LIMITS_RAD,
    DEFAULT_SIM_TO_HW_SIGNS,
    JointMapper,
)
from rl.policy_numpy import NumpyMLPPolicy
from rl.run_rl_policy import TermMajorHistoryBuffer


class TestIMUAdapter(unittest.TestCase):
    def test_level_gravity(self) -> None:
        g = controller_rp_to_isaac_gravity(0.0, 0.0)
        np.testing.assert_allclose(g, [0.0, 0.0, -1.0], atol=1e-6)

    def test_nose_up_positive_controller_pitch(self) -> None:
        # Nose pitched UP by 30 deg -> gravity points backward (-X) and down (-Z)
        g = controller_rp_to_isaac_gravity(0.0, math.radians(30.0))
        self.assertLess(g[0], -0.49)
        self.assertAlmostEqual(g[1], 0.0, places=6)
        self.assertAlmostEqual(g[2], -math.cos(math.radians(30.0)), places=5)
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=6)

    def test_left_down_positive_controller_roll(self) -> None:
        # Left side DOWN by 30 deg -> gravity points toward +Y (left) and -Z (down)
        g = controller_rp_to_isaac_gravity(math.radians(30.0), 0.0)
        self.assertAlmostEqual(g[0], 0.0, places=6)
        self.assertGreater(g[1], 0.49)
        self.assertAlmostEqual(g[2], -math.cos(math.radians(30.0)), places=5)
        self.assertAlmostEqual(float(np.linalg.norm(g)), 1.0, places=6)


class TestTermMajorHistoryBuffer(unittest.TestCase):
    def test_initial_fill_and_fifo_order(self) -> None:
        buf = TermMajorHistoryBuffer([("a", 2), ("b", 1)], history_length=3)
        # First step fills all 3 history slots with initial values (matching CircularBuffer)
        v0 = buf.append_and_flatten({"a": np.array([1.0, 2.0]), "b": np.array([10.0])})
        np.testing.assert_allclose(v0, [1, 2, 1, 2, 1, 2, 10, 10, 10])

        # Second step shifts oldest out, appends newest at tail of each term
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
        # Command huge step (+1.0 rad everywhere) -> rate limited to 0.10 rad on first call
        hw = mapper.sim_deltas_to_hw_angles(np.ones(12, dtype=np.float32), apply_rate_limit=True)
        # fl_shoulder (+1) -> leg 1, axis 0 = +0.10; fr_shoulder (-1) -> leg 0, axis 0 = -0.10
        self.assertAlmostEqual(hw[0, 1], +0.10, places=5)
        self.assertAlmostEqual(hw[0, 0], -0.10, places=5)
        # Without rate limit, shoulder clips to 0.45 and thigh clips to 0.80
        hw_clip = mapper.sim_deltas_to_hw_angles(np.full(12, 2.0, dtype=np.float32), apply_rate_limit=False)
        self.assertAlmostEqual(hw_clip[0, 1], +0.45, places=5)
        self.assertAlmostEqual(hw_clip[1, 1], +0.80, places=5)

    def test_calibration_offset_matches_calibrate_keyboard(self) -> None:
        import os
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

    def test_upperknee_sign_matches_leg_extension(self) -> None:
        """URDF +upperknee extends foot DOWN/BACKWARD, which must be negative delta in HardwareInterface axis 2."""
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
            # (3-1)/2 = 1.0 -> ELU(1)=1 -> sum=4 -> + [0.5, -0.5] = [4.5, 3.5]
            np.testing.assert_allclose(out, [4.5, 3.5], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
