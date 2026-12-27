"""End-to-end PrintPupper integration test on RP1 PIO (servos DISCONNECTED)."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from Command import Command
from Config import Configuration
from Controller import Controller
from HardwareInterface import HardwareInterface
from Kinematics import four_legs_inverse_kinematics
from State import RState, State
from rp1_pio_pwm.keyboard_controller import KeyboardJoystickInterface
from rp1_pio_pwm.pigpio_compat import PRINTPUPPER_SERVO_PINS


def test_servo_profiles() -> None:
    print("[E2E Test 1] Servo profile switching (180 deg vs 270 deg)")
    from Config import ServoParams

    os.environ["PRINTPUPPER_SERVO_DEG"] = "180"
    sp180 = ServoParams()
    assert sp180.pwm_usec_min == 500 and sp180.pwm_usec_max == 2500

    os.environ["PRINTPUPPER_SERVO_DEG"] = "270"
    sp270 = ServoParams()
    assert 830 <= sp270.pwm_usec_min <= 836 and 2164 <= sp270.pwm_usec_max <= 2170
    assert sp270.pwm_usec_per_rad < sp180.pwm_usec_per_rad

    os.environ.pop("PRINTPUPPER_SERVO_DEG", None)
    print("  -> PASS")


def test_controller_to_rp1_pio() -> None:
    print("[E2E Test 2] PrintPupper REST + TROT walking -> real RP1 PIO (/dev/pio0)")
    config = Configuration()
    hw = HardwareInterface(config)
    controller = Controller(config, four_legs_inverse_kinematics)
    state = State()

    try:
        # Step 1: REST stance (10 ticks = 0.1s)
        cmd = Command()
        for _ in range(10):
            controller.run(state, cmd)
            hw.set_actuator_positions(state.joint_angles.copy())
            time.sleep(0.01)

        # Verify all 12 channels are valid pulses in [500, 2500]
        rest_pulses = {pin: hw.pigpio.get_pulse_us(pin) for pin in PRINTPUPPER_SERVO_PINS}
        print("  REST pulses (us):", rest_pulses)
        for pin, us in rest_pulses.items():
            assert 500 <= us <= 2500, f"GPIO {pin} pulse out of range: {us}"

        # Step 2: Transition to TROT forward walk (50 ticks = 0.5s)
        cmd = Command()
        cmd.trot_event = True
        controller.run(state, cmd)
        assert state.now_state == RState.TROT

        cmd = Command()
        cmd.horizontal_velocity = np.array([0.15, 0.0])
        for _ in range(50):
            controller.run(state, cmd)
            hw.set_actuator_positions(state.joint_angles.copy())
            time.sleep(0.01)

        stats = hw.pigpio.get_stats()
        print("  TROT stats:", stats)
        assert stats["frames_sent"] >= 50, f"too few frames: {stats}"
        assert stats["dma_errors"] == 0, f"DMA errors: {stats}"
    finally:
        hw.close()

    checker = REPO_ROOT / "rp1_pio_pwm" / "tests" / "check_pins_low"
    subprocess.check_call([str(checker)])
    print("  -> PASS")


def test_keyboard_mapping() -> None:
    print("[E2E Test 3] KeyboardJoystickInterface WASD/QE/Enter/T/Esc mapping")
    config = Configuration()
    state = State()
    kbd = KeyboardJoystickInterface(config, prefer_evdev=False)
    try:
        # Simulate stdin bytes: Enter (activate), 't' (trot), 'w' (forward), 'q' (yaw left)
        kbd._handle_stdin_bytes(b"\n")
        cmd = kbd.get_command(state)
        assert cmd.activate_event == 1

        kbd._handle_stdin_bytes(b"twq")
        cmd = kbd.get_command(state)
        assert cmd.trot_event is True
        assert cmd.horizontal_velocity[0] > 0.0, f"expected vx > 0, got {cmd.horizontal_velocity}"
        assert cmd.yaw_rate > 0.0, f"expected yaw > 0 for Q, got {cmd.yaw_rate}"

        kbd._handle_stdin_bytes(b"\x1b")
        assert kbd.exit_requested is True
    finally:
        kbd.close()
    print("  -> PASS")


def test_keyboard_runner_startup_and_sigint() -> None:
    print("[E2E Test 4] run_keyboard_robot.py startup & clean SIGINT exit")
    script = REPO_ROOT / "rp1_pio_pwm" / "run_keyboard_robot.py"
    proc = subprocess.Popen(
        [sys.executable, str(script), "--stdin"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.6)
    proc.send_signal(signal.SIGINT)
    stdout, stderr = proc.communicate(timeout=5.0)
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    assert "DEACTIVATED" in stdout, f"missing status banner:\n{stdout}"
    assert "All servo outputs are LOW" in stdout, f"missing clean shutdown msg:\n{stdout}"

    checker = REPO_ROOT / "rp1_pio_pwm" / "tests" / "check_pins_low"
    subprocess.check_call([str(checker)])
    print("  -> PASS")


if __name__ == "__main__":
    test_servo_profiles()
    test_controller_to_rp1_pio()
    test_keyboard_mapping()
    test_keyboard_runner_startup_and_sigint()
    print("\nALL PRINTPUPPER E2E TESTS PASSED!")
