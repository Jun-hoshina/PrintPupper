"""End-to-end Python wrapper & signal-safety verification (servos disconnected)."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rp1_pio_pwm import pi
from rp1_pio_pwm.pigpio_compat import PRINTPUPPER_SERVO_PINS


def test_wrapper_basic() -> None:
    print("[Python Test 1] pigpio_compat basic API & clamping")
    p = pi()
    try:
        for pin in PRINTPUPPER_SERVO_PINS:
            assert p.set_PWM_frequency(pin, 100) == 100
            assert p.set_PWM_range(pin, 10000) == 10000
            p.set_PWM_dutycycle(pin, 1500)

        # Clamping checks
        p.set_PWM_dutycycle(23, 100)
        assert p.get_pulse_us(23) == 500, f"expected 500, got {p.get_pulse_us(23)}"
        p.set_PWM_dutycycle(24, 4000)
        assert p.get_pulse_us(24) == 2500, f"expected 2500, got {p.get_pulse_us(24)}"
        p.set_PWM_dutycycle(25, float("nan"))
        assert p.get_pulse_us(25) == 0, f"expected 0 on NaN, got {p.get_pulse_us(25)}"
        p.set_PWM_dutycycle(17, -500)
        assert p.get_pulse_us(17) == 0, f"expected 0 on negative, got {p.get_pulse_us(17)}"

        # Forbidden LED pin check
        try:
            p.set_PWM_dutycycle(0, 1500)
            raise AssertionError("GPIO 0 (LED) should have been rejected!")
        except ValueError:
            pass

        time.sleep(0.15)
        stats = p.get_stats()
        print("  stats:", stats)
        assert stats["frames_sent"] >= 5, f"too few frames sent: {stats}"
        assert stats["dma_errors"] == 0, f"DMA errors occurred: {stats}"
    finally:
        p.stop()
    print("  -> PASS")


def test_signal_shutdown(sig: signal.Signals) -> None:
    print(f"[Python Test 2] Clean shutdown on {sig.name}")
    child_code = f"""
import signal, sys, time
sys.path.insert(0, {str(REPO_ROOT)!r})
from rp1_pio_pwm import pi
from rp1_pio_pwm.pigpio_compat import PRINTPUPPER_SERVO_PINS

p = pi()
def _handle(signum, frame):
    p.stop()
    sys.exit(0)
signal.signal(signal.SIGINT, _handle)
signal.signal(signal.SIGTERM, _handle)

for pin in PRINTPUPPER_SERVO_PINS:
    p.set_PWM_frequency(pin, 100)
    p.set_PWM_range(pin, 10000)
    p.set_PWM_dutycycle(pin, 1500)
print("READY", flush=True)
while True:
    time.sleep(0.05)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    line = proc.stdout.readline().strip()
    assert line == "READY", f"child failed to start: stdout={line!r}, stderr={proc.stderr.read()}"
    time.sleep(0.1)
    proc.send_signal(sig)
    rc = proc.wait(timeout=3.0)
    if sig != signal.SIGKILL:
        assert rc == 0, f"child exited with {rc}: {proc.stderr.read()}"
    else:
        assert rc == -signal.SIGKILL
        # SIGKILL cannot be caught in-process; simulate systemd ExecStopPost running rp1_pio_stop
        stopper = REPO_ROOT / "rp1_pio_pwm" / "rp1_pio_stop"
        subprocess.check_call([str(stopper)])

    # Verify all 12 pins are strictly LOW over 30ms via PIO hardware sampler
    checker = REPO_ROOT / "rp1_pio_pwm" / "tests" / "check_pins_low"
    out = subprocess.check_output([str(checker)], text=True).strip()
    print(f"  {out} ({sig.name}) -> PASS")


def test_dynamic_100hz_updates() -> None:
    print("[Python Test 3] 100 Hz continuous 12ch dynamic sweep (1.0 s)")
    p = pi()
    try:
        for pin in PRINTPUPPER_SERVO_PINS:
            p.set_PWM_frequency(pin, 100)
            p.set_PWM_range(pin, 10000)
        for step in range(100):
            for idx, pin in enumerate(PRINTPUPPER_SERVO_PINS):
                val = 1000 + ((step * 17 + idx * 93) % 1001)
                p.set_PWM_dutycycle(pin, val)
            time.sleep(0.01)
        stats = p.get_stats()
        print("  stats:", stats)
        assert stats["frames_sent"] >= 90, f"expected >=90 frames in 1s, got {stats}"
        assert stats["dma_errors"] == 0, f"DMA errors during dynamic sweep: {stats}"
    finally:
        p.stop()
    checker = REPO_ROOT / "rp1_pio_pwm" / "tests" / "check_pins_low"
    subprocess.check_call([str(checker)])
    print("  -> PASS")


if __name__ == "__main__":
    test_wrapper_basic()
    test_signal_shutdown(signal.SIGINT)
    test_signal_shutdown(signal.SIGTERM)
    test_signal_shutdown(signal.SIGKILL)
    test_dynamic_100hz_updates()
    print("\nALL PYTHON WRAPPER & SAFETY TESTS PASSED!")
