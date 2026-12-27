#!/usr/bin/env python3
"""Safe staged servo check tool (use AFTER waveform verification when first connecting servos).

Examples:
  # Hold neutral (1500 us) on a single GPIO pin (e.g., FR Hip = GPIO 23):
  ./.venv/bin/python rp1_pio_pwm/neutral_test.py --pin 23 --us 1500

  # Test small +/-10 deg swing on a single pin to verify 180 deg vs 270 deg servo:
  ./.venv/bin/python rp1_pio_pwm/neutral_test.py --pin 23 --check-angle

  # Gently send neutral (1500 us) to all 12 servos one by one (0.5 s apart):
  ./.venv/bin/python rp1_pio_pwm/neutral_test.py --all-neutral
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from rp1_pio_pwm import pi
from rp1_pio_pwm.pigpio_compat import PRINTPUPPER_SERVO_PINS


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe staged RP1 PIO servo test")
    parser.add_argument("--pin", type=int, default=None, help="Single servo GPIO pin to test")
    parser.add_argument("--us", type=int, default=1500, help="Pulse width in us (clamped to 500..2500)")
    parser.add_argument("--check-angle", action="store_true", help="Sweep 1500 -> 1700 -> 1500 -> 1300 us on --pin")
    parser.add_argument("--all-neutral", action="store_true", help="Enable 1500 us neutral sequentially on all 12 pins")
    args = parser.parse_args()

    if args.pin is None and not args.all_neutral:
        parser.print_help()
        return 1

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda s, f: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda s, f: stop.__setitem__("flag", True))

    p = pi()
    try:
        for pin in PRINTPUPPER_SERVO_PINS:
            p.set_PWM_frequency(pin, 100)
            p.set_PWM_range(pin, 10000)

        if args.all_neutral:
            print("Enabling 1500 us neutral sequentially on all 12 pins (Ctrl+C to stop)...")
            for pin in PRINTPUPPER_SERVO_PINS:
                if stop["flag"]:
                    break
                p.set_PWM_dutycycle(pin, 1500)
                print(f"  GPIO {pin:2d} -> 1500 us")
                time.sleep(0.5)
            print("All 12 pins at 1500 us. Press Ctrl+C to stop and release servos.")
            while not stop["flag"]:
                time.sleep(0.1)
        elif args.check_angle:
            print(f"Angle check on GPIO {args.pin}: 1500 -> 1700 (+200us) -> 1500 -> 1300 (-200us) -> 1500")
            print("  (180-deg servo moves ~18 deg for 200 us; 270-deg servo moves ~27 deg for 200 us)")
            seq = [1500, 1700, 1500, 1300, 1500]
            for us in seq:
                if stop["flag"]:
                    break
                print(f"  GPIO {args.pin} -> {us} us")
                p.set_PWM_dutycycle(args.pin, us)
                for _ in range(15):
                    if stop["flag"]:
                        break
                    time.sleep(0.1)
        else:
            print(f"Holding GPIO {args.pin} at {args.us} us (Ctrl+C to stop)...")
            p.set_PWM_dutycycle(args.pin, args.us)
            while not stop["flag"]:
                time.sleep(0.1)
    finally:
        p.set_all_zero()
        p.stop()
        print("\nStopped cleanly. All 12 servo pins LOW.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
