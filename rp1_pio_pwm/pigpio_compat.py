"""pigpio-compatible Python wrapper backed by RP1 PIO (librp1_servo_pwm.so).

Implements the exact subset of pigpio.pi() used by PrintPupper:
  - set_PWM_frequency(user_gpio, frequency)
  - set_PWM_range(user_gpio, range_)
  - set_PWM_dutycycle(user_gpio, dutycycle)
  - stop() / close()

Safety guarantees:
  - Hard pulse-width clamp [min_us, max_us] (default 500..2500 us) in both
    Python and the underlying C library. 0 disables output (LOW).
  - Non-finite or negative inputs safely disable output (0).
  - Automatic cleanup via atexit and context manager support.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import threading
import weakref
from pathlib import Path
from typing import Dict, Iterable, Optional

DEFAULT_MIN_US = 500
DEFAULT_MAX_US = 2500
DEFAULT_FREQ_HZ = 100

PRINTPUPPER_SERVO_PINS = (5, 6, 16, 17, 19, 20, 21, 22, 23, 24, 25, 27)


class RP1ServoPWMStats(ctypes.Structure):
    _fields_ = [
        ("frames_sent", ctypes.c_uint64),
        ("dma_errors", ctypes.c_uint64),
        ("clamp_events", ctypes.c_uint64),
        ("freq_hz", ctypes.c_uint32),
        ("min_us", ctypes.c_uint32),
        ("max_us", ctypes.c_uint32),
        ("sm_clock_hz", ctypes.c_uint32),
        ("sm", ctypes.c_int),
        ("allowed_mask", ctypes.c_uint32),
        ("active_mask", ctypes.c_uint32),
    ]


def _load_library() -> ctypes.CDLL:
    so_path = Path(__file__).resolve().parent / "librp1_servo_pwm.so"
    if not so_path.is_file():
        raise FileNotFoundError(
            f"Shared library not found: {so_path}. "
            f"Run 'make -C {so_path.parent}' to build it."
        )
    lib = ctypes.CDLL(str(so_path))

    lib.rp1_servo_pwm_open.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.rp1_servo_pwm_open.restype = ctypes.c_void_p

    lib.rp1_servo_pwm_close.argtypes = [ctypes.c_void_p]
    lib.rp1_servo_pwm_close.restype = None

    lib.rp1_servo_pwm_set_frequency.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.rp1_servo_pwm_set_frequency.restype = ctypes.c_int

    lib.rp1_servo_pwm_set_limits.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.rp1_servo_pwm_set_limits.restype = ctypes.c_int

    lib.rp1_servo_pwm_set_pulse_us.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.rp1_servo_pwm_set_pulse_us.restype = ctypes.c_int

    lib.rp1_servo_pwm_set_all_zero.argtypes = [ctypes.c_void_p]
    lib.rp1_servo_pwm_set_all_zero.restype = ctypes.c_int

    lib.rp1_servo_pwm_get_pulse_us.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.rp1_servo_pwm_get_pulse_us.restype = ctypes.c_uint32

    lib.rp1_servo_pwm_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(RP1ServoPWMStats),
    ]
    lib.rp1_servo_pwm_get_stats.restype = ctypes.c_int

    lib.rp1_servo_pwm_emergency_stop_all.argtypes = []
    lib.rp1_servo_pwm_emergency_stop_all.restype = None

    return lib


_LIB_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_ACTIVE_INSTANCES: "weakref.WeakSet[RP1PioPigpioCompat]" = weakref.WeakSet()


def _get_lib() -> ctypes.CDLL:
    global _LIB
    with _LIB_LOCK:
        if _LIB is None:
            _LIB = _load_library()
        return _LIB


def _atexit_cleanup() -> None:
    for inst in list(_ACTIVE_INSTANCES):
        try:
            inst.stop()
        except Exception:
            pass
    if _LIB is not None:
        try:
            _LIB.rp1_servo_pwm_emergency_stop_all()
        except Exception:
            pass


atexit.register(_atexit_cleanup)


class RP1PioPigpioCompat:
    """Drop-in replacement for pigpio.pi() using RP1 PIO on Raspberry Pi 5."""

    def __init__(
        self,
        allowed_pins: Iterable[int] = PRINTPUPPER_SERVO_PINS,
        freq_hz: int = DEFAULT_FREQ_HZ,
        min_us: int = DEFAULT_MIN_US,
        max_us: int = DEFAULT_MAX_US,
    ) -> None:
        self._lib = _get_lib()
        self._lock = threading.Lock()
        self._closed = False

        mask = 0
        for p in allowed_pins:
            ip = int(p)
            if 0 <= ip < 28:
                mask |= 1 << ip
        self._allowed_mask = mask
        self._freq_hz = int(freq_hz)
        self._period_us = int(round(1_000_000 / self._freq_hz))
        self._min_us = max(DEFAULT_MIN_US, int(min_us))
        self._max_us = min(DEFAULT_MAX_US, int(max_us))
        self._pin_ranges: Dict[int, int] = {}

        handle = self._lib.rp1_servo_pwm_open(
            self._allowed_mask,
            self._freq_hz,
            self._min_us,
            self._max_us,
        )
        if not handle:
            raise RuntimeError(
                "Failed to open RP1 PIO (/dev/pio0). Check that /dev/pio0 exists, "
                "user is in the 'gpio' group, and no other process holds all PIO SMs."
            )
        self._handle: Optional[int] = int(handle)
        _ACTIVE_INSTANCES.add(self)

    @property
    def connected(self) -> bool:
        return (not self._closed) and (self._handle is not None)

    def set_PWM_frequency(self, user_gpio: int, frequency: int) -> int:
        pin = int(user_gpio)
        freq = int(frequency)
        with self._lock:
            if self._closed or self._handle is None:
                return 0
            if not (self._allowed_mask & (1 << pin)):
                raise ValueError(f"GPIO {pin} is not in allowed servo pin set")
            if freq != self._freq_hz:
                rc = self._lib.rp1_servo_pwm_set_frequency(self._handle, freq)
                if rc != 0:
                    raise ValueError(f"Invalid PWM frequency: {freq} Hz (rc={rc})")
                self._freq_hz = freq
                self._period_us = int(round(1_000_000 / self._freq_hz))
            return self._freq_hz

    def set_PWM_range(self, user_gpio: int, range_: int) -> int:
        pin = int(user_gpio)
        rng = int(range_)
        if rng <= 0:
            raise ValueError(f"Invalid PWM range: {rng}")
        with self._lock:
            if not (self._allowed_mask & (1 << pin)):
                raise ValueError(f"GPIO {pin} is not in allowed servo pin set")
            self._pin_ranges[pin] = rng
            return rng

    def set_PWM_dutycycle(self, user_gpio: int, dutycycle: float) -> int:
        pin = int(user_gpio)
        with self._lock:
            if self._closed or self._handle is None:
                return 0
            if not (self._allowed_mask & (1 << pin)):
                raise ValueError(f"GPIO {pin} is not in allowed servo pin set")

            if dutycycle is None or not math.isfinite(float(dutycycle)) or float(dutycycle) <= 0.0:
                pulse_us = 0
            else:
                rng = self._pin_ranges.get(pin, self._period_us)
                if rng == self._period_us:
                    raw_us = int(round(float(dutycycle)))
                else:
                    raw_us = int(round(float(dutycycle) * self._period_us / float(rng)))
                pulse_us = max(self._min_us, min(raw_us, self._max_us))

            rc = self._lib.rp1_servo_pwm_set_pulse_us(self._handle, pin, pulse_us)
            if rc != 0:
                raise RuntimeError(f"rp1_servo_pwm_set_pulse_us(gpio={pin}, us={pulse_us}) failed: rc={rc}")
            return 0

    def set_servo_pulsewidth(self, user_gpio: int, pulsewidth: float) -> int:
        """pigpio-compatible convenience method taking pulsewidth directly in us."""
        pin = int(user_gpio)
        with self._lock:
            if self._closed or self._handle is None:
                return 0
            if pulsewidth is None or not math.isfinite(float(pulsewidth)) or float(pulsewidth) <= 0.0:
                pulse_us = 0
            else:
                pulse_us = max(self._min_us, min(int(round(float(pulsewidth))), self._max_us))
            rc = self._lib.rp1_servo_pwm_set_pulse_us(self._handle, pin, pulse_us)
            if rc != 0:
                raise RuntimeError(f"rp1_servo_pwm_set_pulse_us(gpio={pin}, us={pulse_us}) failed: rc={rc}")
            return 0

    def set_all_zero(self) -> None:
        with self._lock:
            if not self._closed and self._handle is not None:
                self._lib.rp1_servo_pwm_set_all_zero(self._handle)

    def get_pulse_us(self, user_gpio: int) -> int:
        with self._lock:
            if self._closed or self._handle is None:
                return 0
            return int(self._lib.rp1_servo_pwm_get_pulse_us(self._handle, int(user_gpio)))

    def get_stats(self) -> dict:
        stats = RP1ServoPWMStats()
        with self._lock:
            if self._closed or self._handle is None:
                return {}
            self._lib.rp1_servo_pwm_get_stats(self._handle, ctypes.byref(stats))
        return {
            "frames_sent": stats.frames_sent,
            "dma_errors": stats.dma_errors,
            "clamp_events": stats.clamp_events,
            "freq_hz": stats.freq_hz,
            "min_us": stats.min_us,
            "max_us": stats.max_us,
            "sm_clock_hz": stats.sm_clock_hz,
            "sm": stats.sm,
            "allowed_mask": stats.allowed_mask,
            "active_mask": stats.active_mask,
        }

    def stop(self) -> None:
        with self._lock:
            if self._closed or self._handle is None:
                return
            self._closed = True
            handle = self._handle
            self._handle = None
        self._lib.rp1_servo_pwm_close(handle)

    close = stop

    def __enter__(self) -> "RP1PioPigpioCompat":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


def pi(*args, **kwargs) -> RP1PioPigpioCompat:
    """Factory matching pigpio.pi()."""
    min_us = int(os.environ.get("RP1_PWM_MIN_US", DEFAULT_MIN_US))
    max_us = int(os.environ.get("RP1_PWM_MAX_US", DEFAULT_MAX_US))
    freq_hz = int(os.environ.get("RP1_PWM_FREQ_HZ", DEFAULT_FREQ_HZ))
    return RP1PioPigpioCompat(
        freq_hz=kwargs.get("freq_hz", freq_hz),
        min_us=kwargs.get("min_us", min_us),
        max_us=kwargs.get("max_us", max_us),
    )
