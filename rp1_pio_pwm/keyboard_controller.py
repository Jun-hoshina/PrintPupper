"""Game-style keyboard controller compatible with PrintPupper's JoystickInterface.

Supports two input backends with zero external pip dependencies:
  1. Linux evdev (/dev/input/event*) direct reader: true key-down / key-up and
     multi-key simultaneous presses (ideal for USB dongle keyboard plugged into Pi 5).
  2. Terminal raw stdin (termios) fallback: works over SSH or any TTY.
"""

from __future__ import annotations

import glob
import os
import select
import struct
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

# Ensure PrintPupper src/ modules are importable
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from Command import Command
from State import RState
from Utilities import clipped_first_order_filter, deadband

# Linux input_event struct on 64-bit Linux (aarch64): struct timeval (qq) + H H i = 24 bytes
_INPUT_EVENT_FMT = "llHHi"
_INPUT_EVENT_SIZE = struct.calcsize(_INPUT_EVENT_FMT)
_EV_KEY = 0x01

# Linux key codes (from linux/input-event-codes.h)
KEY_ESC = 1
KEY_1 = 2
KEY_2 = 3
KEY_0 = 11
KEY_TAB = 15
KEY_Q = 16
KEY_W = 17
KEY_E = 18
KEY_R = 19
KEY_T = 20
KEY_I = 23
KEY_LEFTBRACE = 26
KEY_RIGHTBRACE = 27
KEY_ENTER = 28
KEY_A = 30
KEY_S = 31
KEY_D = 32
KEY_F = 33
KEY_K = 37
KEY_X = 45
KEY_C = 46
KEY_M = 50
KEY_SPACE = 57
KEY_LEFTCTRL = 29
KEY_RIGHTCTRL = 97
KEY_UP = 103
KEY_LEFT = 105
KEY_RIGHT = 106
KEY_DOWN = 108

_CODE_TO_ACTION = {
    KEY_W: "forward",
    KEY_S: "backward",
    KEY_A: "left",
    KEY_D: "right",
    KEY_Q: "yaw_left",
    KEY_E: "yaw_right",
    KEY_UP: "pitch_up",
    KEY_I: "pitch_up",
    KEY_DOWN: "pitch_down",
    KEY_K: "pitch_down",
    KEY_R: "height_up",
    KEY_F: "height_down",
}

_CHAR_TO_ACTION = {
    "w": "forward",
    "s": "backward",
    "a": "left",
    "d": "right",
    "q": "yaw_left",
    "e": "yaw_right",
    "i": "pitch_up",
    "k": "pitch_down",
    "r": "height_up",
    "f": "height_down",
}


def find_keyboard_event_devices() -> List[str]:
    """Find readable /dev/input/event* devices that look like keyboards."""
    candidates: List[str] = []
    by_id = sorted(glob.glob("/dev/input/by-id/*-event-kbd"))
    for p in by_id:
        real = os.path.realpath(p)
        if os.access(real, os.R_OK) and real not in candidates:
            candidates.append(real)

    # Fallback: scan /sys/class/input/event*/device/capabilities/key
    for ev_sys in sorted(glob.glob("/sys/class/input/event*")):
        name = Path(ev_sys).name
        dev = f"/dev/input/{name}"
        if dev in candidates or not os.access(dev, os.R_OK):
            continue
        cap_file = Path(ev_sys) / "device" / "capabilities" / "key"
        try:
            parts = cap_file.read_text().strip().split()
            low_word = int(parts[-1], 16) if parts else 0
            # Check for standard letter keys W (17), A (30), S (31), D (32)
            has_wasd = bool((low_word & (1 << KEY_W)) and (low_word & (1 << KEY_A)))
            if has_wasd:
                candidates.append(dev)
        except Exception:
            continue
    return candidates


class KeyboardJoystickInterface:
    """Drop-in replacement for JoystickInterface driven by a USB or TTY keyboard."""

    def __init__(
        self,
        config,
        prefer_evdev: bool = True,
        device_path: Optional[str] = None,
        stdin_hold_timeout: float = 0.35,
    ) -> None:
        self.config = config
        self.stdin_hold_timeout = stdin_hold_timeout
        self.exit_requested = False

        self._lock = threading.Lock()
        self._held_actions: Set[str] = set()
        self._stdin_action_until: Dict[str, float] = {}
        self._pulse_events: Dict[str, bool] = {
            "activate": False,
            "trot": False,
            "hands_r": False,
            "hands_l": False,
            "emergency_rest": False,
            "imu_toggle": False,
        }
        self._imu_gain_delta = 0.0
        self._ctrl_held = False
        self._stop_event = threading.Event()
        self._orig_termios = None
        self._stdin_fd: Optional[int] = None

        self.backend_name = "none"
        self.evdev_paths: List[str] = []
        self._evdev_fds: List[int] = []

        if prefer_evdev:
            if device_path:
                if os.access(device_path, os.R_OK):
                    self.evdev_paths = [device_path]
            else:
                self.evdev_paths = find_keyboard_event_devices()

        for path in self.evdev_paths:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                self._evdev_fds.append(fd)
            except OSError:
                pass

        if self._evdev_fds:
            self.backend_name = f"evdev ({', '.join(self.evdev_paths)})"
        elif sys.stdin.isatty():
            self.backend_name = "terminal-stdin"
        else:
            self.backend_name = "headless-noop"

        # Put TTY into cbreak/no-echo mode so keystrokes don't clutter status line
        # and so stdin fallback works seamlessly alongside evdev.
        if sys.stdin.isatty():
            try:
                self._stdin_fd = sys.stdin.fileno()
                self._orig_termios = termios.tcgetattr(self._stdin_fd)
                tty.setcbreak(self._stdin_fd)
                # Disable echo while keeping ISIG so Ctrl+C still sends SIGINT
                attrs = termios.tcgetattr(self._stdin_fd)
                attrs[3] &= ~termios.ECHO
                termios.tcsetattr(self._stdin_fd, termios.TCSANOW, attrs)
            except termios.error:
                self._orig_termios = None
                self._stdin_fd = None

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        for fd in self._evdev_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._evdev_fds.clear()
        if self._orig_termios is not None and self._stdin_fd is not None:
            try:
                termios.tcsetattr(self._stdin_fd, termios.TCSADRAIN, self._orig_termios)
            except termios.error:
                pass
            self._orig_termios = None

    def set_color(self, color) -> None:
        # No PS4 lightbar on keyboard; kept for API compatibility
        return

    def _trigger_event(self, name: str) -> None:
        with self._lock:
            self._pulse_events[name] = True

    def _handle_evdev_key(self, code: int, value: int) -> None:
        # value: 0=release, 1=press, 2=autorepeat
        if code in (KEY_LEFTCTRL, KEY_RIGHTCTRL):
            self._ctrl_held = (value != 0)
            return

        if code == KEY_ESC and value == 1:
            self.exit_requested = True
            return
        if code == KEY_C and value == 1 and self._ctrl_held:
            self.exit_requested = True
            return

        if code in (KEY_ENTER, KEY_SPACE) and value == 1:
            self._trigger_event("activate")
            return
        if code in (KEY_T, KEY_TAB) and value == 1:
            self._trigger_event("trot")
            return
        if code == KEY_1 and value == 1:
            self._trigger_event("hands_r")
            return
        if code == KEY_2 and value == 1:
            self._trigger_event("hands_l")
            return
        if code in (KEY_0, KEY_X) and value == 1:
            with self._lock:
                self._held_actions.clear()
                self._pulse_events["emergency_rest"] = True
            return
        if code == KEY_M and value == 1:
            self._trigger_event("imu_toggle")
            return
        if code == KEY_LEFTBRACE and value == 1:
            with self._lock:
                self._imu_gain_delta -= 0.05
            return
        if code == KEY_RIGHTBRACE and value == 1:
            with self._lock:
                self._imu_gain_delta += 0.05
            return

        act = _CODE_TO_ACTION.get(code)
        if act is not None:
            with self._lock:
                if value == 0:
                    self._held_actions.discard(act)
                else:
                    self._held_actions.add(act)

    def _handle_stdin_bytes(self, data: bytes) -> None:
        now = time.monotonic()
        i = 0
        n = len(data)
        while i < n:
            b = data[i]
            # Escape sequences (arrow keys) vs plain Esc
            if b == 0x1B:
                if i + 2 < n and data[i + 1] == ord("["):
                    code = data[i + 2]
                    if code == ord("A"):  # Up
                        with self._lock:
                            self._stdin_action_until["pitch_up"] = now + self.stdin_hold_timeout
                    elif code == ord("B"):  # Down
                        with self._lock:
                            self._stdin_action_until["pitch_down"] = now + self.stdin_hold_timeout
                    i += 3
                    continue
                else:
                    self.exit_requested = True
                    return
            if b == 0x03:  # Ctrl+C
                self.exit_requested = True
                return

            ch = chr(b).lower()
            if ch in ("\r", "\n", " "):
                self._trigger_event("activate")
            elif ch in ("t", "\t"):
                self._trigger_event("trot")
            elif ch == "1":
                self._trigger_event("hands_r")
            elif ch == "2":
                self._trigger_event("hands_l")
            elif ch in ("0", "x"):
                with self._lock:
                    self._stdin_action_until.clear()
                    self._pulse_events["emergency_rest"] = True
            elif ch == "m":
                self._trigger_event("imu_toggle")
            elif ch == "[":
                with self._lock:
                    self._imu_gain_delta -= 0.05
            elif ch == "]":
                with self._lock:
                    self._imu_gain_delta += 0.05
            elif ch in _CHAR_TO_ACTION:
                act = _CHAR_TO_ACTION[ch]
                with self._lock:
                    self._stdin_action_until[act] = now + self.stdin_hold_timeout
            i += 1

    def _reader_loop(self) -> None:
        use_stdin_for_motion = len(self._evdev_fds) == 0
        while not self._stop_event.is_set():
            watch_fds = list(self._evdev_fds)
            if self._stdin_fd is not None:
                watch_fds.append(self._stdin_fd)
            if not watch_fds:
                time.sleep(0.05)
                continue

            try:
                ready, _, _ = select.select(watch_fds, [], [], 0.05)
            except (OSError, ValueError):
                break

            for fd in ready:
                if fd == self._stdin_fd:
                    try:
                        chunk = os.read(fd, 64)
                    except OSError:
                        chunk = b""
                    if chunk:
                        if use_stdin_for_motion:
                            self._handle_stdin_bytes(chunk)
                        else:
                            # When evdev is active, only watch stdin for Esc / Ctrl+C
                            if b"\x03" in chunk or chunk == b"\x1b":
                                self.exit_requested = True
                else:
                    while True:
                        try:
                            raw = os.read(fd, _INPUT_EVENT_SIZE * 16)
                        except BlockingIOError:
                            break
                        except OSError:
                            break
                        if not raw:
                            break
                        for offset in range(0, len(raw) - _INPUT_EVENT_SIZE + 1, _INPUT_EVENT_SIZE):
                            _sec, _usec, ev_type, code, value = struct.unpack_from(_INPUT_EVENT_FMT, raw, offset)
                            if ev_type == _EV_KEY:
                                self._handle_evdev_key(code, value)

    def _snapshot_actions(self) -> tuple[Set[str], Dict[str, bool]]:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, t in self._stdin_action_until.items() if t < now]
            for k in expired:
                del self._stdin_action_until[k]
            active = set(self._held_actions) | set(self._stdin_action_until.keys())
            events = dict(self._pulse_events)
            for k in self._pulse_events:
                self._pulse_events[k] = False
        return active, events

    def consume_imu_toggle(self) -> bool:
        with self._lock:
            val = self._pulse_events["imu_toggle"]
            self._pulse_events["imu_toggle"] = False
            return val

    def consume_imu_gain_delta(self) -> float:
        with self._lock:
            delta = self._imu_gain_delta
            self._imu_gain_delta = 0.0
            return delta

    def get_command(self, state, do_print: bool = False) -> Command:
        cmd = Command()
        active, events = self._snapshot_actions()

        cmd.activate_event = 1 if events["activate"] else 0
        if cmd.activate_event:
            state.height = self.config.default_z_ref

        if events["emergency_rest"]:
            if state.now_state == RState.TROT:
                cmd.trot_event = True
            cmd.horizontal_velocity = np.array([0.0, 0.0])
            cmd.yaw_rate = 0.0
            cmd.height = state.height
            cmd.pitch = state.pitch
            return cmd

        cmd.trot_event = bool(events["trot"])
        if events["hands_r"]:
            cmd.hands_event = True
            cmd.hands_event_arg_RL = 0
        elif events["hands_l"]:
            cmd.hands_event = True
            cmd.hands_event_arg_RL = 1

        ly = (1.0 if "forward" in active else 0.0) - (1.0 if "backward" in active else 0.0)
        lx = (1.0 if "right" in active else 0.0) - (1.0 if "left" in active else 0.0)
        rx = (1.0 if "yaw_right" in active else 0.0) - (1.0 if "yaw_left" in active else 0.0)
        ry = (1.0 if "pitch_down" in active else 0.0) - (1.0 if "pitch_up" in active else 0.0)
        dpady = (1 if "height_up" in active else 0) - (1 if "height_down" in active else 0)

        x_vel = ly * (self.config.max_x_velocity if ly >= 0 else self.config.max_x_velocity_minus)
        y_vel = lx * -self.config.max_y_velocity
        cmd.horizontal_velocity = np.array([x_vel, y_vel])
        cmd.yaw_rate = rx * -self.config.max_yaw_rate

        message_dt = self.config.dt
        cmd.height = state.height - message_dt * self.config.z_speed * dpady
        cmd.height = max(self.config.min_z_ref, min(cmd.height, self.config.max_z_ref))

        now_trot = (state.now_state == RState.TROT)
        down_speed = abs(cmd.height - self.config.default_z_ref) > self.config.z_delta_as_down_speed
        if down_speed:
            cmd.horizontal_velocity *= self.config.z_delta_as_down_speed_rate
            cmd.yaw_rate *= self.config.z_delta_as_down_speed_rate
            self.config.z_clearance = self.config.z_clearance_as_down
        else:
            self.config.z_clearance = self.config.z_clearance_as_normal

        max_pitch = self.config.max_pitch_as_trot if (now_trot or down_speed) else self.config.max_pitch
        pitch = ry * -1.0 * max_pitch
        deadbanded_pitch = deadband(pitch, self.config.pitch_deadband)
        pitch_rate = clipped_first_order_filter(
            state.pitch,
            deadbanded_pitch,
            self.config.max_pitch_rate,
            self.config.pitch_time_constant,
        )
        cmd.pitch = state.pitch + message_dt * pitch_rate

        if do_print:
            print(f"keys={sorted(active)} vel={cmd.horizontal_velocity} yaw={cmd.yaw_rate:.2f}")
        return cmd
