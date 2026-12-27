"""PD attitude stabilizer with deadband and online self-oscillation suppression.

Computes a compensated orientation quaternion [w, x, y, z] that can be passed
directly into PrintPupper's existing Controller.py (with config.imu_correction_factor=1.0).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Tuple

import numpy as np
from transforms3d.euler import euler2quat

DEG_TO_RAD = math.pi / 180.0


def apply_smooth_deadband(value: float, deadband: float) -> float:
    if deadband <= 0.0:
        return value
    if abs(value) <= deadband:
        return 0.0
    return math.copysign(abs(value) - deadband, value)


def detect_oscillation(
    rates: Deque[float],
    min_crossings: int = 4,
    rms_threshold: float = 0.16,
    min_growth_ratio: float = 0.72,
) -> Tuple[bool, float, int]:
    """Detect sustained or growing oscillation from a ~1.0-1.2s rate history.

    Returns (is_oscillating, late_rms, zero_crossings).
    """
    n = len(rates)
    if n < 40:
        return False, 0.0, 0

    arr = np.fromiter(rates, dtype=float, count=n)
    half = n // 2
    early = arr[:half]
    late = arr[half:]

    early_rms = float(np.sqrt(np.mean(early * early)))
    late_rms = float(np.sqrt(np.mean(late * late)))

    # Count sign reversals above a small noise floor (0.04 rad/s ~ 2.3 deg/s)
    crossings = 0
    last_sign = 0
    for v in arr:
        if v > 0.04:
            s = 1
        elif v < -0.04:
            s = -1
        else:
            continue
        if last_sign != 0 and s != last_sign:
            crossings += 1
        last_sign = s

    # Sustained/growing oscillation: enough reversals AND significant late energy
    # that is not decaying cleanly
    is_osc = (
        crossings >= min_crossings
        and late_rms >= rms_threshold
        and (late_rms >= early_rms * min_growth_ratio or late_rms >= rms_threshold * 1.8)
    )
    return is_osc, late_rms, crossings


class IMUStabilizer:
    """PD + deadband + online adaptive oscillation damping for PrintPupper."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.kp_base = float(cfg.get("correction_factor", 0.50))
        self.kd_base = float(cfg.get("kd_damping", 0.025))
        self.deadband_rad = float(cfg.get("deadband_deg", 1.0)) * DEG_TO_RAD
        self.gyro_lpf_alpha = float(cfg.get("gyro_lpf_alpha", 0.45))
        self.max_tilt_rad = float(cfg.get("max_tilt_rad", 0.40))
        self.auto_damp = bool(cfg.get("auto_damp_oscillation", True))
        self.min_scale = float(cfg.get("auto_damp_min_scale", 0.30))

        self.gain_scale = 1.0
        self._lpf_gx = 0.0
        self._lpf_gy = 0.0
        self._hist_gx: Deque[float] = deque(maxlen=110)  # ~1.1 s at 100 Hz
        self._hist_gy: Deque[float] = deque(maxlen=110)
        self._cooldown_ticks = 0
        self.damp_events = 0
        self.last_event_msg = ""

    @property
    def effective_kp(self) -> float:
        return self.kp_base * self.gain_scale

    @property
    def effective_kd(self) -> float:
        return self.kd_base * self.gain_scale

    def set_base_kp(self, new_kp: float) -> None:
        self.kp_base = max(0.0, min(1.5, float(new_kp)))
        self.reset_adaptation()

    def reset_adaptation(self) -> None:
        self.gain_scale = 1.0
        self._hist_gx.clear()
        self._hist_gy.clear()
        self._cooldown_ticks = 0
        self.last_event_msg = ""

    def compute(
        self,
        roll_rad: float,
        pitch_rad: float,
        rate_roll_rad_s: float,
        rate_pitch_rad_s: float,
        is_trot: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """Return (compensated_quaternion, gain_was_reduced_this_step)."""
        # Low-pass filter gyro rates to avoid amplifying servo gear jitter
        a = self.gyro_lpf_alpha
        self._lpf_gx = a * rate_roll_rad_s + (1.0 - a) * self._lpf_gx
        self._lpf_gy = a * rate_pitch_rad_s + (1.0 - a) * self._lpf_gy

        self._hist_gx.append(self._lpf_gx)
        self._hist_gy.append(self._lpf_gy)

        reduced = False
        if self.auto_damp and self.kp_base > 0.05:
            if self._cooldown_ticks > 0:
                self._cooldown_ticks -= 1
            else:
                # Higher threshold during TROT to avoid reacting to normal gait sway
                rms_thr = 0.35 if is_trot else 0.16
                osc_r, rms_r, cr_r = detect_oscillation(self._hist_gx, min_crossings=4, rms_threshold=rms_thr)
                osc_p, rms_p, cr_p = detect_oscillation(self._hist_gy, min_crossings=4, rms_threshold=rms_thr)
                if (osc_r or osc_p) and self.gain_scale > self.min_scale + 1e-6:
                    old_kp = self.effective_kp
                    self.gain_scale = max(self.min_scale, self.gain_scale * 0.82)
                    self._cooldown_ticks = 45  # Wait ~0.45 s to observe effect
                    self._hist_gx.clear()
                    self._hist_gy.clear()
                    self.damp_events += 1
                    reduced = True
                    axis_name = "roll" if osc_r else "pitch"
                    rms_val = rms_r if osc_r else rms_p
                    cr_val = cr_r if osc_r else cr_p
                    self.last_event_msg = (
                        f"Oscillation on {axis_name} (rms={rms_val:.2f} rad/s, crossings={cr_val}) "
                        f"-> auto-damped kp {old_kp:.2f} -> {self.effective_kp:.2f}"
                    )

        r_db = apply_smooth_deadband(roll_rad, self.deadband_rad)
        p_db = apply_smooth_deadband(pitch_rad, self.deadband_rad)

        # PD compensation angles (capped to max_tilt_rad)
        u_roll = self.effective_kp * r_db + self.effective_kd * self._lpf_gx
        u_pitch = self.effective_kp * p_db + self.effective_kd * self._lpf_gy

        u_roll = float(np.clip(u_roll, -self.max_tilt_rad, self.max_tilt_rad))
        u_pitch = float(np.clip(u_pitch, -self.max_tilt_rad, self.max_tilt_rad))

        return np.array(euler2quat(u_roll, u_pitch, 0.0), dtype=float), reduced
