"""Load adjustable servo angle-to-PWM conversion parameters (180 deg / 270 deg)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Any

PROFILE_PATH = Path(__file__).resolve().parent / "servo_profile.json"

HARD_MIN_US = 500
HARD_MAX_US = 2500


def load_servo_profile(src_dir: Path | None = None) -> Dict[str, Any]:
    """Return servo PWM conversion parameters.

    Priority (highest to lowest):
      1. Environment variable PRINTPUPPER_SERVO_DEG (e.g. "180" or "270")
      2. Legacy flag file <src_dir>/_servo_type_270deg (forces 270 deg if present)
      3. rp1_pio_pwm/servo_profile.json
    """
    cfg: Dict[str, Any] = {
        "servo_range_deg": 180.0,
        "pwm_freq_hz": 100,
        "pwm_usec_neutral": 1500,
        "pwm_usec_hard_min": HARD_MIN_US,
        "pwm_usec_hard_max": HARD_MAX_US,
        "model_span_deg": 180.0,
    }

    if PROFILE_PATH.is_file():
        with PROFILE_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        for key in cfg:
            if key in raw:
                cfg[key] = raw[key]

    source = str(PROFILE_PATH.name)
    if src_dir is not None and (src_dir / "_servo_type_270deg").is_file():
        cfg["servo_range_deg"] = 270.0
        source = "_servo_type_270deg"

    env_deg = os.environ.get("PRINTPUPPER_SERVO_DEG")
    if env_deg:
        cfg["servo_range_deg"] = float(env_deg)
        source = f"env:PRINTPUPPER_SERVO_DEG={env_deg}"

    hard_min = max(HARD_MIN_US, int(cfg["pwm_usec_hard_min"]))
    hard_max = min(HARD_MAX_US, int(cfg["pwm_usec_hard_max"]))
    if hard_max <= hard_min:
        hard_min, hard_max = HARD_MIN_US, HARD_MAX_US

    neutral = max(hard_min, min(int(cfg["pwm_usec_neutral"]), hard_max))
    servo_range_deg = max(90.0, min(float(cfg["servo_range_deg"]), 360.0))
    model_span_deg = max(60.0, min(float(cfg["model_span_deg"]), servo_range_deg))
    freq_hz = max(20, min(int(cfg["pwm_freq_hz"]), 333))

    # Full electrical span (hard_max - hard_min = 2000 us) corresponds to servo_range_deg.
    # For +/-90 deg (model_span_deg = 180 deg):
    #   180 deg servo -> 1500 +/- 1000 us (500..2500 us)
    #   270 deg servo -> 1500 +/-  667 us (833..2167 us)
    usec_per_deg = float(hard_max - hard_min) / servo_range_deg
    half_span_us = int(round((model_span_deg / 2.0) * usec_per_deg))
    pwm_usec_min = max(hard_min, neutral - half_span_us)
    pwm_usec_max = min(hard_max, neutral + half_span_us)
    pwm_usec_per_rad = usec_per_deg * (180.0 / math.pi)

    return {
        "source": source,
        "servo_range_deg": servo_range_deg,
        "pwm_freq": freq_hz,
        "pwm_usec_neutral": neutral,
        "pwm_usec_min": pwm_usec_min,
        "pwm_usec_max": pwm_usec_max,
        "pwm_usec_hard_min": hard_min,
        "pwm_usec_hard_max": hard_max,
        "pwm_usec_range": int(1_000_000 / freq_hz),
        "pwm_usec_per_rad": pwm_usec_per_rad,
    }
