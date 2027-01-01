#!/usr/bin/env python3
"""End-to-end Fall Recovery -> Smooth Neutral -> Previously Trained CandC-Rough Walk Handoff.

Supports comparing three recovery backends seamlessly handing off into the exact exported
Pi 5 walking policy (`src/rl/policies/printpupper_candC_rough_v2.npz`, 1.67 Hz calm trot):
  - algo : Pure algorithmic (non-RL) IMU-driven keyframe-trajectory recovery (zero NN)
  - recB : Trained RL policy RecB (Strict 4-bar linkage margin, 4.5 rad/s)
  - recD : Trained RL policy RecD (3-phase keyframe-guided, 6.0 rad/s)

Outputs quantitative metrics (recovery rate, recovery time, linkage transmission angle mu,
loop error, calm standing power, post-handoff walk speed & stability) and an optional
multi-pose HUD showcase MP4 video.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Benchmark & record Recovery -> CandC-Rough Walk handoff.")
parser.add_argument("--recover_mode", type=str, required=True, choices=["algo", "recB", "recD"])
parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit RL recovery checkpoint .pt path.")
parser.add_argument("--label", type=str, default=None, help="Optional custom HUD label for videos.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--friction", type=float, default=0.80)
parser.add_argument("--delay", type=int, default=2, help="Control-step actuator delay @ 50Hz (default 2 = 40ms DS3235+Pi5).")
parser.add_argument("--walk_vx", type=float, default=0.22, help="Forward command [m/s] after handoff.")
parser.add_argument("--video", type=Path, default=None, help="Optional sequential 4-pose Recovery+Walk MP4.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video is not None:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import gymnasium as gym
import imageio
import importlib.metadata
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from rl.joint_mapping import (
    DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD,
    DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
    DEFAULT_RECOVERY_MAX_PIN_DIST_M,
    RECOVERY_PER_JOINT_LIMITS_RAD,
    RECOVERY_SAFE_LIMITS_RAD,
    build_joint_limit_arrays,
    build_leg_thigh_knee_pairs,
    build_lr_shoulder_thigh_pairs,
    clamp_sim_deltas_with_link_guard,
)
from rl.policy_numpy import NumpyMLPPolicy
from rl.recovery_controller import AlgorithmicRecoveryController as DeployedAlgoController
import printpupper_rl  # noqa: F401
from printpupper_rl.tasks.agents.rsl_rl_ppo_cfg import (
    PrintpupperRecBPPORunnerCfg,
    PrintpupperRecDPPORunnerCfg,
)
from printpupper_rl.tasks.recover_candidates_env_cfg import (
    PrintpupperRecBStrictLinkageEnvCfg_PLAY,
    PrintpupperRecDKeyframeGuidedEnvCfg_PLAY,
)
from printpupper_rl.tasks.recover_env_cfg import PrintpupperRecoverEnvCfg_PLAY

LOGS_ROOT = _REPO_ROOT / "isaaclab" / "logs" / "rsl_rl"
ANCHORS_PATH = _REPO_ROOT / "isaaclab" / "assets" / "closed_loop_anchors.json"
WALK_POLICY_NPZ = _REPO_ROOT / "src" / "rl" / "policies" / "printpupper_candC_rough_v2.npz"
WALK_DEPLOY_JSON = _REPO_ROOT / "src" / "rl" / "policies" / "deploy_config.json"
LEGS = ("fl", "fr", "bl", "br")

MODES = [
    ("upside_down", "Upside-Down", 6.5),
    ("left_side", "Left Side", 6.0),
    ("right_side", "Right Side", 6.0),
    ("prone", "Prone", 4.5),
]


def _loop_errors_and_mu(robot, b0_ids, b1_ids, lp0, lp1):
    p0, q0 = robot.data.body_pos_w[:, b0_ids], robot.data.body_quat_w[:, b0_ids]
    p1, q1 = robot.data.body_pos_w[:, b1_ids], robot.data.body_quat_w[:, b1_ids]
    n = p0.shape[0]
    v0 = math_utils.quat_apply(q0, lp0.unsqueeze(0).expand(n, -1, -1))
    v1 = math_utils.quat_apply(q1, lp1.unsqueeze(0).expand(n, -1, -1))
    err_mm = torch.linalg.norm((p0 + v0) - (p1 + v1), dim=-1) * 1000.0
    n0 = torch.clamp(torch.linalg.norm(v0, dim=-1), min=1e-6)
    n1 = torch.clamp(torch.linalg.norm(v1, dim=-1), min=1e-6)
    cos_mu = torch.clamp(torch.sum(v0 * v1, dim=-1) / (n0 * n1), -1.0, 1.0)
    mu_deg = torch.rad2deg(torch.acos(cos_mu))
    return err_mm, mu_deg


class VectorTermMajorHistory:
    """Batched NumPy replica of Isaac Lab ObservationManager term-major history buffer."""

    def __init__(self, num_envs: int, specs: list[tuple[str, int]], history_len: int = 10) -> None:
        self.num_envs = num_envs
        self.specs = specs
        self.history_len = history_len
        self.bufs = {name: deque(maxlen=history_len) for name, _ in specs}
        self.initialized = False

    def reset(self) -> None:
        for b in self.bufs.values():
            b.clear()
        self.initialized = False

    def reset_envs(self, mask: np.ndarray, init_vals: dict[str, np.ndarray]) -> None:
        if not self.initialized or not np.any(mask):
            return
        for name, dim in self.specs:
            val = init_vals[name][mask].reshape(-1, dim)
            for slot in self.bufs[name]:
                slot[mask] = val

    def append_and_flatten(self, vals: dict[str, np.ndarray]) -> np.ndarray:
        chunks = []
        for name, dim in self.specs:
            v = np.asarray(vals[name], dtype=np.float32).reshape(self.num_envs, dim)
            b = self.bufs[name]
            if not self.initialized:
                b.clear()
                for _ in range(self.history_len):
                    b.append(v.copy())
            else:
                b.append(v.copy())
            # (N, H, dim) -> (N, H*dim) term-major oldest->newest
            stacked = np.stack(list(b), axis=1).reshape(self.num_envs, self.history_len * dim)
            chunks.append(stacked)
        self.initialized = True
        return np.concatenate(chunks, axis=-1)


class AlgorithmicRecoveryController:
    """Pure algorithmic (non-RL) IMU-driven piecewise-linear self-righting trajectory controller.

    Uses only IMU gravity direction to select downhill roll direction & retry if needed.
    All waypoints stay on the singularity-free 4-bar linkage diagonal and end at exact neutral (0.0 W).
    """

    def __init__(self, active_names: list[str], device: torch.device) -> None:
        self.device = device
        idx = {n: i for i, n in enumerate(active_names)}

        def make_pose(fl, fr, bl, br):
            v = torch.zeros(12, device=device)
            for leg, (sh_out, th, uk) in [("fl", fl), ("fr", fr), ("bl", bl), ("br", br)]:
                sgn = +1.0 if leg in ("fl", "fr") else -1.0
                v[idx[f"{leg}_shoulder_joint"]] = sgn * sh_out
                v[idx[f"{leg}_thigh_joint"]] = th
                v[idx[f"{leg}_upperknee_joint"]] = uk
            return v

        def mirror_lr(v):
            m = v.clone()
            for a in ("shoulder", "thigh", "upperknee"):
                for f1, f2 in [("fl", "fr"), ("bl", "br")]:
                    i1, i2 = idx[f"{f1}_{a}_joint"], idx[f"{f2}_{a}_joint"]
                    m[i1], m[i2] = v[i2].clone(), v[i1].clone()
            return m

        self.p_tip_l = make_pose((+1.55, +1.75, +1.78), (-0.55, +1.75, +1.78), (+1.45, +1.75, +1.78), (+0.20, +1.25, +1.60))
        self.p_tip_r = mirror_lr(self.p_tip_l)

        keyframes_l = [
            (0.00, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
            (0.40, make_pose((+1.38, +1.70, +1.74), (-0.55, +1.65, +1.74), (+1.16, +1.65, +1.74), (+0.30, +1.20, +1.55))),
            (0.62, make_pose((+0.60, +1.75, +1.78), (-0.55, +1.10, +1.65), (+0.30, +1.70, +1.78), (+1.20, +1.00, +1.65))),
            (0.84, make_pose((-0.20, +1.75, +1.78), (-0.55, +0.75, +1.45), (+0.20, +1.30, +1.75), (+1.25, +0.95, +1.70))),
            (1.06, make_pose((-0.55, +1.75, +1.78), (-0.55, +0.85, +1.05), (+1.08, +0.88, +1.45), (+0.30, +0.95, +1.60))),
            (1.28, make_pose((-0.55, +1.75, +1.78), (+0.25, +0.35, +0.20), (+0.72, +0.12, +0.65), (+0.00, +0.50, +1.00))),
            (1.50, make_pose((-0.55, +1.75, +1.78), (+0.78, -0.45, -0.60), (+1.02, -0.22, +0.28), (+0.75, +0.08, +0.15))),
            (1.75, make_pose((+0.00, +1.10, +1.45), (+0.05, -0.22, -0.10), (+0.12, -0.18, -0.10), (+0.08, +0.00, -0.12))),
            (2.05, make_pose((+0.15, +0.28, +0.75), (+0.00, -0.02, +0.02), (+0.00, +0.00, -0.02), (+0.00, +0.00, -0.05))),
            (2.35, make_pose((+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00), (+0.00, +0.00, +0.00))),
        ]
        self.t_knots = torch.tensor([t for t, _ in keyframes_l], device=device)
        self.q_l = torch.stack([q for _, q in keyframes_l], dim=0)
        self.q_r = torch.stack([mirror_lr(q) for _, q in keyframes_l], dim=0)
        self.t_end = float(self.t_knots[-1])
        self.in_tip = None
        self.tip_t = None
        self.t_sched = None
        self.mirror = None

    def reset(self, g_b: torch.Tensor) -> None:
        tilt0 = torch.rad2deg(torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0)))
        self.in_tip = tilt0 >= 135.0
        self.tip_t = torch.zeros(g_b.shape[0], device=self.device)
        self.t_sched = torch.where(
            tilt0 < 45.0,
            torch.full((g_b.shape[0],), self.t_end, device=self.device),
            torch.zeros(g_b.shape[0], device=self.device),
        )
        self.mirror = g_b[:, 1] < 0.0

    def step(self, g_b: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
        tilt = torch.rad2deg(torch.acos(torch.clamp(-g_b[:, 2], -1.0, 1.0)))

        # Phase 0 (UPSIDE_TIP): step directly to P_TIP to rock cleanly off flat back onto side
        self.tip_t = torch.where(self.in_tip, self.tip_t + dt, self.tip_t)
        done_tip = self.in_tip & ((self.tip_t >= 0.42) | ((self.tip_t >= 0.28) & (tilt < 152.0)))
        if done_tip.any():
            self.mirror = torch.where(done_tip & (torch.abs(g_b[:, 1]) > 0.15), g_b[:, 1] < 0.0, self.mirror)
            self.t_sched = torch.where(done_tip, torch.full_like(self.t_sched, 0.40), self.t_sched)
            self.in_tip = self.in_tip & (~done_tip)

        t_c = torch.clamp(self.t_sched, 0.0, self.t_end)
        idx_hi = torch.searchsorted(self.t_knots, t_c, right=True).clamp(1, len(self.t_knots) - 1)
        idx_lo = idx_hi - 1
        t0, t1 = self.t_knots[idx_lo], self.t_knots[idx_hi]
        alpha = ((t_c - t0) / torch.clamp(t1 - t0, min=1e-6)).unsqueeze(-1)
        q_l = (1.0 - alpha) * self.q_l[idx_lo] + alpha * self.q_l[idx_hi]
        q_r = (1.0 - alpha) * self.q_r[idx_lo] + alpha * self.q_r[idx_hi]
        q_sched = torch.where(self.mirror.unsqueeze(-1), q_r, q_l)
        q_tip = torch.where(self.mirror.unsqueeze(-1), self.p_tip_r.unsqueeze(0), self.p_tip_l.unsqueeze(0))
        q_tgt = torch.where(self.in_tip.unsqueeze(-1), q_tip, q_sched)

        self.t_sched = torch.where(self.in_tip, self.t_sched, self.t_sched + dt)
        need_retry = (~self.in_tip) & (self.t_sched >= self.t_end + 0.30) & (tilt > 30.0)
        if need_retry.any():
            self.mirror = torch.where(need_retry, g_b[:, 1] < 0.0, self.mirror)
            self.in_tip = torch.where(need_retry, tilt >= 135.0, self.in_tip)
            self.tip_t = torch.where(need_retry, torch.zeros_like(self.tip_t), self.tip_t)
            self.t_sched = torch.where(need_retry, torch.zeros_like(self.t_sched), self.t_sched)
        return q_tgt


def main() -> None:
    is_video = args_cli.video is not None
    n_envs = 1 if is_video else args_cli.num_envs

    # Load exported Pi 5 walking policy (CandC-Rough upright_v2, 1.67 Hz calm trot!)
    walk_policy = NumpyMLPPolicy(WALK_POLICY_NPZ, WALK_DEPLOY_JSON)
    walk_cfg = walk_policy.deploy_cfg
    walk_scale = float(walk_cfg["action_scale"])
    walk_clip = float(walk_cfg["action_clip"])
    walk_ema = float(walk_cfg["action_ema_alpha"])
    walk_max_delta = float(walk_cfg["action_max_delta_per_step"])
    walk_freq_hz = float(walk_cfg["gait_clock_hz"])

    # Configure Isaac Lab environment with direct radian targets (filtering handled explicitly per phase
    # so transitions between RECOVER -> BLEND_NEUTRAL -> CANDC_WALK are 100% continuous!)
    if args_cli.recover_mode == "recB":
        env_cfg = PrintpupperRecBStrictLinkageEnvCfg_PLAY()
        rec_scale, rec_ema, rec_max_delta = 1.35, 0.40, 0.09
        rec_task_id = "Printpupper-RecB-StrictLinkage-Play-v0"
        rec_agent_cfg = PrintpupperRecBPPORunnerCfg()
        if args_cli.checkpoint is not None:
            rec_ckpt = args_cli.checkpoint
        else:
            rec_ckpt = sorted((LOGS_ROOT / "printpupper_recB_strict_linkage").glob("*/model_*.pt"))[-1]
        label = args_cli.label or "RecB + CandC-Walk"
    elif args_cli.recover_mode == "recD":
        env_cfg = PrintpupperRecDKeyframeGuidedEnvCfg_PLAY()
        rec_scale, rec_ema, rec_max_delta = 1.35, 0.45, 0.12
        rec_task_id = "Printpupper-RecD-KeyframeGuided-Play-v0"
        rec_agent_cfg = PrintpupperRecDPPORunnerCfg()
        if args_cli.checkpoint is not None:
            rec_ckpt = args_cli.checkpoint
        else:
            rec_ckpt = sorted((LOGS_ROOT / "printpupper_recD_keyframe_guided").glob("*_from_base/model_*.pt"))[-1]
        label = args_cli.label or "RecD + CandC-Walk"
    else:
        env_cfg = PrintpupperRecoverEnvCfg_PLAY()
        rec_scale, rec_ema, rec_max_delta = 1.0, 0.85, 0.11
        rec_task_id = "Printpupper-Recover-Play-v0"
        rec_agent_cfg = None
        rec_ckpt = None
        label = args_cli.label or "Algo v5 + CandC-Walk"

    env_cfg.scene.num_envs = n_envs
    env_cfg.episode_length_s = 12.0  # Plenty of time for recovery + stand + 3s walk without auto-reset!
    env_cfg.events.physics_material.params["static_friction_range"] = (args_cli.friction, args_cli.friction)
    env_cfg.events.physics_material.params["dynamic_friction_range"] = (
        args_cli.friction * 0.85,
        args_cli.friction * 0.85,
    )
    if is_video:
        env_cfg.events.add_base_mass = None
        env_cfg.events.base_com = None
        env_cfg.events.actuator_gains = None
        env_cfg.events.reset_base.params["fixed_yaw"] = True
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (0.48, -0.56, 0.28)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.04)
        env_cfg.viewer.resolution = (960, 540)

    # Pass raw radians directly into PhysX (1-step 20ms delay DR matched to deployment);
    # anti-windup + 4-bar link diff guard are applied explicitly below identically to Pi 5!
    env_cfg.actions.joint_pos.scale = 1.0
    env_cfg.actions.joint_pos.ema_alpha = 1.0
    env_cfg.actions.joint_pos.max_delta_per_step = 0.0
    env_cfg.actions.joint_pos.clamp_to_joint_limits = False
    env_cfg.actions.joint_pos.max_link_diff_rad = 0.0
    env_cfg.actions.joint_pos.max_pin_dist_m = 0.0
    env_cfg.actions.joint_pos.max_lr_sh_sum_rad = 0.0
    env_cfg.actions.joint_pos.min_delay = args_cli.delay
    env_cfg.actions.joint_pos.max_delay = args_cli.delay

    render_mode = "rgb_array" if is_video else None
    env = gym.make(rec_task_id, cfg=env_cfg, render_mode=render_mode)
    raw_env = env.unwrapped
    robot = raw_env.scene["robot"]
    sensor = raw_env.scene.sensors["contact_forces"]
    active_ids = [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "thigh", "upperknee"))]
    active_names = [robot.joint_names[i] for i in active_ids]
    trunk_id = sensor.body_names.index("base_link")
    assert active_names == walk_cfg["active_joint_names"], "Joint order mismatch between recover USD and CandC walk policy!"

    # Load RL recovery policy if recB/recD
    rec_policy = None
    if rec_ckpt is not None:
        rec_agent_cfg = handle_deprecated_rsl_rl_cfg(rec_agent_cfg, importlib.metadata.version("rsl-rl-lib"))
        vec_env = RslRlVecEnvWrapper(env, clip_actions=rec_agent_cfg.clip_actions)
        runner = OnPolicyRunner(vec_env, rec_agent_cfg.to_dict(), log_dir=None, device="cuda:0")
        runner.load(str(rec_ckpt))
        rec_policy = runner.get_inference_policy(device="cuda:0")
    else:
        vec_env = None

    deployed_algos = [DeployedAlgoController(active_names, speed_scale=1.0) for _ in range(n_envs)]
    if args_cli.recover_mode == "algo":
        rec_ema = deployed_algos[0].ema_alpha
        rec_max_delta = deployed_algos[0].max_delta_per_step
    rec_lows, rec_highs = build_joint_limit_arrays(active_names, RECOVERY_SAFE_LIMITS_RAD, RECOVERY_PER_JOINT_LIMITS_RAD)
    rec_tk_pairs = build_leg_thigh_knee_pairs(active_names)
    rec_lr_pairs = build_lr_shoulder_thigh_pairs(active_names)

    with ANCHORS_PATH.open("r", encoding="utf-8") as f:
        anchors = json.load(f)
    b0_ids = [robot.body_names.index(anchors[l]["body0"]) for l in LEGS]
    b1_ids = [robot.body_names.index(anchors[l]["body1"]) for l in LEGS]
    lp0 = torch.tensor([anchors[l]["local_pos0"] for l in LEGS], device=raw_env.device, dtype=torch.float32)
    lp1 = torch.tensor([anchors[l]["local_pos1"] for l in LEGS], device=raw_env.device, dtype=torch.float32)

    dt = 0.02
    fps = 50
    writer = None
    if is_video:
        args_cli.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args_cli.video), fps=fps, codec="libx264", quality=8)

    # Separate history buffers so RecB/RecD sees its exact training last_action scale,
    # and CandC-Walk sees its exact 230D obs layout!
    rec_hist = VectorTermMajorHistory(n_envs, [("base_ang_vel", 3), ("projected_gravity", 3), ("actions", 12)], 10)
    walk_hist = VectorTermMajorHistory(
        n_envs,
        [("base_ang_vel", 3), ("projected_gravity", 3), ("velocity_commands", 3), ("gait_clock", 2), ("actions", 12)],
        10,
    )

    print(f"\n=== [{label}] End-to-End Recovery -> Neutral -> CandC-Rough Walk (mu={args_cli.friction:.2f}, vx={args_cli.walk_vx:.2f}) ===")
    print(
        f"{'Fall Mode':12s} | {'RecOK':>6s} | {'WalkOK':>6s} | {'RecT':>6s} | {'WalkVx':>7s} | "
        f"{'StandPwr':>8s} | {'MuRange(deg)':>13s} | {'Loop':>6s}"
    )
    print("-" * 88)

    try:
        for mode_key, mode_label, video_secs in MODES:
            raw_env.event_manager.get_term_cfg("reset_base").params["mode"] = mode_key
            env.reset()
            g0 = robot.data.projected_gravity_b.cpu().numpy().astype(np.float32)
            for i_e in range(n_envs):
                deployed_algos[i_e].reset(g0[i_e])
            rec_hist.reset()
            walk_hist.reset()

            # Per-env phase state machine:
            #   0 = RECOVER, 1 = BLEND_NEUTRAL (0.6s), 2 = STAND_PAUSE (0.5s), 3 = CANDC_WALK
            phase = np.zeros(n_envs, dtype=np.int32)
            phase_t = np.zeros(n_envs, dtype=np.float32)
            upright_streak = np.zeros(n_envs, dtype=np.int32)
            rec_time = np.full(n_envs, -1.0, dtype=np.float32)

            filtered_q = np.zeros((n_envs, 12), dtype=np.float32)
            blend_start_q = np.zeros((n_envs, 12), dtype=np.float32)
            last_rec_act = np.zeros((n_envs, 12), dtype=np.float32)
            last_walk_act = np.zeros((n_envs, 12), dtype=np.float32)
            walk_clock_t = np.zeros(n_envs, dtype=np.float32)

            min_mu, max_mu, max_err = 180.0, 0.0, 0.0
            stand_pwr_vals, walk_vx_vals = [], []
            n_steps = int(round(video_secs / dt)) if is_video else 360  # 7.2 s eval

            for step in range(n_steps):
                ang_b = robot.data.root_ang_vel_b.cpu().numpy().astype(np.float32)
                g_b_t = robot.data.projected_gravity_b
                g_b = g_b_t.cpu().numpy().astype(np.float32)
                up = -g_b[:, 2]
                tilt = np.degrees(np.arccos(np.clip(up, -1.0, 1.0)))
                z = robot.data.root_pos_w[:, 2].cpu().numpy()
                trunk_f = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_id, :], dim=-1).cpu().numpy()

                # Compute recovery targets for envs in phase 0 (exact Pi 5 deployed logic!)
                algo_ready = np.ones(n_envs, dtype=bool)
                algo_slew = np.full(n_envs, rec_max_delta, dtype=np.float32)
                if args_cli.recover_mode == "algo":
                    raw_rec_q = np.zeros((n_envs, 12), dtype=np.float32)
                    for i_e in range(n_envs):
                        rq, rdy = deployed_algos[i_e].step(g_b[i_e], ang_b[i_e], dt, current_sim_deltas=filtered_q[i_e])
                        raw_rec_q[i_e] = rq
                        algo_ready[i_e] = rdy
                        algo_slew[i_e] = deployed_algos[i_e].current_max_delta()
                else:
                    rec_obs_np = rec_hist.append_and_flatten(
                        {"base_ang_vel": ang_b, "projected_gravity": g_b, "actions": last_rec_act}
                    )
                    with torch.no_grad():
                        obs_td = {"policy": torch.from_numpy(rec_obs_np).to(raw_env.device)}
                        from tensordict import TensorDict
                        act_t = rec_policy(TensorDict({"policy": obs_td["policy"]}, batch_size=[n_envs]))
                    act_np = act_t.cpu().numpy().astype(np.float32)
                    last_rec_act = np.where((phase == 0)[:, None], act_np, 0.0)
                    raw_rec_q = act_np * rec_scale

                # 1) Check transition 0 (RECOVER) -> 1 (BLEND_NEUTRAL)
                ok_up = (tilt < 18.0) & (z > 0.135) & (trunk_f <= 1.0)
                if args_cli.recover_mode == "algo":
                    ok_up = ok_up & algo_ready
                upright_streak = np.where((phase == 0) & ok_up, upright_streak + 1, 0)
                to_blend = (phase == 0) & (upright_streak >= 10)
                if np.any(to_blend):
                    phase[to_blend] = 1
                    phase_t[to_blend] = 0.0
                    blend_start_q[to_blend] = filtered_q[to_blend]
                    rec_time[to_blend] = step * dt

                # 2) Check transition 1 (BLEND_NEUTRAL, 0.50s) -> 2 (STAND_PAUSE, 0.50s)
                to_stand = (phase == 1) & (phase_t >= 0.50)
                if np.any(to_stand):
                    phase[to_stand] = 2
                    phase_t[to_stand] = 0.0

                # 3) Check transition 2 (STAND_PAUSE, 0.50s) -> 3 (CANDC_WALK)
                to_walk = (phase == 2) & (phase_t >= 0.50)
                if np.any(to_walk):
                    phase[to_walk] = 3
                    phase_t[to_walk] = 0.0
                    walk_clock_t[to_walk] = 0.0
                    last_walk_act[to_walk] = 0.0
                    cmd_init = np.zeros((n_envs, 3), dtype=np.float32)
                    cmd_init[:, 0] = args_cli.walk_vx
                    clk_init = np.zeros((n_envs, 2), dtype=np.float32)
                    clk_init[:, 1] = 1.0
                    walk_hist.reset_envs(
                        to_walk,
                        {
                            "base_ang_vel": ang_b,
                            "projected_gravity": g_b,
                            "velocity_commands": cmd_init,
                            "gait_clock": clk_init,
                            "actions": np.zeros((n_envs, 12), dtype=np.float32),
                        },
                    )

                # Compute CandC-Rough walking targets for envs in phase 3
                cmd_np = np.zeros((n_envs, 3), dtype=np.float32)
                cmd_np[:, 0] = args_cli.walk_vx
                phi = 2.0 * math.pi * walk_freq_hz * walk_clock_t
                clk_np = np.stack([np.sin(phi), np.cos(phi)], axis=-1).astype(np.float32)
                walk_obs_np = walk_hist.append_and_flatten(
                    {
                        "base_ang_vel": ang_b,
                        "projected_gravity": g_b,
                        "velocity_commands": cmd_np,
                        "gait_clock": clk_np,
                        "actions": last_walk_act,
                    }
                )
                walk_raw = np.clip(walk_policy(walk_obs_np), -walk_clip, walk_clip)
                last_walk_act = np.where((phase == 3)[:, None], walk_raw, 0.0)
                raw_walk_q = walk_raw * walk_scale

                # Assemble per-env filtered target smoothly with exact Pi 5 anti-windup + 4-bar link diff guard!
                next_q = filtered_q.copy()
                m0 = phase == 0
                if np.any(m0):
                    for i_e in np.nonzero(m0)[0]:
                        rq_c = clamp_sim_deltas_with_link_guard(
                            raw_rec_q[i_e], rec_lows, rec_highs, rec_tk_pairs,
                            DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD, DEFAULT_RECOVERY_MAX_PIN_DIST_M,
                            rec_lr_pairs, DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
                        )
                        t_q = rec_ema * rq_c + (1.0 - rec_ema) * filtered_q[i_e]
                        slew = float(algo_slew[i_e])
                        nq = filtered_q[i_e] + np.clip(t_q - filtered_q[i_e], -slew, slew)
                        next_q[i_e] = clamp_sim_deltas_with_link_guard(
                            nq, rec_lows, rec_highs, rec_tk_pairs,
                            DEFAULT_RECOVERY_MAX_LINK_DIFF_RAD, DEFAULT_RECOVERY_MAX_PIN_DIST_M,
                            rec_lr_pairs, DEFAULT_RECOVERY_MAX_LR_SH_SUM_RAD,
                        )

                m1 = phase == 1
                if np.any(m1):
                    a = np.clip(phase_t[m1] / 0.50, 0.0, 1.0)[:, None]
                    next_q[m1] = (1.0 - a) * blend_start_q[m1]

                m2 = phase == 2
                if np.any(m2):
                    next_q[m2] = 0.0

                m3 = phase == 3
                if np.any(m3):
                    t_q = walk_ema * raw_walk_q[m3] + (1.0 - walk_ema) * filtered_q[m3]
                    next_q[m3] = filtered_q[m3] + np.clip(t_q - filtered_q[m3], -walk_max_delta, walk_max_delta)
                    walk_clock_t[m3] += dt

                filtered_q = next_q
                phase_t += dt

                env.step(torch.from_numpy(filtered_q).to(raw_env.device))

                err, mu = _loop_errors_and_mu(robot, b0_ids, b1_ids, lp0, lp1)
                min_mu = min(min_mu, float(mu.min()))
                max_mu = max(max_mu, float(mu.max()))
                max_err = max(max_err, float(err.max()))

                tau = robot.data.applied_torque[:, active_ids]
                qd = robot.data.joint_vel[:, active_ids]
                pwr_env = torch.sum(torch.abs(tau * qd), dim=-1).cpu().numpy()
                if np.any(phase == 2):
                    stand_pwr_vals.append(float(pwr_env[phase == 2].mean()))
                if np.any(phase == 3):
                    vx_env = robot.data.root_lin_vel_b[:, 0].cpu().numpy()
                    walk_vx_vals.append(float(vx_env[phase == 3].mean()))

                if writer is not None:
                    frame = raw_env.render()
                    if frame is not None:
                        img = np.ascontiguousarray(frame[:, :, :3])
                        t_s = (step + 1) * dt
                        p0 = int(phase[0])
                        p_names = ["1. RECOVERING", "2. BLEND -> NEUTRAL", "3. CALM STAND (0W)", "4. CANDC-ROUGH WALK (1.67Hz)"]
                        p_cols = [(255, 220, 90), (130, 230, 255), (140, 255, 160), (90, 255, 110)]
                        vx0 = float(robot.data.root_lin_vel_b[0, 0].item())
                        z0 = float(robot.data.root_pos_w[0, 2].item())
                        tilt0 = float(tilt[0])
                        mu0_min, mu0_max = float(mu[0].min().item()), float(mu[0].max().item())
                        err0 = float(err[0].max().item())
                        l1 = f"{label} | {mode_label} | mu={args_cli.friction:.2f} | t={t_s:4.2f}s | {p_names[p0]}"
                        l2 = f"Tilt={tilt0:4.1f}d z={z0:.3f}m vx={vx0:+.2f}m/s | LinkMu={mu0_min:4.0f}-{mu0_max:3.0f}d Err={err0:.2f}mm Pwr={pwr_env[0]:4.1f}W"
                        cv2.rectangle(img, (10, 8), (950, 68), (20, 20, 20), -1)
                        cv2.putText(img, l1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(img, l2, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, p_cols[p0], 1, cv2.LINE_AA)
                        writer.append_data(img)

            # Summary metrics
            rec_ok = (rec_time >= 0.0).mean() * 100.0
            final_up = -robot.data.projected_gravity_b[:, 2].cpu().numpy()
            final_z = robot.data.root_pos_w[:, 2].cpu().numpy()
            final_trunk = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_id, :], dim=-1).cpu().numpy()
            walk_ok = ((phase == 3) & (final_up > 0.85) & (final_z > 0.130) & (final_trunk <= 1.0)).mean() * 100.0
            med_t = float(np.median(rec_time[rec_time >= 0.0])) if np.any(rec_time >= 0.0) else float("nan")
            mean_vx = float(np.mean(walk_vx_vals)) if walk_vx_vals else float("nan")
            mean_spwr = float(np.mean(stand_pwr_vals)) if stand_pwr_vals else float("nan")
            print(
                f"{mode_label:12s} | {rec_ok:5.1f}% | {walk_ok:5.1f}% | {med_t:5.2f}s | {mean_vx:+6.2f}m | "
                f"{mean_spwr:6.2f}W | {min_mu:5.1f}..{max_mu:5.1f} | {max_err:4.2f}mm"
            )
    finally:
        if writer is not None:
            writer.close()
            print(f"\n[SUCCESS] Saved Recovery+Walk showcase video: {args_cli.video}")
        env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
