#!/usr/bin/env python3
"""Evaluate and record PrintPupper Fall-Recovery policies across all 4 fall poses.

Evaluates:
  - upside_down (仰向け)
  - left_side   (左横倒し)
  - right_side  (右横倒し)
  - prone       (伏せ・崩れ)

Reports per-pose recovery success rate, median recovery time, final height/tilt,
4-bar closed-loop error, and optionally records a sequential 4-pose showcase MP4 with HUD.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate or record PrintPupper fall-recovery policy.")
parser.add_argument("--task", type=str, default="Printpupper-Recover-Play-v0")
parser.add_argument("--checkpoint", type=str, default=None, help="Explicit model_*.pt checkpoint.")
parser.add_argument("--experiment_name", type=str, default="printpupper_recover")
parser.add_argument("--num_envs", type=int, default=64, help="Environments per fall mode during evaluation.")
parser.add_argument("--friction", type=float, default=0.80, help="Fixed foot/body friction coefficient.")
parser.add_argument("--video", type=Path, default=None, help="Output sequential 4-pose showcase MP4 path.")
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
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import printpupper_rl  # noqa: F401

LOGS_ROOT = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl"
ANCHORS_PATH = Path(__file__).resolve().parents[1] / "assets" / "closed_loop_anchors.json"
LEGS = ("fl", "fr", "bl", "br")

MODES = [
    ("upside_down", "Upside-Down", 4.5),
    ("left_side", "Left Side", 3.5),
    ("right_side", "Right Side", 3.5),
    ("prone", "Prone", 3.0),
]


def _loop_errors_and_mu(robot, b0_ids, b1_ids, lp0, lp1):
    p0 = robot.data.body_pos_w[:, b0_ids, :]
    q0 = robot.data.body_quat_w[:, b0_ids, :]
    p1 = robot.data.body_pos_w[:, b1_ids, :]
    q1 = robot.data.body_quat_w[:, b1_ids, :]
    n = p0.shape[0]
    v0_w = math_utils.quat_apply(q0, lp0.unsqueeze(0).expand(n, -1, -1))
    v1_w = math_utils.quat_apply(q1, lp1.unsqueeze(0).expand(n, -1, -1))
    w0 = p0 + v0_w
    w1 = p1 + v1_w
    err_mm = torch.linalg.norm(w0 - w1, dim=-1) * 1000.0
    n0 = torch.clamp(torch.linalg.norm(v0_w, dim=-1), min=1e-6)
    n1 = torch.clamp(torch.linalg.norm(v1_w, dim=-1), min=1e-6)
    cos_mu = torch.clamp(torch.sum(v0_w * v1_w, dim=-1) / (n0 * n1), -1.0, 1.0)
    mu_deg = torch.rad2deg(torch.acos(cos_mu))  # (N, 4) deg; ideal=90, singular=0 or 180
    return err_mm, mu_deg


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    is_video = args_cli.video is not None
    env_cfg.scene.num_envs = 1 if is_video else args_cli.num_envs
    agent_cfg.experiment_name = args_cli.experiment_name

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
        env_cfg.viewer.eye = (0.44, -0.50, 0.28)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.04)
        env_cfg.viewer.resolution = (960, 540)

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    if args_cli.checkpoint is not None:
        ckpt_path = args_cli.checkpoint
    else:
        log_root = LOGS_ROOT / agent_cfg.experiment_name
        ckpt_path = get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Evaluating checkpoint: {ckpt_path} (friction={args_cli.friction:.2f})")

    render_mode = "rgb_array" if is_video else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=vec_env.unwrapped.device)

    raw_env = vec_env.unwrapped
    robot = raw_env.scene["robot"]
    sensor = raw_env.scene.sensors["contact_forces"]
    feet_ids = [sensor.body_names.index(n) for n in sensor.body_names if n.endswith("_calf_link_1")]
    trunk_id = sensor.body_names.index("base_link")
    active_ids = [i for i, n in enumerate(robot.joint_names) if any(k in n for k in ("shoulder", "thigh", "upperknee"))]

    with ANCHORS_PATH.open("r", encoding="utf-8") as f:
        anchors = json.load(f)
    b0_ids = [robot.body_names.index(anchors[leg]["body0"]) for leg in LEGS]
    b1_ids = [robot.body_names.index(anchors[leg]["body1"]) for leg in LEGS]
    lp0 = torch.tensor([anchors[leg]["local_pos0"] for leg in LEGS], device=raw_env.device, dtype=torch.float32)
    lp1 = torch.tensor([anchors[leg]["local_pos1"] for leg in LEGS], device=raw_env.device, dtype=torch.float32)

    dt_ctrl = float(env_cfg.sim.dt * env_cfg.decimation)
    fps = int(round(1.0 / dt_ctrl))

    writer = None
    if is_video:
        args_cli.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(args_cli.video), fps=fps, codec="libx264", quality=8)

    try:
        print(
            f"\n{'Fall Mode':12s} | {'Succ':>6s} | {'MedT':>6s} | {'FinZ':>6s} | "
            f"{'Tilt':>6s} | {'MuRange(deg)':>13s} | {'MaxQd':>7s} | {'Loop':>6s} | {'Pwr/End':>11s}"
        )
        print("-" * 96)

        short_name = args_cli.task.replace("Printpupper-", "").replace("-Play-v0", "")

        for mode_key, mode_label, video_secs in MODES:
            # Switch reset_base mode dynamically
            reset_term_cfg = raw_env.event_manager.get_term_cfg("reset_base")
            reset_term_cfg.params["mode"] = mode_key

            obs, _ = vec_env.reset()
            n_envs = raw_env.num_envs
            # Keep strictly below episode_length_s (300 steps) so final state is read BEFORE auto-reset!
            n_steps = int(round(video_secs / dt_ctrl)) if is_video else 290

            sustained = torch.zeros(n_envs, dtype=torch.long, device=raw_env.device)
            first_rec_step = torch.full((n_envs,), -1, dtype=torch.long, device=raw_env.device)
            max_loop_mm = 0.0
            min_mu_deg = 180.0
            max_mu_deg = 0.0
            max_qd = 0.0
            power_sum = 0.0
            end_power_sum = 0.0
            end_steps = 0

            for step in range(n_steps):
                with torch.no_grad():
                    actions = policy(obs)
                    obs, _, _, _ = vec_env.step(actions)

                up = -robot.data.projected_gravity_b[:, 2]
                z = robot.data.root_pos_w[:, 2]
                feet_f = torch.linalg.norm(sensor.data.net_forces_w[:, feet_ids, :], dim=-1)
                n_feet = (feet_f > 1.0).sum(dim=-1)
                trunk_f = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_id, :], dim=-1)
                trunk_free = trunk_f <= 1.0

                ok = (up > 0.92) & (z > 0.135) & trunk_free & (n_feet >= 3)
                sustained = torch.where(ok, sustained + 1, torch.zeros_like(sustained))
                newly_rec = (sustained >= 10) & (first_rec_step < 0)
                first_rec_step = torch.where(newly_rec, torch.full_like(first_rec_step, step), first_rec_step)

                loop_mm, mu_deg = _loop_errors_and_mu(robot, b0_ids, b1_ids, lp0, lp1)
                max_loop_mm = max(max_loop_mm, float(loop_mm.max().item()))
                min_mu_deg = min(min_mu_deg, float(mu_deg.min().item()))
                max_mu_deg = max(max_mu_deg, float(mu_deg.max().item()))

                tau = robot.data.applied_torque[:, active_ids]
                qd = robot.data.joint_vel[:, active_ids]
                max_qd = max(max_qd, float(torch.abs(qd).max().item()))
                step_pwr = float(torch.sum(torch.abs(tau * qd), dim=-1).mean().item())
                power_sum += step_pwr
                if step >= n_steps - 50:
                    end_power_sum += step_pwr
                    end_steps += 1

                if writer is not None:
                    frame = raw_env.render()
                    if frame is not None:
                        img = np.ascontiguousarray(frame[:, :, :3])
                        t_s = (step + 1) * dt_ctrl
                        up0 = float(up[0].item())
                        tilt0 = math.degrees(math.acos(max(-1.0, min(1.0, up0))))
                        z0 = float(z[0].item())
                        nf0 = int(n_feet[0].item())
                        lerr0 = float(loop_mm[0].max().item())
                        mu0_min = float(mu_deg[0].min().item())
                        mu0_max = float(mu_deg[0].max().item())
                        rec_str = "RECOVERED" if bool(ok[0].item()) else "RECOVERING..."
                        rec_col = (100, 255, 140) if bool(ok[0].item()) else (255, 220, 90)
                        l1 = f"PrintPupper {short_name} (IMU-Only) | {mode_label} | mu={args_cli.friction:.2f} | t={t_s:4.2f}s"
                        l2 = f"Tilt={tilt0:4.1f}d z={z0:.3f}m Feet={nf0}/4 | LinkMu={mu0_min:4.0f}-{mu0_max:3.0f}d Err={lerr0:.2f}mm | {rec_str}"
                        cv2.rectangle(img, (10, 8), (950, 68), (20, 20, 20), -1)
                        cv2.putText(img, l1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(img, l2, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.54, rec_col, 1, cv2.LINE_AA)
                        writer.append_data(img)

            # Final state summary
            final_up = -robot.data.projected_gravity_b[:, 2]
            final_z = robot.data.root_pos_w[:, 2]
            final_feet_f = torch.linalg.norm(sensor.data.net_forces_w[:, feet_ids, :], dim=-1)
            final_n_feet = (final_feet_f > 1.0).sum(dim=-1)
            final_trunk_f = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_id, :], dim=-1)
            final_ok = (final_up > 0.92) & (final_z > 0.135) & (final_trunk_f <= 1.0) & (final_n_feet >= 3)

            succ_rate = float(final_ok.float().mean().item()) * 100.0
            rec_times = first_rec_step[first_rec_step >= 0].float() * dt_ctrl
            med_t = float(rec_times.median().item()) if len(rec_times) > 0 else float("nan")
            mean_z = float(final_z.mean().item())
            mean_tilt = float(torch.rad2deg(torch.acos(torch.clamp(final_up, -1.0, 1.0))).mean().item())
            mean_power = power_sum / n_steps
            end_power = end_power_sum / max(1, end_steps)

            print(
                f"{mode_label:12s} | {succ_rate:5.1f}% | {med_t:5.2f}s | {mean_z:5.3f}m | "
                f"{mean_tilt:5.1f}d | {min_mu_deg:5.1f}..{max_mu_deg:5.1f} | {max_qd:5.1f}r/s | "
                f"{max_loop_mm:4.2f}mm | {mean_power:4.1f}/{end_power:4.1f}W"
            )
    finally:
        if writer is not None:
            writer.close()
            print(f"\n[SUCCESS] Saved fall-recovery video: {args_cli.video}")
        vec_env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
