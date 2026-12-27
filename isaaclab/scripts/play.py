#!/usr/bin/env python3
"""Visualize or record trained PrintPupper Sim2Real policies in Isaac Lab.

Supports headless MP4 recording (--headless --enable_cameras --video) with a close-up
robot-tracking camera and HUD overlay showing friction, command velocity, and actual velocity.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play or record trained PrintPupper policy.")
parser.add_argument("--task", type=str, required=True, help="Registered Play task ID.")
parser.add_argument("--num_envs", type=int, default=4, help="Number of visual environments.")
parser.add_argument("--checkpoint", type=str, default=None, help="Explicit model_*.pt checkpoint.")
parser.add_argument("--experiment_name", type=str, default=None, help="Experiment directory name.")
parser.add_argument("--friction", type=float, default=None, help="Optional fixed foot friction (e.g. 0.25, 0.80).")
parser.add_argument("--video", type=Path, default=None, help="Output MP4 path (requires --enable_cameras).")
parser.add_argument("--video_length", type=int, default=350, help="Frames to record (350 @ 50Hz = 7.0s).")
parser.add_argument("--cmd_vx", type=float, default=None, help="Fixed forward velocity command [m/s].")
parser.add_argument("--cmd_vy", type=float, default=0.0, help="Fixed lateral velocity command [m/s].")
parser.add_argument("--cmd_wz", type=float, default=0.0, help="Fixed yaw rate command [rad/s].")
parser.add_argument(
    "--demo_profile",
    action="store_true",
    help="Run scripted 7s demo: 0-4s forward (vx=0.25) -> 4-7s forward+turn (vx=0.15, wz=0.60).",
)
parser.add_argument("--steps", type=int, default=0, help="Stop after N steps (0 = infinite unless --video).")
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

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import printpupper_rl  # noqa: F401

LOGS_ROOT = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl"


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.friction is not None and getattr(env_cfg.events, "physics_material", None) is not None:
        env_cfg.events.physics_material.params["static_friction_range"] = (args_cli.friction, args_cli.friction)
        env_cfg.events.physics_material.params["dynamic_friction_range"] = (
            args_cli.friction * 0.85,
            args_cli.friction * 0.85,
        )

    # Close-up tracking camera sized for PrintPupper (~30cm long, 16cm tall)
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = (0.42, -0.52, 0.26)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.02)
    env_cfg.viewer.resolution = (960, 540)

    # Avoid random yaw on reset when recording so robot starts neatly framed
    if args_cli.video is not None and hasattr(env_cfg.events, "reset_base"):
        env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}

    # Ensure scripted / fixed velocity commands are never overwritten by random standing-env flag
    if args_cli.demo_profile or args_cli.cmd_vx is not None:
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    if args_cli.checkpoint is not None:
        ckpt_path = args_cli.checkpoint
    else:
        log_root = LOGS_ROOT / agent_cfg.experiment_name
        ckpt_path = get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint)
    print(f"[INFO] Loading checkpoint: {ckpt_path}")

    render_mode = "rgb_array" if args_cli.video is not None else None
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=vec_env.unwrapped.device)

    raw_env = vec_env.unwrapped
    robot = raw_env.scene["robot"]
    cmd_term = raw_env.command_manager.get_term("base_velocity")

    writer = None
    if args_cli.video is not None:
        args_cli.video.parent.mkdir(parents=True, exist_ok=True)
        fps = int(round(1.0 / (env_cfg.sim.dt * env_cfg.decimation)))
        writer = imageio.get_writer(str(args_cli.video), fps=fps, codec="libx264", quality=8)
        print(f"[INFO] Recording {args_cli.video_length} frames ({args_cli.video_length/fps:.1f}s @ {fps}Hz) to {args_cli.video}")

    max_steps = args_cli.video_length if args_cli.video is not None else args_cli.steps
    obs = vec_env.get_observations()
    step = 0

    try:
        while simulation_app.is_running():
            # Apply fixed or scripted demo velocity commands if requested
            if args_cli.demo_profile:
                t_s = step * (env_cfg.sim.dt * env_cfg.decimation)
                if t_s < 4.0:
                    vx, vy, wz = 0.25, 0.0, 0.0
                else:
                    vx, vy, wz = 0.15, 0.0, 0.60
                cmd_term.vel_command_b[:, 0] = vx
                cmd_term.vel_command_b[:, 1] = vy
                cmd_term.vel_command_b[:, 2] = wz
            elif args_cli.cmd_vx is not None:
                cmd_term.vel_command_b[:, 0] = args_cli.cmd_vx
                cmd_term.vel_command_b[:, 1] = args_cli.cmd_vy
                cmd_term.vel_command_b[:, 2] = args_cli.cmd_wz

            with torch.no_grad():
                actions = policy(obs)
                obs, _, _, _ = vec_env.step(actions)

            if writer is not None:
                frame = raw_env.render()
                if frame is not None:
                    img = np.ascontiguousarray(frame[:, :, :3])
                    t_s = step * (env_cfg.sim.dt * env_cfg.decimation)
                    cmd0 = cmd_term.vel_command_b[0].detach().cpu().numpy()
                    vel0 = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                    ang0 = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
                    z0 = float(robot.data.root_pos_w[0, 2].item())
                    mu_str = f"mu={args_cli.friction:.2f}" if args_cli.friction is not None else "mu=DR"
                    short_task = args_cli.task.replace("Printpupper-", "").replace("-Play-v0", "")
                    line1 = f"PrintPupper {short_task} (IMU-Only) | {mu_str} | t={t_s:4.2f}s | z={z0:.3f}m"
                    line2 = f"Cmd: vx={cmd0[0]:+.2f} vy={cmd0[1]:+.2f} wz={cmd0[2]:+.2f} | Actual: vx={vel0[0]:+.2f} vy={vel0[1]:+.2f} wz={ang0[2]:+.2f}"
                    cv2.rectangle(img, (10, 8), (950, 68), (20, 20, 20), -1)
                    cv2.putText(img, line1, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(img, line2, (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (120, 255, 160), 1, cv2.LINE_AA)
                    writer.append_data(img)

            step += 1
            if max_steps > 0 and step >= max_steps:
                break
    finally:
        if writer is not None:
            writer.close()
            print(f"[SUCCESS] Saved video: {args_cli.video}")
        vec_env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
