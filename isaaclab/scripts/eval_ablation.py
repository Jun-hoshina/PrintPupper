#!/usr/bin/env python3
"""Quantitative ablation & low-friction benchmark across Stage 0-3 policies.

Evaluates each checkpoint on identical friction regimes (mu = 0.25, 0.45, 0.80, 1.10)
and reports survival rate, velocity tracking RMSE, foot slip velocity, and action smoothness.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Benchmark PrintPupper stages across friction levels.")
parser.add_argument(
    "--spec",
    type=str,
    action="append",
    required=True,
    help="Evaluation spec 'label:task_id:checkpoint_path' (repeatable).",
)
parser.add_argument("--frictions", type=float, nargs="+", default=[0.25, 0.45, 0.80, 1.10])
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--eval_steps", type=int, default=400, help="Steps per test (400 @ 50Hz = 8s).")
parser.add_argument(
    "--output",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "logs" / "ablation_results.json",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import importlib.metadata
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import printpupper_rl  # noqa: F401


def evaluate_one(task_id: str, ckpt_path: str, frictions: list[float], num_envs: int, eval_steps: int) -> list[dict]:
    env_cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))

    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = args_cli.device
    agent_cfg.device = args_cli.device
    # Disable random push/noise during controlled friction benchmark for clean comparison
    env_cfg.observations.policy.enable_corruption = False
    if hasattr(env_cfg.events, "push_robot"):
        env_cfg.events.push_robot = None

    env = gym.make(task_id, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=vec_env.unwrapped.device)

    raw_env = vec_env.unwrapped
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene.sensors["contact_forces"]
    calf_ids, _ = robot.find_bodies(".*_calf_link_1")
    calf_sensor_ids, _ = contact_sensor.find_bodies(".*_calf_link_1")

    results = []
    for mu in frictions:
        # Override robot physics material to exact test friction (terrain friction is 1.0, combine=multiply)
        mats = robot.root_physx_view.get_material_properties()
        mats[:, :, 0] = mu
        mats[:, :, 1] = mu * 0.85
        mats[:, :, 2] = 0.0
        env_ids = torch.arange(num_envs, device="cpu")
        robot.root_physx_view.set_material_properties(mats, env_ids)

        obs, _ = vec_env.reset()
        ever_fell = torch.zeros(num_envs, dtype=torch.bool, device=raw_env.device)
        lin_err_sq = 0.0
        yaw_err_sq = 0.0
        slip_accum = 0.0
        act_diff_sq = 0.0
        prev_act = None
        valid_steps = 0

        for s in range(eval_steps):
            with torch.no_grad():
                actions = policy(obs)
                obs, _, dones, extras = vec_env.step(actions)

            time_outs = extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool)).bool()
            fell = dones.bool() & (~time_outs)
            ever_fell |= fell

            if s >= 25:  # skip initial 0.5 s transient
                alive = ~ever_fell
                if alive.any():
                    cmd = raw_env.command_manager.get_command("base_velocity")[alive]
                    vel_xy = robot.data.root_lin_vel_b[alive, :2]
                    ang_z = robot.data.root_ang_vel_b[alive, 2]
                    lin_err_sq += float(((cmd[:, :2] - vel_xy) ** 2).mean().item())
                    yaw_err_sq += float(((cmd[:, 2] - ang_z) ** 2).mean().item())

                    forces = contact_sensor.data.net_forces_w[alive][:, calf_sensor_ids, :]
                    in_contact = (torch.linalg.norm(forces, dim=-1) > 1.0).float()
                    foot_vxy = torch.linalg.norm(robot.data.body_lin_vel_w[alive][:, calf_ids, :2], dim=-1)
                    slip_accum += float((foot_vxy * in_contact).mean().item())

                    if prev_act is not None:
                        act_diff_sq += float(((actions[alive] - prev_act[alive]) ** 2).mean().item())
                    valid_steps += 1
            prev_act = actions.clone()

        denom = max(1, valid_steps)
        results.append(
            {
                "friction": mu,
                "survival_pct": float((~ever_fell).float().mean().item() * 100.0),
                "lin_vel_rmse": (lin_err_sq / denom) ** 0.5,
                "yaw_vel_rmse": (yaw_err_sq / denom) ** 0.5,
                "mean_foot_slip_m_s": slip_accum / denom,
                "action_delta_rms": (act_diff_sq / denom) ** 0.5,
            }
        )

    vec_env.close()
    return results


def main() -> None:
    all_rows = []
    print("=" * 105)
    print(f"{'Stage':22s} | {'mu':>4s} | {'Surv%':>6s} | {'LinRMSE':>8s} | {'YawRMSE':>8s} | {'Slip(m/s)':>9s} | {'dActRMS':>8s}")
    print("-" * 105)
    for spec in args_cli.spec:
        label, task_id, ckpt = spec.split(":", 2)
        rows = evaluate_one(task_id, ckpt, args_cli.frictions, args_cli.num_envs, args_cli.eval_steps)
        for r in rows:
            row = {"stage": label, "task": task_id, "checkpoint": ckpt, **r}
            all_rows.append(row)
            print(
                f"{label:22s} | {r['friction']:4.2f} | {r['survival_pct']:6.1f} | "
                f"{r['lin_vel_rmse']:8.4f} | {r['yaw_vel_rmse']:8.4f} | "
                f"{r['mean_foot_slip_m_s']:9.4f} | {r['action_delta_rms']:8.4f}"
            )
    print("=" * 105)

    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    with args_cli.output.open("w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"[INFO] Saved ablation results to {args_cli.output}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
