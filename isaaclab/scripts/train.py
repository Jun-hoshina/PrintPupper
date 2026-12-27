#!/usr/bin/env python3
"""Train PrintPupper Sim2Real policies using Isaac Lab + RSL-RL 5.0."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# Avoid shared /tmp/isaaclab permission collisions on multi-user workstations
_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train PrintPupper RL policy with RSL-RL.")
parser.add_argument("--task", type=str, required=True, help="Registered Gym task ID.")
parser.add_argument("--num_envs", type=int, default=None, help="Override number of environments.")
parser.add_argument("--max_iterations", type=int, default=None, help="Override PPO iterations.")
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
parser.add_argument("--experiment_name", type=str, default=None, help="Override experiment folder name.")
parser.add_argument("--run_name", type=str, default="", help="Optional suffix appended to run directory.")
parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path to resume from.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import importlib.metadata
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import printpupper_rl  # noqa: F401  # registers Printpupper-Stage* tasks

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

LOGS_ROOT = Path(__file__).resolve().parents[1] / "logs" / "rsl_rl"


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg) -> None:
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.experiment_name is not None:
        agent_cfg.experiment_name = args_cli.experiment_name
    if args_cli.run_name:
        agent_cfg.run_name = args_cli.run_name

    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    agent_cfg.seed = args_cli.seed
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg.device = env_cfg.sim.device

    log_root = LOGS_ROOT / agent_cfg.experiment_name
    log_root.mkdir(parents=True, exist_ok=True)
    run_dir_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if agent_cfg.run_name:
        run_dir_name += f"_{agent_cfg.run_name}"
    log_dir = log_root / run_dir_name
    env_cfg.log_dir = str(log_dir)

    print(f"[INFO] Training task: {args_cli.task}")
    print(f"[INFO] Logging to:    {log_dir}")

    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    if args_cli.checkpoint is not None:
        print(f"[INFO] Loading checkpoint: {args_cli.checkpoint}")
        runner.load(args_cli.checkpoint)
    elif args_cli.resume:
        resume_path = get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Resuming from: {resume_path}")
        runner.load(resume_path)

    params_dir = log_dir / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    dump_yaml(str(params_dir / "env.yaml"), env_cfg)
    dump_yaml(str(params_dir / "agent.yaml"), agent_cfg)

    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
