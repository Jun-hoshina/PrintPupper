#!/usr/bin/env python3
"""Export a trained PrintPupper RSL-RL 5.0 actor to:
  1. Pure NumPy (.npz) with embedded observation normalization (zero deps on Pi 5 Python 3.13)
  2. ONNX (.onnx) with embedded observation normalization
  3. deploy_config.json (exact joint ordering, obs term specs, history length, action scale)

Automatically verifies numerical equivalence (< 1e-5 max abs error) and CPU inference latency.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Export PrintPupper RSL-RL policy for Pi 5 deployment.")
parser.add_argument("--task", type=str, required=True, help="Registered Play/Train task ID.")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to model_*.pt checkpoint.")
parser.add_argument("--name", type=str, default="printpupper_stage3_sim2real", help="Output base filename.")
parser.add_argument(
    "--config-name",
    type=str,
    default="deploy_config.json",
    help="Output JSON config filename (use a separate name for recovery policies so walking deploy_config.json is untouched).",
)
parser.add_argument(
    "--out-dir",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "src" / "rl" / "policies",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import importlib.metadata
import numpy as np
import torch
import torch.nn as nn
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import printpupper_rl  # noqa: F401

_SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from rl.policy_numpy import NumpyMLPPolicy


class ExportableActor(nn.Module):
    """Wraps obs_normalizer + deterministic MLP for clean ONNX export."""

    def __init__(self, actor_model: nn.Module) -> None:
        super().__init__()
        self.obs_normalizer = actor_model.obs_normalizer
        self.mlp = actor_model.mlp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(obs))


def main() -> None:
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    agent_cfg.device = args_cli.device

    env = gym.make(args_cli.task, cfg=env_cfg)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)

    raw_env = vec_env.unwrapped
    actor_model = runner.alg.actor.eval().cpu()

    # Extract exact observation term specs & active joint order from live env managers
    obs_mgr = raw_env.observation_manager
    policy_terms = obs_mgr.active_terms["policy"]
    policy_dims = obs_mgr.group_obs_term_dim["policy"]
    history_length = int(env_cfg.observations.policy.history_length or 1)
    term_specs = []
    for tname, tdim in zip(policy_terms, policy_dims):
        flat_dim = int(np.prod(tdim))
        per_step_dim = flat_dim // history_length if history_length > 1 else flat_dim
        term_specs.append({"name": tname, "dim": per_step_dim})

    act_term = raw_env.action_manager.get_term("joint_pos")
    active_joint_names = list(act_term._joint_names)
    action_scale = float(env_cfg.actions.joint_pos.scale)
    control_dt = float(env_cfg.sim.dt * env_cfg.decimation)

    # 1. Save pure NumPy .npz weights
    args_cli.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args_cli.out_dir / f"{args_cli.name}.npz"
    onnx_path = args_cli.out_dir / f"{args_cli.name}.onnx"
    cfg_path = args_cli.out_dir / args_cli.config_name

    npz_dict: dict[str, np.ndarray] = {
        "activation": np.array(agent_cfg.actor.activation),
    }
    if actor_model.obs_normalization:
        norm = actor_model.obs_normalizer
        npz_dict["use_obs_norm"] = np.array(1, dtype=np.int32)
        npz_dict["obs_mean"] = norm._mean.detach().cpu().numpy().reshape(-1).astype(np.float32)
        npz_dict["obs_std"] = norm._std.detach().cpu().numpy().reshape(-1).astype(np.float32)
        npz_dict["obs_eps"] = np.array(float(getattr(norm, "eps", 1e-2)), dtype=np.float32)
    else:
        npz_dict["use_obs_norm"] = np.array(0, dtype=np.int32)

    linear_layers = [m for m in actor_model.mlp.modules() if isinstance(m, nn.Linear)]
    npz_dict["num_layers"] = np.array(len(linear_layers), dtype=np.int32)
    for i, layer in enumerate(linear_layers):
        npz_dict[f"w_{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        npz_dict[f"b_{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)

    np.savez(npz_path, **npz_dict)

    # 2. Save deploy config JSON
    has_vel_cmd = hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "base_velocity")
    gait_clock_hz = 0.0
    if hasattr(env_cfg.observations.policy, "gait_clock") and env_cfg.observations.policy.gait_clock is not None:
        gait_clock_hz = float(env_cfg.observations.policy.gait_clock.params.get("freq_hz", 1.6))

    deploy_cfg = {
        "task": args_cli.task,
        "checkpoint": str(Path(args_cli.checkpoint).resolve()),
        "control_dt": control_dt,
        "control_hz": round(1.0 / control_dt, 2),
        "history_length": history_length,
        "history_layout": "term_major_oldest_to_newest",
        "obs_dim": int(actor_model.obs_dim),
        "action_dim": len(active_joint_names),
        "action_scale": action_scale,
        "action_clip": float(agent_cfg.clip_actions) if agent_cfg.clip_actions is not None else 0.0,
        "action_ema_alpha": float(getattr(env_cfg.actions.joint_pos, "ema_alpha", 1.0)),
        "action_max_delta_per_step": float(getattr(env_cfg.actions.joint_pos, "max_delta_per_step", 0.0)),
        "gait_clock_hz": gait_clock_hz,
        "active_joint_names": active_joint_names,
        "policy_obs_terms": term_specs,
    }
    if has_vel_cmd:
        cmd_ranges = env_cfg.commands.base_velocity.ranges
        deploy_cfg["command_limits"] = {
            "vx": list(cmd_ranges.lin_vel_x),
            "vy": list(cmd_ranges.lin_vel_y),
            "wz": list(cmd_ranges.ang_vel_z),
        }
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(deploy_cfg, f, indent=2)

    # 3. Export ONNX
    export_mod = ExportableActor(actor_model).eval()
    dummy_obs = torch.zeros((1, actor_model.obs_dim), dtype=torch.float32)
    torch.onnx.export(
        export_mod,
        dummy_obs,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )

    # 4. Verify PyTorch vs pure NumPy equivalence and latency
    np_policy = NumpyMLPPolicy(npz_path, cfg_path)
    rng = np.random.default_rng(0)
    test_x = rng.standard_normal((100, actor_model.obs_dim)).astype(np.float32)
    with torch.inference_mode():
        pt_out = export_mod(torch.from_numpy(test_x)).numpy()
    np_out = np_policy(test_x)
    max_err = float(np.max(np.abs(pt_out - np_out)))

    single = test_x[0]
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = np_policy(single)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0

    print("=" * 80)
    print(f"[EXPORT] NumPy weights : {npz_path}")
    print(f"[EXPORT] ONNX model    : {onnx_path}")
    print(f"[EXPORT] Deploy config : {cfg_path}")
    print(f"[VERIFY] PyTorch vs NumPy max abs error (100 samples): {max_err:.3e}")
    print(f"[VERIFY] Pure NumPy CPU single-step latency          : {avg_ms:.4f} ms")
    print("=" * 80)
    assert max_err < 1e-5, f"Export numerical mismatch too large: {max_err}"

    vec_env.close()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
