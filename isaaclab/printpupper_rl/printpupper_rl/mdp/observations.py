"""Custom observation terms for PrintPupper Asymmetric Actor-Critic Sim2Real."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def projected_gravity_with_bias(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bias_range: float = 0.0,
) -> torch.Tensor:
    """Projected gravity vector in body frame with per-episode constant tilt bias."""
    asset: Articulation = env.scene[asset_cfg.name]
    g_b = asset.data.projected_gravity_b
    if bias_range <= 0.0:
        return g_b

    attr_name = "_pp_imu_grav_bias"
    if not hasattr(env, attr_name):
        bias = torch.empty((env.num_envs, 3), device=env.device, dtype=g_b.dtype).uniform_(-bias_range, bias_range)
        bias[:, 2] *= 0.25
        setattr(env, attr_name, bias)
    else:
        bias = getattr(env, attr_name)
        reset_mask = env.episode_length_buf == 0
        if reset_mask.any():
            n_reset = int(reset_mask.sum().item())
            new_b = torch.empty((n_reset, 3), device=env.device, dtype=g_b.dtype).uniform_(-bias_range, bias_range)
            new_b[:, 2] *= 0.25
            bias[reset_mask] = new_b

    out = g_b + bias
    return out / torch.clamp(torch.linalg.norm(out, dim=-1, keepdim=True), min=1e-6)


def gait_phase_clock(
    env: ManagerBasedRLEnv,
    freq_hz: float = 1.6,
    command_name: str = "base_velocity",
    move_threshold: float = 0.03,
) -> torch.Tensor:
    """Deployable 2D gait phase clock [sin(2*pi*phi), cos(2*pi*phi)].

    Returns [0, 0] when velocity command is near zero so the robot stands still cleanly.
    """
    t = env.episode_length_buf.float() * float(env.step_dt)
    phase = 2.0 * math.pi * float(freq_hz) * t
    clk = torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)

    cmd = env.command_manager.get_command(command_name)
    is_moving = (
        (torch.linalg.norm(cmd[:, :2], dim=-1) > move_threshold)
        | (torch.abs(cmd[:, 2]) > move_threshold * 2.0)
    ).float().unsqueeze(-1)
    return clk * is_moving


def foot_contacts(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Privileged binary foot contact indicators (0.0 / 1.0) for the critic."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_mag = torch.linalg.norm(net_forces, dim=-1)
    return (force_mag > threshold).float()


def foot_friction_params(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Privileged static & dynamic friction coefficients of robot feet for the critic."""
    asset: Articulation = env.scene[asset_cfg.name]
    mats = asset.root_physx_view.get_material_properties().to(env.device)
    static_f = mats[:, :, 0].mean(dim=-1, keepdim=True)
    dynamic_f = mats[:, :, 1].mean(dim=-1, keepdim=True)
    return torch.cat([static_f, dynamic_f], dim=-1)
