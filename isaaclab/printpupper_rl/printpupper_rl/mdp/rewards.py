"""Custom reward terms for PrintPupper Sim2Real and low-frequency gait optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def safe_base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Terrain-relative base height L2 penalty guarded against occasional inf/nan ray misses."""
    asset: Articulation = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        hits_z = sensor.data.ray_hits_w[..., 2]
        finite = torch.isfinite(hits_z)
        safe_z = torch.where(finite, hits_z, torch.zeros_like(hits_z))
        denom = torch.clamp(finite.float().sum(dim=1), min=1.0)
        ground_z = safe_z.sum(dim=1) / denom
        adjusted_target = target_height + ground_z
    else:
        adjusted_target = target_height
    return torch.clamp(torch.square(asset.data.root_pos_w[:, 2] - adjusted_target), max=1.0)


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: float = 0.03,
    ang_vel_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint deviation from default pose when velocity command is near zero."""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    is_standing = (
        (torch.linalg.norm(cmd[:, :2], dim=-1) < lin_vel_threshold)
        & (torch.abs(cmd[:, 2]) < ang_vel_threshold)
    ).float()
    angle_diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(angle_diff), dim=-1) * is_standing


def joint_mech_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Total mechanical power sum_i |tau_i * qdot_i| [W] across specified joints.

    Directly penalizes high-frequency power consumption & RC servo heating.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    qdot = asset.data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(tau * qdot), dim=-1)


def action_smoothness_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """2nd-order action difference ||a_t - 2*a_{t-1} + a_{t-2}||^2 penalizing oscillation/chattering."""
    a_t = env.action_manager.action
    a_tm1 = env.action_manager.prev_action
    if not hasattr(env, "_pp_prev_prev_action"):
        env._pp_prev_prev_action = torch.zeros_like(a_t)
        env._pp_prev_action_cache = torch.zeros_like(a_t)
        env._pp_smooth_step = -1

    # Update rolling buffer once per env step
    step_now = int(env.common_step_counter)
    if step_now != env._pp_smooth_step:
        reset_mask = env.episode_length_buf <= 1
        env._pp_prev_prev_action = env._pp_prev_action_cache.clone()
        env._pp_prev_action_cache = a_tm1.clone()
        if reset_mask.any():
            env._pp_prev_prev_action[reset_mask] = 0.0
            env._pp_prev_action_cache[reset_mask] = 0.0
        env._pp_smooth_step = step_now

    second_diff = a_t - 2.0 * a_tm1 + env._pp_prev_prev_action
    # Zero out on very first 2 steps after reset
    valid = (env.episode_length_buf > 2).float()
    return torch.sum(torch.square(second_diff), dim=-1) * valid


def contact_switch_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Count foot contact state transitions (stance <-> swing) per step to discourage rapid tapping."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w_history has shape (num_envs, history_length, num_bodies, 3)
    hist = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    c_now = (torch.linalg.norm(hist[:, 0], dim=-1) > threshold).float()
    c_prev = (torch.linalg.norm(hist[:, 1], dim=-1) > threshold).float()
    return torch.sum(torch.abs(c_now - c_prev), dim=-1)


def trot_phase_contact_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    freq_hz: float = 1.6,
    duty_factor: float = 0.60,
    command_name: str = "base_velocity",
    threshold: float = 1.0,
) -> torch.Tensor:
    """Reward diagonal trot contact alignment with a fixed-frequency gait clock.

    Diagonal pairs:
      Pair A (fl, br): stance when phi in [0, duty_factor), swing when [duty_factor, 1.0)
      Pair B (fr, bl): shifted by 0.5 cycle
    Returns in [-1, +1] when moving, and rewards all-4-feet stance when standing still.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = sensor_cfg.body_ids
    body_names = [contact_sensor.body_names[i] for i in body_ids]

    forces = contact_sensor.data.net_forces_w[:, body_ids, :]
    in_contact = (torch.linalg.norm(forces, dim=-1) > threshold).float()  # (N, 4)

    phi = (env.episode_length_buf.float() * float(env.step_dt) * float(freq_hz)) % 1.0  # (N,)
    pair_a_stance = (phi < duty_factor).float()
    pair_b_stance = (((phi + 0.5) % 1.0) < duty_factor).float()

    desired = torch.empty_like(in_contact)
    for k, name in enumerate(body_names):
        if name.startswith("fl_") or name.startswith("br_"):
            desired[:, k] = pair_a_stance
        else:
            desired[:, k] = pair_b_stance

    cmd = env.command_manager.get_command(command_name)
    is_moving = (
        (torch.linalg.norm(cmd[:, :2], dim=-1) > 0.03) | (torch.abs(cmd[:, 2]) > 0.06)
    ).float().unsqueeze(-1)
    # Standing still -> desire all 4 feet on ground
    desired = desired * is_moving + (1.0 - is_moving) * 1.0

    # +1 when actual matches desired, -1 when mismatched
    match = 2.0 * (in_contact * desired + (1.0 - in_contact) * (1.0 - desired)) - 1.0
    return torch.mean(match, dim=-1)


def trot_swing_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    freq_hz: float = 1.6,
    duty_factor: float = 0.60,
    command_name: str = "base_velocity",
    stance_calf_z: float = 0.098,
    target_lift_m: float = 0.028,
    use_body_relative: bool = False,
    neutral_base_minus_calf_z: float = 0.061,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """Encourage clear foot lift during scheduled swing phase (prevents ground scuffing).

    When sensor_cfg (height_scanner) is provided, measures calf height relative to the local
    ground elevation (calf_z - ground_z - stance_calf_z), preventing crouch-pose exploits while
    working accurately over steps and stairs.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    body_names = [asset.body_names[i] for i in body_ids]
    calf_z = asset.data.body_pos_w[:, body_ids, 2]  # (N, 4)

    phi = (env.episode_length_buf.float() * float(env.step_dt) * float(freq_hz)) % 1.0
    pair_a_swing = (phi >= duty_factor).float()
    pair_b_swing = (((phi + 0.5) % 1.0) >= duty_factor).float()

    swing_mask = torch.empty_like(calf_z)
    for k, name in enumerate(body_names):
        if name.startswith("fl_") or name.startswith("br_"):
            swing_mask[:, k] = pair_a_swing
        else:
            swing_mask[:, k] = pair_b_swing

    cmd = env.command_manager.get_command(command_name)
    is_moving = (
        (torch.linalg.norm(cmd[:, :2], dim=-1) > 0.03) | (torch.abs(cmd[:, 2]) > 0.06)
    ).float().unsqueeze(-1)

    if sensor_cfg is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        hits_z = sensor.data.ray_hits_w[..., 2]
        finite = torch.isfinite(hits_z)
        safe_z = torch.where(finite, hits_z, torch.zeros_like(hits_z))
        denom = torch.clamp(finite.float().sum(dim=1, keepdim=True), min=1.0)
        ground_z = safe_z.sum(dim=1, keepdim=True) / denom
        rel_calf_z = calf_z - ground_z
        lift = torch.clamp(rel_calf_z - stance_calf_z, min=0.0, max=target_lift_m) / target_lift_m
    elif use_body_relative:
        base_z = asset.data.root_pos_w[:, 2:3]
        retraction = neutral_base_minus_calf_z - (base_z - calf_z)
        lift = torch.clamp(retraction, min=0.0, max=target_lift_m) / target_lift_m
    else:
        lift = torch.clamp(calf_z - stance_calf_z, min=0.0, max=target_lift_m) / target_lift_m
    return torch.mean(lift * swing_mask, dim=-1) * is_moving.squeeze(-1)
