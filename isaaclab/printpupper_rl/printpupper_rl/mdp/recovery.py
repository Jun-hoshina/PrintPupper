"""Custom MDP terms (events, observations, rewards, terminations) for PrintPupper Fall Recovery."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_ANCHORS_PATH = Path(__file__).resolve().parents[3] / "assets" / "closed_loop_anchors.json"
_LEGS = ("fl", "fr", "bl", "br")


##
# Events
##


def reset_fallen_root(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    mode: str = "mixed",
    fixed_yaw: bool = False,
) -> None:
    """Reset robot root state to fallen orientations (upside-down, side-lying, prone, or upright).

    Joints stay at kinematically consistent neutral pose (0.0) so the 4-bar closed loops
    start with 0.000 mm closure error; the robot drops cleanly onto its back/side/belly.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    n = len(env_ids)
    device = env.device

    root_pos = env.scene.env_origins[env_ids].clone()
    roll = torch.zeros(n, device=device)
    pitch = torch.zeros(n, device=device)
    yaw = torch.zeros(n, device=device) if fixed_yaw else torch.empty(n, device=device).uniform_(-math.pi, math.pi)
    z = torch.full((n,), 0.10, device=device)

    if mode == "upside_down":
        roll = math.pi + torch.empty(n, device=device).uniform_(-0.25, 0.25)
        pitch = torch.empty(n, device=device).uniform_(-0.20, 0.20)
        z.fill_(0.095)
    elif mode == "left_side":
        roll = (math.pi / 2.0) + torch.empty(n, device=device).uniform_(-0.25, 0.25)
        pitch = torch.empty(n, device=device).uniform_(-0.20, 0.20)
        z.fill_(0.110)
    elif mode == "right_side":
        roll = (-math.pi / 2.0) + torch.empty(n, device=device).uniform_(-0.25, 0.25)
        pitch = torch.empty(n, device=device).uniform_(-0.20, 0.20)
        z.fill_(0.110)
    elif mode == "prone":
        roll = torch.empty(n, device=device).uniform_(-0.35, 0.35)
        pitch = torch.empty(n, device=device).uniform_(-0.35, 0.35)
        z.fill_(0.085)
    elif mode == "upright":
        roll = torch.empty(n, device=device).uniform_(-0.30, 0.30)
        pitch = torch.empty(n, device=device).uniform_(-0.30, 0.30)
        z.fill_(0.165)
    else:
        # Continuous-bridge training distribution:
        # 40% uniform roll in [-pi, +pi] (bridges 30° -> 60° -> 90° -> 120° -> 150° -> 180° smoothly!)
        # 35% upside-down (180° ± 20°), 15% prone/collapsed, 10% near-upright
        u = torch.rand(n, device=device)
        m_br = u < 0.40
        m_up = (u >= 0.40) & (u < 0.75)
        m_pr = (u >= 0.75) & (u < 0.90)
        m_ok = u >= 0.90

        if m_br.any():
            k = int(m_br.sum().item())
            r = torch.empty(k, device=device).uniform_(-math.pi, math.pi)
            roll[m_br] = r
            pitch[m_br] = torch.empty(k, device=device).uniform_(-0.30, 0.30)
            # Scale drop height smoothly: upright (~0.145m) -> side (~0.115m) -> upside-down (~0.095m)
            z[m_br] = 0.120 + 0.025 * torch.cos(r)
        if m_up.any():
            k = int(m_up.sum().item())
            roll[m_up] = math.pi + torch.empty(k, device=device).uniform_(-0.35, 0.35)
            pitch[m_up] = torch.empty(k, device=device).uniform_(-0.25, 0.25)
            z[m_up] = 0.095
        if m_pr.any():
            k = int(m_pr.sum().item())
            roll[m_pr] = torch.empty(k, device=device).uniform_(-0.45, 0.45)
            pitch[m_pr] = torch.empty(k, device=device).uniform_(-0.45, 0.45)
            z[m_pr] = 0.085
        if m_ok.any():
            k = int(m_ok.sum().item())
            roll[m_ok] = torch.empty(k, device=device).uniform_(-0.35, 0.35)
            pitch[m_ok] = torch.empty(k, device=device).uniform_(-0.35, 0.35)
            z[m_ok] = 0.165

    if not fixed_yaw:
        root_pos[:, 0] += torch.empty(n, device=device).uniform_(-0.15, 0.15)
        root_pos[:, 1] += torch.empty(n, device=device).uniform_(-0.15, 0.15)
    root_pos[:, 2] += z

    quat = math_utils.quat_from_euler_xyz(roll, pitch, yaw)
    root_pose = torch.cat([root_pos, quat], dim=-1)
    root_vel = torch.zeros((n, 6), device=device)
    root_vel[:, 3:6] = torch.empty((n, 3), device=device).uniform_(-0.25, 0.25)

    asset.write_root_pose_to_sim(root_pose, env_ids=env_ids)
    asset.write_root_velocity_to_sim(root_vel, env_ids=env_ids)


##
# Critic Observations
##


def root_height_obs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Privileged base height z [m] for the critic."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.root_pos_w[:, 2:3]


def body_contact_obs(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Privileged binary contact indicator for specified body (e.g. base_link)."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    force_mag = torch.linalg.norm(net_forces, dim=-1)
    return (force_mag > threshold).float()


##
# Rewards
##


def upright_orientation_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear uprightness in [0, 1]: 0 upside-down, 0.5 side-lying, 1.0 upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    g_z = asset.data.projected_gravity_b[:, 2]
    return torch.clamp(0.5 * (1.0 - g_z), min=0.0, max=1.0)


def upright_exp_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.40,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Smooth Gaussian peak at exact upright (up=1.0), giving strong pull from 80 deg -> 0 deg."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    return torch.exp(-torch.square((1.0 - up) / std))


def max_upright_progress_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Telescoping high-water-mark upright progress: rewards new best uprightness in the episode.

    Cannot be farmed by rocking back and forth; strongly rewards breaking out of upside-down/side stasis.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]  # [-1, +1]
    attr = "_pp_best_up"
    if not hasattr(env, attr):
        setattr(env, attr, up.clone())
        env._pp_best_up_step = -1
    best = getattr(env, attr)
    reset_mask = env.episode_length_buf <= 1
    if reset_mask.any():
        best[reset_mask] = up[reset_mask]
    delta = torch.clamp(up - best, min=0.0)
    if int(env.common_step_counter) != env._pp_best_up_step:
        best[:] = torch.maximum(best, up)
        env._pp_best_up_step = int(env.common_step_counter)
    # Zero on reset step itself
    return delta * (env.episode_length_buf > 1).float()


def upright_height_reward(
    env: ManagerBasedRLEnv,
    target_height: float = 0.160,
    min_height: float = 0.055,
    std: float = 0.035,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Height reward gated by uprightness (starts activating at ~81 deg tilt so side-lying pushes up)."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]  # -1 upside-down -> +1 upright
    up_gate = torch.clamp((up - 0.15) / 0.70, min=0.0, max=1.0)
    z = asset.data.root_pos_w[:, 2]
    linear_lift = torch.clamp((z - min_height) / (target_height - min_height), min=0.0, max=1.0)
    peak = torch.exp(-torch.square((z - target_height) / std))
    return up_gate * (0.55 * linear_lift + 0.45 * peak)


def feet_down_no_trunk_reward(
    env: ManagerBasedRLEnv,
    feet_sensor_cfg: SceneEntityCfg,
    trunk_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Fraction of 4 feet on ground, gated by uprightness (> ~81 deg) and zero trunk contact."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    up_gate = torch.clamp((up - 0.15) / 0.70, min=0.0, max=1.0)

    sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    feet_f = torch.linalg.norm(sensor.data.net_forces_w[:, feet_sensor_cfg.body_ids, :], dim=-1)
    feet_frac = (feet_f > threshold).float().mean(dim=-1)

    trunk_f = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_sensor_cfg.body_ids, :], dim=-1)
    trunk_free = (trunk_f.max(dim=-1).values <= threshold).float()
    return up_gate * trunk_free * feet_frac


def recovered_success_bonus(
    env: ManagerBasedRLEnv,
    feet_sensor_cfg: SceneEntityCfg,
    trunk_sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_upright: float = 0.92,
    min_height: float = 0.135,
    min_feet: int = 3,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Binary bonus when fully recovered: upright, full standing height, trunk clear, >=3 feet down."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    z = asset.data.root_pos_w[:, 2]

    sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    feet_f = torch.linalg.norm(sensor.data.net_forces_w[:, feet_sensor_cfg.body_ids, :], dim=-1)
    n_feet = (feet_f > threshold).sum(dim=-1)

    trunk_f = torch.linalg.norm(sensor.data.net_forces_w[:, trunk_sensor_cfg.body_ids, :], dim=-1)
    trunk_free = trunk_f.max(dim=-1).values <= threshold

    ok = (up > min_upright) & (z > min_height) & trunk_free & (n_feet >= min_feet)
    return ok.float()


def stand_pose_when_upright_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_upright: float = 0.85,
    min_height: float = 0.115,
) -> torch.Tensor:
    """Multi-scale positive bonus pulling active joints smoothly to neutral pose once upright.

    Combines a wide kernel (sigma^2=8.0, strong gradient even when rear legs are stretched)
    and a tight kernel (sigma^2=1.0, sharp final convergence to neutral standing pose).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    z = asset.data.root_pos_w[:, 2]
    up_gate = torch.clamp((up - 0.70) / 0.25, min=0.0, max=1.0)
    z_gate = torch.clamp((z - 0.105) / 0.045, min=0.0, max=1.0)
    diff_sq = torch.sum(
        torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=-1,
    )
    return up_gate * z_gate * (0.5 * torch.exp(-diff_sq / 8.0) + 0.5 * torch.exp(-diff_sq / 1.0))


def settle_when_recovered_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_upright: float = 0.90,
    min_height: float = 0.130,
) -> torch.Tensor:
    """Multi-scale positive bonus for calm zero-velocity, zero-joint-motion standing once upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    z = asset.data.root_pos_w[:, 2]
    up_gate = torch.clamp((up - 0.80) / 0.16, min=0.0, max=1.0)
    z_gate = torch.clamp((z - 0.120) / 0.035, min=0.0, max=1.0)
    ang_sq = torch.sum(torch.square(asset.data.root_ang_vel_b), dim=-1)
    lin_sq = torch.sum(torch.square(asset.data.root_lin_vel_b), dim=-1)
    qdot_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)
    motion = ang_sq + 2.0 * lin_sq + 0.05 * qdot_sq
    return up_gate * z_gate * (0.5 * torch.exp(-0.15 * motion) + 0.5 * torch.exp(-1.0 * motion))


def trunk_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Returns 1.0 whenever the trunk (base_link) is touching the ground."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    f = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    return (f.max(dim=-1).values > threshold).float()


def non_foot_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Fraction of non-foot upper-body links (shoulders/thighs) resting on the ground."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    f = torch.linalg.norm(sensor.data.net_forces_w[:, sensor_cfg.body_ids, :], dim=-1)
    return (f > threshold).float().mean(dim=-1)


def closed_loop_stretch_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    tolerance_m: float = 0.002,
) -> torch.Tensor:
    """Penalize 4-bar closed-loop anchor separation error beyond tolerance_m [m]."""
    asset: Articulation = env.scene[asset_cfg.name]
    b0_ids, b1_ids, lp0, lp1 = _get_loop_anchor_cache(env, asset)

    p0 = asset.data.body_pos_w[:, b0_ids, :]   # (N, 4, 3)
    q0 = asset.data.body_quat_w[:, b0_ids, :]  # (N, 4, 4)
    p1 = asset.data.body_pos_w[:, b1_ids, :]
    q1 = asset.data.body_quat_w[:, b1_ids, :]

    n = p0.shape[0]
    w0 = p0 + math_utils.quat_apply(q0, lp0.unsqueeze(0).expand(n, -1, -1))
    w1 = p1 + math_utils.quat_apply(q1, lp1.unsqueeze(0).expand(n, -1, -1))
    err = torch.linalg.norm(w0 - w1, dim=-1)  # (N, 4) [m]
    return torch.sum(torch.clamp(err - tolerance_m, min=0.0), dim=-1)


def _get_loop_anchor_cache(env: ManagerBasedRLEnv, asset: Articulation):
    cache_attr = "_pp_loop_anchor_cache"
    if not hasattr(env, cache_attr):
        with _ANCHORS_PATH.open("r", encoding="utf-8") as f:
            anchors = json.load(f)
        b0_ids, b1_ids, lp0_list, lp1_list = [], [], [], []
        for leg in _LEGS:
            info = anchors[leg]
            b0_ids.append(asset.body_names.index(info["body0"]))
            b1_ids.append(asset.body_names.index(info["body1"]))
            lp0_list.append(info["local_pos0"])
            lp1_list.append(info["local_pos1"])
        setattr(
            env,
            cache_attr,
            (
                b0_ids,
                b1_ids,
                torch.tensor(lp0_list, device=env.device, dtype=torch.float32),
                torch.tensor(lp1_list, device=env.device, dtype=torch.float32),
            ),
        )
    return getattr(env, cache_attr)


def linkage_transmission_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    cos_threshold: float = 0.65,
) -> torch.Tensor:
    """Penalize acute/near-singular 4-bar transmission angles mu at the closed-loop pin.

    At neutral pose, mu_0 = 91.7 deg (|cos(mu_0)| = 0.03). Near toggle/singularity,
    mu -> 0 deg or 180 deg (|cos(mu)| -> 1.0). Penalizing |cos(mu)| > cos_threshold
    (e.g., 0.65 => safe band 49.5..130.5 deg) enforces comfortable mechanical leverage
    and prevents sharp acute linkage angles across all 4 legs.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    b0_ids, b1_ids, lp0, lp1 = _get_loop_anchor_cache(env, asset)

    q0 = asset.data.body_quat_w[:, b0_ids, :]
    q1 = asset.data.body_quat_w[:, b1_ids, :]
    n = q0.shape[0]

    # World-frame link vectors from each pivot to the closed-loop pin
    v0_w = math_utils.quat_apply(q0, lp0.unsqueeze(0).expand(n, -1, -1))
    v1_w = math_utils.quat_apply(q1, lp1.unsqueeze(0).expand(n, -1, -1))
    n0 = torch.clamp(torch.linalg.norm(v0_w, dim=-1), min=1e-6)
    n1 = torch.clamp(torch.linalg.norm(v1_w, dim=-1), min=1e-6)
    abs_cos = torch.abs(torch.sum(v0_w * v1_w, dim=-1) / (n0 * n1))  # (N, 4)

    excess = torch.clamp(abs_cos - cos_threshold, min=0.0)
    return torch.sum(excess + 2.0 * torch.square(excess), dim=-1)


def passive_joint_angle_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_angle_rad: float = 1.45,
) -> torch.Tensor:
    """Penalize excessive folding of passive 4-bar joints (calf & lowerknee) beyond max_angle_rad."""
    asset: Articulation = env.scene[asset_cfg.name]
    q = torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids])
    excess = torch.clamp(q - max_angle_rad, min=0.0)
    return torch.sum(torch.square(excess), dim=-1)


def upright_yaw_rate_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_upright: float = 0.75,
) -> torch.Tensor:
    """Suppress residual yaw spinning once the robot has rolled upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    up = -asset.data.projected_gravity_b[:, 2]
    gate = torch.clamp((up - min_upright) / (0.95 - min_upright), min=0.0, max=1.0)
    return gate * torch.square(asset.data.root_ang_vel_b[:, 2])


def canonical_recovery_keyframe_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Soft 3-phase canonical self-righting keyframe prior (inspired by quadruped recovery literature).

    All keyframe targets lie strictly on the singularity-free 4-bar diagonal (mu ~ 92..120 deg):
      - Phase 1 (upside-down, up < -0.25): roll downhill toward sign(g_y) by pushing the uphill
        side along safe diagonal (q_th=+1.40, q_uk=+1.60, sh_out=+0.50) while tucking pivot side.
      - Phase 2 (side-lying, -0.25 <= up < 0.65): retract bottom-side kickstand cleanly
        (q_th=+1.25, q_uk=+1.45, sh_in=-0.40) and bring top-side legs near neutral to roll upright.
      - Phase 3 (prone/upright, up >= 0.65): symmetric neutral standing pose [0, 0, 0].
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cache_attr = "_pp_rec_keyframe_idx"
    if not hasattr(env, cache_attr):
        jnames = [asset.joint_names[i] for i in asset_cfg.joint_ids]
        idx_map = {n: k for k, n in enumerate(jnames)}
        setattr(env, cache_attr, idx_map)
    idx = getattr(env, cache_attr)

    g_b = asset.data.projected_gravity_b
    up = -g_b[:, 2]   # -1 upside-down -> +1 upright
    gy = g_b[:, 1]    # >0 means left side down; <=0 means right side down
    left_down = (gy > 0.0).unsqueeze(-1)  # (N, 1)

    q = asset.data.joint_pos[:, asset_cfg.joint_ids]  # (N, 12)
    n = q.shape[0]
    dev = env.device

    # Build Phase 1 (upside-down) target for right-side-down (gy <= 0, push LEFT to roll right)
    # and mirrored for left-side-down (gy > 0, push RIGHT to roll left)
    p1_rdown = torch.zeros((1, 12), device=dev)
    p1_rdown[0, idx["fl_shoulder_joint"]] = +0.55
    p1_rdown[0, idx["bl_shoulder_joint"]] = -0.55
    p1_rdown[0, idx["fl_thigh_joint"]] = +1.35
    p1_rdown[0, idx["bl_thigh_joint"]] = +1.35
    p1_rdown[0, idx["fl_upperknee_joint"]] = +1.55
    p1_rdown[0, idx["bl_upperknee_joint"]] = +1.55
    p1_rdown[0, idx["fr_shoulder_joint"]] = -0.35
    p1_rdown[0, idx["br_shoulder_joint"]] = +0.35

    p1_ldown = torch.zeros((1, 12), device=dev)
    p1_ldown[0, idx["fr_shoulder_joint"]] = +0.55
    p1_ldown[0, idx["br_shoulder_joint"]] = -0.55
    p1_ldown[0, idx["fr_thigh_joint"]] = +1.35
    p1_ldown[0, idx["br_thigh_joint"]] = +1.35
    p1_ldown[0, idx["fr_upperknee_joint"]] = +1.55
    p1_ldown[0, idx["br_upperknee_joint"]] = +1.55
    p1_ldown[0, idx["fl_shoulder_joint"]] = -0.35
    p1_ldown[0, idx["bl_shoulder_joint"]] = +0.35

    t_p1 = torch.where(left_down, p1_ldown.expand(n, -1), p1_rdown.expand(n, -1))

    # Build Phase 2 (side-lying) target: fold bottom-side kickstand neatly along safe diagonal
    p2_rdown = torch.zeros((1, 12), device=dev)
    p2_rdown[0, idx["fr_shoulder_joint"]] = -0.45
    p2_rdown[0, idx["br_shoulder_joint"]] = +0.45
    p2_rdown[0, idx["fr_thigh_joint"]] = +1.25
    p2_rdown[0, idx["br_thigh_joint"]] = +1.25
    p2_rdown[0, idx["fr_upperknee_joint"]] = +1.45
    p2_rdown[0, idx["br_upperknee_joint"]] = +1.45
    p2_rdown[0, idx["fl_shoulder_joint"]] = -0.30
    p2_rdown[0, idx["bl_shoulder_joint"]] = +0.30

    p2_ldown = torch.zeros((1, 12), device=dev)
    p2_ldown[0, idx["fl_shoulder_joint"]] = -0.45
    p2_ldown[0, idx["bl_shoulder_joint"]] = +0.45
    p2_ldown[0, idx["fl_thigh_joint"]] = +1.25
    p2_ldown[0, idx["bl_thigh_joint"]] = +1.25
    p2_ldown[0, idx["fl_upperknee_joint"]] = +1.45
    p2_ldown[0, idx["bl_upperknee_joint"]] = +1.45
    p2_ldown[0, idx["fr_shoulder_joint"]] = -0.30
    p2_ldown[0, idx["br_shoulder_joint"]] = +0.30

    t_p2 = torch.where(left_down, p2_ldown.expand(n, -1), p2_rdown.expand(n, -1))
    t_p3 = torch.zeros((n, 12), device=dev)

    # Smooth blend weights across phases
    w1 = torch.clamp((-0.25 - up) / 0.35, min=0.0, max=1.0).unsqueeze(-1)
    w3 = torch.clamp((up - 0.55) / 0.30, min=0.0, max=1.0).unsqueeze(-1)
    w2 = torch.clamp(1.0 - w1 - w3, min=0.0, max=1.0)
    q_ref = w1 * t_p1 + w2 * t_p2 + w3 * t_p3

    err_sq = torch.sum(torch.square(q - q_ref), dim=-1)
    return torch.exp(-err_sq / 6.0)


def upside_down_roll_rate_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward generating decisive roll angular velocity |wx| when lying upside-down (tilt > 127 deg)."""
    asset: Articulation = env.scene[asset_cfg.name]
    gz = asset.data.projected_gravity_b[:, 2]  # +1.0 = flat upside-down
    gate = torch.clamp((gz - 0.60) / 0.25, min=0.0, max=1.0)
    wx_abs = torch.clamp(torch.abs(asset.data.root_ang_vel_b[:, 0]), max=3.0) / 3.0
    return gate * wx_abs


def randomize_rigid_body_inertia(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    inertia_scale_range: tuple[float, float] = (0.8, 1.6),
) -> None:
    """Randomize rigid-body inertia tensors via congruence scaling D^(1/2) I D^(1/2) (strictly positive-definite)."""
    asset: Articulation = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu", dtype=torch.int32)
    else:
        env_ids = env_ids.to(device="cpu", dtype=torch.int32)

    inertias = asset.root_physx_view.get_inertias().clone()  # (N, B, 9) on CPU
    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.long)
    else:
        body_ids = torch.as_tensor(asset_cfg.body_ids, dtype=torch.long)

    lo, hi = float(inertia_scale_range[0]), float(inertia_scale_range[1])
    scales = torch.empty((len(env_ids), len(body_ids), 3), dtype=inertias.dtype).uniform_(lo, hi)
    sqrt_s = torch.sqrt(scales)
    # Build 3x3 congruence multiplier sqrt(s_i * s_j) -> preserves symmetry & positive-definiteness!
    mult = (sqrt_s.unsqueeze(-1) * sqrt_s.unsqueeze(-2)).reshape(len(env_ids), len(body_ids), 9)
    inertias[env_ids.long()[:, None], body_ids[None, :], :] *= mult
    asset.root_physx_view.set_inertias(inertias, env_ids)


def upside_down_diagonal_cancel_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize BOTH diagonal cancellation AND symmetric bilateral outward training-wheels when upside-down.

    At th=+1.55, uk=+1.80, dorsal protrusion peaks at sh_out=+0.50..+0.75 (+32mm above back), whereas
    symmetric (+0.75, +0.75) acts as bilateral training wheels that trap the robot flat on its back.
    Penalizing both same-side mismatch AND bilateral outward opening forces an asymmetric 1-side push
    (push side sh_out=+0.60..+0.75, opposite side sh_out=-0.30..0.00)!
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cache_attr = "_pp_rec_sh_idx"
    if not hasattr(env, cache_attr):
        jnames = [asset.joint_names[i] for i in asset_cfg.joint_ids]
        idx_map = {n: k for k, n in enumerate(jnames)}
        setattr(env, cache_attr, idx_map)
    idx = getattr(env, cache_attr)

    gz = asset.data.projected_gravity_b[:, 2]
    gate = torch.clamp((gz - 0.60) / 0.25, min=0.0, max=1.0)
    q = asset.data.joint_pos[:, asset_cfg.joint_ids]

    # Outward-positive shoulder angles (FL/FR + = outward, BL/BR - = outward)
    fl_out = q[:, idx["fl_shoulder_joint"]]
    fr_out = q[:, idx["fr_shoulder_joint"]]
    bl_out = -q[:, idx["bl_shoulder_joint"]]
    br_out = -q[:, idx["br_shoulder_joint"]]

    same_side_mismatch = torch.square(fl_out - bl_out) + torch.square(fr_out - br_out)
    left_out = 0.5 * (fl_out + bl_out)
    right_out = 0.5 * (fr_out + br_out)
    # Penalize both left and right sides opening outward simultaneously (> +0.15 rad) -> breaks training-wheel stall!
    bilateral_wheels = torch.square(torch.clamp(torch.minimum(left_out, right_out) - 0.15, min=0.0))
    return gate * (same_side_mismatch + 2.5 * bilateral_wheels)


def lr_leg_clearance_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    min_dist_m: float = 0.060,
) -> torch.Tensor:
    """Penalize 3D proximity between left & right knees/calves (BL-BR and FL-FR) below `min_dist_m`.

    Prevents dorsal cross-collision above the robot's back when both legs fold to high thigh angles
    and swing outward (enabled_self_collisions=False would otherwise allow knees to pass through).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cache_attr = "_pp_lr_calf_ids"
    if not hasattr(env, cache_attr):
        bnames = asset.body_names
        pairs = []
        for l_leg, r_leg in (("fl", "fr"), ("bl", "br")):
            l_name, r_name = f"{l_leg}_calf_link_1", f"{r_leg}_calf_link_1"
            if l_name in bnames and r_name in bnames:
                pairs.append((bnames.index(l_name), bnames.index(r_name)))
        setattr(env, cache_attr, pairs)
    pairs = getattr(env, cache_attr)
    pos_w = asset.data.body_pos_w
    pen = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    for l_id, r_id in pairs:
        dist = torch.linalg.norm(pos_w[:, l_id, :] - pos_w[:, r_id, :], dim=-1)
        viol = torch.clamp(min_dist_m - dist, min=0.0) / max(1e-4, min_dist_m)
        pen = pen + viol * viol
    return pen


##
# Terminations
##


def physics_blowup(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_height: float = 1.5,
) -> torch.Tensor:
    """Terminate only if physics diverges (NaN/Inf or unrealistic launch > 1.5m)."""
    asset: Articulation = env.scene[asset_cfg.name]
    pos = asset.data.root_pos_w
    non_finite = ~torch.isfinite(pos).all(dim=-1)
    too_high = pos[:, 2] > max_height
    return non_finite | too_high
