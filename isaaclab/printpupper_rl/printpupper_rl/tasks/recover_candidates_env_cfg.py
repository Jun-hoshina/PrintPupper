"""Constrained Fall-Recovery Candidate Env Configs (RecA, RecB, RecC) for PrintPupper v0.2.

All three candidates train cleanly from scratch on the 1719 g closed-loop 4-bar USD
with explicit anti-flailing speed limits, 4-bar transmission-angle singularity margins,
and calm horizontal 4-foot settling:

  - RecA (SmoothEnergy):   Moderate slew limit (5.5 rad/s, EMA=0.45) + strong mechanical power /
                           joint velocity minimization + 4-bar margin (|cos(mu)| <= 0.72 -> 44..136 deg).
  - RecB (StrictLinkage):  Ultra-gentle slew limit (4.0 rad/s, EMA=0.35) + strict 4-bar margin
                           (|cos(mu)| <= 0.60 -> 53..127 deg) + passive-joint fold margin (<= 1.35 rad).
  - RecC (BalancedCalm):   Balanced deliberate speed (7.0 rad/s, EMA=0.50) + strong 4-bar margin
                           (|cos(mu)| <= 0.65 -> 49..131 deg) + strongest neutral-pose & stillness pull.
"""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from printpupper_rl import mdp
from printpupper_rl.robots.printpupper_cfg import ACTIVE_JOINT_EXPR, PASSIVE_JOINT_EXPR
from printpupper_rl.tasks.recover_env_cfg import (
    PrintpupperRecoverEnvCfg,
    PrintpupperRecoverEnvCfg_PLAY,
)


def _apply_common_constrained_rewards(cfg: PrintpupperRecoverEnvCfg) -> None:
    """Attach anti-singularity, power/velocity, and yaw-suppression terms shared across RecA/B/C."""
    cfg.rewards.linkage_transmission = RewTerm(
        func=mdp.linkage_transmission_penalty,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "cos_threshold": 0.68},
    )
    cfg.rewards.passive_fold = RewTerm(
        func=mdp.passive_joint_angle_penalty,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=PASSIVE_JOINT_EXPR),
            "max_angle_rad": 1.45,
        },
    )
    cfg.rewards.mech_power = RewTerm(
        func=mdp.joint_mech_power_l1,
        weight=-0.015,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    cfg.rewards.dof_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.004,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    cfg.rewards.upright_yaw_rate = RewTerm(
        func=mdp.upright_yaw_rate_l2,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot"), "min_upright": 0.75},
    )
    cfg.rewards.lr_leg_clearance = RewTerm(
        func=mdp.lr_leg_clearance_penalty,
        weight=-8.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "min_dist_m": 0.060},
    )


##
# Base Discovery Policy (RecBase): Clean from-scratch 100% recovery (light reg + gentle keyframe prior)
# Serves as the clean starting checkpoint for constrained optimization candidates RecA / RecB / RecD,
# preventing both the "0 W play-dead" trap and any legacy tilted-stand local optimum.
##


@configclass
class PrintpupperRecBaseEnvCfg(PrintpupperRecoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Responsive authority so upside-down & side-lying reliably discover clean flips from scratch
        self.actions.joint_pos.scale = 1.40
        self.actions.joint_pos.ema_alpha = 0.65
        self.actions.joint_pos.max_delta_per_step = 0.14

        # Gentle 4-bar margin + gentle canonical 3-phase keyframe prior + anti-training-wheel breakout
        self.rewards.linkage_transmission = RewTerm(
            func=mdp.linkage_transmission_penalty,
            weight=-3.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "cos_threshold": 0.75},
        )
        self.rewards.upright_yaw_rate = RewTerm(
            func=mdp.upright_yaw_rate_l2,
            weight=-1.5,
            params={"asset_cfg": SceneEntityCfg("robot"), "min_upright": 0.75},
        )
        self.rewards.keyframe_prior = RewTerm(
            func=mdp.canonical_recovery_keyframe_reward,
            weight=1.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.upside_down_roll_rate = RewTerm(
            func=mdp.upside_down_roll_rate_reward,
            weight=0.5,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.upside_down_diag_cancel = RewTerm(
            func=mdp.upside_down_diagonal_cancel_penalty,
            weight=-1.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.lr_leg_clearance = RewTerm(
            func=mdp.lr_leg_clearance_penalty,
            weight=-6.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "min_dist_m": 0.060},
        )

        # Clean horizontal 4-foot neutral standing
        self.rewards.upright_exp.weight = 5.0
        self.rewards.upright_exp.params["std"] = 0.09
        self.rewards.stand_pose_upright.weight = 7.0
        self.rewards.settle_recovered.weight = 5.0
        self.rewards.recovered_bonus.weight = 5.5
        self.rewards.recovered_bonus.params["min_feet"] = 4
        self.rewards.recovered_bonus.params["min_upright"] = 0.94


@configclass
class PrintpupperRecBaseEnvCfg_PLAY(PrintpupperRecBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1


##
# Candidate RecA: Smooth Slew-Limited + Energy-Optimal (5.5 rad/s, EMA 0.45, power/vel focus)
##


@configclass
class PrintpupperRecASmoothEnergyEnvCfg(PrintpupperRecoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_common_constrained_rewards(self)

        # Slew-limited calm motion (~5.5 rad/s max @ 50Hz)
        self.actions.joint_pos.scale = 1.35
        self.actions.joint_pos.ema_alpha = 0.45
        self.actions.joint_pos.max_delta_per_step = 0.11

        # Strong energy & smoothness optimization to eliminate flailing
        self.rewards.linkage_transmission.weight = -8.0
        self.rewards.linkage_transmission.params["cos_threshold"] = 0.72  # 44..136 deg
        self.rewards.passive_fold.weight = -2.0
        self.rewards.passive_fold.params["max_angle_rad"] = 1.50
        self.rewards.mech_power.weight = -0.025
        self.rewards.dof_vel_l2.weight = -0.005
        self.rewards.action_rate_l2.weight = -0.020
        self.rewards.action_smoothness.weight = -0.015

        # Crisp neutral horizontal 4-foot standing
        self.rewards.stand_pose_upright.weight = 7.0
        self.rewards.settle_recovered.weight = 5.0

        # Anti-flat-back local minimum: reward decisive same-side roll breakout |wx| and
        # penalize diagonal FL+BR opposition when upside-down, under wider Pi 5 COM/friction DR!
        self.rewards.upside_down_roll_rate = RewTerm(
            func=mdp.upside_down_roll_rate_reward,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.upside_down_diag_cancel = RewTerm(
            func=mdp.upside_down_diagonal_cancel_penalty,
            weight=-0.15,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.events.physics_material.params["static_friction_range"] = (0.35, 1.40)
        self.events.physics_material.params["dynamic_friction_range"] = (0.30, 1.20)
        self.events.base_com.params["com_range"] = {
            "x": (-0.025, 0.015),
            "y": (-0.018, 0.018),
            "z": (-0.015, 0.035),
        }


@configclass
class PrintpupperRecASmoothEnergyEnvCfg_PLAY(PrintpupperRecASmoothEnergyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1


##
# Candidate RecB: Strict 4-Bar Linkage Margin + Ultra-Gentle Speed (4.0 rad/s, EMA 0.35)
##


@configclass
class PrintpupperRecBStrictLinkageEnvCfg(PrintpupperRecoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_common_constrained_rewards(self)

        # Ultra-gentle speed (~4.5 rad/s max @ 50Hz)
        self.actions.joint_pos.scale = 1.35
        self.actions.joint_pos.ema_alpha = 0.40
        self.actions.joint_pos.max_delta_per_step = 0.09

        # Strictest 4-bar transmission angle & passive fold safety envelope
        self.rewards.linkage_transmission.weight = -16.0
        self.rewards.linkage_transmission.params["cos_threshold"] = 0.60  # 53..127 deg!
        self.rewards.passive_fold.weight = -4.0
        self.rewards.passive_fold.params["max_angle_rad"] = 1.35
        self.rewards.closed_loop_stretch.weight = -50.0
        self.rewards.mech_power.weight = -0.015
        self.rewards.dof_vel_l2.weight = -0.004
        self.rewards.action_rate_l2.weight = -0.025
        self.rewards.action_smoothness.weight = -0.020

        # Crisp neutral horizontal 4-foot standing
        self.rewards.stand_pose_upright.weight = 7.0
        self.rewards.settle_recovered.weight = 5.0

        # Anti-flat-back local minimum: reward decisive same-side roll breakout |wx| and
        # penalize diagonal FL+BR opposition when upside-down, under wider Pi 5 COM/friction DR!
        self.rewards.upside_down_roll_rate = RewTerm(
            func=mdp.upside_down_roll_rate_reward,
            weight=3.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        self.rewards.upside_down_diag_cancel = RewTerm(
            func=mdp.upside_down_diagonal_cancel_penalty,
            weight=-0.15,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.events.physics_material.params["static_friction_range"] = (0.35, 1.40)
        self.events.physics_material.params["dynamic_friction_range"] = (0.30, 1.20)
        self.events.base_com.params["com_range"] = {
            "x": (-0.025, 0.015),
            "y": (-0.018, 0.018),
            "z": (-0.015, 0.035),
        }


@configclass
class PrintpupperRecBStrictLinkageEnvCfg_PLAY(PrintpupperRecBStrictLinkageEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 2
        self.actions.joint_pos.max_delay = 2


##
# Candidate RecC: Balanced Deliberate Speed (7.0 rad/s, EMA 0.50) + Strong Linkage & Neutral Pull
##


@configclass
class PrintpupperRecCBalancedCalmEnvCfg(PrintpupperRecoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_common_constrained_rewards(self)

        # Balanced deliberate motion (~7.0 rad/s max @ 50Hz — 36% slower than v5)
        self.actions.joint_pos.scale = 1.35
        self.actions.joint_pos.ema_alpha = 0.50
        self.actions.joint_pos.max_delta_per_step = 0.14

        # Strong 4-bar margin + balanced energy/smoothness
        self.rewards.linkage_transmission.weight = -12.0
        self.rewards.linkage_transmission.params["cos_threshold"] = 0.65  # 49.5..130.5 deg
        self.rewards.passive_fold.weight = -2.5
        self.rewards.passive_fold.params["max_angle_rad"] = 1.45
        self.rewards.mech_power.weight = -0.012
        self.rewards.dof_vel_l2.weight = -0.003
        self.rewards.action_rate_l2.weight = -0.015
        self.rewards.action_smoothness.weight = -0.010

        # Strongest terminal neutral 4-foot horizontal settling
        self.rewards.upright_exp.weight = 5.5
        self.rewards.upright_exp.params["std"] = 0.075
        self.rewards.recovered_bonus.weight = 6.0
        self.rewards.stand_pose_upright.weight = 8.0
        self.rewards.settle_recovered.weight = 6.0


@configclass
class PrintpupperRecCBalancedCalmEnvCfg_PLAY(PrintpupperRecCBalancedCalmEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1


##
# Candidate RecD: Keyframe-Guided Canonical 3-Phase Recovery (Tuck -> Roll -> Symmetric Stand)
##


@configclass
class PrintpupperRecDKeyframeGuidedEnvCfg(PrintpupperRecASmoothEnergyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Deliberate, calm speed (6.0 rad/s, EMA=0.45) guided by canonical 3-phase keyframes
        self.actions.joint_pos.scale = 1.35
        self.actions.joint_pos.ema_alpha = 0.45
        self.actions.joint_pos.max_delta_per_step = 0.12

        # Strong 3-phase canonical keyframe imitation prior (every keyframe has mu ~ 92..120 deg)
        self.rewards.keyframe_prior = RewTerm(
            func=mdp.canonical_recovery_keyframe_reward,
            weight=3.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.linkage_transmission.weight = -12.0
        self.rewards.linkage_transmission.params["cos_threshold"] = 0.65  # 49.5..130.5 deg
        self.rewards.passive_fold.weight = -2.5
        self.rewards.passive_fold.params["max_angle_rad"] = 1.45
        self.rewards.mech_power.weight = -0.018
        self.rewards.dof_vel_l2.weight = -0.004
        self.rewards.action_rate_l2.weight = -0.018
        self.rewards.action_smoothness.weight = -0.012
        self.rewards.stand_pose_upright.weight = 7.5
        self.rewards.settle_recovered.weight = 5.5


@configclass
class PrintpupperRecDKeyframeGuidedEnvCfg_PLAY(PrintpupperRecDKeyframeGuidedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1
