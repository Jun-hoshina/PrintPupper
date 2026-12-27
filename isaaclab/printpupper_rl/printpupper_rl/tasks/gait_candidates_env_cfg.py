"""Three constrained low-frequency Sim2Real gait candidates for PrintPupper v0.2 (Pi 5).

All candidates inherit full Stage 3 Sim2Real realism:
  - Clean 1719 g direct closed-loop USD (0 dummy mass, force drive)
  - IMU-Only Asymmetric Actor-Critic (H=10 history, no joint sensors for Actor)
  - Wide floor/foot friction DR (0.25-1.20) + feet_slide penalty
  - Control delay DR (0-40ms), mass/COM DR, servo gain DR, external pushes, IMU tilt bias

Candidates differ specifically in how they suppress high-frequency leg chatter (6.5 Hz -> ~1.6-2.5 Hz):
  - CandA (SoftEnergy):     Pure soft penalties (mech power |tau*qdot|, joint vel L2, 2nd-order smoothness,
                            contact switch penalty) + realistic loaded servo speed limit (5.0 rad/s).
  - CandB (FilteredSmooth): Hardware-enforced 1st-order EMA low-pass filter (alpha=0.30, fc~2.8Hz) +
                            per-step slew-rate limit (0.07 rad/step = 3.5 rad/s) + energy penalties.
  - CandC (TrotClock):      1.6 Hz deployable gait phase clock [sin, cos] + diagonal trot contact &
                            swing-clearance rewards + EMA filter (alpha=0.35) + energy penalties.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from printpupper_rl import mdp
from printpupper_rl.robots.printpupper_cfg import ACTIVE_JOINT_EXPR

from .flat_sim2real_env_cfg import (
    ImuOnlyObservationsCfg,
    PrintpupperStage3Sim2RealEnvCfg,
)


##
# Candidate A: Soft Energy & Velocity Penalties (no hard EMA filter, no phase clock)
##


@configclass
class PrintpupperCandASoftEnergyEnvCfg(PrintpupperStage3Sim2RealEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Realistic loaded DS3235 velocity limit (vs unloaded 9.0 rad/s)
        self.scene.robot.actuators["active_motors"].velocity_limit_sim = 5.0
        # Comfortable real-world forward velocity ceiling
        self.commands.base_velocity.ranges.lin_vel_x = (-0.15, 0.25)

        # Energy, velocity, and 2nd-order smoothness penalties
        self.rewards.mech_power_l1 = RewTerm(
            func=mdp.joint_mech_power_l1,
            weight=-0.04,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.dof_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2,
            weight=-0.004,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.action_rate_l2.weight = -0.08
        self.rewards.action_smoothness_l2 = RewTerm(
            func=mdp.action_smoothness_l2,
            weight=-0.04,
        )
        self.rewards.contact_switch = RewTerm(
            func=mdp.contact_switch_penalty,
            weight=-0.12,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"), "threshold": 1.0},
        )
        # Encourage longer, calmer strides
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.22


@configclass
class PrintpupperCandASoftEnergyEnvCfg_PLAY(PrintpupperCandASoftEnergyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


##
# Candidate B: Hard EMA Low-Pass Filter + Slew-Rate Limit + Energy Penalties
##


@configclass
class PrintpupperCandBFilteredSmoothEnvCfg(PrintpupperStage3Sim2RealEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot.actuators["active_motors"].velocity_limit_sim = 4.5
        self.commands.base_velocity.ranges.lin_vel_x = (-0.15, 0.25)

        # Hard action-space low-pass filter (fc ~ 2.8 Hz @ 50 Hz) + slew limit (3.5 rad/s)
        # Mirrored identically inside src/rl/run_rl_policy.py via deploy_config.json
        self.actions.joint_pos.ema_alpha = 0.30
        self.actions.joint_pos.max_delta_per_step = 0.07

        # Moderate energy & smoothness penalties working together with the hard filter
        self.rewards.mech_power_l1 = RewTerm(
            func=mdp.joint_mech_power_l1,
            weight=-0.03,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.dof_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2,
            weight=-0.002,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.action_rate_l2.weight = -0.05
        self.rewards.action_smoothness_l2 = RewTerm(
            func=mdp.action_smoothness_l2,
            weight=-0.02,
        )
        self.rewards.contact_switch = RewTerm(
            func=mdp.contact_switch_penalty,
            weight=-0.08,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"), "threshold": 1.0},
        )
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.22


@configclass
class PrintpupperCandBFilteredSmoothEnvCfg_PLAY(PrintpupperCandBFilteredSmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


##
# Candidate C: 1.6 Hz Gait Phase Clock + Diagonal Trot Contact & Clearance Rewards + EMA
##


@configclass
class TrotClockObservationsCfg(ImuOnlyObservationsCfg):
    """Adds deployable 2D gait phase clock [sin, cos] (1.6 Hz) to Actor observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.20, n_max=0.20))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity_with_bias,
            params={"bias_range": 0.03},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        gait_clock = ObsTerm(
            func=mdp.gait_phase_clock,
            params={"freq_hz": 1.6, "command_name": "base_velocity"},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10
            self.flatten_history_dim = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class PrintpupperCandCTrotClockEnvCfg(PrintpupperStage3Sim2RealEnvCfg):
    observations: TrotClockObservationsCfg = TrotClockObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot.actuators["active_motors"].velocity_limit_sim = 5.0
        self.commands.base_velocity.ranges.lin_vel_x = (-0.15, 0.25)

        # Gentle EMA filter (alpha=0.35) + slew limit (4.0 rad/s) so trot stays crisp yet servo-safe
        self.actions.joint_pos.ema_alpha = 0.35
        self.actions.joint_pos.max_delta_per_step = 0.08

        # Explicit 1.6 Hz diagonal trot schedule (close to real Config.py 1.47 Hz trot)
        self.rewards.feet_air_time = None  # replaced by explicit phase-aligned trot contact + clearance
        self.rewards.trot_phase_contact = RewTerm(
            func=mdp.trot_phase_contact_reward,
            weight=1.2,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"),
                "freq_hz": 1.6,
                "duty_factor": 0.60,
                "command_name": "base_velocity",
            },
        )
        self.rewards.trot_swing_clearance = RewTerm(
            func=mdp.trot_swing_clearance_reward,
            weight=0.8,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_calf_link_1"),
                "freq_hz": 1.6,
                "duty_factor": 0.60,
                "command_name": "base_velocity",
                "stance_calf_z": 0.098,
                "target_lift_m": 0.028,
            },
        )

        # Energy & smoothness penalties
        self.rewards.mech_power_l1 = RewTerm(
            func=mdp.joint_mech_power_l1,
            weight=-0.025,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.dof_vel_l2 = RewTerm(
            func=mdp.joint_vel_l2,
            weight=-0.002,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
        )
        self.rewards.action_rate_l2.weight = -0.04
        self.rewards.action_smoothness_l2 = RewTerm(
            func=mdp.action_smoothness_l2,
            weight=-0.02,
        )


@configclass
class PrintpupperCandCTrotClockEnvCfg_PLAY(PrintpupperCandCTrotClockEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
