"""Staged flat-ground Sim2Real environment configs for PrintPupper v0.2 (Pi 5).

Stages are explicitly factored by inheritance so each Sim2Real ingredient can be isolated and
benchmarked quantitatively via isaaclab/scripts/eval_ablation.py:

  - Stage 0 (Oracle):   Symmetric full-state baseline (base_lin_vel + joint_pos/vel) on fixed friction.
                        Verifies that the clean 1719g closed-loop robot + small-dog rewards walk cleanly.
  - Stage 1 (ImuOnly):  Asymmetric Actor-Critic. Actor sees ONLY real-robot deployable signals:
                        IMU ang_vel + IMU projected_gravity + velocity_commands + last_action (H=10).
                        Critic retains privileged state (lin_vel, joint_pos/vel, contacts, friction).
  - Stage 2 (SlipDR):   Adds wide floor/foot friction randomization (0.25-1.20), feet_slide penalty,
                        control latency DR (0-40ms), mass/COM DR, and servo gain DR.
  - Stage 3 (Sim2Real): Adds external velocity pushes, per-episode IMU tilt bias, and tilted reset poses
                        for final real-robot deployment.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from printpupper_rl import mdp
from printpupper_rl.robots import PRINTPUPPER_SIM2REAL_CFG
from printpupper_rl.robots.printpupper_cfg import ACTIVE_JOINT_EXPR


##
# Scene
##


@configclass
class PrintpupperFlatSceneCfg(InteractiveSceneCfg):
    """Flat-plane scene with contact sensors on all PrintPupper bodies."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    robot: ArticulationCfg = PRINTPUPPER_SIM2REAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.95)),
    )


##
# Commands (normalized to PrintPupper physical velocity range from src/Config.py)
##


@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.10,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.15, 0.30),
            lin_vel_y=(-0.12, 0.12),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


##
# Actions
##


@configclass
class ActionsCfg:
    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTIVE_JOINT_EXPR,
        scale=0.35,
        use_default_offset=True,
        min_delay=0,
        max_delay=0,
    )


##
# Observations: Stage 0 (Oracle) vs Stage 1-3 (Asymmetric IMU-Only)
##


@configclass
class OracleObservationsCfg:
    """Stage 0 symmetric oracle observations (includes lin_vel & joint states)."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ImuOnlyObservationsCfg:
    """Stage 1-3 Asymmetric Actor-Critic observations.

    Actor ('policy'): ONLY signals available on real PrintPupper Pi 5 (MPU-6500 + commands + last_action),
    stacked over 10 control steps (0.20 s window) in term-major order.
    Critic ('critic'): Privileged simulator state for accurate value estimation.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.20, n_max=0.20))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity_with_bias,
            params={"bias_range": 0.0},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        foot_contacts = ObsTerm(
            func=mdp.foot_contacts,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"), "threshold": 1.0},
        )
        foot_friction = ObsTerm(
            func=mdp.foot_friction_params,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


##
# Events (Domain Randomization)
##


@configclass
class BaseEventCfg:
    """Minimal events for Stage 0 & Stage 1 (fixed friction, clean neutral resets)."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 0.8),
            "dynamic_friction_range": (0.65, 0.65),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (0.0, 0.0),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.05, 0.05),
            },
        },
    )

    # IMPORTANT: Closed-loop mechanism must reset at kinematically consistent neutral pose (0.0)
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )


##
# Rewards (minimal, interpretable, scaled to PrintPupper geometry & speed)
##


@configclass
class RewardsCfg:
    # -- Task tracking (std matched to PrintPupper max speed ~0.30 m/s)
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.04)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.2,
        params={"command_name": "base_velocity", "std": math.sqrt(0.16)},
    )

    # -- Posture & body stability
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-10.0,
        params={"target_height": 0.155, "asset_cfg": SceneEntityCfg("robot")},
    )

    # -- Servo protection & smoothness
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    joint_deviation_shoulder = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.3,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_shoulder_joint"])},
    )
    stand_still_joint_deviation = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=-0.3,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR),
        },
    )

    # -- Gait & contact quality
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"),
            "command_name": "base_velocity",
            "threshold": 0.18,  # matched to real PrintPupper swing_time = 0.20 s
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=".*_(shoulder|thigh|upperknee|lowerknee)_link_1"
            ),
            "threshold": 1.0,
        },
    )
    # Enabled from Stage 2 onward to penalize foot slipping on low-friction floors
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_calf_link_1"),
        },
    )


##
# Terminations
##


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0},
    )
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(shoulder|thigh|upperknee)_link_1"),
            "threshold": 1.0,
        },
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 1.0},  # ~57 deg roll/pitch cutoff
    )


##
# Stage 0: Oracle Baseline
##


@configclass
class PrintpupperStage0OracleEnvCfg(ManagerBasedRLEnvCfg):
    scene: PrintpupperFlatSceneCfg = PrintpupperFlatSceneCfg(num_envs=2048, env_spacing=1.5)
    observations: OracleObservationsCfg = OracleObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: BaseEventCfg = BaseEventCfg()

    def __post_init__(self):
        self.decimation = 4          # 50 Hz policy (20 ms)
        self.episode_length_s = 20.0
        self.sim.dt = 0.005          # 200 Hz physics
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class PrintpupperStage0OracleEnvCfg_PLAY(PrintpupperStage0OracleEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


##
# Stage 1: IMU-Only Asymmetric Actor-Critic (no joint sensors for Actor)
##


@configclass
class PrintpupperStage1ImuOnlyEnvCfg(PrintpupperStage0OracleEnvCfg):
    observations: ImuOnlyObservationsCfg = ImuOnlyObservationsCfg()


@configclass
class PrintpupperStage1ImuOnlyEnvCfg_PLAY(PrintpupperStage1ImuOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


##
# Stage 2: Slip & Friction DR + feet_slide + Control Delay + Mass/COM/Gain DR
##


@configclass
class PrintpupperStage2SlipDREnvCfg(PrintpupperStage1ImuOnlyEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 1. Wide floor/foot friction randomization (slippery tile 0.25 -> high-grip mat 1.20)
        self.events.physics_material.params["static_friction_range"] = (0.25, 1.20)
        self.events.physics_material.params["dynamic_friction_range"] = (0.20, 1.00)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.10)

        # 2. Penalize horizontal foot sliding while in ground contact
        self.rewards.feet_slide.weight = -0.25

        # 3. Randomized control latency: 0 to 2 steps (0 - 40 ms @ 50 Hz)
        self.actions.joint_pos.min_delay = 0
        self.actions.joint_pos.max_delay = 2

        # 4. Mass & COM randomization around 1719 g measured robot
        self.events.add_base_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
                "mass_distribution_params": (-0.15, 0.20),
                "operation": "add",
                "recompute_inertia": False,
            },
        )
        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
                "com_range": {"x": (-0.015, 0.015), "y": (-0.010, 0.010), "z": (-0.010, 0.010)},
            },
        )

        # 5. RC servo gain variation across the 12 DS3235 units
        self.events.actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR),
                "stiffness_distribution_params": (0.80, 1.20),
                "damping_distribution_params": (0.70, 1.30),
                "operation": "scale",
            },
        )


@configclass
class PrintpupperStage2SlipDREnvCfg_PLAY(PrintpupperStage2SlipDREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


##
# Stage 3: Full Sim2Real (External pushes + IMU tilt bias + perturbed initial attitude)
##


@configclass
class PrintpupperStage3Sim2RealEnvCfg(PrintpupperStage2SlipDREnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # 1. Per-episode constant IMU tilt bias (~1.7 deg) mimicking mounting/filter offset
        self.observations.policy.projected_gravity.params["bias_range"] = 0.03

        # 2. Periodic external velocity pushes (scaled to 1.7 kg small quadruped)
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(6.0, 10.0),
            params={"velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
        )

        # 3. Slight initial roll/pitch perturbation on reset
        self.events.reset_base.params["pose_range"].update(
            {"roll": (-0.12, 0.12), "pitch": (-0.12, 0.12)}
        )


@configclass
class PrintpupperStage3Sim2RealEnvCfg_PLAY(PrintpupperStage3Sim2RealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
