"""IMU-only Asymmetric Actor-Critic Fall Recovery (Stand-Up) environment for PrintPupper v0.2.

Trains a single blind (MPU-6500 IMU + action history only) recovery policy on the clean
1719 g closed-loop 4-bar linkage PrintPupper model (`printpupper_recover.usd`) to stand up
from upside-down, left/right side-lying, and prone/collapsed falls, then settle cleanly into
neutral standing pose ready for handoff to the walking policy.
"""

from __future__ import annotations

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
from printpupper_rl.robots import PRINTPUPPER_RECOVER_CFG
from printpupper_rl.robots.printpupper_cfg import ACTIVE_JOINT_EXPR


@configclass
class PrintpupperRecoverSceneCfg(InteractiveSceneCfg):
    """Flat-ground scene with full-body contact sensors for fall recovery."""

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

    robot: ArticulationCfg = PRINTPUPPER_RECOVER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=False,
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.95)),
    )


@configclass
class RecoverCommandsCfg:
    """No velocity commands needed for pure fall recovery."""

    pass


@configclass
class RecoverActionsCfg:
    """Wide-range responsive servo targets matching DS3235 270-deg speed limits."""

    joint_pos = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTIVE_JOINT_EXPR,
        scale=1.40,
        use_default_offset=True,
        min_delay=1,
        max_delay=3,               # 20-60 ms real latency DR @ 50 Hz (DS3235 4ms+22ms onset + 100Hz PWM + 50Hz loop)
        ema_alpha=0.70,            # Responsive enough for dynamic flip impulse while filtering chatter
        max_delta_per_step=0.14,   # ~7.0 rad/s command slew cap (DS3235 DCMotorCfg enforces real 5.8 rad/s curve)
        clamp_to_joint_limits=True,  # Exact Pi 5 anti-windup + CAD collision-free limits
        max_link_diff_rad=0.48,      # <= 27.5 deg clears both lowerknee<->thigh and calf-screw<->lk
        max_pin_dist_m=0.137,        # <= 137 mm (mu <= 131 deg, >=16 deg lag margin before 150 mm lowerknee snap!)
        max_lr_sh_sum_rad=1.50,      # <= 1.50 rad dorsal L-R shoulder sum at high thigh (>=57 mm BL-BR / FL-FR clearance!)
    )


@configclass
class RecoverObservationsCfg:
    """Asymmetric Actor-Critic observations: Actor is 100% IMU-only (Pi 5 deployable)."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.20, n_max=0.20))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity_with_bias,
            params={"bias_range": 0.03},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        root_height = ObsTerm(func=mdp.root_height_obs, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        foot_contacts = ObsTerm(
            func=mdp.foot_contacts,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"), "threshold": 1.0},
        )
        trunk_contact = ObsTerm(
            func=mdp.body_contact_obs,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0},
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


@configclass
class RecoverEventCfg:
    """Domain randomization + fallen-pose reset events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.35, 1.20),
            "dynamic_friction_range": (0.30, 1.00),
            "restitution_range": (0.0, 0.10),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-0.15, 0.25),
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    base_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "inertia_scale_range": (0.8, 1.6),
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            # Wider +Z / -X / +-Y range reflects real Pi 5 + heatsink + top electronics box
            "com_range": {"x": (-0.020, 0.015), "y": (-0.015, 0.015), "z": (-0.010, 0.030)},
        },
    )

    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR),
            "stiffness_distribution_params": (0.75, 1.25),
            "damping_distribution_params": (0.70, 1.30),
            "operation": "scale",
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_fallen_root,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mode": "mixed",
            "fixed_yaw": False,
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RecoverRewardsCfg:
    """Trap-free fall-recovery reward shaping with 4-bar closed-loop protection."""

    # 1. Core recovery progress & terminal standing quality
    upright = RewTerm(
        func=mdp.upright_orientation_reward,
        weight=4.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    upright_progress = RewTerm(
        func=mdp.max_upright_progress_reward,
        weight=35.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    upright_exp = RewTerm(
        func=mdp.upright_exp_reward,
        weight=5.0,
        params={"std": 0.09, "asset_cfg": SceneEntityCfg("robot")},
    )
    upright_height = RewTerm(
        func=mdp.upright_height_reward,
        weight=5.0,
        params={"target_height": 0.160, "min_height": 0.055, "std": 0.030},
    )
    feet_down = RewTerm(
        func=mdp.feet_down_no_trunk_reward,
        weight=4.0,
        params={
            "feet_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"),
            "trunk_sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
            "threshold": 1.0,
        },
    )
    recovered_bonus = RewTerm(
        func=mdp.recovered_success_bonus,
        weight=5.0,
        params={
            "feet_sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_calf_link_1"),
            "trunk_sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
            "min_upright": 0.94,
            "min_height": 0.140,
            "min_feet": 4,
            "threshold": 1.0,
        },
    )

    # 2. Post-recovery posture & calm settling (multi-scale positive cliff-free bonuses!)
    stand_pose_upright = RewTerm(
        func=mdp.stand_pose_when_upright_l2,
        weight=6.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR),
            "min_upright": 0.85,
            "min_height": 0.115,
        },
    )
    settle_recovered = RewTerm(
        func=mdp.settle_when_recovered_l2,
        weight=4.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR),
            "min_upright": 0.90,
            "min_height": 0.130,
        },
    )

    # 3. Anti-stall / anti-side-rest / anti-handstand & 4-bar linkage safety
    trunk_contact = RewTerm(
        func=mdp.trunk_contact_penalty,
        weight=-1.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
            "threshold": 1.0,
        },
    )
    non_foot_contact = RewTerm(
        func=mdp.non_foot_contact_penalty,
        weight=-1.2,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(shoulder|thigh)_link_1"),
            "threshold": 1.0,
        },
    )
    closed_loop_stretch = RewTerm(
        func=mdp.closed_loop_stretch_penalty,
        weight=-40.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "tolerance_m": 0.002},
    )

    # 4. Gentle hardware regularization (small enough not to induce "do-nothing" local optimum;
    #    EMA alpha=0.45 and slew limit 0.18 rad/step already enforce smoothness by construction)
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-5.0e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.003)
    action_smoothness = RewTerm(func=mdp.action_smoothness_l2, weight=-0.001)
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINT_EXPR)},
    )


@configclass
class RecoverTerminationsCfg:
    """No fall termination; only episode timeout and extreme physics-divergence guard."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    physics_blowup = DoneTerm(func=mdp.physics_blowup, params={"max_height": 1.5})


@configclass
class PrintpupperRecoverEnvCfg(ManagerBasedRLEnvCfg):
    scene: PrintpupperRecoverSceneCfg = PrintpupperRecoverSceneCfg(num_envs=2048, env_spacing=1.5)
    observations: RecoverObservationsCfg = RecoverObservationsCfg()
    actions: RecoverActionsCfg = RecoverActionsCfg()
    commands: RecoverCommandsCfg = RecoverCommandsCfg()
    rewards: RecoverRewardsCfg = RecoverRewardsCfg()
    terminations: RecoverTerminationsCfg = RecoverTerminationsCfg()
    events: RecoverEventCfg = RecoverEventCfg()

    def __post_init__(self):
        self.decimation = 4          # 50 Hz control (20 ms)
        self.episode_length_s = 6.0  # 300 control steps: enough to roll over and settle calmly
        self.sim.dt = 0.005          # 200 Hz physics
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 16 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class PrintpupperRecoverEnvCfg_PLAY(PrintpupperRecoverEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.policy.projected_gravity.params["bias_range"] = 0.0
        self.actions.joint_pos.min_delay = 1
        self.actions.joint_pos.max_delay = 1
