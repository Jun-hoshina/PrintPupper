"""Rough & step-terrain Blind Sim2Real configs for Candidate B (FilteredSmooth) and Candidate C (TrotClock).

Key design choices for small-quadruped (16 cm leg length, 0.25 m/s max speed) blind step traversal:
  - Actor ('policy'): UNCHANGED from flat Sim2Real — strictly real-robot deployable IMU + commands +
    history (and 1.6 Hz clock for CandC). NO height scan, NO joint sensors.
  - Critic ('critic'): Adds a local 0.56m x 0.40m RayCaster height_scan (48 pts) for accurate value
    estimation over steps and stairs.
  - Terrain curriculum: 4m x 4m tiles (so PrintPupper covers > 2m in 20s to advance levels), mixing
    flat (20%), random grid steps 5-25mm (35%), pyramid stairs up/down 5-22mm (30%), rough noise (15%).
  - Terrain-relative rewards: base_height_l2 uses height_scanner ground reference, and CandC
    trot_swing_clearance uses body-relative leg retraction (zero torso tiptoeing).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

from printpupper_rl import mdp

from .flat_sim2real_env_cfg import (
    ImuOnlyObservationsCfg,
    PrintpupperFlatSceneCfg,
)
from .gait_candidates_env_cfg import (
    PrintpupperCandBFilteredSmoothEnvCfg,
    PrintpupperCandCTrotClockEnvCfg,
    TrotClockObservationsCfg,
)

##
# PrintPupper-scale Step & Rough Terrain Generators
##

PRINTPUPPER_STEP_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=10.0,
    num_rows=8,
    num_cols=16,
    horizontal_scale=0.05,
    vertical_scale=0.002,
    slope_threshold=0.75,
    curriculum=False,
    difficulty_range=(0.2, 1.0),  # Always expose 0.8 - 2.5 cm steps/stairs across all envs
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.20),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.35,
            grid_width=0.28,
            grid_height_range=(0.005, 0.025),
            platform_width=1.0,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.005, 0.022),
            step_width=0.22,
            platform_width=1.0,
            border_width=0.4,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.005, 0.022),
            step_width=0.22,
            platform_width=1.0,
            border_width=0.4,
            holes=False,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.005, 0.020),
            noise_step=0.005,
            border_width=0.25,
        ),
    },
)

# Deterministic step/stair course for Play & verification video recording:
# Compact 0.60m center platform so the robot enters 1.8 cm steps within ~1.2 seconds of walking forward.
PRINTPUPPER_STEP_PLAY_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=5.0,
    num_rows=1,
    num_cols=2,
    horizontal_scale=0.05,
    vertical_scale=0.002,
    curriculum=False,
    difficulty_range=(1.0, 1.0),
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.50,
            step_height_range=(0.018, 0.018),  # 1.8 cm crisp stairs
            step_width=0.22,
            platform_width=0.60,
            border_width=0.3,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.50,
            grid_width=0.28,
            grid_height_range=(0.018, 0.022),  # 1.8 - 2.2 cm random step blocks
            platform_width=0.60,
        ),
    },
)


##
# Rough Scene & Curriculum & Critic Height Scan
##


@configclass
class PrintpupperRoughSceneCfg(PrintpupperFlatSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=PRINTPUPPER_STEP_TERRAINS_CFG,
        max_init_terrain_level=2,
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

    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.08, size=[0.56, 0.40]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class RoughCurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


@configclass
class RoughImuOnlyObservationsCfg(ImuOnlyObservationsCfg):
    """CandB observations: Actor stays blind IMU-only; Critic gains privileged local height_scan."""

    @configclass
    class CriticCfg(ImuOnlyObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-0.5, 0.5),
        )

    critic: CriticCfg = CriticCfg()


@configclass
class RoughTrotClockObservationsCfg(TrotClockObservationsCfg):
    """CandC observations: Actor stays blind IMU+clock; Critic gains privileged local height_scan."""

    @configclass
    class CriticCfg(TrotClockObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            clip=(-0.5, 0.5),
        )

    critic: CriticCfg = CriticCfg()


##
# Candidate B (FilteredSmooth) on Step / Rough Terrain
##


@configclass
class PrintpupperCandBRoughEnvCfg(PrintpupperCandBFilteredSmoothEnvCfg):
    scene: PrintpupperRoughSceneCfg = PrintpupperRoughSceneCfg(num_envs=2048, env_spacing=2.0)
    observations: RoughImuOnlyObservationsCfg = RoughImuOnlyObservationsCfg()
    curriculum: RoughCurriculumCfg = RoughCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Terrain-relative torso height tracking over steps/stairs (NaN/Inf safe)
        self.rewards.base_height_l2.func = mdp.safe_base_height_l2
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.weight = -12.0
        # Allow slight pitch tilt while climbing steps
        self.rewards.flat_orientation_l2.weight = -1.5
        # Give slightly higher slew-rate headroom (4.0 rad/s) to lift feet cleanly over 2.5cm steps
        self.actions.joint_pos.max_delta_per_step = 0.08
        self.actions.joint_pos.ema_alpha = 0.35
        self.scene.robot.actuators["active_motors"].velocity_limit_sim = 5.0


@configclass
class PrintpupperCandBRoughEnvCfg_PLAY(PrintpupperCandBRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.terrain.terrain_generator = PRINTPUPPER_STEP_PLAY_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None


##
# Candidate C (TrotClock 1.6 Hz) on Step / Rough Terrain
##


@configclass
class PrintpupperCandCRoughEnvCfg(PrintpupperCandCTrotClockEnvCfg):
    scene: PrintpupperRoughSceneCfg = PrintpupperRoughSceneCfg(num_envs=2048, env_spacing=2.0)
    observations: RoughTrotClockObservationsCfg = RoughTrotClockObservationsCfg()
    curriculum: RoughCurriculumCfg = RoughCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # Terrain-relative torso height (strict upright 0.160m) + ground-relative swing clearance
        self.rewards.base_height_l2.func = mdp.safe_base_height_l2
        self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.base_height_l2.params["target_height"] = 0.160
        self.rewards.base_height_l2.weight = -35.0
        self.rewards.flat_orientation_l2.weight = -1.5

        self.rewards.trot_swing_clearance.params["use_body_relative"] = False
        self.rewards.trot_swing_clearance.params["sensor_cfg"] = SceneEntityCfg("height_scanner")
        self.rewards.trot_swing_clearance.params["stance_calf_z"] = 0.098
        self.rewards.trot_swing_clearance.params["target_lift_m"] = 0.030
        self.rewards.trot_swing_clearance.weight = 0.7

        # Gentle upright posture regularization + slightly stronger power penalty to avoid crouch torque
        self.rewards.joint_deviation_legs = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.12,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint", ".*_upperknee_joint"])},
        )
        self.rewards.mech_power_l1.weight = -0.035


@configclass
class PrintpupperCandCRoughEnvCfg_PLAY(PrintpupperCandCRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.terrain.terrain_generator = PRINTPUPPER_STEP_PLAY_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
