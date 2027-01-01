"""Clean closed-loop PrintPupper v0.2 ArticulationCfg for Isaac Lab Sim2Real.

Built from isaaclab/assets/printpupper_clean.usd:
  - 21 physical bodies, 0 dummy links, 0 artificial 50g masses, 0 1e-6 inertia hacks
  - Total mass: 1.719 kg (matching real Pi 5 PrintPupper with 2S LiPo)
  - All revolute joints use physical "force" drives (Nm/rad, Nm*s/rad, Nm)
  - Verified by verify_physics.py: stand_z=0.1591m, closed-loop error=0.046/0.218mm at armature=0.001
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

_ASSETS_DIR = Path(__file__).resolve().parents[3] / "assets"
PRINTPUPPER_USD_PATH = str(_ASSETS_DIR / "printpupper_clean.usd")
PRINTPUPPER_RECOVER_USD_PATH = str(_ASSETS_DIR / "printpupper_recover.usd")

ACTIVE_JOINT_EXPR = [".*_shoulder_joint", ".*_thigh_joint", ".*_upperknee_joint"]
PASSIVE_JOINT_EXPR = [".*_lowerknee_joint", ".*_calf_joint"]

PRINTPUPPER_SIM2REAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=PRINTPUPPER_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=100.0,
            max_angular_velocity=100.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.163),  # Steady neutral standing height is 0.1591 m
        joint_pos={".*": 0.0},  # Matches src/ServoCalibration.py NEUTRAL_ANGLE_DEGREES
        joint_vel={".*": 0.0},
    ),
    actuators={
        "active_motors": ImplicitActuatorCfg(
            joint_names_expr=ACTIVE_JOINT_EXPR,
            effort_limit_sim=3.2,      # DS3235 270-deg @ 7.4V (~32-35 kgf*cm)
            velocity_limit_sim=9.0,    # ~0.115 s / 60 deg
            stiffness=20.0,
            damping=0.5,
            armature=0.001,            # 1/10th of legacy 0.01; verified loop_err=0.046/0.218mm
        ),
        "passive_joints": ImplicitActuatorCfg(
            joint_names_expr=PASSIVE_JOINT_EXPR,
            effort_limit_sim=0.0,
            velocity_limit_sim=50.0,
            stiffness=0.0,
            damping=0.005,             # 693ZZ ball bearing friction
            armature=0.0005,
        ),
    },
)

PRINTPUPPER_RECOVER_CFG = PRINTPUPPER_SIM2REAL_CFG.replace(
    spawn=PRINTPUPPER_SIM2REAL_CFG.spawn.replace(
        usd_path=PRINTPUPPER_RECOVER_USD_PATH,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
    ),
    actuators={
        # Identified DS3235 270-deg linear DC-motor model (from 200 kHz bench data `DS3235調査_params.json`):
        #   - Unloaded speed: 3.85 rad/s @ 4.59V -> ~5.8 rad/s @ 7.0V (2S LiPo under 12-servo load)
        #   - Loaded stall torque: ~3.0 Nm (linearly decays to 0 Nm at 5.8 rad/s -> 4.35 W/servo max)
        #   - Nyquist-stable at dt=0.005s: kp=20.0, kd=0.45, friction=0.04, armature=0.008 (stand z=0.1591m, 0 chatter!)
        "active_motors": DCMotorCfg(
            joint_names_expr=ACTIVE_JOINT_EXPR,
            effort_limit=3.0,
            effort_limit_sim=3.0,
            saturation_effort=3.0,
            velocity_limit=5.8,
            velocity_limit_sim=5.8,
            stiffness=20.0,
            damping=0.45,
            friction=0.04,
            armature=0.008,
        ),
        "passive_joints": ImplicitActuatorCfg(
            joint_names_expr=PASSIVE_JOINT_EXPR,
            effort_limit_sim=0.0,
            velocity_limit_sim=50.0,
            stiffness=0.0,
            damping=0.005,
            armature=0.0005,
        ),
    },
)
