"""Custom MDP terms for PrintPupper Sim2Real."""

from isaaclab.envs.mdp import *  # noqa: F401, F403
from isaaclab_tasks.manager_based.locomotion.velocity.mdp import *  # noqa: F401, F403

from .actions import DelayedJointPositionAction, DelayedJointPositionActionCfg  # noqa: F401
from .observations import (  # noqa: F401
    foot_contacts,
    foot_friction_params,
    gait_phase_clock,
    projected_gravity_with_bias,
)
from .recovery import (  # noqa: F401
    body_contact_obs,
    canonical_recovery_keyframe_reward,
    closed_loop_stretch_penalty,
    feet_down_no_trunk_reward,
    linkage_transmission_penalty,
    lr_leg_clearance_penalty,
    max_upright_progress_reward,
    non_foot_contact_penalty,
    passive_joint_angle_penalty,
    physics_blowup,
    randomize_rigid_body_inertia,
    recovered_success_bonus,
    reset_fallen_root,
    root_height_obs,
    settle_when_recovered_l2,
    stand_pose_when_upright_l2,
    trunk_contact_penalty,
    upright_exp_reward,
    upright_height_reward,
    upright_orientation_reward,
    upright_yaw_rate_l2,
    upside_down_diagonal_cancel_penalty,
    upside_down_roll_rate_reward,
)
from .rewards import (  # noqa: F401
    action_smoothness_l2,
    contact_switch_penalty,
    joint_mech_power_l1,
    safe_base_height_l2,
    stand_still_joint_deviation_l1,
    trot_phase_contact_reward,
    trot_swing_clearance_reward,
)
