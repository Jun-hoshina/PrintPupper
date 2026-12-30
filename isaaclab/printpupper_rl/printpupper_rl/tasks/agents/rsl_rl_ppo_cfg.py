"""RSL-RL (v5.0) PPO configurations for PrintPupper Stage 0-3."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PrintpupperStage0PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Stage 0: Symmetric Oracle baseline (policy obs for both actor and critic)."""

    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 100
    experiment_name = "printpupper_stage0_oracle"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class PrintpupperStage1PPORunnerCfg(PrintpupperStage0PPORunnerCfg):
    """Stage 1: Asymmetric Actor-Critic (IMU + history actor, privileged critic)."""

    max_iterations = 1200
    experiment_name = "printpupper_stage1_imu_only"
    obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}


@configclass
class PrintpupperStage2PPORunnerCfg(PrintpupperStage1PPORunnerCfg):
    """Stage 2: Asymmetric AC + Slip/Friction/Delay/Mass Domain Randomization."""

    max_iterations = 1500
    experiment_name = "printpupper_stage2_slip_dr"


@configclass
class PrintpupperStage3PPORunnerCfg(PrintpupperStage2PPORunnerCfg):
    """Stage 3: Full Sim2Real policy with external pushes & IMU bias randomization."""

    max_iterations = 1800
    experiment_name = "printpupper_stage3_sim2real"


@configclass
class PrintpupperCandAPPORunnerCfg(PrintpupperStage3PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "printpupper_candA_soft_energy"


@configclass
class PrintpupperCandBPPORunnerCfg(PrintpupperStage3PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "printpupper_candB_filtered_smooth"


@configclass
class PrintpupperCandCPPORunnerCfg(PrintpupperStage3PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "printpupper_candC_trot_clock"


@configclass
class PrintpupperCandBRoughPPORunnerCfg(PrintpupperStage3PPORunnerCfg):
    max_iterations = 1000
    experiment_name = "printpupper_candB_rough"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8, std_type="log"),
    )


@configclass
class PrintpupperCandCRoughPPORunnerCfg(PrintpupperCandBRoughPPORunnerCfg):
    max_iterations = 1000
    experiment_name = "printpupper_candC_rough"


@configclass
class PrintpupperRecoverPPORunnerCfg(PrintpupperCandBRoughPPORunnerCfg):
    """Fall-recovery Asymmetric Actor-Critic PPO configuration."""

    max_iterations = 800
    save_interval = 100
    experiment_name = "printpupper_recover"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8, std_type="log"),
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class PrintpupperRecBasePPORunnerCfg(PrintpupperRecoverPPORunnerCfg):
    max_iterations = 750
    experiment_name = "printpupper_recBase_clean"


@configclass
class PrintpupperRecAPPORunnerCfg(PrintpupperRecoverPPORunnerCfg):
    max_iterations = 500
    experiment_name = "printpupper_recA_smooth_energy"


@configclass
class PrintpupperRecBPPORunnerCfg(PrintpupperRecoverPPORunnerCfg):
    max_iterations = 500
    experiment_name = "printpupper_recB_strict_linkage"


@configclass
class PrintpupperRecCPPORunnerCfg(PrintpupperRecoverPPORunnerCfg):
    max_iterations = 500
    experiment_name = "printpupper_recC_balanced_calm"


@configclass
class PrintpupperRecDPPORunnerCfg(PrintpupperRecoverPPORunnerCfg):
    max_iterations = 500
    experiment_name = "printpupper_recD_keyframe_guided"
