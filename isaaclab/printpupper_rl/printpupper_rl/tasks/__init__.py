"""Gym environment registration for PrintPupper v0.2 Sim2Real stages."""

import gymnasium as gym

from . import agents
from .flat_sim2real_env_cfg import (
    PrintpupperStage0OracleEnvCfg,
    PrintpupperStage0OracleEnvCfg_PLAY,
    PrintpupperStage1ImuOnlyEnvCfg,
    PrintpupperStage1ImuOnlyEnvCfg_PLAY,
    PrintpupperStage2SlipDREnvCfg,
    PrintpupperStage2SlipDREnvCfg_PLAY,
    PrintpupperStage3Sim2RealEnvCfg,
    PrintpupperStage3Sim2RealEnvCfg_PLAY,
)
from .gait_candidates_env_cfg import (
    PrintpupperCandASoftEnergyEnvCfg,
    PrintpupperCandASoftEnergyEnvCfg_PLAY,
    PrintpupperCandBFilteredSmoothEnvCfg,
    PrintpupperCandBFilteredSmoothEnvCfg_PLAY,
    PrintpupperCandCTrotClockEnvCfg,
    PrintpupperCandCTrotClockEnvCfg_PLAY,
)
from .rough_candidates_env_cfg import (
    PrintpupperCandBRoughEnvCfg,
    PrintpupperCandBRoughEnvCfg_PLAY,
    PrintpupperCandCRoughEnvCfg,
    PrintpupperCandCRoughEnvCfg_PLAY,
)

_TASKS = [
    (
        "Printpupper-Stage0-Oracle-v0",
        PrintpupperStage0OracleEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage0PPORunnerCfg",
    ),
    (
        "Printpupper-Stage0-Oracle-Play-v0",
        PrintpupperStage0OracleEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage0PPORunnerCfg",
    ),
    (
        "Printpupper-Stage1-ImuOnly-v0",
        PrintpupperStage1ImuOnlyEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage1PPORunnerCfg",
    ),
    (
        "Printpupper-Stage1-ImuOnly-Play-v0",
        PrintpupperStage1ImuOnlyEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage1PPORunnerCfg",
    ),
    (
        "Printpupper-Stage2-SlipDR-v0",
        PrintpupperStage2SlipDREnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage2PPORunnerCfg",
    ),
    (
        "Printpupper-Stage2-SlipDR-Play-v0",
        PrintpupperStage2SlipDREnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage2PPORunnerCfg",
    ),
    (
        "Printpupper-Stage3-Sim2Real-v0",
        PrintpupperStage3Sim2RealEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage3PPORunnerCfg",
    ),
    (
        "Printpupper-Stage3-Sim2Real-Play-v0",
        PrintpupperStage3Sim2RealEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperStage3PPORunnerCfg",
    ),
    (
        "Printpupper-CandA-SoftEnergy-v0",
        PrintpupperCandASoftEnergyEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandAPPORunnerCfg",
    ),
    (
        "Printpupper-CandA-SoftEnergy-Play-v0",
        PrintpupperCandASoftEnergyEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandAPPORunnerCfg",
    ),
    (
        "Printpupper-CandB-FilteredSmooth-v0",
        PrintpupperCandBFilteredSmoothEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandBPPORunnerCfg",
    ),
    (
        "Printpupper-CandB-FilteredSmooth-Play-v0",
        PrintpupperCandBFilteredSmoothEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandBPPORunnerCfg",
    ),
    (
        "Printpupper-CandC-TrotClock-v0",
        PrintpupperCandCTrotClockEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandCPPORunnerCfg",
    ),
    (
        "Printpupper-CandC-TrotClock-Play-v0",
        PrintpupperCandCTrotClockEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandCPPORunnerCfg",
    ),
    (
        "Printpupper-CandB-Rough-v0",
        PrintpupperCandBRoughEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandBRoughPPORunnerCfg",
    ),
    (
        "Printpupper-CandB-Rough-Play-v0",
        PrintpupperCandBRoughEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandBRoughPPORunnerCfg",
    ),
    (
        "Printpupper-CandC-Rough-v0",
        PrintpupperCandCRoughEnvCfg,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandCRoughPPORunnerCfg",
    ),
    (
        "Printpupper-CandC-Rough-Play-v0",
        PrintpupperCandCRoughEnvCfg_PLAY,
        f"{agents.__name__}.rsl_rl_ppo_cfg:PrintpupperCandCRoughPPORunnerCfg",
    ),
]

for _id, _env_cfg, _ppo_cfg in _TASKS:
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": _env_cfg,
            "rsl_rl_cfg_entry_point": _ppo_cfg,
        },
    )
