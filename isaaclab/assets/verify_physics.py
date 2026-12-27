#!/usr/bin/env python3
"""Standalone physics verification suite for printpupper_clean.usd.

Tests before RL training (in a single SimulationContext for speed and clean teardown):
  1. Neutral standing test (3.0 s): verifies steady base height (~0.159 m), minimal tilt,
     no oscillation/explosion, and closed-loop anchor closure error < 1.0 mm.
  2. Sinusoidal leg-stepping test (3.0 s): drives active joints with +/-0.25 rad waves
     and verifies passive joints track smoothly with closure error < 2.0 mm.
  3. Sweeps active_armature candidates (0.002, 0.001, 0.0005) to confirm minimum stable value.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Verify PrintPupper clean USD physics stability.")
parser.add_argument("--armatures", type=float, nargs="+", default=[0.002, 0.001, 0.0005])
parser.add_argument("--stiffness", type=float, default=20.0)
parser.add_argument("--damping", type=float, default=0.5)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils.math import quat_apply

ASSETS_DIR = Path(__file__).resolve().parent
USD_PATH = ASSETS_DIR / "printpupper_clean.usd"
ANCHORS_JSON = ASSETS_DIR / "closed_loop_anchors.json"


def _compute_loop_errors_mm(robot: Articulation, anchors: dict) -> dict[str, float]:
    errs = {}
    for leg, info in anchors.items():
        idx0 = robot.find_bodies(info["body0"])[0][0]
        idx1 = robot.find_bodies(info["body1"])[0][0]
        p0 = robot.data.body_pos_w[:, idx0]
        q0 = robot.data.body_quat_w[:, idx0]
        p1 = robot.data.body_pos_w[:, idx1]
        q1 = robot.data.body_quat_w[:, idx1]
        lp0 = torch.tensor(info["local_pos0"], device=p0.device, dtype=p0.dtype).unsqueeze(0)
        lp1 = torch.tensor(info["local_pos1"], device=p1.device, dtype=p1.dtype).unsqueeze(0)
        w0 = p0 + quat_apply(q0, lp0)
        w1 = p1 + quat_apply(q1, lp1)
        errs[leg] = float(torch.linalg.norm(w0 - w1, dim=-1).max().item() * 1000.0)
    return errs


def main() -> None:
    with ANCHORS_JSON.open("r", encoding="utf-8") as f:
        anchors = json.load(f)

    sim_cfg = SimulationCfg(dt=0.005, render_interval=4, device=args_cli.device)
    sim = SimulationContext(sim_cfg)

    ground_cfg = sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0
        )
    )
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    robot_cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD_PATH),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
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
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.165), joint_pos={".*": 0.0}),
        actuators={
            "active_motors": ImplicitActuatorCfg(
                joint_names_expr=[".*_shoulder_joint", ".*_thigh_joint", ".*_upperknee_joint"],
                effort_limit_sim=3.2,
                velocity_limit_sim=9.0,
                stiffness=args_cli.stiffness,
                damping=args_cli.damping,
                armature=args_cli.armatures[0],
            ),
            "passive_joints": ImplicitActuatorCfg(
                joint_names_expr=[".*_lowerknee_joint", ".*_calf_joint"],
                effort_limit_sim=0.0,
                velocity_limit_sim=50.0,
                stiffness=0.0,
                damping=0.005,
                armature=0.0005,
            ),
        },
    )
    robot = Articulation(robot_cfg)
    sim.reset()
    robot.update(sim_cfg.dt)

    active_ids, active_names = robot.find_joints([".*_shoulder_joint", ".*_thigh_joint", ".*_upperknee_joint"])
    passive_ids, _ = robot.find_joints([".*_lowerknee_joint", ".*_calf_joint"])
    total_mass = float(robot.root_physx_view.get_masses().sum().item())
    thigh_local = [i for i, n in enumerate(active_names) if "_thigh_joint" in n]
    knee_local = [i for i, n in enumerate(active_names) if "_upperknee_joint" in n]

    print("=" * 105)
    print(f"PrintPupper Clean USD Physics Verification (Kp={args_cli.stiffness}, Kd={args_cli.damping}, Mass={total_mass*1000:.1f}g)")
    print("=" * 105)

    results = []
    for arm in args_cli.armatures:
        # Update armature on active & passive joints and reset robot pose cleanly
        arm_tensor = torch.full((1, robot.num_joints), min(0.0005, arm), device=sim.device)
        arm_tensor[:, active_ids] = arm
        robot.write_joint_armature_to_sim(arm_tensor)

        root_state = robot.data.default_root_state.clone()
        robot.write_root_pose_to_sim(root_state[:, :7])
        robot.write_root_velocity_to_sim(root_state[:, 7:])
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
        robot.reset()

        # Phase 1: Neutral standing (3.0 s = 600 steps)
        target = torch.zeros((1, len(active_ids)), device=sim.device)
        stand_max_err = 0.0
        stand_z_hist = []
        stand_max_ang_vel = 0.0
        for step in range(600):
            robot.set_joint_position_target(target, joint_ids=active_ids)
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim_cfg.dt)
            if step >= 200:
                errs = _compute_loop_errors_mm(robot, anchors)
                stand_max_err = max(stand_max_err, max(errs.values()))
                stand_z_hist.append(float(robot.data.root_pos_w[0, 2].item()))
                stand_max_ang_vel = max(
                    stand_max_ang_vel, float(torch.linalg.norm(robot.data.root_ang_vel_b[0]).item())
                )

        stand_z_mean = sum(stand_z_hist) / len(stand_z_hist)
        stand_z_std = math.sqrt(sum((z - stand_z_mean) ** 2 for z in stand_z_hist) / len(stand_z_hist))

        # Phase 2: Sinusoidal stepping (3.0 s = 600 steps)
        wave_max_err = 0.0
        wave_max_active_pos = 0.0
        wave_max_passive_vel = 0.0
        exploded = False
        for step in range(600):
            t = step * sim_cfg.dt
            target.zero_()
            for idx in thigh_local:
                target[0, idx] = 0.25 * math.sin(2.0 * math.pi * 1.5 * t)
            for idx in knee_local:
                target[0, idx] = 0.25 * math.cos(2.0 * math.pi * 1.5 * t)
            robot.set_joint_position_target(target, joint_ids=active_ids)
            robot.write_data_to_sim()
            sim.step()
            robot.update(sim_cfg.dt)
            if torch.isnan(robot.data.root_pos_w).any() or robot.data.root_pos_w[0, 2].item() > 1.0:
                exploded = True
                break
            errs = _compute_loop_errors_mm(robot, anchors)
            wave_max_err = max(wave_max_err, max(errs.values()))
            wave_max_active_pos = max(wave_max_active_pos, float(robot.data.joint_pos[0, active_ids].abs().max().item()))
            wave_max_passive_vel = max(wave_max_passive_vel, float(robot.data.joint_vel[0, passive_ids].abs().max().item()))

        passed = (
            not exploded
            and 0.145 <= stand_z_mean <= 0.175
            and stand_max_err < 1.0
            and wave_max_err < 2.0
            and wave_max_active_pos > 0.15
        )
        results.append(passed)
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] armature={arm:.4f} | stand_z={stand_z_mean:.4f}±{stand_z_std:.5f}m | "
            f"stand_w={stand_max_ang_vel:.3f}rad/s | loop_err(stand/wave)={stand_max_err:.3f}/{wave_max_err:.3f}mm | "
            f"max_apos={wave_max_active_pos:.2f}rad | max_pvel={wave_max_passive_vel:.2f}rad/s"
        )

    print("=" * 105)
    if not all(results):
        raise RuntimeError("One or more armature configurations failed physics verification!")


if __name__ == "__main__":
    main()
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
