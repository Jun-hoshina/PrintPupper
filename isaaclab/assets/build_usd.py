#!/usr/bin/env python3
"""Convert printpupper_clean.urdf to USD and connect closed-loop linkages directly.

Key improvements over legacy printpupper4/import_urdf.py:
  - NO dummy links (*_closed_*_link_1) and NO artificial 50g x 8 = 400g mass overrides.
  - NO 1e-6 zero-inertia hack.
  - Connects calf_link and lowerknee_link directly using exact localPos0 / localPos1
    extracted from CAD geometry (0.000 mm closure error).
  - Verifies world-space anchor coincidence in the generated USD stage before saving.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_USER_TMP = Path(f"/tmp/isaaclab_tmp_{os.getuid()}")
_USER_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_USER_TMP))

from isaaclab.app import AppLauncher

ASSETS_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="Build clean closed-loop PrintPupper USD from URDF.")
parser.add_argument("--urdf", type=Path, default=ASSETS_DIR / "printpupper_clean.urdf", help="Input URDF path.")
parser.add_argument("--params", type=Path, default=ASSETS_DIR / "robot_params.yaml", help="Robot params YAML.")
parser.add_argument("--output", type=Path, default=ASSETS_DIR / "printpupper_clean.usd", help="Output USD path.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app
import omni.kit.commands
import yaml

_ext_mgr = omni.kit.app.get_app().get_extension_manager()
if not _ext_mgr.is_extension_enabled("isaacsim.asset.importer.urdf"):
    _ext_mgr.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)

from isaacsim.asset.importer.urdf import _urdf
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

URDF_PATH = args_cli.urdf
ANCHORS_JSON = ASSETS_DIR / "closed_loop_anchors.json"
PARAMS_YAML = args_cli.params
USD_PATH = args_cli.output


def _find_link_prim(stage: Usd.Stage, link_name: str) -> Usd.Prim:
    matches = [p for p in stage.Traverse() if p.GetName() == link_name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 prim named '{link_name}', found {len(matches)}: {[str(m.GetPath()) for m in matches]}")
    return matches[0]


def main() -> None:
    with PARAMS_YAML.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["robot"]
    with ANCHORS_JSON.open("r", encoding="utf-8") as f:
        anchors = json.load(f)

    import_config = _urdf.ImportConfig()
    import_config.merge_fixed_joints = True
    import_config.fix_base = False
    import_config.import_inertia_tensor = True
    import_config.make_default_prim = True
    import_config.create_physics_scene = False
    import_config.self_collision = False

    print(f"[INFO] Importing clean URDF: {URDF_PATH}")
    omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(URDF_PATH),
        import_config=import_config,
        dest_path=str(USD_PATH),
    )

    stage = Usd.Stage.Open(str(USD_PATH))
    default_prim = stage.GetDefaultPrim()
    robot_root = str(default_prim.GetPath())
    print(f"[INFO] Default prim: {robot_root}")

    # CRITICAL: URDF importer defaults to "acceleration" drive where torque scales with link inertia.
    # Switching all revolute drives to "force" ensures ImplicitActuatorCfg stiffness/damping/effort_limit
    # operate in true physical torque units (Nm/rad, Nm*s/rad, Nm) without needing dummy mass or huge armature.
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            drive_api = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive_api.CreateTypeAttr().Set("force")
            jname = prim.GetName()
            if "_lowerknee_" in jname or "_calf_" in jname:
                drive_api.CreateStiffnessAttr().Set(0.0)
                drive_api.CreateDampingAttr().Set(0.0)
                drive_api.CreateMaxForceAttr().Set(0.0)

    loop_cfg = params["closed_loop"]
    joint_type = loop_cfg.get("joint_type", "spherical").lower()
    enable_proj = bool(loop_cfg.get("enable_projection", True))
    proj_tol = float(loop_cfg.get("projection_linear_tolerance", 0.0001))

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    for leg, info in anchors.items():
        prim0 = _find_link_prim(stage, info["body0"])
        prim1 = _find_link_prim(stage, info["body1"])
        pos0 = Gf.Vec3f(*[float(v) for v in info["local_pos0"]])
        pos1 = Gf.Vec3f(*[float(v) for v in info["local_pos1"]])

        # Verify world-space coincidence of localPos0 and localPos1 in the imported USD
        tf0 = xform_cache.GetLocalToWorldTransform(prim0)
        tf1 = xform_cache.GetLocalToWorldTransform(prim1)
        w0 = tf0.Transform(Gf.Vec3d(pos0[0], pos0[1], pos0[2]))
        w1 = tf1.Transform(Gf.Vec3d(pos1[0], pos1[1], pos1[2]))
        err_mm = (w0 - w1).GetLength() * 1000.0
        print(
            f"[INFO] ClosedLoop_{leg}: {prim0.GetPath()} localPos0={tuple(round(v, 5) for v in pos0)} <-> "
            f"{prim1.GetPath()} localPos1={tuple(round(v, 5) for v in pos1)} | USD world gap = {err_mm:.4f} mm"
        )
        if err_mm > 0.2:
            raise RuntimeError(f"USD closed-loop anchor mismatch on {leg}: {err_mm:.4f} mm")

        joint_path = f"{robot_root}/ClosedLoop_{leg}"
        if joint_type == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
            joint.CreateAxisAttr("Y")
        else:
            joint = UsdPhysics.SphericalJoint.Define(stage, joint_path)

        joint.CreateBody0Rel().SetTargets([prim0.GetPath()])
        joint.CreateBody1Rel().SetTargets([prim1.GetPath()])
        joint.CreateLocalPos0Attr().Set(pos0)
        joint.CreateLocalPos1Attr().Set(pos1)
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

        # Exclude loop-closing joint from reduced-coordinate articulation tree
        jprim = joint.GetPrim()
        PhysxSchema.PhysxJointAPI.Apply(jprim)
        jprim.CreateAttribute("physics:excludeFromArticulation", Sdf.ValueTypeNames.Bool, True).Set(True)
        jprim.CreateAttribute("physxJoint:enableProjection", Sdf.ValueTypeNames.Bool, True).Set(enable_proj)
        jprim.CreateAttribute("physxJoint:projectionLinearTolerance", Sdf.ValueTypeNames.Float, True).Set(proj_tol)

    # Sanity-check total mass directly from USD MassAPIs
    total_mass = 0.0
    body_count = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if m is not None:
                total_mass += float(m)
                body_count += 1
        assert "_closed_" not in prim.GetName(), f"Dummy prim unexpectedly present: {prim.GetPath()}"

    print(f"[INFO] USD bodies with MassAPI: {body_count}, total mass: {total_mass * 1000:.2f} g")
    assert abs(total_mass - float(params["total_mass_target_kg"])) < 0.002, (
        f"Total USD mass mismatch: {total_mass:.4f} vs {params['total_mass_target_kg']}"
    )

    stage.Save()
    print(f"[SUCCESS] Clean closed-loop USD saved to: {USD_PATH}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    if args_cli.headless:
        os._exit(0)
    simulation_app.close()
