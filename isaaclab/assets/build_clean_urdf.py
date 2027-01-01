#!/usr/bin/env python3
"""Generate a clean URDF for PrintPupper v0.2 Sim2Real.

Eliminates the legacy workaround artifacts:
  - Removes all 8 dummy closed-loop marker links (*_closed_leg_link_1, *_closed_knee_link_1)
    and their fixed joints, removing both the artificial 50g x 8 = 400g dummy mass and
    the 1e-6 zero-inertia hack.
  - Extracts exact closed-loop anchor coordinates on calf_link and lowerknee_link
    into closed_loop_anchors.json so USD can connect them directly via localPos0/localPos1.
  - Scales link masses & inertia tensors to match the measured 1719 g robot mass.
  - Converts continuous joints to revolute joints with realistic mechanical limits.
  - Rewrites mesh paths to local relative paths (meshes/*.stl).
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml

ASSETS_DIR = Path(__file__).resolve().parent
SOURCE_URDF = ASSETS_DIR / "printpupper_source.urdf"
DEFAULT_PARAMS_YAML = ASSETS_DIR / "robot_params.yaml"
DEFAULT_OUTPUT_URDF = ASSETS_DIR / "printpupper_clean.urdf"
ANCHORS_JSON = ASSETS_DIR / "closed_loop_anchors.json"

LEGS = ("fl", "fr", "bl", "br")


def _parse_xyz(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.strip().split()], dtype=np.float64)


def _format_xyz(vec: np.ndarray) -> str:
    return f"{vec[0]:.6f} {vec[1]:.6f} {vec[2]:.6f}"


def _box_inertia_com(mass: float, dx: float, dy: float, dz: float) -> np.ndarray:
    """3x3 inertia tensor [kg*m^2] of a uniform solid cuboid (dx, dy, dz) about its own CoM."""
    return np.diag(
        [
            mass * (dy * dy + dz * dz) / 12.0,
            mass * (dx * dx + dz * dz) / 12.0,
            mass * (dx * dx + dy * dy) / 12.0,
        ]
    )


def _compose_parallel_axis(
    shell_mass: float,
    shell_com: np.ndarray,
    shell_inertia: np.ndarray,
    sub_boxes: list[dict],
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Combine a 3D-printed CAD shell with rigid sub-component boxes via exact 3D parallel-axis theorem."""
    if shell_mass <= 0.001:
        raise ValueError(f"Remaining shell mass too small: {shell_mass:.4f} kg")
    parts = [(shell_mass, shell_com, shell_inertia)]
    for comp in sub_boxes:
        m = float(comp["mass_kg"])
        pos = np.array(comp["pos_m"], dtype=np.float64)
        dx, dy, dz = [float(v) for v in comp["box_m"]]
        parts.append((m, pos, _box_inertia_com(m, dx, dy, dz)))

    total_m = sum(m for m, _, _ in parts)
    com = sum(m * p for m, p, _ in parts) / total_m
    eye3 = np.eye(3, dtype=np.float64)
    inertia = np.zeros((3, 3), dtype=np.float64)
    for m, p, I_c in parts:
        r = p - com
        inertia += I_c + m * (float(np.dot(r, r)) * eye3 - np.outer(r, r))
    return total_m, com, inertia


def _verify_positive_definite_inertia(link_name: str, inertia_el: ET.Element) -> None:
    ixx = float(inertia_el.get("ixx", "0"))
    iyy = float(inertia_el.get("iyy", "0"))
    izz = float(inertia_el.get("izz", "0"))
    ixy = float(inertia_el.get("ixy", "0"))
    ixz = float(inertia_el.get("ixz", "0"))
    iyz = float(inertia_el.get("iyz", "0"))
    mat = np.array(
        [
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(mat)
    if np.any(eigvals <= 0.0):
        raise ValueError(f"Non-positive-definite inertia on {link_name}: eigvals={eigvals}")


def _joint_category(joint_name: str) -> str:
    for cat in ("shoulder", "thigh", "upperknee", "lowerknee", "calf"):
        if f"_{cat}_joint" in joint_name:
            return cat
    raise ValueError(f"Unknown joint category for {joint_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean PrintPupper URDF.")
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS_YAML, help="Robot params YAML.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_URDF, help="Output URDF path.")
    args = parser.parse_args()

    with args.params.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["robot"]

    tree = ET.parse(SOURCE_URDF)
    root = tree.getroot()
    root.set("name", params["name"])

    # 1. Extract closed-loop anchors BEFORE removing dummy joints/links
    anchors: Dict[str, Dict[str, object]] = {leg: {} for leg in LEGS}
    dummy_links = set()
    dummy_joints = []

    # Build kinematic parent map to verify 0.000 mm closure at zero pose
    parent_map: Dict[str, Tuple[str, np.ndarray]] = {}
    for joint in root.findall("joint"):
        p = joint.find("parent").get("link")
        c = joint.find("child").get("link")
        xyz = _parse_xyz(joint.find("origin").get("xyz"))
        parent_map[c] = (p, xyz)

    def world_pos(link_name: str) -> np.ndarray:
        pos = np.zeros(3, dtype=np.float64)
        cur = link_name
        while cur in parent_map:
            p, xyz = parent_map[cur]
            pos += xyz
            cur = p
        return pos

    for joint in list(root.findall("joint")):
        jname = joint.get("name", "")
        if "_closed_" in jname:
            parent_link = joint.find("parent").get("link")
            child_link = joint.find("child").get("link")
            xyz = _parse_xyz(joint.find("origin").get("xyz"))
            leg = jname.split("_")[0]
            if "_closed_leg_joint" in jname:
                anchors[leg]["body0"] = parent_link
                anchors[leg]["local_pos0"] = xyz.tolist()
                anchors[leg]["world_pos0"] = world_pos(child_link).tolist()
            elif "_closed_knee_joint" in jname:
                anchors[leg]["body1"] = parent_link
                anchors[leg]["local_pos1"] = xyz.tolist()
                anchors[leg]["world_pos1"] = world_pos(child_link).tolist()
            dummy_links.add(child_link)
            dummy_joints.append(joint)

    # Verify closed-loop geometric closure
    for leg in LEGS:
        w0 = np.array(anchors[leg]["world_pos0"])
        w1 = np.array(anchors[leg]["world_pos1"])
        gap_mm = float(np.linalg.norm(w0 - w1) * 1000.0)
        anchors[leg]["closure_gap_mm"] = gap_mm
        if gap_mm > 0.1:
            raise RuntimeError(f"Unexpected closed-loop gap on {leg}: {gap_mm:.4f} mm")

    # Remove dummy joints and dummy links
    for joint in dummy_joints:
        root.remove(joint)
    for link in list(root.findall("link")):
        if link.get("name") in dummy_links:
            root.remove(link)

    assert len(dummy_links) == 8, f"Expected 8 dummy links, removed {len(dummy_links)}"

    # 2. Rewrite mesh paths to local relative paths & apply mass distribution
    overrides: Dict[str, float] = params.get("link_mass_overrides_kg", {})
    target_total = float(params["total_mass_target_kg"])
    base_com = params.get("base_com_offset_m", None)

    non_base_mass = 0.0
    links_by_name: Dict[str, ET.Element] = {}
    for link in root.findall("link"):
        lname = link.get("name")
        links_by_name[lname] = link
        # Rewrite mesh filenames
        for mesh in link.iter("mesh"):
            fn = mesh.get("filename", "")
            stl_name = Path(fn).name
            mesh_file = ASSETS_DIR / "meshes" / stl_name
            if not mesh_file.is_file():
                raise FileNotFoundError(f"Missing mesh file: {mesh_file}")
            mesh.set("filename", f"meshes/{stl_name}")

        if lname != "base_link":
            m_el = link.find("inertial/mass")
            old_m = float(m_el.get("value"))
            new_m = float(overrides.get(lname, old_m))
            non_base_mass += new_m

    base_new_mass = target_total - non_base_mass
    if base_new_mass <= 0.1:
        raise ValueError(f"Invalid base_link mass {base_new_mass:.4f} kg (non_base={non_base_mass:.4f})")

    # Apply new masses and inertia tensors (either exact component-based parallel-axis or legacy uniform scaling)
    comp_cfg: Dict[str, dict] = params.get("component_inertia", {})
    total_mass_check = 0.0
    print(f"{'Link':25s} | {'Old (g)':>9s} | {'New (g)':>9s} | {'Mode':>10s} | {'CoM (mm)':>24s} | {'Diag I (kg*cm^2)'}")
    print("-" * 115)
    for lname, link in links_by_name.items():
        inertial = link.find("inertial")
        m_el = inertial.find("mass")
        i_el = inertial.find("inertia")
        orig_el = inertial.find("origin")
        old_m = float(m_el.get("value"))
        old_com = _parse_xyz(orig_el.get("xyz", "0 0 0"))
        old_I = np.array(
            [
                [float(i_el.get("ixx", "0")), float(i_el.get("ixy", "0")), float(i_el.get("ixz", "0"))],
                [float(i_el.get("ixy", "0")), float(i_el.get("iyy", "0")), float(i_el.get("iyz", "0"))],
                [float(i_el.get("ixz", "0")), float(i_el.get("iyz", "0")), float(i_el.get("izz", "0"))],
            ],
            dtype=np.float64,
        )
        new_m = base_new_mass if lname == "base_link" else float(overrides.get(lname, old_m))

        if lname in comp_cfg:
            boxes = comp_cfg[lname].get("boxes", [])
            fixed_m = sum(float(c["mass_kg"]) for c in boxes)
            shell_m = new_m - fixed_m
            shell_I = old_I * (shell_m / old_m)
            comp_m, new_com, new_I = _compose_parallel_axis(shell_m, old_com, shell_I, boxes)
            assert abs(comp_m - new_m) < 1e-6
            orig_el.set("xyz", _format_xyz(new_com))
            m_el.set("value", f"{new_m:.6f}")
            i_el.set("ixx", f"{new_I[0, 0]:.8g}")
            i_el.set("ixy", f"{new_I[0, 1]:.8g}")
            i_el.set("ixz", f"{new_I[0, 2]:.8g}")
            i_el.set("iyy", f"{new_I[1, 1]:.8g}")
            i_el.set("iyz", f"{new_I[1, 2]:.8g}")
            i_el.set("izz", f"{new_I[2, 2]:.8g}")
            mode_str = f"comp({len(boxes)})"
        else:
            if lname == "base_link" and base_com is not None:
                new_com = np.array(base_com, dtype=np.float64)
                orig_el.set("xyz", _format_xyz(new_com))
            else:
                new_com = old_com
            scale = new_m / old_m
            new_I = old_I * scale
            m_el.set("value", f"{new_m:.6f}")
            for attr in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                val = float(i_el.get(attr, "0")) * scale
                i_el.set(attr, f"{val:.8g}")
            mode_str = f"{scale:5.2f}x"

        _verify_positive_definite_inertia(lname, i_el)
        total_mass_check += new_m
        com_mm = new_com * 1000.0
        diag_cm2 = np.diag(new_I) * 1e4
        print(
            f"{lname:25s} | {old_m * 1000:9.2f} | {new_m * 1000:9.2f} | {mode_str:>10s} | "
            f"({com_mm[0]:+6.1f},{com_mm[1]:+6.1f},{com_mm[2]:+6.1f}) | "
            f"({diag_cm2[0]:6.2f}, {diag_cm2[1]:6.2f}, {diag_cm2[2]:6.2f})"
        )

    print("-" * 115)
    print(f"Total mass: {total_mass_check * 1000:.2f} g (target: {target_total * 1000:.2f} g)")
    assert abs(total_mass_check - target_total) < 1e-4

    # 3. Convert continuous joints to revolute joints with realistic limits
    jlimits = params["joint_limits_rad"]
    per_joint_limits = params.get("per_joint_limits_rad", {})
    effort_lim = float(params["servo"]["effort_limit_nm"])
    vel_lim = float(params["servo"]["velocity_limit_rad_s"])

    for joint in root.findall("joint"):
        jname = joint.get("name")
        cat = _joint_category(jname)
        lower, upper = per_joint_limits.get(jname, jlimits[cat])
        is_passive = cat in ("lowerknee", "calf")

        if joint.get("type") == "continuous":
            joint.set("type", "revolute")
        limit = joint.find("limit")
        if limit is None:
            limit = ET.SubElement(joint, "limit")
        limit.set("lower", f"{float(lower):.6f}")
        limit.set("upper", f"{float(upper):.6f}")
        limit.set("effort", "0.0" if is_passive else f"{effort_lim:.4f}")
        limit.set("velocity", "50.0" if is_passive else f"{vel_lim:.4f}")

    # Write clean URDF and anchor metadata
    ET.indent(tree, space="  ")
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    with ANCHORS_JSON.open("w", encoding="utf-8") as f:
        json.dump(anchors, f, indent=2)

    print(f"\nSaved clean URDF: {args.output}")
    print(f"Saved closed-loop anchors: {ANCHORS_JSON}")
    for leg in LEGS:
        a = anchors[leg]
        print(
            f"  {leg.upper()}: {a['body0']} {np.round(a['local_pos0'], 5)} <-> "
            f"{a['body1']} {np.round(a['local_pos1'], 5)} (gap={a['closure_gap_mm']:.4f} mm)"
        )


if __name__ == "__main__":
    main()
