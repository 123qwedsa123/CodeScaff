"""Unified command-line interface for CodeScaff (``python -m codescaff`` / ``codescaff``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import yaml

from codescaff.pipeline.catalog import (
    CATALOG_SECTIONS,
    SHOW_CONFIG_SECTIONS,
    build_catalog,
    build_show_config,
    format_catalog_text,
)
from codescaff.pipeline.doctor import run_doctor
from codescaff.robot.profile import load_robot_profile, profile_fingerprint
from codescaff.robot.urdf_audit import audit_robot_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codescaff",
        description="CodeScaff: Robot-agnostic Graph-as-Policy -> FlashRFCL -> Visual BC & DAgger.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List available robot templates, teacher presets, envs, and stages.")
    p_list.add_argument("--section", choices=("all", *CATALOG_SECTIONS), default="all")
    p_list.add_argument("--configs-dir", type=Path, default=None)
    p_list.add_argument("--json", action="store_true", dest="as_json")

    # show-config
    p_show = sub.add_parser("show-config", help="Resolve a task YAML with inheritance, preset, and overrides.")
    p_show.add_argument("--task", type=Path, required=True)
    p_show.add_argument("--preset", type=str, default=None)
    p_show.add_argument("--robot", type=Path, default=None)
    p_show.add_argument("--set", action="append", default=[], dest="overrides")
    p_show.add_argument("--section", choices=("all", *SHOW_CONFIG_SECTIONS), default="all")
    p_show.add_argument("--json", action="store_true", dest="as_json")

    # doctor
    p_doc = sub.add_parser("doctor", help="Run preflight diagnostics for Python, GPU, MuJoCo, Slurm, and robot models.")
    p_doc.add_argument("--env", type=Path, default=None)
    p_doc.add_argument("--robot", type=Path, default=None)
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    # robot-info
    p_ri = sub.add_parser("robot-info", help="Inspect a RobotProfile YAML and print its canonical summary.")
    p_ri.add_argument("--robot", type=Path, required=True)
    p_ri.add_argument("--json", action="store_true", dest="as_json")

    # audit-urdf
    p_aud = sub.add_parser("audit-urdf", help="Audit a RobotProfile's URDF/MJCF model for MuJoCo & mesh readiness.")
    p_aud.add_argument("--robot", type=Path, required=True)
    p_aud.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "list":
            cat = build_catalog(args.configs_dir)
            if args.as_json:
                payload = cat if args.section == "all" else {args.section: cat[args.section]}
                print(json.dumps(payload, indent=2))
            else:
                print(format_catalog_text(cat, section=args.section))
            return 0

        if args.command == "show-config":
            resolved = build_show_config(
                args.task,
                preset=args.preset,
                robot_override=args.robot,
                set_overrides=args.overrides,
                section=args.section,
            )
            if args.as_json:
                print(json.dumps(resolved, indent=2))
            else:
                print(yaml.safe_dump(resolved, sort_keys=False))
            return 0

        if args.command == "doctor":
            report = run_doctor(env_yaml=args.env, robot_yaml=args.robot)
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(report.format_text())
            return 0 if report.ok else 2

        if args.command == "robot-info":
            prof = load_robot_profile(args.robot)
            info = {
                "robot_id": prof.robot_id,
                "fingerprint": profile_fingerprint(prof),
                "description": prof.description,
                "physics_model": str(prof.assets.physics_model),
                "action_dim": prof.action_dim,
                "actuated_joints": [j.name for j in prof.actuated_joints],
                "locked_joints": [j.name for j in prof.locked_joints],
                "cameras": [
                    {"name": c.name, "role": c.effective_role, "width": c.width, "height": c.height}
                    for c in prof.cameras
                ],
                "action_mode": prof.action_space.mode,
                "control_hz": prof.action_space.control_hz,
            }
            if args.as_json:
                print(json.dumps(info, indent=2))
            else:
                print(yaml.safe_dump(info, sort_keys=False))
            return 0

        if args.command == "audit-urdf":
            prof = load_robot_profile(args.robot)
            report = audit_robot_model(prof)
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2))
            else:
                print(report.format_text())
            return 0 if report.ok else 2

    except (FileNotFoundError, ValueError, KeyError, RuntimeError, OSError, yaml.YAMLError) as exc:
        if getattr(args, "as_json", False):
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
