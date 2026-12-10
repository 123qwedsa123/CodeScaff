"""Zero-GPU catalog inspection (``list`` & ``show-config``) for CodeScaff."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from codescaff.pipeline.schema import PIPELINE_STAGES, PipelineSpec, RuntimeEnv
from codescaff.rl.recipe import ALL_TEACHER_PRESETS, preset_delta, preset_family, preset_parent

CATALOG_SECTIONS: tuple[str, ...] = ("robots", "presets", "envs", "stages")
SHOW_CONFIG_SECTIONS: tuple[str, ...] = ("task", "robot", "gap", "teacher", "demos", "student", "dagger", "eval")


def default_configs_dir() -> Path:
    """Resolve the repository's ``configs/`` directory relative to the package root."""
    pkg_root = Path(__file__).resolve().parents[2]
    return pkg_root / "configs"


def build_catalog(configs_dir: Path | None = None) -> dict[str, Any]:
    """Build a structured, zero-GPU catalog of robots, presets, envs, and pipeline stages."""
    cfg_root = Path(configs_dir) if configs_dir is not None else default_configs_dir()

    robots: list[dict[str, Any]] = []
    robots_dir = cfg_root / "robots"
    if robots_dir.is_dir():
        for p in sorted(robots_dir.glob("*.yaml")):
            try:
                raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
                if not isinstance(raw, Mapping):
                    raise ValueError("robot YAML must be a mapping")
                robots.append(
                    {
                        "robot_id": str(raw.get("robot_id", p.stem)),
                        "path": str(p),
                        "description": str(raw.get("description", "")),
                        "num_joints": len(raw.get("joints") or []),
                        "num_cameras": len(raw.get("cameras") or []),
                    }
                )
            except Exception as exc:
                robots.append({"robot_id": p.stem, "path": str(p), "error": str(exc)})

    presets: list[dict[str, Any]] = []
    for name in ALL_TEACHER_PRESETS:
        presets.append(
            {
                "name": name,
                "family": preset_family(name),
                "parent": preset_parent(name),
                "delta": preset_delta(name),
            }
        )

    envs: list[dict[str, Any]] = []
    envs_dir = cfg_root / "envs"
    if envs_dir.is_dir():
        for p in sorted(envs_dir.glob("*.yaml")):
            try:
                e = RuntimeEnv.from_yaml(p)
                envs.append({"name": e.name, "backend": e.backend, "path": str(p)})
            except Exception as exc:
                envs.append({"name": p.stem, "path": str(p), "error": str(exc)})

    stages = [
        {"name": s, "index": idx}
        for idx, s in enumerate(PIPELINE_STAGES)
    ]

    return {
        "robots": robots,
        "presets": presets,
        "envs": envs,
        "stages": stages,
    }


def format_catalog_text(catalog: Mapping[str, Any], section: str = "all") -> str:
    """Format the catalog into readable aligned text with dynamically derived widths."""
    chosen = list(CATALOG_SECTIONS) if section == "all" else [section]
    lines: list[str] = []

    if "robots" in chosen:
        lines.append("=== Robot Templates ===")
        rows = catalog.get("robots") or []
        w_id = max([len(str(r.get("robot_id", ""))) for r in rows] + [8])
        for r in rows:
            if "error" in r:
                lines.append(f"  {r['robot_id']:<{w_id}}  ERROR: {r['error']}")
            else:
                lines.append(
                    f"  {r['robot_id']:<{w_id}}  joints={r['num_joints']:<2d}  "
                    f"cameras={r['num_cameras']:<2d}  {r['description']}"
                )
        lines.append("")

    if "presets" in chosen:
        lines.append("=== Teacher Presets ===")
        rows = catalog.get("presets") or []
        w_name = max([len(str(p["name"])) for p in rows] + [10])
        for p in rows:
            delta = p.get("delta") or {}
            if p.get("parent") is None:
                desc = "base recipe" if p["family"] == "unified_base" else "previous base recipe"
            else:
                desc = f"vs {p['parent']}: " + ", ".join(f"{k}={v}" for k, v in sorted(delta.items()))
            lines.append(f"  {p['name']:<{w_name}}  [{p['family']}]  {desc}")
        lines.append("")

    if "envs" in chosen:
        lines.append("=== Runtime Environments ===")
        rows = catalog.get("envs") or []
        w_name = max([len(str(e["name"])) for e in rows] + [8])
        for e in rows:
            if "error" in e:
                lines.append(f"  {e['name']:<{w_name}}  ERROR: {e['error']}")
            else:
                lines.append(f"  {e['name']:<{w_name}}  backend={e['backend']}  ({e['path']})")
        lines.append("")

    if "stages" in chosen:
        lines.append("=== Pipeline Stages ===")
        for s in catalog.get("stages") or []:
            lines.append(f"  [{s['index']}] {s['name']}")
        lines.append("")

    return "\n".join(lines).rstrip()


def build_show_config(
    task_path: str | Path,
    *,
    preset: str | None = None,
    robot_override: str | Path | None = None,
    set_overrides: Sequence[str] = (),
    section: str = "all",
) -> dict[str, Any]:
    """Resolve a full ``PipelineSpec`` (with inheritance, preset, and ``--set`` overrides)."""
    spec = PipelineSpec.from_yaml(
        task_path,
        preset=preset,
        robot_override=robot_override,
        set_overrides=set_overrides,
    )
    full = spec.to_dict()
    if section == "all":
        return full
    if section not in SHOW_CONFIG_SECTIONS:
        raise ValueError(f"Unknown section {section!r}; expected 'all' or one of {SHOW_CONFIG_SECTIONS}")
    return {section: full[section]}
