"""Portable pipeline schema, YAML inheritance (``extends:``), ``--set`` overrides, and runtime environment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import yaml

from codescaff.rl.recipe import ALL_TEACHER_PRESETS, DEFAULT_PRESET, apply_teacher_preset

PIPELINE_STAGES: tuple[str, ...] = (
    "stage0_5_gap",
    "stage1_teacher",
    "stage2_demos",
    "stage3_bc",
    "stage4_dagger",
    "stage5_eval",
)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _load_yaml_with_extends(path: Path, _seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    seen = _seen if _seen is not None else set()
    if resolved in seen:
        raise ValueError(f"Circular YAML extends detected at {resolved}")
    seen.add(resolved)
    if not resolved.is_file():
        raise FileNotFoundError(f"Config YAML not found: {resolved}")
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config YAML {resolved} must be a mapping, got {type(raw).__name__}")

    merged: dict[str, Any] = {}
    extends = raw.get("extends")
    if extends:
        parents = [extends] if isinstance(extends, str) else list(extends)
        for p in parents:
            parent_path = Path(p)
            if not parent_path.is_absolute():
                parent_path = (resolved.parent / parent_path).resolve()
            merged = _deep_merge(merged, _load_yaml_with_extends(parent_path, seen))

    body = {k: v for k, v in raw.items() if k != "extends"}
    return _deep_merge(merged, body)


def apply_dotted_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply ``key.subkey=value`` CLI overrides with YAML value parsing."""
    out = deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}: expected 'key.path=value'")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid --set override {item!r}: empty key path")
        val = yaml.safe_load(raw_val)
        cur = out
        for p in parts[:-1]:
            nxt = cur.get(p)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[p] = nxt
            cur = nxt
        cur[parts[-1]] = val
    return out


@dataclass
class RuntimeEnv:
    """Portable execution environment configuration (auto-detected, zero hardcoded paths)."""

    name: str = "local"
    backend: str = "local"  # "local" or "slurm"
    python_bin: str = ""
    device: str = "auto"
    num_gpus: int = 0
    work_dir: str = "./runs"
    slurm_partition: str = ""
    slurm_submit_cmd: tuple[str, ...] = ("sbatch",)
    slurm_account: str = ""
    extra_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def detect_local(cls, work_dir: str | Path = "./runs") -> "RuntimeEnv":
        num_gpus = 0
        try:
            import torch

            if torch.cuda.is_available():
                num_gpus = int(torch.cuda.device_count())
        except Exception:
            num_gpus = 0
        return cls(
            name="local",
            backend="local",
            python_bin=sys.executable,
            device="cuda" if num_gpus > 0 else "cpu",
            num_gpus=num_gpus,
            work_dir=str(work_dir),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RuntimeEnv":
        raw = _load_yaml_with_extends(Path(path))
        backend = str(raw.get("backend", "local"))
        if backend not in ("local", "slurm"):
            raise ValueError(f"Unsupported backend {backend!r} in {path}; expected 'local' or 'slurm'")
        py = str(raw.get("python_bin") or sys.executable)
        num_gpus = raw.get("num_gpus")
        if num_gpus is None:
            num_gpus = cls.detect_local().num_gpus
        submit_raw = raw.get("slurm_submit_cmd", ["sbatch"])
        submit_cmd = (submit_raw,) if isinstance(submit_raw, str) else tuple(str(x) for x in submit_raw)
        return cls(
            name=str(raw.get("name", Path(path).stem)),
            backend=backend,
            python_bin=py,
            device=str(raw.get("device", "auto")),
            num_gpus=int(num_gpus),
            work_dir=str(raw.get("work_dir", "./runs")),
            slurm_partition=str(raw.get("slurm_partition", "")),
            slurm_submit_cmd=submit_cmd,
            slurm_account=str(raw.get("slurm_account", "")),
            extra_env={str(k): str(v) for k, v in (raw.get("extra_env") or {}).items()},
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["slurm_submit_cmd"] = list(self.slurm_submit_cmd)
        return d


@dataclass
class PipelineSpec:
    """Resolved, robot-agnostic CodeScaff pipeline specification."""

    task: dict[str, Any] = field(default_factory=dict)
    robot: dict[str, Any] = field(default_factory=dict)
    gap: dict[str, Any] = field(default_factory=dict)
    teacher: dict[str, Any] = field(default_factory=dict)
    demos: dict[str, Any] = field(default_factory=dict)
    student: dict[str, Any] = field(default_factory=dict)
    dagger: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        preset: str | None = None,
        robot_override: str | Path | None = None,
        set_overrides: Sequence[str] = (),
    ) -> "PipelineSpec":
        resolved = Path(path).resolve()
        raw = _load_yaml_with_extends(resolved)

        teacher_raw = dict(raw.get("teacher") or {})
        chosen_preset = preset or str(teacher_raw.get("preset") or DEFAULT_PRESET)
        if chosen_preset not in ALL_TEACHER_PRESETS:
            raise ValueError(
                f"Unknown teacher preset {chosen_preset!r}; expected one of {sorted(ALL_TEACHER_PRESETS)}"
            )
        raw["teacher"] = apply_teacher_preset(
            teacher_raw,
            chosen_preset,
            force_preset=(preset is not None or chosen_preset != DEFAULT_PRESET),
        )
        if set_overrides:
            raw = apply_dotted_overrides(raw, set_overrides)
        teacher_resolved = dict(raw.get("teacher") or {})

        robot_raw = dict(raw.get("robot") or {})
        if robot_override is not None:
            robot_raw["profile"] = str(Path(robot_override).resolve())
        elif robot_raw.get("profile"):
            p = Path(str(robot_raw["profile"]))
            if not p.is_absolute():
                robot_raw["profile"] = str((resolved.parent / p).resolve())

        return cls(
            task=dict(raw.get("task") or {}),
            robot=robot_raw,
            gap=dict(raw.get("gap") or {}),
            teacher=teacher_resolved,
            demos=dict(raw.get("demos") or {}),
            student=dict(raw.get("student") or {}),
            dagger=dict(raw.get("dagger") or {}),
            eval=dict(raw.get("eval") or {}),
            source_path=str(resolved),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": deepcopy(self.task),
            "robot": deepcopy(self.robot),
            "gap": deepcopy(self.gap),
            "teacher": deepcopy(self.teacher),
            "demos": deepcopy(self.demos),
            "student": deepcopy(self.student),
            "dagger": deepcopy(self.dagger),
            "eval": deepcopy(self.eval),
        }
