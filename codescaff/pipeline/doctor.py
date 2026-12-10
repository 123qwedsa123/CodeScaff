"""Preflight environment & robot model diagnostics (``codescaff doctor``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from codescaff.pipeline.schema import RuntimeEnv
from codescaff.robot.profile import load_robot_profile
from codescaff.robot.urdf_audit import audit_robot_model


@dataclass(frozen=True)
class DoctorCheck:
    name: str
    status: str  # "pass" | "warn" | "fail"
    detail: str


@dataclass(frozen=True)
class DoctorReport:
    ok: bool
    checks: tuple[DoctorCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [asdict(c) for c in self.checks],
        }

    def format_text(self) -> str:
        header = "READY" if self.ok else "NOT READY"
        lines = [f"CodeScaff Doctor: {header}"]
        for c in self.checks:
            lines.append(f"  [{c.status.upper():4s}] {c.name}: {c.detail}")
        return "\n".join(lines)


def _check_import(module_name: str) -> DoctorCheck:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", "installed")
        return DoctorCheck(f"pkg.{module_name}", "pass", str(ver))
    except Exception as exc:
        return DoctorCheck(f"pkg.{module_name}", "fail", f"import failed: {exc}")


def run_doctor(
    *,
    env_yaml: str | Path | None = None,
    robot_yaml: str | Path | None = None,
) -> DoctorReport:
    """Run portable preflight checks for Python deps, GPU, MuJoCo GL, Slurm, and optional RobotProfile."""
    checks: list[DoctorCheck] = []
    checks.append(DoctorCheck("env.python", "pass", f"{sys.executable} ({sys.version.split()[0]})"))

    for mod in ("numpy", "scipy", "yaml", "torch", "mujoco"):
        checks.append(_check_import(mod))

    # PyTorch device check
    try:
        import torch

        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            checks.append(DoctorCheck("hw.cuda", "pass", f"{n} GPU(s) visible ({torch.cuda.get_device_name(0)})"))
        else:
            checks.append(DoctorCheck("hw.cuda", "warn", "CUDA unavailable; CPU execution will be used"))
    except Exception as exc:
        checks.append(DoctorCheck("hw.cuda", "warn", f"could not query CUDA: {exc}"))

    # MuJoCo offscreen GL check
    gl_backend = os.environ.get("MUJOCO_GL", "(auto)")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and gl_backend == "(auto)":
        checks.append(
            DoctorCheck("sim.mujoco_gl", "pass", "headless Linux detected; GenericMujocoEnv auto-selects MUJOCO_GL=egl")
        )
    else:
        checks.append(DoctorCheck("sim.mujoco_gl", "pass", f"MUJOCO_GL={gl_backend}"))

    # Optional env YAML & Slurm binary check
    if env_yaml is not None:
        try:
            env = RuntimeEnv.from_yaml(env_yaml)
            checks.append(DoctorCheck("env.config", "pass", f"loaded {env.name} (backend={env.backend})"))
            if env.backend == "slurm":
                submit_bin = env.slurm_submit_cmd[0] if env.slurm_submit_cmd else "sbatch"
                found = shutil.which(submit_bin) if "/" not in submit_bin else (submit_bin if Path(submit_bin).is_file() else None)
                if found:
                    checks.append(DoctorCheck("slurm.submit_cmd", "pass", f"{submit_bin} -> {found}"))
                else:
                    checks.append(DoctorCheck("slurm.submit_cmd", "fail", f"{submit_bin!r} not found on PATH"))
                queries = [q for q in ("sacct", "squeue", "scontrol") if shutil.which(q)]
                if queries:
                    checks.append(DoctorCheck("slurm.query_cmds", "pass", f"found: {', '.join(queries)}"))
                else:
                    checks.append(DoctorCheck("slurm.query_cmds", "fail", "none of sacct/squeue/scontrol found"))
        except Exception as exc:
            checks.append(DoctorCheck("env.config", "fail", str(exc)))

    # Optional RobotProfile + URDF/MJCF audit
    if robot_yaml is not None:
        try:
            prof = load_robot_profile(robot_yaml)
            checks.append(
                DoctorCheck(
                    "robot.profile",
                    "pass",
                    f"{prof.robot_id} ({prof.action_dim} actuated joints, {len(prof.cameras)} cameras)",
                )
            )
            audit = audit_robot_model(prof)
            if audit.ok:
                checks.append(DoctorCheck("robot.model_audit", "pass", f"all {len(audit.checks)} model checks passed"))
            else:
                failed = [c.name for c in audit.checks if not c.passed]
                checks.append(DoctorCheck("robot.model_audit", "fail", f"failed checks: {', '.join(failed)}"))
        except Exception as exc:
            checks.append(DoctorCheck("robot.profile", "fail", str(exc)))

    ok = all(c.status != "fail" for c in checks)
    return DoctorReport(ok=ok, checks=tuple(checks))
