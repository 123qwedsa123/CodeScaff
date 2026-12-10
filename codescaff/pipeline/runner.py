"""Portable execution runners: local subprocess, dry-run, and standard Slurm ``sbatch``."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Mapping, Sequence

from codescaff.pipeline.schema import RuntimeEnv


@dataclass(frozen=True)
class RunResult:
    """Result of executing or submitting a pipeline stage command."""

    command: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    job_id: str | None = None
    dry_run: bool = False


class LocalRunner:
    """Run commands synchronously in the local environment."""

    def __init__(self, env: RuntimeEnv) -> None:
        self.env = env

    def run(
        self,
        cmd: Sequence[str],
        *,
        cwd: str | Path | None = None,
        extra_env: Mapping[str, str] | None = None,
        dry_run: bool = False,
    ) -> RunResult:
        cmd_t = tuple(str(x) for x in cmd)
        if dry_run:
            return RunResult(command=cmd_t, returncode=0, stdout=shlex.join(cmd_t), dry_run=True)
        merged_env = os.environ.copy()
        merged_env.update(self.env.extra_env)
        if extra_env:
            merged_env.update({str(k): str(v) for k, v in extra_env.items()})
        proc = subprocess.run(
            list(cmd_t),
            cwd=str(cwd) if cwd is not None else None,
            env=merged_env,
            capture_output=True,
            text=True,
            check=False,
        )
        return RunResult(
            command=cmd_t,
            returncode=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


class SlurmRunner:
    """Submit stage jobs to any standard Slurm cluster via ``sbatch``."""

    _JOB_RE = re.compile(r"Submitted batch job\s+(\d+)")

    def __init__(self, env: RuntimeEnv) -> None:
        self.env = env

    def build_script(
        self,
        job_name: str,
        cmd: Sequence[str],
        log_dir: str | Path,
        *,
        gpus: int | None = None,
    ) -> str:
        log_path = Path(log_dir).resolve()
        log_path.mkdir(parents=True, exist_ok=True)
        n_gpus = int(self.env.num_gpus if gpus is None else gpus)
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --output={log_path / (job_name + '_%j.out')}",
            f"#SBATCH --error={log_path / (job_name + '_%j.err')}",
        ]
        if self.env.slurm_partition:
            lines.append(f"#SBATCH --partition={self.env.slurm_partition}")
        if self.env.slurm_account:
            lines.append(f"#SBATCH --account={self.env.slurm_account}")
        if n_gpus > 0:
            lines.append(f"#SBATCH --gres=gpu:{n_gpus}")
        for k, v in sorted(self.env.extra_env.items()):
            lines.append(f"export {k}={shlex.quote(str(v))}")
        lines.append(shlex.join([str(x) for x in cmd]))
        return "\n".join(lines) + "\n"

    def submit(
        self,
        job_name: str,
        cmd: Sequence[str],
        script_dir: str | Path,
        *,
        gpus: int | None = None,
        dry_run: bool = False,
    ) -> RunResult:
        out_dir = Path(script_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path = out_dir / f"{job_name}.sbatch"
        script_path.write_text(self.build_script(job_name, cmd, out_dir, gpus=gpus), encoding="utf-8")
        submit_cmd = (*self.env.slurm_submit_cmd, str(script_path))
        if dry_run:
            return RunResult(command=submit_cmd, returncode=0, stdout=shlex.join(submit_cmd), dry_run=True)
        proc = subprocess.run(list(submit_cmd), capture_output=True, text=True, check=False)
        m = self._JOB_RE.search(proc.stdout or "")
        return RunResult(
            command=submit_cmd,
            returncode=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
            job_id=m.group(1) if m else None,
        )
