"""Tests for portable pipeline schema, CLI subcommands, manifests, and Local/Slurm runners."""

from __future__ import annotations

import json
from pathlib import Path

from codescaff.cli import main as cli_main
from codescaff.pipeline import (
    LocalRunner,
    PipelineSpec,
    RuntimeEnv,
    SlurmRunner,
    StageManifest,
    compute_stage_digest,
    run_doctor,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_TASK = REPO_ROOT / "examples" / "reach_push_arm" / "task.yaml"
EXAMPLE_ROBOT = REPO_ROOT / "examples" / "reach_push_arm" / "robot.yaml"


def test_cli_list_show_config_doctor_robot_info_and_audit(capsys) -> None:
    rc = cli_main(["list", "--json"])
    assert rc == 0
    cat = json.loads(capsys.readouterr().out)
    assert len(cat["robots"]) >= 3
    assert any(p["name"] == "unified" for p in cat["presets"])
    assert len(cat["stages"]) == 6

    rc = cli_main(
        [
            "show-config",
            "--task",
            str(EXAMPLE_TASK),
            "--preset",
            "unified_no_guide",
            "--set",
            "teacher.total_steps=999",
            "--json",
        ]
    )
    assert rc == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["teacher"]["preset"] == "unified_no_guide"
    assert cfg["teacher"]["demo_guide_frac"] == 0.0
    assert cfg["teacher"]["total_steps"] == 999

    rc = cli_main(["robot-info", "--robot", str(EXAMPLE_ROBOT), "--json"])
    assert rc == 0
    rinfo = json.loads(capsys.readouterr().out)
    assert rinfo["robot_id"] == "reach_push_3dof"
    assert rinfo["action_dim"] == 3

    rc = cli_main(["audit-urdf", "--robot", str(EXAMPLE_ROBOT), "--json"])
    assert rc == 0
    aud = json.loads(capsys.readouterr().out)
    assert aud["ok"] is True

    rc = cli_main(["doctor", "--env", str(REPO_ROOT / "configs/envs/local.yaml"), "--robot", str(EXAMPLE_ROBOT), "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True


def test_pipeline_schema_manifest_and_runners(tmp_path: Path) -> None:
    spec = PipelineSpec.from_yaml(EXAMPLE_TASK)
    assert spec.task["name"] == "reach_push_arm"
    d1 = compute_stage_digest("stage1_teacher", spec.to_dict())
    d2 = compute_stage_digest("stage1_teacher", spec.to_dict())
    assert d1 == d2 and len(d1) == 16

    manifest = StageManifest(stage="stage1_teacher", status="completed", input_digest=d1, metrics={"sr": 0.9})
    manifest.save(tmp_path / "s1")
    loaded = StageManifest.load(tmp_path / "s1")
    assert loaded is not None and loaded.input_digest == d1 and loaded.metrics["sr"] == 0.9

    local_env = RuntimeEnv.detect_local(work_dir=tmp_path)
    lres = LocalRunner(local_env).run(["echo", "hello"], dry_run=True)
    assert lres.returncode == 0 and lres.dry_run is True

    slurm_env = RuntimeEnv.from_yaml(REPO_ROOT / "configs/envs/slurm.yaml")
    sres = SlurmRunner(slurm_env).submit("job1", ["python", "-m", "codescaff", "doctor"], tmp_path / "slurm", dry_run=True)
    assert sres.returncode == 0 and sres.dry_run is True
    assert (tmp_path / "slurm" / "job1.sbatch").is_file()

    # Doctor with invalid env returns structured failure instead of crashing
    bad_env = tmp_path / "bad_env.yaml"
    bad_env.write_text("backend: invalid_backend\n", encoding="utf-8")
    rep = run_doctor(env_yaml=bad_env)
    assert rep.ok is False
