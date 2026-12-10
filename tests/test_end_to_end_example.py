"""End-to-end integration test executing the standalone reach-push CodeScaff example."""

from __future__ import annotations

import json
from pathlib import Path

from examples.reach_push_arm.run_end_to_end import run_example


def test_standalone_end_to_end_example_all_stages(tmp_path: Path) -> None:
    summary = run_example(
        out_dir=tmp_path / "e2e_run",
        rl_steps=2_000,
        num_envs=8,
        bc_epochs=10,
        dagger_rounds=1,
        dagger_episodes=4,
        dagger_epochs=5,
        device="cpu",
        seed=0,
        verbose=False,
    )

    assert (tmp_path / "e2e_run" / "summary.json").is_file()
    disk = json.loads((tmp_path / "e2e_run" / "summary.json").read_text(encoding="utf-8"))
    assert disk["robot_id"] == "reach_push_3dof"
    assert disk["exam_disjoint"]["disjoint"] is True
    assert disk["stage0_5_gap"]["success_demos"] >= 6
    assert disk["stage1_teacher"]["grad_updates"] > 0
    assert disk["stage1_teacher"]["final_frontier_frac"] < disk["stage1_teacher"]["initial_frontier_frac"]
    assert disk["stage1_teacher"]["guided_steps"] > 0
    assert disk["stage2_demos"]["kept_episodes"] >= 4
    assert disk["stage3_bc"]["final_loss"] < disk["stage3_bc"]["initial_loss"]
    assert disk["stage3_bc"]["deploy_contract_ok"] is True
    assert disk["stage4_dagger"]["final_pooled_frames"] > disk["stage4_dagger"]["initial_frames"]
    assert disk["stage5_exam_eval"]["scaffold"]["episodes"] == disk["stage0_5_gap"]["exam_rows"]
    assert summary["stage3_bc"]["deploy_contract_ok"] is True
