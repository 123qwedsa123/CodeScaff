"""Tests for VisualDemoDataset, VisualActionChunkPolicy + SWA, BC, DAgger, and exam overlap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from codescaff.distill import (
    DaggerConfig,
    EvalConfig,
    PolicyDataContract,
    TeacherRolloutConfig,
    VisualActionChunkPolicy,
    VisualBCConfig,
    VisualDemoDataset,
    average_checkpoints_swa,
    check_exam_disjoint,
    collect_teacher_visual_demos,
    evaluate_visual_policy,
    run_dagger,
    train_visual_bc,
)
from codescaff.gap import ScaffoldCollectionConfig, collect_scaffold_demos
from codescaff.robot import GenericMujocoAdapter, GenericMujocoEnv, load_robot_profile
from examples.reach_push_arm.scaffold_program import GraphAsPolicyPushScaffold, make_reach_push_hooks

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROBOT_YAML = REPO_ROOT / "examples" / "reach_push_arm" / "robot.yaml"


def test_visual_bc_swa_contract_and_dagger_roundtrip(tmp_path: Path) -> None:
    prof = load_robot_profile(EXAMPLE_ROBOT_YAML)
    env = GenericMujocoEnv(prof, make_reach_push_hooks(max_steps=50), seed=0)
    scaffold = GraphAsPolicyPushScaffold()
    try:
        table, exam, report = collect_scaffold_demos(
            env,
            scaffold,
            cfg=ScaffoldCollectionConfig(
                num_attempts=16, min_success_demos=3, num_forward_openings=12, num_exam_openings=6, seed=0
            ),
        )
        fwd = table["gapdemo"] < 0
        disjoint = check_exam_disjoint(table["qpos"][fwd], exam["qpos"])
        assert disjoint["disjoint"]

        def expert_act(obs: np.ndarray) -> np.ndarray:
            if env.step_count == 0:
                scaffold.reset(env)
            return scaffold.act(env, obs, env.step_count)

        ds, ds_rep = collect_teacher_visual_demos(
            env,
            expert_act,
            table["qpos"][fwd],
            table["qvel"][fwd],
            cfg=TeacherRolloutConfig(num_episodes=8, chunk_size=4, only_successful=True, min_success_episodes=2, seed=1),
            out_dir=tmp_path / "demos",
        )
        assert ds_rep["kept_episodes"] >= 2
        reloaded = VisualDemoDataset.load(tmp_path / "demos")
        assert len(reloaded) == len(ds)

        # Train visual BC + SWA and verify loss decreases
        bc_policy, bc_metrics = train_visual_bc(
            ds,
            cfg=VisualBCConfig(
                epochs=12, batch_size=16, lr=2e-3, swa_last_k=3, cam_embed_dim=16, state_embed_dim=16, hidden_dim=48, device="cpu"
            ),
            out_dir=tmp_path / "bc_bundle",
        )
        assert bc_metrics["final_loss"] < bc_metrics["initial_loss"]

        # Deploy contract must pass GenericMujocoAdapter validation
        validated = GenericMujocoAdapter().validate_deploy_contract(tmp_path / "bc_bundle", prof)
        assert validated["validated"] is True
        assert validated["action_dim"] == prof.action_dim

        loaded_policy, loaded_contract = VisualActionChunkPolicy.load_bundle(tmp_path / "bc_bundle", device="cpu")
        assert isinstance(loaded_contract, PolicyDataContract)
        assert loaded_contract.action_dim == prof.action_dim

        # Run 1 round of DAgger and confirm exact-state relabelling grows dataset
        student, pooled, dag_rep = run_dagger(
            env,
            expert_act,
            loaded_policy,
            ds,
            table["qpos"][fwd],
            table["qvel"][fwd],
            cfg=DaggerConfig(
                rounds=1,
                episodes_per_round=3,
                beta_schedule=(0.25,),
                exec_horizon=2,
                finetune_bc=VisualBCConfig(
                    epochs=4, batch_size=16, lr=1e-3, swa_last_k=2, cam_embed_dim=16, state_embed_dim=16, hidden_dim=48, device="cpu"
                ),
                seed=2,
            ),
            eval_qpos=exam["qpos"],
            eval_qvel=exam["qvel"],
            out_dir=tmp_path / "dagger",
        )
        assert len(pooled) > len(ds)
        assert dag_rep["rounds"] == 1
        assert dag_rep["round_history"][0]["relabelled_steps"] > 0

        ev = evaluate_visual_policy(env, student, exam["qpos"], exam["qvel"], cfg=EvalConfig(episodes=4, exec_horizon=2))
        assert ev["episodes"] == 4
        assert 0.0 <= ev["success_rate"] <= 1.0
    finally:
        env.close()


def test_average_checkpoints_swa_exact_mean() -> None:
    sd1 = {"w": torch.tensor([1.0, 3.0]), "n": torch.tensor(1)}
    sd2 = {"w": torch.tensor([3.0, 5.0]), "n": torch.tensor(2)}
    avg = average_checkpoints_swa([sd1, sd2])
    assert torch.allclose(avg["w"], torch.tensor([2.0, 4.0]))
    assert int(avg["n"].item()) == 2
