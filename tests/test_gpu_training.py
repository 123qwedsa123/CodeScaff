"""Check distributed training and the optional CUDA simulation backend."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from codescaff.robot import VectorMujocoEnv, WarpMujocoEnv, load_robot_profile
from examples.reach_push_arm.scaffold_program import make_reach_push_hooks, make_warp_task

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "reach_push_arm"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_warp_physics_and_partial_reset():
    pytest.importorskip("mujoco_warp")
    profile = load_robot_profile(EXAMPLE / "robot.yaml")
    hooks = make_reach_push_hooks(max_steps=2)
    cpu = VectorMujocoEnv(profile, hooks, num_envs=2)
    gpu = WarpMujocoEnv(profile, hooks, num_envs=2, device="cuda", batch_task=make_warp_task())
    cpu.reset()
    starts = np.stack([env.data.qpos for env in cpu.envs])
    gpu.reset_to_qpos([0, 1], starts)
    for expected, actual in zip(cpu.get_actor_critic_obs(), gpu.get_actor_critic_obs()):
        torch.testing.assert_close(expected, actual.cpu(), atol=1e-6, rtol=1e-5)
    actions = torch.full((2, cpu.action_dim), 0.25)
    for step in range(2):
        expected = cpu.step(actions)
        actual = gpu.step(actions.cuda())
        for a, b in zip(expected[:4], actual[:4]):
            torch.testing.assert_close(a, b.cpu(), atol=1e-5, rtol=1e-4)
        if step == 0:
            before = gpu.qpos[1].clone()
            cpu.reset_to_qpos([0], starts[:1])
            gpu.reset_to_qpos([0], starts[:1])
            torch.testing.assert_close(gpu.qpos[1], before)
    assert actual[3].tolist() == [False, True]
    cpu.close()
    gpu.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torchrun_end_to_end(device, tmp_path):
    if device == "cuda":
        if torch.cuda.device_count() < 2:
            pytest.skip("requires two CUDA devices")
        pytest.importorskip("mujoco_warp")
    backend = "warp" if device == "cuda" else "mujoco"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "examples.reach_push_arm.run_end_to_end",
            "--out",
            str(tmp_path),
            "--device",
            device,
            "--backend",
            backend,
            "--steps",
            "256",
            "--bc-epochs",
            "2",
            "--dagger-rounds",
            "1",
            "--dagger-epochs",
            "1",
            "--dagger-episodes",
            "2",
        ],
        check=True,
        timeout=300,
        cwd=EXAMPLE.parents[1],
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["world_size"] == 2
    assert report["physics_backend"] == backend
    assert report["global_env_steps"] == 512
    assert report["stage1_teacher"]["grad_updates"] > 0
    assert report["stage3_bc"]["deploy_contract_ok"]
    assert report["stage4_dagger"]["rounds"] == 1
    weights = torch.load(tmp_path / "stage3_bc" / "weights.pt", map_location="cpu", weights_only=True)
    assert weights and all(not key.startswith("module.") for key in weights)
