"""Tests for FlashSAC, PerDemoRFCLCurriculum (reverse/forward/shared frontier), DemoGuide, and recipes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from codescaff.rl import (
    ALL_TEACHER_PRESETS,
    AsymmetricTorchNStepBuffer,
    DemoGuideConfig,
    DemoGuideController,
    FlashSACAgent,
    FlashSACConfig,
    PerDemoRFCLCurriculum,
    RFCLCurriculumConfig,
    apply_teacher_preset,
    derive_auto_params,
    preset_delta,
)


def _make_synthetic_table(num_demos: int = 4, demo_len: int = 20, num_openings: int = 8, action_dim: int = 3):
    rows_tau, rows_gd, rows_gs, rows_tleft, rows_act = [], [], [], [], []
    dt = 0.05
    for d in range(num_demos):
        for s in range(demo_len):
            rows_gd.append(d)
            rows_gs.append(s)
            rows_tau.append(float(s / (demo_len - 1)))
            rows_tleft.append(float((demo_len - 1 - s) * dt))
            rows_act.append(np.full((action_dim,), (d + 1) * 0.1, dtype=np.float32))
    for _ in range(num_openings):
        rows_gd.append(-1)
        rows_gs.append(0)
        rows_tau.append(0.0)
        rows_tleft.append(0.0)
        rows_act.append(np.zeros((action_dim,), dtype=np.float32))
    return {
        "gapdemo": torch.tensor(rows_gd, dtype=torch.long),
        "gapstep": torch.tensor(rows_gs, dtype=torch.long),
        "tau": torch.tensor(rows_tau, dtype=torch.float32),
        "t_left": torch.tensor(rows_tleft, dtype=torch.float32),
        "actions": torch.tensor(np.stack(rows_act, axis=0), dtype=torch.float32),
    }


def test_flash_sac_agent_update_and_q_filtered_bc() -> None:
    torch.manual_seed(0)
    cfg = FlashSACConfig(
        actor_hidden_dim=32,
        critic_hidden_dim=64,
        critic_num_bins=21,
        batch_size=16,
        demo_bc_weight=0.1,
        demo_bc_q_filter=True,
        actor_ema_tau=0.05,
        use_amp=False,
    )
    agent = FlashSACAgent(actor_obs_dim=8, critic_obs_dim=10, action_dim=3, num_worlds=4, cfg=cfg, device="cpu")
    buf = AsymmetricTorchNStepBuffer(
        actor_obs_dim=8, critic_obs_dim=10, action_dim=3, max_length=256, min_length=16, n_step=2, gamma=0.99, device="cpu"
    )
    for step in range(20):
        a_o = torch.randn(4, 8)
        c_o = torch.randn(4, 10)
        act = torch.empty(4, 3).uniform_(-1.0, 1.0)
        rew = torch.tensor([1.0 if step % 5 == 4 else -0.01] * 4)
        term = torch.tensor([step % 5 == 4] * 4)
        trunc = torch.zeros(4, dtype=torch.bool)
        is_demo = torch.tensor([True, False, True, False])
        buf.add(a_o, c_o, act, rew, term, trunc, torch.randn(4, 8), torch.randn(4, 10), won=term, is_demo_act=is_demo)

    assert buf.can_sample()
    w0 = agent.actor.embedder.w.w.weight.detach().clone()
    metrics = {}
    for _ in range(4):
        metrics = agent.update(buf.sample(16))
    assert all(np.isfinite(float(v)) for v in metrics.values())
    assert not torch.allclose(w0, agent.actor.embedder.w.w.weight.detach())


@pytest.mark.parametrize("shared_frontier", [False, True])
def test_per_demo_and_shared_frontier_curriculum_advances(shared_frontier: bool) -> None:
    table = _make_synthetic_table(num_demos=4, demo_len=20, num_openings=8)
    auto = derive_auto_params(table, control_dt=0.05)
    assert auto["num_demos"] == 4
    assert 0.99 <= auto["gamma"] <= 0.9995

    cfg = RFCLCurriculumConfig(
        reverse_step_min=2,
        reverse_step_max=5,
        per_demo_buffer_size=4,
        advance_thresh=0.7,
        shared_frontier=shared_frontier,
        jump_rfcl=True,
        probe_teleport=True,
    )
    cur = PerDemoRFCLCurriculum(table, device="cpu", cfg=cfg, seed=0, control_dt=0.05)
    init_frac = float(cur.stats()["frontier_mean"])

    # Feed consecutive wins to verify frontier advances toward t=0 (opening)
    for _ in range(30):
        rows = cur.draw(16)
        cur.record(
            rows,
            torch.ones(16, dtype=torch.bool),
            src=cur._last_draw_src,
            ep_gen=cur._last_draw_gen,
            ep_coh=cur._last_draw_coh if shared_frontier else None,
        )

    final_frac = float(cur.stats()["frontier_mean"])
    assert final_frac < init_frac, f"Expected frontier to advance: {init_frac} -> {final_frac}"
    sd = cur.state_dict()
    cur.load_state_dict(sd)


def test_demo_guide_controller_overrides_actions_and_marks_guided() -> None:
    table = _make_synthetic_table(num_demos=3, demo_len=15, num_openings=4, action_dim=3)
    guide = DemoGuideController(
        table=table,
        num_worlds=4,
        action_dim=3,
        cfg=DemoGuideConfig(enabled=True, guide_frac=1.0, min_steps=3, max_steps=3, seed=0),
        device="cpu",
    )
    w_ids = torch.arange(4, dtype=torch.long)
    rows = torch.tensor([0, 15, 30, 45], dtype=torch.long)  # last row is opening (gapdemo=-1)
    guided = guide.on_reset(w_ids, rows)
    assert guided.tolist() == [True, True, True, False]

    policy_act = torch.full((4, 3), -0.9)
    exec_act, is_demo = guide.override_actions(policy_act)
    assert is_demo.tolist() == [True, True, True, False]
    assert torch.allclose(exec_act[0], torch.full((3,), 0.1))
    assert torch.allclose(exec_act[3], torch.full((3,), -0.9))


def test_teacher_presets_and_deltas() -> None:
    assert "unified" in ALL_TEACHER_PRESETS
    assert preset_delta("unified") == {}
    assert preset_delta("unified_no_guide") == {"demo_bc_weight": 0.0, "demo_guide_frac": 0.0}
    assert preset_delta("unified_no_q_filter") == {"demo_bc_q_filter": False}
    cfg = apply_teacher_preset({}, "unified_plain")
    assert cfg["openings_only"] is True
    assert cfg["shared_frontier"] is False
