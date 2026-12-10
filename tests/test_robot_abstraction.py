"""Tests for the unified robot abstraction, BYOR configs, MuJoCo env, and opt-in DR."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from codescaff.robot import (
    GenericMujocoAdapter,
    GenericMujocoEnv,
    VectorMujocoEnv,
    audit_robot_model,
    derive_arm_action_groups,
    load_robot_profile,
    profile_fingerprint,
)
from examples.reach_push_arm.scaffold_program import make_reach_push_hooks

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ROBOT_YAML = REPO_ROOT / "examples" / "reach_push_arm" / "robot.yaml"


def test_byor_templates_and_example_profile_load() -> None:
    for rel in (
        "configs/robots/generic_single_arm.yaml",
        "configs/robots/generic_bimanual.yaml",
        "configs/robots/mobile_bimanual_template.yaml",
        "examples/reach_push_arm/robot.yaml",
    ):
        prof = load_robot_profile(REPO_ROOT / rel)
        assert prof.action_dim > 0
        if prof.assets.physics_model.is_file():
            assert len(profile_fingerprint(prof)) == 64


def test_example_robot_model_audit_and_adapter() -> None:
    prof = load_robot_profile(EXAMPLE_ROBOT_YAML)
    report = audit_robot_model(prof)
    assert report.ok, report.format_text()

    adapter = GenericMujocoAdapter()
    assert adapter.camera_names(prof) == ("overhead", "wrist")
    assert adapter.joint_names(prof) == ("joint_1", "joint_2", "joint_3")

    env = GenericMujocoEnv(prof, make_reach_push_hooks(), seed=0)
    groups = derive_arm_action_groups(env.model, adapter.joint_names(prof))
    env.close()
    assert groups == ((0, 1, 2),)


def test_generic_mujoco_env_state_roundtrip_and_cameras() -> None:
    prof = load_robot_profile(EXAMPLE_ROBOT_YAML)
    env = GenericMujocoEnv(prof, make_reach_push_hooks(), seed=7)
    try:
        obs0 = env.reset(seed=7)
        assert obs0.shape == (env.obs_dim,)
        snap = env.save_state()

        act = np.array([0.4, -0.3, 0.2], dtype=np.float32)
        obs1, rew1, term1, trunc1, info1 = env.step(act)
        assert np.isfinite(obs1).all()
        assert isinstance(rew1, float)
        assert "success" in info1

        # Exact state save/restore must yield identical step transitions
        env.load_state(snap)
        obs1_b, rew1_b, term1_b, trunc1_b, _ = env.step(act)
        np.testing.assert_allclose(obs1, obs1_b, atol=1e-6)
        assert rew1 == pytest.approx(rew1_b)
        assert term1 == term1_b and trunc1 == trunc1_b

        # Multi-camera offscreen RGB rendering
        cams = env.render_cameras()
        assert set(cams.keys()) == {"overhead", "wrist"}
        for name, frame in cams.items():
            assert frame.shape == (64, 64, 3), name
            assert frame.dtype == np.uint8
            assert int(frame.max()) > int(frame.min()), f"camera {name} rendered blank frame"
    finally:
        env.close()


def test_vector_mujoco_env_batch_step_and_reset_to_qpos() -> None:
    prof = load_robot_profile(EXAMPLE_ROBOT_YAML)
    venv = VectorMujocoEnv(prof, make_reach_push_hooks(), num_envs=4, seed=3)
    try:
        obs = venv.reset()
        assert obs.shape == (4, venv.obs_dim)
        a_obs, c_obs = venv.get_actor_critic_obs()
        assert a_obs.shape == (4, venv.actor_obs_dim)
        assert c_obs.shape == (4, venv.critic_obs_dim)

        import torch

        nobs, rew, term, trunc, infos = venv.step(torch.zeros((4, venv.action_dim)))
        assert nobs.shape == (4, venv.obs_dim)
        assert rew.shape == (4,)
        assert len(infos) == 4
    finally:
        venv.close()


def test_opt_in_dr_mechanisms_noop_when_off_and_active_when_on() -> None:
    prof = load_robot_profile(EXAMPLE_ROBOT_YAML)
    env_off = GenericMujocoEnv(prof, make_reach_push_hooks(), seed=11, enable_dr=True)
    obs_off = env_off.reset(seed=11)
    assert np.allclose(env_off._encoder_bias, 0.0)
    np.testing.assert_allclose(env_off.model.geom_friction, env_off._nominal_geom_friction)
    env_off.close()

    # Enabling opt-in joint_zero_bias_rad, support_real_friction, contact_mechanics_adr
    dyn_on = replace(
        prof.dynamics,
        joint_zero_bias_rad=(("joint_1", (-0.05, 0.05)), ("joint_2", (0.02, 0.02))),
        support_real_friction=True,
        contact_mechanics_adr=True,
    )
    prof_on = replace(prof, dynamics=dyn_on)
    env_on = GenericMujocoEnv(prof_on, make_reach_push_hooks(), seed=11, enable_dr=True)
    obs_on = env_on.reset(seed=11)
    assert abs(env_on._encoder_bias[1] - 0.02) < 1e-9
    assert not np.allclose(env_on.model.geom_friction, env_on._nominal_geom_friction)
    # Contact time constants must respect MuJoCo's 2 * dt refsafe floor
    refsafe = 2.0 * float(env_on.model.opt.timestep)
    assert float(env_on.model.geom_solref[:, 0].min()) >= refsafe - 1e-12
    assert obs_on.shape == obs_off.shape
    env_on.close()
