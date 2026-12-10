"""Robot-agnostic MuJoCo simulation environment driven purely by ``RobotProfile``.

Provides:
- ``EnvState``: exact simulation snapshot (``qpos``, ``qvel``, ``ctrl``, ``time``, step count)
  for zero-drift reverse curriculum resets and exact-state DAgger teacher relabelling.
- ``TaskHooks``: lightweight, composable reward/success/reset callbacks so any manipulation
  task plugs cleanly onto any robot model without touching RL, curriculum, or DAgger code.
- ``GenericMujocoEnv``: single-world MuJoCo environment supporting configurable joint control
  (``delta_qpos``, ``target_qpos``, ``torque``), optional dynamics domain randomization,
  proprioceptive + task observations, and headless multi-camera RGB rendering (EGL/OSMesa).
- ``VectorMujocoEnv``: batched wrapper exposing the tensor API expected by CodeScaff's
  reverse/forward curriculum, FlashSAC trainer, DAgger collector, and closed-loop evaluator.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Default to headless EGL on Linux when no X11 DISPLAY is set (must happen before importing mujoco).
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from codescaff.robot.adapter import GenericMujocoAdapter, resolve_robot_adapter  # noqa: E402
from codescaff.robot.profile import RobotProfile  # noqa: E402


@dataclass(frozen=True)
class EnvState:
    """Exact MuJoCo physics snapshot for deterministic reset and exact-state DAgger branching."""

    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    time: float
    step_count: int


@dataclass
class TaskHooks:
    """Task-specific callbacks plugged into ``GenericMujocoEnv``."""

    reset_fn: Callable[[mujoco.MjModel, mujoco.MjData, np.random.Generator], None] | None = None
    reward_fn: Callable[[mujoco.MjModel, mujoco.MjData, int], tuple[float, bool, dict[str, Any]]] | None = None
    obs_fn: Callable[[mujoco.MjModel, mujoco.MjData], np.ndarray] | None = None
    max_steps: int = 100


class GenericMujocoEnv:
    """Single-instance MuJoCo environment completely configured by a ``RobotProfile`` and ``TaskHooks``."""

    def __init__(
        self,
        profile: RobotProfile,
        task_hooks: TaskHooks | None = None,
        *,
        seed: int = 0,
        enable_dr: bool = False,
    ) -> None:
        self.profile = profile
        self.adapter = resolve_robot_adapter(profile)
        self.task_hooks = task_hooks or TaskHooks()
        self.enable_dr = bool(enable_dr)
        self.rng = np.random.default_rng(int(seed))

        self.model = mujoco.MjModel.from_xml_path(str(profile.assets.physics_model))
        self.model.opt.timestep = float(profile.dynamics.sim_timestep_s)
        self.data = mujoco.MjData(self.model)

        self._nominal_damping = self.model.dof_damping.copy()
        self._nominal_frictionloss = self.model.dof_frictionloss.copy()
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_geom_solref = self.model.geom_solref.copy()
        self._nominal_pair_friction = self.model.pair_friction.copy() if self.model.npair > 0 else None
        self._nominal_pair_solref = self.model.pair_solref.copy() if self.model.npair > 0 else None

        self.actuated_joints = profile.actuated_joints
        self.joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j.name) for j in self.actuated_joints],
            dtype=np.int64,
        )
        if np.any(self.joint_ids < 0):
            missing = [j.name for j, jid in zip(self.actuated_joints, self.joint_ids) if jid < 0]
            raise ValueError(f"Joints not found in MuJoCo model {profile.assets.physics_model}: {missing}")

        self.qpos_adr = np.array([int(self.model.jnt_qposadr[jid]) for jid in self.joint_ids], dtype=np.int64)
        self.dof_adr = np.array([int(self.model.jnt_dofadr[jid]) for jid in self.joint_ids], dtype=np.int64)
        self.actuator_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j.effective_actuator)
                for j in self.actuated_joints
            ],
            dtype=np.int64,
        )
        if np.any(self.actuator_ids < 0):
            missing = [j.effective_actuator for j, aid in zip(self.actuated_joints, self.actuator_ids) if aid < 0]
            raise ValueError(f"Actuators not found in MuJoCo model {profile.assets.physics_model}: {missing}")

        self.action_scales = np.array([float(j.action_scale) for j in self.actuated_joints], dtype=np.float32)
        ctrl_lo = np.full((len(self.actuated_joints),), -np.inf, dtype=np.float64)
        ctrl_hi = np.full((len(self.actuated_joints),), np.inf, dtype=np.float64)
        for i, (j, aid) in enumerate(zip(self.actuated_joints, self.actuator_ids)):
            if j.ctrl_range is not None:
                ctrl_lo[i], ctrl_hi[i] = j.ctrl_range
            elif bool(self.model.actuator_ctrllimited[aid]):
                ctrl_lo[i], ctrl_hi[i] = self.model.actuator_ctrlrange[aid]
            elif bool(self.model.jnt_limited[self.joint_ids[i]]):
                ctrl_lo[i], ctrl_hi[i] = self.model.jnt_range[self.joint_ids[i]]
        self.ctrl_low = ctrl_lo
        self.ctrl_high = ctrl_hi

        self.ee_site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in profile.observations.ee_sites
        ]
        self.tracked_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in profile.observations.tracked_bodies
        ]
        self.privileged_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in profile.observations.privileged_bodies
        ]

        self.control_dt = 1.0 / float(profile.action_space.control_hz)
        self.n_substeps = max(1, round(self.control_dt / float(self.model.opt.timestep)))
        self.action_dim = len(self.actuated_joints)
        self._encoder_bias = np.zeros((self.action_dim,), dtype=np.float64)
        self._bias_slot_ranges: list[tuple[int, float, float]] = []
        if profile.dynamics.joint_zero_bias_rad:
            name_to_idx = {j.name: i for i, j in enumerate(self.actuated_joints)}
            for jname, (lo, hi) in profile.dynamics.joint_zero_bias_rad:
                if jname in name_to_idx:
                    self._bias_slot_ranges.append((name_to_idx[jname], float(lo), float(hi)))
        # Auto-discover static support geoms (attached to worldbody=0 with collision enabled)
        self._support_geom_ids = np.array(
            [
                g
                for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == 0
                and (int(self.model.geom_contype[g]) != 0 or int(self.model.geom_conaffinity[g]) != 0)
            ],
            dtype=np.int64,
        )
        self.step_count = 0
        self._ema_ctrl: np.ndarray | None = None
        self._renderer: mujoco.Renderer | None = None
        self._render_hw: tuple[int, int] | None = None

        mujoco.mj_forward(self.model, self.data)
        self.proprio_dim = int(self.get_proprio().shape[0])
        self.actor_obs_dim = int(self.get_actor_obs().shape[0])
        self.critic_obs_dim = int(self.get_critic_obs().shape[0])
        self.obs_dim = self.critic_obs_dim

    @property
    def max_steps(self) -> int:
        return int(self.task_hooks.max_steps)

    @property
    def max_episode_steps(self) -> int:
        return int(self.task_hooks.max_steps)

    def _apply_dr(self) -> None:
        self._encoder_bias[:] = 0.0
        if not self.enable_dr:
            return
        dyn = self.profile.dynamics
        lo, hi = dyn.joint_damping_scale_range
        if hi > lo:
            self.model.dof_damping[:] = self._nominal_damping * self.rng.uniform(lo, hi, size=self.model.nv)
        lo, hi = dyn.joint_frictionloss_scale_range
        if hi > lo:
            self.model.dof_frictionloss[:] = self._nominal_frictionloss * self.rng.uniform(lo, hi, size=self.model.nv)
        lo, hi = dyn.body_mass_scale_range
        if hi > lo:
            scales = self.rng.uniform(lo, hi, size=self.model.nbody)
            scales[0] = 1.0
            self.model.body_mass[:] = self._nominal_body_mass * scales

        # Opt-in per-joint encoder zero bias (zero RNG consumed when unconfigured)
        if self._bias_slot_ranges:
            for slot_i, b_lo, b_hi in self._bias_slot_ranges:
                self._encoder_bias[slot_i] = float(self.rng.uniform(b_lo, b_hi)) if b_hi > b_lo else float(b_lo)

        # Opt-in support-surface real friction & general contact mechanics ADR
        if dyn.support_real_friction or dyn.contact_mechanics_adr:
            self.model.geom_friction[:] = self._nominal_geom_friction
            self.model.geom_solref[:] = self._nominal_geom_solref
            geom_slide_scale = np.ones((self.model.ngeom,), dtype=np.float64)

            if dyn.support_real_friction and len(self._support_geom_ids) > 0:
                sup_scale = float(self.rng.uniform(0.5, 2.4))
                self.model.geom_friction[self._support_geom_ids, 0] = 0.25 * sup_scale
                self.model.geom_friction[self._support_geom_ids, 1] = 0.005 * sup_scale
                geom_slide_scale[self._support_geom_ids] = sup_scale

            if dyn.contact_mechanics_adr:
                # Randomize non-worldbody contact geoms' sliding/torsional/rolling friction and solref timeconst
                dyn_geoms = np.array(
                    [
                        g
                        for g in range(self.model.ngeom)
                        if int(self.model.geom_bodyid[g]) > 0
                        and (int(self.model.geom_contype[g]) != 0 or int(self.model.geom_conaffinity[g]) != 0)
                    ],
                    dtype=np.int64,
                )
                if len(dyn_geoms) > 0:
                    f_scale = self.rng.uniform(0.6, 1.5, size=len(dyn_geoms))
                    self.model.geom_friction[dyn_geoms, 0] = self._nominal_geom_friction[dyn_geoms, 0] * f_scale
                    self.model.geom_friction[dyn_geoms, 1] = self._nominal_geom_friction[dyn_geoms, 1] * f_scale
                    self.model.geom_friction[dyn_geoms, 2] = self._nominal_geom_friction[dyn_geoms, 2] * f_scale
                    geom_slide_scale[dyn_geoms] = f_scale

                    # Log-interpolate positive contact time constant bounded below by MuJoCo's 2*dt refsafe floor
                    refsafe = 2.0 * float(self.model.opt.timestep)
                    tc_nom = np.maximum(self._nominal_geom_solref[dyn_geoms, 0], refsafe)
                    tc_lo = np.maximum(tc_nom * 0.5, refsafe)
                    tc_hi = np.maximum(tc_nom * 2.0, tc_lo)
                    u = self.rng.uniform(0.0, 1.0, size=len(dyn_geoms))
                    self.model.geom_solref[dyn_geoms, 0] = np.exp(
                        np.log(tc_lo) + u * (np.log(tc_hi) - np.log(tc_lo))
                    )

                # Propagate geometric-mean friction scaling into explicit MuJoCo <pair> entries
                if self.model.npair > 0 and self._nominal_pair_friction is not None:
                    self.model.pair_friction[:] = self._nominal_pair_friction
                    for pid in range(self.model.npair):
                        g1 = int(self.model.pair_geom1[pid])
                        g2 = int(self.model.pair_geom2[pid])
                        gm = float(np.sqrt(max(geom_slide_scale[g1] * geom_slide_scale[g2], 1e-8)))
                        self.model.pair_friction[pid, :] = self._nominal_pair_friction[pid, :] * gm

    def save_state(self) -> EnvState:
        return EnvState(
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            ctrl=self.data.ctrl.copy(),
            time=float(self.data.time),
            step_count=int(self.step_count),
        )

    def load_state(self, state: EnvState) -> np.ndarray:
        self.data.qpos[:] = state.qpos
        self.data.qvel[:] = state.qvel
        self.data.ctrl[:] = state.ctrl
        self.data.time = float(state.time)
        self.step_count = int(state.step_count)
        self._ema_ctrl = self.data.ctrl[self.actuator_ids].copy()
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def set_qpos(self, qpos: np.ndarray, qvel: np.ndarray | None = None, *, step_count: int = 0) -> np.ndarray:
        """Reset simulation directly to a given ``qpos`` (used by reverse curriculum and demo resets)."""
        mujoco.mj_resetData(self.model, self.data)
        self._apply_dr()
        self.data.qpos[:] = np.asarray(qpos, dtype=np.float64)
        if qvel is not None:
            self.data.qvel[:] = np.asarray(qvel, dtype=np.float64)
        else:
            self.data.qvel[:] = 0.0
        for j in self.profile.locked_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            if jid >= 0 and j.locked_value is not None:
                self.data.qpos[self.model.jnt_qposadr[jid]] = float(j.locked_value)
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[self.actuator_ids] = np.clip(self.data.qpos[self.qpos_adr], self.ctrl_low, self.ctrl_high)
        self._ema_ctrl = self.data.ctrl[self.actuator_ids].copy()
        self.step_count = int(step_count)
        return self.get_obs()

    def reset(
        self,
        *,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        qpos: np.ndarray | None = None,
        qvel: np.ndarray | None = None,
    ) -> np.ndarray:
        if qpos is not None:
            return self.set_qpos(qpos, qvel)
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            self.rng = np.random.default_rng(int(seed))
        mujoco.mj_resetData(self.model, self.data)
        self._apply_dr()
        if self.task_hooks.reset_fn is not None:
            self.task_hooks.reset_fn(self.model, self.data, self.rng)
        for j in self.profile.locked_joints:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            if jid >= 0 and j.locked_value is not None:
                self.data.qpos[self.model.jnt_qposadr[jid]] = float(j.locked_value)
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[self.actuator_ids] = np.clip(self.data.qpos[self.qpos_adr], self.ctrl_low, self.ctrl_high)
        self._ema_ctrl = self.data.ctrl[self.actuator_ids].copy()
        self.step_count = 0
        return self.get_obs()

    def get_proprio(self) -> np.ndarray:
        """Proprioceptive state vector (robot-only: joint positions, velocities, and EE sites)."""
        parts: list[np.ndarray] = []
        obs_cfg = self.profile.observations
        if obs_cfg.include_joint_pos:
            q_obs = self.data.qpos[self.qpos_adr] + self._encoder_bias
            parts.append(q_obs.astype(np.float32))
        if obs_cfg.include_joint_vel:
            parts.append(self.data.qvel[self.dof_adr].astype(np.float32))
        if obs_cfg.include_ee_pose:
            for sid in self.ee_site_ids:
                if sid >= 0:
                    parts.append(self.data.site_xpos[sid].astype(np.float32))
        out = np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float32)
        if self.profile.dynamics.obs_noise_std > 0.0:
            out = out + self.rng.normal(0.0, self.profile.dynamics.obs_noise_std, size=out.shape).astype(np.float32)
        return out

    def get_actor_obs(self) -> np.ndarray:
        """Non-privileged actor observation (proprioception + tracked bodies + task obs)."""
        parts: list[np.ndarray] = [self.get_proprio()]
        for bid in self.tracked_body_ids:
            if bid >= 0:
                parts.append(self.data.xpos[bid].astype(np.float32))
                parts.append(self.data.xquat[bid].astype(np.float32))
        if self.task_hooks.obs_fn is not None:
            parts.append(np.asarray(self.task_hooks.obs_fn(self.model, self.data), dtype=np.float32).reshape(-1))
        return np.concatenate(parts, axis=0)

    def get_critic_obs(self) -> np.ndarray:
        """Full privileged critic observation (actor obs + privileged bodies)."""
        parts: list[np.ndarray] = [self.get_actor_obs()]
        for bid in self.privileged_body_ids:
            if bid >= 0:
                parts.append(self.data.xpos[bid].astype(np.float32))
        return np.concatenate(parts, axis=0)

    def get_obs(self) -> np.ndarray:
        """Default observation (equals ``get_critic_obs()``; matches ``get_actor_obs()`` if no privileged bodies)."""
        return self.get_critic_obs()

    def invert_target_qpos_to_action(self, target_qpos: np.ndarray) -> np.ndarray:
        """Convert desired actuated joint targets to a normalized action in ``[-clip, clip]``."""
        clip = float(self.profile.action_space.action_clip)
        tgt = np.asarray(target_qpos, dtype=np.float64)
        mode = self.profile.action_space.mode
        if mode == "delta_qpos":
            cur = self.data.qpos[self.qpos_adr]
            raw = (tgt - cur) / np.maximum(self.action_scales, 1e-6)
            return np.clip(raw, -clip, clip).astype(np.float32)
        if mode == "target_qpos":
            lo = np.where(np.isfinite(self.ctrl_low), self.ctrl_low, -1.0)
            hi = np.where(np.isfinite(self.ctrl_high), self.ctrl_high, 1.0)
            mid = 0.5 * (lo + hi)
            half = np.maximum(0.5 * (hi - lo), 1e-6)
            return np.clip((tgt - mid) / half, -clip, clip).astype(np.float32)
        return np.clip(tgt, -clip, clip).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clip = float(self.profile.action_space.action_clip)
        act = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_dim), -clip, clip)
        if self.profile.dynamics.action_noise_std > 0.0:
            act = np.clip(act + self.rng.normal(0.0, self.profile.dynamics.action_noise_std, size=act.shape), -clip, clip)

        mode = self.profile.action_space.mode
        if mode == "delta_qpos":
            base_q = self.data.qpos[self.qpos_adr]
            desired = base_q + act * self.action_scales - self._encoder_bias
        elif mode == "target_qpos":
            lo = np.where(np.isfinite(self.ctrl_low), self.ctrl_low, -1.0)
            hi = np.where(np.isfinite(self.ctrl_high), self.ctrl_high, 1.0)
            desired = 0.5 * (lo + hi) + 0.5 * (hi - lo) * act - self._encoder_bias
        else:
            desired = act

        desired = np.clip(desired, self.ctrl_low, self.ctrl_high)
        alpha = float(self.profile.action_space.ema_alpha)
        if self._ema_ctrl is None or alpha >= 1.0:
            ctrl = desired
        else:
            ctrl = alpha * desired + (1.0 - alpha) * self._ema_ctrl
        self._ema_ctrl = ctrl.copy()
        self.data.ctrl[self.actuator_ids] = ctrl

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        if self.task_hooks.reward_fn is not None:
            reward, success, info = self.task_hooks.reward_fn(self.model, self.data, self.step_count)
        else:
            reward, success, info = 0.0, False, {}
        terminated = bool(success)
        truncated = (not terminated) and (self.step_count >= self.max_steps)
        info = dict(info)
        info["success"] = bool(success)
        info["step"] = int(self.step_count)
        return self.get_obs(), float(reward), terminated, truncated, info

    def render_cameras(self, *, height: int | None = None, width: int | None = None) -> dict[str, np.ndarray]:
        """Render all closed-loop cameras as ``uint8 (H, W, 3)`` RGB arrays via MuJoCo offscreen GL."""
        h = int(height or self.profile.observations.image_size[0])
        w = int(width or self.profile.observations.image_size[1])
        cams = self.profile.closed_loop_cameras or self.profile.cameras
        if not cams:
            return {}
        if self._renderer is None or self._render_hw != (h, w):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            self._render_hw = (h, w)
        images: dict[str, np.ndarray] = {}
        for cam in cams:
            cam_key = (
                self.adapter.camera_render_key(cam.name, self.profile)
                if isinstance(self.adapter, GenericMujocoAdapter)
                else cam.effective_mujoco_camera
            )
            self._renderer.update_scene(self.data, camera=cam_key)
            images[cam.name] = self._renderer.render().copy()
        return images

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
            self._render_hw = None


class VectorMujocoEnv:
    """Batched PyTorch tensor wrapper over ``num_envs`` independent ``GenericMujocoEnv`` worlds."""

    def __init__(
        self,
        profile: RobotProfile,
        task_hooks: TaskHooks | None = None,
        *,
        num_envs: int = 8,
        seed: int = 0,
        device: str | torch.device = "cpu",
        enable_dr: bool = False,
    ) -> None:
        self.profile = profile
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.envs = [
            GenericMujocoEnv(profile, task_hooks, seed=seed + i * 1009, enable_dr=enable_dr)
            for i in range(self.num_envs)
        ]
        self.obs_dim = self.envs[0].obs_dim
        self.actor_obs_dim = self.envs[0].actor_obs_dim
        self.critic_obs_dim = self.envs[0].critic_obs_dim
        self.proprio_dim = self.envs[0].proprio_dim
        self.action_dim = self.envs[0].action_dim
        self.nq = int(self.envs[0].model.nq)
        self.nv = int(self.envs[0].model.nv)
        self.max_steps = self.envs[0].max_steps
        self.max_episode_steps = self.envs[0].max_steps
        self.control_dt = self.envs[0].control_dt

    def get_actor_critic_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        a = np.stack([e.get_actor_obs() for e in self.envs], axis=0)
        c = np.stack([e.get_critic_obs() for e in self.envs], axis=0)
        return (
            torch.as_tensor(a, dtype=torch.float32, device=self.device),
            torch.as_tensor(c, dtype=torch.float32, device=self.device),
        )

    def reset(self, env_ids: np.ndarray | list[int] | None = None) -> torch.Tensor:
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for i in ids:
            self.envs[i].reset()
        return self._stack_obs()

    def reset_to_qpos(
        self,
        env_ids: np.ndarray | list[int],
        qpos_batch: np.ndarray,
        qvel_batch: np.ndarray | None = None,
    ) -> torch.Tensor:
        for k, i in enumerate(env_ids):
            qv = None if qvel_batch is None else qvel_batch[k]
            self.envs[int(i)].set_qpos(qpos_batch[k], qv)
        return self._stack_obs()

    def _stack_obs(self) -> torch.Tensor:
        arr = np.stack([e.get_obs() for e in self.envs], axis=0)
        return torch.as_tensor(arr, dtype=torch.float32, device=self.device)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        act_np = actions.detach().cpu().numpy()
        obs_list, rew_list, term_list, trunc_list, infos = [], [], [], [], []
        for i, env in enumerate(self.envs):
            o, r, term, trunc, info = env.step(act_np[i])
            obs_list.append(o)
            rew_list.append(r)
            term_list.append(term)
            trunc_list.append(trunc)
            infos.append(info)
        return (
            torch.as_tensor(np.stack(obs_list, axis=0), dtype=torch.float32, device=self.device),
            torch.as_tensor(rew_list, dtype=torch.float32, device=self.device),
            torch.as_tensor(term_list, dtype=torch.bool, device=self.device),
            torch.as_tensor(trunc_list, dtype=torch.bool, device=self.device),
            infos,
        )

    def close(self) -> None:
        for e in self.envs:
            e.close()
