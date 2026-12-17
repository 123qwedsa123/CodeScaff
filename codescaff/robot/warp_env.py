"""Optional batched Stage 1 physics using MuJoCo Warp and Torch CUDA views."""

from __future__ import annotations

import torch

from codescaff.robot.mujoco_env import GenericMujocoEnv, TaskHooks
from codescaff.robot.profile import RobotProfile


class WarpMujocoEnv:
    """GPU teacher worlds reset from the scaffold table. CPU hooks serve evaluation.

    The batch task callback receives this environment and returns extra actor
    features (W, K), reward (W,) and success (W,) as device tensors.
    """

    def __init__(
        self,
        profile: RobotProfile,
        task_hooks: TaskHooks,
        *,
        num_envs: int,
        device: torch.device | str,
        batch_task,
        seed: int = 0,
    ):
        try:
            import mujoco_warp as mjw
            import warp as wp
        except ImportError as exc:
            raise ImportError("Install the optional backend with pip install -e '.[warp]'") from exc

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("MuJoCo Warp training requires CUDA.")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.profile = profile
        self.num_envs = num_envs
        self.batch_task = batch_task
        self.reference = GenericMujocoEnv(profile, task_hooks, seed=seed)
        ref = self.reference
        self.action_dim = ref.action_dim
        self.control_dt = ref.control_dt
        self.actor_obs_dim = ref.actor_obs_dim
        self.critic_obs_dim = ref.critic_obs_dim
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._wp = wp
        self._mjw = mjw
        with wp.ScopedDevice(str(self.device)):
            self.model = mjw.put_model(ref.model)
            self.data = mjw.put_data(ref.model, ref.data, nworld=num_envs)
            # Adapted from google-deepmind/mujoco_warp testspeed.py @ 3.17.0.
            # Capture on Warp's own stream, then launch on the policy's Torch stream.
            with wp.ScopedCapture() as capture:
                mjw.step(self.model, self.data)
            self.graph = capture.graph
            wp.synchronize_device()
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.xpos = wp.to_torch(self.data.xpos)
        self.xquat = wp.to_torch(self.data.xquat)
        self.site_xpos = wp.to_torch(self.data.site_xpos) if ref.model.nsite else None
        self.overflow = wp.to_torch(self.data.overflow)

        def indices(ids):
            return torch.tensor([i for i in ids if i >= 0], dtype=torch.long, device=self.device)

        self.joints = indices(ref.qpos_adr)
        self.dofs = indices(ref.dof_adr)
        self.actuators = indices(ref.actuator_ids)
        self.sites = indices(ref.ee_site_ids)
        self.tracked = indices(ref.tracked_body_ids)
        self.privileged = indices(ref.privileged_body_ids)
        self.low = torch.as_tensor(ref.ctrl_low, dtype=torch.float32, device=self.device)
        self.high = torch.as_tensor(ref.ctrl_high, dtype=torch.float32, device=self.device)
        self.scales = torch.as_tensor(ref.action_scales, device=self.device)

    def _stream(self):
        return self._wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def reset_to_qpos(self, env_ids, qpos_batch, qvel_batch=None):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        mask = torch.zeros_like(self.steps, dtype=torch.bool)
        mask[ids] = True
        wp = self._wp
        with wp.ScopedStream(self._stream()):
            self._mjw.reset_data(self.model, self.data, wp.from_torch(mask))
            self.qpos[ids] = torch.as_tensor(qpos_batch, device=self.device, dtype=self.qpos.dtype)
            if qvel_batch is not None:
                self.qvel[ids] = torch.as_tensor(qvel_batch, device=self.device, dtype=self.qvel.dtype)
            for joint in self.profile.locked_joints:
                self.qpos[ids, self.reference.model.joint(joint.name).qposadr.item()] = joint.locked_value
            targets = self.qpos[ids][:, self.joints].clamp(self.low, self.high)
            self.ctrl[ids[:, None], self.actuators] = targets
            self.steps[ids] = 0
            self._mjw.kinematics(self.model, self.data)
        self._observe()

    def _observe(self):
        cfg = self.profile.observations
        parts = []
        if cfg.include_joint_pos:
            parts.append(self.qpos[:, self.joints])
        if cfg.include_joint_vel:
            parts.append(self.qvel[:, self.dofs])
        if cfg.include_ee_pose and self.sites.numel():
            parts.append(self.site_xpos[:, self.sites].flatten(1))
        proprio = torch.cat(parts, 1) if parts else self.qpos[:, :0]
        noise = self.profile.dynamics.obs_noise_std
        if noise:
            proprio = proprio + torch.randn_like(proprio) * noise
        bodies = torch.cat((self.xpos[:, self.tracked], self.xquat[:, self.tracked]), 2)
        extra, self.reward, self.success = self.batch_task(self)
        self.actor = torch.cat((proprio, bodies.flatten(1), extra), 1)
        self.critic = torch.cat((self.actor, self.xpos[:, self.privileged].flatten(1)), 1)
        if self.actor.shape[1] != self.actor_obs_dim or self.critic.shape[1] != self.critic_obs_dim:
            raise ValueError("Warp task observations must match the CPU task hooks.")
        if (
            self.reward.shape != self.steps.shape
            or self.success.shape != self.steps.shape
            or self.success.dtype != torch.bool
        ):
            raise ValueError("Expected one reward and one boolean success per world.")

    def get_actor_critic_obs(self):
        return self.actor, self.critic

    def step(self, actions):
        cfg = self.profile.action_space
        act = actions.clamp(-cfg.action_clip, cfg.action_clip)
        noise = self.profile.dynamics.action_noise_std
        if noise:
            act = (act + torch.randn_like(act) * noise).clamp(-cfg.action_clip, cfg.action_clip)
        if cfg.mode == "delta_qpos":
            desired = self.qpos[:, self.joints] + act * self.scales
        elif cfg.mode == "target_qpos":
            lo = torch.where(self.low.isfinite(), self.low, -1.0)
            hi = torch.where(self.high.isfinite(), self.high, 1.0)
            desired = (lo + hi + (hi - lo) * act) / 2
        else:
            desired = act
        self.ctrl[:, self.actuators] = torch.lerp(
            self.ctrl[:, self.actuators], desired.clamp(self.low, self.high), cfg.ema_alpha
        )
        stream = self._stream()
        overflow = torch.zeros_like(self.overflow)
        for _ in range(self.reference.n_substeps):
            self._wp.capture_launch(self.graph, stream=stream)
            overflow.bitwise_or_(self.overflow)
        if overflow.any():
            raise RuntimeError("MuJoCo Warp capacity exceeded during simulation")
        self.steps += 1
        self._observe()
        truncated = ~self.success & (self.steps >= self.reference.max_steps)
        return self.critic, self.reward, self.success, truncated, {"success": self.success}

    def close(self):
        self.reference.close()
