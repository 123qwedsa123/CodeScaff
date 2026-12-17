"""Task hooks and Graph-as-Policy-style scaffold program for the standalone reach-push example."""

from __future__ import annotations

from typing import Any, Mapping

import mujoco
import numpy as np
import torch

from codescaff.robot.mujoco_env import GenericMujocoEnv, TaskHooks

GOAL_XY = np.array([0.44, 0.0], dtype=np.float64)
GOAL_RADIUS = 0.060


def make_reach_push_hooks(
    max_steps: int = 65,
    goal_xy: tuple[float, float] = (0.44, 0.0),
    goal_radius: float = 0.060,
) -> TaskHooks:
    """Create ``TaskHooks`` with randomized puck openings and CodeScaff sparse terminal reward."""
    goal = np.array(goal_xy, dtype=np.float64)

    def reset_fn(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
        # Start arm pulled slightly back on the left side of the puck
        q1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_1")
        q2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_2")
        q3_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "joint_3")
        px_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "puck_x")
        py_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "puck_y")

        data.qpos[model.jnt_qposadr[q1_id]] = float(rng.uniform(-1.30, -1.00))
        data.qpos[model.jnt_qposadr[q2_id]] = float(rng.uniform(2.05, 2.30))
        data.qpos[model.jnt_qposadr[q3_id]] = float(rng.uniform(-1.15, -0.85))

        # Place puck 0.10-0.16m from the goal (joint offset is relative to body pos [0.32, 0.0])
        puck_x_offset = float(rng.uniform(-0.04, 0.02))
        puck_y_offset = float(rng.uniform(-0.06, 0.06))
        data.qpos[model.jnt_qposadr[px_id]] = puck_x_offset
        data.qpos[model.jnt_qposadr[py_id]] = puck_y_offset
        data.qvel[:] = 0.0

    def obs_fn(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        puck_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        puck_xy = data.xpos[puck_bid, :2]
        ee_xy = data.site_xpos[ee_sid, :2]
        return np.concatenate([goal - puck_xy, puck_xy - ee_xy]).astype(np.float32)

    def reward_fn(model: mujoco.MjModel, data: mujoco.MjData, step_count: int) -> tuple[float, bool, dict[str, Any]]:
        puck_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        puck_xy = data.xpos[puck_bid, :2]
        dist = float(np.linalg.norm(puck_xy - goal))
        won = dist <= float(goal_radius)
        # Clean sparse terminal payout (+1.0 on success, small time cost otherwise)
        reward = 1.0 if won else -0.005
        return reward, won, {"puck_goal_dist": dist}

    return TaskHooks(
        reset_fn=reset_fn,
        reward_fn=reward_fn,
        obs_fn=obs_fn,
        max_steps=int(max_steps),
    )


def make_warp_task(goal_xy=GOAL_XY, goal_radius=GOAL_RADIUS):
    """Batched counterpart of the public reach-push observation and reward hooks."""
    goal = None

    def task(env):
        nonlocal goal
        if goal is None or goal.device != env.device:
            goal = env.xpos.new_tensor(goal_xy)
        model = env.reference.model
        puck = env.xpos[:, model.body("puck").id, :2]
        tip = env.site_xpos[:, model.site("ee_tip").id, :2]
        delta = goal - puck
        won = torch.linalg.vector_norm(delta, dim=1) <= goal_radius
        return torch.cat((delta, puck - tip), 1), torch.where(won, 1.0, -0.005), won

    return task


class GraphAsPolicyPushScaffold:
    """Two-phase Jacobian-IK Graph-as-Policy scaffold program for tabletop puck pushing.

    Phase 0 (Approach): move the end-effector tip to a staging point behind the puck
    along the goal->puck line.
    Phase 1 (Push): drive the end-effector tip straight through the puck toward the goal.
    """

    name = "gap_reach_push_v1"

    def __init__(self, goal_xy: tuple[float, float] = (0.44, 0.0)) -> None:
        self.goal_xy = np.array(goal_xy, dtype=np.float64)
        self.phase = 0

    def reset(self, env: GenericMujocoEnv, info: Mapping[str, Any] | None = None) -> None:
        self.phase = 0

    def act(self, env: GenericMujocoEnv, actor_obs: np.ndarray, step_idx: int) -> np.ndarray:
        puck_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        ee_sid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        puck_xy = env.data.xpos[puck_bid, :2].copy()
        ee_xy = env.data.site_xpos[ee_sid, :2].copy()

        push_vec = self.goal_xy - puck_xy
        push_dist = float(np.linalg.norm(push_vec))
        push_dir = push_vec / max(push_dist, 1e-6)

        staging_xy = puck_xy - push_dir * 0.062
        if self.phase == 0:
            if float(np.linalg.norm(ee_xy - staging_xy)) < 0.030:
                self.phase = 1
            target_xy = staging_xy
        else:
            # Push directly through puck center toward goal
            target_xy = puck_xy + push_dir * 0.070

        err_xy = target_xy - ee_xy
        err_norm = float(np.linalg.norm(err_xy))
        step_xy = err_xy * min(1.0, 0.065 / max(err_norm, 1e-6))

        # Compute damped least-squares planar Jacobian IK using MuJoCo's native mj_jacSite
        jacp = np.zeros((3, env.model.nv), dtype=np.float64)
        jacr = np.zeros((3, env.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(env.model, env.data, jacp, jacr, ee_sid)
        J = jacp[:2, env.dof_adr]  # (2, action_dim)
        lam = 0.02
        dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(2), step_xy)
        target_q = env.data.qpos[env.qpos_adr] + dq
        return env.invert_target_qpos_to_action(target_q)
