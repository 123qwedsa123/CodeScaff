"""Stage 5 — Closed-Loop Evaluation & Exam-Disjointness Verification.

Supports evaluating:
  - State-based policies (scaffold programs or Stage 1 FlashSAC teachers)
  - Visual action-chunk policies (Stage 3 BC or Stage 4 DAgger students) with
    receding-horizon chunk execution and real multi-camera offscreen rendering
  - L-inf exam-disjointness gate against training openings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from codescaff.distill.policy import VisualActionChunkPolicy
from codescaff.pipeline.overlap import EXAM_LINF, overlap_count
from codescaff.robot.mujoco_env import GenericMujocoEnv


@dataclass
class EvalConfig:
    """Configuration for closed-loop policy evaluation."""

    episodes: int = 16
    exec_horizon: int = 4  # Re-query visual policy every exec_horizon steps (<= chunk_size)
    seed: int = 0


def check_exam_disjoint(
    train_qpos: np.ndarray,
    exam_qpos: np.ndarray,
    linf: float = EXAM_LINF,
) -> dict[str, Any]:
    """Verify zero L-inf overlap between training openings and held-out exam openings."""
    ov = overlap_count(train_qpos, exam_qpos, linf=float(linf)) if len(train_qpos) and len(exam_qpos) else 0
    return {
        "train_count": int(len(train_qpos)),
        "exam_count": int(len(exam_qpos)),
        "overlap_count": int(ov),
        "linf": float(linf),
        "disjoint": ov == 0,
    }


def evaluate_state_policy(
    env: GenericMujocoEnv,
    act_fn: Callable[[np.ndarray, int], np.ndarray],
    opening_qpos: np.ndarray,
    opening_qvel: np.ndarray | None = None,
    cfg: EvalConfig | None = None,
    on_episode_reset: Callable[[GenericMujocoEnv, int], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a state-based controller or RL teacher in ``env`` on given openings."""
    cfg = cfg or EvalConfig()
    n_ep = min(int(cfg.episodes), len(opening_qpos)) if len(opening_qpos) > 0 else int(cfg.episodes)
    rng = np.random.default_rng(int(cfg.seed))

    wins = 0
    returns: list[float] = []
    lengths: list[int] = []

    for i in range(n_ep):
        q0 = opening_qpos[i % len(opening_qpos)] if len(opening_qpos) > 0 else None
        v0 = opening_qvel[i % len(opening_qvel)] if opening_qvel is not None and len(opening_qvel) > 0 else None
        env.reset(qpos=q0, qvel=v0, rng=rng)
        a_obs = env.get_actor_obs()
        if on_episode_reset is not None:
            on_episode_reset(env, i)

        ep_ret = 0.0
        ep_won = False
        steps = 0
        for step_idx in range(env.max_episode_steps):
            act = np.clip(np.asarray(act_fn(a_obs, step_idx), dtype=np.float32), -1.0, 1.0)
            _, rew, term, trunc, info = env.step(act)
            a_obs = env.get_actor_obs()
            ep_ret += float(rew)
            steps += 1
            if info.get("success", False):
                ep_won = True
            if term or trunc:
                break

        wins += int(ep_won)
        returns.append(ep_ret)
        lengths.append(steps)

    return {
        "episodes": n_ep,
        "successes": wins,
        "success_rate": float(wins / max(n_ep, 1)),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
    }


def evaluate_visual_policy(
    env: GenericMujocoEnv,
    policy: VisualActionChunkPolicy,
    opening_qpos: np.ndarray,
    opening_qvel: np.ndarray | None = None,
    cfg: EvalConfig | None = None,
) -> dict[str, Any]:
    """Evaluate a visual action-chunk student policy with receding-horizon chunk execution."""
    cfg = cfg or EvalConfig()
    exec_h = max(1, min(int(cfg.exec_horizon), int(policy.cfg.chunk_size)))
    n_ep = min(int(cfg.episodes), len(opening_qpos)) if len(opening_qpos) > 0 else int(cfg.episodes)
    rng = np.random.default_rng(int(cfg.seed))

    wins = 0
    returns: list[float] = []
    lengths: list[int] = []

    for i in range(n_ep):
        q0 = opening_qpos[i % len(opening_qpos)] if len(opening_qpos) > 0 else None
        v0 = opening_qvel[i % len(opening_qvel)] if opening_qvel is not None and len(opening_qvel) > 0 else None
        env.reset(qpos=q0, qvel=v0, rng=rng)

        ep_ret = 0.0
        ep_won = False
        steps = 0
        chunk: np.ndarray | None = None
        chunk_ptr = exec_h

        for _ in range(env.max_episode_steps):
            if chunk is None or chunk_ptr >= exec_h:
                cams = env.render_cameras()
                proprio = env.get_proprio()
                chunk = policy.predict_chunk(cams, proprio)
                chunk_ptr = 0
            act = np.clip(chunk[chunk_ptr], -1.0, 1.0)
            chunk_ptr += 1

            _, rew, term, trunc, info = env.step(act)
            ep_ret += float(rew)
            steps += 1
            if info.get("success", False):
                ep_won = True
            if term or trunc:
                break

        wins += int(ep_won)
        returns.append(ep_ret)
        lengths.append(steps)

    return {
        "episodes": n_ep,
        "successes": wins,
        "success_rate": float(wins / max(n_ep, 1)),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
        "exec_horizon": exec_h,
    }
