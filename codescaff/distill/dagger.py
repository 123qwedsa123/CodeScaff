"""Stage 4 — Iterative DAgger (Dataset Aggregation) with Exact-State Teacher Relabelling.

Implements CodeScaff Stage 4 (Ross et al., AISTATS 2011):
  1. Roll out the visual student policy (optionally blended with teacher probability ``beta``)
     over fresh exam-disjoint openings.
  2. At every visited state along the student's trajectory, capture the exact simulator
     state via ``env.save_state()``, render the student's multi-camera RGB observations and
     proprioception, and query the privileged Stage 1 teacher for the corrective label.
  3. Pool the newly relabelled episodes with the base visual dataset, fine-tune the
     student with SWA, evaluate on validation openings, and gate round acceptance.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from codescaff.distill.bc import VisualBCConfig, train_visual_bc
from codescaff.distill.dataset import VisualDemoDataset, VisualEpisode
from codescaff.distill.evaluate import EvalConfig, evaluate_visual_policy
from codescaff.distill.policy import VisualActionChunkPolicy
from codescaff.distributed import on_primary, rank
from codescaff.robot.mujoco_env import GenericMujocoEnv


@dataclass
class DaggerConfig:
    """Configuration for Stage 4 iterative DAgger."""

    rounds: int = 2
    episodes_per_round: int = 12
    beta_schedule: tuple[float, ...] = (0.25, 0.0)
    exec_horizon: int = 4
    relabel_only_failures: bool = False
    accept_tolerance: float = 0.0  # Accept round if eval >= best - accept_tolerance
    finetune_bc: VisualBCConfig = field(
        default_factory=lambda: VisualBCConfig(epochs=15, batch_size=32, lr=5e-4, swa_last_k=3)
    )
    seed: int = 0


def _collect_dagger_round_episodes(
    env: GenericMujocoEnv,
    teacher_act_fn: Callable[[np.ndarray], np.ndarray],
    student: VisualActionChunkPolicy,
    opening_qpos: np.ndarray,
    opening_qvel: np.ndarray | None,
    *,
    num_episodes: int,
    beta: float,
    exec_horizon: int,
    relabel_only_failures: bool,
    rng: np.random.Generator,
    round_idx: int,
) -> tuple[list[VisualEpisode], dict[str, Any]]:
    """Roll out student (mixed with teacher at prob ``beta``) and relabel every visited state."""
    cam_names = [c.name for c in env.profile.cameras]
    exec_h = max(1, min(int(exec_horizon), int(student.cfg.chunk_size)))

    collected: list[VisualEpisode] = []
    student_wins = 0
    teacher_exec_steps = 0
    student_exec_steps = 0
    total_relabelled_steps = 0

    for ep_i in range(int(num_episodes)):
        idx = int(rng.integers(0, len(opening_qpos)))
        q0 = opening_qpos[idx]
        v0 = opening_qvel[idx] if opening_qvel is not None else None
        env.reset(qpos=q0, qvel=v0, rng=rng)
        a_obs = env.get_actor_obs()

        frames: dict[str, list[np.ndarray]] = {c: [] for c in cam_names}
        states: list[np.ndarray] = []
        teacher_labels: list[np.ndarray] = []
        won = False

        chunk: np.ndarray | None = None
        chunk_ptr = exec_h

        for _ in range(env.max_episode_steps):
            # Exact-state snapshot ensures relabelling is strictly side-effect free
            snap = env.save_state()
            cams = env.render_cameras()
            proprio = env.get_proprio()
            t_act = np.clip(np.asarray(teacher_act_fn(a_obs), dtype=np.float32), -1.0, 1.0)
            env.load_state(snap)

            for c in cam_names:
                frames[c].append(cams[c])
            states.append(proprio)
            teacher_labels.append(t_act)
            total_relabelled_steps += 1

            # Choose executed action according to DAgger beta schedule
            use_teacher = bool(beta > 0.0 and rng.random() < beta)
            if use_teacher:
                exec_act = t_act
                teacher_exec_steps += 1
                chunk = None  # Force fresh student chunk after teacher intervention
            else:
                if chunk is None or chunk_ptr >= exec_h:
                    chunk = student.predict_chunk(cams, proprio)
                    chunk_ptr = 0
                exec_act = np.clip(chunk[chunk_ptr], -1.0, 1.0)
                chunk_ptr += 1
                student_exec_steps += 1

            _, _, term, trunc, info = env.step(exec_act)
            a_obs = env.get_actor_obs()
            if info.get("success", False):
                won = True
                break
            if term or trunc:
                break

        if won:
            student_wins += 1

        if (not relabel_only_failures or not won) and teacher_labels:
            collected.append(
                VisualEpisode(
                    images={c: np.stack(frames[c], axis=0) for c in cam_names},
                    states=np.stack(states, axis=0).astype(np.float32),
                    actions=np.stack(teacher_labels, axis=0).astype(np.float32),
                    success=won,
                    source=f"dagger_r{round_idx}",
                    meta={"round": round_idx, "beta": float(beta), "opening_index": idx},
                )
            )

    return collected, {
        "round": round_idx,
        "beta": float(beta),
        "rollout_episodes": int(num_episodes),
        "rollout_success_rate": float(student_wins / max(int(num_episodes), 1)),
        "collected_episodes": len(collected),
        "relabelled_steps": total_relabelled_steps,
        "teacher_exec_steps": teacher_exec_steps,
        "student_exec_steps": student_exec_steps,
    }


def run_dagger(
    env: GenericMujocoEnv,
    teacher_act_fn: Callable[[np.ndarray], np.ndarray],
    initial_student: VisualActionChunkPolicy,
    base_dataset: VisualDemoDataset,
    opening_qpos: np.ndarray,
    opening_qvel: np.ndarray | None = None,
    *,
    cfg: DaggerConfig | None = None,
    eval_qpos: np.ndarray | None = None,
    eval_qvel: np.ndarray | None = None,
    out_dir: str | Path | None = None,
) -> tuple[VisualActionChunkPolicy, VisualDemoDataset, dict[str, Any]]:
    """Run multi-round iterative DAgger with exact-state teacher relabelling and gating."""
    cfg = cfg or DaggerConfig()
    rng = np.random.default_rng(int(cfg.seed))

    pooled = base_dataset.clone_with_extra([])
    best_student = deepcopy(initial_student)
    current_student = deepcopy(initial_student)

    eval_q = eval_qpos if eval_qpos is not None else opening_qpos
    eval_v = eval_qvel if eval_qpos is not None else opening_qvel
    eval_cfg = EvalConfig(episodes=min(16, len(eval_q)), exec_horizon=cfg.exec_horizon, seed=cfg.seed + 500)

    baseline_eval = on_primary(evaluate_visual_policy, env, best_student, eval_q, eval_v, cfg=eval_cfg)
    best_score = float(baseline_eval["success_rate"])
    rounds_report: list[dict[str, Any]] = []

    for r in range(int(cfg.rounds)):
        beta = (
            float(cfg.beta_schedule[r])
            if r < len(cfg.beta_schedule)
            else float(cfg.beta_schedule[-1] if cfg.beta_schedule else 0.0)
        )
        new_eps, collect_stats = on_primary(
            _collect_dagger_round_episodes,
            env=env,
            teacher_act_fn=teacher_act_fn,
            student=current_student,
            opening_qpos=opening_qpos,
            opening_qvel=opening_qvel,
            num_episodes=int(cfg.episodes_per_round),
            beta=beta,
            exec_horizon=int(cfg.exec_horizon),
            relabel_only_failures=bool(cfg.relabel_only_failures),
            rng=rng,
            round_idx=r,
        )
        pooled.extend(new_eps)

        ft_cfg = deepcopy(cfg.finetune_bc)
        ft_cfg.seed = int(cfg.seed) + (r + 1) * 31
        round_out = Path(out_dir) / f"round_{r}" if out_dir is not None else None
        candidate_student, train_stats = train_visual_bc(
            pooled,
            cfg=ft_cfg,
            init_policy=current_student,
            out_dir=round_out,
        )

        round_eval = on_primary(evaluate_visual_policy, env, candidate_student, eval_q, eval_v, cfg=eval_cfg)
        score = float(round_eval["success_rate"])
        accepted = score >= (best_score - float(cfg.accept_tolerance))
        if accepted:
            best_score = max(best_score, score)
            best_student = deepcopy(candidate_student)
            current_student = candidate_student
        else:
            # Roll back active student to best verified round
            current_student = deepcopy(best_student)

        rounds_report.append(
            {
                **collect_stats,
                "pooled_episodes": len(pooled.episodes),
                "pooled_frames": len(pooled),
                "train_initial_loss": train_stats["initial_loss"],
                "train_final_loss": train_stats["final_loss"],
                "eval": round_eval,
                "accepted": accepted,
            }
        )

    best_bundle_dir: str | None = None
    if out_dir is not None and rank() == 0:
        best_bundle_dir = str(best_student.save_bundle(Path(out_dir) / "best_student", pooled.contract))

    summary = {
        "rounds": int(cfg.rounds),
        "baseline_eval": baseline_eval,
        "best_success_rate": best_score,
        "final_pooled_episodes": len(pooled.episodes),
        "final_pooled_frames": len(pooled),
        "best_bundle_dir": best_bundle_dir,
        "round_history": rounds_report,
    }
    return best_student, pooled, summary
