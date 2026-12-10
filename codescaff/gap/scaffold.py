"""Stage 0.5 — Graph-as-Policy (GaP) Scaffold Synthesis & Demonstration Table Builder.

In CodeScaff, Stage 0.5 turns an agent-written or scripted *scaffold program* (such as a
Graph-as-Policy kinematic plan or finite-state controller) into:

1. A canonical ``table.npz`` demonstration table containing:
   - ``qpos``, ``qvel``: full MuJoCo simulator states along successful scaffold rollouts
   - ``actions``: normalized ``[-1, 1]`` robot actions for JSRL DemoGuide & RLPD
   - ``actor_obs``, ``critic_obs``, ``next_actor_obs``, ``next_critic_obs``, ``rewards``, ``dones``
   - ``gapdemo`` (>=0 for seed demo rows, -1 for forward-curriculum opening rows)
   - ``gapstep`` (step index within each demo)
   - ``tau`` (normalized progress in ``[0, 1]`` where ``0`` = opening, ``1`` = success onset)
   - ``t_left`` (seconds remaining until success onset; used by ``derive_auto_params``)
2. A held-out ``exam_starts.npz`` opening set guaranteed disjoint from training openings
   under ``codescaff.pipeline.overlap.EXAM_LINF``.

Researchers can plug in either:
- A local Python ``ScaffoldProgram`` (for rapid iteration or deterministic tasks), or
- An external LLM / Graph-as-Policy code-generation agent via ``ExternalAgentBridge``
  (using the pinned Apache-2.0 upstream repos listed in ``upstream.json``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from codescaff.pipeline.overlap import EXAM_LINF, near_mask, overlap_count, repeats
from codescaff.robot.mujoco_env import GenericMujocoEnv


class ScaffoldProgram(Protocol):
    """Protocol implemented by any Graph-as-Policy or scripted scaffold controller."""

    name: str

    def reset(self, env: GenericMujocoEnv, info: Mapping[str, Any] | None = None) -> None:
        """Reset internal program state for a new episode."""

    def act(self, env: GenericMujocoEnv, actor_obs: np.ndarray, step_idx: int) -> np.ndarray:
        """Return a normalized action vector in ``[-1, 1]`` for the current state."""


@dataclass
class ScaffoldCollectionConfig:
    """Configuration for collecting Stage 0.5 scaffold demonstrations."""

    num_attempts: int = 32
    min_success_demos: int = 4
    num_forward_openings: int = 48
    num_exam_openings: int = 24
    exam_linf: float = EXAM_LINF
    seed: int = 0
    keep_failed_openings_for_forward: bool = True


@dataclass
class ScaffoldCollectionReport:
    """Structured summary produced by Stage 0.5 scaffold demo collection."""

    program_name: str
    attempts: int
    success_demos: int
    success_rate: float
    demo_rows: int
    forward_opening_rows: int
    exam_rows: int
    exam_overlap: int
    mean_demo_length: float
    table_path: str | None = None
    exam_path: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _sample_disjoint_openings(
    env: GenericMujocoEnv,
    count: int,
    rng: np.random.Generator,
    avoid_qpos: np.ndarray | None = None,
    linf: float = EXAM_LINF,
    max_multiplier: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``count`` unique opening ``(qpos, qvel)`` states disjoint from ``avoid_qpos``."""
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    budget = max(count * max_multiplier, count + 16)
    for _ in range(budget):
        if len(qpos_list) >= count:
            break
        env.reset(rng=rng)
        q = env.data.qpos.copy()
        v = env.data.qvel.copy()
        if avoid_qpos is not None and len(avoid_qpos) > 0:
            if bool(near_mask(q[None, :], avoid_qpos, linf=linf).any()):
                continue
        if qpos_list:
            existing = np.stack(qpos_list, axis=0)
            if bool(near_mask(q[None, :], existing, linf=linf).any()):
                continue
        qpos_list.append(q)
        qvel_list.append(v)

    if not qpos_list:
        return (
            np.zeros((0, env.model.nq), dtype=np.float64),
            np.zeros((0, env.model.nv), dtype=np.float64),
        )
    return np.stack(qpos_list, axis=0), np.stack(qvel_list, axis=0)


def collect_scaffold_demos(
    env: GenericMujocoEnv,
    program: ScaffoldProgram,
    cfg: ScaffoldCollectionConfig | None = None,
    out_dir: str | Path | None = None,
    opening_sampler: Callable[[GenericMujocoEnv, np.random.Generator], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], ScaffoldCollectionReport]:
    """Run ``program`` in ``env`` to build canonical ``table.npz`` and disjoint ``exam_starts.npz``."""
    cfg = cfg or ScaffoldCollectionConfig()
    rng = np.random.default_rng(int(cfg.seed))

    # 1. Sample held-out exam openings first so every training opening is guaranteed disjoint.
    exam_qpos, exam_qvel = _sample_disjoint_openings(
        env, int(cfg.num_exam_openings), rng=rng, avoid_qpos=None, linf=float(cfg.exam_linf)
    )

    # 2. Run scaffold program attempts on fresh, exam-disjoint openings.
    rows_qpos: list[np.ndarray] = []
    rows_qvel: list[np.ndarray] = []
    rows_actions: list[np.ndarray] = []
    rows_a_obs: list[np.ndarray] = []
    rows_c_obs: list[np.ndarray] = []
    rows_na_obs: list[np.ndarray] = []
    rows_nc_obs: list[np.ndarray] = []
    rows_rew: list[float] = []
    rows_done: list[bool] = []
    rows_gapdemo: list[int] = []
    rows_gapstep: list[int] = []
    rows_tau: list[float] = []
    rows_t_left: list[float] = []

    forward_openings_qpos: list[np.ndarray] = []
    forward_openings_qvel: list[np.ndarray] = []
    demo_lengths: list[int] = []
    demo_id = 0

    for attempt in range(int(cfg.num_attempts)):
        if opening_sampler is not None:
            q0, v0 = opening_sampler(env, rng)
            if len(exam_qpos) > 0 and bool(near_mask(q0[None, :], exam_qpos, linf=float(cfg.exam_linf)).any()):
                continue
            env.reset(qpos=q0, qvel=v0)
        else:
            # Ensure opening is exam-disjoint
            for _ in range(16):
                env.reset(rng=rng)
                q0 = env.data.qpos.copy()
                v0 = env.data.qvel.copy()
                if len(exam_qpos) == 0 or not bool(
                    near_mask(q0[None, :], exam_qpos, linf=float(cfg.exam_linf)).any()
                ):
                    break

        a_obs = env.get_actor_obs()
        c_obs = env.get_critic_obs()
        program.reset(env, {"attempt": attempt})

        ep_qpos: list[np.ndarray] = []
        ep_qvel: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_a_obs: list[np.ndarray] = []
        ep_c_obs: list[np.ndarray] = []
        ep_na_obs: list[np.ndarray] = []
        ep_nc_obs: list[np.ndarray] = []
        ep_rew: list[float] = []
        ep_done: list[bool] = []
        won = False

        for step_idx in range(env.max_episode_steps):
            st_q = env.data.qpos.copy()
            st_v = env.data.qvel.copy()
            act = np.clip(np.asarray(program.act(env, a_obs, step_idx), dtype=np.float32), -1.0, 1.0)
            _, rew, term, trunc, info = env.step(act)
            na_obs = env.get_actor_obs()
            nc_obs = env.get_critic_obs()

            ep_qpos.append(st_q)
            ep_qvel.append(st_v)
            ep_act.append(act)
            ep_a_obs.append(a_obs.copy())
            ep_c_obs.append(c_obs.copy())
            ep_na_obs.append(na_obs.copy())
            ep_nc_obs.append(nc_obs.copy())
            ep_rew.append(float(rew))
            ep_done.append(bool(term))

            a_obs, c_obs = na_obs, nc_obs
            if info.get("success", False):
                won = True
                break
            if term or trunc:
                break

        if won and len(ep_qpos) >= 2:
            length = len(ep_qpos)
            demo_lengths.append(length)
            denom = max(length - 1, 1)
            for s_idx in range(length):
                rows_qpos.append(ep_qpos[s_idx])
                rows_qvel.append(ep_qvel[s_idx])
                rows_actions.append(ep_act[s_idx])
                rows_a_obs.append(ep_a_obs[s_idx])
                rows_c_obs.append(ep_c_obs[s_idx])
                rows_na_obs.append(ep_na_obs[s_idx])
                rows_nc_obs.append(ep_nc_obs[s_idx])
                rows_rew.append(ep_rew[s_idx])
                rows_done.append(ep_done[s_idx])
                rows_gapdemo.append(demo_id)
                rows_gapstep.append(s_idx)
                rows_tau.append(float(s_idx / denom))
                rows_t_left.append(float((length - 1 - s_idx) * env.control_dt))
            forward_openings_qpos.append(ep_qpos[0])
            forward_openings_qvel.append(ep_qvel[0])
            demo_id += 1
        elif cfg.keep_failed_openings_for_forward and ep_qpos:
            # Failed openings are valuable forward-curriculum targets for RL to surpass the scaffold!
            forward_openings_qpos.append(ep_qpos[0])
            forward_openings_qvel.append(ep_qvel[0])

    if demo_id < int(cfg.min_success_demos):
        raise RuntimeError(
            f"Scaffold program {getattr(program, 'name', type(program).__name__)!r} produced only "
            f"{demo_id} successful demos out of {cfg.num_attempts} attempts "
            f"(min_success_demos={cfg.min_success_demos})."
        )

    # 3. Top up forward-curriculum opening rows (gapdemo = -1, tau = 0.0), disjoint from exam.
    extra_needed = max(int(cfg.num_forward_openings) - len(forward_openings_qpos), 0)
    if extra_needed > 0:
        avoid = exam_qpos
        if forward_openings_qpos:
            avoid = np.concatenate([avoid, np.stack(forward_openings_qpos, axis=0)], axis=0)
        ex_q, ex_v = _sample_disjoint_openings(
            env, extra_needed, rng=rng, avoid_qpos=avoid, linf=float(cfg.exam_linf)
        )
        for q, v in zip(ex_q, ex_v):
            forward_openings_qpos.append(q)
            forward_openings_qvel.append(v)

    # Deduplicate forward openings
    if forward_openings_qpos:
        fwd_q_arr = np.stack(forward_openings_qpos, axis=0)
        fwd_v_arr = np.stack(forward_openings_qvel, axis=0)
        keep_mask = ~repeats(fwd_q_arr, linf=float(cfg.exam_linf))
        fwd_q_arr = fwd_q_arr[keep_mask]
        fwd_v_arr = fwd_v_arr[keep_mask]
    else:
        fwd_q_arr = np.zeros((0, env.model.nq), dtype=np.float64)
        fwd_v_arr = np.zeros((0, env.model.nv), dtype=np.float64)

    demo_row_count = len(rows_qpos)
    zero_act = np.zeros((env.action_dim,), dtype=np.float32)
    zero_a = np.zeros((env.actor_obs_dim,), dtype=np.float32)
    zero_c = np.zeros((env.critic_obs_dim,), dtype=np.float32)

    for q, v in zip(fwd_q_arr, fwd_v_arr):
        rows_qpos.append(q)
        rows_qvel.append(v)
        rows_actions.append(zero_act)
        rows_a_obs.append(zero_a)
        rows_c_obs.append(zero_c)
        rows_na_obs.append(zero_a)
        rows_nc_obs.append(zero_c)
        rows_rew.append(0.0)
        rows_done.append(False)
        rows_gapdemo.append(-1)
        rows_gapstep.append(0)
        rows_tau.append(0.0)
        rows_t_left.append(0.0)

    table: dict[str, np.ndarray] = {
        "qpos": np.stack(rows_qpos, axis=0).astype(np.float64),
        "qvel": np.stack(rows_qvel, axis=0).astype(np.float64),
        "actions": np.stack(rows_actions, axis=0).astype(np.float32),
        "actor_obs": np.stack(rows_a_obs, axis=0).astype(np.float32),
        "critic_obs": np.stack(rows_c_obs, axis=0).astype(np.float32),
        "next_actor_obs": np.stack(rows_na_obs, axis=0).astype(np.float32),
        "next_critic_obs": np.stack(rows_nc_obs, axis=0).astype(np.float32),
        "rewards": np.asarray(rows_rew, dtype=np.float32),
        "dones": np.asarray(rows_done, dtype=np.bool_),
        "gapdemo": np.asarray(rows_gapdemo, dtype=np.int64),
        "gapstep": np.asarray(rows_gapstep, dtype=np.int64),
        "tau": np.asarray(rows_tau, dtype=np.float32),
        "t_left": np.asarray(rows_t_left, dtype=np.float32),
    }
    exam: dict[str, np.ndarray] = {
        "qpos": exam_qpos.astype(np.float64),
        "qvel": exam_qvel.astype(np.float64),
    }

    # Verify zero overlap between forward openings and held-out exam
    ov = overlap_count(fwd_q_arr, exam_qpos, linf=float(cfg.exam_linf)) if len(fwd_q_arr) and len(exam_qpos) else 0
    if ov > 0:
        raise RuntimeError(f"Exam-disjointness gate failed: {ov} training openings overlap held-out exam.")

    table_path: str | None = None
    exam_path: str | None = None
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        tp = out / "table.npz"
        ep = out / "exam_starts.npz"
        save_demo_table(tp, table)
        np.savez_compressed(ep, **exam)
        table_path = str(tp)
        exam_path = str(ep)

    report = ScaffoldCollectionReport(
        program_name=getattr(program, "name", type(program).__name__),
        attempts=int(cfg.num_attempts),
        success_demos=demo_id,
        success_rate=float(demo_id / max(int(cfg.num_attempts), 1)),
        demo_rows=demo_row_count,
        forward_opening_rows=int(len(fwd_q_arr)),
        exam_rows=int(len(exam_qpos)),
        exam_overlap=ov,
        mean_demo_length=float(np.mean(demo_lengths)) if demo_lengths else 0.0,
        table_path=table_path,
        exam_path=exam_path,
    )
    return table, exam, report


def save_demo_table(path: str | Path, table: Mapping[str, np.ndarray]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in table.items()})
    return out


def load_demo_table(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def load_upstream_pins() -> dict[str, Any]:
    """Read the pinned Apache-2.0 Graph-as-Policy upstream repository metadata."""
    p = Path(__file__).resolve().parent / "upstream.json"
    return json.loads(p.read_text(encoding="utf-8"))


class ExternalAgentBridge:
    """Adapter contract for plugging an LLM / Graph-as-Policy code-synthesis agent into Stage 0.5.

    Subclass or pass a ``synthesizer(task_spec, feedback) -> ScaffoldProgram`` callable to run
    iterative agent-written program refinement until the target demo yield is achieved.
    """

    def __init__(
        self,
        synthesizer: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], ScaffoldProgram],
        max_rounds: int = 3,
    ) -> None:
        self.synthesizer = synthesizer
        self.max_rounds = max(int(max_rounds), 1)

    def synthesize_and_collect(
        self,
        env: GenericMujocoEnv,
        task_spec: Mapping[str, Any],
        cfg: ScaffoldCollectionConfig | None = None,
        out_dir: str | Path | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], ScaffoldCollectionReport]:
        cfg = cfg or ScaffoldCollectionConfig()
        feedback: list[dict[str, Any]] = []
        last_err: Exception | None = None
        for r in range(self.max_rounds):
            program = self.synthesizer(task_spec, feedback)
            try:
                return collect_scaffold_demos(env, program, cfg=cfg, out_dir=out_dir)
            except RuntimeError as exc:
                last_err = exc
                feedback.append({"round": r, "error": str(exc)})
        raise RuntimeError(
            f"ExternalAgentBridge exhausted {self.max_rounds} rounds without meeting "
            f"min_success_demos={cfg.min_success_demos}: {last_err}"
        )
