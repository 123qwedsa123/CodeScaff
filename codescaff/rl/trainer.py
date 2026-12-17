"""Robot-agnostic FlashRFCL Teacher Trainer.

Connects all Stage 1 CodeScaff components into one clean, portable loop:
  - ``VectorMujocoEnv`` (any robot described by ``RobotProfile`` + ``TaskHooks``)
  - ``PerDemoRFCLCurriculum`` (Reverse + Forward curriculum, Shared Frontier, Jump-RFCL)
  - ``DemoGuideController`` (JSRL demonstration-guided prefixes, unguided frontier gating)
  - ``AsymmetricTorchNStepBuffer`` (n-step asymmetric replay + optional reservoir + RLPD mixing)
  - ``FlashSACAgent`` (Unit-normalized categorical distributional critic + Q-filtered demo BC)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from codescaff.distributed import rank, resolve_device, world_size
from codescaff.rl.curriculum import (
    SRC_MAIN,
    PerDemoRFCLCurriculum,
    RFCLCurriculumConfig,
    derive_auto_params,
)
from codescaff.rl.demo_guide import DemoGuideConfig, DemoGuideController
from codescaff.rl.flash_sac import (
    AsymmetricTorchNStepBuffer,
    FlashSACAgent,
    FlashSACConfig,
    sample_mixed_replay_batch,
)
from codescaff.rl.recipe import ALL_TEACHER_PRESETS, DEFAULT_PRESET
from codescaff.robot.mujoco_env import VectorMujocoEnv
from codescaff.robot.warp_env import WarpMujocoEnv


@dataclass
class TrainerConfig:
    """Configuration for portable Stage 1 FlashRFCL teacher training."""

    preset: str = DEFAULT_PRESET
    total_steps: int = 20_000
    warmup_steps: int = 512
    updates_per_step: int = 1
    eval_every: int = 2_000
    eval_episodes: int = 16
    seed: int = 0
    device: str = "auto"

    # Replay buffer
    buffer_size: int = 200_000
    reservoir_size: int = 50_000
    reservoir_frac: float = 0.25
    batch_size: int = 256
    rlpd_offline_frac: float = 0.0

    # Algorithm & curriculum configs
    auto_from_demos: bool = True
    flash_sac: FlashSACConfig = field(default_factory=FlashSACConfig)
    curriculum: RFCLCurriculumConfig = field(default_factory=RFCLCurriculumConfig)
    demo_guide: DemoGuideConfig = field(default_factory=DemoGuideConfig)


def build_offline_demo_buffer(
    table: Mapping[str, torch.Tensor | np.ndarray],
    actor_obs_dim: int,
    critic_obs_dim: int,
    action_dim: int,
    gamma: float,
    device: torch.device,
) -> AsymmetricTorchNStepBuffer | None:
    """Populate a 1-step offline replay buffer from demo transitions (for RLPD ablation)."""
    needed = ("actor_obs", "critic_obs", "actions", "next_actor_obs", "next_critic_obs", "rewards", "dones")
    if not all(k in table for k in needed):
        return None
    n = int(len(table["actions"]))
    if n == 0:
        return None
    buf = AsymmetricTorchNStepBuffer(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        action_dim=action_dim,
        max_length=max(n + 16, 64),
        min_length=1,
        n_step=1,
        gamma=gamma,
        device=device,
    )
    a_obs = torch.as_tensor(table["actor_obs"], dtype=torch.float32, device=device)
    c_obs = torch.as_tensor(table["critic_obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(table["actions"], dtype=torch.float32, device=device)
    na_obs = torch.as_tensor(table["next_actor_obs"], dtype=torch.float32, device=device)
    nc_obs = torch.as_tensor(table["next_critic_obs"], dtype=torch.float32, device=device)
    rew = torch.as_tensor(table["rewards"], dtype=torch.float32, device=device)
    done = torch.as_tensor(table["dones"], dtype=torch.bool, device=device)
    trunc = torch.zeros_like(done)
    is_demo = torch.ones_like(done)
    buf.add(
        actor_obs=a_obs,
        critic_obs=c_obs,
        action=act,
        reward=rew,
        terminated=done,
        truncated=trunc,
        next_actor_obs=na_obs,
        next_critic_obs=nc_obs,
        won=done,
        is_demo_act=is_demo,
    )
    buf.clear_n_step_queue()
    return buf


class FlashRFCLTrainer:
    """End-to-end Stage 1 FlashSAC + Reverse/Forward Curriculum + JSRL DemoGuide trainer."""

    def __init__(
        self,
        env: VectorMujocoEnv | WarpMujocoEnv,
        table: Mapping[str, np.ndarray | torch.Tensor],
        cfg: TrainerConfig | None = None,
        eval_env: VectorMujocoEnv | None = None,
        on_log: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.env = env
        self.eval_env = eval_env or env
        self.cfg = cfg or TrainerConfig()
        self.on_log = on_log
        self.device = resolve_device(self.cfg.device)

        worker_seed = int(self.cfg.seed) + rank()
        torch.manual_seed(worker_seed)
        np.random.seed(worker_seed)

        # Apply preset defaults onto sub-configs only where caller kept dataclass defaults
        preset = ALL_TEACHER_PRESETS.get(self.cfg.preset, {})
        if "demo_guide_frac" in preset and self.cfg.demo_guide.guide_frac == DemoGuideConfig.guide_frac:
            self.cfg.demo_guide.guide_frac = float(preset["demo_guide_frac"])
            self.cfg.demo_guide.enabled = self.cfg.demo_guide.guide_frac > 0.0
        if "demo_bc_weight" in preset and self.cfg.flash_sac.demo_bc_weight == FlashSACConfig.demo_bc_weight:
            self.cfg.flash_sac.demo_bc_weight = float(preset["demo_bc_weight"])
        if "demo_bc_q_filter" in preset and self.cfg.flash_sac.demo_bc_q_filter == FlashSACConfig.demo_bc_q_filter:
            self.cfg.flash_sac.demo_bc_q_filter = bool(preset["demo_bc_q_filter"])
        if "openings_only" in preset and not self.cfg.curriculum.openings_only:
            self.cfg.curriculum.openings_only = bool(preset["openings_only"])

        # Convert table to tensors on device for curriculum + qpos/qvel indexing
        self.table_tensors: dict[str, torch.Tensor] = {}
        for k, v in table.items():
            if isinstance(v, torch.Tensor):
                self.table_tensors[k] = v.to(self.device)
            elif isinstance(v, np.ndarray) and (np.issubdtype(v.dtype, np.number) or v.dtype == np.bool_):
                self.table_tensors[k] = torch.as_tensor(v, device=self.device)

        self.table_qpos_np = np.asarray(table["qpos"], dtype=np.float64)
        self.table_qvel_np = np.asarray(table["qvel"], dtype=np.float64)

        # Auto-derive horizon gamma and n_step from demo lengths when enabled
        self.auto_params: dict[str, Any] = {}
        if self.cfg.auto_from_demos:
            self.auto_params = derive_auto_params(self.table_tensors, control_dt=self.env.control_dt)
            self.cfg.flash_sac.gamma = float(self.auto_params["gamma"])
            self.cfg.flash_sac.n_step = int(self.auto_params["n_step"])

        # Ensure batch_size and CPU/CUDA AMP flags are valid
        self.cfg.flash_sac.batch_size = int(self.cfg.batch_size)
        if self.device.type != "cuda":
            self.cfg.flash_sac.use_amp = False

        # Core components
        self.curriculum = PerDemoRFCLCurriculum(
            T=self.table_tensors,
            device=self.device,
            cfg=self.cfg.curriculum,
            seed=worker_seed,
            control_dt=self.env.control_dt,
        )
        self.demo_guide = DemoGuideController(
            table=self.table_tensors,
            num_worlds=self.env.num_envs,
            action_dim=self.env.action_dim,
            cfg=replace(self.cfg.demo_guide, seed=self.cfg.demo_guide.seed + rank()),
            device=self.device,
        )
        if world_size() > 1:
            self.cfg.flash_sac = replace(self.cfg.flash_sac, sync_mode="grad")
        self.agent = FlashSACAgent(
            actor_obs_dim=self.env.actor_obs_dim,
            critic_obs_dim=self.env.critic_obs_dim,
            action_dim=self.env.action_dim,
            num_worlds=self.env.num_envs,
            cfg=self.cfg.flash_sac,
            device=self.device,
        )
        self.agent.sync_distributed(broadcast_from_0=True)
        self.buffer = AsymmetricTorchNStepBuffer(
            actor_obs_dim=self.env.actor_obs_dim,
            critic_obs_dim=self.env.critic_obs_dim,
            action_dim=self.env.action_dim,
            max_length=int(self.cfg.buffer_size),
            min_length=max(int(self.cfg.warmup_steps), int(self.cfg.batch_size)),
            n_step=int(self.cfg.flash_sac.n_step),
            gamma=float(self.cfg.flash_sac.gamma),
            device=self.device,
            reservoir_capacity=int(self.cfg.reservoir_size),
        )
        self.offline_buffer = (
            build_offline_demo_buffer(
                table,
                actor_obs_dim=self.env.actor_obs_dim,
                critic_obs_dim=self.env.critic_obs_dim,
                action_dim=self.env.action_dim,
                gamma=float(self.cfg.flash_sac.gamma),
                device=self.device,
            )
            if self.cfg.rlpd_offline_frac > 0.0
            else None
        )

        # Per-world curriculum tracking
        w = self.env.num_envs
        self._world_row = torch.full((w,), -1, dtype=torch.long, device=self.device)
        self._world_src = torch.full((w,), SRC_MAIN, dtype=torch.long, device=self.device)
        self._world_gen = torch.full((w,), -1, dtype=torch.long, device=self.device)
        self._world_coh = torch.full((w,), -1, dtype=torch.long, device=self.device)

    def _reset_worlds(self, world_ids: list[int] | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw curriculum start rows, reset MuJoCo worlds, and assign JSRL demo prefixes."""
        n = len(world_ids)
        rows = self.curriculum.draw(n)
        w_t = torch.as_tensor(world_ids, dtype=torch.long, device=self.device)
        self._world_row[w_t] = rows
        self._world_src[w_t] = (
            self.curriculum._last_draw_src.to(self.device).long()
            if self.curriculum._last_draw_src is not None
            else torch.full((n,), SRC_MAIN, dtype=torch.long, device=self.device)
        )
        self._world_gen[w_t] = (
            self.curriculum._last_draw_gen.to(self.device).long()
            if self.curriculum._last_draw_gen is not None
            else torch.full((n,), -1, dtype=torch.long, device=self.device)
        )
        if self.curriculum._last_draw_coh is not None:
            self._world_coh[w_t] = self.curriculum._last_draw_coh.to(self.device).long()
        else:
            self._world_coh[w_t] = -1

        if isinstance(self.env, WarpMujocoEnv):
            self.env.reset_to_qpos(w_t, self.table_tensors["qpos"][rows], self.table_tensors["qvel"][rows])
        else:
            rows_np = rows.detach().cpu().numpy()
            self.env.reset_to_qpos(world_ids, self.table_qpos_np[rows_np], self.table_qvel_np[rows_np])
        self.demo_guide.on_reset(w_t, rows)
        return self.env.get_actor_critic_obs()

    @torch.no_grad()
    def evaluate(
        self,
        episodes: int | None = None,
        opening_qpos: np.ndarray | None = None,
        opening_qvel: np.ndarray | None = None,
        deterministic: bool = True,
        use_ema: bool = True,
    ) -> dict[str, Any]:
        """Evaluate the current teacher policy on full-horizon opening episodes."""
        n_ep = int(episodes if episodes is not None else self.cfg.eval_episodes)
        eval_single = self.eval_env.reference if isinstance(self.eval_env, WarpMujocoEnv) else self.eval_env.envs[0]
        rng = np.random.default_rng(int(self.cfg.seed) + 777)

        if opening_qpos is None:
            open_rows = self.curriculum.opening_rows.detach().cpu().numpy()
            if len(open_rows) == 0:
                open_rows = np.flatnonzero(self.table_tensors["tau"].detach().cpu().numpy() <= 1e-6)
            if len(open_rows) == 0:
                open_rows = np.arange(min(n_ep, len(self.table_qpos_np)))
            opening_qpos = self.table_qpos_np[open_rows]
            opening_qvel = self.table_qvel_np[open_rows]

        wins = 0
        total_return = 0.0
        total_steps = 0
        for i in range(n_ep):
            idx = i % len(opening_qpos)
            q0 = opening_qpos[idx]
            v0 = opening_qvel[idx] if opening_qvel is not None else None
            eval_single.reset(qpos=q0, qvel=v0, rng=rng)
            a_obs = eval_single.get_actor_obs()
            ep_ret = 0.0
            ep_won = False
            for _ in range(eval_single.max_episode_steps):
                obs_t = torch.as_tensor(a_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                act = self.agent.act(obs_t, deterministic=deterministic, use_ema=use_ema)[0].cpu().numpy()
                _, rew, term, trunc, info = eval_single.step(act)
                a_obs = eval_single.get_actor_obs()
                ep_ret += float(rew)
                total_steps += 1
                if info.get("success", False):
                    ep_won = True
                if term or trunc:
                    break
            wins += int(ep_won)
            total_return += ep_ret

        return {
            "episodes": n_ep,
            "success_rate": float(wins / max(n_ep, 1)),
            "mean_return": float(total_return / max(n_ep, 1)),
            "mean_steps": float(total_steps / max(n_ep, 1)),
        }

    def save_checkpoint(self, path: str | Path, extra_meta: Mapping[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "recipe_preset": self.cfg.preset,
            "actor_obs_dim": self.env.actor_obs_dim,
            "critic_obs_dim": self.env.critic_obs_dim,
            "action_dim": self.env.action_dim,
            "curriculum": self.curriculum.stats(),
            "auto_params": self.auto_params,
        }
        if extra_meta:
            meta.update(dict(extra_meta))
        payload = self.agent.checkpoint_dict(meta=meta, include_opt=False)
        payload["curriculum_state"] = self.curriculum.state_dict()
        torch.save(payload, out)
        return out

    def train(self, checkpoint_path: str | Path | None = None) -> dict[str, Any]:
        """Run Stage 1 training and return structured metrics."""
        all_worlds = list(range(self.env.num_envs))
        a_obs_t, c_obs_t = self._reset_worlds(all_worlds)
        self.agent.reset_noise(torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device))

        env_steps = 0
        grad_updates = 0
        replay_ready = False
        episodes_finished = 0
        episodes_won = 0
        history: list[dict[str, Any]] = []
        last_losses: dict[str, float] = {}
        next_eval_at = max(int(self.cfg.eval_every), 1)
        initial_frontier = float(self.curriculum.stats().get("frontier_mean", 1.0))

        while env_steps < int(self.cfg.total_steps):
            if env_steps < int(self.cfg.warmup_steps):
                raw_act_t = torch.empty(
                    (self.env.num_envs, self.env.action_dim), device=self.device
                ).uniform_(-1.0, 1.0)
            else:
                raw_act_t = self.agent.act(a_obs_t, deterministic=False, use_ema=False)

            exec_act_t, is_demo_act_t = self.demo_guide.override_actions(raw_act_t)

            _, rew_t, term_t, trunc_t, _ = self.env.step(exec_act_t)
            na_obs_t, nc_obs_t = self.env.get_actor_critic_obs()
            env_steps += self.env.num_envs

            rew_t = rew_t.to(self.device)
            term_t = term_t.to(self.device)
            trunc_t = trunc_t.to(self.device)
            won_t = term_t  # Both backends terminate only on success.

            if self.agent.reward_normalizer is not None:
                self.agent.reward_normalizer.update_reward_stats(rew_t, term_t, trunc_t)

            self.buffer.add(
                actor_obs=a_obs_t,
                critic_obs=c_obs_t,
                action=exec_act_t,
                reward=rew_t,
                terminated=term_t,
                truncated=trunc_t,
                next_actor_obs=na_obs_t,
                next_critic_obs=nc_obs_t,
                won=won_t,
                is_demo_act=is_demo_act_t,
            )

            done_mask = term_t | trunc_t
            if bool(done_mask.any()):
                done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1)
                episodes_finished += int(done_ids.numel())
                episodes_won += int(won_t[done_ids].sum().item())

                # Unguided episodes advance the curriculum; guided episodes are dropped from shared cohorts
                was_guided = self.demo_guide.was_guided_mask(done_ids)
                unguided_ids = done_ids[~was_guided]
                if int(unguided_ids.numel()) > 0:
                    self.curriculum.record(
                        self._world_row[unguided_ids],
                        won_t[unguided_ids],
                        src=self._world_src[unguided_ids],
                        ep_gen=self._world_gen[unguided_ids],
                        ep_coh=self._world_coh[unguided_ids] if self.cfg.curriculum.shared_frontier else None,
                    )
                guided_ids = done_ids[was_guided]
                if int(guided_ids.numel()) > 0 and self.cfg.curriculum.shared_frontier:
                    self.curriculum.drop_shared_cohort(
                        self._world_coh[guided_ids],
                        self._world_gen[guided_ids],
                    )

                self.agent.reset_noise(done_mask)
                reset_ids = done_ids if isinstance(self.env, WarpMujocoEnv) else done_ids.tolist()
                na_obs_t, nc_obs_t = self._reset_worlds(reset_ids)

            a_obs_t, c_obs_t = na_obs_t, nc_obs_t

            self.curriculum.sync()
            # A worker must never enter a gradient collective before its peers.
            if not replay_ready:
                replay_ready = self.buffer.can_sample()
                if world_size() > 1:
                    ready = torch.tensor(int(replay_ready), device=self.device)
                    torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MIN)
                    replay_ready = bool(ready.item())
            if replay_ready:
                for _ in range(max(int(self.cfg.updates_per_step), 1)):
                    if self.offline_buffer is not None and self.cfg.rlpd_offline_frac > 0.0:
                        batch = sample_mixed_replay_batch(
                            self.buffer, self.offline_buffer, int(self.cfg.batch_size)
                        )
                    else:
                        res_frac = float(self.cfg.reservoir_frac) if self.buffer.res_len > 0 else 0.0
                        batch = self.buffer.sample(int(self.cfg.batch_size), reservoir_frac=res_frac)
                    last_losses = self.agent.update(batch)
                    self.agent.sync_distributed()
                    grad_updates += 1

            if env_steps >= next_eval_at:
                cur_stats = self.curriculum.stats()
                eval_metrics = self.evaluate()
                rec = {
                    "env_steps": env_steps,
                    "grad_updates": grad_updates,
                    "episodes_finished": episodes_finished,
                    "train_win_rate": float(episodes_won / max(episodes_finished, 1)),
                    "eval_success_rate": eval_metrics["success_rate"],
                    "eval_mean_return": eval_metrics["mean_return"],
                    "curriculum": cur_stats,
                    "demo_guide": self.demo_guide.stats(),
                    "losses": {k: float(v) for k, v in last_losses.items()},
                }
                history.append(rec)
                if self.on_log is not None and rank() == 0:
                    self.on_log(rec)
                next_eval_at += max(int(self.cfg.eval_every), 1)

        final_eval = self.evaluate()
        final_cur = self.curriculum.stats()
        saved_ckpt: str | None = None
        if checkpoint_path is not None and rank() == 0:
            saved_ckpt = str(self.save_checkpoint(checkpoint_path, extra_meta={"final_eval": final_eval}))

        return {
            "preset": self.cfg.preset,
            "env_steps": env_steps,
            "grad_updates": grad_updates,
            "episodes_finished": episodes_finished,
            "initial_frontier_frac": initial_frontier,
            "final_frontier_frac": float(final_cur.get("frontier_mean", initial_frontier)),
            "curriculum": final_cur,
            "demo_guide": self.demo_guide.stats(),
            "final_eval": final_eval,
            "last_losses": {k: float(v) for k, v in last_losses.items()},
            "history": history,
            "checkpoint": saved_ckpt,
        }
