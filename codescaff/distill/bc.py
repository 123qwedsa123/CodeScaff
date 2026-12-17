"""Stage 2 & Stage 3 — Teacher Visual Demo Collection and Visual BC Distillation.

- Stage 2 (``collect_teacher_visual_demos``): rolls out a trained Stage 1 teacher policy
  on exam-disjoint openings, renders real multi-camera RGB frames from the robot's
  configured cameras, and saves a ``VisualDemoDataset`` with ``PolicyDataContract``.
- Stage 3 (``train_visual_bc``): trains a multi-camera ``VisualActionChunkPolicy`` via
  action-chunk behavior cloning with optional Stochastic Weight Averaging (SWA) and
  contract validation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from codescaff.distill.dataset import PolicyDataContract, VisualDemoDataset, VisualEpisode
from codescaff.distill.policy import (
    VisualActionChunkPolicy,
    VisualPolicyConfig,
    average_checkpoints_swa,
)
from codescaff.distributed import rank, resolve_device, world_size
from codescaff.robot.mujoco_env import GenericMujocoEnv


@dataclass
class TeacherRolloutConfig:
    """Configuration for Stage 2 teacher visual rollout collection."""

    num_episodes: int = 24
    chunk_size: int = 8
    only_successful: bool = True
    min_success_episodes: int = 4
    seed: int = 0


@dataclass
class VisualBCConfig:
    """Configuration for Stage 3 visual BC training (and Stage 4 DAgger fine-tuning)."""

    epochs: int = 25
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    loss_type: str = "l1"  # "l1" or "mse"
    swa_last_k: int = 4
    cam_embed_dim: int = 64
    state_embed_dim: int = 64
    hidden_dim: int = 192
    seed: int = 0
    device: str = "auto"


def collect_teacher_visual_demos(
    env: GenericMujocoEnv,
    teacher_act_fn: Callable[[np.ndarray], np.ndarray],
    opening_qpos: np.ndarray,
    opening_qvel: np.ndarray | None = None,
    cfg: TeacherRolloutConfig | None = None,
    out_dir: str | Path | None = None,
) -> tuple[VisualDemoDataset, dict[str, Any]]:
    """Roll out the Stage 1 teacher in ``env`` and record multi-camera visual episodes."""
    cfg = cfg or TeacherRolloutConfig()
    if len(opening_qpos) == 0:
        raise ValueError("opening_qpos must be non-empty for collect_teacher_visual_demos.")

    rng = np.random.default_rng(int(cfg.seed))
    episodes: list[VisualEpisode] = []
    attempts = 0
    successes = 0
    cam_names = [c.name for c in env.profile.cameras]
    if not cam_names:
        raise ValueError(f"RobotProfile {env.profile.robot_id!r} defines no cameras for visual distillation.")

    for i in range(int(cfg.num_episodes)):
        attempts += 1
        idx = i % len(opening_qpos)
        q0 = opening_qpos[idx]
        v0 = opening_qvel[idx] if opening_qvel is not None else None
        env.reset(qpos=q0, qvel=v0, rng=rng)
        a_obs = env.get_actor_obs()

        frames: dict[str, list[np.ndarray]] = {c: [] for c in cam_names}
        states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        won = False

        for _ in range(env.max_episode_steps):
            cams = env.render_cameras()
            proprio = env.get_proprio()
            act = np.clip(np.asarray(teacher_act_fn(a_obs), dtype=np.float32), -1.0, 1.0)
            for c in cam_names:
                frames[c].append(cams[c])
            states.append(proprio)
            actions.append(act)

            _, _, term, trunc, info = env.step(act)
            a_obs = env.get_actor_obs()
            if info.get("success", False):
                won = True
                break
            if term or trunc:
                break

        if won:
            successes += 1
        if (won or not cfg.only_successful) and actions:
            episodes.append(
                VisualEpisode(
                    images={c: np.stack(frames[c], axis=0) for c in cam_names},
                    states=np.stack(states, axis=0).astype(np.float32),
                    actions=np.stack(actions, axis=0).astype(np.float32),
                    success=won,
                    source="teacher",
                    meta={"opening_index": int(idx)},
                )
            )

    if len(episodes) < int(cfg.min_success_episodes):
        raise RuntimeError(
            f"Teacher visual rollout collected only {len(episodes)} episodes "
            f"({successes}/{attempts} succeeded; min_success_episodes={cfg.min_success_episodes})."
        )

    contract = PolicyDataContract.from_profile(
        env.profile,
        state_dim=env.proprio_dim,
        chunk_size=int(cfg.chunk_size),
    )
    dataset = VisualDemoDataset(episodes=episodes, contract=contract, chunk_size=int(cfg.chunk_size))
    saved_dir: str | None = None
    if out_dir is not None:
        saved_dir = str(dataset.save(out_dir))

    report = {
        "attempts": attempts,
        "successes": successes,
        "teacher_success_rate": float(successes / max(attempts, 1)),
        "kept_episodes": len(episodes),
        "total_frames": len(dataset),
        "cameras": cam_names,
        "dataset_dir": saved_dir,
    }
    return dataset, report


def train_visual_bc(
    dataset: VisualDemoDataset,
    cfg: VisualBCConfig | None = None,
    init_policy: VisualActionChunkPolicy | None = None,
    out_dir: str | Path | None = None,
) -> tuple[VisualActionChunkPolicy, dict[str, Any]]:
    """Train (or fine-tune) a multi-camera visual action-chunk policy with SWA."""
    cfg = cfg or VisualBCConfig()
    if len(dataset) == 0:
        raise ValueError("Cannot train visual BC on an empty VisualDemoDataset.")

    torch.manual_seed(int(cfg.seed))
    device = resolve_device(cfg.device)

    if init_policy is None:
        p_cfg = VisualPolicyConfig(
            camera_names=dataset.camera_names,
            state_dim=dataset.contract.state_dim,
            action_dim=dataset.contract.action_dim,
            chunk_size=dataset.chunk_size,
            cam_embed_dim=int(cfg.cam_embed_dim),
            state_embed_dim=int(cfg.state_embed_dim),
            hidden_dim=int(cfg.hidden_dim),
        )
        policy = VisualActionChunkPolicy(p_cfg).to(device)
        mean, std = dataset.state_stats()
        policy.set_state_stats(mean, std)
    else:
        policy = deepcopy(init_policy).to(device)

    sampler = None
    model = policy
    if world_size() > 1:
        sampler = DistributedSampler(dataset, seed=int(cfg.seed))
        model = DistributedDataParallel(policy, device_ids=[device] if device.type == "cuda" else None)

    loader = DataLoader(
        dataset,
        batch_size=min(int(cfg.batch_size), len(dataset)),
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(cfg.epochs), 1), eta_min=float(cfg.lr) * 0.05
    )

    epoch_losses: list[float] = []
    swa_snapshots: list[dict[str, torch.Tensor]] = []
    swa_k = max(int(cfg.swa_last_k), 1)
    swa_start = max(int(cfg.epochs) - swa_k, 0)

    policy.train()
    for ep in range(int(cfg.epochs)):
        if sampler is not None:
            sampler.set_epoch(ep)
        total_loss = torch.zeros((), device=device)
        n_batches = 0
        for batch in loader:
            imgs = {k: v.to(device, non_blocking=True) for k, v in batch["images"].items()}
            state = batch["state"].to(device, non_blocking=True)
            target = batch["action_chunk"].to(device, non_blocking=True)

            pred = model(imgs, state)
            if cfg.loss_type == "mse":
                loss = F.mse_loss(pred, target)
            else:
                loss = F.l1_loss(pred, target)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.grad_clip_norm))
            optimizer.step()

            total_loss += loss.detach()
            n_batches += 1

        scheduler.step()
        if sampler is not None:
            torch.distributed.all_reduce(total_loss)
        mean_loss = total_loss.item() / (n_batches * world_size())
        epoch_losses.append(mean_loss)
        if ep >= swa_start:
            swa_snapshots.append({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()})

    if len(swa_snapshots) > 1:
        swa_sd = average_checkpoints_swa(swa_snapshots)
        policy.load_state_dict({k: v.to(device) for k, v in swa_sd.items()})
    policy.eval()

    bundle_path: str | None = None
    if out_dir is not None and rank() == 0:
        bundle_path = str(policy.save_bundle(out_dir, dataset.contract))

    metrics = {
        "epochs": int(cfg.epochs),
        "dataset_frames": len(dataset),
        "dataset_episodes": len(dataset.episodes),
        "initial_loss": float(epoch_losses[0]),
        "final_loss": float(epoch_losses[-1]),
        "loss_history": epoch_losses,
        "swa_checkpoints_averaged": len(swa_snapshots),
        "bundle_dir": bundle_path,
    }
    return policy, metrics
