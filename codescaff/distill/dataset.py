"""Visual demonstration dataset and deployable policy data contract.

Stores robot-agnostic multi-camera RGB observations, proprioceptive state vectors,
and normalized action trajectories with an explicit JSON deploy contract so any
downstream robot adapter can verify camera, state, and action-space compatibility
before execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from codescaff.robot.profile import RobotProfile, profile_fingerprint


@dataclass(frozen=True)
class PolicyDataContract:
    """Self-describing contract saved alongside every visual dataset and student bundle."""

    schema_version: str = "codescaff_policy_contract_v1"
    robot_id: str = "generic_robot"
    robot_profile_fingerprint: str = ""
    action_dim: int = 0
    state_dim: int = 0
    chunk_size: int = 8
    action_mode: str = "delta_qpos"
    control_hz: float = 30.0
    cameras: tuple[dict[str, Any], ...] = ()
    joint_names: tuple[str, ...] = ()
    action_joint_indices: tuple[int, ...] = ()
    base_velocity_indices: tuple[int, ...] = ()

    @classmethod
    def from_profile(
        cls,
        profile: RobotProfile,
        state_dim: int,
        chunk_size: int = 8,
    ) -> "PolicyDataContract":
        cams = tuple(
            {"name": c.name, "width": int(c.width), "height": int(c.height)}
            for c in profile.cameras
        )
        joint_names = tuple(j.name for j in profile.actuated_joints)
        action_indices = tuple(range(len(joint_names)))
        return cls(
            robot_id=profile.robot_id,
            robot_profile_fingerprint=profile_fingerprint(profile),
            action_dim=profile.action_dim,
            state_dim=int(state_dim),
            chunk_size=int(chunk_size),
            action_mode=profile.action_space.mode,
            control_hz=float(profile.action_space.control_hz),
            cameras=cams,
            joint_names=joint_names,
            action_joint_indices=action_indices,
            base_velocity_indices=(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "robot_id": self.robot_id,
            "robot_profile_fingerprint": self.robot_profile_fingerprint,
            "action_dim": int(self.action_dim),
            "state_dim": int(self.state_dim),
            "chunk_size": int(self.chunk_size),
            "action_mode": self.action_mode,
            "control_hz": float(self.control_hz),
            "cameras": [dict(c) for c in self.cameras],
            "joint_names": list(self.joint_names),
            "action_joint_indices": list(self.action_joint_indices),
            "base_velocity_indices": list(self.base_velocity_indices),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicyDataContract":
        return cls(
            schema_version=str(data.get("schema_version", "codescaff_policy_contract_v1")),
            robot_id=str(data.get("robot_id", "generic_robot")),
            robot_profile_fingerprint=str(data.get("robot_profile_fingerprint", "")),
            action_dim=int(data["action_dim"]),
            state_dim=int(data["state_dim"]),
            chunk_size=int(data.get("chunk_size", 8)),
            action_mode=str(data.get("action_mode", "delta_qpos")),
            control_hz=float(data.get("control_hz", 30.0)),
            cameras=tuple(dict(c) for c in data.get("cameras", ())),
            joint_names=tuple(str(x) for x in data.get("joint_names", ())),
            action_joint_indices=tuple(int(x) for x in data.get("action_joint_indices", ())),
            base_velocity_indices=tuple(int(x) for x in data.get("base_velocity_indices", ())),
        )


@dataclass
class VisualEpisode:
    """One recorded visuomotor episode."""

    images: dict[str, np.ndarray]  # cam_name -> (T, H, W, 3) uint8
    states: np.ndarray  # (T, state_dim) float32
    actions: np.ndarray  # (T, action_dim) float32
    success: bool = True
    source: str = "teacher"
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.actions.shape[0])


class VisualDemoDataset(Dataset):
    """Multi-camera visuomotor action-chunk dataset supporting incremental DAgger pooling."""

    def __init__(
        self,
        episodes: Sequence[VisualEpisode],
        contract: PolicyDataContract,
        chunk_size: int | None = None,
    ) -> None:
        self.contract = contract
        self.chunk_size = int(chunk_size if chunk_size is not None else contract.chunk_size)
        self.camera_names: tuple[str, ...] = tuple(c["name"] for c in contract.cameras)
        self.episodes: list[VisualEpisode] = []
        self._index: list[tuple[int, int]] = []
        for ep in episodes:
            self.add_episode(ep)

    def add_episode(self, ep: VisualEpisode) -> None:
        ep_len = len(ep)
        if ep_len == 0:
            return
        if ep.states.shape != (ep_len, self.contract.state_dim):
            raise ValueError(
                f"Episode states shape {ep.states.shape} does not match state_dim={self.contract.state_dim}"
            )
        if ep.actions.shape != (ep_len, self.contract.action_dim):
            raise ValueError(
                f"Episode actions shape {ep.actions.shape} does not match action_dim={self.contract.action_dim}"
            )
        for cam in self.camera_names:
            if cam not in ep.images:
                raise KeyError(f"Episode missing required camera {cam!r}")
            arr = ep.images[cam]
            if arr.ndim != 4 or arr.shape[0] != ep_len or arr.shape[-1] != 3:
                raise ValueError(f"Camera {cam!r} array shape {arr.shape} invalid for ep_len={ep_len}")

        ep_idx = len(self.episodes)
        self.episodes.append(ep)
        for t in range(ep_len):
            self._index.append((ep_idx, t))

    def extend(self, episodes: Sequence[VisualEpisode]) -> None:
        for ep in episodes:
            self.add_episode(ep)

    def clone_with_extra(self, extra_episodes: Sequence[VisualEpisode]) -> "VisualDemoDataset":
        return VisualDemoDataset(
            episodes=[*self.episodes, *extra_episodes],
            contract=self.contract,
            chunk_size=self.chunk_size,
        )

    def state_stats(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.episodes:
            return (
                np.zeros((self.contract.state_dim,), dtype=np.float32),
                np.ones((self.contract.state_dim,), dtype=np.float32),
            )
        all_s = np.concatenate([ep.states for ep in self.episodes], axis=0).astype(np.float64)
        mean = all_s.mean(axis=0).astype(np.float32)
        std = np.maximum(all_s.std(axis=0), 1e-4).astype(np.float32)
        return mean, std

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_idx, t = self._index[idx]
        ep = self.episodes[ep_idx]
        ep_len = len(ep)

        # Build action chunk [t, t + chunk_size), padding past episode end with final action
        end = t + self.chunk_size
        if end <= ep_len:
            chunk = ep.actions[t:end]
        else:
            pad_n = end - ep_len
            pad = np.repeat(ep.actions[-1:], pad_n, axis=0)
            chunk = np.concatenate([ep.actions[t:], pad], axis=0)

        imgs: dict[str, torch.Tensor] = {}
        for cam in self.camera_names:
            # uint8 (H, W, 3) -> float32 (3, H, W) in [0, 1]
            frame = ep.images[cam][t]
            imgs[cam] = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float() / 255.0

        return {
            "images": imgs,
            "state": torch.from_numpy(ep.states[t].astype(np.float32, copy=False)),
            "action_chunk": torch.from_numpy(chunk.astype(np.float32, copy=False)),
        }

    def save(self, out_dir: str | Path) -> Path:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "policy_data_contract.json").write_text(
            json.dumps(self.contract.to_dict(), indent=2), encoding="utf-8"
        )
        ep_dir = root / "episodes"
        ep_dir.mkdir(exist_ok=True)
        index_meta: list[dict[str, Any]] = []
        for i, ep in enumerate(self.episodes):
            ep_path = ep_dir / f"ep_{i:05d}.npz"
            payload: dict[str, np.ndarray] = {
                "states": ep.states.astype(np.float32),
                "actions": ep.actions.astype(np.float32),
            }
            for cam, arr in ep.images.items():
                payload[f"img__{cam}"] = arr.astype(np.uint8)
            np.savez_compressed(ep_path, **payload)
            index_meta.append(
                {
                    "file": ep_path.name,
                    "length": len(ep),
                    "success": bool(ep.success),
                    "source": ep.source,
                    "meta": ep.meta,
                }
            )
        (root / "episodes_index.json").write_text(json.dumps(index_meta, indent=2), encoding="utf-8")
        return root

    @classmethod
    def load(cls, root_dir: str | Path, chunk_size: int | None = None) -> "VisualDemoDataset":
        root = Path(root_dir)
        contract = PolicyDataContract.from_dict(
            json.loads((root / "policy_data_contract.json").read_text(encoding="utf-8"))
        )
        index_meta = json.loads((root / "episodes_index.json").read_text(encoding="utf-8"))
        episodes: list[VisualEpisode] = []
        for rec in index_meta:
            ep_path = root / "episodes" / rec["file"]
            with np.load(ep_path, allow_pickle=False) as data:
                imgs = {
                    k[len("img__") :]: data[k]
                    for k in data.files
                    if k.startswith("img__")
                }
                episodes.append(
                    VisualEpisode(
                        images=imgs,
                        states=data["states"],
                        actions=data["actions"],
                        success=bool(rec.get("success", True)),
                        source=str(rec.get("source", "teacher")),
                        meta=dict(rec.get("meta", {})),
                    )
                )
        return cls(episodes=episodes, contract=contract, chunk_size=chunk_size)
