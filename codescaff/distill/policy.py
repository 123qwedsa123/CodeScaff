"""Robot-agnostic Multi-Camera Visuomotor Action-Chunk Student Policy + SWA.

Provides a lightweight, pure-PyTorch multi-camera CNN + proprioception MLP action-chunk
policy that runs cleanly on both CPU and GPU with zero external foundation-model
downloads, alongside Stochastic Weight Averaging (SWA) and deployable bundle
serialization matching ``PolicyDataContract``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from codescaff.distill.dataset import PolicyDataContract


@dataclass
class VisualPolicyConfig:
    """Architecture configuration for ``VisualActionChunkPolicy``."""

    camera_names: tuple[str, ...]
    state_dim: int
    action_dim: int
    chunk_size: int = 8
    cam_embed_dim: int = 64
    state_embed_dim: int = 64
    hidden_dim: int = 192
    dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = "codescaff_visual_action_chunk"
        d["camera_names"] = list(self.camera_names)
        d["output_features"] = {"action": {"shape": [int(self.action_dim)]}}
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VisualPolicyConfig":
        return cls(
            camera_names=tuple(str(c) for c in data["camera_names"]),
            state_dim=int(data["state_dim"]),
            action_dim=int(data["action_dim"]),
            chunk_size=int(data.get("chunk_size", 8)),
            cam_embed_dim=int(data.get("cam_embed_dim", 64)),
            state_embed_dim=int(data.get("state_embed_dim", 64)),
            hidden_dim=int(data.get("hidden_dim", 192)),
            dropout=float(data.get("dropout", 0.0)),
        )


class _CameraEncoder(nn.Module):
    """Compact spatial-preserving CNN encoder for arbitrary-resolution RGB frames."""

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64 * 4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisualActionChunkPolicy(nn.Module):
    """Multi-camera visuomotor action-chunk student policy."""

    state_mean: torch.Tensor
    state_std: torch.Tensor

    def __init__(self, cfg: VisualPolicyConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.camera_names = tuple(cfg.camera_names)
        self.encoders = nn.ModuleDict(
            {cam: _CameraEncoder(embed_dim=cfg.cam_embed_dim) for cam in self.camera_names}
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(cfg.state_dim, cfg.state_embed_dim),
            nn.LayerNorm(cfg.state_embed_dim),
            nn.SiLU(inplace=True),
        )
        fused_dim = len(self.camera_names) * cfg.cam_embed_dim + cfg.state_embed_dim
        layers: list[nn.Module] = [
            nn.Linear(fused_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(inplace=True),
        ]
        if cfg.dropout > 0.0:
            layers.append(nn.Dropout(cfg.dropout))
        layers.extend(
            [
                nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
                nn.LayerNorm(cfg.hidden_dim),
                nn.SiLU(inplace=True),
                nn.Linear(cfg.hidden_dim, cfg.chunk_size * cfg.action_dim),
            ]
        )
        self.head = nn.Sequential(*layers)

        self.register_buffer("state_mean", torch.zeros(cfg.state_dim, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(cfg.state_dim, dtype=torch.float32))

    @torch.no_grad()
    def set_state_stats(self, mean: np.ndarray | torch.Tensor, std: np.ndarray | torch.Tensor) -> None:
        m = torch.as_tensor(mean, dtype=torch.float32, device=self.state_mean.device)
        s = torch.as_tensor(std, dtype=torch.float32, device=self.state_std.device).clamp(min=1e-4)
        self.state_mean.copy_(m)
        self.state_std.copy_(s)

    def forward(self, images: Mapping[str, torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        """Predict normalized action chunks of shape ``(B, chunk_size, action_dim)`` in ``[-1, 1]``."""
        feats: list[torch.Tensor] = []
        for cam in self.camera_names:
            if cam not in images:
                raise KeyError(f"Missing camera input {cam!r}; expected {self.camera_names}")
            feats.append(self.encoders[cam](images[cam]))
        norm_state = (state - self.state_mean) / self.state_std
        feats.append(self.state_encoder(norm_state))
        fused = torch.cat(feats, dim=-1)
        out = torch.tanh(self.head(fused))
        return out.view(-1, self.cfg.chunk_size, self.cfg.action_dim)

    @torch.no_grad()
    def predict_chunk(
        self,
        images_hwc_uint8: Mapping[str, np.ndarray],
        state: np.ndarray,
    ) -> np.ndarray:
        """Inference helper taking single-frame uint8 ``(H, W, 3)`` images and 1D proprio state."""
        was_training = self.training
        self.eval()
        device = self.state_mean.device
        img_tensors: dict[str, torch.Tensor] = {}
        for cam in self.camera_names:
            arr = np.ascontiguousarray(images_hwc_uint8[cam])
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
            if arr.dtype == np.uint8:
                t = t / 255.0
            img_tensors[cam] = t
        st = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        chunk = self.forward(img_tensors, st)[0].detach().cpu().numpy()
        if was_training:
            self.train()
        return chunk

    def save_bundle(self, out_dir: str | Path, contract: PolicyDataContract) -> Path:
        """Save a self-contained student policy bundle with deploy contract."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), root / "weights.pt")
        (root / "config.json").write_text(json.dumps(self.cfg.to_dict(), indent=2), encoding="utf-8")
        (root / "policy_data_contract.json").write_text(
            json.dumps(contract.to_dict(), indent=2), encoding="utf-8"
        )
        return root

    @classmethod
    def load_bundle(
        cls,
        bundle_dir: str | Path,
        device: torch.device | str = "cpu",
    ) -> tuple["VisualActionChunkPolicy", PolicyDataContract]:
        root = Path(bundle_dir)
        cfg = VisualPolicyConfig.from_dict(json.loads((root / "config.json").read_text(encoding="utf-8")))
        contract = PolicyDataContract.from_dict(
            json.loads((root / "policy_data_contract.json").read_text(encoding="utf-8"))
        )
        policy = cls(cfg).to(device)
        sd = torch.load(root / "weights.pt", map_location=device, weights_only=True)
        policy.load_state_dict(sd)
        policy.eval()
        return policy, contract


@torch.no_grad()
def average_checkpoints_swa(state_dicts: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Uniform Stochastic Weight Averaging across a sequence of model state_dicts."""
    if not state_dicts:
        raise ValueError("average_checkpoints_swa requires at least one state_dict.")
    n = len(state_dicts)
    avg: dict[str, torch.Tensor] = {}
    keys = list(state_dicts[0].keys())
    for k in keys:
        v0 = state_dicts[0][k]
        if torch.is_floating_point(v0):
            acc = v0.detach().to(dtype=torch.float64).clone()
            for sd in state_dicts[1:]:
                acc.add_(sd[k].detach().to(dtype=torch.float64))
            avg[k] = (acc / float(n)).to(dtype=v0.dtype)
        else:
            avg[k] = state_dicts[-1][k].detach().clone()
    return avg
