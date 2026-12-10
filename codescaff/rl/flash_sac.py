"""FlashSAC (arXiv:2604.04539) PyTorch port for asymmetric privileged teacher RL + FlashRFCL.

Ported from Holiday-Robot/FlashSAC @ 87edc90:
  - flash_rl/agents/flashSAC/layer.py (UnitLinear, UnitBatchNorm, UnitRMSNorm, FlashSACEmbedder,
    FlashSACBlock, NormalTanhPolicy, EnsembleUnitLinear, EnsembleUnitBatchNorm, EnsembleUnitRMSNorm,
    EnsembleFlashSACEmbedder, EnsembleFlashSACBlock, EnsembleCategoricalValue)
  - flash_rl/agents/flashSAC/network.py (FlashSACActor, FlashSACDoubleCritic, FlashSACTemperature)
  - flash_rl/agents/flashSAC/update.py (_select_min_q_log_probs, _compute_categorical_td_target,
    update_actor, update_critic, update_temperature)
  - flash_rl/agents/flashSAC/agent.py (_build_truncated_zeta_cdf, noise repeat, FlashSACConfig)
  - flash_rl/agents/utils/distribution.py (safe_tanh_log_det_jacobian)
  - flash_rl/agents/utils/reward_normalization.py (RewardNormalizer, RunningMeanStd)
  - flash_rl/agents/utils/scheduler.py (warmup_cosine_decay_scheduler)
  - flash_rl/buffers/torch_buffer.py (TorchUniformBuffer with n-step return accumulation)

Necessary adaptations for MuJoCo-Warp multi-GPU asymmetric teacher training:
  1. Asymmetric separate (actor_obs, critic_obs) buffers so actor_obs (student-observable + actor_seen)
     never shares columns with privileged critic_obs.
  2. Per-world (W, 1) Zeta noise repeat counters with episode-reset clearing (official agent.py drew a
     scalar repeat length shared across all worlds).
  3. Multi-GPU DDP synchronization for parameters, UnitBatchNorm running stats, and RewardNormalizer stats.
  4. FlashRFCL (CoRL 2026 Table 1) defaults for sparse-reward parallel manipulation (actor_num_blocks=2,
     actor_hidden_dim=128, critic_num_blocks=2, critic_hidden_dim=256, critic_num_bins=101,
     actor_update_period=2, temp_initial_value=0.001, zeta_mu=2.0, zeta_max=16) with gamma=0.995, n_step=3
     for 30 Hz long-horizon (up to 3,300-step) tasks and reward normalization [-5, 5] to preserve both
     sparse +1 wins and mainline small negative contact/time penalties.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Distribution & LR scheduler utilities (Holiday-Robot/FlashSAC @ 87edc90)
# ---------------------------------------------------------------------------

def safe_tanh_log_det_jacobian(x: torch.Tensor) -> torch.Tensor:
    """Ported from Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/utils/distribution.py."""
    return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


def warmup_cosine_decay_scheduler(
    init_value: float,
    peak_value: float,
    end_value: float,
    warmup_steps: int,
    decay_steps: int,
):
    """Ported from Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/utils/scheduler.py."""
    w_steps = max(int(warmup_steps), 0)
    d_steps = max(int(decay_steps), w_steps + 1)

    def scheduler(step: int) -> float:
        if w_steps > 0 and step < w_steps:
            return init_value + (peak_value - init_value) * (step / w_steps)
        if step < d_steps:
            progress = (step - w_steps) / (d_steps - w_steps)
            return end_value + (peak_value - end_value) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_value

    return scheduler


# ---------------------------------------------------------------------------
# Layers (Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/flashSAC/layer.py)
# ---------------------------------------------------------------------------

class UnitLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim, bias=False)
        nn.init.orthogonal_(self.w.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(x)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.w.weight.copy_(F.normalize(self.w.weight, dim=-1, eps=1e-8))


class UnitBatchNorm(nn.Module):
    running_mean: torch.Tensor
    running_var: torch.Tensor
    fixed_mask: torch.Tensor
    fixed_mean: torch.Tensor
    fixed_inv_std: torch.Tensor

    def __init__(self, input_dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.bias = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("running_mean", torch.zeros(input_dim))
        self.register_buffer("running_var", torch.ones(input_dim))
        self.register_buffer("fixed_mask", torch.zeros(input_dim, dtype=torch.bool))
        self.register_buffer("fixed_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("fixed_inv_std", torch.ones(input_dim, dtype=torch.float32))
        self._has_fixed: bool = False
        self.momentum = momentum
        self.eps = eps

    @torch.no_grad()
    def set_fixed_stats(
        self,
        indices: Sequence[int],
        means: Sequence[float],
        stds: Sequence[float],
    ) -> None:
        """Pin selected input columns to fixed physical normalization (x - mean) / std in both train & eval modes."""
        idx = list(indices)
        if not (len(idx) == len(means) == len(stds)):
            raise ValueError("indices, means, stds must have identical lengths")
        self.fixed_mask.zero_()
        self.fixed_mean.zero_()
        self.fixed_inv_std.fill_(1.0)
        d = int(self.fixed_mask.shape[0])
        for i, m, s in zip(idx, means, stds):
            ii = int(i)
            if not (0 <= ii < d):
                raise IndexError(f"fixed_stats index {ii} out of range [0, {d})")
            mf, sf = float(m), float(s)
            if not (math.isfinite(mf) and math.isfinite(sf) and sf > 0.0):
                raise ValueError(f"fixed_stats for col {ii} must have finite mean and std > 0, got ({mf}, {sf})")
            self.fixed_mask[ii] = True
            self.fixed_mean[ii] = mf
            self.fixed_inv_std[ii] = 1.0 / sf
            self.running_mean[ii] = mf
            self.running_var[ii] = sf * sf
        self._has_fixed = bool(self.fixed_mask.any().item())

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        legacy_keys = [prefix + n for n in ("fixed_mask", "fixed_mean", "fixed_inv_std") if (prefix + n) not in state_dict]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for k in legacy_keys:
            if k in missing_keys:
                missing_keys.remove(k)
        self._has_fixed = bool(self.fixed_mask.any().item())

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        if not self._has_fixed:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=training,
                momentum=self.momentum,
                eps=self.eps,
            )
        m = self.fixed_mask
        fm = self.fixed_mean.to(dtype=x.dtype)
        fi = self.fixed_inv_std.to(dtype=x.dtype)
        if training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, correction=0)
            with torch.no_grad():
                b = max(x.shape[0], 2)
                self.running_mean.lerp_(mean.float(), self.momentum)
                self.running_var.lerp_((var * (b / (b - 1))).float(), self.momentum)
                self.running_mean.copy_(torch.where(m, self.fixed_mean, self.running_mean))
                self.running_var.copy_(torch.where(m, self.fixed_inv_std.reciprocal().square(), self.running_var))
            eff_mean = torch.where(m, fm, mean)
            eff_inv_std = torch.where(m, fi, torch.rsqrt(var + self.eps))
        else:
            eff_mean = torch.where(m, fm, self.running_mean.to(dtype=x.dtype))
            eff_inv_std = torch.where(m, fi, torch.rsqrt(self.running_var.to(dtype=x.dtype) + self.eps))
        return ((x - eff_mean) * eff_inv_std) * self.weight + self.bias

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)
        self.bias.data.copy_(bias * norm_factor)


class UnitRMSNorm(nn.Module):
    def __init__(self, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(input_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)


class FlashSACEmbedder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = UnitBatchNorm(input_dim)
        self.w = UnitLinear(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class FlashSACBlock(nn.Module):
    def __init__(self, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = UnitLinear(hidden_dim, hidden_dim * expansion)
        self.w2 = UnitLinear(hidden_dim * expansion, hidden_dim)
        self.norm1 = UnitBatchNorm(hidden_dim * expansion)
        self.norm2 = UnitBatchNorm(hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        x = F.relu(self.norm1(self.w1(x), training=training))
        x = F.relu(self.norm2(self.w2(x), training=training))
        return x + residual


class NormalTanhPolicy(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        log_std_min: float = -10.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.mean_w = UnitLinear(hidden_dim, action_dim)
        self.mean_bias = nn.Parameter(torch.zeros(action_dim))
        self.std_w = UnitLinear(hidden_dim, action_dim)
        self.std_bias = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

    def get_mean_and_std(self, x: torch.Tensor, training: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = F.linear(x, self.mean_w.w.weight, self.mean_bias)
        raw_log_std = F.linear(x, self.std_w.w.weight, self.std_bias)
        log_std = self.log_std_min + (self.log_std_max - self.log_std_min) * 0.5 * (1.0 + torch.tanh(raw_log_std))
        std = torch.exp(log_std)
        return mean, std

    def forward(self, x: torch.Tensor, training: bool) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        mean, std = self.get_mean_and_std(x, training)
        # Keep distribution math in fp32 for numerical stability under bf16 AMP;
        # validate_args=False avoids per-step GPU->CPU sync from Normal's std > 0 check (std = exp(log_std) > 0 always).
        dist_n = torch.distributions.Normal(mean.float(), std.float(), validate_args=False)
        raw_action = dist_n.rsample()
        tanh_action = torch.tanh(raw_action)
        mean_action = torch.tanh(mean.float())
        log_prob = (dist_n.log_prob(raw_action) - safe_tanh_log_det_jacobian(raw_action)).sum(dim=-1)
        return tanh_action, {"log_prob": log_prob, "std_mean": std.float().mean(), "mean_action": mean_action}


class EnsembleUnitLinear(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_ensemble, output_dim, input_dim))
        for i in range(num_ensemble):
            nn.init.orthogonal_(self.weight.data[i], gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.bmm(x, self.weight.transpose(1, 2))

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        self.weight.copy_(F.normalize(self.weight, dim=-1, eps=1e-8))


class EnsembleUnitBatchNorm(nn.Module):
    running_mean: torch.Tensor
    running_var: torch.Tensor
    fixed_mask: torch.Tensor
    fixed_mean: torch.Tensor
    fixed_inv_std: torch.Tensor

    def __init__(self, num_ensemble: int, input_dim: int, momentum: float = 0.01, eps: float = 1e-5):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.bias = nn.Parameter(torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_mean", torch.zeros(num_ensemble, input_dim))
        self.register_buffer("running_var", torch.ones(num_ensemble, input_dim))
        self.register_buffer("fixed_mask", torch.zeros(input_dim, dtype=torch.bool))
        self.register_buffer("fixed_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("fixed_inv_std", torch.ones(input_dim, dtype=torch.float32))
        self._has_fixed: bool = False

    @torch.no_grad()
    def set_fixed_stats(
        self,
        indices: Sequence[int],
        means: Sequence[float],
        stds: Sequence[float],
    ) -> None:
        """Pin selected input columns to fixed physical normalization (x - mean) / std in both train & eval modes."""
        idx = list(indices)
        if not (len(idx) == len(means) == len(stds)):
            raise ValueError("indices, means, stds must have identical lengths")
        self.fixed_mask.zero_()
        self.fixed_mean.zero_()
        self.fixed_inv_std.fill_(1.0)
        d = int(self.fixed_mask.shape[0])
        for i, m, s in zip(idx, means, stds):
            ii = int(i)
            if not (0 <= ii < d):
                raise IndexError(f"fixed_stats index {ii} out of range [0, {d})")
            mf, sf = float(m), float(s)
            if not (math.isfinite(mf) and math.isfinite(sf) and sf > 0.0):
                raise ValueError(f"fixed_stats for col {ii} must have finite mean and std > 0, got ({mf}, {sf})")
            self.fixed_mask[ii] = True
            self.fixed_mean[ii] = mf
            self.fixed_inv_std[ii] = 1.0 / sf
            self.running_mean[:, ii] = mf
            self.running_var[:, ii] = sf * sf
        self._has_fixed = bool(self.fixed_mask.any().item())

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        legacy_keys = [prefix + n for n in ("fixed_mask", "fixed_mean", "fixed_inv_std") if (prefix + n) not in state_dict]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        for k in legacy_keys:
            if k in missing_keys:
                missing_keys.remove(k)
        self._has_fixed = bool(self.fixed_mask.any().item())

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        if not self._has_fixed:
            if training:
                mean = x.mean(dim=1, keepdim=True)
                var = x.var(dim=1, correction=0, keepdim=True)
                with torch.no_grad():
                    b = max(x.shape[1], 2)
                    self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                    self.running_var.lerp_((var.squeeze(1) * (b / (b - 1))).float(), self.momentum)
                x = (x - mean) * torch.rsqrt(var + self.eps)
            else:
                x = (x - self.running_mean.unsqueeze(1)) * torch.rsqrt(self.running_var.unsqueeze(1) + self.eps)
            return x * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)
        m = self.fixed_mask.view(1, 1, -1)
        fm = self.fixed_mean.to(dtype=x.dtype).view(1, 1, -1)
        fi = self.fixed_inv_std.to(dtype=x.dtype).view(1, 1, -1)
        if training:
            mean = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, correction=0, keepdim=True)
            with torch.no_grad():
                b = max(x.shape[1], 2)
                self.running_mean.lerp_(mean.squeeze(1).float(), self.momentum)
                self.running_var.lerp_((var.squeeze(1) * (b / (b - 1))).float(), self.momentum)
                m2 = self.fixed_mask.unsqueeze(0)
                self.running_mean.copy_(torch.where(m2, self.fixed_mean.unsqueeze(0), self.running_mean))
                self.running_var.copy_(torch.where(m2, self.fixed_inv_std.reciprocal().square().unsqueeze(0), self.running_var))
            eff_mean = torch.where(m, fm, mean)
            eff_inv_std = torch.where(m, fi, torch.rsqrt(var + self.eps))
        else:
            eff_mean = torch.where(m, fm, self.running_mean.to(dtype=x.dtype).unsqueeze(1))
            eff_inv_std = torch.where(m, fi, torch.rsqrt(self.running_var.to(dtype=x.dtype).unsqueeze(1) + self.eps))
        x = (x - eff_mean) * eff_inv_std
        return x * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale, bias = self.weight.data, self.bias.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale + bias * bias, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)
        self.bias.data.copy_(bias * norm_factor)


class EnsembleUnitRMSNorm(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_ensemble, input_dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight.unsqueeze(1)

    @torch.no_grad()
    def normalize_parameters(self) -> None:
        scale = self.weight.data
        ndim = scale.shape[-1]
        sqsum = torch.sum(scale * scale, dim=-1, keepdim=True)
        norm_factor = math.sqrt(ndim) * torch.rsqrt(sqsum + 1e-8)
        self.weight.data.copy_(scale * norm_factor)


class EnsembleFlashSACEmbedder(nn.Module):
    def __init__(self, num_ensemble: int, input_dim: int, hidden_dim: int):
        super().__init__()
        self.norm = EnsembleUnitBatchNorm(num_ensemble, input_dim)
        self.w = EnsembleUnitLinear(num_ensemble, input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return self.w(self.norm(x, training=training))


class EnsembleFlashSACBlock(nn.Module):
    def __init__(self, num_ensemble: int, hidden_dim: int, expansion: int = 4):
        super().__init__()
        self.w1 = EnsembleUnitLinear(num_ensemble, hidden_dim, hidden_dim * expansion)
        self.w2 = EnsembleUnitLinear(num_ensemble, hidden_dim * expansion, hidden_dim)
        self.norm1 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim * expansion)
        self.norm2 = EnsembleUnitBatchNorm(num_ensemble, hidden_dim)

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        residual = x
        x = F.relu(self.norm1(self.w1(x), training=training))
        x = F.relu(self.norm2(self.w2(x), training=training))
        return x + residual


class EnsembleCategoricalValue(nn.Module):
    bin_values: torch.Tensor

    def __init__(self, num_ensemble: int, hidden_dim: int, num_bins: int, min_v: float, max_v: float):
        super().__init__()
        self.w = EnsembleUnitLinear(num_ensemble, hidden_dim, num_bins)
        self.bias = nn.Parameter(torch.zeros(num_ensemble, num_bins))
        self.register_buffer(
            "bin_values",
            torch.linspace(start=min_v, end=max_v, steps=num_bins, dtype=torch.float32).reshape(1, 1, -1),
        )

    def forward(self, x: torch.Tensor, training: bool) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = (self.w(x) + self.bias.unsqueeze(1)).float()
        log_prob = F.log_softmax(logits, dim=-1)
        value = torch.sum(torch.exp(log_prob) * self.bin_values, dim=-1)
        return value, {"log_prob": log_prob}


# ---------------------------------------------------------------------------
# Networks (Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/flashSAC/network.py)
# ---------------------------------------------------------------------------

class FlashSACActor(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        action_dim: int,
        log_std_max: float = -0.5,
    ):
        super().__init__()
        self.embedder = FlashSACEmbedder(input_dim=input_dim, hidden_dim=hidden_dim)
        self.encoder = nn.ModuleList([FlashSACBlock(hidden_dim) for _ in range(num_blocks)])
        self.post_norm = UnitRMSNorm(hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=hidden_dim, action_dim=action_dim, log_std_max=log_std_max)

    def get_mean_and_std(self, observations: torch.Tensor, training: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.embedder(observations, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        return self.predictor.get_mean_and_std(x, training)

    def forward(self, observations: torch.Tensor, training: bool) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.embedder(observations, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        return self.predictor(x, training)


class FlashSACDoubleCritic(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        input_dim: int,
        hidden_dim: int,
        num_bins: int,
        min_v: float,
        max_v: float,
        num_qs: int = 2,
    ):
        super().__init__()
        self.num_qs = int(num_qs)
        self.embedder = EnsembleFlashSACEmbedder(self.num_qs, input_dim, hidden_dim)
        self.encoder = nn.ModuleList([EnsembleFlashSACBlock(self.num_qs, hidden_dim) for _ in range(num_blocks)])
        self.post_norm = EnsembleUnitRMSNorm(self.num_qs, hidden_dim)
        self.predictor = EnsembleCategoricalValue(self.num_qs, hidden_dim, num_bins, min_v, max_v)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = torch.cat((observations, actions), dim=-1)
        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)
        x = self.embedder(x, training)
        for block in self.encoder:
            x = block(x, training)
        x = self.post_norm(x)
        return self.predictor(x, training)


class FlashSACTemperature(nn.Module):
    def __init__(self, initial_value: float = 0.001):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([math.log(initial_value)], dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_temp)


# ---------------------------------------------------------------------------
# Reward Normalizer (Holiday-Robot/FlashSAC @ 87edc90 reward_normalization.py)
# ---------------------------------------------------------------------------

class RewardNormalizer:
    """Ported from Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/utils/reward_normalization.py."""

    def __init__(self, gamma: float, g_max: float, device: torch.device, epsilon: float = 1e-8):
        self.gamma = float(gamma)
        self.g_max = float(g_max)
        self.epsilon = float(epsilon)
        self.device = device
        self.g_r = torch.zeros(1, dtype=torch.float32, device=device)
        self.g_r_max = torch.zeros(1, dtype=torch.float32, device=device)
        self.mean = torch.zeros(1, dtype=torch.float32, device=device)
        self.var = torch.ones(1, dtype=torch.float32, device=device)
        self.count = torch.tensor(0.0, dtype=torch.float32, device=device)
        # Exact parallel-variance state (Chan's algorithm) kept on-device in float64 (zero host sync per step)
        self._sync_count_t = torch.zeros((), dtype=torch.float64, device=device)
        self._sync_mean_t = torch.zeros((), dtype=torch.float64, device=device)
        self._sync_m2_t = torch.zeros((), dtype=torch.float64, device=device)
        self._delta_count_t = torch.zeros((), dtype=torch.float64, device=device)
        self._delta_mean_t = torch.zeros((), dtype=torch.float64, device=device)
        self._delta_m2_t = torch.zeros((), dtype=torch.float64, device=device)
        self._zero_f64 = torch.zeros((), dtype=torch.float64, device=device)
        self._one_f64 = torch.ones((), dtype=torch.float64, device=device)
        self._eps_f64 = torch.tensor(1e-8, dtype=torch.float64, device=device)

    @staticmethod
    def _chan_merge(
        c_a: float, m_a: float, m2_a: float, c_b: float, m_b: float, m2_b: float
    ) -> Tuple[float, float, float]:
        if c_b <= 0.0:
            return c_a, m_a, m2_a
        if c_a <= 0.0:
            return c_b, m_b, m2_b
        total = c_a + c_b
        delta = m_b - m_a
        new_mean = m_a + delta * (c_b / total)
        new_m2 = m2_a + m2_b + (delta * delta) * (c_a * c_b / total)
        return total, new_mean, new_m2

    def _chan_merge_tensors(
        self,
        c_a: torch.Tensor,
        m_a: torch.Tensor,
        m2_a: torch.Tensor,
        c_b: torch.Tensor,
        m_b: torch.Tensor,
        m2_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Branchless Chan's parallel variance formula (exact for c_a==0, c_b==0, or both==0 when empty m2==0)
        total = c_a + c_b
        safe_total = total.clamp_min(1.0)
        delta = m_b - m_a
        merged_mean = m_a + delta * (c_b / safe_total)
        merged_m2 = m2_a + m2_b + (delta * delta) * (c_a * c_b / safe_total)
        return total, merged_mean, merged_m2

    def _refresh_tensors(self, has_sync_base: bool = True) -> None:
        if has_sync_base:
            tot_c, tot_m, tot_m2 = self._chan_merge_tensors(
                self._sync_count_t, self._sync_mean_t, self._sync_m2_t,
                self._delta_count_t, self._delta_mean_t, self._delta_m2_t,
            )
        else:
            tot_c, tot_m, tot_m2 = self._delta_count_t, self._delta_mean_t, self._delta_m2_t
        has_c = tot_c > 0.0
        safe_c = tot_c.clamp_min(1.0)
        self.count.copy_(tot_c.to(self.count.dtype))
        self.mean.copy_(torch.where(has_c, tot_m, self._zero_f64).to(self.mean.dtype).reshape_as(self.mean))
        var_val = torch.where(has_c, (tot_m2 / safe_c).clamp_min(self.epsilon), self._one_f64)
        self.var.copy_(var_val.to(self.var.dtype).reshape_as(self.var))

    @torch.no_grad()
    def reset_running_returns(self) -> None:
        """Clear per-world in-flight discounted return accumulators (call on external env reset)."""
        self.g_r.zero_()

    @torch.no_grad()
    def update_reward_stats(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        cat_prob: Optional[torch.Tensor] = None,
    ) -> None:
        done = terminated.bool() | truncated.bool()
        if self.g_r.shape != reward.shape:
            self.g_r = torch.zeros_like(reward, dtype=torch.float32, device=self.device)

        # Accumulate current step's discounted return BEFORE resetting finished episodes
        # so terminal rewards never leak into step 0 of the next episode.
        # Under CaT soft termination (cat_prob = delta in [0, 1]), decay g_r by gamma * (1 - delta)
        # matching AsymmetricTorchNStepBuffer & Critic target survival so CaT-PBRS stays bounded in [-Phi, 1].
        if cat_prob is not None:
            cp = cat_prob.to(device=self.device, dtype=torch.float32)
            cp = torch.where(torch.isfinite(cp), cp, torch.zeros_like(cp)).clamp(0.0, 1.0)
            self.g_r = (self.gamma * (1.0 - cp)) * self.g_r + reward.float()
        else:
            self.g_r = self.gamma * self.g_r + reward.float()
        g64 = self.g_r.double()
        if valid is not None:
            valid_b = valid.to(self.device).bool()
            vf = valid_b.to(torch.float64)
            s_cnt = vf.sum()
            has_v = s_cnt > 0.0
            safe_cnt = torch.where(has_v, s_cnt, self._one_f64)
            # Use torch.where (not g64 * vf) so NaN/Inf in masked-out rows never poisons mean/var
            safe_g64 = torch.where(valid_b, g64, self._zero_f64)
            s_mean = safe_g64.sum() / safe_cnt
            s_m2 = torch.where(valid_b, (safe_g64 - s_mean) ** 2, self._zero_f64).sum()
            step_max = torch.where(valid_b, self.g_r.abs(), torch.zeros_like(self.g_r)).max()
            self.g_r_max.copy_(torch.where(has_v, torch.maximum(self.g_r_max, step_max), self.g_r_max))
        else:
            valid_b = None
            s_cnt = torch.tensor(float(g64.numel()), dtype=torch.float64, device=self.device)
            has_v = s_cnt > 0.0
            if g64.numel() > 0:
                s_mean = g64.mean()
                s_m2 = ((g64 - s_mean) ** 2).sum()
                self.g_r_max.copy_(torch.maximum(self.g_r_max, self.g_r.abs().max()))
            else:
                s_mean = self._zero_f64
                s_m2 = self._zero_f64

        self._delta_count_t, self._delta_mean_t, self._delta_m2_t = self._chan_merge_tensors(
            self._delta_count_t, self._delta_mean_t, self._delta_m2_t,
            s_cnt, s_mean, s_m2,
        )
        self._refresh_tensors()

        reset_mask = done if valid_b is None else (done | ~valid_b)
        self.g_r = torch.where(reset_mask, torch.zeros_like(self.g_r), self.g_r)

    def normalize_rewards(self, rewards: torch.Tensor) -> torch.Tensor:
        var_denom = torch.sqrt(self.var + self.epsilon)
        min_denom = self.g_r_max / self.g_max
        denom = torch.maximum(var_denom, min_denom).clamp(min=1e-4)
        return rewards.float() / denom

    @torch.no_grad()
    def broadcast_from_0(self) -> None:
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        tot_c, tot_m, tot_m2 = self._chan_merge_tensors(
            self._sync_count_t, self._sync_mean_t, self._sync_m2_t,
            self._delta_count_t, self._delta_mean_t, self._delta_m2_t,
        )
        vec = torch.stack([self.g_r_max.reshape(()).double(), tot_c, tot_m, tot_m2])
        dist.broadcast(vec, src=0)
        self.g_r_max.copy_(vec[0].to(self.g_r_max.dtype).reshape_as(self.g_r_max))
        self._sync_count_t.copy_(vec[1])
        self._sync_mean_t.copy_(vec[2])
        self._sync_m2_t.copy_(vec[3])
        self._delta_count_t.zero_()
        self._delta_mean_t.zero_()
        self._delta_m2_t.zero_()
        self._refresh_tensors()

    @torch.no_grad()
    def sync_distributed(self) -> None:
        """Exact parallel variance merge across DDP ranks (Chan's algorithm, zero double-counting)."""
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        world = dist.get_world_size()
        dist.all_reduce(self.g_r_max, op=dist.ReduceOp.MAX)
        local_vec = torch.stack([self._delta_count_t, self._delta_mean_t, self._delta_m2_t])
        gathered = [torch.zeros_like(local_vec) for _ in range(world)]
        dist.all_gather(gathered, local_vec)
        sc, sm, sm2 = self._sync_count_t, self._sync_mean_t, self._sync_m2_t
        for g in gathered:
            sc, sm, sm2 = self._chan_merge_tensors(sc, sm, sm2, g[0], g[1], g[2])
        self._sync_count_t.copy_(sc)
        self._sync_mean_t.copy_(sm)
        self._sync_m2_t.copy_(sm2)
        self._delta_count_t.zero_()
        self._delta_mean_t.zero_()
        self._delta_m2_t.zero_()
        self._refresh_tensors()

    def state_dict(self) -> Dict[str, Any]:
        tot_c, tot_m, tot_m2 = self._chan_merge_tensors(
            self._sync_count_t, self._sync_mean_t, self._sync_m2_t,
            self._delta_count_t, self._delta_mean_t, self._delta_m2_t,
        )
        vals = torch.stack([tot_c, tot_m, tot_m2]).cpu().tolist()
        return {
            "g_r_max": self.g_r_max.detach().cpu().clone(),
            "mean": self.mean.detach().cpu().clone(),
            "var": self.var.detach().cpu().clone(),
            "count": self.count.detach().cpu().clone(),
            "m2": float(vals[2]),
            "tot_c": float(vals[0]),
            "tot_m": float(vals[1]),
        }

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.g_r_max.copy_(d["g_r_max"].to(self.device))
        self.mean.copy_(d["mean"].to(self.device))
        self.var.copy_(d["var"].to(self.device))
        self.count.copy_(d["count"].to(self.device))
        sc = float(d.get("tot_c", float(self.count.item())))
        sm = float(d.get("tot_m", float(self.mean.item())))
        sm2 = float(d["m2"]) if "m2" in d else float(self.var.item()) * sc
        self._sync_count_t.fill_(sc)
        self._sync_mean_t.fill_(sm)
        self._sync_m2_t.fill_(sm2)
        self._delta_count_t.zero_()
        self._delta_mean_t.zero_()
        self._delta_m2_t.zero_()
        self.g_r.zero_()


# ---------------------------------------------------------------------------
# GPU N-step Replay Buffer (Holiday-Robot/FlashSAC @ 87edc90 torch_buffer.py)
# ---------------------------------------------------------------------------

class AsymmetricTorchNStepBuffer:
    """GPU uniform replay buffer with exact n-step return accumulation for asymmetric (actor, critic) obs.

    Ported from Holiday-Robot/FlashSAC @ 87edc90 flash_rl/buffers/torch_buffer.py.
    """

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        max_length: int,
        min_length: int,
        n_step: int,
        gamma: float,
        device: torch.device,
        obs_dtype: torch.dtype = torch.float16,
        pos_capacity: int = 0,
        max_ep_track: int = 4096,
        reservoir_capacity: int = 0,
        contact_capacity: int = 0,
        contact_window: int = 30,
        store_raw_cat_violation: bool = False,
    ):
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.max_length = int(max_length)
        self.min_length = int(min_length)
        self.n_step = max(int(n_step), 1)
        self.gamma = float(gamma)
        self.device = device
        self.obs_dtype = obs_dtype
        self.store_raw_cat_violation = bool(store_raw_cat_violation)

        self.actor_obs = torch.empty((self.max_length, self.actor_obs_dim), dtype=obs_dtype, device=device)
        self.next_actor_obs = torch.empty((self.max_length, self.actor_obs_dim), dtype=obs_dtype, device=device)
        self.critic_obs = torch.empty((self.max_length, self.critic_obs_dim), dtype=obs_dtype, device=device)
        self.next_critic_obs = torch.empty((self.max_length, self.critic_obs_dim), dtype=obs_dtype, device=device)
        self.actions = torch.empty((self.max_length, self.action_dim), dtype=obs_dtype, device=device)
        self.rewards = torch.empty((self.max_length,), dtype=torch.float32, device=device)
        self.terminateds = torch.empty((self.max_length,), dtype=torch.float32, device=device)
        self.truncateds = torch.empty((self.max_length,), dtype=torch.float32, device=device)
        self.survivals = torch.ones((self.max_length,), dtype=torch.float32, device=device)
        self.eff_ns = torch.full((self.max_length,), float(self.n_step), dtype=torch.float32, device=device)
        self.is_demo_acts = torch.zeros((self.max_length,), dtype=torch.bool, device=device)
        if self.store_raw_cat_violation:
            self.step_base_rewards = torch.zeros((self.max_length, self.n_step), dtype=torch.float32, device=device)
            self.step_raw_violations = torch.zeros((self.max_length, self.n_step), dtype=torch.float32, device=device)
            self.step_cat_p_max = torch.ones((self.max_length, self.n_step), dtype=torch.float32, device=device)
            self.step_cat_dones = torch.zeros((self.max_length, self.n_step), dtype=torch.bool, device=device)

        self._queue: deque[Dict[str, torch.Tensor]] = deque(maxlen=self.n_step)
        self.num_in_buffer = 0
        self.current_idx = 0
        self._arange_w: Optional[torch.Tensor] = None
        self._ones_w: Optional[torch.Tensor] = None

        # Optional GPU uniform-history Reservoir Replay (Vitter Algorithm R, Isele & Cosgun AAAI 2018)
        # Dual-timescale memory: preserves cliff/collision & solved-stage transitions across all history.
        # Extra row at index `reservoir_capacity` acts as a never-sampled sink for non-winning scatter writes
        # so vectorized batch insertion is race-free (exact last-writer sequential Algorithm R) with zero host syncs.
        self.reservoir_capacity = max(int(reservoir_capacity), 0)
        self.res_num_in_buffer = 0
        self.res_total_seen = 0
        if self.reservoir_capacity > 0:
            cap_alloc = self.reservoir_capacity + 1
            self._res_winner = torch.empty((cap_alloc,), dtype=torch.int64, device=device)
            self._res_trash_idx = torch.tensor(self.reservoir_capacity, dtype=torch.int64, device=device)
            self.res_actor_obs = torch.empty((cap_alloc, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.res_next_actor_obs = torch.empty((cap_alloc, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.res_critic_obs = torch.empty((cap_alloc, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.res_next_critic_obs = torch.empty((cap_alloc, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.res_actions = torch.empty((cap_alloc, self.action_dim), dtype=obs_dtype, device=device)
            self.res_rewards = torch.empty((cap_alloc,), dtype=torch.float32, device=device)
            self.res_terminateds = torch.empty((cap_alloc,), dtype=torch.float32, device=device)
            self.res_truncateds = torch.empty((cap_alloc,), dtype=torch.float32, device=device)
            self.res_survivals = torch.ones((cap_alloc,), dtype=torch.float32, device=device)
            self.res_eff_ns = torch.full((cap_alloc,), float(self.n_step), dtype=torch.float32, device=device)
            self.res_is_demo_acts = torch.zeros((cap_alloc,), dtype=torch.bool, device=device)
            if self.store_raw_cat_violation:
                self.res_step_base_rewards = torch.zeros((cap_alloc, self.n_step), dtype=torch.float32, device=device)
                self.res_step_raw_violations = torch.zeros((cap_alloc, self.n_step), dtype=torch.float32, device=device)
                self.res_step_cat_p_max = torch.ones((cap_alloc, self.n_step), dtype=torch.float32, device=device)
                self.res_step_cat_dones = torch.zeros((cap_alloc, self.n_step), dtype=torch.bool, device=device)

        # Optional GPU positive-episode replay pool (stores complete winning episodes, zero CPU sync)
        # Plus lazy spillover-on-evict ring so long winning episodes (> max_length / W steps) never lose prefixes.
        self.pos_capacity = max(int(pos_capacity), 0)
        self.max_ep_track = max(int(max_ep_track), 16)
        self.pos_num_in_buffer = 0
        self.pos_idx = 0
        self._write_seq = 0
        self.spill_capacity = self.pos_capacity
        self.spill_idx = 0
        self._spill_write_seq = 0
        self._ep_slots: Optional[torch.Tensor] = None
        self._ep_seqs: Optional[torch.Tensor] = None
        self._ep_len: Optional[torch.Tensor] = None
        self._ep_blown: Optional[torch.Tensor] = None
        if self.pos_capacity > 0:
            self.slot_seq = torch.full((self.max_length,), -1, dtype=torch.int64, device=device)
            self.slot_live = torch.zeros((self.max_length,), dtype=torch.bool, device=device)
            self.slot_world = torch.full((self.max_length,), -1, dtype=torch.int32, device=device)
            self.slot_ep_col = torch.zeros((self.max_length,), dtype=torch.int32, device=device)
            self.pos_actor_obs = torch.empty((self.pos_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.pos_next_actor_obs = torch.empty((self.pos_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.pos_critic_obs = torch.empty((self.pos_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.pos_next_critic_obs = torch.empty((self.pos_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.pos_actions = torch.empty((self.pos_capacity, self.action_dim), dtype=obs_dtype, device=device)
            self.pos_rewards = torch.empty((self.pos_capacity,), dtype=torch.float32, device=device)
            self.pos_terminateds = torch.empty((self.pos_capacity,), dtype=torch.float32, device=device)
            self.pos_truncateds = torch.empty((self.pos_capacity,), dtype=torch.float32, device=device)
            self.pos_survivals = torch.ones((self.pos_capacity,), dtype=torch.float32, device=device)
            self.pos_eff_ns = torch.full((self.pos_capacity,), float(self.n_step), dtype=torch.float32, device=device)
            self.pos_is_demo_acts = torch.zeros((self.pos_capacity,), dtype=torch.bool, device=device)

            self.spill_seq = torch.full((self.spill_capacity,), -1, dtype=torch.int64, device=device)
            self.spill_actor_obs = torch.empty((self.spill_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.spill_next_actor_obs = torch.empty((self.spill_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.spill_critic_obs = torch.empty((self.spill_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.spill_next_critic_obs = torch.empty((self.spill_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.spill_actions = torch.empty((self.spill_capacity, self.action_dim), dtype=obs_dtype, device=device)
            self.spill_rewards = torch.empty((self.spill_capacity,), dtype=torch.float32, device=device)
            self.spill_terminateds = torch.empty((self.spill_capacity,), dtype=torch.float32, device=device)
            self.spill_truncateds = torch.empty((self.spill_capacity,), dtype=torch.float32, device=device)
            self.spill_survivals = torch.ones((self.spill_capacity,), dtype=torch.float32, device=device)
            self.spill_eff_ns = torch.full((self.spill_capacity,), float(self.n_step), dtype=torch.float32, device=device)
            self.spill_is_demo_acts = torch.zeros((self.spill_capacity,), dtype=torch.bool, device=device)
            if self.store_raw_cat_violation:
                self.pos_step_base_rewards = torch.zeros((self.pos_capacity, self.n_step), dtype=torch.float32, device=device)
                self.pos_step_raw_violations = torch.zeros((self.pos_capacity, self.n_step), dtype=torch.float32, device=device)
                self.pos_step_cat_p_max = torch.ones((self.pos_capacity, self.n_step), dtype=torch.float32, device=device)
                self.pos_step_cat_dones = torch.zeros((self.pos_capacity, self.n_step), dtype=torch.bool, device=device)
                self.spill_step_base_rewards = torch.zeros((self.spill_capacity, self.n_step), dtype=torch.float32, device=device)
                self.spill_step_raw_violations = torch.zeros((self.spill_capacity, self.n_step), dtype=torch.float32, device=device)
                self.spill_step_cat_p_max = torch.ones((self.spill_capacity, self.n_step), dtype=torch.float32, device=device)
                self.spill_step_cat_dones = torch.zeros((self.spill_capacity, self.n_step), dtype=torch.bool, device=device)

        # Optional GPU near-contact window stratum (stores last `contact_window` transitions before hard illegal contacts)
        self.contact_capacity = max(int(contact_capacity), 0)
        self.contact_window = max(int(contact_window), 1)
        self.contact_num_in_buffer = 0
        self.contact_idx = 0
        self._c_write_seq = 0
        self._c_epoch = 0
        self._c_ep_slots: Optional[torch.Tensor] = None
        self._c_ep_seqs: Optional[torch.Tensor] = None
        self._c_ep_len: Optional[torch.Tensor] = None
        if self.contact_capacity > 0:
            self.c_slot_seq = torch.full((self.max_length,), -1, dtype=torch.int64, device=device)
            self.c_actor_obs = torch.empty((self.contact_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.c_next_actor_obs = torch.empty((self.contact_capacity, self.actor_obs_dim), dtype=obs_dtype, device=device)
            self.c_critic_obs = torch.empty((self.contact_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.c_next_critic_obs = torch.empty((self.contact_capacity, self.critic_obs_dim), dtype=obs_dtype, device=device)
            self.c_actions = torch.empty((self.contact_capacity, self.action_dim), dtype=obs_dtype, device=device)
            self.c_rewards = torch.empty((self.contact_capacity,), dtype=torch.float32, device=device)
            self.c_terminateds = torch.empty((self.contact_capacity,), dtype=torch.float32, device=device)
            self.c_truncateds = torch.empty((self.contact_capacity,), dtype=torch.float32, device=device)
            self.c_survivals = torch.ones((self.contact_capacity,), dtype=torch.float32, device=device)
            self.c_eff_ns = torch.full((self.contact_capacity,), float(self.n_step), dtype=torch.float32, device=device)
            self.c_is_demo_acts = torch.zeros((self.contact_capacity,), dtype=torch.bool, device=device)
            if self.store_raw_cat_violation:
                self.c_step_base_rewards = torch.zeros((self.contact_capacity, self.n_step), dtype=torch.float32, device=device)
                self.c_step_raw_violations = torch.zeros((self.contact_capacity, self.n_step), dtype=torch.float32, device=device)
                self.c_step_cat_p_max = torch.ones((self.contact_capacity, self.n_step), dtype=torch.float32, device=device)
                self.c_step_cat_dones = torch.zeros((self.contact_capacity, self.n_step), dtype=torch.bool, device=device)

    def __len__(self) -> int:
        return self.num_in_buffer

    @property
    def pos_len(self) -> int:
        return self.pos_num_in_buffer

    @property
    def res_len(self) -> int:
        return self.res_num_in_buffer

    @property
    def contact_len(self) -> int:
        return self.contact_num_in_buffer

    @torch.no_grad()
    def _append_contact_from_slots(self, slots: torch.Tensor) -> None:
        m = int(slots.numel())
        if m <= 0 or self.contact_capacity <= 0:
            return
        if m >= self.contact_capacity:
            slots = slots[-self.contact_capacity:]
            m = self.contact_capacity
            dst: Any = slice(0, m)
            self.contact_idx = 0
            self.contact_num_in_buffer = self.contact_capacity
        else:
            end_i = self.contact_idx + m
            if end_i <= self.contact_capacity:
                dst = slice(self.contact_idx, end_i)
            else:
                dst = (torch.arange(m, device=self.device, dtype=torch.int64) + self.contact_idx) % self.contact_capacity
            self.contact_idx = end_i % self.contact_capacity
            self.contact_num_in_buffer = min(self.contact_num_in_buffer + m, self.contact_capacity)
        self.c_actor_obs[dst] = self.actor_obs[slots]
        self.c_next_actor_obs[dst] = self.next_actor_obs[slots]
        self.c_critic_obs[dst] = self.critic_obs[slots]
        self.c_next_critic_obs[dst] = self.next_critic_obs[slots]
        self.c_actions[dst] = self.actions[slots]
        self.c_rewards[dst] = self.rewards[slots]
        self.c_terminateds[dst] = self.terminateds[slots]
        self.c_truncateds[dst] = self.truncateds[slots]
        self.c_survivals[dst] = self.survivals[slots]
        self.c_eff_ns[dst] = self.eff_ns[slots]
        self.c_is_demo_acts[dst] = self.is_demo_acts[slots]
        if self.store_raw_cat_violation:
            self.c_step_base_rewards[dst] = self.step_base_rewards[slots]
            self.c_step_raw_violations[dst] = self.step_raw_violations[slots]
            self.c_step_cat_p_max[dst] = self.step_cat_p_max[slots]
            self.c_step_cat_dones[dst] = self.step_cat_dones[slots]

    def reset_reservoir(self) -> None:
        """Clear uniform-history reservoir counts (e.g. right after CaT c_max freezes so all entries are stationary)."""
        self.res_num_in_buffer = 0
        self.res_total_seen = 0

    def reset_contact_buffer(self) -> None:
        """Clear near-contact replay ring and advance epoch so pending pre-freeze n-step queue entries are excluded."""
        self.contact_idx = 0
        self.contact_num_in_buffer = 0
        self._c_epoch += 1
        if self._c_ep_len is not None:
            self._c_ep_len.zero_()
        if self._c_ep_slots is not None:
            self._c_ep_slots.fill_(-1)
        if self._c_ep_seqs is not None:
            self._c_ep_seqs.fill_(-1)

    @torch.no_grad()
    def _add_to_reservoir(
        self,
        a_o: torch.Tensor,
        c_o: torch.Tensor,
        act: torch.Tensor,
        w_rew: torch.Tensor,
        w_term: torch.Tensor,
        w_trunc: torch.Tensor,
        w_surv: torch.Tensor,
        w_eff_n: torch.Tensor,
        w_is_demo: torch.Tensor,
        w_nxt_a: torch.Tensor,
        w_nxt_c: torch.Tensor,
        w_step_base_rew: Optional[torch.Tensor] = None,
        w_step_raw_viol: Optional[torch.Tensor] = None,
        w_step_cat_pmax: Optional[torch.Tensor] = None,
        w_step_cat_dones: Optional[torch.Tensor] = None,
    ) -> None:
        """Vectorized GPU Vitter Algorithm R uniform-history reservoir insertion (race-free, zero host syncs)."""
        b = int(a_o.shape[0])
        if b <= 0 or self.reservoir_capacity <= 0:
            return
        n_fill = 0
        if self.res_total_seen < self.reservoir_capacity:
            n_fill = min(b, self.reservoir_capacity - self.res_total_seen)
            sl = slice(self.res_total_seen, self.res_total_seen + n_fill)
            self.res_actor_obs[sl] = a_o[:n_fill]
            self.res_critic_obs[sl] = c_o[:n_fill]
            self.res_actions[sl] = act[:n_fill]
            self.res_rewards[sl] = w_rew[:n_fill]
            self.res_terminateds[sl] = w_term[:n_fill]
            self.res_truncateds[sl] = w_trunc[:n_fill]
            self.res_survivals[sl] = w_surv[:n_fill]
            self.res_eff_ns[sl] = w_eff_n[:n_fill]
            self.res_is_demo_acts[sl] = w_is_demo[:n_fill]
            self.res_next_actor_obs[sl] = w_nxt_a[:n_fill]
            self.res_next_critic_obs[sl] = w_nxt_c[:n_fill]
            if self.store_raw_cat_violation and w_step_base_rew is not None and w_step_raw_viol is not None and w_step_cat_pmax is not None and w_step_cat_dones is not None:
                self.res_step_base_rewards[sl] = w_step_base_rew[:n_fill]
                self.res_step_raw_violations[sl] = w_step_raw_viol[:n_fill]
                self.res_step_cat_p_max[sl] = w_step_cat_pmax[:n_fill]
                self.res_step_cat_dones[sl] = w_step_cat_dones[:n_fill]
            self.res_total_seen += n_fill
            self.res_num_in_buffer = self.res_total_seen
        rem = b - n_fill
        if rem > 0:
            counts = torch.arange(
                self.res_total_seen + 1,
                self.res_total_seen + rem + 1,
                device=self.device,
                dtype=torch.float64,
            )
            u = torch.rand(rem, device=self.device, dtype=torch.float64)
            target = torch.floor(u * counts).long()
            in_range = target < self.reservoir_capacity
            dst_all = torch.where(in_range, target, self._res_trash_idx)
            # Resolve same-slot collisions deterministically by keeping the last item in batch order
            # (exact sequential Algorithm R semantics); non-winners write into the unused trash row.
            # Reset only the touched slots in `dst_all` (~8 KB) via index_fill_ (measured 1.5x faster than
            # 16 MB fill_(-1) on RTX 5090 and avoids index_put_ scalar sync overhead).
            order = torch.arange(rem, device=self.device, dtype=torch.int64)
            self._res_winner.index_fill_(0, dst_all, -1)
            self._res_winner.scatter_reduce_(0, dst_all, order, reduce="amax", include_self=True)
            is_winner = in_range & (self._res_winner[dst_all] == order)
            safe_dst = torch.where(is_winner, dst_all, self._res_trash_idx)
            off = n_fill
            self.res_actor_obs[safe_dst] = a_o[off:]
            self.res_critic_obs[safe_dst] = c_o[off:]
            self.res_actions[safe_dst] = act[off:]
            self.res_rewards[safe_dst] = w_rew[off:]
            self.res_terminateds[safe_dst] = w_term[off:]
            self.res_truncateds[safe_dst] = w_trunc[off:]
            self.res_survivals[safe_dst] = w_surv[off:]
            self.res_eff_ns[safe_dst] = w_eff_n[off:]
            self.res_is_demo_acts[safe_dst] = w_is_demo[off:]
            self.res_next_actor_obs[safe_dst] = w_nxt_a[off:]
            self.res_next_critic_obs[safe_dst] = w_nxt_c[off:]
            if self.store_raw_cat_violation and w_step_base_rew is not None and w_step_raw_viol is not None and w_step_cat_pmax is not None and w_step_cat_dones is not None:
                self.res_step_base_rewards[safe_dst] = w_step_base_rew[off:]
                self.res_step_raw_violations[safe_dst] = w_step_raw_viol[off:]
                self.res_step_cat_p_max[safe_dst] = w_step_cat_pmax[off:]
                self.res_step_cat_dones[safe_dst] = w_step_cat_dones[off:]
            self.res_total_seen += rem

    def can_sample(self) -> bool:
        return self.num_in_buffer >= self.min_length

    def clear_n_step_queue(self) -> None:
        """Flush in-flight n-step queue & per-world episode tracking (call on external reset, e.g., after eval)."""
        self._queue.clear()
        if self._ep_len is not None:
            self._ep_len.zero_()
        if self._ep_blown is not None:
            self._ep_blown.zero_()
        if self._c_ep_len is not None:
            self._c_ep_len.zero_()
        if self._c_ep_slots is not None:
            self._c_ep_slots.fill_(-1)
        if self._c_ep_seqs is not None:
            self._c_ep_seqs.fill_(-1)
        if self.pos_capacity > 0:
            self.slot_live.zero_()

    @torch.no_grad()
    def _ensure_ep_trackers(self, w: int) -> None:
        if self._ep_slots is None or self._ep_slots.shape[0] != w:
            self._ep_slots = torch.full((w, self.max_ep_track), -1, dtype=torch.int64, device=self.device)
            self._ep_seqs = torch.full((w, self.max_ep_track), -1, dtype=torch.int64, device=self.device)
            self._ep_len = torch.zeros((w,), dtype=torch.int64, device=self.device)
            self._ep_blown = torch.zeros((w,), dtype=torch.bool, device=self.device)

    @torch.no_grad()
    def _clear_worlds_live_slots(self, worlds: torch.Tensor) -> None:
        if self.pos_capacity <= 0 or int(worlds.numel()) == 0 or self._ep_len is None:
            return
        assert self._ep_slots is not None and self._ep_seqs is not None
        lens = self._ep_len[worlds].clamp(max=self.max_ep_track)
        max_l = int(lens.max().item())
        if max_l <= 0:
            return
        cols = torch.arange(max_l, device=self.device, dtype=torch.int64).unsqueeze(0)
        valid_c = cols < lens.unsqueeze(1)
        slots = self._ep_slots[worlds, :max_l]
        seqs = self._ep_seqs[worlds, :max_l]
        in_main = valid_c & (slots >= 0) & (slots < self.max_length)
        if bool(in_main.any()):
            m_slots = slots[in_main]
            m_seqs = seqs[in_main]
            still = self.slot_seq[m_slots] == m_seqs
            if bool(still.any()):
                self.slot_live[m_slots[still]] = False

    @torch.no_grad()
    def _spill_evicted_main_slots(self, target_slots: torch.Tensor) -> None:
        """Preserve still-running episode prefix slots right before the main ring overwrites them."""
        if self.pos_capacity <= 0 or int(target_slots.numel()) == 0 or self._ep_slots is None:
            return
        assert self._ep_seqs is not None
        ev_mask = self.slot_live[target_slots]
        if not bool(ev_mask.any()):
            return
        ev_src = target_slots[ev_mask]
        self.slot_live[ev_src] = False
        k = int(ev_src.numel())
        if k > self.spill_capacity:
            ev_src = ev_src[-self.spill_capacity:]
            k = self.spill_capacity
        ev_w = self.slot_world[ev_src].long()
        ev_col = self.slot_ep_col[ev_src].long()
        spill_dst = (torch.arange(k, device=self.device, dtype=torch.int64) + self.spill_idx) % self.spill_capacity

        self.spill_actor_obs[spill_dst] = self.actor_obs[ev_src]
        self.spill_critic_obs[spill_dst] = self.critic_obs[ev_src]
        self.spill_actions[spill_dst] = self.actions[ev_src]
        self.spill_rewards[spill_dst] = self.rewards[ev_src]
        self.spill_terminateds[spill_dst] = self.terminateds[ev_src]
        self.spill_truncateds[spill_dst] = self.truncateds[ev_src]
        self.spill_survivals[spill_dst] = self.survivals[ev_src]
        self.spill_eff_ns[spill_dst] = self.eff_ns[ev_src]
        self.spill_is_demo_acts[spill_dst] = self.is_demo_acts[ev_src]
        self.spill_next_actor_obs[spill_dst] = self.next_actor_obs[ev_src]
        self.spill_next_critic_obs[spill_dst] = self.next_critic_obs[ev_src]
        if self.store_raw_cat_violation:
            self.spill_step_base_rewards[spill_dst] = self.step_base_rewards[ev_src]
            self.spill_step_raw_violations[spill_dst] = self.step_raw_violations[ev_src]
            self.spill_step_cat_p_max[spill_dst] = self.step_cat_p_max[ev_src]
            self.spill_step_cat_dones[spill_dst] = self.step_cat_dones[ev_src]

        self._spill_write_seq += 1
        self.spill_seq[spill_dst] = self._spill_write_seq
        self._ep_slots[ev_w, ev_col] = self.max_length + spill_dst
        self._ep_seqs[ev_w, ev_col] = self._spill_write_seq
        self.spill_idx = (self.spill_idx + k) % self.spill_capacity

    @torch.no_grad()
    def _append_pos_from_slots(self, src_slots: torch.Tensor, from_spill: bool = False) -> None:
        b = int(src_slots.numel())
        if b == 0 or self.pos_capacity <= 0:
            return
        if b > self.pos_capacity:
            src_slots = src_slots[-self.pos_capacity:]
            b = self.pos_capacity
        end_idx = self.pos_idx + b
        if end_idx <= self.pos_capacity:
            sl: Any = slice(self.pos_idx, end_idx)
        else:
            sl = (torch.arange(b, device=self.device) + self.pos_idx) % self.pos_capacity
        if from_spill:
            self.pos_actor_obs[sl] = self.spill_actor_obs[src_slots]
            self.pos_critic_obs[sl] = self.spill_critic_obs[src_slots]
            self.pos_actions[sl] = self.spill_actions[src_slots]
            self.pos_rewards[sl] = self.spill_rewards[src_slots]
            self.pos_terminateds[sl] = self.spill_terminateds[src_slots]
            self.pos_truncateds[sl] = self.spill_truncateds[src_slots]
            self.pos_survivals[sl] = self.spill_survivals[src_slots]
            self.pos_eff_ns[sl] = self.spill_eff_ns[src_slots]
            self.pos_is_demo_acts[sl] = self.spill_is_demo_acts[src_slots]
            self.pos_next_actor_obs[sl] = self.spill_next_actor_obs[src_slots]
            self.pos_next_critic_obs[sl] = self.spill_next_critic_obs[src_slots]
            if self.store_raw_cat_violation:
                self.pos_step_base_rewards[sl] = self.spill_step_base_rewards[src_slots]
                self.pos_step_raw_violations[sl] = self.spill_step_raw_violations[src_slots]
                self.pos_step_cat_p_max[sl] = self.spill_step_cat_p_max[src_slots]
                self.pos_step_cat_dones[sl] = self.spill_step_cat_dones[src_slots]
        else:
            self.pos_actor_obs[sl] = self.actor_obs[src_slots]
            self.pos_critic_obs[sl] = self.critic_obs[src_slots]
            self.pos_actions[sl] = self.actions[src_slots]
            self.pos_rewards[sl] = self.rewards[src_slots]
            self.pos_terminateds[sl] = self.terminateds[src_slots]
            self.pos_truncateds[sl] = self.truncateds[src_slots]
            self.pos_survivals[sl] = self.survivals[src_slots]
            self.pos_eff_ns[sl] = self.eff_ns[src_slots]
            self.pos_is_demo_acts[sl] = self.is_demo_acts[src_slots]
            self.pos_next_actor_obs[sl] = self.next_actor_obs[src_slots]
            self.pos_next_critic_obs[sl] = self.next_critic_obs[src_slots]
            if self.store_raw_cat_violation:
                self.pos_step_base_rewards[sl] = self.step_base_rewards[src_slots]
                self.pos_step_raw_violations[sl] = self.step_raw_violations[src_slots]
                self.pos_step_cat_p_max[sl] = self.step_cat_p_max[src_slots]
                self.pos_step_cat_dones[sl] = self.step_cat_dones[src_slots]
        self.pos_num_in_buffer = min(self.pos_num_in_buffer + b, self.pos_capacity)
        self.pos_idx = (self.pos_idx + b) % self.pos_capacity

    @torch.no_grad()
    def add(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        next_actor_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        drop_mask: Optional[torch.Tensor] = None,
        won: Optional[torch.Tensor] = None,
        cat_prob: Optional[torch.Tensor] = None,
        skip_pos: Optional[torch.Tensor] = None,
        is_demo_act: Optional[torch.Tensor] = None,
        contact_hit: Optional[torch.Tensor] = None,
        raw_cat_violation: Optional[torch.Tensor] = None,
        base_reward: Optional[torch.Tensor] = None,
        cat_p_max: Optional[float | torch.Tensor] = None,
    ) -> None:
        w = int(actor_obs.shape[0])
        rew_t = reward.detach().to(self.device, dtype=torch.float32, copy=True)
        bad_rew = ~torch.isfinite(rew_t)
        drop_t = (
            drop_mask.detach().to(self.device, dtype=torch.bool, copy=True) | bad_rew
            if drop_mask is not None
            else bad_rew
        )
        won_t = (
            won.detach().to(self.device, dtype=torch.bool, copy=True)
            if won is not None
            else torch.zeros(w, dtype=torch.bool, device=self.device)
        )
        surv_t = (
            1.0 - cat_prob.detach().to(self.device, dtype=torch.float32, copy=True).clamp(0.0, 1.0)
            if cat_prob is not None
            else torch.ones(w, dtype=torch.float32, device=self.device)
        )
        skip_pos_t = (
            skip_pos.detach().to(self.device, dtype=torch.bool, copy=True)
            if skip_pos is not None
            else torch.zeros(w, dtype=torch.bool, device=self.device)
        )
        is_demo_t = (
            is_demo_act.detach().to(self.device, dtype=torch.bool, copy=True)
            if is_demo_act is not None
            else torch.zeros(w, dtype=torch.bool, device=self.device)
        )
        contact_hit_t = (
            contact_hit.detach().to(self.device, dtype=torch.bool, copy=True)
            if contact_hit is not None
            else torch.zeros(w, dtype=torch.bool, device=self.device)
        )
        q_item: Dict[str, Any] = {
            "actor_obs": actor_obs.detach().to(self.device, dtype=self.obs_dtype, copy=True),
            "critic_obs": critic_obs.detach().to(self.device, dtype=self.obs_dtype, copy=True),
            "action": action.detach().to(self.device, dtype=self.obs_dtype, copy=True),
            "reward": rew_t,
            "terminated": terminated.detach().to(self.device, dtype=torch.float32, copy=True),
            "truncated": truncated.detach().to(self.device, dtype=torch.float32, copy=True),
            "next_actor_obs": next_actor_obs.detach().to(self.device, dtype=self.obs_dtype, copy=True),
            "next_critic_obs": next_critic_obs.detach().to(self.device, dtype=self.obs_dtype, copy=True),
            "drop": drop_t,
            "has_drop": True,
            "won": won_t,
            "surv": surv_t,
            "skip_pos": skip_pos_t,
            "is_demo_act": is_demo_t,
            "contact_hit": contact_hit_t,
            "c_epoch": self._c_epoch,
        }
        if self.store_raw_cat_violation:
            q_item["base_reward"] = (
                base_reward.detach().to(self.device, dtype=torch.float32, copy=True)
                if base_reward is not None
                else rew_t.clone()
            )
            q_item["raw_cat_violation"] = (
                raw_cat_violation.detach().to(self.device, dtype=torch.float32, copy=True).clamp_min(0.0)
                if raw_cat_violation is not None
                else torch.zeros(w, dtype=torch.float32, device=self.device)
            )
            if cat_p_max is None:
                q_item["cat_p_max"] = torch.ones(w, dtype=torch.float32, device=self.device)
            elif isinstance(cat_p_max, torch.Tensor):
                q_item["cat_p_max"] = cat_p_max.detach().to(self.device, dtype=torch.float32, copy=True).clamp(0.0, 1.0)
            else:
                q_item["cat_p_max"] = torch.full((w,), max(0.0, min(1.0, float(cat_p_max))), dtype=torch.float32, device=self.device)
        self._queue.append(q_item)
        if len(self._queue) < self.n_step:
            return

        # Compute exact n-step transition breaking at any done (terminated | truncated | drop),
        # propagating per-step CaT survival factor surv = prod(1 - cat_prob_t) and exact eff_n in 1..n_step.
        # Fully branchless on GPU (zero per-step bool(dm.any()) host syncs).
        if self._arange_w is None or len(self._arange_w) != w:
            self._arange_w = torch.arange(w, device=self.device, dtype=torch.int64)
            self._ones_w = torch.ones(w, dtype=torch.float32, device=self.device)
        first = self._queue[0]
        last = self._queue[-1]
        # Borrow queue-owned tensors directly: every loop iteration rebinds via out-of-place torch.where,
        # and ring writes copy into storage without mutating queue items.
        n_rew = last["reward"]
        n_term = last["terminated"]
        n_trunc = last["truncated"]
        n_nxt_a = last["next_actor_obs"]
        n_nxt_c = last["next_critic_obs"]
        n_drop = last["drop"]
        n_surv = last["surv"]
        n_eff_n = self._ones_w

        if self.store_raw_cat_violation:
            n_step_base_rew = torch.stack([tr["base_reward"] for tr in self._queue], dim=1)
            n_step_raw_viol = torch.stack([tr["raw_cat_violation"] for tr in self._queue], dim=1)
            n_step_cat_pmax = torch.stack([tr["cat_p_max"] for tr in self._queue], dim=1)
            n_step_cat_dones = torch.stack(
                [tr["terminated"].bool() | tr["truncated"].bool() | tr["drop"] for tr in self._queue],
                dim=1,
            )
        else:
            n_step_base_rew = n_step_raw_viol = n_step_cat_pmax = n_step_cat_dones = None

        for idx in reversed(range(self.n_step - 1)):
            tr = self._queue[idx]
            dm = tr["terminated"].bool() | tr["truncated"].bool() | tr["drop"]
            sv = tr["surv"]
            # torch.where (not * cont) prevents IEEE NaN * 0.0 == NaN leaking across episode boundaries!
            n_rew = torch.where(dm, tr["reward"], tr["reward"] + (self.gamma * sv) * n_rew)
            n_surv = torch.where(dm, sv, sv * n_surv)
            n_eff_n = torch.where(dm, self._ones_w, n_eff_n + 1.0)
            n_term = torch.where(dm, tr["terminated"], n_term)
            n_trunc = torch.where(dm, tr["truncated"], n_trunc)
            dm_col = dm[:, None]
            n_nxt_a = torch.where(dm_col, tr["next_actor_obs"], n_nxt_a)
            n_nxt_c = torch.where(dm_col, tr["next_critic_obs"], n_nxt_c)
            n_drop = torch.where(dm, tr["drop"], n_drop)

        # Combine rare step-level boolean flags into a single host read instead of 6-10 separate syncs.
        keep = ~n_drop
        first_drop = first["drop"]
        first_done = first["terminated"].bool() | first["truncated"].bool()
        if self.pos_capacity > 0:
            self._ensure_ep_trackers(w)
            assert self._ep_slots is not None and self._ep_seqs is not None
            assert self._ep_len is not None and self._ep_blown is not None
            all_keep_t = keep.all()
            any_keep_t = keep.any()
            # Precompute fast-path target slots for eviction check in the same single stacked read
            end_fast = self.current_idx + w
            if end_fast <= self.max_length:
                evict_fast_t = self.slot_live[self.current_idx:end_fast].any()
            else:
                evict_fast_t = self.slot_live[(self._arange_w + self.current_idx) % self.max_length].any()
            any_fdrop_t = first_drop.any()
            any_fdone_t = first_done.any()
            all_keep, any_keep, evict_fast, any_fdrop, any_fdone = torch.stack(
                [all_keep_t, any_keep_t, evict_fast_t, any_fdrop_t, any_fdone_t]
            ).tolist()
        elif self.contact_capacity > 0:
            all_keep, any_keep, any_fdone = torch.stack([keep.all(), keep.any(), first_done.any()]).tolist()
            evict_fast = any_fdrop = False
        else:
            if not any(tr["has_drop"] for tr in self._queue):
                all_keep, any_keep = True, True
            else:
                all_keep, any_keep = torch.stack([keep.all(), keep.any()]).tolist()
            evict_fast = any_fdrop = any_fdone = False

        # Never insert physics-blown (drop_mask=True) transitions into the replay buffer
        written_slots: Optional[torch.Tensor] = None
        written_worlds: Optional[torch.Tensor] = None
        if any_keep:
            if all_keep:
                a_o = first["actor_obs"]
                c_o = first["critic_obs"]
                act = first["action"]
                w_is_demo = first["is_demo_act"]
                w_rew, w_term, w_trunc = n_rew, n_term, n_trunc
                w_surv, w_eff_n = n_surv, n_eff_n
                w_nxt_a, w_nxt_c = n_nxt_a, n_nxt_c
                w_step_base_rew = n_step_base_rew
                w_step_raw_viol = n_step_raw_viol
                w_step_cat_pmax = n_step_cat_pmax
                w_step_cat_dones = n_step_cat_dones
                written_worlds = self._arange_w
                b = w
            else:
                written_worlds = keep.nonzero(as_tuple=False).flatten()
                a_o = first["actor_obs"].index_select(0, written_worlds)
                c_o = first["critic_obs"].index_select(0, written_worlds)
                act = first["action"].index_select(0, written_worlds)
                w_is_demo = first["is_demo_act"].index_select(0, written_worlds)
                w_rew = n_rew.index_select(0, written_worlds)
                w_term = n_term.index_select(0, written_worlds)
                w_trunc = n_trunc.index_select(0, written_worlds)
                w_surv = n_surv.index_select(0, written_worlds)
                w_eff_n = n_eff_n.index_select(0, written_worlds)
                w_nxt_a = n_nxt_a.index_select(0, written_worlds)
                w_nxt_c = n_nxt_c.index_select(0, written_worlds)
                w_step_base_rew = n_step_base_rew.index_select(0, written_worlds) if n_step_base_rew is not None else None
                w_step_raw_viol = n_step_raw_viol.index_select(0, written_worlds) if n_step_raw_viol is not None else None
                w_step_cat_pmax = n_step_cat_pmax.index_select(0, written_worlds) if n_step_cat_pmax is not None else None
                w_step_cat_dones = n_step_cat_dones.index_select(0, written_worlds) if n_step_cat_dones is not None else None
                b = int(a_o.shape[0])

            end_idx = self.current_idx + b
            if end_idx <= self.max_length:
                sl: Any = slice(self.current_idx, end_idx)
                written_slots = (
                    self._arange_w + self.current_idx
                    if b == w
                    else torch.arange(self.current_idx, end_idx, device=self.device, dtype=torch.int64)
                )
            else:
                base_ar = self._arange_w if b == w else torch.arange(b, device=self.device, dtype=torch.int64)
                written_slots = (base_ar + self.current_idx) % self.max_length
                sl = written_slots

            if self.pos_capacity > 0 and (evict_fast if all_keep else True):
                self._spill_evicted_main_slots(written_slots)

            self.actor_obs[sl] = a_o
            self.critic_obs[sl] = c_o
            self.actions[sl] = act
            self.rewards[sl] = w_rew
            self.terminateds[sl] = w_term
            self.truncateds[sl] = w_trunc
            self.survivals[sl] = w_surv
            self.eff_ns[sl] = w_eff_n
            self.is_demo_acts[sl] = w_is_demo
            self.next_actor_obs[sl] = w_nxt_a
            self.next_critic_obs[sl] = w_nxt_c
            if self.store_raw_cat_violation and w_step_base_rew is not None and w_step_raw_viol is not None and w_step_cat_pmax is not None and w_step_cat_dones is not None:
                self.step_base_rewards[sl] = w_step_base_rew
                self.step_raw_violations[sl] = w_step_raw_viol
                self.step_cat_p_max[sl] = w_step_cat_pmax
                self.step_cat_dones[sl] = w_step_cat_dones

            if self.pos_capacity > 0:
                self._write_seq += 1
                self.slot_seq[sl] = self._write_seq
                self.slot_live[sl] = False
            if self.contact_capacity > 0:
                self._c_write_seq += 1
                self.c_slot_seq[sl] = self._c_write_seq

            self.num_in_buffer = min(self.num_in_buffer + b, self.max_length)
            self.current_idx = (self.current_idx + b) % self.max_length

            if self.reservoir_capacity > 0:
                self._add_to_reservoir(
                    a_o, c_o, act, w_rew, w_term, w_trunc, w_surv, w_eff_n, w_is_demo, w_nxt_a, w_nxt_c,
                    w_step_base_rew=w_step_base_rew,
                    w_step_raw_viol=w_step_raw_viol,
                    w_step_cat_pmax=w_step_cat_pmax,
                    w_step_cat_dones=w_step_cat_dones,
                )

        # Track per-world episode slots on GPU and copy complete winning episodes into pos_buf
        if self.pos_capacity > 0:
            assert self._ep_slots is not None and self._ep_seqs is not None
            assert self._ep_len is not None and self._ep_blown is not None
            if any_fdrop:
                self._ep_blown |= first_drop
                self._clear_worlds_live_slots(first_drop.nonzero(as_tuple=False).flatten())
            if written_slots is not None and written_worlds is not None:
                # Skip FreezeLatch zero-action hold steps in pos_buf while keeping active + winning terminal steps
                rec_mask = (~first["skip_pos"][written_worlds]) | first_done[written_worlds]
                rec_all, rec_any = torch.stack([rec_mask.all(), rec_mask.any()]).tolist()
                if rec_any:
                    if rec_all:
                        rec_w = written_worlds
                        rec_s = written_slots
                    else:
                        rec_w = written_worlds[rec_mask]
                        rec_s = written_slots[rec_mask]
                    ep_len_w = self._ep_len[rec_w]
                    pos_col = ep_len_w % self.max_ep_track
                    wrapped = ep_len_w >= self.max_ep_track
                    live_w = ~self._ep_blown[rec_w]
                    any_wrap, all_live, any_live = torch.stack([wrapped.any(), live_w.all(), live_w.any()]).tolist()
                    if any_wrap:
                        old_s = self._ep_slots[rec_w[wrapped], pos_col[wrapped]]
                        old_q = self._ep_seqs[rec_w[wrapped], pos_col[wrapped]]
                        old_main = (old_s >= 0) & (old_s < self.max_length)
                        if bool(old_main.any()):
                            om_s = old_s[old_main]
                            om_q = old_q[old_main]
                            still_o = self.slot_seq[om_s] == om_q
                            if bool(still_o.any()):
                                self.slot_live[om_s[still_o]] = False
                    self._ep_slots[rec_w, pos_col] = rec_s
                    self._ep_seqs[rec_w, pos_col] = self._write_seq
                    self._ep_len[rec_w] += 1
                    if any_live:
                        if all_live:
                            self.slot_live[rec_s] = True
                            self.slot_world[rec_s] = rec_w.int()
                            self.slot_ep_col[rec_s] = pos_col.int()
                        else:
                            ls = rec_s[live_w]
                            self.slot_live[ls] = True
                            self.slot_world[ls] = rec_w[live_w].int()
                            self.slot_ep_col[ls] = pos_col[live_w].int()

            # Flush episode when `first` is its final step (all n-step suffix transitions have now been written!)
            if any_fdone:
                won_end = first_done & first["won"] & ~self._ep_blown & ~first_drop & (self._ep_len > 0)
                if bool(won_end.any()):
                    w_win = won_end.nonzero(as_tuple=False).flatten()
                    lens_w = self._ep_len[w_win].clamp(max=self.max_ep_track)
                    max_l = int(lens_w.max().item())
                    cols = torch.arange(max_l, device=self.device, dtype=torch.int64).unsqueeze(0)
                    valid_c = cols < lens_w.unsqueeze(1)
                    cand_slots = self._ep_slots[w_win, :max_l]
                    cand_seqs = self._ep_seqs[w_win, :max_l]

                    in_spill = valid_c & (cand_slots >= self.max_length)
                    in_main = valid_c & (cand_slots >= 0) & (cand_slots < self.max_length)
                    has_spill, has_main = torch.stack([in_spill.any(), in_main.any()]).tolist()
                    if has_spill:
                        sp_s = cand_slots[in_spill] - self.max_length
                        sp_q = cand_seqs[in_spill]
                        fresh_sp = sp_s[self.spill_seq[sp_s] == sp_q]
                        if int(fresh_sp.numel()) > 0:
                            self._append_pos_from_slots(fresh_sp, from_spill=True)
                    if has_main:
                        mn_s = cand_slots[in_main]
                        mn_q = cand_seqs[in_main]
                        fresh_mn = mn_s[self.slot_seq[mn_s] == mn_q]
                        if int(fresh_mn.numel()) > 0:
                            self._append_pos_from_slots(fresh_mn, from_spill=False)

                self._clear_worlds_live_slots(first_done.nonzero(as_tuple=False).flatten())
                self._ep_len[first_done] = 0
                self._ep_blown[first_done] = False

        # Track per-world last `contact_window` control periods and flush into contact_buf on hard illegal contact ends
        if self.contact_capacity > 0:
            if self._c_ep_slots is None or int(self._c_ep_slots.shape[0]) != w:
                self._c_ep_slots = torch.full((w, self.contact_window), -1, dtype=torch.int64, device=self.device)
                self._c_ep_seqs = torch.full((w, self.contact_window), -1, dtype=torch.int64, device=self.device)
                self._c_ep_len = torch.zeros(w, dtype=torch.int64, device=self.device)
            if first["c_epoch"] == self._c_epoch:
                # Advance all worlds by 1 period (writing -1 for dropped/unwritten steps so dropped steps never extend the window)
                all_w = torch.arange(w, device=self.device, dtype=torch.int64)
                c_col_all = self._c_ep_len % self.contact_window
                self._c_ep_slots[all_w, c_col_all] = -1
                self._c_ep_seqs[all_w, c_col_all] = -1
                if written_slots is not None and written_worlds is not None:
                    c_col_w = c_col_all[written_worlds]
                    self._c_ep_slots[written_worlds, c_col_w] = written_slots
                    self._c_ep_seqs[written_worlds, c_col_w] = self._c_write_seq
                self._c_ep_len += 1
                if any_fdone:
                    c_end = first_done & first["contact_hit"] & ~first_drop & (self._c_ep_len > 0)
                    if bool(c_end.any()):
                        w_c = c_end.nonzero(as_tuple=False).flatten()
                        lens_c = self._c_ep_len[w_c].clamp(max=self.contact_window)
                        max_lc = int(lens_c.max().item())
                        cols_c = torch.arange(max_lc, device=self.device, dtype=torch.int64).unsqueeze(0)
                        valid_cc = cols_c < lens_c.unsqueeze(1)
                        cand_s = self._c_ep_slots[w_c, :max_lc]
                        cand_q = self._c_ep_seqs[w_c, :max_lc]
                        in_m = valid_cc & (cand_s >= 0) & (cand_s < self.max_length)
                        if bool(in_m.any()):
                            ms = cand_s[in_m]
                            mq = cand_q[in_m]
                            fresh = ms[self.c_slot_seq[ms] == mq]
                            if int(fresh.numel()) > 0:
                                self._append_contact_from_slots(fresh)
                    self._c_ep_len[first_done] = 0
            elif any_fdone:
                self._c_ep_len[first_done] = 0

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        pos_frac: float = 0.0,
        reservoir_frac: float = 0.0,
        contact_frac: float = 0.0,
        *,
        recompute_c_max: Optional[float | torch.Tensor] = None,
        recompute_violation_penalty: float = 0.0,
        recompute_use_sqrt: bool = True,
    ) -> Dict[str, torch.Tensor]:
        batch_size = int(batch_size)
        n_res = 0
        if reservoir_frac > 0.0 and self.reservoir_capacity > 0 and self.res_num_in_buffer >= batch_size:
            n_res = min(batch_size, max(0, int(round(batch_size * float(reservoir_frac)))))
        n_pos = 0
        if pos_frac > 0.0 and self.pos_capacity > 0 and self.pos_num_in_buffer >= batch_size:
            n_pos = min(batch_size - n_res, max(0, int(round(batch_size * float(pos_frac)))))
        n_contact = 0
        if contact_frac > 0.0 and self.contact_capacity > 0 and self.contact_num_in_buffer >= batch_size:
            n_contact = min(batch_size - n_res - n_pos, max(0, int(round(batch_size * float(contact_frac)))))
        n_main = batch_size - n_res - n_pos - n_contact
        if n_pos == 0 and n_res == 0 and n_contact == 0:
            idxs = torch.randint(0, self.num_in_buffer, (batch_size,), device=self.device)
            batch: Dict[str, torch.Tensor] = {
                "actor_observation": self.actor_obs[idxs].float(),
                "actor_next_observation": self.next_actor_obs[idxs].float(),
                "observation": self.critic_obs[idxs].float(),
                "next_observation": self.next_critic_obs[idxs].float(),
                "action": self.actions[idxs].float(),
                "reward": self.rewards[idxs],
                "terminated": self.terminateds[idxs],
                "truncated": self.truncateds[idxs],
                "survival": self.survivals[idxs],
                "eff_n": self.eff_ns[idxs],
                "is_demo_act": self.is_demo_acts[idxs].float(),
            }
            if self.store_raw_cat_violation:
                batch["step_base_rewards"] = self.step_base_rewards[idxs]
                batch["step_raw_violations"] = self.step_raw_violations[idxs]
                batch["step_cat_p_max"] = self.step_cat_p_max[idxs]
                batch["step_cat_dones"] = self.step_cat_dones[idxs]
        else:
            parts: Dict[str, list[torch.Tensor]] = {
                "actor_observation": [],
                "actor_next_observation": [],
                "observation": [],
                "next_observation": [],
                "action": [],
                "reward": [],
                "terminated": [],
                "truncated": [],
                "survival": [],
                "eff_n": [],
                "is_demo_act": [],
            }
            if self.store_raw_cat_violation:
                parts["step_base_rewards"] = []
                parts["step_raw_violations"] = []
                parts["step_cat_p_max"] = []
                parts["step_cat_dones"] = []
            if n_main > 0:
                m_idx = torch.randint(0, self.num_in_buffer, (n_main,), device=self.device)
                parts["actor_observation"].append(self.actor_obs[m_idx])
                parts["actor_next_observation"].append(self.next_actor_obs[m_idx])
                parts["observation"].append(self.critic_obs[m_idx])
                parts["next_observation"].append(self.next_critic_obs[m_idx])
                parts["action"].append(self.actions[m_idx])
                parts["reward"].append(self.rewards[m_idx])
                parts["terminated"].append(self.terminateds[m_idx])
                parts["truncated"].append(self.truncateds[m_idx])
                parts["survival"].append(self.survivals[m_idx])
                parts["eff_n"].append(self.eff_ns[m_idx])
                parts["is_demo_act"].append(self.is_demo_acts[m_idx])
                if self.store_raw_cat_violation:
                    parts["step_base_rewards"].append(self.step_base_rewards[m_idx])
                    parts["step_raw_violations"].append(self.step_raw_violations[m_idx])
                    parts["step_cat_p_max"].append(self.step_cat_p_max[m_idx])
                    parts["step_cat_dones"].append(self.step_cat_dones[m_idx])
            if n_res > 0:
                r_idx = torch.randint(0, self.res_num_in_buffer, (n_res,), device=self.device)
                parts["actor_observation"].append(self.res_actor_obs[r_idx])
                parts["actor_next_observation"].append(self.res_next_actor_obs[r_idx])
                parts["observation"].append(self.res_critic_obs[r_idx])
                parts["next_observation"].append(self.res_next_critic_obs[r_idx])
                parts["action"].append(self.res_actions[r_idx])
                parts["reward"].append(self.res_rewards[r_idx])
                parts["terminated"].append(self.res_terminateds[r_idx])
                parts["truncated"].append(self.res_truncateds[r_idx])
                parts["survival"].append(self.res_survivals[r_idx])
                parts["eff_n"].append(self.res_eff_ns[r_idx])
                parts["is_demo_act"].append(self.res_is_demo_acts[r_idx])
                if self.store_raw_cat_violation:
                    parts["step_base_rewards"].append(self.res_step_base_rewards[r_idx])
                    parts["step_raw_violations"].append(self.res_step_raw_violations[r_idx])
                    parts["step_cat_p_max"].append(self.res_step_cat_p_max[r_idx])
                    parts["step_cat_dones"].append(self.res_step_cat_dones[r_idx])
            if n_pos > 0:
                p_idx = torch.randint(0, self.pos_num_in_buffer, (n_pos,), device=self.device)
                parts["actor_observation"].append(self.pos_actor_obs[p_idx])
                parts["actor_next_observation"].append(self.pos_next_actor_obs[p_idx])
                parts["observation"].append(self.pos_critic_obs[p_idx])
                parts["next_observation"].append(self.pos_next_critic_obs[p_idx])
                parts["action"].append(self.pos_actions[p_idx])
                parts["reward"].append(self.pos_rewards[p_idx])
                parts["terminated"].append(self.pos_terminateds[p_idx])
                parts["truncated"].append(self.pos_truncateds[p_idx])
                parts["survival"].append(self.pos_survivals[p_idx])
                parts["eff_n"].append(self.pos_eff_ns[p_idx])
                parts["is_demo_act"].append(self.pos_is_demo_acts[p_idx])
                if self.store_raw_cat_violation:
                    parts["step_base_rewards"].append(self.pos_step_base_rewards[p_idx])
                    parts["step_raw_violations"].append(self.pos_step_raw_violations[p_idx])
                    parts["step_cat_p_max"].append(self.pos_step_cat_p_max[p_idx])
                    parts["step_cat_dones"].append(self.pos_step_cat_dones[p_idx])
            if n_contact > 0:
                c_idx = torch.randint(0, self.contact_num_in_buffer, (n_contact,), device=self.device)
                parts["actor_observation"].append(self.c_actor_obs[c_idx])
                parts["actor_next_observation"].append(self.c_next_actor_obs[c_idx])
                parts["observation"].append(self.c_critic_obs[c_idx])
                parts["next_observation"].append(self.c_next_critic_obs[c_idx])
                parts["action"].append(self.c_actions[c_idx])
                parts["reward"].append(self.c_rewards[c_idx])
                parts["terminated"].append(self.c_terminateds[c_idx])
                parts["truncated"].append(self.c_truncateds[c_idx])
                parts["survival"].append(self.c_survivals[c_idx])
                parts["eff_n"].append(self.c_eff_ns[c_idx])
                parts["is_demo_act"].append(self.c_is_demo_acts[c_idx])
                if self.store_raw_cat_violation:
                    parts["step_base_rewards"].append(self.c_step_base_rewards[c_idx])
                    parts["step_raw_violations"].append(self.c_step_raw_violations[c_idx])
                    parts["step_cat_p_max"].append(self.c_step_cat_p_max[c_idx])
                    parts["step_cat_dones"].append(self.c_step_cat_dones[c_idx])
            batch = {
                "actor_observation": torch.cat(parts["actor_observation"], dim=0).float(),
                "actor_next_observation": torch.cat(parts["actor_next_observation"], dim=0).float(),
                "observation": torch.cat(parts["observation"], dim=0).float(),
                "next_observation": torch.cat(parts["next_observation"], dim=0).float(),
                "action": torch.cat(parts["action"], dim=0).float(),
                "reward": torch.cat(parts["reward"], dim=0),
                "terminated": torch.cat(parts["terminated"], dim=0),
                "truncated": torch.cat(parts["truncated"], dim=0),
                "survival": torch.cat(parts["survival"], dim=0),
                "eff_n": torch.cat(parts["eff_n"], dim=0),
                "is_demo_act": torch.cat(parts["is_demo_act"], dim=0).float(),
            }
            if self.store_raw_cat_violation:
                batch["step_base_rewards"] = torch.cat(parts["step_base_rewards"], dim=0)
                batch["step_raw_violations"] = torch.cat(parts["step_raw_violations"], dim=0)
                batch["step_cat_p_max"] = torch.cat(parts["step_cat_p_max"], dim=0)
                batch["step_cat_dones"] = torch.cat(parts["step_cat_dones"], dim=0)

        if recompute_c_max is not None:
            if not self.store_raw_cat_violation:
                raise ValueError(
                    "recompute_c_max requires AsymmetricTorchNStepBuffer(..., store_raw_cat_violation=True)"
                )
            batch = recompute_stationary_cat_batch(
                batch,
                c_max=recompute_c_max,
                gamma=self.gamma,
                violation_penalty=recompute_violation_penalty,
                use_sqrt=recompute_use_sqrt,
            )
        return batch


def compute_stationary_cat_delta(
    raw_violation: torch.Tensor,
    c_max: float | torch.Tensor,
    p_max: float | torch.Tensor = 1.0,
    *,
    use_sqrt: bool = True,
    floor: float = 1e-6,
) -> torch.Tensor:
    """Stationary CaT soft-termination probability delta in [0, p_max] under a fixed/frozen c_max.

    Formula: Chane-Sane et al. (IROS 2024 Eq. 6) + SoloParkour (CoRL 2024 App. A.1) sqrt rescaling:
      v = sqrt(max(raw_violation, 0)) if use_sqrt else max(raw_violation, 0)
      delta = where(v > 0, p_max * clip(v / max(c_max, floor), 0, 1), 0)
    Note: `c_max` is in the same rescaled space as `v` (matching `cat.py`'s running_maxes).
    """
    v = raw_violation.float().clamp_min(0.0)
    if use_sqrt:
        v = v.sqrt()
    c_max_t = (
        c_max.to(device=v.device, dtype=torch.float32)
        if isinstance(c_max, torch.Tensor)
        else torch.tensor(float(c_max), device=v.device, dtype=torch.float32)
    ).clamp_min(float(floor))
    p_max_t = (
        p_max.to(device=v.device, dtype=torch.float32)
        if isinstance(p_max, torch.Tensor)
        else torch.tensor(float(p_max), device=v.device, dtype=torch.float32)
    ).clamp(0.0, 1.0)
    norm = (v / c_max_t).clamp(0.0, 1.0)
    return torch.where(v > 0.0, norm * p_max_t, torch.zeros_like(v))


def apply_cat_violation_penalty(
    reward: torch.Tensor,
    cat_prob: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply CaT soft-termination terminal penalty `-c * delta` strictly OUTSIDE CaT's `clip(..., min=0)`.

    With `reward` already attenuated by `(1 - delta)` and clipped >= 0, this yields:
      r_eff = r * (1 - delta) - c * delta
    so the 1-step Bellman target is:
      y = r * (1 - delta) - c * delta + gamma * (1 - delta) * (1 - z) * V'
    guaranteeing V^pi >= -c globally and dQ/ddelta <= -c * (1 - gamma) < 0 (win > stuck(0) > violate(-c)).
    """
    c = float(penalty)
    if c == 0.0:
        return reward
    if not (math.isfinite(c) and c >= 0.0):
        raise ValueError(f"cat_violation_penalty must be finite >= 0, got {penalty}")
    delta = cat_prob.to(device=reward.device, dtype=reward.dtype).clamp(0.0, 1.0)
    return reward - c * delta


def compute_cat_td_target_scalar(
    reward: torch.Tensor,
    cat_prob: torch.Tensor,
    terminated: torch.Tensor,
    next_v: torch.Tensor,
    gamma: float,
    violation_penalty: float = 0.0,
) -> torch.Tensor:
    """Exact 1-step CaT Bellman target: y = clip(r*(1-delta), 0) - c*delta + gamma*(1-delta)*(1-z)*V'."""
    delta = cat_prob.float().clamp(0.0, 1.0)
    surv = 1.0 - delta
    z = terminated.float().clamp(0.0, 1.0)
    r_att = torch.clamp(reward.float() * surv, min=0.0)
    r_eff = apply_cat_violation_penalty(r_att, delta, violation_penalty)
    return r_eff + float(gamma) * surv * (1.0 - z) * next_v.float()


@torch.no_grad()
def recompute_stationary_cat_batch(
    batch: Dict[str, torch.Tensor],
    *,
    c_max: float | torch.Tensor,
    gamma: float,
    violation_penalty: float = 0.0,
    use_sqrt: bool = True,
    floor: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """Recompute exact stationary n-step `reward` and `survival` from stored per-step raw violations.

    Guarantees Invariant I4: transitions collected under any historical drifting `c_max` evaluate to the
    exact same `(reward, survival)` as freshly collected transitions under the current fixed `c_max`.
    """
    step_base = batch["step_base_rewards"].float()
    step_raw = batch["step_raw_violations"].float()
    step_pmax = batch["step_cat_p_max"].float()
    step_dones = batch["step_cat_dones"].bool()
    n_step = int(step_base.shape[1])

    deltas = compute_stationary_cat_delta(step_raw, c_max=c_max, p_max=step_pmax, use_sqrt=use_sqrt, floor=floor)
    survs = 1.0 - deltas
    r_steps = apply_cat_violation_penalty(torch.clamp(step_base * survs, min=0.0), deltas, violation_penalty)

    n_rew = r_steps[:, n_step - 1].clone()
    n_surv = survs[:, n_step - 1].clone()
    g = float(gamma)
    for idx in reversed(range(n_step - 1)):
        dm = step_dones[:, idx]
        sv = survs[:, idx]
        n_rew = torch.where(dm, r_steps[:, idx], r_steps[:, idx] + (g * sv) * n_rew)
        n_surv = torch.where(dm, sv, sv * n_surv)

    out = dict(batch)
    out["reward"] = n_rew
    out["survival"] = n_surv
    return out


@torch.no_grad()
def sample_mixed_replay_batch(
    online_buf: AsymmetricTorchNStepBuffer,
    offline_buf: Optional[AsymmetricTorchNStepBuffer],
    batch_size: int,
    *,
    offline_frac: float = 0.0,
    pos_frac: float = 0.0,
    reservoir_frac: float = 0.0,
    contact_frac: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """RLPD (Ball et al., ICML 2023) symmetric offline+online batch sampling.

    When `offline_buf` is None, empty, or `offline_frac <= 0`, delegates directly to `online_buf.sample(...)`
    with zero overhead or behavioral change.
    """
    frac = float(offline_frac)
    if offline_buf is None or frac <= 0.0 or len(offline_buf) <= 0:
        return online_buf.sample(
            batch_size, pos_frac=pos_frac, reservoir_frac=reservoir_frac, contact_frac=contact_frac
        )
    if not (math.isfinite(frac) and 0.0 <= frac <= 1.0):
        raise ValueError(f"offline_frac must be finite in [0, 1], got {offline_frac}")
    bs = int(batch_size)
    n_off = min(bs, max(1, int(round(bs * frac))))
    n_on = bs - n_off
    if n_on == 0:
        return offline_buf.sample(n_off, pos_frac=0.0, reservoir_frac=0.0)
    b_on = online_buf.sample(
        n_on, pos_frac=pos_frac, reservoir_frac=reservoir_frac, contact_frac=contact_frac
    )
    b_off = offline_buf.sample(n_off, pos_frac=0.0, reservoir_frac=0.0)
    return {k: torch.cat([b_on[k], b_off[k]], dim=0) for k in b_on}


# ---------------------------------------------------------------------------
# FlashSAC Agent (Holiday-Robot/FlashSAC @ 87edc90 + FlashRFCL CoRL 2026)
# ---------------------------------------------------------------------------

@dataclass
class FlashSACConfig:
    # FlashSAC (Holiday-Robot/FlashSAC @ 87edc90 flashSAC.yaml) + FlashRFCL (CoRL 2026 Table 1)
    actor_num_blocks: int = 2
    actor_hidden_dim: int = 128
    actor_log_std_max: float = -0.5          # Cap pre-tanh std<=0.606 to prevent 21-DOF contact-rich bang-bang drift
    actor_update_period: int = 2
    actor_noise_zeta_mu: float = 2.0
    actor_noise_zeta_max: int = 16
    critic_num_blocks: int = 2
    critic_hidden_dim: int = 256
    critic_num_bins: int = 101
    normalize_reward: bool = True
    normalized_g_max: float = 5.0
    critic_min_v: float = -5.0
    critic_max_v: float = 5.0
    critic_target_update_tau: float = 0.05
    temp_initial_value: float = 0.001        # FlashRFCL CoRL 2026 Table 1
    temp_target_sigma: float = 0.15          # FlashSAC flashSAC.yaml
    learning_rate_init: float = 3e-4
    learning_rate_peak: float = 3e-4
    learning_rate_end: float = 1.5e-4
    learning_rate_warmup_steps: int = 100
    learning_rate_decay_steps: int = 200_000
    gamma: float = 0.995                     # Extended from 0.99 for 30 Hz up-to-3300-step tasks
    n_step: int = 3                          # 3-step TD (0.1s at 30 Hz) for faster sparse backup
    batch_size: int = 2048                   # FlashSAC flashSAC.yaml
    sync_mode: str = "fedavg"                # "fedavg" (end-of-iter param avg) or "grad" (per-step coalesced grad all_reduce)
    use_amp: bool = True
    grad_clip_norm: float = 10.0
    compile_mode: str = ""                   # "", "off", or "default" (CUDA only; "reduce-overhead" disabled due to cudaErrorStreamCaptureInvalidated)
    demo_bc_weight: float = 0.0              # Nair et al. (ICRA 2018) Q-filtered BC weight on is_demo_act steps (0=off)
    demo_bc_q_filter: bool = True            # True: Nair 2018 critic Q-filter; False: constant-weight prefix BC (Table I Panel C control)
    actor_act_l2: float = 0.0                # Generic minimum-effort mean(tanh(mean(s))^2) penalty in Actor loss (0=off)
    actor_smooth_l2: float = 0.0             # CAPS (Mysore et al. ICRA 2021) temporal smoothness mean((mu(s_t)-mu(s_{t+n}))^2 * (1-done)) (0=off)
    base_nondom_l2: float = 0.0              # Suppress board-ignored non-dominant base axis min(|mu_x|, |mu_y|)^2 when dominant-axis is on (0=off)
    base_vy_l2: float = 0.0                  # Mild lateral-velocity preference penalty mean(mu_vy^2) on deterministic mean_act[:, _base_iy] (0=off)
    base_xy_indices: Tuple[int, int] = (-1, -1)  # Action indices (vx, vy) resolved dynamically from res.n when mobile base is active
    actor_arm_l1: float = 0.0                # Idle-arm drift hypothesis (style_design.md s3): mean over arm dims of |tanh(mean(s))| (0=off)
    actor_arm_group_l2: float = 0.0          # Arm-wise smooth Group Lasso (Yuan & Lin 2006): mean_g (sqrt(mean_j(mu_{g,j}^2) + eps^2) - eps) (0=off)
    arm_dims: int = 0                        # The arm joints' action dims 0 .. arm_dims-1 (len(res.arms); grippers, base, head excluded)
    arm_groups: Tuple[Tuple[int, ...], ...] = ()  # Kinematic-tree arm action index groups within 0 .. arm_dims-1 (zero name hard-coding)
    adaptive_kl_target: float = 0.0          # rsl_rl 5.5.1 adaptive-KL actor LR target (0=off, uses cosine decay)
    adaptive_kl_lr_min: float = 1e-5         # Min actor LR under adaptive-KL schedule
    adaptive_kl_lr_max: float = 1e-3         # Max actor LR under adaptive-KL schedule
    actor_ema_tau: float = 0.0               # Polyak EMA rate for eval/export actor (0=off)
    # Opt-in P0 mathematical self-consistency flags (all default OFF so locked CodeScaff recipes are unchanged):
    decouple_critic_entropy: bool = False    # Yu, Zhang & Xu 2022: remove -alpha*log_pi from critic TD target (actor/alpha unchanged)
    cat_violation_penalty: float = 0.0       # Claude 1A: terminal penalty -c*delta outside CaT clip (y=r(1-d)-c*d+gamma(1-d)(1-z)V')
    cat_penalty_scope: str = "hard"          # "hard": illegal-contact & hard-requirement CaT columns only (excludes soft barriers); "all": aggregated cat_prob
    stationary_cat_cmax: float = 0.0         # Fixed stationary CaT c_max (>0 recomputes delta at sample time; 0=off)
    student_history_k: int = 0               # Explicit student history length K_student (0=memoryless single-frame default)
    actor_bn_eval: bool = False              # Freeze actor UnitBatchNorm stats during actor loss (prevents cross-stage BN drift)
    anchor_kl_weight: float = 0.0            # Pre-tanh eval-mode KL(pi_anchor || pi_cur) retention anchor weight (0=off)
    # Actor/temperature schedulers step once per actor_update_period updates; True gives them the horizon
    # max(1, learning_rate_decay_steps // actor_update_period) so they reach learning_rate_end with the critic. False
    # keeps the legacy shared horizon (they stopped half way down the cosine, ~0.75 * peak) for checkpoints trained so.
    actor_lr_period_horizon: bool = False
    log_temp_min: Optional[float] = None     # Floor on log(alpha) after each temperature step (None=off)
    mixed_noise_min: Optional[float] = None  # FastTD3 mixed noise: per-episode world scale c ~ U[min, 1] on std*eps (None=off)


def _build_truncated_zeta_cdf(mu: float, max_n: int, device: torch.device) -> torch.Tensor:
    ns = torch.arange(1, max_n + 1, dtype=torch.float32, device=device)
    pmf = ns ** (-mu)
    pmf = pmf / pmf.sum()
    return torch.cumsum(pmf, dim=0)


def _select_min_q_log_probs(next_qs: torch.Tensor, next_q_log_probs: torch.Tensor) -> torch.Tensor:
    num_bins = next_q_log_probs.shape[-1]
    min_indices = next_qs.argmin(dim=0)
    return torch.gather(
        next_q_log_probs,
        dim=0,
        index=min_indices[None, :, None].expand(1, -1, num_bins),
    )[0]


def _compute_categorical_td_target(
    target_log_probs: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    actor_entropy: torch.Tensor,
    gamma_n: float | torch.Tensor,
    num_bins: int,
    min_v: float,
    max_v: float,
    bin_values: Optional[torch.Tensor] = None,
    decouple_critic_entropy: bool = False,
) -> torch.Tensor:
    """Ported from Holiday-Robot/FlashSAC @ 87edc90 flash_rl/agents/flashSAC/update.py.

    When `decouple_critic_entropy=True` (Yu, Zhang & Xu 2022), omits `- actor_entropy` from the
    critic Bellman target so Q* has exact 0 fixed point on zero-reward tasks without negative
    differential-entropy suicide bias or n-step entropy inconsistency.
    """
    batch_size = reward.shape[0]
    reward = reward.reshape(-1, 1)
    done = done.reshape(-1, 1)
    if isinstance(gamma_n, torch.Tensor):
        gamma_n = gamma_n.reshape(-1, 1).to(device=target_log_probs.device, dtype=target_log_probs.dtype)

    bin_width = (max_v - min_v) / (num_bins - 1)
    if bin_values is None:
        bin_values = torch.linspace(
            min_v, max_v, num_bins, device=target_log_probs.device, dtype=target_log_probs.dtype
        ).view(1, -1)
    else:
        bin_values = bin_values.to(device=target_log_probs.device, dtype=target_log_probs.dtype)

    if decouple_critic_entropy:
        target_bin_values = reward + gamma_n * bin_values * (1.0 - done)
    else:
        actor_entropy = actor_entropy.reshape(-1, 1)
        target_bin_values = reward + gamma_n * (bin_values - actor_entropy) * (1.0 - done)
    target_bin_values = torch.clamp(target_bin_values, min_v, max_v)

    b = (target_bin_values - min_v) / bin_width
    lower = torch.floor(b).long()
    upper = torch.clamp(lower + 1, 0, num_bins - 1)
    frac = b - lower.float()

    target_probs_exp = target_log_probs.exp()
    target_probs = torch.zeros(batch_size, num_bins, dtype=target_probs_exp.dtype, device=target_probs_exp.device)
    target_probs.scatter_add_(1, lower, target_probs_exp * (1.0 - frac))
    target_probs.scatter_add_(1, upper, target_probs_exp * frac)
    return target_probs


def critic_layout_chain(tag: str) -> list:
    """The critic suffixes a layout tag names, in their fixed order (env_wrapper.critic_obs_layout_tag): critic_obs's
    value when set, flash_state when on, each style part (gaze, reversal), then face when on."""
    parts = dict(kv.split("=", 1) for kv in tag.split("|") if "=" in kv)
    chain = [f"critic_obs:{parts['critic_obs']}"] if parts.get("critic_obs") else []
    if parts.get("flash_state", "0") == "1":
        chain.append("flash_state")
    chain += [f"style:{x}" for x in parts.get("style", "").split(",") if x]
    if parts.get("face", "0") == "1":
        chain.append("face")
    return chain


_ARM_GROUP_L2_EPS: float = 1e-4


class FlashSACAgent(nn.Module):
    """Asymmetric FlashSAC agent with per-world Zeta noise repeat & multi-GPU DDP sync."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        num_worlds: int,
        cfg: FlashSACConfig,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.num_worlds = int(num_worlds)
        if not (math.isfinite(float(cfg.actor_act_l2)) and float(cfg.actor_act_l2) >= 0.0):
            raise ValueError(f"actor_act_l2 must be finite >= 0, got {cfg.actor_act_l2}")
        if not (math.isfinite(float(cfg.cat_violation_penalty)) and float(cfg.cat_violation_penalty) >= 0.0):
            raise ValueError(f"cat_violation_penalty must be finite >= 0, got {cfg.cat_violation_penalty}")
        if str(cfg.cat_penalty_scope) not in ("hard", "all"):
            raise ValueError(f"cat_penalty_scope must be 'hard' or 'all', got {cfg.cat_penalty_scope!r}")
        if not (math.isfinite(float(cfg.stationary_cat_cmax)) and float(cfg.stationary_cat_cmax) >= 0.0):
            raise ValueError(f"stationary_cat_cmax must be finite >= 0, got {cfg.stationary_cat_cmax}")
        if int(cfg.student_history_k) < 0:
            raise ValueError(f"student_history_k must be >= 0, got {cfg.student_history_k}")
        if not (math.isfinite(float(cfg.anchor_kl_weight)) and float(cfg.anchor_kl_weight) >= 0.0):
            raise ValueError(f"anchor_kl_weight must be finite >= 0, got {cfg.anchor_kl_weight}")
        if not (math.isfinite(float(cfg.actor_smooth_l2)) and float(cfg.actor_smooth_l2) >= 0.0):
            raise ValueError(f"actor_smooth_l2 must be finite >= 0, got {cfg.actor_smooth_l2}")
        if not (math.isfinite(float(cfg.base_nondom_l2)) and float(cfg.base_nondom_l2) >= 0.0):
            raise ValueError(f"base_nondom_l2 must be finite >= 0, got {cfg.base_nondom_l2}")
        if not (math.isfinite(float(cfg.base_vy_l2)) and float(cfg.base_vy_l2) >= 0.0):
            raise ValueError(f"base_vy_l2 must be finite >= 0, got {cfg.base_vy_l2}")
        if not (math.isfinite(float(cfg.actor_arm_l1)) and float(cfg.actor_arm_l1) >= 0.0):
            raise ValueError(f"actor_arm_l1 must be finite >= 0, got {cfg.actor_arm_l1}")
        if not (math.isfinite(float(cfg.actor_arm_group_l2)) and float(cfg.actor_arm_group_l2) >= 0.0):
            raise ValueError(f"actor_arm_group_l2 must be finite >= 0, got {cfg.actor_arm_group_l2}")
        if not (0 <= int(cfg.arm_dims) <= self.action_dim):
            raise ValueError(f"arm_dims must be in [0, {self.action_dim}], got {cfg.arm_dims}")
        if float(cfg.actor_arm_l1) > 0.0 and int(cfg.arm_dims) == 0:
            raise ValueError("actor_arm_l1 > 0 needs arm_dims > 0")
        if float(cfg.actor_arm_group_l2) > 0.0 and int(cfg.arm_dims) == 0:
            raise ValueError("actor_arm_group_l2 > 0 needs arm_dims > 0")
        self._n_arm = int(cfg.arm_dims)
        raw_groups = tuple(tuple(int(i) for i in g) for g in cfg.arm_groups)
        if float(cfg.actor_arm_group_l2) > 0.0 and len(raw_groups) == 0:
            raise ValueError("actor_arm_group_l2 > 0 needs non-empty arm_groups")
        if len(raw_groups) > 0:
            seen_idx: set[int] = set()
            for gi, g in enumerate(raw_groups):
                if len(g) == 0:
                    raise ValueError(f"arm_groups[{gi}] is empty")
                for idx in g:
                    if not (0 <= idx < self._n_arm):
                        raise ValueError(
                            f"arm_groups[{gi}] contains out-of-range arm index {idx} (arm_dims={self._n_arm})"
                        )
                    if idx in seen_idx:
                        raise ValueError(f"arm_groups contains duplicate arm index {idx}")
                    seen_idx.add(idx)
            if len(seen_idx) != self._n_arm:
                missing = sorted(set(range(self._n_arm)) - seen_idx)
                raise ValueError(f"arm_groups must partition 0..{self._n_arm - 1}; missing {missing}")
        self._arm_groups: Tuple[Tuple[int, ...], ...] = raw_groups
        bxy = tuple(int(i) for i in cfg.base_xy_indices)
        if len(bxy) != 2:
            raise ValueError(f"base_xy_indices must have length 2, got {cfg.base_xy_indices}")
        self._base_xy_valid = (
            bxy[0] >= 0 and bxy[1] >= 0 and bxy[0] != bxy[1]
            and bxy[0] < self.action_dim and bxy[1] < self.action_dim
        )
        self._base_ix, self._base_iy = bxy
        self.cfg = cfg
        self.device = torch.device(device)
        if len(self._arm_groups) > 0:
            sizes = {len(g) for g in self._arm_groups}
            if len(sizes) == 1:
                self.register_buffer(
                    "_arm_group_idx",
                    torch.tensor(self._arm_groups, dtype=torch.long, device=self.device),
                    persistent=False,
                )
                self._arm_group_idx_list: Optional[Tuple[torch.Tensor, ...]] = None
            else:
                self._arm_group_idx = None
                self._arm_group_idx_list = tuple(
                    torch.tensor(g, dtype=torch.long, device=self.device) for g in self._arm_groups
                )
        else:
            self._arm_group_idx = None
            self._arm_group_idx_list = None

        # Target entropy formula from FlashSAC agent.py:355
        self.target_entropy = 0.5 * self.action_dim * math.log(
            2.0 * math.pi * math.e * (cfg.temp_target_sigma ** 2)
        )

        self.actor = FlashSACActor(
            num_blocks=cfg.actor_num_blocks,
            input_dim=self.actor_obs_dim,
            hidden_dim=cfg.actor_hidden_dim,
            action_dim=self.action_dim,
            log_std_max=cfg.actor_log_std_max,
        ).to(self.device)
        self.ema_actor: Optional[FlashSACActor] = None
        if float(cfg.actor_ema_tau) > 0.0:
            self.ema_actor = FlashSACActor(
                num_blocks=cfg.actor_num_blocks,
                input_dim=self.actor_obs_dim,
                hidden_dim=cfg.actor_hidden_dim,
                action_dim=self.action_dim,
                log_std_max=cfg.actor_log_std_max,
            ).to(self.device)
            self.ema_actor.load_state_dict(self.actor.state_dict())
            self.ema_actor.requires_grad_(False)
        self.anchor_actor: Optional[FlashSACActor] = None
        self._anchor_kl_scale = torch.zeros((), dtype=torch.float32, device=self.device)
        if float(cfg.anchor_kl_weight) > 0.0:
            self.anchor_actor = FlashSACActor(
                num_blocks=cfg.actor_num_blocks,
                input_dim=self.actor_obs_dim,
                hidden_dim=cfg.actor_hidden_dim,
                action_dim=self.action_dim,
                log_std_max=cfg.actor_log_std_max,
            ).to(self.device)
            self.anchor_actor.load_state_dict(self.actor.state_dict())
            self.anchor_actor.requires_grad_(False)
            self.anchor_actor.eval()
        self.critic = FlashSACDoubleCritic(
            num_blocks=cfg.critic_num_blocks,
            input_dim=self.critic_obs_dim + self.action_dim,
            hidden_dim=cfg.critic_hidden_dim,
            num_bins=cfg.critic_num_bins,
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
        ).to(self.device)
        self.target_critic = FlashSACDoubleCritic(
            num_blocks=cfg.critic_num_blocks,
            input_dim=self.critic_obs_dim + self.action_dim,
            hidden_dim=cfg.critic_hidden_dim,
            num_bins=cfg.critic_num_bins,
            min_v=cfg.critic_min_v,
            max_v=cfg.critic_max_v,
        ).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.temperature = FlashSACTemperature(cfg.temp_initial_value).to(self.device)

        self._actor_norm_mods = [m for m in self.actor.modules() if hasattr(m, "normalize_parameters")]
        self._ema_actor_norm_mods = (
            [m for m in self.ema_actor.modules() if hasattr(m, "normalize_parameters")]
            if self.ema_actor is not None
            else []
        )
        self._critic_norm_mods = [m for m in self.critic.modules() if hasattr(m, "normalize_parameters")]
        self._target_norm_mods = [m for m in self.target_critic.modules() if hasattr(m, "normalize_parameters")]
        self._normalize_actor()
        if self.ema_actor is not None:
            self.ema_actor.load_state_dict(self.actor.state_dict())
        self._normalize_critic()
        self._normalize_target_critic()

        self._actor_params = list(self.actor.parameters())
        self._ema_actor_params = list(self.ema_actor.parameters()) if self.ema_actor is not None else []
        self._actor_bn_buffers = [
            b for n, b in self.actor.named_buffers() if "running_mean" in n or "running_var" in n
        ]
        self._ema_actor_bn_buffers = (
            [b for n, b in self.ema_actor.named_buffers() if "running_mean" in n or "running_var" in n]
            if self.ema_actor is not None
            else []
        )
        self._critic_params = list(self.critic.parameters())
        self._target_critic_params = list(self.target_critic.parameters())
        self._bin_values = torch.linspace(
            cfg.critic_min_v, cfg.critic_max_v, cfg.critic_num_bins, dtype=torch.float32, device=self.device
        ).view(1, -1)
        self._gamma_scalar = torch.tensor(cfg.gamma, dtype=torch.float32, device=self.device)
        self._gamma_n_const = float(cfg.gamma ** cfg.n_step)
        self._ones_b_cache: Optional[torch.Tensor] = None
        self._zeros_b_cache: Optional[torch.Tensor] = None
        self._zero_scalar = torch.zeros((), dtype=torch.float32, device=self.device)

        lr_fn = warmup_cosine_decay_scheduler(
            init_value=cfg.learning_rate_init,
            peak_value=cfg.learning_rate_peak,
            end_value=cfg.learning_rate_end,
            warmup_steps=cfg.learning_rate_warmup_steps,
            decay_steps=cfg.learning_rate_decay_steps,
        )
        self._use_fused_opt = self.device.type == "cuda" and torch.cuda.is_available()
        if self._use_fused_opt:
            # 0-D CUDA tensor LR + capturable=True avoids torch.compile recompilation when LambdaLR decays LR.
            a_lr = torch.tensor(cfg.learning_rate_peak, dtype=torch.float32, device=self.device)
            c_lr = torch.tensor(cfg.learning_rate_peak, dtype=torch.float32, device=self.device)
            t_lr = torch.tensor(cfg.learning_rate_peak, dtype=torch.float32, device=self.device)
            self.actor_opt = torch.optim.Adam(self._actor_params, lr=a_lr, fused=True, capturable=True)
            self.critic_opt = torch.optim.Adam(self._critic_params, lr=c_lr, fused=True, capturable=True)
            self.temp_opt = torch.optim.Adam(self.temperature.parameters(), lr=t_lr, fused=True, capturable=True)
        else:
            self.actor_opt = torch.optim.Adam(self._actor_params, lr=cfg.learning_rate_peak, fused=False)
            self.critic_opt = torch.optim.Adam(self._critic_params, lr=cfg.learning_rate_peak, fused=False)
            self.temp_opt = torch.optim.Adam(self.temperature.parameters(), lr=cfg.learning_rate_peak, fused=False)
        self._lr_fn = lr_fn
        period_fn = lr_fn
        if cfg.actor_lr_period_horizon:
            period_fn = warmup_cosine_decay_scheduler(
                init_value=cfg.learning_rate_init,
                peak_value=cfg.learning_rate_peak,
                end_value=cfg.learning_rate_end,
                warmup_steps=cfg.learning_rate_warmup_steps,
                decay_steps=self._sched_horizon("actor"),
            )
        self._lr_fns = {"critic": lr_fn, "actor": period_fn, "temp": period_fn}
        # name -> (scheduler step, LR factor there, scheduler step at the horizon): set only by load_checkpoint when --resume changes the decay
        # horizon (see _lr_factor); empty on a fresh run and on a same-horizon resume, which keep lr_fn unchanged.
        self._lr_anchors: Dict[str, Tuple[int, float, int]] = {}
        self.actor_sched = torch.optim.lr_scheduler.LambdaLR(
            self.actor_opt, lr_lambda=lambda s: self._lr_factor("actor", s)
        )
        self.critic_sched = torch.optim.lr_scheduler.LambdaLR(
            self.critic_opt, lr_lambda=lambda s: self._lr_factor("critic", s)
        )
        self.temp_sched = torch.optim.lr_scheduler.LambdaLR(
            self.temp_opt, lr_lambda=lambda s: self._lr_factor("temp", s)
        )

        self.reward_normalizer = (
            RewardNormalizer(gamma=cfg.gamma, g_max=cfg.normalized_g_max, device=self.device)
            if cfg.normalize_reward
            else None
        )

        # Per-world Zeta noise repeat state (actor_noise_zeta_max=1: a fresh i.i.d. draw every step)
        if int(cfg.actor_noise_zeta_max) < 1:
            raise ValueError(f"actor_noise_zeta_max must be >= 1, got {cfg.actor_noise_zeta_max}")
        if cfg.log_temp_min is not None and not math.isfinite(float(cfg.log_temp_min)):
            raise ValueError(f"log_temp_min must be finite or None, got {cfg.log_temp_min}")
        if cfg.mixed_noise_min is not None and not (0.0 <= float(cfg.mixed_noise_min) <= 1.0):
            raise ValueError(f"mixed_noise_min must be in [0, 1] or None, got {cfg.mixed_noise_min}")
        self._zeta_cdf = _build_truncated_zeta_cdf(cfg.actor_noise_zeta_mu, cfg.actor_noise_zeta_max, self.device)
        self._cur_count = torch.zeros((self.num_worlds, 1), dtype=torch.int32, device=self.device)
        self._cur_n = torch.ones((self.num_worlds, 1), dtype=torch.int32, device=self.device)
        self._cached_noise = torch.randn((self.num_worlds, self.action_dim), device=self.device)
        self._noise_scale: Optional[torch.Tensor] = (
            self._draw_noise_scale(self.num_worlds) if cfg.mixed_noise_min is not None else None
        )

        self.update_step = 0
        self._amp_enabled = bool(cfg.use_amp and self.device.type == "cuda" and torch.cuda.is_available())
        self._amp_dtype = torch.bfloat16 if (self._amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

        # Optional torch.compile on hot update kernels (CUDA only; never wraps nn.Module so state_dict keys stay exact)
        cmode = (cfg.compile_mode or "").strip().lower()
        if cmode == "reduce-overhead":
            raise ValueError(
                "PROVEN-BROKEN: compile_mode='reduce-overhead' is disabled because Inductor CUDAGraphs capture "
                "crashes with cudaErrorStreamCaptureInvalidated on RTX 5090 / PRO 6000; use compile_mode='default' or 'off'."
            )
        self._compile_mode = cmode if (cmode == "default" and self.device.type == "cuda" and torch.cuda.is_available()) else ""
        self._compiled_actor_full = None
        self._compiled_critic_full = None
        self._compiled_actor_fb = None
        self._compiled_critic_fb = None
        self._compiled_actor_post = None
        self._compiled_critic_post = None
        if self._compile_mode:
            self._init_compiled_steps(self._compile_mode)

    def _init_compiled_steps(self, mode: str) -> None:
        # Use standalone compiled callables so self.actor / self.critic state_dict() keys remain 100% unmodified.
        if self.cfg.sync_mode == "grad":
            # Keep _all_reduce_grads outside torch.compile so NCCL collectives never clash with Inductor/CUDAGraphs.
            fb_mode = "default"
            self._compiled_actor_fb = torch.compile(self._actor_forward_backward, mode=fb_mode)
            self._compiled_critic_fb = torch.compile(self._critic_forward_backward, mode=fb_mode)
            self._compiled_actor_post = torch.compile(
                self._actor_post_step,
                options={"triton.cudagraphs": False},
            )
            self._compiled_critic_post = torch.compile(
                self._critic_post_step,
                options={"triton.cudagraphs": False},
            )
        else:
            self._compiled_actor_full = torch.compile(self._actor_step_full, mode=mode)
            self._compiled_critic_full = torch.compile(self._critic_step_full, mode=mode)

    @torch.no_grad()
    def _actor_post_step(self) -> None:
        self._normalize_actor()
        self._update_ema_actor()

    @torch.no_grad()
    def _critic_post_step(self) -> None:
        self._normalize_critic()
        torch._foreach_lerp_(self._target_critic_params, self._critic_params, self.cfg.critic_target_update_tau)

    @torch.no_grad()
    def set_obs_fixed_stats(
        self,
        actor_fixed: Optional[Tuple[Sequence[int], Sequence[float], Sequence[float]]] = None,
        critic_fixed: Optional[Tuple[Sequence[int], Sequence[float], Sequence[float]]] = None,
    ) -> None:
        """Pin selected input observation columns in actor/ema_actor and critic/target_critic embedder BN
        to fixed physical (mean, std) in both train and eval modes (prevents Stage-1->Stage-2 zero-var BN shock)."""
        if actor_fixed is not None:
            idx, means, stds = actor_fixed
            self.actor.embedder.norm.set_fixed_stats(idx, means, stds)
            if self.ema_actor is not None:
                self.ema_actor.embedder.norm.set_fixed_stats(idx, means, stds)
        if critic_fixed is not None:
            idx, means, stds = critic_fixed
            self.critic.embedder.norm.set_fixed_stats(idx, means, stds)
            self.target_critic.embedder.norm.set_fixed_stats(idx, means, stds)

    @torch.no_grad()
    def clear_obs_fixed_stats(self) -> None:
        """Disable fixed physical normalization on actor/ema_actor and critic/target_critic embedder BN
        (ensures --no-fixed-dr-norm cleanly overrides checkpoints saved with fixed_* buffers)."""
        self.actor.embedder.norm.set_fixed_stats([], [], [])
        if self.ema_actor is not None:
            self.ema_actor.embedder.norm.set_fixed_stats([], [], [])
        self.critic.embedder.norm.set_fixed_stats([], [], [])
        self.target_critic.embedder.norm.set_fixed_stats([], [], [])

    def has_obs_fixed_stats(self) -> bool:
        """Return True if actor or critic embedder BN already has pinned fixed physical normalization stats."""
        return bool(
            self.actor.embedder.norm._has_fixed
            or self.critic.embedder.norm._has_fixed
            or (self.ema_actor is not None and self.ema_actor.embedder.norm._has_fixed)
            or self.target_critic.embedder.norm._has_fixed
        )

    @torch.no_grad()
    def _normalize_actor(self) -> None:
        for m in self._actor_norm_mods:
            m.normalize_parameters()

    @torch.no_grad()
    def _update_ema_actor(self) -> None:
        if self.ema_actor is None or self.cfg.actor_ema_tau <= 0.0:
            return
        tau = float(self.cfg.actor_ema_tau)
        torch._foreach_lerp_(self._ema_actor_params, self._actor_params, tau)
        if self._ema_actor_bn_buffers:
            torch._foreach_lerp_(self._ema_actor_bn_buffers, self._actor_bn_buffers, tau)
        for m in self._ema_actor_norm_mods:
            m.normalize_parameters()

    @torch.no_grad()
    def policy_moments(self, actor_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return detached fp32 (mean, std) of online actor in eval BN mode (for adaptive-KL measurement)."""
        obs = actor_obs.to(self.device, dtype=torch.float32)
        mean, std = self.actor.get_mean_and_std(obs, training=False)
        return mean.detach().float(), std.detach().float()

    def _lr_factor(self, name: str, step: int) -> float:
        """LambdaLR factor (LR / peak) of scheduler `name` at its own step count.

        Without an anchor this is the ported warmup-cosine schedule, unchanged. With an anchor (s0, f0, s_end), set
        when a --resume changed learning_rate_decay_steps (e.g. --total-iters 20000 -> 24000), the cosine restarts
        from the LR the checkpoint had at s0 and reaches the end value at s_end, the step this scheduler has at the
        new horizon: evaluating the old step count on the new, longer cosine instead put the LR back up the curve
        (critic 1.50e-4 -> 1.80e-4), and the Q-function collapsed. The factor never exceeds f0."""
        cfg = self.cfg
        anchor = self._lr_anchors.get(name)
        if anchor is None:
            return self._lr_fns[name](step) / cfg.learning_rate_peak
        s0, f0, s_end = anchor
        f_end = min(cfg.learning_rate_end / cfg.learning_rate_peak, f0)
        if step <= s0:
            return f0
        if step >= s_end:
            return f_end
        progress = (step - s0) / (s_end - s0)
        return min(f0, f_end + (f0 - f_end) * 0.5 * (1.0 + math.cos(math.pi * progress)))

    def _sched_horizon(self, name: str) -> int:
        """Decay horizon of scheduler `name` in its own steps (the critic steps every update)."""
        cfg = self.cfg
        if name == "critic" or not cfg.actor_lr_period_horizon:
            return int(cfg.learning_rate_decay_steps)
        return max(1, int(cfg.learning_rate_decay_steps) // max(1, int(cfg.actor_update_period)))

    def _anchor_lr_schedules(self, ckpt: Dict[str, Any], critic_warmup_updates: int = 0) -> None:
        """After the schedulers are loaded: keep the checkpoint's anchors on an unchanged decay horizon (so a crash
        resume of an extended run continues its curve), and re-anchor every scheduler at its resumed step and LR when
        the horizon changed. LR factors are relative to the peak, so an explicit --lr rescale leaves them valid.

        learning_rate_decay_steps counts updates, which is the critic scheduler's step; the actor and temperature
        schedulers step only on updates with update_step % actor_update_period == 0 (update()), so their end step is
        their resumed step plus the number of such updates among the remaining ones, not counting the first
        `critic_warmup_updates`, which the trainer runs with update_actor=False (--critic-warmup-iters)."""
        cfg = self.cfg
        saved_decay = int(ckpt.get("cfg", {}).get("learning_rate_decay_steps", cfg.learning_rate_decay_steps))
        warmup = max(int(cfg.learning_rate_warmup_steps), 0)
        d_steps = max(int(cfg.learning_rate_decay_steps), warmup + 1)
        if saved_decay == int(cfg.learning_rate_decay_steps):
            # A two-field (step, factor) entry ends at the horizon itself.
            self._lr_anchors = {
                k: (int(a[0]), float(a[1]), int(a[2]) if len(a) > 2 else max(self._sched_horizon(k), warmup + 1))
                for k, a in (ckpt.get("lr_anchors") or {}).items()
            }
            return
        self._lr_anchors = {}
        remaining = max(d_steps - int(self.critic_sched.last_epoch), 0)
        period, u_end = int(cfg.actor_update_period), int(self.update_step) + remaining
        u_actor = min(u_end, int(self.update_step) + max(0, int(critic_warmup_updates)))
        delayed = -(-u_end // period) + (u_actor // -period)            # ceil(u_end/p) - ceil(u_actor/p)
        for name, sch, steps in (
            ("actor", self.actor_sched, delayed),
            ("critic", self.critic_sched, remaining),
            ("temp", self.temp_sched, delayed),
        ):
            if name == "actor" and cfg.adaptive_kl_target > 0.0:
                continue                      # the KL rule owns the actor LR; its scheduler is never stepped
            s0 = int(sch.last_epoch)
            if s0 < warmup:
                continue                      # still in warmup, which does not depend on the horizon
            self._lr_anchors[name] = (s0, float(sch._last_lr[0]) / float(sch.base_lrs[0]), s0 + steps)

    @torch.no_grad()
    def adapt_actor_lr_by_kl(
        self,
        probe_obs: torch.Tensor,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
    ) -> Tuple[float, float]:
        """Adapt actor LR using rsl_rl 5.5.1 KL(pi_old || pi_new) schedule (synced across DDP ranks).

        Returns (kl_mean, current_actor_lr). Preserves 0-D CUDA tensor LR in-place so torch.compile never recompiles.
        """
        new_mean, new_std = self.policy_moments(probe_obs)
        old_m = old_mean.to(device=self.device, dtype=torch.float32)
        old_s = old_std.to(device=self.device, dtype=torch.float32)
        # Measure KL in post-tanh action space with a 0.05 std floor (NormalTanhPolicy allows log_std_min=-10 ->
        # std=4.5e-5 on idle DoFs; raw pre-tanh KL would explode on 1e-4 updates or saturated tanh tails).
        old_a = torch.tanh(old_m)
        new_a = torch.tanh(new_mean)
        old_sa = (old_s * (1.0 - old_a.pow(2))).clamp_min(0.05)
        new_sa = (new_std * (1.0 - new_a.pow(2))).clamp_min(0.05)
        kl_t = (
            torch.log(new_sa / old_sa)
            + (old_sa.pow(2) + (old_a - new_a).pow(2)) / (2.0 * new_sa.pow(2))
            - 0.5
        ).sum(dim=-1).mean()
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(kl_t, op=dist.ReduceOp.SUM)
            kl_t.div_(float(dist.get_world_size()))
        kl_val = float(kl_t.item())
        lr_obj = self.actor_opt.param_groups[0]["lr"]
        cur_lr = float(lr_obj.item()) if isinstance(lr_obj, torch.Tensor) else float(lr_obj)
        target = float(self.cfg.adaptive_kl_target)
        if target > 0.0 and math.isfinite(kl_val):
            if kl_val > target * 2.0:
                new_lr = max(float(self.cfg.adaptive_kl_lr_min), cur_lr / 1.5)
            elif 0.0 < kl_val < target * 0.5:
                new_lr = min(float(self.cfg.adaptive_kl_lr_max), cur_lr * 1.5)
            else:
                new_lr = cur_lr
            if new_lr != cur_lr:
                for pg in self.actor_opt.param_groups:
                    if isinstance(pg["lr"], torch.Tensor):
                        pg["lr"].fill_(new_lr)
                    else:
                        pg["lr"] = new_lr
                cur_lr = new_lr
        return kl_val, cur_lr

    @torch.no_grad()
    def _clamp_log_temp(self) -> None:
        if self.cfg.log_temp_min is not None:
            self.temperature.log_temp.clamp_(min=float(self.cfg.log_temp_min))

    @torch.no_grad()
    def _normalize_critic(self) -> None:
        for m in self._critic_norm_mods:
            m.normalize_parameters()

    @torch.no_grad()
    def _normalize_target_critic(self) -> None:
        for m in self._target_norm_mods:
            m.normalize_parameters()

    def _draw_noise_scale(self, n: int) -> torch.Tensor:
        """Mixed noise (FastTD3-style per the U-Recipe v1 design; own code): one scale c ~ U[mixed_noise_min, 1] per
        world episode, multiplying SAC's learned std (TD3's fixed std range has no SAC counterpart)."""
        lo = float(self.cfg.mixed_noise_min)
        return lo + (1.0 - lo) * torch.rand((n, 1), device=self.device)

    @torch.no_grad()
    def reset_noise(self, done_mask: Optional[torch.Tensor] = None, episode_mask: Optional[torch.Tensor] = None) -> None:
        """Restart the Zeta noise of `done_mask` worlds (all if None). Mixed-noise scales are redrawn only for worlds
        starting a new episode, `episode_mask` (default: `done_mask`), so a demo-guide handoff keeps its episode's c."""
        if done_mask is None:
            self._cur_count.zero_()
        else:
            self._cur_count.masked_fill_(done_mask.bool().unsqueeze(-1), 0)
        if self._noise_scale is None:
            return
        ep = done_mask if episode_mask is None else episode_mask
        if ep is None:
            self._noise_scale = self._draw_noise_scale(len(self._noise_scale))
        elif len(ep) != len(self._noise_scale):
            self._noise_scale = self._draw_noise_scale(len(ep))
        else:
            fresh = self._draw_noise_scale(len(ep))
            self._noise_scale = torch.where(ep.to(self.device).bool().unsqueeze(-1), fresh, self._noise_scale)

    @torch.no_grad()
    def act(
        self,
        actor_obs: torch.Tensor,
        deterministic: bool = False,
        use_ema: bool = False,
    ) -> torch.Tensor:
        """Select actions using ONLY student-observable actor_obs (eval uses BN running stats)."""
        obs = actor_obs.to(self.device, dtype=torch.float32)
        net = self.ema_actor if (use_ema and self.ema_actor is not None) else self.actor
        mean, std = net.get_mean_and_std(obs, training=False)
        if deterministic:
            return torch.tanh(mean)

        w = obs.shape[0]
        if w != self._cur_count.shape[0]:
            self._cur_count = torch.zeros((w, 1), dtype=torch.int32, device=self.device)
            self._cur_n = torch.ones((w, 1), dtype=torch.int32, device=self.device)
            self._cached_noise = torch.randn((w, self.action_dim), device=self.device)
        if self._noise_scale is not None and len(self._noise_scale) != w:
            self._noise_scale = self._draw_noise_scale(w)

        # Branchless GPU Zeta noise refresh (zero bool(reinit.any()) host sync per rollout step)
        reinit = (self._cur_count == 0) | (self._cur_count >= self._cur_n)
        new_noise = torch.randn_like(mean)
        u = torch.rand((w, 1), device=self.device)
        new_n = (torch.argmax((u < self._zeta_cdf[None, :]).to(torch.int32), dim=-1, keepdim=True) + 1).to(torch.int32)
        self._cached_noise = torch.where(reinit, new_noise, self._cached_noise)
        self._cur_n = torch.where(reinit, new_n, self._cur_n)
        self._cur_count = torch.where(reinit, torch.zeros_like(self._cur_count), self._cur_count)

        noise = self._cached_noise if self._noise_scale is None else self._noise_scale * self._cached_noise
        actions = torch.tanh(mean + std * noise)
        self._cur_count = self._cur_count + 1
        return actions

    @torch.no_grad()
    def _all_reduce_grads(self, modules: Tuple[nn.Module, ...]) -> None:
        """Coalesce all parameter gradients of `modules` into a single all_reduce average before optimizer.step().

        Uses SUM + div_(world_size) rather than ReduceOp.AVG so both CUDA nccl and CPU gloo backends match bit-for-bit.
        """
        if self.cfg.sync_mode != "grad":
            return
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        params = [p for m in modules for p in m.parameters() if p.requires_grad]
        if not params:
            return
        grads = [
            (p.grad.detach().float() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32))
            for p in params
        ]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(dist.get_world_size()))
        synced = torch._utils._unflatten_dense_tensors(flat, grads)
        for p, g in zip(params, synced):
            if p.grad is None:
                p.grad = g.to(dtype=p.dtype)
            else:
                p.grad.copy_(g.to(dtype=p.grad.dtype))

    def _actor_forward_backward(
        self,
        a_obs: torch.Tensor,
        a_next_obs: torch.Tensor,
        obs: torch.Tensor,
        batch_action: Optional[torch.Tensor] = None,
        is_demo_act: Optional[torch.Tensor] = None,
        terminated: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._amp_enabled):
            actor_obs_all = torch.cat([a_obs, a_next_obs], dim=0)
            actor_train_bn = not bool(self.cfg.actor_bn_eval)
            actions_all, a_info = self.actor(actor_obs_all, training=actor_train_bn)
            actions = actions_all.chunk(2, dim=0)[0]
            log_probs = a_info["log_prob"].chunk(2, dim=0)[0]

            qs, _ = self.critic(obs, actions, training=False)
            q_min = torch.minimum(qs[0], qs[1])

            temp_val = self.temperature().detach()
            actor_loss = (log_probs * temp_val - q_min).mean()
            entropy = -log_probs.mean()

            # Opt-in eval-mode pre-tanh KL(pi_anchor^eval || pi_cur^eval) retention anchor (zero when scale==0)
            if self.anchor_actor is not None and float(self.cfg.anchor_kl_weight) > 0.0:
                with torch.no_grad():
                    ref_m, ref_s = self.anchor_actor.get_mean_and_std(a_obs, training=False)
                cur_m_eval, cur_s_eval = self.actor.get_mean_and_std(a_obs, training=False)
                ref_m_f = ref_m.float()
                ref_s_f = ref_s.float().clamp_min(1e-6)
                cur_m_f = cur_m_eval.float()
                cur_s_f = cur_s_eval.float().clamp_min(1e-6)
                kl_per_dim = (
                    torch.log(cur_s_f / ref_s_f)
                    + (ref_s_f.pow(2) + (ref_m_f - cur_m_f).pow(2)) / (2.0 * cur_s_f.pow(2))
                    - 0.5
                )
                anchor_kl = kl_per_dim.sum(dim=-1).mean()
                actor_loss = actor_loss + self._anchor_kl_scale * anchor_kl

            need_mean_act = (
                self.cfg.actor_act_l2 > 0.0
                or self.cfg.actor_smooth_l2 > 0.0
                or (self.cfg.base_nondom_l2 > 0.0 and self._base_xy_valid)
                or (self.cfg.base_vy_l2 > 0.0 and self._base_xy_valid)
                or self.cfg.actor_arm_l1 > 0.0
                or self.cfg.actor_arm_group_l2 > 0.0
                or (self.cfg.demo_bc_weight > 0.0 and batch_action is not None and is_demo_act is not None)
            )
            if need_mean_act:
                mean_act, mean_next_act = a_info["mean_action"].chunk(2, dim=0)
            else:
                mean_act = mean_next_act = None

            # Generic minimum-effort actor regularization (equal across all DoFs; suppresses idle-DoF flailing
            # without altering rewards, Critic Q-values, CaT-PBRS optimality, or RewardNormalizer scale).
            if self.cfg.actor_act_l2 > 0.0 and mean_act is not None:
                act_l2_loss = (mean_act.float() ** 2).mean()
                actor_loss = actor_loss + float(self.cfg.actor_act_l2) * act_l2_loss
            else:
                act_l2_loss = self._zero_scalar

            # CAPS temporal smoothness (Mysore et al., ICRA 2021, Eq. 2: lambda_T * ||mu(s_t) - mu(s_{t+n})||^2)
            # reuses the already-computed a_info["mean_action"] pair at zero extra forward cost; suppresses rapid
            # base X/Y PWM toggling and mid-grasp gripper chatter without altering rewards or Critic Q-values.
            if self.cfg.actor_smooth_l2 > 0.0 and mean_act is not None and mean_next_act is not None:
                diff_sq = ((mean_act.float() - mean_next_act.float()) ** 2).mean(dim=-1)
                if terminated is not None:
                    alive = (1.0 - terminated.float()).clamp(0.0, 1.0)
                    smooth_loss = (diff_sq * alive).mean()
                else:
                    smooth_loss = diff_sq.mean()
                actor_loss = actor_loss + float(self.cfg.actor_smooth_l2) * smooth_loss
            else:
                smooth_loss = self._zero_scalar

            # Suppress the board-ignored non-dominant base axis min(|mu_x|, |mu_y|)^2 when dominant-axis is on:
            # zero penalty on pure X or pure Y travel, strictly pulls the dead axis away from the |vx|==|vy| cliff.
            if self.cfg.base_nondom_l2 > 0.0 and self._base_xy_valid and mean_act is not None:
                dead_axis = torch.minimum(
                    mean_act[:, self._base_ix].float().abs(),
                    mean_act[:, self._base_iy].float().abs(),
                )
                nondom_loss = (dead_axis ** 2).mean()
                actor_loss = actor_loss + float(self.cfg.base_nondom_l2) * nondom_loss
            else:
                nondom_loss = self._zero_scalar

            # Mild lateral-velocity tie-breaker on deterministic mean_act[:, _base_iy] ONLY:
            # breaks base_nondom_l2's X/Y mirror symmetry so approach phases prefer forward vx + wz while keeping
            # fine lateral micro-adjustments cheap (pure actor loss, zero reward/PBRS/CaT change).
            if self.cfg.base_vy_l2 > 0.0 and self._base_xy_valid and mean_act is not None:
                vy_l2_loss = (mean_act[:, self._base_iy].float() ** 2).mean()
                actor_loss = actor_loss + float(self.cfg.base_vy_l2) * vy_l2_loss
            else:
                vy_l2_loss = self._zero_scalar

            # Idle-arm drift hypothesis (style_design.md section 3): L1 on the arm joints' mean actions, a slope that does
            # not vanish at 0 (act_l2's does); symmetric in the two arms, no hand named
            if self.cfg.actor_arm_l1 > 0.0 and mean_act is not None:
                actor_loss = actor_loss + float(self.cfg.actor_arm_l1) * mean_act[:, : self._n_arm].float().abs().mean()

            # Arm-wise smooth Group Lasso (Yuan & Lin 2006) on deterministic mean_act ONLY:
            # mean_g (sqrt(mean_j(mu_{g,j}^2) + eps^2) - eps), symmetric across kinematic-tree arm groups.
            # Preserves inter-joint coordination direction on active arms while keeping full non-vanishing pull on idle arms.
            if self.cfg.actor_arm_group_l2 > 0.0 and mean_act is not None:
                eps = _ARM_GROUP_L2_EPS
                mu_f = mean_act.float()
                if self._arm_group_idx is not None:
                    g_mu = mu_f[:, self._arm_group_idx]
                    arm_gl2_loss = (torch.sqrt((g_mu ** 2).mean(dim=-1) + (eps * eps)) - eps).mean()
                elif self._arm_group_idx_list is not None:
                    terms = [
                        torch.sqrt((mu_f[:, idx] ** 2).mean(dim=-1) + (eps * eps)) - eps
                        for idx in self._arm_group_idx_list
                    ]
                    arm_gl2_loss = torch.stack(terms, dim=-1).mean()
                else:
                    raise RuntimeError("actor_arm_group_l2 > 0 requires initialized arm_groups")
                actor_loss = actor_loss + float(self.cfg.actor_arm_group_l2) * arm_gl2_loss

            # Nair et al. (ICRA 2018, "Overcoming Exploration in Reinforcement Learning with Demonstrations"):
            # Q-filtered BC on JSRL-guided demo actions (`is_demo_act == 1`). Scores the exact deterministic
            # `mean_act` targeted by MSE against `batch_action` under no_grad (`training=False`) so a better
            # actor mean is never pulled toward a worse demo when Q(mean) > Q(demo) > Q(sample).
            if self.cfg.demo_bc_weight > 0.0 and batch_action is not None and is_demo_act is not None and mean_act is not None:
                demo_m = is_demo_act.to(dtype=q_min.dtype).clamp(0.0, 1.0)
                if bool(self.cfg.demo_bc_q_filter):
                    with torch.no_grad():
                        obs_pair = torch.cat([obs, obs], dim=0)
                        act_pair = torch.cat([batch_action, mean_act.detach()], dim=0)
                        qs_pair, _ = self.critic(obs_pair, act_pair, training=False)
                        q_pair_min = torch.minimum(qs_pair[0], qs_pair[1])
                        q_demo_min, q_mean_min = q_pair_min.chunk(2, dim=0)
                        q_filter = (q_demo_min > q_mean_min).to(dtype=q_min.dtype)
                    bc_mask = demo_m * q_filter
                else:
                    bc_mask = demo_m
                mse_per_sample = ((mean_act - batch_action.float()) ** 2).mean(dim=-1)
                demo_cnt = demo_m.sum().clamp_min(1.0)
                bc_loss = (bc_mask * mse_per_sample).sum() / demo_cnt
                actor_loss = actor_loss + float(self.cfg.demo_bc_weight) * bc_loss
                bc_demo_frac = demo_m.mean()
                bc_qf_rate = bc_mask.sum() / demo_cnt
            else:
                bc_loss = self._zero_scalar
                bc_demo_frac = self._zero_scalar
                bc_qf_rate = self._zero_scalar

        self.actor_opt.zero_grad(set_to_none=True)
        # Differentiate ONLY w.r.t. actor parameters (zero critic.requires_grad_ toggling; exact same grads)
        actor_loss.backward(inputs=self._actor_params)

        temp_val_live = self.temperature()
        temp_loss = (temp_val_live * (entropy.detach() - self.target_entropy)).mean()
        self.temp_opt.zero_grad(set_to_none=True)
        temp_loss.backward()
        return (
            actor_loss.detach(),
            entropy.detach(),
            a_info["std_mean"].detach(),
            temp_val_live.detach(),
            bc_loss.detach(),
            bc_demo_frac.detach(),
            bc_qf_rate.detach(),
            act_l2_loss.detach(),
            smooth_loss.detach(),
            nondom_loss.detach(),
            vy_l2_loss.detach(),
        )

    def _actor_step_full(
        self,
        a_obs: torch.Tensor,
        a_next_obs: torch.Tensor,
        obs: torch.Tensor,
        batch_action: Optional[torch.Tensor] = None,
        is_demo_act: Optional[torch.Tensor] = None,
        terminated: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        (
            actor_loss, entropy, std_mean, temp_val_live,
            bc_loss, bc_demo_frac, bc_qf_rate, act_l2_loss,
            smooth_loss, nondom_loss, vy_l2_loss,
        ) = self._actor_forward_backward(a_obs, a_next_obs, obs, batch_action, is_demo_act, terminated)
        if self.cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self._actor_params, self.cfg.grad_clip_norm)
        self.actor_opt.step()
        self._normalize_actor()
        self.temp_opt.step()
        self._clamp_log_temp()
        return (
            actor_loss, entropy, std_mean, temp_val_live,
            bc_loss, bc_demo_frac, bc_qf_rate, act_l2_loss,
            smooth_loss, nondom_loss, vy_l2_loss,
        )

    def arm_diagnostics(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor) -> Dict[str, float]:
        """Outside the compiled update (style_design.md section 3): on one batch, both losses differentiated w.r.t. the
        same pre-tanh mean u of the arm dims (a = tanh u, the deterministic action), batch-mean: |d q_min / d u_arm| and
        |d L1 / d u_arm| = actor_arm_l1 (1 - tanh(u)^2) / n_arm; and the mean |tanh(u)| on the arm dims."""
        n = self._n_arm
        if n == 0:
            return {}
        with torch.no_grad():
            u, _ = self.actor.get_mean_and_std(actor_obs, training=False)
        u = u.float().detach().requires_grad_(True)
        with torch.enable_grad():
            qs, _ = self.critic(critic_obs, torch.tanh(u), training=False)
            q_min = torch.minimum(qs[0], qs[1]).float().mean()
            (gq,) = torch.autograd.grad(q_min, u)
        t = torch.tanh(u.detach())[:, :n]
        g_l1 = float(self.cfg.actor_arm_l1) * (1.0 - t ** 2) / n
        return {
            "arm_dq_du": float(gq[:, :n].abs().mean() * gq.shape[0]),     # the per-sample slope (q_min's batch mean undone)
            "arm_dl1_du": float(g_l1.mean()),
            "arm_abs_mean": float(t.abs().mean()),
        }

    def _critic_forward_backward(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        a_next_obs: torch.Tensor,
        action: torch.Tensor,
        rew: torch.Tensor,
        terminated: torch.Tensor,
        survival: Optional[torch.Tensor],
        eff_n: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        if self.reward_normalizer is not None:
            rew = self.reward_normalizer.normalize_rewards(rew)
        with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._amp_enabled):
            with torch.no_grad():
                next_actions, nxt_info = self.actor(a_next_obs, training=False)
                if cfg.decouple_critic_entropy:
                    next_actor_entropy = torch.zeros_like(nxt_info["log_prob"])
                else:
                    next_log_probs = nxt_info["log_prob"]
                    next_actor_entropy = self.temperature() * next_log_probs

                obs_all = torch.cat([obs, next_obs], dim=0)
                act_all = torch.cat([action, next_actions], dim=0)

                qs_all, q_infos_all = self.target_critic(obs_all, act_all, training=True)
                next_qs = qs_all.chunk(2, dim=1)[1]
                next_q_lp = q_infos_all["log_prob"].chunk(2, dim=1)[1]
                min_next_lp = _select_min_q_log_probs(next_qs, next_q_lp)

                if eff_n is not None:
                    eff_n_t = eff_n.to(device=self.device, dtype=min_next_lp.dtype)
                    gamma_n: float | torch.Tensor = torch.pow(
                        self._gamma_scalar.to(dtype=min_next_lp.dtype),
                        eff_n_t,
                    )
                else:
                    gamma_n = self._gamma_n_const
                if survival is not None:
                    surv = survival.to(device=self.device, dtype=min_next_lp.dtype).clamp(0.0, 1.0)
                    done_eff = 1.0 - (1.0 - terminated.to(device=self.device, dtype=min_next_lp.dtype)) * surv
                else:
                    done_eff = terminated

                target_probs = _compute_categorical_td_target(
                    target_log_probs=min_next_lp,
                    reward=rew,
                    done=done_eff,
                    actor_entropy=next_actor_entropy,
                    gamma_n=gamma_n,
                    num_bins=cfg.critic_num_bins,
                    min_v=cfg.critic_min_v,
                    max_v=cfg.critic_max_v,
                    bin_values=self._bin_values,
                    decouple_critic_entropy=bool(cfg.decouple_critic_entropy),
                )

            pred_qs_all, pred_infos = self.critic(obs_all, act_all, training=True)
            pred_lp = pred_infos["log_prob"].chunk(2, dim=1)[0]
            pred_q_cur = pred_qs_all.chunk(2, dim=1)[0]
            ce_loss = -(target_probs.unsqueeze(0) * pred_lp).sum(dim=-1)
            critic_loss = ce_loss.mean()

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        return critic_loss.detach(), pred_q_cur.mean().detach(), pred_q_cur.max().detach()

    def _critic_step_full(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        a_next_obs: torch.Tensor,
        action: torch.Tensor,
        rew: torch.Tensor,
        terminated: torch.Tensor,
        survival: Optional[torch.Tensor],
        eff_n: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        critic_loss, q_mean, q_max = self._critic_forward_backward(
            obs, next_obs, a_next_obs, action, rew, terminated, survival, eff_n
        )
        if self.cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self._critic_params, self.cfg.grad_clip_norm)
        self.critic_opt.step()
        self._normalize_critic()
        with torch.no_grad():
            torch._foreach_lerp_(self._target_critic_params, self._critic_params, self.cfg.critic_target_update_tau)
        return critic_loss, q_mean, q_max

    def update(
        self,
        batch: Dict[str, torch.Tensor],
        return_tensors: bool = False,
        update_actor: bool = True,
    ) -> Dict[str, Any]:
        """Run one FlashSAC update (critic + target EMA every step; actor + temp every actor_update_period).

        When `update_actor=False` (critic-only warmup, e.g. after switching reward shaping on resume),
        actor and temperature weights, optimizers, and LR schedulers stay frozen while critic + target
        EMA update normally.
        When `return_tensors=True`, returns 0-D detached device tensors with zero CPU-GPU `.item()` syncs.
        """
        cfg = self.cfg
        do_actor = bool(update_actor) and ((self.update_step % cfg.actor_update_period) == 0)
        metrics_t: Dict[str, torch.Tensor] = {}

        # 1. Actor & Temperature update (exact Holiday-Robot/FlashSAC update.py:81-165, 290-319)
        if do_actor:
            batch_action = batch["action"]
            is_demo_act = batch.get("is_demo_act")
            if is_demo_act is None:
                b_len = int(batch_action.shape[0])
                if self._zeros_b_cache is None or self._zeros_b_cache.shape[0] != b_len:
                    self._zeros_b_cache = torch.zeros((b_len,), dtype=torch.float32, device=self.device)
                is_demo_act = self._zeros_b_cache
            if self._compiled_actor_full is not None:
                (
                    actor_loss, entropy, std_mean, temp_val_live,
                    bc_loss, bc_demo_frac, bc_qf_rate, act_l2_loss,
                    smooth_loss, nondom_loss, vy_l2_loss,
                ) = self._compiled_actor_full(
                    batch["actor_observation"],
                    batch["actor_next_observation"],
                    batch["observation"],
                    batch_action,
                    is_demo_act,
                    batch["terminated"],
                )
                if self.cfg.adaptive_kl_target <= 0.0:
                    self.actor_sched.step()
                self.temp_sched.step()
                self._update_ema_actor()
            else:
                fb_fn = self._compiled_actor_fb if self._compiled_actor_fb is not None else self._actor_forward_backward
                (
                    actor_loss, entropy, std_mean, temp_val_live,
                    bc_loss, bc_demo_frac, bc_qf_rate, act_l2_loss,
                    smooth_loss, nondom_loss, vy_l2_loss,
                ) = fb_fn(
                    batch["actor_observation"],
                    batch["actor_next_observation"],
                    batch["observation"],
                    batch_action,
                    is_demo_act,
                    batch["terminated"],
                )
                self._all_reduce_grads((self.actor, self.temperature))
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self._actor_params, cfg.grad_clip_norm)
                self.actor_opt.step()
                if self.cfg.adaptive_kl_target <= 0.0:
                    self.actor_sched.step()
                if self._compiled_actor_post is not None:
                    self._compiled_actor_post()
                else:
                    self._normalize_actor()
                    self._update_ema_actor()
                self.temp_opt.step()
                self._clamp_log_temp()
                self.temp_sched.step()

            metrics_t["actor_loss"] = actor_loss
            metrics_t["actor_entropy"] = entropy
            metrics_t["actor_std"] = std_mean
            metrics_t["temp"] = temp_val_live
            if cfg.demo_bc_weight > 0.0:
                metrics_t["bc_loss"] = bc_loss
                metrics_t["bc_demo_frac"] = bc_demo_frac
                metrics_t["bc_qf_rate"] = bc_qf_rate
            if cfg.actor_act_l2 > 0.0:
                metrics_t["act_l2"] = act_l2_loss
            if cfg.actor_smooth_l2 > 0.0:
                metrics_t["act_smooth"] = smooth_loss
            if cfg.base_nondom_l2 > 0.0 and self._base_xy_valid:
                metrics_t["base_nd"] = nondom_loss
            if cfg.base_vy_l2 > 0.0 and self._base_xy_valid:
                metrics_t["base_vy_l2"] = vy_l2_loss

        # 2. Categorical Distributional Critic update (exact Holiday-Robot/FlashSAC update.py:167-278)
        surv = batch.get("survival")
        eff_n = batch.get("eff_n")
        if self._compiled_critic_full is not None:
            critic_loss, q_mean, q_max = self._compiled_critic_full(
                batch["observation"],
                batch["next_observation"],
                batch["actor_next_observation"],
                batch["action"],
                batch["reward"],
                batch["terminated"],
                surv,
                eff_n,
            )
            self.critic_sched.step()
        else:
            cfb_fn = self._compiled_critic_fb if self._compiled_critic_fb is not None else self._critic_forward_backward
            critic_loss, q_mean, q_max = cfb_fn(
                batch["observation"],
                batch["next_observation"],
                batch["actor_next_observation"],
                batch["action"],
                batch["reward"],
                batch["terminated"],
                surv,
                eff_n,
            )
            self._all_reduce_grads((self.critic,))
            if cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self._critic_params, cfg.grad_clip_norm)
            self.critic_opt.step()
            self.critic_sched.step()
            if self._compiled_critic_post is not None:
                self._compiled_critic_post()
            else:
                self._normalize_critic()
                with torch.no_grad():
                    torch._foreach_lerp_(self._target_critic_params, self._critic_params, cfg.critic_target_update_tau)

        self.update_step += 1
        metrics_t["critic_loss"] = critic_loss
        metrics_t["q_mean"] = q_mean
        metrics_t["q_max"] = q_max
        if return_tensors:
            return metrics_t
        keys = list(metrics_t.keys())
        vals = torch.stack([metrics_t[k].reshape(()).float() for k in keys]).cpu().tolist()
        return {k: float(v) for k, v in zip(keys, vals)}

    @torch.no_grad()
    def sync_distributed(
        self,
        broadcast_from_0: bool = False,
        sync_actor: bool = True,
        sync_reward_normalizer: bool = True,
    ) -> None:
        """Keep parameters, UnitBatchNorm running stats, and RewardNormalizer identical across DDP ranks.

        Coalesces parameters and BN buffers by dtype via `_flatten_dense_tensors` into 1-2 NCCL
        all_reduce calls (instead of ~117 separate collectives per iter), bit-exact to per-tensor FedAvg.
        """
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        if broadcast_from_0:
            for p in self.parameters():
                dist.broadcast(p.data, src=0)
            for b in self.buffers():
                dist.broadcast(b.data, src=0)
            for m in self.modules():
                if isinstance(m, (UnitBatchNorm, EnsembleUnitBatchNorm)):
                    m._has_fixed = bool(m.fixed_mask.any().item())
            if self.reward_normalizer is not None:
                self.reward_normalizer.broadcast_from_0()
            return

        inv_w = 1.0 / float(dist.get_world_size())
        sync_mods = (
            ((self.actor, self.critic, self.target_critic, self.temperature)
             + ((self.ema_actor,) if self.ema_actor is not None else ()))
            if sync_actor
            else (self.critic, self.target_critic)
        )
        by_dtype: Dict[torch.dtype, list[torch.Tensor]] = {}
        if self.cfg.sync_mode != "grad":
            for mod in sync_mods:
                for p in mod.parameters():
                    by_dtype.setdefault(p.data.dtype, []).append(p.data)
        for mod in sync_mods:
            for name, b in mod.named_buffers():
                if "running_mean" in name or "running_var" in name:
                    by_dtype.setdefault(b.data.dtype, []).append(b.data)
        for tensors in by_dtype.values():
            if len(tensors) == 1:
                dist.all_reduce(tensors[0], op=dist.ReduceOp.SUM)
                tensors[0].mul_(inv_w)
            else:
                flat = torch._utils._flatten_dense_tensors(tensors)
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.mul_(inv_w)
                for dst, src in zip(tensors, torch._utils._unflatten_dense_tensors(flat, tensors)):
                    dst.copy_(src)
        # Re-normalize parameters on unit sphere (guaranteed bit-exact in grad mode and post-FedAvg)
        if sync_actor:
            self._normalize_actor()
            for m in self._ema_actor_norm_mods:
                m.normalize_parameters()
        self._normalize_critic()
        self._normalize_target_critic()
        if sync_reward_normalizer and self.reward_normalizer is not None:
            self.reward_normalizer.sync_distributed()

    @staticmethod
    def _portable_opt_state_dict(opt: torch.optim.Optimizer) -> Dict[str, Any]:
        """Serialize optimizer state_dict with plain float LR/initial_lr so checkpoints stay 100% portable."""
        sd = opt.state_dict()
        groups = []
        for pg in sd["param_groups"]:
            pg_copy = dict(pg)
            for k in ("lr", "initial_lr"):
                if k in pg_copy and isinstance(pg_copy[k], torch.Tensor):
                    pg_copy[k] = float(pg_copy[k].item())
            groups.append(pg_copy)
        return {"state": sd["state"], "param_groups": groups}

    def _load_opt_state_portable(self, opt: torch.optim.Optimizer, saved_sd: Dict[str, Any]) -> None:
        """Load optimizer state_dict while preserving this device's fused/capturable/tensor-LR policy."""
        groups = []
        for pg in saved_sd["param_groups"]:
            pg_copy = dict(pg)
            pg_copy["fused"] = self._use_fused_opt
            pg_copy["capturable"] = self._use_fused_opt
            for k in ("lr", "initial_lr"):
                if k in pg_copy and isinstance(pg_copy[k], torch.Tensor):
                    pg_copy[k] = float(pg_copy[k].item())
            groups.append(pg_copy)
        state = {}
        for pid, st in saved_sd["state"].items():
            st_copy = dict(st)
            if "step" in st_copy and isinstance(st_copy["step"], torch.Tensor):
                target_dev = self.device if self._use_fused_opt else torch.device("cpu")
                st_copy["step"] = st_copy["step"].to(device=target_dev)
            state[pid] = st_copy
        opt.load_state_dict({"state": state, "param_groups": groups})
        self._ensure_tensor_lr(opt)

    def _ensure_tensor_lr(self, opt: torch.optim.Optimizer) -> None:
        for pg in opt.param_groups:
            pg["fused"] = self._use_fused_opt
            pg["capturable"] = self._use_fused_opt
            lr_val = pg.get("lr")
            if self._use_fused_opt:
                if not isinstance(lr_val, torch.Tensor):
                    pg["lr"] = torch.tensor(float(lr_val), dtype=torch.float32, device=self.device)
                elif lr_val.device != self.device:
                    pg["lr"] = lr_val.to(device=self.device, dtype=torch.float32)
            elif isinstance(lr_val, torch.Tensor):
                pg["lr"] = float(lr_val.item())

    @staticmethod
    def _widen_critic_state_dict(
        sd: Dict[str, torch.Tensor], old_oc: int, new_oc: int, action_dim: int
    ) -> Dict[str, torch.Tensor]:
        """Pad newly appended critic_obs columns [old_oc:new_oc] before the trailing action_dim slice:
        - `embedder.norm.weight` new cols = 1.0 (NOT 0.0: keeps UnitBatchNorm normalize_parameters() scale factor == 1.0
          AND ensures non-zero inputs/gradients reach `embedder.w.weight` on step 1!),
        - `embedder.norm.bias` = 0.0, `running_mean` = 0.0, `running_var` = 1.0,
        - `embedder.w.weight` new cols = 0.0 (exact bit-identical Q-values on step 0 and unit row norms preserved)."""
        out = dict(sd)
        new_in = new_oc + action_dim
        for key, fill_val in (
            ("embedder.norm.weight", 1.0),
            ("embedder.norm.bias", 0.0),
            ("embedder.norm.running_mean", 0.0),
            ("embedder.norm.running_var", 1.0),
        ):
            if key in out:
                t = out[key]
                w_new = torch.full((t.shape[0], new_in), fill_val, dtype=t.dtype, device=t.device)
                w_new[:, :old_oc] = t[:, :old_oc]
                w_new[:, new_oc:] = t[:, old_oc:]
                out[key] = w_new
        for key, fill_val in (
            ("embedder.norm.fixed_mask", False),
            ("embedder.norm.fixed_mean", 0.0),
            ("embedder.norm.fixed_inv_std", 1.0),
        ):
            if key in out:
                t = out[key]
                w_new = torch.full((new_in,), fill_val, dtype=t.dtype, device=t.device)
                w_new[:old_oc] = t[:old_oc]
                w_new[new_oc:] = t[old_oc:]
                out[key] = w_new
        if "embedder.w.weight" in out:
            t = out["embedder.w.weight"]
            w_new = torch.zeros((t.shape[0], t.shape[1], new_in), dtype=t.dtype, device=t.device)
            w_new[:, :, :old_oc] = t[:, :, :old_oc]
            w_new[:, :, new_oc:] = t[:, :, old_oc:]
            out["embedder.w.weight"] = w_new
        return out

    def checkpoint_dict(self, meta: Optional[Dict[str, Any]] = None, include_opt: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "actor": self.actor.state_dict(),
            "ema_actor": self.ema_actor.state_dict() if self.ema_actor is not None else None,
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "temperature": self.temperature.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict() if self.reward_normalizer is not None else None,
            "update_step": int(self.update_step),
            "cfg": self.cfg.__dict__,
            "actor_obs_dim": self.actor_obs_dim,
            "critic_obs_dim": self.critic_obs_dim,
            "action_dim": self.action_dim,
            "meta": meta or {},
        }
        if include_opt:
            out["actor_opt"] = self._portable_opt_state_dict(self.actor_opt)
            out["critic_opt"] = self._portable_opt_state_dict(self.critic_opt)
            out["temp_opt"] = self._portable_opt_state_dict(self.temp_opt)
            out["actor_sched"] = self.actor_sched.state_dict()
            out["critic_sched"] = self.critic_sched.state_dict()
            out["temp_sched"] = self.temp_sched.state_dict()
            out["lr_anchors"] = dict(self._lr_anchors)
        return out

    @staticmethod
    def _check_seen_gate_compat(
        ckpt_meta: Dict[str, Any],
        expected_seen_gate: Optional[Dict[str, Any]],
    ) -> None:
        """Refuse silent visibility-semantic mismatches across training, resume, eval, and export."""
        if not expected_seen_gate:
            return
        saved = ckpt_meta.get("seen_gate")
        if saved is None:
            # Legacy checkpoints predating seen_gate metadata only match when wrist_gate, mem_steps, and min_ray_frac are disabled.
            if (
                str(expected_seen_gate.get("wrist_gate", "")).strip()
                or expected_seen_gate.get("mem_steps") is not None
                or expected_seen_gate.get("min_ray_frac") is not None
            ):
                raise ValueError(
                    f"Checkpoint has no seen_gate metadata (legacy un-gated run) but current env requires "
                    f"seen_gate={expected_seen_gate!r}; refusing silent visibility mismatch"
                )
            return
        key_defaults = (
            ("wrist_gate", ""),
            ("cameras", None),
            ("wrist_px", None),
            ("freeze", ""),
            ("err_table", ""),
            ("mem_steps", None),
            ("known_bit", False),
            ("min_ray_frac", None),
            ("ray_mode", None),
        )
        diffs = {
            k: (saved.get(k, default), expected_seen_gate.get(k, default))
            for k, default in key_defaults
            if saved.get(k, default) != expected_seen_gate.get(k, default)
        }
        if diffs:
            raise ValueError(
                f"Incompatible seen_gate config between checkpoint and current env: {diffs} "
                f"(ckpt={saved!r} vs current={expected_seen_gate!r})"
            )

    @torch.no_grad()
    def set_anchor_actor(
        self,
        state_dict: Optional[Dict[str, torch.Tensor]] = None,
        weight: Optional[float] = None,
    ) -> None:
        """Attach or refresh the frozen eval-mode KL anchor actor (zero recompilation via device scale tensor)."""
        if self.anchor_actor is None:
            self.anchor_actor = FlashSACActor(
                num_blocks=self.cfg.actor_num_blocks,
                input_dim=self.actor_obs_dim,
                hidden_dim=self.cfg.actor_hidden_dim,
                action_dim=self.action_dim,
                log_std_max=self.cfg.actor_log_std_max,
            ).to(self.device)
            self.anchor_actor.requires_grad_(False)
        sd = state_dict if state_dict is not None else self.actor.state_dict()
        self.anchor_actor.load_state_dict(sd)
        self.anchor_actor.eval()
        w = float(self.cfg.anchor_kl_weight) if weight is None else float(weight)
        self._anchor_kl_scale.fill_(max(0.0, w))

    @torch.no_grad()
    def clear_anchor_actor(self) -> None:
        self._anchor_kl_scale.zero_()

    @torch.no_grad()
    def _precise_bn_network(self, net: FlashSACActor, x_all: torch.Tensor, batch_size: int = 2048) -> None:
        """Exact sample-weighted first/second-moment PreciseBN for one actor network.

        Ported from facebookresearch/fvcore fvcore/nn/precise_bn.py (Wu & Johnson 2021, "Rethinking 'Batch'
        in BatchNorm"): accumulates exact float64 count, sum(x), and sum(x^2) at every UnitBatchNorm input
        across chunks so Var(x) = E[x^2] - E[x]^2 captures between-batch mean variance, preserving any
        fixed_mask columns untouched.
        """
        n = int(x_all.shape[0])
        if n < 2:
            return
        bn_mods = [m for m in net.modules() if isinstance(m, UnitBatchNorm)]
        if not bn_mods:
            return

        bs = max(2, min(int(batch_size), n))
        n_chunks = max(1, (n + bs - 1) // bs)
        saved_mom = [m.momentum for m in bn_mods]
        acc_n = [0 for _ in bn_mods]
        acc_s1 = [torch.zeros_like(m.running_mean, dtype=torch.float64) for m in bn_mods]
        acc_s2 = [torch.zeros_like(m.running_var, dtype=torch.float64) for m in bn_mods]
        handles = []

        def _make_pre_hook(idx: int):
            def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
                t = inp[0].detach().to(dtype=torch.float64)
                acc_n[idx] += int(t.shape[0])
                acc_s1[idx].add_(t.sum(dim=0))
                acc_s2[idx].add_((t * t).sum(dim=0))
            return _hook

        try:
            for i, m in enumerate(bn_mods):
                m.momentum = 0.0  # Keep BN buffers unchanged during pass; exact pooled moments written below
                handles.append(m.register_forward_pre_hook(_make_pre_hook(i)))
            for ci in range(n_chunks):
                chunk = x_all[ci * bs : (ci + 1) * bs]
                if int(chunk.shape[0]) < 2:
                    continue
                net.get_mean_and_std(chunk, training=True)
            for i, m in enumerate(bn_mods):
                cnt = acc_n[i]
                if cnt < 2:
                    continue
                mean64 = acc_s1[i] / float(cnt)
                ex2 = acc_s2[i] / float(cnt)
                var64 = (ex2 - mean64 * mean64).clamp_min(0.0) * (float(cnt) / float(cnt - 1))
                mean32 = mean64.to(dtype=m.running_mean.dtype)
                var32 = var64.to(dtype=m.running_var.dtype)
                if m._has_fixed:
                    fm = m.fixed_mask
                    m.running_mean.copy_(torch.where(fm, m.fixed_mean, mean32))
                    m.running_var.copy_(torch.where(fm, m.fixed_inv_std.reciprocal().square(), var32))
                else:
                    m.running_mean.copy_(mean32)
                    m.running_var.copy_(var32)
        finally:
            for h in handles:
                h.remove()
            for m, sm in zip(bn_mods, saved_mom):
                m.momentum = sm

    @torch.no_grad()
    def recompute_actor_bn(
        self,
        obs_batch: torch.Tensor,
        batch_size: int = 2048,
        *,
        target: str = "eval",
    ) -> None:
        """Exact PreciseBN refresh for non-fixed actor UnitBatchNorm layers on a training-only batch.

        Args:
          target:
            - "eval" (default): calibrate ONLY the evaluated actor (`ema_actor` if present else `actor`),
              computing `ema_actor`'s own hidden activations (never copying `actor`'s hidden BN buffers)
              and avoiding cross-rank `actor` BN divergence when EMA is enabled under DDP.
            - "actor": calibrate `self.actor` only.
            - "both": calibrate `self.actor` and (independently) `self.ema_actor`.
        """
        x_all = obs_batch.to(device=self.device, dtype=torch.float32)
        if int(x_all.shape[0]) < 2:
            return
        if target == "eval":
            net = self.ema_actor if self.ema_actor is not None else self.actor
            self._precise_bn_network(net, x_all, batch_size=batch_size)
        elif target == "actor":
            self._precise_bn_network(self.actor, x_all, batch_size=batch_size)
        elif target == "both":
            self._precise_bn_network(self.actor, x_all, batch_size=batch_size)
            if self.ema_actor is not None:
                self._precise_bn_network(self.ema_actor, x_all, batch_size=batch_size)
        else:
            raise ValueError(f"Unknown recompute_actor_bn target={target!r}; expected 'eval', 'actor', or 'both'")

    @torch.no_grad()
    def broadcast_eval_actor(self, src: int = 0) -> None:
        """Broadcast the evaluated actor's parameters and BN buffers from `src` so all DDP ranks match bit-for-bit."""
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        net = self.ema_actor if self.ema_actor is not None else self.actor
        for p in net.parameters():
            dist.broadcast(p.data, src=int(src))
        for b in net.buffers():
            dist.broadcast(b.data, src=int(src))

    def load_actor_only(
        self,
        path: str | Path,
        expected_seen_gate: Optional[Dict[str, Any]] = None,
        ckpt_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Warm-start ONLY actor (+ ema_actor if present) weights & BN buffers, leaving critics fresh."""
        ckpt = ckpt_data if ckpt_data is not None else torch.load(path, map_location=self.device, weights_only=False)
        self._check_seen_gate_compat(dict(ckpt.get("meta", {})), expected_seen_gate)
        if int(ckpt.get("actor_obs_dim", self.actor_obs_dim)) != self.actor_obs_dim:
            raise ValueError(
                f"load_actor_only actor_obs_dim mismatch: ckpt={ckpt.get('actor_obs_dim')} vs {self.actor_obs_dim}"
            )
        if int(ckpt.get("action_dim", self.action_dim)) != self.action_dim:
            raise ValueError(
                f"load_actor_only action_dim mismatch: ckpt={ckpt.get('action_dim')} vs {self.action_dim}"
            )
        self.actor.load_state_dict(ckpt["actor"])
        if self.ema_actor is not None:
            if ckpt.get("ema_actor") is not None:
                self.ema_actor.load_state_dict(ckpt["ema_actor"])
            else:
                self.ema_actor.load_state_dict(self.actor.state_dict())
        return dict(ckpt.get("meta", {}))

    def load_checkpoint(
        self,
        path: str | Path,
        load_opt: bool = True,
        expected_critic_layout: Optional[str] = None,
        expected_seen_gate: Optional[Dict[str, Any]] = None,
        ckpt_data: Optional[Dict[str, Any]] = None,
        critic_warmup_updates: int = 0,
    ) -> Dict[str, Any]:
        """`critic_warmup_updates`: updates the caller will run with update_actor=False right after this load; only
        used to place the actor/temperature LR end step when the decay horizon changed (_anchor_lr_schedules)."""
        ckpt = ckpt_data if ckpt_data is not None else torch.load(path, map_location=self.device, weights_only=False)
        self._check_seen_gate_compat(dict(ckpt.get("meta", {})), expected_seen_gate)
        self.actor.load_state_dict(ckpt["actor"])
        if self.ema_actor is not None:
            if ckpt.get("ema_actor") is not None:
                self.ema_actor.load_state_dict(ckpt["ema_actor"])
            else:
                self.ema_actor.load_state_dict(self.actor.state_dict())
        old_oc = int(ckpt.get("critic_obs_dim", self.critic_obs_dim))
        if old_oc > self.critic_obs_dim:
            raise ValueError(
                f"Cannot narrow critic_obs_dim from checkpoint ({old_oc}) to current ({self.critic_obs_dim})"
            )
        widened_critic = old_oc < self.critic_obs_dim
        saved_layout = ckpt.get("meta", {}).get("critic_obs_layout")
        if saved_layout and expected_critic_layout:
            # The critic's suffixes in their fixed order: critic_obs (progress), flash_state, then style (gaze, reversal).
            # Equal width: the same chain; widening: the checkpoint's chain a prefix of the current one.
            s_chain, e_chain = critic_layout_chain(saved_layout), critic_layout_chain(expected_critic_layout)
            ok = (s_chain == e_chain) if not widened_critic else (s_chain == e_chain[: len(s_chain)])
            if not ok:
                raise ValueError(
                    f"Incompatible critic_obs_layout {'for widening' if widened_critic else ''}: "
                    f"ckpt={saved_layout!r} vs current={expected_critic_layout!r}"
                )
        if widened_critic:
            if int(ckpt.get("actor_obs_dim", self.actor_obs_dim)) != self.actor_obs_dim or int(
                ckpt.get("action_dim", self.action_dim)
            ) != self.action_dim:
                raise ValueError(
                    f"Cannot widen critic: actor/action dims mismatch "
                    f"({ckpt.get('actor_obs_dim')}/{ckpt.get('action_dim')} vs {self.actor_obs_dim}/{self.action_dim})"
                )
            self.critic.load_state_dict(
                self._widen_critic_state_dict(ckpt["critic"], old_oc, self.critic_obs_dim, self.action_dim)
            )
            self.target_critic.load_state_dict(
                self._widen_critic_state_dict(ckpt["target_critic"], old_oc, self.critic_obs_dim, self.action_dim)
            )
        else:
            self.critic.load_state_dict(ckpt["critic"])
            self.target_critic.load_state_dict(ckpt["target_critic"])
        self.temperature.load_state_dict(ckpt["temperature"])
        if self.reward_normalizer is not None and ckpt.get("reward_normalizer") is not None:
            self.reward_normalizer.load_state_dict(ckpt["reward_normalizer"])
        self.update_step = int(ckpt.get("update_step", 0))
        if load_opt and "actor_opt" in ckpt:
            self._load_opt_state_portable(self.actor_opt, ckpt["actor_opt"])
            if not widened_critic:
                self._load_opt_state_portable(self.critic_opt, ckpt["critic_opt"])
            self._load_opt_state_portable(self.temp_opt, ckpt["temp_opt"])
            if "actor_sched" in ckpt:
                if self.cfg.adaptive_kl_target <= 0.0:
                    self.actor_sched.load_state_dict(ckpt["actor_sched"])
                self.critic_sched.load_state_dict(ckpt["critic_sched"])
                self.temp_sched.load_state_dict(ckpt["temp_sched"])
                self._anchor_lr_schedules(ckpt, critic_warmup_updates)
                saved_peak = float(ckpt.get("cfg", {}).get("learning_rate_peak", self.cfg.learning_rate_peak))
                if saved_peak > 0.0 and abs(float(self.cfg.learning_rate_peak) - saved_peak) > 1e-12:
                    lr_ratio = float(self.cfg.learning_rate_peak) / saved_peak
                    for opt_, sch_ in (
                        (self.actor_opt, self.actor_sched),
                        (self.critic_opt, self.critic_sched),
                        (self.temp_opt, self.temp_sched),
                    ):
                        sch_.base_lrs = [float(b) * lr_ratio for b in sch_.base_lrs]
                        if hasattr(sch_, "_last_lr"):
                            sch_._last_lr = [float(x) * lr_ratio for x in sch_._last_lr]
                        for pg in opt_.param_groups:
                            cur = float(pg["lr"].item()) if isinstance(pg["lr"], torch.Tensor) else float(pg["lr"])
                            pg["lr"] = cur * lr_ratio
                self._ensure_tensor_lr(self.actor_opt)
                self._ensure_tensor_lr(self.critic_opt)
                self._ensure_tensor_lr(self.temp_opt)
        return dict(ckpt.get("meta", {}))
