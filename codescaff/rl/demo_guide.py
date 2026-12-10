"""Robot-agnostic Jump-Start RL (JSRL) Demonstration-Guided Prefix Controller.

Implements the guided-prefix mechanism of CodeScaff (Uchendu et al., ICML 2023 JSRL +
Nair et al., ICRA 2018 Q-filtered BC):

- On each reverse-curriculum episode reset, with probability ``guide_frac`` the episode
  runs a randomized prefix of ``k`` demonstration actions before handing control back to
  the RL actor.
- Every demo-executed transition is tagged with ``is_demo_act = True`` so FlashSAC can
  apply the Q-filtered behavior cloning regularizer strictly to demonstration actions
  (and anneal it away once the critic prefers the RL actor).
- Episodes that received any guided prefix are flagged ``was_guided = True`` so the
  reverse-curriculum frontier only advances on unguided (autonomous) policy wins.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch


@dataclass
class DemoGuideConfig:
    """Hyperparameters for JSRL demonstration-guided prefixes."""

    enabled: bool = True
    guide_frac: float = 0.20
    min_steps: int = 2
    max_steps: int = 12
    seed: int = 0


class DemoGuideController:
    """Vectorized per-world demonstration prefix controller over a canonical ``table.npz``."""

    def __init__(
        self,
        table: Mapping[str, torch.Tensor | np.ndarray],
        num_worlds: int,
        action_dim: int,
        cfg: DemoGuideConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg or DemoGuideConfig()
        self.num_worlds = int(num_worlds)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(int(self.cfg.seed) + 101)

        if "actions" not in table:
            raise KeyError("Demo table must contain 'actions' (N, action_dim) for DemoGuideController.")

        actions_t = torch.as_tensor(table["actions"], dtype=torch.float32, device=self.device)
        if actions_t.ndim != 2 or actions_t.shape[1] != self.action_dim:
            raise ValueError(
                f"Demo table 'actions' shape {tuple(actions_t.shape)} does not match action_dim={self.action_dim}"
            )

        n_rows = int(actions_t.shape[0])
        tau_np = torch.as_tensor(table["tau"], dtype=torch.float32).detach().cpu().numpy()
        if "gapdemo" in table:
            ep_np = torch.as_tensor(table["gapdemo"], dtype=torch.long).detach().cpu().numpy()
            demo_mask = ep_np >= 0
        else:
            ep_np = torch.as_tensor(table["ep"], dtype=torch.long).detach().cpu().numpy()
            demo_mask = torch.as_tensor(table["seed"], dtype=torch.bool).detach().cpu().numpy()

        demo_idx = np.flatnonzero(demo_mask)
        order = np.lexsort((tau_np[demo_idx], ep_np[demo_idx]))
        sorted_rows = demo_idx[order]
        sorted_eps = ep_np[sorted_rows]
        first = np.r_[True, sorted_eps[1:] != sorted_eps[:-1]] if len(sorted_rows) else np.array([], dtype=bool)
        starts = np.flatnonzero(first)
        lengths = np.diff(np.r_[starts, len(sorted_rows)]) if len(starts) else np.array([], dtype=np.int64)

        self.actions = actions_t
        self.order = torch.as_tensor(sorted_rows, dtype=torch.long, device=self.device)
        self.demo_start = torch.as_tensor(starts, dtype=torch.long, device=self.device)
        self.demo_len = torch.as_tensor(lengths, dtype=torch.long, device=self.device)

        demo_of = np.full((n_rows,), -1, dtype=np.int64)
        place_of = np.full((n_rows,), -1, dtype=np.int64)
        for d_idx, (s, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
            rows = sorted_rows[s : s + length]
            demo_of[rows] = d_idx
            place_of[rows] = np.arange(length, dtype=np.int64)
        self.demo_of = torch.as_tensor(demo_of, dtype=torch.long, device=self.device)
        self.place_of = torch.as_tensor(place_of, dtype=torch.long, device=self.device)

        # Per-world runtime tracking
        self.world_demo = torch.full((self.num_worlds,), -1, dtype=torch.long, device=self.device)
        self.world_place = torch.zeros((self.num_worlds,), dtype=torch.long, device=self.device)
        self.world_rem = torch.zeros((self.num_worlds,), dtype=torch.long, device=self.device)
        self.world_was_guided = torch.zeros((self.num_worlds,), dtype=torch.bool, device=self.device)
        self.total_guided_episodes = 0
        self.total_guided_steps = 0

    @torch.no_grad()
    def on_reset(self, world_ids: torch.Tensor, table_rows: torch.Tensor) -> torch.Tensor:
        """Assign optional demo-guide prefixes to newly reset worlds.

        Returns a boolean mask of shape ``(len(world_ids),)`` indicating which reset
        worlds received a guided prefix.
        """
        w = world_ids.to(self.device).long()
        rows = table_rows.to(self.device).long()
        n = int(w.numel())
        if n == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)

        self.world_demo[w] = -1
        self.world_place[w] = 0
        self.world_rem[w] = 0
        self.world_was_guided[w] = False

        if not self.cfg.enabled or self.cfg.guide_frac <= 0.0 or len(self.demo_len) == 0:
            return torch.zeros(n, dtype=torch.bool, device=self.device)

        valid_row = (rows >= 0) & (rows < self.demo_of.numel())
        d = torch.where(valid_row, self.demo_of[rows.clamp(min=0, max=max(self.demo_of.numel() - 1, 0))], -1)
        p = torch.where(valid_row, self.place_of[rows.clamp(min=0, max=max(self.place_of.numel() - 1, 0))], -1)

        has_demo = d >= 0
        max_avail = torch.zeros(n, dtype=torch.long, device=self.device)
        if bool(has_demo.any()):
            max_avail[has_demo] = (self.demo_len[d[has_demo]] - p[has_demo]).clamp(min=0)

        eligible = has_demo & (max_avail >= max(int(self.cfg.min_steps), 1))
        draw_u = torch.rand((n,), generator=self.gen, device=self.device)
        activate = eligible & (draw_u < float(self.cfg.guide_frac))

        if bool(activate.any()):
            lo = max(int(self.cfg.min_steps), 1)
            hi = max(int(self.cfg.max_steps), lo)
            k_raw = torch.randint(lo, hi + 1, (n,), generator=self.gen, device=self.device)
            k_clamped = torch.minimum(k_raw, max_avail).clamp(min=0)
            w_act = w[activate]
            self.world_demo[w_act] = d[activate]
            self.world_place[w_act] = p[activate]
            self.world_rem[w_act] = k_clamped[activate]
            self.world_was_guided[w_act] = k_clamped[activate] > 0
            self.total_guided_episodes += int((k_clamped[activate] > 0).sum().item())

        return self.world_was_guided[w].clone()

    @torch.no_grad()
    def override_actions(self, policy_actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace actions for currently guided worlds with their demo action.

        Returns ``(executed_actions, is_demo_act_mask)``.
        """
        actions = policy_actions.to(self.device)
        active = self.world_rem > 0
        is_demo_act = active.clone()
        if not bool(active.any()):
            return actions, is_demo_act

        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        d = self.world_demo[idx]
        p = self.world_place[idx]
        ord_pos = self.demo_start[d] + p
        table_row = self.order[ord_pos]
        demo_act = self.actions[table_row]

        out = actions.clone()
        out[idx] = demo_act.to(out.dtype)

        self.world_place[idx] = p + 1
        self.world_rem[idx] = (self.world_rem[idx] - 1).clamp(min=0)
        self.total_guided_steps += int(idx.numel())
        return out, is_demo_act

    def was_guided_mask(self, world_ids: torch.Tensor) -> torch.Tensor:
        """Return boolean mask of whether each finished world used any demo guidance."""
        return self.world_was_guided[world_ids.to(self.device).long()].clone()

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enabled),
            "guide_frac": float(self.cfg.guide_frac),
            "active_worlds": int((self.world_rem > 0).sum().item()),
            "total_guided_episodes": int(self.total_guided_episodes),
            "total_guided_steps": int(self.total_guided_steps),
        }
