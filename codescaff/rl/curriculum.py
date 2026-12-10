"""GPU-batched Per-Demo Reverse + Forward Curriculum (RFCL / FlashRFCL, task-agnostic).

Ported from:
  - StoneT2000/rfcl @ 7bd660f rfcl/envs/wrappers/curriculum.py (per-demo start_step frontier t_i,
    geometric start-step distribution K = [0.5, 0.25, 0.125, 0.0625, 0.0625], demo sampling density
    proportional to t_i / T_i, frontier-only outcome recording, per-demo circular success buffer)
  - FlashRFCL (CoRL 2026 Table 1): per_demo_buffer_size m = 10, reverse_step_min = 4, forward score
    threshold 0.75, temperature 0.1, staleness coef 0.3
  - Reuses repo API instances/demostart_curriculum/api/rfcl.py (rfcl.draw, rfcl.record, rfcl.score,
    rfcl.weights, rfcl.staleness) for the forward stage over task opening rows (zero duplicated forward
    sampler code!).

Optional task-agnostic acceleration extensions (disabled by default for 100% baseline compatibility):
  - Jump-RFCL (`jump_rfcl=True`): AIMD exponential jump multiplier (1 -> 2 -> ... -> max_jump_mult)
    across smooth advances (any non-advancing full window cools jump_mult to 1), with true two-sided
    binary search over `[bisect_fail_pos, start_step]` across cliffs.
  - Probe-Teleport (`probe_teleport=True`): allocates `probe_frac` of reverse resets (unbiased
    device-side Bernoulli, zero host syncs) to earlier positions `< start_step[d]`. Probe outcomes carry
    explicit source & frontier-generation identity (`src`, `ep_gen`) through `attach_rfcl_to_skill` and
    DDP `sync()`, so probe losses NEVER enter frontier `buf`/`fail_windows` (even after an in-flight
    teleport), stale pre-backoff outcomes cannot undo recovery, and teleport requires BOTH
    `>= probe_min_wins` wins at `<= t` AND float64 win rate `>= advance_thresh - 1e-9` (ignoring losses
    at strictly harder `< t` positions). Failed teleports preserve their pre-teleport origin for backoff.

Opt-in universal mode `curriculum_mode="bucketed_goldilocks"` (default "per_demo" keeps every path above unchanged):
  - K = min(N_demos, max_buckets) length-quantile buckets (stable sort by row length, then demo index; one demo per
    bucket when N_demos <= max_buckets, so no healthy demo is pooled with a cliff demo). Each bucket runs ONE
    Jump-RFCL + probe-teleport frontier, kept by its leader (the shortest demo) on the leader's row grid and mirrored
    to the members by normalized position round(s * (L_d - 1) / (L_leader - 1)), so the per-demo state machine above
    settles it unchanged.
  - Thompson-Goldilocks bucket priority (U-Recipe v1 design reports, after Florensa 2017 / ProCuRL; own code):
    p~_b ~ Beta(1 + w_b, 1 + n_b - w_b) from the bucket's frontier window, weight
    max(eff_frac_b * (p~_b (1 - p~_b) + floor), floor) with eff_frac_b = 0 once solved, else
    max(frac_left_b, goldilocks_unsolved_frac) (last-mile unsolved buckets are not starved), drawn per reset; an
    integer-parameter Beta is drawn exactly as the (w_b + 1)-th smallest of n_b + 1 uniforms on the curriculum's own
    generator (no host sync).
  - Forward share over frac_zero_b, the fraction of buckets at t=0: forward_min_share (default 0, no hopeless
    full episodes at iteration 0) below 5%, then max(forward_min_share, forward_max_share * min(1, frac_zero_b / 0.75)),
    full once 75% of buckets are at t=0 so up to 25% stuck cliff demos never cap the forward share (or ADR).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist

from codescaff.rl import forward_curriculum as api_rfcl

# Episode draw-source tags carried through attach_rfcl_to_skill + DDP sync()
SRC_UNSPEC = -1
SRC_MAIN = 0
SRC_PROBE = 1
SRC_FORWARD = 2
SRC_ADR_UNI = 3  # Uniform t=0 ADR boundary episode (decoupled from PLR scoring & reverse frontier; still enters replay)

# Float64 threshold tolerance (preserves exact rational comparisons like 7/10 >= 0.7 and 1/10 <= 0.1)
_THRESH_EPS = 1e-9

CURRICULUM_MODES = ("per_demo", "bucketed_goldilocks")
BUCKETED_WINDOW_M = 6  # Frontier window per bucket under curriculum_mode="bucketed_goldilocks" (= RUN_DEFAULTS rev_buf_size)


def _extract_demo_real_ctrl_steps(
    T: Dict[str, torch.Tensor],
    sorted_rows: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    control_dt: float = 1.0 / 30.0,
) -> np.ndarray:
    """Compute each demo's real control-step duration invariant to table.npz row subsampling.

    Priority:
      1. `t_left` (seconds remaining until success onset) / `control_dt` -> exact physical duration.
      2. `gapstep` span (`max - min + 1`) if `t_left` is absent.
      3. Row count fallback for minimal tables lacking both.
    """
    dt = max(float(control_dt), 1e-6)
    ctrl_steps = lengths.astype(np.float64).copy()
    ends = np.r_[starts[1:], len(sorted_rows)]

    t_left_np = T["t_left"].detach().float().cpu().numpy() if "t_left" in T else None
    gs_np = T["gapstep"].detach().long().cpu().numpy() if "gapstep" in T else None

    if t_left_np is not None:
        for i, (s, e) in enumerate(zip(starts, ends)):
            tl = t_left_np[sorted_rows[s:e]]
            mx = float(np.nanmax(tl)) if len(tl) > 0 else 0.0
            if np.isfinite(mx) and mx > 0.0:
                ctrl_steps[i] = mx / dt
    elif gs_np is not None:
        for i, (s, e) in enumerate(zip(starts, ends)):
            gs = gs_np[sorted_rows[s:e]]
            if len(gs) > 0:
                ctrl_steps[i] = float(int(gs.max()) - int(gs.min()) + 1)
    return ctrl_steps


def derive_auto_params(
    T: Dict[str, torch.Tensor],
    control_dt: float = 1.0 / 30.0,
    allowed_demo_ids: Optional[Any] = None,
) -> Dict[str, Any]:
    """Derive task-agnostic RL horizon parameters (gamma, n_step) in closed form from real demo control duration.

    Uses physical control steps (`t_left / control_dt`, falling back to `gapstep` span then row count)
    so results are completely invariant to `table.npz` subsampling density:
      - L_med = median real control steps of seed demos in table T
      - gamma = clip(exp(-1.0 / L_med), 0.99, 0.9995)
      - n_step = int(clip(round(L_med / 150.0), 1, 10))
    """
    tau_np = T["tau"].detach().float().cpu().numpy()
    if "gapdemo" in T:
        gd_np = T["gapdemo"].detach().long().cpu().numpy()
        demo_mask = gd_np >= 0
        ep_np = gd_np
    else:
        demo_mask = T["seed"].detach().bool().cpu().numpy()
        ep_np = T["ep"].detach().long().cpu().numpy()

    if allowed_demo_ids is not None:
        allow_arr = np.asarray(allowed_demo_ids, dtype=np.int64).reshape(-1)
        demo_mask = demo_mask & np.isin(ep_np, allow_arr)

    demo_idx = np.flatnonzero(demo_mask)
    assert len(demo_idx) > 0, "table.npz has zero seed demo rows for derive_auto_params"
    order = np.lexsort((tau_np[demo_idx], ep_np[demo_idx]))
    sorted_rows = demo_idx[order]
    sorted_eps = ep_np[sorted_rows]
    first = np.r_[True, sorted_eps[1:] != sorted_eps[:-1]]
    starts = np.flatnonzero(first)
    lengths = np.diff(np.r_[starts, len(sorted_rows)])

    ctrl_steps = _extract_demo_real_ctrl_steps(T, sorted_rows, starts, lengths, control_dt=control_dt)
    l_med = max(float(np.median(ctrl_steps)), 1.0)
    gamma = float(np.clip(math.exp(-1.0 / l_med), 0.99, 0.9995))
    n_step = int(np.clip(round(l_med / 150.0), 1, 10))
    return {
        "L_med": round(l_med, 1),
        "L_min": int(round(float(ctrl_steps.min()))),
        "L_max": int(round(float(ctrl_steps.max()))),
        "row_med": round(float(np.median(lengths)), 1),
        "num_demos": int(len(lengths)),
        "gamma": round(gamma, 6),
        "n_step": n_step,
    }


@dataclass
class RFCLCurriculumConfig:
    reverse_step_min: int = 4               # FlashRFCL CoRL 2026 Table 1 delta=4
    reverse_step_max: int = 15              # Cap at 0.5s (15 frames @ 30Hz) so long demos never jump over grasp transitions
    reverse_step_frac: float = 0.015        # clip(round(L*0.015), 4, 15): 4 on short 100-step demos, 15 (0.5s) on long demos
    per_demo_buffer_size: int = 10          # FlashRFCL CoRL 2026 Table 1 m=10
    advance_thresh: float = 0.7             # 7/10 wins under PLUGRL_DR=1 + 1N contact (float64 with 1e-9 rational tolerance)
    backoff_thresh: float = 0.1             # Full window win rate <= 0.1 (+1e-9) counts as failed window for self-healing backoff
    backoff_windows: int = 2                # Consecutive failed full windows before stepping back toward goal (0=off)
    solved_demo_floor: float = 0.05         # Keeps solved demos practiced against forgetting (RFCL uses 1e-6)
    unsolved_demo_floor: float = 0.25       # Floor for unsolved (~solved) demos so near-zero demos never starve before reaching/confirming t=0
    suffix_replay_frac: float = 0.25        # Fraction of reverse starts drawn uniformly across solved suffix [start_step, L-1]
    forward_start_frac: float = 0.05        # Begin blending forward openings once >=5% demos reach t=0
    forward_max_share: float = 0.80         # At 100% demos at t=0, 80% forward openings + 20% demo replay
    fwd_deque_len: int = 20                 # StoneT2000/rfcl forward_curriculum.py:74
    jump_rfcl: bool = False                 # AIMD exponential jump step on smooth advances + two-sided binary search on cliffs
    max_jump_mult: int = 4                  # Max jump multiplier when jump_rfcl=True (1->2->4; caps single jump to ~2s)
    probe_teleport: bool = False            # Allocate probe_frac of reverse starts to earlier probes; rate-gated teleport
    probe_frac: float = 0.05                # Fraction of reverse starts used for earlier-position probes (must be in [0, 1))
    probe_min_wins: int = 2                 # Min wins at <= target (with win_rate >= advance_thresh) required to teleport
    shared_frontier: bool = False           # Opt-in shared normalized frontier global_tau in [0, 1] pooled across all demos via scene_adr.decide_sprt + FIFO start-cohort release
    openings_only: bool = False             # Opt-in pure openings-only ablation (0% reverse demo-state resets; 100% forward draws from opening_rows)
    curriculum_mode: str = "per_demo"       # "per_demo" (unchanged) or "bucketed_goldilocks" (module docstring)
    max_buckets: int = 64                   # bucketed_goldilocks: K = min(N_demos, max_buckets) (N <= 64: one demo each)
    goldilocks_floor: float = 0.05          # bucketed_goldilocks: bucket weight max(eff_frac * (p(1-p) + floor), floor)
    goldilocks_unsolved_frac: float = 0.35  # bucketed_goldilocks: eff_frac = 0 if solved else max(frac_left, this)
    forward_min_share: float = 0.0          # bucketed_goldilocks: forward share floor (module docstring)


def count_rfcl_demos(T: Dict[str, torch.Tensor]) -> int:
    """Count distinct seed demonstrations in a mainline table.npz dict (identical filter to PerDemoRFCLCurriculum)."""
    if "gapdemo" in T:
        gd = T["gapdemo"].detach().long().cpu()
        return int(torch.unique(gd[gd >= 0]).numel())
    ep = T["ep"].detach().long().cpu()
    seed = T["seed"].detach().bool().cpu()
    return int(torch.unique(ep[seed]).numel())


class PerDemoRFCLCurriculum:
    """Task-agnostic GPU-batched Reverse-Forward Curriculum over mainline table.npz tensors."""

    # Geometric start-step sampler K from StoneT2000/rfcl @ 7bd660f curriculum.py:269
    GEOM_PROBS = (0.5, 0.25, 0.125, 0.0625, 0.0625)

    def __init__(
        self,
        T: Dict[str, torch.Tensor],
        device: torch.device | str,
        cfg: Optional[RFCLCurriculumConfig] = None,
        seed: int = 0,
        control_dt: float = 1.0 / 30.0,
        allowed_demo_ids: Optional[Any] = None,
        allowed_opening_rows: Optional[Any] = None,
    ):
        self.cfg = cfg or RFCLCurriculumConfig()
        if int(self.cfg.per_demo_buffer_size) < 1:
            raise ValueError(f"per_demo_buffer_size must be >= 1, got {self.cfg.per_demo_buffer_size}")
        if int(self.cfg.max_jump_mult) < 1:
            raise ValueError(f"max_jump_mult must be >= 1, got {self.cfg.max_jump_mult}")
        if not (0.0 <= float(self.cfg.probe_frac) < 1.0):
            raise ValueError(f"probe_frac must be in [0, 1), got {self.cfg.probe_frac}")
        if int(self.cfg.probe_min_wins) < 1:
            raise ValueError(f"probe_min_wins must be >= 1, got {self.cfg.probe_min_wins}")
        if not (0.0 < float(np.float32(self.cfg.solved_demo_floor)) <= 1.0):
            raise ValueError(f"solved_demo_floor must be positive in float32 and <= 1, got {self.cfg.solved_demo_floor}")
        if not (0.0 < float(np.float32(self.cfg.unsolved_demo_floor)) <= 1.0):
            raise ValueError(f"unsolved_demo_floor must be positive in float32 and <= 1, got {self.cfg.unsolved_demo_floor}")
        self.device = torch.device(device)
        self.control_dt = max(float(control_dt), 1e-6)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed) + 17)

        n_rows = len(T["tau"])
        tau_np = T["tau"].detach().float().cpu().numpy()

        # Identify seed demo rows and demo IDs (works for both gapdemo-indexed and ep-indexed tables)
        if "gapdemo" in T:
            gd_np = T["gapdemo"].detach().long().cpu().numpy()
            demo_mask = gd_np >= 0
            ep_np = gd_np
            open_mask = gd_np < 0
        else:
            demo_mask = T["seed"].detach().bool().cpu().numpy()
            ep_np = T["ep"].detach().long().cpu().numpy()
            open_mask = (~demo_mask) | (tau_np <= 1e-9)

        if allowed_demo_ids is not None:
            allow_d = np.asarray(allowed_demo_ids, dtype=np.int64).reshape(-1)
            demo_mask = demo_mask & np.isin(ep_np, allow_d)

        demo_idx = np.flatnonzero(demo_mask)
        assert len(demo_idx) > 0, "table.npz has zero seed demo rows for RFCL curriculum"

        # Sort demo rows by (demo_id, tau ascending) so place 0 = opening, place L-1 = success onset
        order = np.lexsort((tau_np[demo_idx], ep_np[demo_idx]))
        sorted_rows = demo_idx[order]
        sorted_eps = ep_np[sorted_rows]
        first = np.r_[True, sorted_eps[1:] != sorted_eps[:-1]]
        starts = np.flatnonzero(first)
        lengths = np.diff(np.r_[starts, len(sorted_rows)])

        self.num_demos = len(lengths)
        self.order = torch.as_tensor(sorted_rows, dtype=torch.long, device=self.device)
        self.demo_start = torch.as_tensor(starts, dtype=torch.long, device=self.device)
        self.demo_len = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        self._demo_len_np = lengths.astype(np.int64, copy=True)

        # Reverse mapping: table row -> (demo index d, step position p in 0..L_d-1)
        self.demo_of = torch.full((n_rows,), -1, dtype=torch.long, device=self.device)
        self.place_of = torch.full((n_rows,), -1, dtype=torch.long, device=self.device)
        d_ids = torch.as_tensor(np.cumsum(first) - 1, dtype=torch.long, device=self.device)
        self.demo_of[self.order] = d_ids
        self.place_of[self.order] = torch.arange(len(sorted_rows), device=self.device) - self.demo_start[d_ids]

        # Per-demo adaptive reverse step size aligned to real physical control time (~0.5s cap = reverse_step_max ctrl steps):
        # uses floor so subsampled tables (e.g. 4x subsampling) never exceed reverse_step_max real control steps!
        ctrl_steps = _extract_demo_real_ctrl_steps(T, sorted_rows, starts, lengths, control_dt=self.control_dt)
        ctrl_per_row = np.maximum(ctrl_steps / np.maximum(lengths.astype(np.float64), 1.0), 1.0)
        max_rows = np.maximum(1, np.floor(float(self.cfg.reverse_step_max) / ctrl_per_row + 1e-9).astype(np.int64))
        min_rows = np.minimum(int(self.cfg.reverse_step_min), max_rows)
        raw_rows = np.round(lengths * self.cfg.reverse_step_frac).astype(np.int64)
        step_sizes = np.clip(raw_rows, min_rows, max_rows)
        self.step_size = torch.as_tensor(step_sizes, dtype=torch.long, device=self.device)
        self._step_size_np = step_sizes.astype(np.int64, copy=True)
        # Geometric tail spacing covers the previously solved reverse step cleanly
        self.geom_unit = torch.clamp(self.step_size // 4, min=1)
        self.geom_probs = torch.tensor(self.GEOM_PROBS, dtype=torch.float32, device=self.device)

        # Per-demo frontier state (initialized at L_d - 1: success onset, tau=1.0)
        m = int(self.cfg.per_demo_buffer_size)
        self.start_step = (self.demo_len - 1).clone()
        self.frontier_gen = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.solved = torch.zeros(self.num_demos, dtype=torch.bool, device=self.device)
        self.backed_off = torch.zeros(self.num_demos, dtype=torch.bool, device=self.device)
        self.backoff_next_step = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.jump_mult = torch.ones(self.num_demos, dtype=torch.long, device=self.device)
        self.last_was_jump = torch.zeros(self.num_demos, dtype=torch.bool, device=self.device)
        self.last_advance_delta = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.bisect_fail_pos = torch.full((self.num_demos,), -1, dtype=torch.long, device=self.device)
        self.probe_floor = torch.full((self.num_demos,), -1, dtype=torch.long, device=self.device)
        self.probe_hist_pos = torch.full((self.num_demos, m), -1, dtype=torch.long, device=self.device)
        self.probe_hist_won = torch.zeros((self.num_demos, m), dtype=torch.float32, device=self.device)
        self.probe_hist_cnt = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.probe_hist_ptr = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.buf = torch.zeros((self.num_demos, m), dtype=torch.float32, device=self.device)
        self.buf_cnt = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.buf_ptr = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.fail_windows = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)
        self.win_eval_cnt = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)

        # Opening rows for Forward Curriculum (reusing instances/demostart_curriculum/api/rfcl.py)
        if allowed_opening_rows is not None:
            open_idx = np.asarray(allowed_opening_rows, dtype=np.int64).reshape(-1)
        else:
            open_idx = np.flatnonzero(open_mask)
        if len(open_idx) == 0:
            # Fallback to demo t=0 rows if table contains no separate openings
            open_idx = sorted_rows[starts]
        self.opening_rows = torch.as_tensor(open_idx, dtype=torch.long, device=self.device)
        self.row_to_open = torch.full((n_rows,), -1, dtype=torch.long, device=self.device)
        self.row_to_open[self.opening_rows] = torch.arange(len(open_idx), dtype=torch.long, device=self.device)

        self.fwd_rec = torch.zeros((len(open_idx), self.cfg.fwd_deque_len), dtype=torch.float32, device=self.device)
        self.fwd_score = torch.full((len(open_idx),), 2.0, dtype=torch.float32, device=self.device)
        self.fwd_stale = torch.zeros(len(open_idx), dtype=torch.float32, device=self.device)

        # Metadata from the latest draw(n) call (read by attach_rfcl_to_skill to tag per-world source, generation & cohort)
        self._last_draw_src: Optional[torch.Tensor] = None
        self._last_draw_gen: Optional[torch.Tensor] = None
        self._last_draw_coh: Optional[torch.Tensor] = None

        # Opt-in shared normalized frontier state (pooled across all demos via scene_adr.decide_sprt + FIFO start-cohort release)
        denom_tau = np.maximum(self._demo_len_np.astype(np.float64) - 1.0, 1.0)
        # Defensive clamp [1e-4, 0.25] guards degenerate synthetic tables; normal task medians are ~0.015
        self._shared_step_tau: float = float(np.clip(np.median(self._step_size_np.astype(np.float64) / denom_tau), 1e-4, 0.25))
        self.global_tau: float = 1.0
        self.global_gen: int = 0
        self.shared_zero_confirmed: bool = False
        self.shared_wins: int = 0
        self.shared_cnt: int = 0
        self._shared_last_fwr: Optional[float] = None
        self.shared_jump_mult: int = 1
        self.shared_last_was_jump: bool = False
        self.shared_last_advance_delta: float = 0.0
        self.shared_backed_off: bool = False
        self.shared_backoff_next_step: float = 0.0
        self.shared_bisect_fail_tau: float = -1.0
        self._shared_cohort_tracking: bool = False
        self._shared_coh_seq: int = 0
        self._shared_coh_head: int = 0
        self._shared_draw_tick: int = 0
        self._shared_gen_start_tick: int = 0
        self.shared_last_decision_draws: int = 0
        self.shared_last_coh_wait_draws: int = 0
        # Map coh_id -> [pending_count, gen, wins, valid_cnt, created_draw_tick]
        self._shared_cohorts: Dict[int, List[int]] = {}
        self._pend_shared_coh: List[tuple[int, int, int, int]] = []
        # Optional Certified-RFCL milestone floor clamping (default 0.0 / allow_forward=True -> zero effect on non-CBC)
        self._min_tau_floor: float = 0.0
        self._allow_forward: bool = True
        self._min_start_step_np: np.ndarray = np.zeros(self.num_demos, dtype=np.int64)
        self._min_start_step: torch.Tensor = torch.zeros(self.num_demos, dtype=torch.long, device=self.device)

        if self.cfg.curriculum_mode not in CURRICULUM_MODES:
            raise ValueError(f"curriculum_mode must be one of {CURRICULUM_MODES}, got {self.cfg.curriculum_mode!r}")
        if self._bucketed:
            self._init_buckets()

        if self.cfg.shared_frontier:
            self._sync_shared_start_step()
        if self.cfg.openings_only:
            self.start_step.zero_()
            self.solved.fill_(True)
            self.global_tau = 0.0
            self.shared_zero_confirmed = True

        # Pending local outcomes and forward draws for bit-exact multi-GPU DDP sync
        self._pend_k: List[torch.Tensor] = []
        self._pend_w: List[torch.Tensor] = []
        self._pend_src: List[torch.Tensor] = []
        self._pend_gen: List[torch.Tensor] = []
        self._pend_seq: List[torch.Tensor] = []
        self._pend_fwd_j: List[torch.Tensor] = []
        self._pend_fwd_seq: List[torch.Tensor] = []
        self._record_seq = 0
        self._fwd_draw_seq = 0
        self.total_episodes = 0
        self.total_advances = 0
        self.total_backoffs = 0
        self.total_teleports = 0

    @property
    def _bucketed(self) -> bool:
        return self.cfg.curriculum_mode == "bucketed_goldilocks"

    def _is_ddp(self) -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _init_buckets(self) -> None:
        """Partition demos into K = min(N, max_buckets) length-quantile buckets; the shortest demo leads each one."""
        cfg = self.cfg
        if cfg.shared_frontier or cfg.openings_only:
            raise ValueError("curriculum_mode='bucketed_goldilocks' excludes shared_frontier and openings_only")
        if not (cfg.jump_rfcl and cfg.probe_teleport):
            raise ValueError("curriculum_mode='bucketed_goldilocks' requires jump_rfcl=True and probe_teleport=True")
        if int(cfg.max_buckets) < 1:
            raise ValueError(f"max_buckets must be >= 1, got {cfg.max_buckets}")
        for name in ("goldilocks_floor", "goldilocks_unsolved_frac", "forward_min_share"):
            v = float(getattr(cfg, name))
            lo_ok = v >= 0.0 if name == "forward_min_share" else v > 0.0
            if not (math.isfinite(v) and lo_ok and v <= 1.0):
                raise ValueError(f"{name} must be finite in {'[0' if name == 'forward_min_share' else '(0'}, 1], got {v}")
        n = self.num_demos
        lens = self._demo_len_np
        order = np.lexsort((np.arange(n), lens))
        groups = np.array_split(order, min(n, int(cfg.max_buckets)))
        leader_of = np.empty(n, dtype=np.int64)
        bucket_of = np.empty(n, dtype=np.int64)
        for b, g in enumerate(groups):
            leader_of[g] = g[0]
            bucket_of[g] = b
        dev = self.device
        self.num_buckets = len(groups)
        self.bucket_of = torch.as_tensor(bucket_of, dtype=torch.long, device=dev)
        self._bucket_leader_of = torch.as_tensor(leader_of, dtype=torch.long, device=dev)
        self._bucket_leaders = torch.as_tensor([int(g[0]) for g in groups], dtype=torch.long, device=dev)
        self._bucket_members = torch.as_tensor(order, dtype=torch.long, device=dev)
        sizes = np.array([len(g) for g in groups], dtype=np.int64)
        self._bucket_size = torch.as_tensor(sizes, dtype=torch.long, device=dev)
        self._bucket_first = torch.as_tensor(np.r_[0, np.cumsum(sizes)[:-1]], dtype=torch.long, device=dev)
        ratio = (lens - 1).astype(np.float64) / np.maximum(lens[leader_of] - 1, 1).astype(np.float64)
        self._bucket_ratio = torch.as_tensor(ratio, dtype=torch.float64, device=dev)
        self._mirror_buckets()

    def _to_member(self, x: torch.Tensor) -> torch.Tensor:
        """Leader-grid positions (indexed per demo) -> each demo's own row grid (injective: ratio >= 1)."""
        y = torch.round(x.double() * self._bucket_ratio).long()
        return torch.minimum(y.clamp(min=0), self.demo_len - 1)

    @torch.no_grad()
    def _mirror_buckets(self) -> None:
        """Copy each bucket leader's authoritative frontier state onto its members (positions mapped to their grid)."""
        lo = self._bucket_leader_of
        for t in (
            self.frontier_gen, self.solved, self.backed_off, self.backoff_next_step, self.jump_mult,
            self.last_was_jump, self.last_advance_delta, self.buf, self.buf_cnt, self.buf_ptr,
            self.fail_windows, self.win_eval_cnt,
        ):
            t.copy_(t[lo])
        self.start_step.copy_(self._to_member(self.start_step[lo]))
        for t in (self.probe_floor, self.bisect_fail_pos):
            v = t[lo]
            t.copy_(torch.where(v >= 0, self._to_member(v), v))

    def _to_leader(self, did: torch.Tensor, place: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map demo outcomes (did, place) onto their bucket leader's grid: the member's frontier -> the leader's, a
        later row -> past the frontier (ignored), an earlier row -> its leader position strictly below the frontier."""
        lead = self._bucket_leader_of[did]
        s_d = self.start_step[did]
        s_l = self.start_step[lead]
        back = torch.round(place.double() / self._bucket_ratio[did]).long()
        p_l = torch.where(place == s_d, s_l, torch.where(place > s_d, s_l + 1, torch.minimum(back, s_l - 1)))
        return lead, p_l

    @torch.no_grad()
    def bucket_weights(self, n: int) -> torch.Tensor:
        """(n, K) Thompson-Goldilocks bucket weights, one independent posterior draw per reset."""
        lead = self._bucket_leaders
        m = int(self.buf.shape[1])
        cnt = self.buf_cnt[lead].clamp(0, m)
        wins = torch.minimum(self.buf[lead].sum(dim=1).round().long().clamp(min=0), cnt)
        k = int(lead.numel())
        # Beta(1 + w, 1 + c - w) == (w + 1)-th smallest of c + 1 iid U(0, 1) (order statistics; exact for integers)
        u = torch.rand((n, k, m + 1), generator=self.gen, device=self.device)
        slot = torch.arange(m + 1, device=self.device)
        u = torch.where(slot[None, None, :] <= cnt[None, :, None], u, torch.full_like(u, 2.0))
        p = u.sort(dim=-1).values.gather(-1, wins[None, :, None].expand(n, k, 1)).squeeze(-1)
        frac_left = self.start_step[lead].float() / self.demo_len[lead].float().clamp(min=1.0)
        eff_frac = torch.where(
            self.solved[lead], torch.zeros_like(frac_left), frac_left.clamp(min=float(self.cfg.goldilocks_unsolved_frac))
        )
        floor = float(self.cfg.goldilocks_floor)
        return torch.clamp_min(eff_frac[None, :] * (p * (1.0 - p) + floor), floor)

    @torch.no_grad()
    def _draw_bucketed_demos(self, n: int) -> torch.Tensor:
        """Pick a bucket per reset by Thompson-Goldilocks weight, then a member demo uniformly within it."""
        b = torch.multinomial(self.bucket_weights(n), 1, replacement=True, generator=self.gen).squeeze(1)
        size = self._bucket_size[b]
        off = (torch.rand(n, generator=self.gen, device=self.device) * size.float()).long()
        return self._bucket_members[self._bucket_first[b] + torch.minimum(off, size - 1)]

    def _sync_shared_start_step(self) -> None:
        """Keep per-demo start_step[d] = round(global_tau * (L_d - 1)) and frontier_gen in lockstep."""
        if self.global_tau <= 1e-9:
            self.global_tau = 0.0
            self.start_step.zero_()
        else:
            self.global_tau = float(min(1.0, max(0.0, self.global_tau)))
            max_s = np.maximum(self._demo_len_np - 1, 0)
            ss = np.clip(np.rint(self.global_tau * max_s).astype(np.int64), 0, max_s)
            self.start_step.copy_(torch.as_tensor(ss, dtype=torch.long, device=self.device))
        self.frontier_gen.fill_(int(self.global_gen))

    def _clear_shared_cohorts(self) -> None:
        self._shared_cohorts.clear()
        self._shared_coh_head = self._shared_coh_seq

    def drop_shared_cohort(self, coh: Optional[torch.Tensor], ep_gen: Optional[torch.Tensor] = None) -> None:
        """Decrement pending counts for dropped/guided/preempted worlds so FIFO start-cohorts never deadlock."""
        if not self.cfg.shared_frontier or not self._shared_cohorts or coh is None or len(coh) == 0:
            return
        coh_np = coh.detach().long().cpu().numpy().tolist()
        gen_np = ep_gen.detach().long().cpu().numpy().tolist() if ep_gen is not None else None
        for idx_i, c_i in enumerate(coh_np):
            if c_i < 0:
                continue
            entry = self._shared_cohorts.get(c_i)
            if entry is None:
                continue
            if gen_np is not None and gen_np[idx_i] >= 0 and gen_np[idx_i] != entry[1]:
                continue
            entry[0] = max(0, entry[0] - 1)
        self._flush_ready_shared_cohorts()

    def _flush_ready_shared_cohorts(self) -> None:
        """Release completed start-cohorts in strict FIFO order and judge whole cohorts atomically."""
        if not self._shared_cohorts:
            self._shared_coh_head = self._shared_coh_seq
            return
        while self._shared_coh_head < self._shared_coh_seq:
            cid = self._shared_coh_head
            entry = self._shared_cohorts.get(cid)
            if entry is None:
                self._shared_coh_head += 1
                continue
            if entry[1] != self.global_gen:
                self._shared_cohorts.pop(cid, None)
                self._shared_coh_head += 1
                continue
            if entry[0] > 0:
                break
            self._shared_cohorts.pop(cid, None)
            self._shared_coh_head += 1
            c_wins, c_cnt, c_gen, c_tick = entry[2], entry[3], entry[1], entry[4]
            if c_cnt <= 0:
                continue
            self.shared_last_coh_wait_draws = max(0, int(self._shared_draw_tick - c_tick))
            if self._is_ddp():
                self._pend_shared_coh.append((c_wins, c_cnt, c_gen, self._record_seq))
                self._record_seq += 1
            else:
                self._apply_shared_cohort_batch(c_wins, c_cnt, c_gen)

    def set_milestone_floor(self, min_tau: float, *, allow_forward: bool = True) -> None:
        """Clamp reverse frontier advancement at normalized milestone floor `min_tau` and gate forward openings."""
        mt = float(np.clip(float(min_tau), 0.0, 1.0))
        self._min_tau_floor = mt
        self._allow_forward = bool(allow_forward)
        max_pos = np.maximum(self._demo_len_np - 1, 0)
        if mt <= 1e-9:
            self._min_start_step_np = np.zeros(self.num_demos, dtype=np.int64)
        else:
            self._min_start_step_np = np.minimum(
                max_pos,
                np.ceil(mt * max_pos.astype(np.float64) - 1e-12).astype(np.int64),
            )
        self._min_start_step = torch.as_tensor(self._min_start_step_np, dtype=torch.long, device=self.device)

    def milestone_floor_reached(self, *, frac_demos: float = 0.5) -> bool:
        """Return True once the reverse frontier has reached the active milestone floor (exact integer check for per-demo)."""
        if self.cfg.shared_frontier:
            return float(self.global_tau) <= float(self._min_tau_floor) + 1e-6
        at_floor = (self.start_step <= self._min_start_step).float().mean().item()
        return float(at_floor) >= float(frac_demos)

    def forward_share(self) -> float:
        """Fraction of starts allocated to RFCL forward curriculum over opening rows."""
        if not self._allow_forward:
            return 0.0
        if self.cfg.openings_only:
            return 1.0 if len(self.opening_rows) > 0 else 0.0
        if self.cfg.shared_frontier:
            if self.shared_zero_confirmed and self.global_tau <= 1e-9 and len(self.opening_rows) > 0:
                return float(self.cfg.forward_max_share)
            return 0.0
        if self._bucketed:
            if len(self.opening_rows) == 0:
                return 0.0
            frac_zero_b = float((self.start_step[self._bucket_leaders] == 0).float().mean().item())
            if frac_zero_b < 0.05:
                return float(self.cfg.forward_min_share)
            ramp = float(self.cfg.forward_max_share) * min(1.0, frac_zero_b / 0.75)
            return max(float(self.cfg.forward_min_share), ramp)
        frac_zero = float((self.start_step == 0).float().mean().item())
        if frac_zero < self.cfg.forward_start_frac:
            return 0.0
        return min(self.cfg.forward_max_share, self.cfg.forward_max_share * frac_zero)

    @torch.no_grad()
    def draw(self, n: int) -> torch.Tensor:
        """Draw n row indices from table.npz according to per-demo RFCL reverse + forward curriculum."""
        n = int(n)
        if n <= 0:
            self._last_draw_src = torch.empty(0, dtype=torch.int8, device=self.device)
            self._last_draw_gen = torch.empty(0, dtype=torch.long, device=self.device)
            self._last_draw_coh = torch.empty(0, dtype=torch.long, device=self.device) if self.cfg.shared_frontier else None
            return torch.empty(0, dtype=torch.long, device=self.device)

        f_share = self.forward_share()
        n_fwd = int(round(n * f_share)) if len(self.opening_rows) > 0 else 0
        n_rev = n - n_fwd

        parts: List[torch.Tensor] = []
        src_parts: List[torch.Tensor] = []
        gen_parts: List[torch.Tensor] = []
        coh_parts: List[torch.Tensor] = []

        if n_rev > 0:
            if self.cfg.shared_frontier:
                d = torch.randint(0, self.num_demos, (n_rev,), generator=self.gen, device=self.device)
            elif self._bucketed:
                frac_left = self.start_step.float() / self.demo_len.float().clamp(min=1.0)
                d = self._draw_bucketed_demos(n_rev)
            else:
                # Demo density proportional to t_i / T_i: only already-solved demos drop to solved_demo_floor;
                # unsolved demos keep unsolved_demo_floor so near-zero demos never starve before reaching/confirming t=0.
                frac_left = self.start_step.float() / self.demo_len.float().clamp(min=1.0)
                demo_floor = torch.where(
                    self.solved,
                    torch.full_like(frac_left, float(self.cfg.solved_demo_floor)),
                    torch.full_like(frac_left, float(self.cfg.unsolved_demo_floor)),
                )
                demo_w = torch.maximum(frac_left, demo_floor)
                d = torch.multinomial(demo_w, n_rev, replacement=True, generator=self.gen)

            # Within-demo start sampler:
            #   (1 - suffix_replay_frac) at frontier + geometric tail K (drives frontier backward),
            #   suffix_replay_frac uniformly across already-solved suffix [start_step[d], L_d - 1]
            #   (anchors long-horizon TD targets & prevents catastrophic forgetting; ignored by record() for advance).
            g_off = torch.multinomial(self.geom_probs, n_rev, replacement=True, generator=self.gen)
            pos = (self.start_step[d] + g_off * self.geom_unit[d]).minimum(self.demo_len[d] - 1)
            suf_f = float(self.cfg.suffix_replay_frac)
            use_suf = torch.zeros(n_rev, dtype=torch.bool, device=self.device)
            if suf_f > 0.0:
                use_suf = torch.rand(n_rev, generator=self.gen, device=self.device) < suf_f
                if bool(use_suf.any()):
                    span = (self.demo_len[d] - self.start_step[d]).clamp(min=1).float()
                    u_off = (torch.rand(n_rev, generator=self.gen, device=self.device) * span).long()
                    suf_pos = (self.start_step[d] + u_off).minimum(self.demo_len[d] - 1)
                    pos = torch.where(use_suf, suf_pos, pos)
            rev_rows = self.order[self.demo_start[d] + pos]
            rev_src = torch.full((n_rev,), SRC_MAIN, dtype=torch.int8, device=self.device)
            rev_gen = self.frontier_gen[d]
            if self.cfg.shared_frontier:
                self._shared_draw_tick += 1
                rev_coh = torch.full((n_rev,), -1, dtype=torch.long, device=self.device)
                if self._shared_cohort_tracking:
                    is_front = (pos == self.start_step[d]) & (~use_suf)
                    n_front = int(is_front.sum().item())
                    if n_front > 0:
                        cid = self._shared_coh_seq
                        self._shared_coh_seq += 1
                        self._shared_cohorts[cid] = [n_front, int(self.global_gen), 0, 0, int(self._shared_draw_tick)]
                        rev_coh = torch.where(
                            is_front,
                            torch.full((n_rev,), cid, dtype=torch.long, device=self.device),
                            rev_coh,
                        )
                coh_parts.append(rev_coh)

            # Optional cross-demo frontier probes (disabled under shared_frontier; zero extra host syncs)
            probe_f = float(self.cfg.probe_frac) if (self.cfg.probe_teleport and not self.cfg.shared_frontier) else 0.0
            if probe_f > 0.0:
                probe_eligible = (self.start_step > self._min_start_step) & (~self.backed_off)
                has_elig = probe_eligible.any()  # 0-D device tensor (no host sync)
                probe_w = torch.where(
                    has_elig,
                    torch.where(
                        probe_eligible,
                        frac_left.clamp(min=float(self.cfg.unsolved_demo_floor)),
                        torch.zeros_like(frac_left),
                    ),
                    torch.ones_like(frac_left),
                )
                dp = torch.multinomial(probe_w, n_rev, replacement=True, generator=self.gen)
                s_p = self.start_step[dp]
                min_s_p = self._min_start_step[dp]
                ss_p = self.step_size[dp]
                len_p = self.demo_len[dp]

                # 3-way probe targets (all strictly < start_step[dp] and >= min_start_step[dp]):
                #   50%: local leap ahead (s - 4 * step_size)
                #   25%: midpoint (s // 2)
                #   25%: cross-demo transfer (0 if any demo near 0, else aligned to leading demo frontier)
                p_near = torch.maximum(min_s_p, s_p - 4 * ss_p)
                p_mid = torch.maximum(min_s_p, s_p // 2)
                all_frac = self.start_step.float() / (self.demo_len.float() - 1.0).clamp(min=1.0)
                min_frac_t = all_frac.min()  # 0-D device tensor (no host sync)
                p_leader = torch.maximum(min_s_p, torch.floor(min_frac_t * (len_p.float() - 1.0)).long().clamp(min=0))
                p_xfer = torch.where(
                    min_frac_t < 0.1,
                    min_s_p,
                    torch.where(p_leader < s_p, p_leader, p_near),
                )

                u_mode = torch.rand(n_rev, generator=self.gen, device=self.device)
                p_pos = torch.where(u_mode < 0.5, p_near, torch.where(u_mode < 0.75, p_mid, p_xfer))
                p_pos = torch.maximum(min_s_p, torch.minimum(p_pos, (s_p - 1).clamp(min=0)))
                # Respect known cliff floor: if p_pos <= probe_floor[dp], clamp above probe_floor when possible
                pf_p = self.probe_floor[dp]
                above_pf = (pf_p + 1).clamp(max=s_p - 1)
                has_room = (pf_p >= 0) & (pf_p + 1 < s_p)
                p_pos = torch.where(has_room & (p_pos <= pf_p), above_pf, p_pos)
                probe_valid = has_elig & ((pf_p < 0) | (p_pos > pf_p)) & (p_pos < s_p) & (p_pos >= min_s_p)
                probe_rows = self.order[self.demo_start[dp] + p_pos]

                use_probe = (torch.rand(n_rev, generator=self.gen, device=self.device) < probe_f) & probe_valid
                rev_rows = torch.where(use_probe, probe_rows, rev_rows)
                rev_src = torch.where(use_probe, torch.full_like(rev_src, SRC_PROBE), rev_src)
                rev_gen = torch.where(use_probe, self.frontier_gen[dp], rev_gen)

            parts.append(rev_rows)
            src_parts.append(rev_src)
            gen_parts.append(rev_gen)

        if n_fwd > 0:
            if self._is_ddp():
                # Defer fwd_stale mutation until sync() so all DDP ranks apply identical staleness transitions!
                w_fwd = api_rfcl.weights(self.fwd_score, self.fwd_stale)
                j = torch.multinomial(w_fwd, n_fwd, replacement=True, generator=self.gen)
                self._pend_fwd_j.append(j.detach().clone())
                self._pend_fwd_seq.append(torch.full((n_fwd,), self._fwd_draw_seq, dtype=torch.long, device=self.device))
                self._fwd_draw_seq += 1
            else:
                j, self.fwd_stale = api_rfcl.draw(self.fwd_score, self.fwd_stale, n_fwd, self.gen)
            parts.append(self.opening_rows[j])
            src_parts.append(torch.full((n_fwd,), SRC_FORWARD, dtype=torch.int8, device=self.device))
            gen_parts.append(torch.full((n_fwd,), -1, dtype=torch.long, device=self.device))
            if self.cfg.shared_frontier:
                coh_parts.append(torch.full((n_fwd,), -1, dtype=torch.long, device=self.device))

        if len(parts) == 1:
            self._last_draw_src = src_parts[0]
            self._last_draw_gen = gen_parts[0]
            self._last_draw_coh = coh_parts[0] if coh_parts else None
            return parts[0]
        out = torch.cat(parts, dim=0)
        out_src = torch.cat(src_parts, dim=0)
        out_gen = torch.cat(gen_parts, dim=0)
        perm = torch.randperm(len(out), generator=self.gen, device=self.device)
        self._last_draw_src = out_src[perm]
        self._last_draw_gen = out_gen[perm]
        self._last_draw_coh = torch.cat(coh_parts, dim=0)[perm] if coh_parts else None
        return out[perm]

    @torch.no_grad()
    def record(
        self,
        k: torch.Tensor,
        won: torch.Tensor,
        _from_sync: bool = False,
        src: Optional[torch.Tensor] = None,
        ep_gen: Optional[torch.Tensor] = None,
        ep_coh: Optional[torch.Tensor] = None,
    ) -> None:
        """Record ended episode outcomes (row k, bool won, optional draw src, frontier gen & shared cohort id)."""
        if len(k) == 0:
            return
        k = k.to(self.device).long()
        won_b = won.to(self.device).bool()
        src_t = (
            src.to(self.device).long()
            if src is not None
            else torch.full((len(k),), SRC_UNSPEC, dtype=torch.long, device=self.device)
        )
        gen_t = (
            ep_gen.to(self.device).long()
            if ep_gen is not None
            else torch.full((len(k),), -1, dtype=torch.long, device=self.device)
        )
        coh_t = ep_coh.to(self.device).long() if ep_coh is not None else None
        valid = (k >= 0) & (k < len(self.demo_of))
        if not bool(valid.all()):
            if coh_t is not None and bool((~valid).any()):
                self.drop_shared_cohort(coh_t[~valid], gen_t[~valid])
            k = k[valid]
            won_b = won_b[valid]
            src_t = src_t[valid]
            gen_t = gen_t[valid]
            if coh_t is not None:
                coh_t = coh_t[valid]
            if len(k) == 0:
                return

        if self.cfg.shared_frontier and not _from_sync and coh_t is not None and self._shared_cohorts:
            in_coh = coh_t >= 0
            if bool(in_coh.any()):
                k_in = k[in_coh]
                w_in = won_b[in_coh]
                s_in = src_t[in_coh]
                g_in = gen_t[in_coh]
                did_in = self.demo_of[k_in]
                pl_in = self.place_of[k_in]
                ss_in = self.start_step[did_in.clamp(min=0)]
                ok_front = (
                    (did_in >= 0)
                    & (pl_in <= ss_in)
                    & (s_in != SRC_FORWARD)
                    & (s_in != SRC_ADR_UNI)
                    & (s_in != SRC_PROBE)
                )
                c_ids, c_ok, c_w, c_g = torch.stack(
                    [
                        coh_t[in_coh].to(torch.int64),
                        ok_front.to(torch.int64),
                        w_in.to(torch.int64),
                        g_in.to(torch.int64),
                    ],
                    dim=0,
                ).cpu().tolist()
                self.total_episodes += len(c_ids)
                for cid, ok_f, wi, gi in zip(c_ids, c_ok, c_w, c_g):
                    entry = self._shared_cohorts.get(cid)
                    if entry is None:
                        continue
                    if gi >= 0 and gi != entry[1]:
                        continue
                    entry[0] = max(0, entry[0] - 1)
                    if ok_f:
                        entry[3] += 1
                        if wi:
                            entry[2] += 1
                self._flush_ready_shared_cohorts()
            keep_direct = ~in_coh
            if not bool(keep_direct.any()):
                return
            k = k[keep_direct]
            won_b = won_b[keep_direct]
            src_t = src_t[keep_direct]
            gen_t = gen_t[keep_direct]

        if not _from_sync and self._is_ddp():
            seq_t = torch.full((len(k),), self._record_seq, dtype=torch.long, device=self.device)
            self._record_seq += 1
            self._pend_k.append(k.detach().clone())
            self._pend_w.append(won_b.detach().clone())
            self._pend_src.append(src_t.detach().clone())
            self._pend_gen.append(gen_t.detach().clone())
            self._pend_seq.append(seq_t)
            return  # Defer applying until sync() so all ranks process the exact same global order!

        self._apply_outcomes(k, won_b, src_t, gen_t)

    @torch.no_grad()
    def _apply_outcomes(
        self,
        k: torch.Tensor,
        won_b: torch.Tensor,
        src_t: Optional[torch.Tensor] = None,
        gen_t: Optional[torch.Tensor] = None,
    ) -> None:
        self.total_episodes += int(len(k))
        if src_t is None:
            src_t = torch.full((len(k),), SRC_UNSPEC, dtype=torch.long, device=self.device)
        if gen_t is None:
            gen_t = torch.full((len(k),), -1, dtype=torch.long, device=self.device)

        did = self.demo_of[k]
        is_demo = did >= 0

        # 1. Forward opening rows -> reuse instances/demostart_curriculum/api/rfcl.py
        #    Probe outcomes (SRC_PROBE, or unspecified p < start_step when probe_teleport=True) MUST NOT
        #    update forward scores even when opening_rows falls back to demo start rows!
        oid = self.row_to_open[k]
        is_open = oid >= 0
        has_open, has_demo = torch.stack([is_open.any(), is_demo.any()]).tolist()
        if has_open:
            not_probe = (src_t != SRC_PROBE) & (src_t != SRC_ADR_UNI)
            if self.cfg.probe_teleport:
                unspec_demo = (src_t == SRC_UNSPEC) & is_demo
                if bool(unspec_demo.any()):
                    p_all = self.place_of[k]
                    s_all = self.start_step[did.clamp(min=0)]
                    not_probe = not_probe & (~(unspec_demo & (p_all < s_all)))
            is_open = is_open & not_probe
            if bool(is_open.any()):
                oj = oid[is_open]
                ow = won_b[is_open].float()
                api_rfcl.record(self.fwd_rec, oj, ow)
                self.fwd_score = api_rfcl.score(self.fwd_rec)

        # 2. Reverse demo rows -> settle sequentially in NumPy for exact batch-arrival invariance & bit-exact DDP!
        if not has_demo:
            return
        demo_idx = is_demo.nonzero(as_tuple=False).flatten()
        did_d = did.index_select(0, demo_idx)
        pk_d = self.place_of.index_select(0, k.index_select(0, demo_idx))
        won_d = won_b.index_select(0, demo_idx)
        src_d = src_t.index_select(0, demo_idx)
        gen_d = gen_t.index_select(0, demo_idx)
        if self.cfg.shared_frontier:
            self._apply_shared_frontier_outcomes(did_d, pk_d, won_d, src_d, gen_d)
            return
        if self._bucketed:
            did_d, pk_d = self._to_leader(did_d, pk_d)
        packed_in = torch.stack(
            [did_d, pk_d, won_d.to(torch.int64), src_d, gen_d],
            dim=0,
        ).cpu().numpy()
        dk_np, pk_np, sk_np, gk_np = packed_in[0], packed_in[1], packed_in[3], packed_in[4]
        wk_np = packed_in[2].astype(np.float32)

        m = int(self.buf.shape[1])
        adv_thresh = float(self.cfg.advance_thresh)
        bo_win = int(self.cfg.backoff_windows)
        bo_thresh = float(self.cfg.backoff_thresh)
        jump_rfcl = bool(self.cfg.jump_rfcl)
        max_jump_mult = int(self.cfg.max_jump_mult)
        probe_teleport = bool(self.cfg.probe_teleport)
        probe_min_wins = int(self.cfg.probe_min_wins)
        track_delta = jump_rfcl or probe_teleport

        demo_len = self._demo_len_np
        step_size = self._step_size_np
        # Pack all 1D int64/bool curriculum state vectors into a single D2H transfer (and single H2D write-back on change).
        state_1d_tensors = [
            self.start_step,
            self.frontier_gen,
            self.solved.to(torch.int64),
            self.backed_off.to(torch.int64),
            self.backoff_next_step,
            self.buf_cnt,
            self.buf_ptr,
            self.fail_windows,
            self.win_eval_cnt,
        ]
        if jump_rfcl:
            state_1d_tensors.extend([
                self.jump_mult,
                self.last_was_jump.to(torch.int64),
                self.bisect_fail_pos,
            ])
        if track_delta:
            state_1d_tensors.append(self.last_advance_delta)
        if probe_teleport:
            state_1d_tensors.extend([
                self.probe_floor,
                self.probe_hist_cnt,
                self.probe_hist_ptr,
            ])
        packed_1d = torch.stack(state_1d_tensors, dim=0).cpu().numpy()
        row_i = 0
        start_step = packed_1d[row_i]; row_i += 1
        frontier_gen = packed_1d[row_i]; row_i += 1
        solved = packed_1d[row_i].astype(bool); row_i += 1
        backed_off = packed_1d[row_i].astype(bool); row_i += 1
        backoff_next_step = packed_1d[row_i]; row_i += 1
        buf_cnt = packed_1d[row_i]; row_i += 1
        buf_ptr = packed_1d[row_i]; row_i += 1
        fail_windows = packed_1d[row_i]; row_i += 1
        win_eval_cnt = packed_1d[row_i]; row_i += 1
        if jump_rfcl:
            jump_mult = packed_1d[row_i]; row_i += 1
            last_was_jump = packed_1d[row_i].astype(bool); row_i += 1
            bisect_fail_pos = packed_1d[row_i]; row_i += 1
        else:
            jump_mult = last_was_jump = bisect_fail_pos = None
        if track_delta:
            last_advance_delta = packed_1d[row_i]; row_i += 1
        else:
            last_advance_delta = None
        if probe_teleport:
            probe_floor = packed_1d[row_i]; row_i += 1
            probe_hist_cnt = packed_1d[row_i]; row_i += 1
            probe_hist_ptr = packed_1d[row_i]; row_i += 1
        else:
            probe_floor = probe_hist_cnt = probe_hist_ptr = None

        # Keep 2-D float32/int64 history tables on their existing transfer paths
        buf = self.buf.cpu().numpy()
        probe_hist_pos = self.probe_hist_pos.cpu().numpy() if probe_teleport else None
        probe_hist_won = self.probe_hist_won.cpu().numpy() if probe_teleport else None

        changed = False
        for d_i, p_i, w_i, s_i, g_i in zip(
            dk_np.tolist(), pk_np.tolist(), wk_np.tolist(), sk_np.tolist(), gk_np.tolist()
        ):
            # Forward-drawn and uniform-ADR boundary rows never affect reverse frontier even if opening_rows overlapped demo rows
            if s_i in (SRC_FORWARD, SRC_ADR_UNI):
                continue

            cur_s = int(start_step[d_i])
            cur_gen = int(frontier_gen[d_i])

            # Probe outcome: explicitly tagged SRC_PROBE, OR (when src unspecified) p < cur_s under probe_teleport.
            # IRON RULE: probe outcomes NEVER enter frontier buf / fail_windows / backoff — even if start_step[d]
            # teleported down to p_i while the probe was already in flight!
            is_probe = (s_i == SRC_PROBE) or (s_i == SRC_UNSPEC and probe_teleport and p_i < cur_s)
            if is_probe:
                if not probe_teleport:
                    continue
                if g_i >= 0 and g_i != cur_gen:
                    continue  # Stale probe launched before a frontier change / backoff / teleport
                if p_i < 0 or p_i >= cur_s or bool(backed_off[d_i]):
                    continue
                assert probe_floor is not None and probe_hist_pos is not None and probe_hist_won is not None
                assert probe_hist_cnt is not None and probe_hist_ptr is not None
                pf_i = int(probe_floor[d_i])
                if pf_i >= 0 and p_i <= pf_i:
                    continue  # Respect known cliff floor until normal frontier advances past it

                changed = True
                pptr = int(probe_hist_ptr[d_i])
                probe_hist_pos[d_i, pptr] = p_i
                probe_hist_won[d_i, pptr] = 1.0 if w_i >= 0.5 else 0.0
                probe_hist_ptr[d_i] = (pptr + 1) % m
                if probe_hist_cnt[d_i] < m:
                    probe_hist_cnt[d_i] += 1

                if w_i >= 0.5:
                    # Rate-gated teleport: pick earliest candidate t < cur_s (above probe_floor) that has
                    # >= probe_min_wins wins at pos <= t AND float64 win_rate >= advance_thresh - 1e-9
                    # over relevant trials (wins at <= t + losses at >= t, so hard-probe losses at < t never starve t).
                    cnt_p = int(probe_hist_cnt[d_i])
                    h_pos = probe_hist_pos[d_i, :cnt_p]
                    h_won = probe_hist_won[d_i, :cnt_p]
                    min_s_p = int(self._min_start_step_np[d_i])
                    valid_h = (h_pos >= min_s_p) & (h_pos < cur_s)
                    if pf_i >= 0:
                        valid_h = valid_h & (h_pos > pf_i)
                    v_pos = h_pos[valid_h]
                    v_won = h_won[valid_h]
                    win_positions = np.unique(v_pos[v_won >= 0.5])
                    chosen_target = -1
                    for cand_t in win_positions.tolist():
                        w_le = int(np.sum((v_pos <= cand_t) & (v_won >= 0.5)))
                        if w_le < probe_min_wins:
                            continue
                        l_ge = int(np.sum((v_pos >= cand_t) & (v_won < 0.5)))
                        n_rel = w_le + l_ge
                        if float(w_le) / float(n_rel) >= adv_thresh - _THRESH_EPS:
                            chosen_target = cand_t
                            break
                    if chosen_target >= 0:
                        start_step[d_i] = chosen_target
                        frontier_gen[d_i] = cur_gen + 1
                        buf[d_i, :] = 0.0
                        buf_cnt[d_i] = 0
                        buf_ptr[d_i] = 0
                        fail_windows[d_i] = 0
                        win_eval_cnt[d_i] = 0
                        backed_off[d_i] = False
                        backoff_next_step[d_i] = 0
                        if jump_mult is not None and last_was_jump is not None and bisect_fail_pos is not None:
                            jump_mult[d_i] = 1
                            last_was_jump[d_i] = False
                            if int(bisect_fail_pos[d_i]) >= chosen_target:
                                bisect_fail_pos[d_i] = -1
                        if last_advance_delta is not None:
                            # Preserve pre-teleport origin so a cliff at chosen_target backs off cleanly to cur_s
                            last_advance_delta[d_i] = cur_s - chosen_target
                        probe_hist_pos[d_i, :] = -1
                        probe_hist_won[d_i, :] = 0.0
                        probe_hist_cnt[d_i] = 0
                        probe_hist_ptr[d_i] = 0
                        self.total_teleports += 1
                continue

            # Main frontier outcome: discard stale-generation episodes when generation is tracked
            if g_i >= 0 and g_i != cur_gen:
                continue
            if p_i > cur_s:
                continue
            if probe_teleport and p_i < cur_s:
                # Under probe_teleport, even an untagged outcome from p < cur_s (e.g. in-flight before backoff)
                # is excluded from the frontier buffer.
                continue

            changed = True
            ptr = int(buf_ptr[d_i])
            buf[d_i, ptr] = w_i
            buf_ptr[d_i] = (ptr + 1) % m
            if buf_cnt[d_i] < m:
                buf_cnt[d_i] += 1
            win_eval_cnt[d_i] += 1

            if buf_cnt[d_i] >= m:
                # Compute mean in float64 with 1e-9 epsilon so exact 7/10 >= 0.7 and 1/10 <= 0.1
                # are never broken by float32 rounding (np.float32(7)/10 < 0.7).
                mean_d = float(np.sum(buf[d_i], dtype=np.float64)) / float(m)
                if mean_d >= adv_thresh - _THRESH_EPS:
                    buf[d_i, :] = 0.0
                    buf_cnt[d_i] = 0
                    buf_ptr[d_i] = 0
                    fail_windows[d_i] = 0
                    win_eval_cnt[d_i] = 0
                    min_s = int(self._min_start_step_np[d_i])
                    if cur_s == 0:
                        solved[d_i] = True
                        backed_off[d_i] = False
                        backoff_next_step[d_i] = 0
                        if jump_mult is not None and last_was_jump is not None and bisect_fail_pos is not None:
                            jump_mult[d_i] = 1
                            last_was_jump[d_i] = False
                            bisect_fail_pos[d_i] = -1
                        if last_advance_delta is not None:
                            last_advance_delta[d_i] = 0
                        if probe_floor is not None:
                            probe_floor[d_i] = -1
                    elif cur_s <= min_s:
                        # Clamped at active Certified-RFCL milestone floor: hold position & freeze AIMD/bisect state
                        pass
                    else:
                        ss = int(step_size[d_i])
                        bns = int(backoff_next_step[d_i])
                        bfp = int(bisect_fail_pos[d_i]) if bisect_fail_pos is not None else -1
                        used_mult = 1
                        if bns > 0:
                            delta = bns
                            constrained = True
                        elif backed_off[d_i]:
                            delta = max(1, ss // 2)
                            constrained = True
                        elif jump_rfcl and 0 <= bfp < cur_s:
                            # Two-sided bisection between known failing bound bfp and passing bound cur_s
                            gap = cur_s - bfp
                            delta = max(1, gap // 2)
                            constrained = True
                        elif jump_rfcl and jump_mult is not None:
                            used_mult = max(1, int(jump_mult[d_i]))
                            delta = ss * used_mult
                            constrained = False
                        else:
                            delta = ss
                            constrained = False

                        raw_new_s = max(0, cur_s - delta)
                        clamped_at_floor = (min_s > 0) and (raw_new_s <= min_s)
                        new_s = max(min_s, raw_new_s)
                        actual_adv = cur_s - new_s
                        start_step[d_i] = new_s
                        frontier_gen[d_i] = cur_gen + 1
                        backed_off[d_i] = False
                        backoff_next_step[d_i] = 0
                        if last_advance_delta is not None:
                            last_advance_delta[d_i] = actual_adv
                        if jump_mult is not None and last_was_jump is not None and bisect_fail_pos is not None:
                            if bfp >= 0 and new_s <= bfp:
                                bisect_fail_pos[d_i] = -1
                            if clamped_at_floor:
                                # Do not inflate jump_mult when clamped against a milestone floor
                                last_was_jump[d_i] = False
                            elif not constrained:
                                last_was_jump[d_i] = (used_mult > 1) and (actual_adv > 0)
                                jump_mult[d_i] = min(max_jump_mult, used_mult * 2)
                            else:
                                last_was_jump[d_i] = False
                                jump_mult[d_i] = 1
                        if probe_floor is not None and probe_hist_pos is not None and probe_hist_won is not None:
                            assert probe_hist_cnt is not None and probe_hist_ptr is not None
                            if int(probe_floor[d_i]) >= 0 and new_s <= int(probe_floor[d_i]):
                                probe_floor[d_i] = -1
                            # Invalidate any buffered probe outcomes overtaken by normal advance
                            stale_p = probe_hist_pos[d_i] >= new_s
                            if bool(stale_p.any()):
                                probe_hist_pos[d_i, stale_p] = -1
                                probe_hist_won[d_i, stale_p] = 0.0
                                if not bool((probe_hist_pos[d_i] >= 0).any()):
                                    probe_hist_cnt[d_i] = 0
                                    probe_hist_ptr[d_i] = 0
                        self.total_advances += 1
                elif (bo_win > 0 or jump_rfcl) and win_eval_cnt[d_i] >= m:
                    win_eval_cnt[d_i] = 0
                    was_jump_step = bool(last_was_jump[d_i]) if last_was_jump is not None else False
                    # Any full window that fails to advance cools AIMD jump_mult back to 1 and consumes the 1-window jump grace
                    if jump_mult is not None and last_was_jump is not None:
                        jump_mult[d_i] = 1
                        last_was_jump[d_i] = False
                    if bo_win > 0:
                        if mean_d <= bo_thresh + _THRESH_EPS:
                            fail_windows[d_i] += 1
                        else:
                            fail_windows[d_i] = 0
                        max_s = int(demo_len[d_i]) - 1
                        eff_bo_win = 1 if (jump_rfcl and was_jump_step) else bo_win
                        if fail_windows[d_i] >= eff_bo_win and cur_s < max_s:
                            back_step = (
                                int(last_advance_delta[d_i])
                                if (last_advance_delta is not None and int(last_advance_delta[d_i]) > 0)
                                else int(step_size[d_i])
                            )
                            new_s = min(max_s, cur_s + back_step)
                            actual_back = new_s - cur_s
                            start_step[d_i] = new_s
                            frontier_gen[d_i] = cur_gen + 1
                            solved[d_i] = False
                            backed_off[d_i] = True
                            backoff_next_step[d_i] = max(1, actual_back // 2)
                            if jump_mult is not None and last_was_jump is not None and bisect_fail_pos is not None:
                                jump_mult[d_i] = 1
                                last_was_jump[d_i] = False
                                bisect_fail_pos[d_i] = cur_s
                            if last_advance_delta is not None:
                                last_advance_delta[d_i] = 0
                            if probe_floor is not None and probe_hist_pos is not None and probe_hist_won is not None:
                                assert probe_hist_cnt is not None and probe_hist_ptr is not None
                                probe_floor[d_i] = cur_s
                                probe_hist_pos[d_i, :] = -1
                                probe_hist_won[d_i, :] = 0.0
                                probe_hist_cnt[d_i] = 0
                                probe_hist_ptr[d_i] = 0
                            buf[d_i, :] = 0.0
                            buf_cnt[d_i] = 0
                            buf_ptr[d_i] = 0
                            fail_windows[d_i] = 0
                            win_eval_cnt[d_i] = 0
                            self.total_backoffs += 1

        if changed:
            packed_1d[2] = solved
            packed_1d[3] = backed_off
            if jump_rfcl and last_was_jump is not None:
                packed_1d[10] = last_was_jump
            wb = torch.from_numpy(packed_1d).to(self.device)
            ri = 0
            self.start_step.copy_(wb[ri]); ri += 1
            self.frontier_gen.copy_(wb[ri]); ri += 1
            self.solved.copy_(wb[ri].bool()); ri += 1
            self.backed_off.copy_(wb[ri].bool()); ri += 1
            self.backoff_next_step.copy_(wb[ri]); ri += 1
            self.buf_cnt.copy_(wb[ri]); ri += 1
            self.buf_ptr.copy_(wb[ri]); ri += 1
            self.fail_windows.copy_(wb[ri]); ri += 1
            self.win_eval_cnt.copy_(wb[ri]); ri += 1
            if jump_rfcl:
                self.jump_mult.copy_(wb[ri]); ri += 1
                self.last_was_jump.copy_(wb[ri].bool()); ri += 1
                self.bisect_fail_pos.copy_(wb[ri]); ri += 1
            if track_delta:
                self.last_advance_delta.copy_(wb[ri]); ri += 1
            if probe_teleport:
                self.probe_floor.copy_(wb[ri]); ri += 1
                self.probe_hist_cnt.copy_(wb[ri]); ri += 1
                self.probe_hist_ptr.copy_(wb[ri]); ri += 1
            self.buf.copy_(torch.from_numpy(buf).to(self.device))
            if probe_teleport and probe_hist_pos is not None and probe_hist_won is not None:
                self.probe_hist_pos.copy_(torch.from_numpy(probe_hist_pos).to(self.device))
                self.probe_hist_won.copy_(torch.from_numpy(probe_hist_won).to(self.device))
            if self._bucketed:
                self._mirror_buckets()

    def _apply_shared_cohort_batch(self, batch_wins: int, batch_cnt: int, batch_gen: int) -> None:
        """Atomically judge one complete start-cohort via scene_adr.decide_sprt (100% invariant to intra-cohort order)."""
        if batch_cnt <= 0:
            return
        if batch_gen >= 0 and batch_gen != self.global_gen:
            return
        from codescaff.rl import forward_curriculum as _scene_adr

        adv_thresh = float(self.cfg.advance_thresh)
        bo_thresh = float(self.cfg.backoff_thresh)
        bo_on = int(self.cfg.backoff_windows) > 0
        jump_rfcl = bool(self.cfg.jump_rfcl)
        max_jump_mult = int(self.cfg.max_jump_mult)

        self.shared_wins += int(batch_wins)
        self.shared_cnt += int(batch_cnt)
        mv, reason = _scene_adr.decide_sprt(
            self.shared_wins,
            self.shared_cnt,
            t_h=adv_thresh,
            t_l=bo_thresh,
            allow_early_widen=True,
            allow_early_narrow=bo_on,
        )
        if mv == 0 and reason == "continue":
            return

        self._shared_last_fwr = float(self.shared_wins) / float(max(1, self.shared_cnt))
        self.shared_last_decision_draws = max(0, int(self._shared_draw_tick - self._shared_gen_start_tick))
        self._shared_gen_start_tick = int(self._shared_draw_tick)
        self.shared_wins = 0
        self.shared_cnt = 0

        if mv > 0:
            min_tau = float(self._min_tau_floor)
            if self.global_tau <= 1e-9:
                self.shared_zero_confirmed = True
                self.shared_backed_off = False
                self.shared_backoff_next_step = 0.0
                self.shared_jump_mult = 1
                self.shared_last_was_jump = False
                self.shared_last_advance_delta = 0.0
                self.shared_bisect_fail_tau = -1.0
            elif self.global_tau <= min_tau + 1e-9:
                # Clamped at active Certified-RFCL milestone floor: hold position & freeze AIMD/bisect state
                pass
            else:
                ss = float(self._shared_step_tau)
                bns = float(self.shared_backoff_next_step)
                bfp = float(self.shared_bisect_fail_tau)
                used_mult = 1
                if bns > 0.0:
                    delta = bns
                    constrained = True
                elif self.shared_backed_off:
                    delta = max(1e-4, 0.5 * ss)
                    constrained = True
                elif jump_rfcl and 0.0 <= bfp < self.global_tau - 1e-9:
                    delta = max(1e-4, 0.5 * (self.global_tau - bfp))
                    constrained = True
                elif jump_rfcl:
                    used_mult = max(1, int(self.shared_jump_mult))
                    delta = ss * float(used_mult)
                    constrained = False
                else:
                    delta = ss
                    constrained = False

                raw_new_tau = max(0.0, self.global_tau - delta)
                clamped_at_floor = (min_tau > 1e-9) and (raw_new_tau <= min_tau + 1e-9)
                new_tau = max(min_tau, raw_new_tau)
                if new_tau < 1e-6:
                    new_tau = 0.0
                actual_adv = self.global_tau - new_tau
                self.global_tau = new_tau
                self.global_gen += 1
                self.shared_backed_off = False
                self.shared_backoff_next_step = 0.0
                self.shared_last_advance_delta = actual_adv
                if bfp >= 0.0 and new_tau <= bfp + 1e-9:
                    self.shared_bisect_fail_tau = -1.0
                if clamped_at_floor:
                    self.shared_last_was_jump = False
                elif jump_rfcl and not constrained:
                    self.shared_last_was_jump = (used_mult > 1) and (actual_adv > 0.0)
                    self.shared_jump_mult = min(max_jump_mult, used_mult * 2)
                else:
                    self.shared_last_was_jump = False
                    self.shared_jump_mult = 1
                self.total_advances += 1
                self._sync_shared_start_step()
                self._clear_shared_cohorts()
        elif mv < 0 and bo_on:
            self.shared_jump_mult = 1
            self.shared_last_was_jump = False
            if self.global_tau < 1.0 - 1e-9:
                back_delta = (
                    float(self.shared_last_advance_delta)
                    if self.shared_last_advance_delta > 0.0
                    else float(self._shared_step_tau)
                )
                cur_tau = self.global_tau
                new_tau = min(1.0, cur_tau + back_delta)
                actual_back = new_tau - cur_tau
                self.global_tau = new_tau
                self.global_gen += 1
                self.shared_zero_confirmed = False
                self.shared_backed_off = True
                self.shared_backoff_next_step = max(1e-4, 0.5 * actual_back)
                self.shared_bisect_fail_tau = cur_tau if jump_rfcl else -1.0
                self.shared_last_advance_delta = 0.0
                self.total_backoffs += 1
                self._sync_shared_start_step()
                self._clear_shared_cohorts()
        else:
            self.shared_jump_mult = 1
            self.shared_last_was_jump = False
        self.jump_mult.fill_(int(self.shared_jump_mult))

    def _apply_shared_frontier_outcomes(
        self,
        did: torch.Tensor,
        place: torch.Tensor,
        won_b: torch.Tensor,
        src_t: torch.Tensor,
        gen_t: torch.Tensor,
    ) -> None:
        """Fallback batch settlement for direct record() callers without attach_rfcl_to_skill cohort tags."""
        if self._shared_cohort_tracking:
            return  # Under attached cohort tracking, ONLY registered FIFO start-cohorts may update the shared SPRT window
        ss = self.start_step[did]
        ok = (
            (place <= ss)
            & (src_t != SRC_FORWARD)
            & (src_t != SRC_ADR_UNI)
            & (src_t != SRC_PROBE)
            & ((gen_t < 0) | (gen_t == self.global_gen))
        )
        n_ok = int(ok.sum().item())
        if n_ok <= 0:
            return
        w_ok = int((won_b.bool() & ok).sum().item())
        self._apply_shared_cohort_batch(w_ok, n_ok, self.global_gen)

    @torch.no_grad()
    def sync(self) -> int:
        """All-gather pending forward draws and episode outcomes across DDP ranks and apply identically."""
        if not self._is_ddp():
            return 0
        world = dist.get_world_size()

        # 1. Sync deferred forward-draw staleness updates identically across all ranks (canonical tick order)
        if self._pend_fwd_j:
            lf_j = torch.cat(self._pend_fwd_j)
            lf_s = torch.cat(self._pend_fwd_seq)
            self._pend_fwd_j.clear()
            self._pend_fwd_seq.clear()
        else:
            lf_j = torch.empty(0, dtype=torch.long, device=self.device)
            lf_s = torch.empty(0, dtype=torch.long, device=self.device)
        self._fwd_draw_seq = 0

        nf_loc = torch.tensor([len(lf_j)], dtype=torch.long, device=self.device)
        nfs = [torch.zeros_like(nf_loc) for _ in range(world)]
        dist.all_gather(nfs, nf_loc)
        flens = [int(x.item()) for x in nfs]
        fm = max(flens)
        if fm > 0:
            fbuf = torch.zeros((fm, 2), dtype=torch.long, device=self.device)
            if len(lf_j):
                fbuf[:len(lf_j), 0] = lf_j
                fbuf[:len(lf_j), 1] = lf_s
            fgot = [torch.zeros_like(fbuf) for _ in range(world)]
            dist.all_gather(fgot, fbuf)
            fj_list, fseq_list = [], []
            for r in range(world):
                if flens[r] > 0:
                    fj_list.append(fgot[r][:flens[r], 0])
                    fseq_list.append(fgot[r][:flens[r], 1])
            all_fj = torch.cat(fj_list, dim=0)
            all_fseq = torch.cat(fseq_list, dim=0)
            # Stable sort by local draw tick (ties broken deterministically by rank, then local index)
            f_order = torch.argsort(all_fseq, stable=True)
            self.fwd_stale = api_rfcl.staleness(self.fwd_stale, all_fj[f_order])

        # 2. Sync pending episode outcomes (k, won, src, ep_gen, seq) in canonical tick order
        if self._pend_k:
            lk = torch.cat(self._pend_k)
            lw = torch.cat(self._pend_w)
            ls = torch.cat(self._pend_src)
            lg = torch.cat(self._pend_gen)
            lq = torch.cat(self._pend_seq)
            self._pend_k.clear()
            self._pend_w.clear()
            self._pend_src.clear()
            self._pend_gen.clear()
            self._pend_seq.clear()
        else:
            lk = torch.empty(0, dtype=torch.long, device=self.device)
            lw = torch.empty(0, dtype=torch.bool, device=self.device)
            ls = torch.empty(0, dtype=torch.long, device=self.device)
            lg = torch.empty(0, dtype=torch.long, device=self.device)
            lq = torch.empty(0, dtype=torch.long, device=self.device)
        self._record_seq = 0

        n_loc = torch.tensor([len(lk)], dtype=torch.long, device=self.device)
        ns = [torch.zeros_like(n_loc) for _ in range(world)]
        dist.all_gather(ns, n_loc)
        lens = [int(x.item()) for x in ns]
        m = max(lens)
        applied_n = 0
        if m > 0:
            buf = torch.zeros((m, 5), dtype=torch.long, device=self.device)
            if len(lk):
                buf[:len(lk), 0] = lk
                buf[:len(lk), 1] = lw.long()
                buf[:len(lk), 2] = ls
                buf[:len(lk), 3] = lg
                buf[:len(lk), 4] = lq
            got = [torch.zeros_like(buf) for _ in range(world)]
            dist.all_gather(got, buf)

            chunks = [got[r][:lens[r]] for r in range(world) if lens[r] > 0]
            merged = torch.cat(chunks, dim=0)
            # Canonical tick-major ordering (ties broken by rank order then within-rank order) ensures
            # identical settlement across sync boundaries when ranks step in lockstep!
            order = torch.argsort(merged[:, 4], stable=True)
            merged = merged[order]
            all_k = merged[:, 0]
            all_w = merged[:, 1].bool()
            all_src = merged[:, 2]
            all_gen = merged[:, 3]
            self._apply_outcomes(all_k, all_w, all_src, all_gen)
            applied_n += int(len(all_k))

        # 3. Sync completed whole-cohort shared-frontier batches (wins, cnt, gen, seq) identically across DDP ranks
        if self.cfg.shared_frontier and self._shared_cohort_tracking:
            if self._pend_shared_coh:
                sc_loc = torch.tensor(self._pend_shared_coh, dtype=torch.long, device=self.device)
                self._pend_shared_coh.clear()
            else:
                sc_loc = torch.empty((0, 4), dtype=torch.long, device=self.device)
            sc_n_loc = torch.tensor([len(sc_loc)], dtype=torch.long, device=self.device)
            sc_ns = [torch.zeros_like(sc_n_loc) for _ in range(world)]
            dist.all_gather(sc_ns, sc_n_loc)
            sc_lens = [int(x.item()) for x in sc_ns]
            sc_m = max(sc_lens)
            if sc_m > 0:
                sc_buf = torch.zeros((sc_m, 4), dtype=torch.long, device=self.device)
                if len(sc_loc):
                    sc_buf[:len(sc_loc)] = sc_loc
                sc_got = [torch.zeros_like(sc_buf) for _ in range(world)]
                dist.all_gather(sc_got, sc_buf)
                sc_chunks = [sc_got[r][:sc_lens[r]] for r in range(world) if sc_lens[r] > 0]
                sc_merged = torch.cat(sc_chunks, dim=0)
                sc_order = torch.argsort(sc_merged[:, 3], stable=True)
                sc_merged = sc_merged[sc_order]
                for cw, cc, cg, _ in sc_merged.cpu().numpy().tolist():
                    self._apply_shared_cohort_batch(int(cw), int(cc), int(cg))
                    applied_n += int(cc)
        return applied_n

    def frontier_win_rate(self) -> tuple[float, bool]:
        """Lightweight globally-synced frontier win rate (avoids computing quantiles/diagnostics on non-0 ranks)."""
        if self.cfg.shared_frontier:
            if self.shared_cnt > 0:
                return float(self.shared_wins) / float(self.shared_cnt), True
            if self._shared_last_fwr is not None:
                return float(self._shared_last_fwr), True
            return 0.0, False
        has_obs = self.buf_cnt > 0
        if bool(has_obs.any()):
            f_wr = float((self.buf[has_obs].sum(dim=1) / self.buf_cnt[has_obs].float()).mean().item())
            return f_wr, True
        return 0.0, False

    def stats(self) -> Dict[str, Any]:
        frac = self.start_step.float() / (self.demo_len.float() - 1.0).clamp(min=1.0)
        f_wr, _ = self.frontier_win_rate()
        # Stack all 10 GPU scalar reductions into ONE D2H sync instead of 10 separate .item() stalls per iter.
        q_25_50 = torch.quantile(frac, torch.tensor([0.25, 0.50], device=frac.device, dtype=frac.dtype))
        jm_f = self.jump_mult.float()
        s_vec = torch.stack([
            frac.mean(),
            frac.min(),
            q_25_50[0],
            q_25_50[1],
            frac.max(),
            (self.start_step == 0).sum().to(torch.float32),
            self.solved.sum().to(torch.float32),
            ((self.start_step == 0) & (~self.solved)).sum().to(torch.float32),
            jm_f.mean(),
            self.jump_mult.max().to(torch.float32),
            ((self.probe_hist_pos >= 0) & (self.probe_hist_won >= 0.5)).any(dim=1).sum().to(torch.float32),
        ]).detach().cpu().tolist()
        out = {
            "num_demos": int(self.num_demos),
            "frontier_mean": round(float(s_vec[0]), 4),
            "frontier_min": round(float(s_vec[1]), 4),
            "frontier_p25": round(float(s_vec[2]), 4),
            "frontier_med": round(float(s_vec[3]), 4),
            "frontier_max": round(float(s_vec[4]), 4),
            "frontier_win_rate": round(f_wr, 4),
            "demos_at_zero": int(round(s_vec[5])),
            "demos_solved": int(round(s_vec[6])),
            "zero_unsolved_cnt": int(round(s_vec[7])),
            "forward_share": round(float(self.forward_share()), 4),
            "total_advances": int(self.total_advances),
            "total_backoffs": int(self.total_backoffs),
            "total_teleports": int(self.total_teleports),
            "jump_mult_mean": round(float(s_vec[8]), 3),
            "jump_mult_max": int(round(s_vec[9])),
            "probe_pending_demos": int(round(s_vec[10])),
            "total_episodes": int(self.total_episodes),
        }
        if self._bucketed:
            out["num_buckets"] = int(self.num_buckets)
        if self.cfg.shared_frontier:
            out["shared_frontier"] = True
            out["global_tau"] = round(float(self.global_tau), 4)
            out["shared_zero_confirmed"] = bool(self.shared_zero_confirmed)
            out["shared_sprt_n"] = int(self.shared_cnt)
            out["shared_sprt_wins"] = int(self.shared_wins)
            out["shared_pending_cohorts"] = int(len(self._shared_cohorts))
            out["shared_last_decision_draws"] = int(self.shared_last_decision_draws)
            out["shared_last_coh_wait_draws"] = int(self.shared_last_coh_wait_draws)
        return out

    def state_dict(self) -> Dict[str, Any]:
        out = {
            "start_step": self.start_step.detach().cpu().clone(),
            "frontier_gen": self.frontier_gen.detach().cpu().clone(),
            "solved": self.solved.detach().cpu().clone(),
            "backed_off": self.backed_off.detach().cpu().clone(),
            "backoff_next_step": self.backoff_next_step.detach().cpu().clone(),
            "jump_mult": self.jump_mult.detach().cpu().clone(),
            "last_was_jump": self.last_was_jump.detach().cpu().clone(),
            "last_advance_delta": self.last_advance_delta.detach().cpu().clone(),
            "bisect_fail_pos": self.bisect_fail_pos.detach().cpu().clone(),
            "probe_floor": self.probe_floor.detach().cpu().clone(),
            "probe_hist_pos": self.probe_hist_pos.detach().cpu().clone(),
            "probe_hist_won": self.probe_hist_won.detach().cpu().clone(),
            "probe_hist_cnt": self.probe_hist_cnt.detach().cpu().clone(),
            "probe_hist_ptr": self.probe_hist_ptr.detach().cpu().clone(),
            "buf": self.buf.detach().cpu().clone(),
            "buf_cnt": self.buf_cnt.detach().cpu().clone(),
            "buf_ptr": self.buf_ptr.detach().cpu().clone(),
            "fail_windows": self.fail_windows.detach().cpu().clone(),
            "win_eval_cnt": self.win_eval_cnt.detach().cpu().clone(),
            "fwd_rec": self.fwd_rec.detach().cpu().clone(),
            "fwd_score": self.fwd_score.detach().cpu().clone(),
            "fwd_stale": self.fwd_stale.detach().cpu().clone(),
            "total_episodes": self.total_episodes,
            "total_advances": self.total_advances,
            "total_backoffs": self.total_backoffs,
            "total_teleports": self.total_teleports,
            "shared_state": {
                "global_tau": float(self.global_tau),
                "global_gen": int(self.global_gen),
                "shared_zero_confirmed": bool(self.shared_zero_confirmed),
                "shared_wins": int(self.shared_wins),
                "shared_cnt": int(self.shared_cnt),
                "shared_last_fwr": self._shared_last_fwr,
                "shared_jump_mult": int(self.shared_jump_mult),
                "shared_last_was_jump": bool(self.shared_last_was_jump),
                "shared_last_advance_delta": float(self.shared_last_advance_delta),
                "shared_backed_off": bool(self.shared_backed_off),
                "shared_backoff_next_step": float(self.shared_backoff_next_step),
                "shared_bisect_fail_tau": float(self.shared_bisect_fail_tau),
            },
            "cfg_flags": {
                "jump_rfcl": bool(self.cfg.jump_rfcl),
                "max_jump_mult": int(self.cfg.max_jump_mult),
                "probe_teleport": bool(self.cfg.probe_teleport),
                "probe_min_wins": int(self.cfg.probe_min_wins),
                "shared_frontier": bool(self.cfg.shared_frontier),
                "openings_only": bool(self.cfg.openings_only),
            },
        }
        if self._bucketed:
            out["cfg_flags"]["curriculum_mode"] = str(self.cfg.curriculum_mode)
            out["bucket_leader_of"] = self._bucket_leader_of.detach().cpu().clone()
        return out

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        m = int(self.buf.shape[1])
        # 1. Validate ALL required tensors before mutating any state (atomic load; prevents post-load IndexError!)
        req = {
            "start_step": self.start_step.shape,
            "solved": self.solved.shape,
            "buf": self.buf.shape,
            "buf_cnt": self.buf_cnt.shape,
            "buf_ptr": self.buf_ptr.shape,
        }
        for key, exp_shape in req.items():
            if key not in d or not isinstance(d[key], torch.Tensor):
                raise ValueError(f"RFCL checkpoint missing required tensor '{key}'")
            if d[key].shape != exp_shape:
                raise ValueError(f"RFCL checkpoint '{key}' shape {tuple(d[key].shape)} != expected {tuple(exp_shape)}")

        ss_in = d["start_step"].to(self.device, dtype=torch.long)
        sol_in = d["solved"].to(self.device, dtype=torch.bool)
        buf_in = d["buf"].to(self.device, dtype=torch.float32)
        bcnt_in = d["buf_cnt"].to(self.device, dtype=torch.long)
        bptr_in = d["buf_ptr"].to(self.device, dtype=torch.long)

        if bool(((ss_in < 0) | (ss_in >= self.demo_len)).any()):
            raise ValueError("RFCL checkpoint 'start_step' contains out-of-range indices")
        if not bool(torch.isfinite(buf_in).all()):
            raise ValueError("RFCL checkpoint 'buf' contains non-finite values")
        if bool(((bcnt_in < 0) | (bcnt_in > m)).any()):
            raise ValueError(f"RFCL checkpoint 'buf_cnt' out of bounds [0, {m}]")
        if bool(((bptr_in < 0) | (bptr_in >= m)).any()):
            raise ValueError(f"RFCL checkpoint 'buf_ptr' out of bounds [0, {m - 1}]")

        # 2. Commit validated required state
        self.start_step.copy_(ss_in)
        self.solved.copy_(sol_in)
        self.buf.copy_(buf_in)
        self.buf_cnt.copy_(bcnt_in)
        self.buf_ptr.copy_(bptr_in)

        # 3. Load & sanitize optional state (100% backward-compatible with legacy 5ae50a93a checkpoints)
        if "frontier_gen" in d and isinstance(d["frontier_gen"], torch.Tensor) and d["frontier_gen"].shape == self.frontier_gen.shape:
            self.frontier_gen.copy_(d["frontier_gen"].to(self.device, dtype=torch.long).clamp(min=0))
        else:
            self.frontier_gen.zero_()

        if "backed_off" in d and isinstance(d["backed_off"], torch.Tensor) and d["backed_off"].shape == self.backed_off.shape:
            self.backed_off.copy_(d["backed_off"].to(self.device, dtype=torch.bool))
        else:
            self.backed_off.zero_()

        if "backoff_next_step" in d and isinstance(d["backoff_next_step"], torch.Tensor) and d["backoff_next_step"].shape == self.backoff_next_step.shape:
            bns = d["backoff_next_step"].to(self.device, dtype=torch.long).clamp(min=0)
            bns = torch.minimum(bns, self.demo_len - 1)
            bns = torch.where(self.backed_off, bns, torch.zeros_like(bns))
            self.backoff_next_step.copy_(bns)
        else:
            self.backoff_next_step.zero_()

        if self.cfg.jump_rfcl and "jump_mult" in d and isinstance(d["jump_mult"], torch.Tensor) and d["jump_mult"].shape == self.jump_mult.shape:
            jm = d["jump_mult"].to(self.device, dtype=torch.long).clamp(min=1, max=int(self.cfg.max_jump_mult))
            jm = torch.where(self.backed_off, torch.ones_like(jm), jm)
            self.jump_mult.copy_(jm)
        else:
            self.jump_mult.fill_(1)

        if (self.cfg.jump_rfcl or self.cfg.probe_teleport) and "last_advance_delta" in d and isinstance(d["last_advance_delta"], torch.Tensor) and d["last_advance_delta"].shape == self.last_advance_delta.shape:
            max_back = (self.demo_len - 1 - self.start_step).clamp(min=0)
            lad = d["last_advance_delta"].to(self.device, dtype=torch.long).clamp(min=0)
            lad = torch.minimum(lad, max_back)
            lad = torch.where(self.backed_off, torch.zeros_like(lad), lad)
            self.last_advance_delta.copy_(lad)
        else:
            self.last_advance_delta.zero_()

        if self.cfg.jump_rfcl and "last_was_jump" in d and isinstance(d["last_was_jump"], torch.Tensor) and d["last_was_jump"].shape == self.last_was_jump.shape:
            lwj = d["last_was_jump"].to(self.device, dtype=torch.bool)
            lwj = lwj & (~self.backed_off) & (self.last_advance_delta > 0)
            self.last_was_jump.copy_(lwj)
        elif (
            self.cfg.jump_rfcl
            and "jump_mult" in d
            and isinstance(d["jump_mult"], torch.Tensor)
            and d["jump_mult"].shape == self.jump_mult.shape
        ):
            # Reconstruct from pre-Fix-C checkpoints: an open window right after a used_mult>=2 jump has raw jump_mult>=4
            raw_jm = d["jump_mult"].to(self.device, dtype=torch.long)
            self.last_was_jump.copy_((raw_jm >= 4) & (~self.backed_off) & (self.last_advance_delta > 0))
        else:
            self.last_was_jump.zero_()

        if self.cfg.jump_rfcl and "bisect_fail_pos" in d and isinstance(d["bisect_fail_pos"], torch.Tensor) and d["bisect_fail_pos"].shape == self.bisect_fail_pos.shape:
            bfp = d["bisect_fail_pos"].to(self.device, dtype=torch.long)
            bad_bfp = (bfp < 0) | (bfp >= self.start_step)
            bfp = torch.where(bad_bfp, torch.full_like(bfp, -1), bfp)
            self.bisect_fail_pos.copy_(bfp)
        else:
            self.bisect_fail_pos.fill_(-1)

        if self.cfg.probe_teleport and "probe_floor" in d and isinstance(d["probe_floor"], torch.Tensor) and d["probe_floor"].shape == self.probe_floor.shape:
            pf = d["probe_floor"].to(self.device, dtype=torch.long)
            bad_pf = (pf < 0) | (pf >= self.start_step)
            pf = torch.where(bad_pf, torch.full_like(pf, -1), pf)
            self.probe_floor.copy_(pf)
        else:
            self.probe_floor.fill_(-1)

        # Load & sanitize probe history (reject out-of-range pointers/counts, stale pos >= start_step, or backed-off demos)
        has_ph = (
            self.cfg.probe_teleport
            and all(k in d and isinstance(d[k], torch.Tensor) for k in ("probe_hist_pos", "probe_hist_won", "probe_hist_cnt", "probe_hist_ptr"))
            and d["probe_hist_pos"].shape == self.probe_hist_pos.shape
            and d["probe_hist_won"].shape == self.probe_hist_won.shape
            and d["probe_hist_cnt"].shape == self.probe_hist_cnt.shape
            and d["probe_hist_ptr"].shape == self.probe_hist_ptr.shape
        )
        if has_ph:
            ph_pos = d["probe_hist_pos"].to(self.device, dtype=torch.long)
            ph_won = d["probe_hist_won"].to(self.device, dtype=torch.float32)
            ph_cnt = d["probe_hist_cnt"].to(self.device, dtype=torch.long)
            ph_ptr = d["probe_hist_ptr"].to(self.device, dtype=torch.long)
            bad_demo = (
                self.backed_off
                | (ph_cnt < 0)
                | (ph_cnt > m)
                | (ph_ptr < 0)
                | (ph_ptr >= m)
                | (~torch.isfinite(ph_won).all(dim=1))
            )
            slot_idx = torch.arange(m, device=self.device)[None, :]
            bad_slot = (
                bad_demo[:, None]
                | (slot_idx >= ph_cnt[:, None])
                | (ph_pos < 0)
                | (ph_pos >= self.start_step[:, None])
                | ((self.probe_floor[:, None] >= 0) & (ph_pos <= self.probe_floor[:, None]))
            )
            ph_pos = torch.where(bad_slot, torch.full_like(ph_pos, -1), ph_pos)
            ph_won = torch.where(bad_slot, torch.zeros_like(ph_won), (ph_won >= 0.5).float())
            empty_after = bad_demo | (~(ph_pos >= 0).any(dim=1))
            ph_cnt = torch.where(empty_after, torch.zeros_like(ph_cnt), ph_cnt)
            ph_ptr = torch.where(empty_after, torch.zeros_like(ph_ptr), ph_ptr)
            self.probe_hist_pos.copy_(ph_pos)
            self.probe_hist_won.copy_(ph_won)
            self.probe_hist_cnt.copy_(ph_cnt)
            self.probe_hist_ptr.copy_(ph_ptr)
        else:
            self.probe_hist_pos.fill_(-1)
            self.probe_hist_won.zero_()
            self.probe_hist_cnt.zero_()
            self.probe_hist_ptr.zero_()

        if "fail_windows" in d and isinstance(d["fail_windows"], torch.Tensor) and d["fail_windows"].shape == self.fail_windows.shape:
            self.fail_windows.copy_(d["fail_windows"].to(self.device, dtype=torch.long).clamp(min=0))
        else:
            self.fail_windows.zero_()
        if "win_eval_cnt" in d and isinstance(d["win_eval_cnt"], torch.Tensor) and d["win_eval_cnt"].shape == self.win_eval_cnt.shape:
            self.win_eval_cnt.copy_(d["win_eval_cnt"].to(self.device, dtype=torch.long).clamp(min=0, max=m))
        else:
            self.win_eval_cnt.zero_()
        if (
            "fwd_rec" in d
            and isinstance(d["fwd_rec"], torch.Tensor)
            and d["fwd_rec"].shape == self.fwd_rec.shape
            and "fwd_score" in d
            and isinstance(d["fwd_score"], torch.Tensor)
            and d["fwd_score"].shape == self.fwd_score.shape
            and "fwd_stale" in d
            and isinstance(d["fwd_stale"], torch.Tensor)
            and d["fwd_stale"].shape == self.fwd_stale.shape
        ):
            self.fwd_rec.copy_(d["fwd_rec"].to(self.device, dtype=torch.float32))
            self.fwd_score.copy_(d["fwd_score"].to(self.device, dtype=torch.float32))
            self.fwd_stale.copy_(d["fwd_stale"].to(self.device, dtype=torch.float32))

        self.total_episodes = max(0, int(d.get("total_episodes", 0)))
        self.total_advances = max(0, int(d.get("total_advances", 0)))
        self.total_backoffs = max(0, int(d.get("total_backoffs", 0)))
        self.total_teleports = max(0, int(d.get("total_teleports", 0)))

        sh = d.get("shared_state") if isinstance(d.get("shared_state"), dict) else None
        if self.cfg.shared_frontier:
            if sh is not None:
                self.global_tau = float(np.clip(float(sh.get("global_tau", 1.0)), 0.0, 1.0))
                self.global_gen = max(0, int(sh.get("global_gen", 0)))
                self.shared_zero_confirmed = bool(sh.get("shared_zero_confirmed", False)) and (self.global_tau <= 1e-9)
                self.shared_wins = max(0, int(sh.get("shared_wins", 0)))
                self.shared_cnt = max(self.shared_wins, int(sh.get("shared_cnt", 0)))
                lf = sh.get("shared_last_fwr", None)
                self._shared_last_fwr = float(lf) if lf is not None else None
                self.shared_jump_mult = max(1, min(int(self.cfg.max_jump_mult), int(sh.get("shared_jump_mult", 1))))
                self.shared_last_was_jump = bool(sh.get("shared_last_was_jump", False))
                self.shared_last_advance_delta = max(0.0, float(sh.get("shared_last_advance_delta", 0.0)))
                self.shared_backed_off = bool(sh.get("shared_backed_off", False))
                self.shared_backoff_next_step = max(0.0, float(sh.get("shared_backoff_next_step", 0.0)))
                self.shared_bisect_fail_tau = float(sh.get("shared_bisect_fail_tau", -1.0))
            else:
                frac = self.start_step.float() / (self.demo_len.float() - 1.0).clamp(min=1.0)
                self.global_tau = float(np.clip(float(frac.median().item()), 0.0, 1.0))
                self.global_gen = int(self.frontier_gen.max().item()) if len(self.frontier_gen) else 0
                self.shared_zero_confirmed = False
                self.shared_wins = 0
                self.shared_cnt = 0
                self._shared_last_fwr = None
                self.shared_jump_mult = 1
                self.shared_last_was_jump = False
                self.shared_last_advance_delta = 0.0
                self.shared_backed_off = False
                self.shared_backoff_next_step = 0.0
                self.shared_bisect_fail_tau = -1.0
            self._clear_shared_cohorts()
            self._sync_shared_start_step()
            self.jump_mult.fill_(int(self.shared_jump_mult))
        if self._bucketed:
            lo_in = d.get("bucket_leader_of")
            if not (isinstance(lo_in, torch.Tensor) and torch.equal(lo_in.to(self.device, torch.long), self._bucket_leader_of)):
                self._collapse_to_buckets()
            self._mirror_buckets()

    @torch.no_grad()
    def _collapse_to_buckets(self) -> None:
        """Seed bucket frontiers from a checkpoint written without this bucket layout (per-demo or legacy): each
        multi-demo bucket restarts at its least advanced member's normalized position, rounded up (no member is
        pushed past a frontier it never passed), with a fresh window and fresh jump/probe/backoff state."""
        lead = self._bucket_leader_of
        pos_l = torch.minimum(
            torch.ceil(self.start_step.double() / self._bucket_ratio - 1e-9).long(), self.demo_len[lead] - 1
        )
        multi = self._bucket_size > 1
        for b in multi.nonzero().flatten().tolist():
            first, size = int(self._bucket_first[b]), int(self._bucket_size[b])
            mem = self._bucket_members[first:first + size]
            l = int(self._bucket_leaders[b])
            s_l = int(pos_l[mem].max().item())
            self.start_step[l] = s_l
            self.solved[l] = bool(s_l == 0 and bool(self.solved[mem].all()))
            self.frontier_gen[l] = int(self.frontier_gen[mem].max().item()) + 1
            self.backed_off[l] = False
            self.backoff_next_step[l] = 0
            self.jump_mult[l] = 1
            self.last_was_jump[l] = False
            self.last_advance_delta[l] = 0
            self.bisect_fail_pos[l] = -1
            self.probe_floor[l] = -1
            self.probe_hist_pos[l] = -1
            self.probe_hist_won[l] = 0.0
            self.probe_hist_cnt[l] = 0
            self.probe_hist_ptr[l] = 0
            self.buf[l] = 0.0
            self.buf_cnt[l] = 0
            self.buf_ptr[l] = 0
            self.fail_windows[l] = 0
            self.win_eval_cnt[l] = 0


def attach_rfcl_to_skill(
    skill: Any,
    rfcl_cur: PerDemoRFCLCurriculum,
    demo_guide: Optional[Any] = None,
) -> None:
    """Replace skill.cur.draw, track per-world reset source & generation across skill.place, and wrap
    skill.cur.record with PerDemoRFCLCurriculum while preserving downstream hooks (e.g. stage_gate).

    When `demo_guide` (JSRL guided prefix controller) is supplied:
      - `skill.place` triggers `demo_guide.on_reset()` for newly reset worlds (restricting guidance
        strictly to `SRC_MAIN` seed-demo training resets; probes, openings `gapdemo < 0`, and evals
        are never guided).
      - `cur.record` excludes any episode that used a guided prefix (`demo_guide.ep_was_guided`) from
        `rfcl_cur.record()` and `orig_record()`, guaranteeing only unguided RL wins can advance the
        curriculum frontier (`stage_gate` attaches outermost and counts only `gapdemo < 0` openings,
        which are ineligible for guidance).
    """
    cur = skill.cur
    cur._rfcl_cur = rfcl_cur
    cur._demo_guide = demo_guide
    cur.draw = rfcl_cur.draw
    if rfcl_cur.cfg.shared_frontier:
        rfcl_cur._shared_cohort_tracking = True

    num_worlds = int(len(skill.start_row))
    world_src = torch.full((num_worlds,), SRC_MAIN, dtype=torch.int8, device=rfcl_cur.device)
    world_gen = torch.full((num_worlds,), -1, dtype=torch.long, device=rfcl_cur.device)
    world_coh = torch.full((num_worlds,), -1, dtype=torch.long, device=rfcl_cur.device)
    cur._rfcl_world_src = world_src
    cur._rfcl_world_gen = world_gen
    cur._rfcl_world_coh = world_coh

    orig_place = skill.place

    def _wrapped_place(ids, k=None):
        ids_raw = torch.as_tensor(ids, device=rfcl_cur.device)
        if ids_raw.dtype == torch.bool:
            raise TypeError("Skill.place/resample requires integer world indices, not a boolean mask")
        ids_t = ids_raw.long().reshape(-1)
        if rfcl_cur.cfg.shared_frontier and len(ids_t) > 0:
            prev_coh = world_coh[ids_t]
            if bool((prev_coh >= 0).any()):
                rfcl_cur.drop_shared_cohort(prev_coh, world_gen[ids_t])
            world_coh[ids_t] = -1
        ret = orig_place(ids, k)
        if k is None and rfcl_cur._last_draw_src is not None and len(rfcl_cur._last_draw_src) == len(ids_t):
            world_src[ids_t] = rfcl_cur._last_draw_src
            world_gen[ids_t] = rfcl_cur._last_draw_gen
            if rfcl_cur._last_draw_coh is not None and len(rfcl_cur._last_draw_coh) == len(ids_t):
                world_coh[ids_t] = rfcl_cur._last_draw_coh
            else:
                world_coh[ids_t] = -1
        else:
            world_src[ids_t] = SRC_MAIN
            world_gen[ids_t] = -1
            world_coh[ids_t] = -1
        if demo_guide is not None:
            if k is None and getattr(skill, "train_mode", True):
                allow = world_src[ids_t] == SRC_MAIN
            else:
                allow = torch.zeros((len(ids_t),), dtype=torch.bool, device=rfcl_cur.device)
            demo_guide.on_reset(ids_t, skill.start_row[ids_t], allow_mask=allow)
        return ret

    skill.place = _wrapped_place

    orig_record = cur.record

    def _wrapped_record(k, won, valid=None):
        c_ended = getattr(cur, "c_ended", None)
        src = None
        ep_gen = None
        ep_coh = None
        eff_valid = valid
        if isinstance(c_ended, torch.Tensor) and len(c_ended) == len(k):
            idx = c_ended.to(rfcl_cur.device, dtype=torch.long)
            src = world_src[idx]
            ep_gen = world_gen[idx]
            if rfcl_cur.cfg.shared_frontier:
                ep_coh = world_coh[idx].clone()
                world_coh[idx] = -1
            if demo_guide is not None:
                not_guided = ~demo_guide.ep_was_guided[idx].to(k.device)
                eff_valid = not_guided if eff_valid is None else (eff_valid.bool() & not_guided)
            sl_foc = getattr(skill, "_ep_is_slice_focus", None)
            if isinstance(sl_foc, torch.Tensor) and len(sl_foc) > 0:
                not_foc = ~sl_foc.to(k.device, dtype=torch.bool)[idx]
                eff_valid = not_foc if eff_valid is None else (eff_valid.bool() & not_foc)
        elif demo_guide is not None and len(k) > 0:
            raise RuntimeError(
                "demo_guide requires skill.cur.c_ended matching len(k) in cur.record() "
                f"(got c_ended={type(c_ended).__name__}, len(k)={len(k)})"
            )
        if eff_valid is not None:
            m = eff_valid.bool()
            if ep_coh is not None and bool((~m).any()):
                rfcl_cur.drop_shared_cohort(ep_coh[~m], ep_gen[~m] if ep_gen is not None else None)
            rfcl_cur.record(
                k[m],
                won[m],
                src=src[m] if src is not None else None,
                ep_gen=ep_gen[m] if ep_gen is not None else None,
                ep_coh=ep_coh[m] if ep_coh is not None else None,
            )
        else:
            rfcl_cur.record(k, won, src=src, ep_gen=ep_gen, ep_coh=ep_coh)
        return orig_record(k, won, valid=eff_valid)

    cur.record = _wrapped_record
