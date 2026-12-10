"""RFCL forward curriculum (Tao et al. 2024) and anytime-valid Beta-mixture SPRT decision rule.

Provides:
- Forward curriculum batched tensor operations: ``rankmin``, ``weights``, ``staleness``, ``draw``, ``record``, ``score``.
- Anytime-valid truncated Beta(1,1)-mixture SPRT decision rule (``decide_sprt``, ``sprt_cutoffs``, ``decide_abs``)
  used by the shared-frontier reverse curriculum.
"""

from __future__ import annotations

import math

import torch

# RFCL forward curriculum constants (Tao et al. 2024, arXiv:2405.03379)
START_EVERY_S = 0.1
BAND, ADVANCE, WINDOW = 0.1, 0.7, 2048
TAU0_SHARE = 0.5
FWD_DEQUE, FWD_WINDOW, FWD_EDGE, FWD_T, FWD_STALE_T, FWD_STALE = 20, 5, 0.75, 0.1, 0.1, 0.1
BOOT_SHARE = 0.5

# SPRT defaults for shared-frontier cohort gating
M = 256
T_H = 0.80
T_L = 0.40
ALPHA = 0.05

_SPRT_TABLE_CACHE: dict[tuple[float, float, int, float], tuple[tuple[int, ...], tuple[int, ...]]] = {}


def rankmin(x: torch.Tensor, temperature: float) -> torch.Tensor:
    """RFCL rankmin transform: rank = N - count(strictly smaller) + 1, weights proportional to (1 / rank)**(1 / T)."""
    smaller = torch.searchsorted(torch.sort(x).values, x, right=False)
    rank = len(x) - smaller.double() + 1
    w = (1.0 / rank) ** (1.0 / temperature)
    return (w / w.sum()).to(x.dtype)


def weights(score_t: torch.Tensor, stale: torch.Tensor) -> torch.Tensor:
    """Mix score rankmin weights (1 - FWD_STALE) with staleness rankmin weights (FWD_STALE)."""
    return (1 - FWD_STALE) * rankmin(score_t, FWD_T) + FWD_STALE * rankmin(stale, FWD_STALE_T)


def staleness(stale: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """Update per-seed staleness after drawing indices ``j`` in order."""
    n = len(j)
    last = torch.full_like(stale, -1).scatter_reduce(
        0, j, torch.arange(n, device=stale.device, dtype=stale.dtype), "amax"
    )
    return torch.where(last >= 0, n - 1 - last, stale + n)


def draw(score_t: torch.Tensor, stale: torch.Tensor, n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw ``n`` forward-curriculum seed indices with replacement and return ``(j, updated_staleness)``."""
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=score_t.device), stale
    j = torch.multinomial(weights(score_t, stale), n, replacement=True, generator=gen)
    return j, staleness(stale, j)


def record(rec: torch.Tensor, j: torch.Tensor, won: torch.Tensor) -> torch.Tensor:
    """Append episode outcomes ``won`` into each seed's rolling deque ``rec (S, FWD_DEQUE)`` in place."""
    while len(j):
        u, inv = torch.unique(j, return_inverse=True)
        pos = torch.full((len(u),), len(j), device=j.device).scatter_reduce(
            0, inv, torch.arange(len(j), device=j.device), "amin"
        )
        first = torch.zeros_like(j, dtype=torch.bool)
        first[pos] = True
        jj, ww = j[first], won[first]
        rec[jj] = torch.cat([rec[jj, 1:], ww[:, None]], 1)
        j, won = j[~first], won[~first]
    return rec


def score(rec: torch.Tensor) -> torch.Tensor:
    """RFCL ``success_once_score`` on the last ``FWD_WINDOW`` outcomes: 0 -> 2, (0, FWD_EDGE) -> 3, >= FWD_EDGE -> 1."""
    last = rec[:, -FWD_WINDOW:].mean(1)
    return torch.where(last == 0, 2.0, torch.where(last < FWD_EDGE, 3.0, 1.0))


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log(1.0 - p)


def _logsumexp(vals: list[float]) -> float:
    m_val = max(vals)
    return m_val + math.log(sum(math.exp(v - m_val) for v in vals))


def decide_abs(wh: float, nh: float, *, t_h: float | None = None, t_l: float | None = None) -> int:
    """Absolute rate threshold decision at cap M."""
    if nh <= 0:
        return 0
    rate = float(wh) / float(nh)
    th = T_H if t_h is None else float(t_h)
    tl = T_L if t_l is None else float(t_l)
    if rate >= th:
        return 1
    if rate <= tl:
        return -1
    return 0


def sprt_cutoffs(
    t_h: float | None = None,
    t_l: float | None = None,
    m: int = M,
    alpha_side: float | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Precompute exact integer win cutoffs ``(w_up, w_dn)`` for the one-sided Beta(1,1)-mixture e-process."""
    th = T_H if t_h is None else float(t_h)
    tl = T_L if t_l is None else float(t_l)
    m_int = int(m)
    a_side = (ALPHA / 2.0) if alpha_side is None else float(alpha_side)
    key = (round(th, 8), round(tl, 8), m_int, round(a_side, 10))
    cached = _SPRT_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    thr = math.log(1.0 / a_side)
    w_up = [n + 1 for n in range(m_int)]
    w_dn = [-1] * m_int
    if 0.0 < th < 1.0:
        log_1m_th = math.log(1.0 - th)
        for n in range(1, m_int):
            log_np1 = math.log(n + 1)
            pmf_up_np1 = [_log_binom_pmf(j, n + 1, th) for j in range(n + 2)]
            cut_up = n + 1
            for w in range(n, -1, -1):
                log_cdf = _logsumexp(pmf_up_np1[: w + 1])
                log_e = log_cdf - log_1m_th - log_np1 - _log_binom_pmf(w, n, th)
                if log_e >= thr:
                    cut_up = w
                else:
                    break
            w_up[n] = cut_up
    if 0.0 < tl < 1.0:
        log_tl = math.log(tl)
        for n in range(1, m_int):
            log_np1 = math.log(n + 1)
            pmf_dn_np1 = [_log_binom_pmf(j, n + 1, tl) for j in range(n + 2)]
            cut_dn = -1
            for w in range(0, n + 1):
                log_sf = _logsumexp(pmf_dn_np1[w + 1 :])
                log_e = log_sf - log_tl - log_np1 - _log_binom_pmf(w, n, tl)
                if log_e >= thr:
                    cut_dn = w
                else:
                    break
            w_dn[n] = cut_dn
    res = (tuple(w_up), tuple(w_dn))
    _SPRT_TABLE_CACHE[key] = res
    return res


def decide_sprt(
    wh: float,
    nh: float,
    *,
    t_h: float | None = None,
    t_l: float | None = None,
    m: int = M,
    alpha_side: float | None = None,
    allow_early_widen: bool = True,
    allow_early_narrow: bool = True,
) -> tuple[int, str]:
    """Truncated one-sided Beta-mixture ADR/shared-frontier decision rule."""
    n_int = int(round(nh))
    if n_int <= 0:
        return 0, "continue"
    if n_int >= int(m):
        return decide_abs(wh, nh, t_h=t_h, t_l=t_l), "cap_M"
    w_int = int(round(wh))
    w_up, w_dn = sprt_cutoffs(t_h=t_h, t_l=t_l, m=m, alpha_side=alpha_side)
    if allow_early_widen and w_int >= w_up[n_int]:
        return 1, "sprt"
    if allow_early_narrow and w_int <= w_dn[n_int]:
        return -1, "sprt"
    return 0, "continue"
