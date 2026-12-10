"""Held-out exam L-inf overlap: which opening rows repeat an exam or training row.

Exact cKDTree candidate search with an inflated float64 radius, followed by exact-dtype
L-inf verification so training openings and held-out exam openings are guaranteed disjoint.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

EXAM_LINF: float = 1e-5


def _f32_pad(*arrays: np.ndarray) -> float:
    """Conservative float64 upper bound covering float32 subtraction rounding across opposite signs."""
    max_mag = max(*(float(np.max(np.abs(x))) for x in arrays), 1.0)
    return 2.0 * float(np.spacing(np.float32(max_mag))) + 1e-12


def _brute(a: np.ndarray, b: np.ndarray, linf: float) -> np.ndarray:
    hit = np.zeros(len(a), bool)
    for i in range(0, len(b), 256):
        hit |= (np.abs(a[:, None, :] - b[None, i : i + 256, :]).max(-1) <= linf).any(1)
    return hit


def near_mask(
    a: np.ndarray,
    b: np.ndarray,
    linf: float = EXAM_LINF,
    *,
    compare_dtype: Literal["float32", "result_type"] = "float32",
) -> np.ndarray:
    """Return ``(len(a),)`` bool mask of rows in ``a`` within L-inf ``linf`` of any row in ``b``."""
    from scipy.spatial import cKDTree

    if compare_dtype == "float32":
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    elif compare_dtype == "result_type":
        a, b = np.asarray(a), np.asarray(b)
    else:
        raise ValueError(f"unknown compare_dtype {compare_dtype!r}")
    hit = np.zeros(len(a), bool)
    if len(a) == 0 or len(b) == 0:
        return hit
    if not math.isfinite(linf) or linf < 0.0 or linf >= float(np.finfo(np.float32).max):
        return _brute(a, b, linf)
    a_fin = np.isfinite(a).all(axis=1)
    b_fin = np.isfinite(b).all(axis=1)
    if not np.any(a_fin) or not np.any(b_fin):
        return hit
    a_sub, b_sub = a[a_fin], b[b_fin]
    pad = _f32_pad(a_sub, b_sub) if np.result_type(a.dtype, b.dtype) == np.float32 else 1e-12
    ub = float(linf) + pad
    if not math.isfinite(ub):
        return _brute(a, b, linf)
    tree = cKDTree(np.asarray(b_sub, dtype=np.float64))
    a_f64 = np.asarray(a_sub, dtype=np.float64)
    _, idx = tree.query(a_f64, p=np.inf, distance_upper_bound=ub)
    cand = np.flatnonzero(idx < len(b_sub))
    if not len(cand):
        return hit
    fin_indices = np.flatnonzero(a_fin)
    exact = np.abs(a_sub[cand] - b_sub[idx[cand]]).max(axis=1) <= linf
    hit[fin_indices[cand[exact]]] = True
    for r in cand[~exact]:
        nbrs = tree.query_ball_point(a_f64[r], r=ub, p=np.inf)
        if nbrs and bool((np.abs(a_sub[r] - b_sub[nbrs]).max(axis=1) <= linf).any()):
            hit[fin_indices[r]] = True
    return hit


def overlap_count(
    a: np.ndarray,
    b: np.ndarray,
    linf: float = EXAM_LINF,
    *,
    compare_dtype: Literal["float32", "result_type"] = "float32",
) -> int:
    """Count rows of ``a`` within L-inf ``linf`` of any row of ``b``."""
    return int(near_mask(a, b, linf, compare_dtype=compare_dtype).sum())


def repeats(q: np.ndarray, linf: float = EXAM_LINF) -> np.ndarray:
    """Return ``(len(q),)`` bool mask of finite rows duplicating an earlier finite row in float32."""
    from scipy.spatial import cKDTree

    with np.errstate(over="ignore", invalid="ignore"):
        q32 = np.asarray(q, np.float64).astype(np.float32)
    out = np.zeros(len(q32), bool)
    fin = np.flatnonzero(np.isfinite(q32).all(axis=1))
    if len(fin) < 2:
        return out
    sub = q32[fin]
    if math.isnan(linf) or linf < 0.0:
        return out
    ub = float(linf) + _f32_pad(sub)
    if not math.isfinite(linf) or linf >= float(np.finfo(np.float32).max) or not math.isfinite(ub):
        for i in range(1, len(sub)):
            for j0 in range(0, i, 256):
                if (np.abs(sub[i] - sub[j0 : min(i, j0 + 256)]).max(axis=1) <= linf).any():
                    out[fin[i]] = True
                    break
        return out

    sub_key = np.ascontiguousarray(np.where(sub == 0.0, np.float32(0.0), sub))
    row_view = sub_key.view(np.dtype((np.void, sub_key.dtype.itemsize * sub_key.shape[1]))).ravel()
    _, first_pos = np.unique(row_view, return_index=True)
    uniq_idx = np.sort(first_pos)
    if len(uniq_idx) < len(sub):
        is_first = np.zeros(len(sub), bool)
        is_first[uniq_idx] = True
        out[fin[~is_first]] = True
    if len(uniq_idx) < 2:
        return out

    u = sub[uniq_idx]
    u_f64 = u.astype(np.float64)
    n_u = len(u)
    tree = cKDTree(u_f64)
    _, nn = tree.query(u_f64, k=2, p=np.inf, distance_upper_bound=ub)
    cand = np.flatnonzero(nn[:, 1] < n_u)
    if not len(cand):
        return out

    u_rep = np.zeros(n_u, bool)
    chunk = 4096
    for r in cand.tolist():
        if u_rep[r]:
            continue
        hit_earlier = False
        for j in nn[r]:
            ji = int(j)
            if 0 <= ji < r and float(np.abs(u[r] - u[ji]).max()) <= linf:
                u_rep[r] = True
                hit_earlier = True
                break
        if hit_earlier:
            continue
        nbrs = tree.query_ball_point(u_f64[r], r=ub, p=np.inf)
        if len(nbrs) <= 1:
            continue
        nbr_arr = np.asarray(nbrs, dtype=np.intp)
        nbr_arr = nbr_arr[nbr_arr != r]
        if not len(nbr_arr):
            continue
        for k0 in range(0, len(nbr_arr), chunk):
            sl = nbr_arr[k0 : k0 + chunk]
            exact = np.abs(u[sl] - u[r]).max(axis=1) <= linf
            matched = sl[exact]
            if not len(matched):
                continue
            if bool((matched < r).any()):
                u_rep[r] = True
            later = matched[matched > r]
            if len(later):
                u_rep[later] = True
    out[fin[uniq_idx[u_rep]]] = True
    return out
