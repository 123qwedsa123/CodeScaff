"""Single source of truth for CodeScaff teacher recipes and named ablations.

Defines the canonical ``unified`` recipe (FlashSAC + Reverse/Forward Curriculum +
Shared Frontier + JSRL DemoGuide + Q-filtered BC) alongside the paper's ablation
and control arms, with exact parent-relative diffs.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

RECIPE_VERSION = "codescaff_open_v1"
DEFAULT_PRESET = "unified"

#: Locked recipe defaults shared across all formal runs unless overridden by a preset.
BASE_TEACHER_DEFAULTS: dict[str, Any] = {
    "algorithm": "flash_sac",
    "jump_rfcl": True,
    "probe_teleport": True,
    "shared_frontier": True,
    "openings_only": False,
    "auto_from_demos": True,
    "demo_guide_frac": 0.20,
    "demo_bc_weight": 0.10,
    "demo_bc_q_filter": True,
    "use_pbrs": False,
    "shaping_scale": 0.0,
    "rlpd_offline_frac": 0.0,
    "actor_ema_tau": 0.005,
    "temp_sigma": 0.08,
    "log_std_max": -0.8,
    "actor_smooth_l2": 0.1,
    "actor_arm_group_l2": 0.015,
    "reservoir_frac": 0.5,
}

#: The default CodeScaff unified recipe.
UNIFIED_PRESET: dict[str, Any] = {
    "stage2_unified": True,
    "use_pbrs": False,
    "shaping_scale": 0.0,
    "demo_guide_frac": 0.20,
    "demo_bc_weight": 0.10,
    "demo_bc_q_filter": True,
    "openings_only": False,
    "shared_frontier": True,
    "rlpd_offline_frac": 0.0,
}

#: Paper ablation presets derived from ``unified`` (single-factor deltas).
UNIFIED_ABLATION_PRESETS: dict[str, dict[str, Any]] = {
    "unified_no_guide": {
        **UNIFIED_PRESET,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
    },
    "unified_no_q_filter": {
        **UNIFIED_PRESET,
        "demo_bc_q_filter": False,
    },
    "unified_plain": {
        **UNIFIED_PRESET,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "openings_only": True,
        "shared_frontier": False,
    },
    "unified_per_demo": {
        **UNIFIED_PRESET,
        "shared_frontier": False,
    },
    "unified_plus_P": {
        **UNIFIED_PRESET,
        "stage2_unified": False,
        "use_pbrs": True,
        "shaping_scale": 1.0,
    },
    "unified_rlpd": {
        **UNIFIED_PRESET,
        "stage2_unified": False,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "rlpd_offline_frac": 0.5,
    },
}

#: Previous-recipe ablation & control presets (for reproducing Table I baselines).
LEGACY_ABLATION_PRESETS: dict[str, dict[str, Any]] = {
    "full": {
        "stage2_unified": False,
        "use_pbrs": True,
        "shaping_scale": 1.0,
        "demo_guide_frac": 0.20,
        "demo_bc_weight": 0.10,
        "demo_bc_q_filter": True,
        "openings_only": False,
        "shared_frontier": True,
        "rlpd_offline_frac": 0.0,
    },
    "state_only": {
        "stage2_unified": False,
        "use_pbrs": True,
        "shaping_scale": 1.0,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "demo_bc_q_filter": True,
        "openings_only": False,
        "shared_frontier": True,
        "rlpd_offline_frac": 0.0,
    },
    "openings_only": {
        "stage2_unified": False,
        "use_pbrs": True,
        "shaping_scale": 1.0,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "demo_bc_q_filter": True,
        "openings_only": True,
        "shared_frontier": False,
        "rlpd_offline_frac": 0.0,
    },
    "no_pbrs": {
        "stage2_unified": False,
        "use_pbrs": False,
        "shaping_scale": 0.0,
        "demo_guide_frac": 0.20,
        "demo_bc_weight": 0.10,
        "demo_bc_q_filter": True,
        "openings_only": False,
        "shared_frontier": True,
        "rlpd_offline_frac": 0.0,
    },
    "plain_rl": {
        "stage2_unified": False,
        "use_pbrs": False,
        "shaping_scale": 0.0,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "demo_bc_q_filter": True,
        "openings_only": True,
        "shared_frontier": False,
        "rlpd_offline_frac": 0.0,
    },
    "resets_only": {
        "stage2_unified": False,
        "use_pbrs": False,
        "shaping_scale": 0.0,
        "demo_guide_frac": 0.0,
        "demo_bc_weight": 0.0,
        "demo_bc_q_filter": True,
        "openings_only": False,
        "shared_frontier": True,
        "rlpd_offline_frac": 0.0,
    },
}

ALL_TEACHER_PRESETS: dict[str, dict[str, Any]] = {
    DEFAULT_PRESET: UNIFIED_PRESET,
    **UNIFIED_ABLATION_PRESETS,
    **LEGACY_ABLATION_PRESETS,
}


def preset_family(name: str) -> str:
    if name == DEFAULT_PRESET:
        return "unified_base"
    if name in UNIFIED_ABLATION_PRESETS:
        return "unified_ablation"
    if name in LEGACY_ABLATION_PRESETS:
        return "legacy_ablation"
    raise ValueError(f"Unknown teacher preset {name!r}; expected one of {sorted(ALL_TEACHER_PRESETS)}")


def preset_parent(name: str) -> str | None:
    if name == DEFAULT_PRESET:
        return None
    if name in UNIFIED_ABLATION_PRESETS:
        return DEFAULT_PRESET
    if name == "full":
        return None
    if name in LEGACY_ABLATION_PRESETS:
        return "full"
    raise ValueError(f"Unknown teacher preset {name!r}")


def preset_delta(name: str) -> dict[str, Any]:
    """Return the exact key-value differences between ``name`` and its parent preset."""
    if name not in ALL_TEACHER_PRESETS:
        raise ValueError(f"Unknown teacher preset {name!r}")
    parent = preset_parent(name)
    cur = ALL_TEACHER_PRESETS[name]
    if parent is None:
        return {}
    base = ALL_TEACHER_PRESETS[parent]
    return {k: v for k, v in cur.items() if base.get(k) != v}


def apply_teacher_preset(
    cfg: Mapping[str, Any],
    preset_name: str = DEFAULT_PRESET,
    *,
    force_preset: bool = False,
) -> dict[str, Any]:
    """Return a copy of ``cfg`` with ``BASE_TEACHER_DEFAULTS`` and ``preset_name`` applied."""
    if preset_name not in ALL_TEACHER_PRESETS:
        raise ValueError(
            f"Unknown teacher preset {preset_name!r}; available: {', '.join(ALL_TEACHER_PRESETS)}"
        )
    merged = deepcopy(BASE_TEACHER_DEFAULTS)
    merged.update(deepcopy(dict(cfg)))
    if force_preset:
        merged.update(deepcopy(ALL_TEACHER_PRESETS[preset_name]))
    else:
        for k, v in ALL_TEACHER_PRESETS[preset_name].items():
            if k not in cfg:
                merged[k] = deepcopy(v)
    merged["preset"] = preset_name
    return merged
