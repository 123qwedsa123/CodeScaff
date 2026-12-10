"""Robot-driven regularization terms derived purely from ``RobotProfile`` and the MuJoCo kinematic tree.

FlashSAC's own algorithm defaults keep every robot-specific penalty off; a robot enables only the
terms corresponding to its physical embodiment:
  - ``BASES``: base-type regularizers (e.g., dominant-axis penalty for swerve drives; 0 for omni/fixed).
  - ``ARM_GROUP_L2``: idle-arm drift regularization active only when the kinematic tree has >= 2 arms.
  - ``derive_arm_action_groups``: partitions arm action columns purely from MuJoCo's ``body_parentid`` tree
    with zero joint-name or robot-model hardcoding.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PROFILE_ENV = "CODESCAFF_ROBOT_PROFILE"

BASES: dict[str, dict[str, Any]] = {
    "swerve": {
        "base_nondom_l2": 0.2,
        "base_vy_l2": 0.03,
    },
    "omni": {
        "base_nondom_l2": 0.0,
        "base_vy_l2": 0.0,
    },
    "fixed": {
        "base_nondom_l2": 0.0,
        "base_vy_l2": 0.0,
    },
    "diff": {
        "base_nondom_l2": 0.0,
        "base_vy_l2": 0.0,
    },
}
ARM_GROUP_L2 = 0.015


def active_profile_path(environ: Mapping[str, str] | None = None) -> Path | None:
    env = os.environ if environ is None else environ
    raw = str(env.get(PROFILE_ENV, "")).strip()
    return Path(raw).expanduser().resolve() if raw else None


def base_terms(base_type: str) -> dict[str, float]:
    kind = str(base_type or "fixed").strip().lower()
    if kind not in BASES:
        raise ValueError(f"Unknown base_type {base_type!r}; expected one of {sorted(BASES)}")
    return dict(BASES[kind])


def one_arm(m: Any, arm_joint_names: Sequence[str]) -> bool:
    """Return True if all arm joints lie on a single serial kinematic chain."""
    if not arm_joint_names:
        return True
    chains = []
    for nm in arm_joint_names:
        b, chain = int(m.jnt_bodyid[m.joint(nm).id]), set()
        while b > 0:
            chain.add(b)
            b = int(m.body_parentid[b])
        chains.append(chain)
    longest = max(chains, key=len, default=set())
    return all(c <= longest for c in chains)


def derive_arm_action_groups(m: Any, arm_joint_names: Sequence[str]) -> tuple[tuple[int, ...], ...]:
    """Derive arm action-index groups purely from the MuJoCo kinematic tree (zero name matching)."""
    import mujoco

    arm_names = [str(nm) for nm in arm_joint_names]
    if not arm_names:
        raise ValueError("derive_arm_action_groups: arm_joint_names is empty")
    if len(set(arm_names)) != len(arm_names):
        raise ValueError(f"derive_arm_action_groups: duplicate joint names in {arm_names}")

    nbody = int(m.nbody)
    paths: list[list[int]] = []
    for nm in arm_names:
        jid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm))
        if jid < 0:
            raise ValueError(f"derive_arm_action_groups: arm joint {nm!r} not found in MuJoCo model")
        b = int(m.jnt_bodyid[jid])
        if not (0 <= b < nbody):
            raise ValueError(f"derive_arm_action_groups: joint {nm!r} has invalid body id {b}")
        chain: list[int] = []
        seen: set[int] = set()
        cur = b
        while True:
            if cur in seen or not (0 <= cur < nbody):
                raise ValueError(f"derive_arm_action_groups: invalid body_parentid chain starting at {b}")
            seen.add(cur)
            chain.append(cur)
            if cur == 0:
                break
            parent = int(m.body_parentid[cur])
            if parent == cur:
                raise ValueError(f"derive_arm_action_groups: self-parent body {cur}")
            cur = parent
        chain.reverse()
        paths.append(chain)

    ordered_all = sorted(paths, key=len)
    if all(next_p[: len(prev_p)] == prev_p for prev_p, next_p in zip(ordered_all, ordered_all[1:])):
        return (tuple(range(len(arm_names))),)

    min_len = min(len(p) for p in paths)
    lca_depth = 0
    while lca_depth + 1 < min_len and len({p[lca_depth + 1] for p in paths}) == 1:
        lca_depth += 1
    lca_body = paths[0][lca_depth]

    for idx, (nm, p) in enumerate(zip(arm_names, paths)):
        if len(p) <= lca_depth + 1:
            raise ValueError(
                f"derive_arm_action_groups: arm joint {nm!r} (col {idx}) sits directly on LCA body {lca_body}"
            )

    by_branch: dict[int, list[int]] = {}
    for idx, p in enumerate(paths):
        by_branch.setdefault(p[lca_depth + 1], []).append(idx)
    if len(by_branch) < 2:
        raise ValueError(f"derive_arm_action_groups: expected >= 2 arm branches under body {lca_body}")

    split: list[list[int]] = []
    for branch_root, cols in by_branch.items():
        ordered = sorted((paths[c] for c in cols), key=len)
        if all(next_p[: len(prev_p)] == prev_p for prev_p, next_p in zip(ordered, ordered[1:])):
            split.append(cols)
            continue
        sub = derive_arm_action_groups(m, [arm_names[c] for c in cols])
        split += [[cols[i] for i in g] for g in sub]

    return tuple(sorted((tuple(sorted(cols)) for cols in split), key=lambda g: (g[0], g)))


def actor_terms_for_model(
    m: Any,
    arm_joint_names: Sequence[str],
    *,
    base_type: str = "fixed",
    base_xy_indices: tuple[int, int] = (-1, -1),
    actor_arm_group_l2: float = ARM_GROUP_L2,
) -> dict[str, Any]:
    """Compute robot-embodiment regularization terms for ``FlashSACConfig``."""
    b = base_terms(base_type)
    mobile = base_xy_indices[0] >= 0 and base_xy_indices[1] >= 0 and base_type in ("omni", "swerve")
    idle_arms = float(actor_arm_group_l2) > 0.0 and not one_arm(m, arm_joint_names)
    return {
        "base_nondom_l2": b["base_nondom_l2"] if mobile else 0.0,
        "base_vy_l2": b["base_vy_l2"] if mobile else 0.0,
        "base_xy_indices": base_xy_indices if mobile else (-1, -1),
        "actor_arm_group_l2": float(actor_arm_group_l2) if idle_arms else 0.0,
        "arm_groups": derive_arm_action_groups(m, arm_joint_names) if idle_arms else (),
    }
