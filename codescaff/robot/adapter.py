"""Robot adapter interface and open-source ``GenericMujocoAdapter``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from codescaff.robot.profile import RobotProfile

CAMERA_FEATURE_PREFIX = "observation.images."


class RobotAdapter:
    """Narrow integration hooks for mapping a ``RobotProfile`` to simulation, cameras, and deploy contracts."""

    name: str = ""

    def camera_render_key(self, view_name: str, profile: RobotProfile) -> str:
        raise NotImplementedError

    def camera_feature_keys(self, views: Sequence[str], profile: RobotProfile) -> dict[str, str]:
        return {str(v): f"{CAMERA_FEATURE_PREFIX}{v}" for v in views}

    def validate_deploy_contract(self, model_dir: Path, profile: RobotProfile) -> dict[str, Any]:
        raise NotImplementedError


class GenericMujocoAdapter(RobotAdapter):
    """Robot-agnostic MuJoCo/URDF adapter for any robot described by a ``RobotProfile`` YAML."""

    name = "generic_mujoco"

    def camera_names(self, profile: RobotProfile) -> tuple[str, ...]:
        return tuple(c.name for c in profile.cameras)

    def joint_names(self, profile: RobotProfile) -> tuple[str, ...]:
        return tuple(j.name for j in profile.actuated_joints)

    def camera_render_key(self, view_name: str, profile: RobotProfile) -> str:
        key = str(view_name)
        low = key.lower()
        for cam in profile.cameras:
            if cam.name == key:
                return cam.effective_mujoco_camera
        for cam in profile.cameras:
            if cam.name.lower() == low:
                return cam.effective_mujoco_camera
        for cam in profile.cameras:
            if cam.effective_role == low or cam.name.lower().startswith(f"{low}_"):
                return cam.effective_mujoco_camera
        return key

    def validate_deploy_contract(self, model_dir: Path, profile: RobotProfile) -> dict[str, Any]:
        """Validate a saved policy bundle against ``profile``'s joint order, base type, and action dim."""
        cfg_path = Path(model_dir) / "config.json"
        contract_path = Path(model_dir) / "policy_data_contract.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Policy bundle missing config.json: {cfg_path}")
        if not contract_path.is_file():
            raise FileNotFoundError(f"Policy bundle missing policy_data_contract.json: {contract_path}")

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict) or not cfg.get("type"):
            raise ValueError(f"Policy config.json missing 'type': {cfg_path}")
        if not isinstance(contract, dict):
            raise ValueError(f"policy_data_contract.json must be an object: {contract_path}")

        joint_names = list(contract.get("joint_names") or [])
        action_indices = list(contract.get("action_joint_indices") or [])
        base_vel_indices = list(contract.get("base_velocity_indices") or [])
        if not joint_names or not action_indices:
            raise ValueError(f"Contract missing joint_names/action_joint_indices: {contract_path}")

        selected_joints = [str(joint_names[idx]) for idx in action_indices]
        expected_joints = list(profile.action_joint_names)
        if expected_joints and selected_joints != expected_joints:
            raise ValueError(
                f"Contract action joints {selected_joints} do not match profile {profile.robot_id!r} "
                f"joints {expected_joints}"
            )
        if profile.base_type == "fixed" and base_vel_indices:
            raise ValueError(
                f"Fixed-base robot {profile.robot_id!r} must have empty base_velocity_indices, got {base_vel_indices}"
            )

        expected_action_dim = len(action_indices) + len(base_vel_indices)
        out_action = (cfg.get("output_features") or {}).get("action")
        if not isinstance(out_action, Mapping) or "shape" not in out_action:
            raise ValueError(f"config.json missing output_features.action.shape: {cfg_path}")
        if int(out_action["shape"][-1]) != expected_action_dim:
            raise ValueError(
                f"Action dim mismatch: config={out_action['shape'][-1]} vs contract={expected_action_dim}"
            )

        return {
            "adapter": self.name,
            "robot_id": profile.robot_id,
            "policy_type": str(cfg["type"]),
            "startup_joints": selected_joints,
            "action_dim": expected_action_dim,
            "validated": True,
        }


def resolve_robot_adapter(profile: RobotProfile) -> RobotAdapter:
    """Resolve the adapter declared by ``profile.adapter``."""
    name = str(profile.adapter or "generic_mujoco").strip().lower()
    if name in ("", "generic_mujoco"):
        return GenericMujocoAdapter()
    raise ValueError(f"Unsupported RobotProfile.adapter={profile.adapter!r}; expected 'generic_mujoco'")
