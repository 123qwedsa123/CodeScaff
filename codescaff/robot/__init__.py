"""Unified robot abstraction layer (RobotProfile, adapter, kinematic terms, URDF/MJCF audit, MuJoCo env)."""

from __future__ import annotations

from codescaff.robot.adapter import (
    CAMERA_FEATURE_PREFIX,
    GenericMujocoAdapter,
    RobotAdapter,
    resolve_robot_adapter,
)
from codescaff.robot.mujoco_env import EnvState, GenericMujocoEnv, TaskHooks, VectorMujocoEnv
from codescaff.robot.profile import (
    ActionSpaceSpec,
    CameraProfile,
    DynamicsSpec,
    JointProfile,
    ObservationSpec,
    RobotAssets,
    RobotProfile,
    canonical_model_fingerprint,
    digest_dict,
    json_sanitize,
    load_robot_profile,
    profile_fingerprint,
    sha256_file,
)
from codescaff.robot.terms import (
    ARM_GROUP_L2,
    BASES,
    PROFILE_ENV,
    active_profile_path,
    actor_terms_for_model,
    base_terms,
    derive_arm_action_groups,
    one_arm,
)
from codescaff.robot.urdf_audit import AuditCheck, AuditReport, audit_robot_model
from codescaff.robot.warp_env import WarpMujocoEnv

__all__ = [
    "WarpMujocoEnv",
    "ARM_GROUP_L2",
    "ActionSpaceSpec",
    "AuditCheck",
    "AuditReport",
    "BASES",
    "CAMERA_FEATURE_PREFIX",
    "CameraProfile",
    "DynamicsSpec",
    "EnvState",
    "GenericMujocoAdapter",
    "GenericMujocoEnv",
    "JointProfile",
    "ObservationSpec",
    "PROFILE_ENV",
    "RobotAdapter",
    "RobotAssets",
    "RobotProfile",
    "TaskHooks",
    "VectorMujocoEnv",
    "active_profile_path",
    "actor_terms_for_model",
    "audit_robot_model",
    "base_terms",
    "canonical_model_fingerprint",
    "derive_arm_action_groups",
    "digest_dict",
    "json_sanitize",
    "load_robot_profile",
    "one_arm",
    "profile_fingerprint",
    "resolve_robot_adapter",
    "sha256_file",
]
