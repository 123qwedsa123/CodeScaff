"""Robot-agnostic RobotProfile schema, loader, and canonical URDF/MJCF fingerprinting.

Every robot-specific assumption (URDF/MJCF assets, joint topology, action space, base
kinematics, gripper specification, cameras, dynamics parameters, and observation keys)
lives in a declarative YAML profile under ``configs/robots/<robot_id>.yaml``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ROBOT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_UNRESOLVED_VAR_RE = re.compile(r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*\}|[A-Za-z_][A-Za-z0-9_]*)")

VALID_CONTROL_MODES = frozenset({"mit", "position_velocity", "position", "delta_position", "torque", "locked"})
VALID_ACTION_MODES = frozenset({"delta_qpos", "target_qpos", "torque"})
VALID_BASE_TYPES = frozenset({"fixed", "omni", "swerve", "diff"})
VALID_CAMERA_KINDS = frozenset({"mono", "stereo", "fisheye", "rgbd"})
VALID_CAMERA_ROLES = frozenset({"", "head", "wrist", "external", "third_person", "chest", "other"})
VALID_SHUTTER_TYPES = frozenset({"global", "rolling"})
VALID_DYNAMICS_BACKENDS = frozenset({"mujoco", "mujoco_sysid", "hybrid"})
VALID_ADAPTERS = frozenset({"", "generic_mujoco"})
VALID_MOUNT_SIDES = frozenset({"", "left", "right"})
_ARM_GROUPS = ("arm", "left_arm", "right_arm")


def json_sanitize(obj: Any) -> Any:
    """Recursively convert Paths/tuples/sets to JSON-friendly primitives."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, set):
        return sorted(json_sanitize(v) for v in obj)
    return obj


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_dict(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(json_sanitize(dict(payload)), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _expand_path(raw: Any, *, base: Path, field_name: str) -> Path | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, (str, Path)):
        raise TypeError(f"{field_name} must be a path string, got {type(raw).__name__}")
    text = os.path.expandvars(str(raw).strip())
    if _UNRESOLVED_VAR_RE.search(text):
        raise ValueError(f"{field_name} contains unresolved env var: {raw!r}")
    p = Path(text).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def _req_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{name} must be <= {hi}, got {f}")
    return f


def _req_int(val: Any, name: str, *, lo: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be int, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{name} must be >= {lo}, got {val}")
    return val


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be bool, got {val!r}")
    return val


def _req_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


@dataclass(frozen=True)
class JointProfile:
    """Single actuated (or explicitly locked) joint declaration."""

    name: str
    group: str = "arm"  # "arm" | "left_arm" | "right_arm" | "head" | "torso" | "gripper" | "base"
    slot: int = 0  # 0-based index in controller action vector
    actuator_name: str = ""  # MuJoCo actuator name (defaults to joint name if empty)
    control_mode: str = "position"  # "mit" | "position_velocity" | "position" | "delta_position" | "torque" | "locked"
    max_torque_nm: float = 40.0
    kp_nominal: float = 50.0
    kd_nominal: float = 3.0
    action_scale: float = 0.1  # per-step delta scale (rad or m) when action_space.mode == "delta_qpos"
    ctrl_range: tuple[float, float] | None = None
    locked_value: float | None = None

    def __post_init__(self) -> None:
        if self.control_mode not in VALID_CONTROL_MODES:
            raise ValueError(f"Joint {self.name}: invalid control_mode {self.control_mode!r}")
        if self.slot < 0:
            raise ValueError(f"Joint {self.name}: slot must be >= 0, got {self.slot}")
        if self.max_torque_nm < 0 or not math.isfinite(self.max_torque_nm):
            raise ValueError(f"Joint {self.name}: max_torque_nm must be >= 0")
        if self.action_scale <= 0 or not math.isfinite(self.action_scale):
            raise ValueError(f"Joint {self.name}: action_scale must be > 0")
        if self.control_mode == "locked" and self.locked_value is None:
            raise ValueError(f"Joint {self.name}: control_mode='locked' requires locked_value")

    @property
    def effective_actuator(self) -> str:
        return self.actuator_name or self.name


@dataclass(frozen=True)
class CameraProfile:
    """Single RGB/RGBD camera declaration."""

    name: str
    mount_link: str = "base_link"
    mujoco_camera: str = ""  # MuJoCo <camera name="..."> (defaults to name)
    role: str = ""  # "head" | "wrist" | "external" | "third_person" | "chest" | "other"
    mount_side: str = ""  # "" | "left" | "right"
    kind: str = "mono"
    shutter: str = "global"
    width: int = 128
    height: int = 128
    fps: float = 30.0
    used_in_closed_loop: bool = True

    def __post_init__(self) -> None:
        if self.kind not in VALID_CAMERA_KINDS:
            raise ValueError(f"Camera {self.name}: invalid kind {self.kind!r}")
        if self.role not in VALID_CAMERA_ROLES:
            raise ValueError(f"Camera {self.name}: invalid role {self.role!r}")
        if self.mount_side not in VALID_MOUNT_SIDES:
            raise ValueError(f"Camera {self.name}: invalid mount_side {self.mount_side!r}")
        if self.shutter not in VALID_SHUTTER_TYPES:
            raise ValueError(f"Camera {self.name}: invalid shutter {self.shutter!r}")
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError(f"Camera {self.name}: width, height, and fps must be > 0")

    @property
    def effective_role(self) -> str:
        if self.role:
            return self.role
        low = self.name.lower()
        if "wrist" in low or "hand" in low:
            return "wrist"
        if "head" in low:
            return "head"
        if "front" in low or "overhead" in low or "external" in low:
            return "external"
        return "other"

    @property
    def effective_mujoco_camera(self) -> str:
        return self.mujoco_camera or self.name


@dataclass(frozen=True)
class ActionSpaceSpec:
    """Configurable robot action-space specification."""

    mode: str = "delta_qpos"  # "delta_qpos" | "target_qpos" | "torque"
    control_hz: float = 20.0
    action_clip: float = 1.0
    ema_alpha: float = 1.0  # 1.0 = no smoothing; <1.0 applies exponential action smoothing
    base_velocity_limits: tuple[float, float, float] = (0.4, 0.4, 0.8)  # (vx, vy, wz) for mobile bases

    def __post_init__(self) -> None:
        if self.mode not in VALID_ACTION_MODES:
            raise ValueError(f"ActionSpaceSpec.mode must be in {sorted(VALID_ACTION_MODES)}, got {self.mode!r}")
        if self.control_hz <= 0 or not math.isfinite(self.control_hz):
            raise ValueError(f"ActionSpaceSpec.control_hz must be > 0, got {self.control_hz}")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError(f"ActionSpaceSpec.ema_alpha must be in (0, 1], got {self.ema_alpha}")


@dataclass(frozen=True)
class DynamicsSpec:
    """Configurable robot simulation & domain randomization dynamics specification."""

    sim_timestep_s: float = 0.002
    backend: str = "mujoco"
    action_delay_steps: int = 0
    joint_damping_scale_range: tuple[float, float] = (1.0, 1.0)
    joint_frictionloss_scale_range: tuple[float, float] = (1.0, 1.0)
    body_mass_scale_range: tuple[float, float] = (1.0, 1.0)
    obs_noise_std: float = 0.0
    action_noise_std: float = 0.0
    # Opt-in robot-agnostic Sim2Real DR extensions (all default OFF; zero RNG drawn when disabled):
    joint_zero_bias_rad: tuple[tuple[str, tuple[float, float]], ...] = ()
    support_real_friction: bool = False
    contact_mechanics_adr: bool = False

    def __post_init__(self) -> None:
        if self.sim_timestep_s <= 0 or not math.isfinite(self.sim_timestep_s):
            raise ValueError(f"DynamicsSpec.sim_timestep_s must be > 0, got {self.sim_timestep_s}")
        if self.backend not in VALID_DYNAMICS_BACKENDS:
            raise ValueError(f"DynamicsSpec.backend must be in {sorted(VALID_DYNAMICS_BACKENDS)}, got {self.backend!r}")
        if self.action_delay_steps < 0:
            raise ValueError("DynamicsSpec.action_delay_steps must be >= 0")
        for jname, (lo, hi) in self.joint_zero_bias_rad:
            if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
                raise ValueError(f"DynamicsSpec.joint_zero_bias_rad[{jname!r}] invalid range {(lo, hi)}")


@dataclass(frozen=True)
class ObservationSpec:
    """Configurable robot proprioception and task-state observation keys."""

    include_joint_pos: bool = True
    include_joint_vel: bool = True
    include_ee_pose: bool = True
    ee_sites: tuple[str, ...] = ()
    tracked_bodies: tuple[str, ...] = ()
    privileged_bodies: tuple[str, ...] = ()
    image_size: tuple[int, int] = (64, 64)  # (height, width) for visual policy rendering


@dataclass(frozen=True)
class RobotAssets:
    """Robot model asset paths resolved relative to the RobotProfile YAML."""

    physics_model: Path  # URDF (.urdf) or MuJoCo MJCF (.xml)
    controller_model: Path | None = None
    package_roots: tuple[Path, ...] = ()


@dataclass(frozen=True)
class RobotProfile:
    """Complete, robot-agnostic specification for CodeScaff."""

    robot_id: str
    profile_path: Path
    description: str
    assets: RobotAssets
    joints: tuple[JointProfile, ...]
    cameras: tuple[CameraProfile, ...] = ()
    schema_version: int = 1
    simulation_only: bool = True
    adapter: str = "generic_mujoco"
    base_type: str = "fixed"
    base_joint_names: tuple[str, ...] = ()
    trunk_joint_names: tuple[str, ...] = ()
    finger_bodies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    gripper_opening: dict[str, float] = field(default_factory=dict)
    has_grippers: bool = False
    action_space: ActionSpaceSpec = field(default_factory=ActionSpaceSpec)
    dynamics: DynamicsSpec = field(default_factory=DynamicsSpec)
    observations: ObservationSpec = field(default_factory=ObservationSpec)

    def __post_init__(self) -> None:
        if not _ROBOT_ID_RE.match(self.robot_id):
            raise ValueError(f"Invalid robot_id {self.robot_id!r}; must match {_ROBOT_ID_RE.pattern}")
        if self.adapter not in VALID_ADAPTERS:
            raise ValueError(f"Unsupported adapter {self.adapter!r}; expected one of {sorted(VALID_ADAPTERS)}")
        if self.base_type not in VALID_BASE_TYPES:
            raise ValueError(f"Invalid base_type {self.base_type!r}; expected one of {sorted(VALID_BASE_TYPES)}")
        if not self.joints:
            raise ValueError(f"RobotProfile {self.robot_id}: joints must be non-empty")
        seen_names: set[str] = set()
        seen_slots: set[int] = set()
        for j in self.joints:
            if j.name in seen_names:
                raise ValueError(f"RobotProfile {self.robot_id}: duplicate joint {j.name!r}")
            seen_names.add(j.name)
            if j.control_mode != "locked":
                if j.slot in seen_slots:
                    raise ValueError(f"RobotProfile {self.robot_id}: duplicate actuated slot {j.slot}")
                seen_slots.add(j.slot)
        seen_cams: set[str] = set()
        for c in self.cameras:
            if c.name in seen_cams:
                raise ValueError(f"RobotProfile {self.robot_id}: duplicate camera {c.name!r}")
            seen_cams.add(c.name)

    @property
    def physics_urdf(self) -> Path:
        """Backward-compatible alias for ``assets.physics_model``."""
        return self.assets.physics_model

    @property
    def actuated_joints(self) -> tuple[JointProfile, ...]:
        return tuple(sorted((j for j in self.joints if j.control_mode != "locked"), key=lambda j: j.slot))

    @property
    def locked_joints(self) -> tuple[JointProfile, ...]:
        return tuple(j for j in self.joints if j.control_mode == "locked")

    @property
    def arm_joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.actuated_joints if j.group in _ARM_GROUPS)

    @property
    def gripper_joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.actuated_joints if j.group == "gripper")

    @property
    def action_joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.actuated_joints)

    @property
    def action_dim(self) -> int:
        base_extra = 3 if (self.base_type in ("omni", "swerve") and not self.base_joint_names) else 0
        return len(self.actuated_joints) + base_extra

    @property
    def closed_loop_cameras(self) -> tuple[CameraProfile, ...]:
        return tuple(c for c in self.cameras if c.used_in_closed_loop)

    def embodiment_summary(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "adapter": self.adapter or "generic_mujoco",
            "simulation_only": self.simulation_only,
            "base_type": self.base_type,
            "dof_count": len(self.actuated_joints),
            "action_dim": self.action_dim,
            "arm_joints": list(self.arm_joint_names),
            "gripper_joints": list(self.gripper_joint_names),
            "base_joints": list(self.base_joint_names),
            "trunk_joints": list(self.trunk_joint_names),
            "has_grippers": self.has_grippers,
            "cameras": [
                {
                    "name": c.name,
                    "role": c.effective_role,
                    "resolution": [c.width, c.height],
                    "closed_loop": c.used_in_closed_loop,
                }
                for c in self.cameras
            ],
            "action_mode": self.action_space.mode,
            "control_hz": self.action_space.control_hz,
            "sim_timestep_s": self.dynamics.sim_timestep_s,
        }

    def to_dict(self) -> dict[str, Any]:
        return json_sanitize(dataclasses.asdict(self))


def canonical_model_fingerprint(model_path: Path, *, package_roots: Sequence[Path] = ()) -> tuple[str, dict[str, str]]:
    """Deterministic SHA256 fingerprint for an MJCF (.xml) or URDF (.urdf) model and its referenced local assets."""
    p = Path(model_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Robot model not found: {p}")
    root = ET.parse(p).getroot()
    model_sha = sha256_file(p)
    asset_hashes: dict[str, str] = {}

    if root.tag == "mujoco":
        visited: set[Path] = set()

        def _walk_mjcf(xml_path: Path) -> None:
            rp = xml_path.resolve()
            if rp in visited:
                return
            visited.add(rp)
            tree_root = ET.parse(rp).getroot()
            comp = tree_root.find("compiler")
            assetdir = (comp.attrib.get("assetdir", "") if comp is not None else "").strip()
            meshdir = (comp.attrib.get("meshdir", assetdir) if comp is not None else assetdir).strip()
            texturedir = (comp.attrib.get("texturedir", assetdir) if comp is not None else assetdir).strip()
            base_dir = rp.parent
            for inc in tree_root.iter("include"):
                fname = inc.attrib.get("file", "").strip()
                if not fname:
                    continue
                inc_p = (base_dir / fname).resolve()
                if not inc_p.is_file():
                    raise FileNotFoundError(f"MJCF include not found: {inc_p} (from {rp})")
                asset_hashes[f"include:{fname}"] = sha256_file(inc_p)
                _walk_mjcf(inc_p)
            for tag, sub in (("mesh", meshdir), ("texture", texturedir), ("hfield", assetdir), ("skin", assetdir)):
                for el in tree_root.iter(tag):
                    fname = el.attrib.get("file", "").strip()
                    if not fname:
                        continue
                    cand = (base_dir / sub / fname).resolve() if sub else (base_dir / fname).resolve()
                    if not cand.is_file():
                        raise FileNotFoundError(f"MJCF {tag} asset not found: {cand} (from {rp})")
                    asset_hashes[f"{tag}:{fname}"] = sha256_file(cand)

        _walk_mjcf(p)
    else:
        pkg_map = {Path(r).resolve().name: Path(r).resolve() for r in package_roots}
        for mesh in root.iter("mesh"):
            fname = mesh.attrib.get("filename", "").strip()
            if not fname:
                continue
            if fname.startswith("package://"):
                rest = fname[len("package://") :]
                pkg_name, _, sub = rest.partition("/")
                if pkg_name in pkg_map:
                    cand = (pkg_map[pkg_name] / sub).resolve()
                    if not cand.is_file():
                        raise FileNotFoundError(f"URDF package mesh not found: {cand} ({fname})")
                    asset_hashes[fname] = sha256_file(cand)
                else:
                    asset_hashes[fname] = f"uri:{fname}"
            else:
                cand = Path(fname) if Path(fname).is_absolute() else (p.parent / fname).resolve()
                if not cand.is_file():
                    raise FileNotFoundError(f"URDF mesh not found: {cand} (from {p})")
                asset_hashes[fname] = sha256_file(cand)

    combined = digest_dict({"model_sha256": model_sha, "assets": asset_hashes})
    return combined, asset_hashes


def profile_fingerprint(profile: RobotProfile) -> str:
    """Compute a deterministic calibration/embodiment fingerprint for ``profile``."""
    model_sha, assets = canonical_model_fingerprint(
        profile.assets.physics_model, package_roots=profile.assets.package_roots
    )
    payload = {
        "robot_id": profile.robot_id,
        "adapter": profile.adapter,
        "base_type": profile.base_type,
        "joints": [dataclasses.asdict(j) for j in profile.joints],
        "cameras": [dataclasses.asdict(c) for c in profile.cameras],
        "action_space": dataclasses.asdict(profile.action_space),
        "dynamics": dataclasses.asdict(profile.dynamics),
        "observations": dataclasses.asdict(profile.observations),
        "model_fingerprint": model_sha,
        "model_assets": assets,
    }
    return digest_dict(payload)


def load_robot_profile(path: str | Path) -> RobotProfile:
    """Load and validate a RobotProfile YAML file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"RobotProfile YAML not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"RobotProfile YAML must be a mapping: {p}")

    base = p.parent
    robot_id = _req_str(raw.get("robot_id"), "robot_id")
    description = str(raw.get("description", "")).strip()
    schema_version = _req_int(raw.get("schema_version", 1), "schema_version", lo=1)
    simulation_only = _req_bool(raw.get("simulation_only", True), "simulation_only")
    adapter = str(raw.get("adapter", "generic_mujoco")).strip() or "generic_mujoco"
    base_type = _req_str(raw.get("base_type", "fixed"), "base_type")

    raw_assets = raw.get("assets")
    if not isinstance(raw_assets, dict):
        raise ValueError(f"RobotProfile {robot_id}: missing 'assets' mapping")
    phys_raw = raw_assets.get("physics_model") or raw_assets.get("physics_urdf")
    phys = _expand_path(phys_raw, base=base, field_name="assets.physics_model")
    if phys is None:
        raise ValueError(f"RobotProfile {robot_id}: assets.physics_model (or assets.physics_urdf) is required")
    ctrl = _expand_path(
        raw_assets.get("controller_model") or raw_assets.get("controller_urdf"),
        base=base,
        field_name="assets.controller_model",
    )
    pkg_roots_raw = raw_assets.get("package_roots") or []
    pkg_roots = tuple(
        pr
        for item in pkg_roots_raw
        if (pr := _expand_path(item, base=base, field_name="assets.package_roots")) is not None
    )
    assets = RobotAssets(physics_model=phys, controller_model=ctrl, package_roots=pkg_roots)

    raw_joints = raw.get("joints")
    if not isinstance(raw_joints, list) or not raw_joints:
        raise ValueError(f"RobotProfile {robot_id}: 'joints' must be a non-empty list")
    joints: list[JointProfile] = []
    for idx, item in enumerate(raw_joints):
        if not isinstance(item, dict):
            raise ValueError(f"RobotProfile {robot_id}: joints[{idx}] must be a mapping")
        cr = item.get("ctrl_range")
        ctrl_range: tuple[float, float] | None = None
        if cr is not None:
            if not isinstance(cr, (list, tuple)) or len(cr) != 2:
                raise ValueError(f"joints[{idx}].ctrl_range must be [low, high]")
            ctrl_range = (_req_float(cr[0], f"joints[{idx}].ctrl_range[0]"), _req_float(cr[1], f"joints[{idx}].ctrl_range[1]"))
        joints.append(
            JointProfile(
                name=_req_str(item.get("name"), f"joints[{idx}].name"),
                group=str(item.get("group", "arm")).strip(),
                slot=_req_int(item.get("slot", idx), f"joints[{idx}].slot", lo=0),
                actuator_name=str(item.get("actuator_name", "")).strip(),
                control_mode=str(item.get("control_mode", "position")).strip(),
                max_torque_nm=_req_float(item.get("max_torque_nm", 40.0), f"joints[{idx}].max_torque_nm", lo=0.0),
                kp_nominal=_req_float(item.get("kp_nominal", 50.0), f"joints[{idx}].kp_nominal", lo=0.0),
                kd_nominal=_req_float(item.get("kd_nominal", 3.0), f"joints[{idx}].kd_nominal", lo=0.0),
                action_scale=_req_float(item.get("action_scale", 0.1), f"joints[{idx}].action_scale", lo=1e-6),
                ctrl_range=ctrl_range,
                locked_value=(
                    _req_float(item["locked_value"], f"joints[{idx}].locked_value")
                    if item.get("locked_value") is not None
                    else None
                ),
            )
        )

    cameras: list[CameraProfile] = []
    for idx, item in enumerate(raw.get("cameras") or []):
        if not isinstance(item, dict):
            raise ValueError(f"RobotProfile {robot_id}: cameras[{idx}] must be a mapping")
        cameras.append(
            CameraProfile(
                name=_req_str(item.get("name"), f"cameras[{idx}].name"),
                mount_link=str(item.get("mount_link", "base_link")).strip(),
                mujoco_camera=str(item.get("mujoco_camera", "")).strip(),
                role=str(item.get("role", "")).strip(),
                mount_side=str(item.get("mount_side", "")).strip(),
                kind=str(item.get("kind", "mono")).strip(),
                shutter=str(item.get("shutter", "global")).strip(),
                width=_req_int(item.get("width", 128), f"cameras[{idx}].width", lo=1),
                height=_req_int(item.get("height", 128), f"cameras[{idx}].height", lo=1),
                fps=_req_float(item.get("fps", 30.0), f"cameras[{idx}].fps", lo=0.1),
                used_in_closed_loop=_req_bool(item.get("used_in_closed_loop", True), f"cameras[{idx}].used_in_closed_loop"),
            )
        )

    raw_act = raw.get("action_space") or {}
    bvl = raw_act.get("base_velocity_limits", [0.4, 0.4, 0.8])
    action_space = ActionSpaceSpec(
        mode=str(raw_act.get("mode", "delta_qpos")).strip(),
        control_hz=_req_float(raw_act.get("control_hz", 20.0), "action_space.control_hz", lo=0.1),
        action_clip=_req_float(raw_act.get("action_clip", 1.0), "action_space.action_clip", lo=1e-6),
        ema_alpha=_req_float(raw_act.get("ema_alpha", 1.0), "action_space.ema_alpha", lo=1e-6, hi=1.0),
        base_velocity_limits=(float(bvl[0]), float(bvl[1]), float(bvl[2])),
    )

    raw_dyn = raw.get("dynamics") or {}
    sim_dt = raw_dyn.get("sim_timestep_s", raw.get("sim_timestep_s", 0.002))
    dyn_backend = raw_dyn.get("backend", raw.get("dynamics_backend", "mujoco"))
    dr_damp = raw_dyn.get("joint_damping_scale_range", [1.0, 1.0])
    dr_fric = raw_dyn.get("joint_frictionloss_scale_range", [1.0, 1.0])
    dr_mass = raw_dyn.get("body_mass_scale_range", [1.0, 1.0])
    raw_bias = raw_dyn.get("joint_zero_bias_rad") or {}
    if not isinstance(raw_bias, dict):
        raise ValueError("dynamics.joint_zero_bias_rad must be a mapping of joint_name -> [lo, hi]")
    zero_bias_items: list[tuple[str, tuple[float, float]]] = []
    for k, v in sorted(raw_bias.items()):
        if isinstance(v, (list, tuple)) and len(v) == 2:
            zero_bias_items.append((str(k), (float(v[0]), float(v[1]))))
        elif isinstance(v, (int, float)):
            amp = abs(float(v))
            zero_bias_items.append((str(k), (-amp, amp)))
        else:
            raise ValueError(f"dynamics.joint_zero_bias_rad[{k!r}] must be [lo, hi] or scalar amplitude")
    dynamics = DynamicsSpec(
        sim_timestep_s=_req_float(sim_dt, "dynamics.sim_timestep_s", lo=1e-5),
        backend=str(dyn_backend).strip(),
        action_delay_steps=_req_int(raw_dyn.get("action_delay_steps", 0), "dynamics.action_delay_steps", lo=0),
        joint_damping_scale_range=(float(dr_damp[0]), float(dr_damp[1])),
        joint_frictionloss_scale_range=(float(dr_fric[0]), float(dr_fric[1])),
        body_mass_scale_range=(float(dr_mass[0]), float(dr_mass[1])),
        obs_noise_std=_req_float(raw_dyn.get("obs_noise_std", 0.0), "dynamics.obs_noise_std", lo=0.0),
        action_noise_std=_req_float(raw_dyn.get("action_noise_std", 0.0), "dynamics.action_noise_std", lo=0.0),
        joint_zero_bias_rad=tuple(zero_bias_items),
        support_real_friction=_req_bool(raw_dyn.get("support_real_friction", False), "dynamics.support_real_friction"),
        contact_mechanics_adr=_req_bool(raw_dyn.get("contact_mechanics_adr", False), "dynamics.contact_mechanics_adr"),
    )

    raw_obs = raw.get("observations") or {}
    img_sz = raw_obs.get("image_size", [64, 64])
    observations = ObservationSpec(
        include_joint_pos=_req_bool(raw_obs.get("include_joint_pos", True), "observations.include_joint_pos"),
        include_joint_vel=_req_bool(raw_obs.get("include_joint_vel", True), "observations.include_joint_vel"),
        include_ee_pose=_req_bool(raw_obs.get("include_ee_pose", True), "observations.include_ee_pose"),
        ee_sites=tuple(str(x) for x in (raw_obs.get("ee_sites") or ())),
        tracked_bodies=tuple(str(x) for x in (raw_obs.get("tracked_bodies") or ())),
        privileged_bodies=tuple(str(x) for x in (raw_obs.get("privileged_bodies") or ())),
        image_size=(_req_int(img_sz[0], "observations.image_size[0]", lo=8), _req_int(img_sz[1], "observations.image_size[1]", lo=8)),
    )

    finger_bodies = {
        str(k): tuple(str(x) for x in v)
        for k, v in (raw.get("finger_bodies") or {}).items()
        if isinstance(v, (list, tuple))
    }
    gripper_opening = {
        str(k): _req_float(v, f"gripper_opening.{k}", lo=0.0)
        for k, v in (raw.get("gripper_opening") or {}).items()
    }

    return RobotProfile(
        robot_id=robot_id,
        profile_path=p,
        description=description,
        assets=assets,
        joints=tuple(joints),
        cameras=tuple(cameras),
        schema_version=schema_version,
        simulation_only=simulation_only,
        adapter=adapter,
        base_type=base_type,
        base_joint_names=tuple(str(x) for x in (raw.get("base_joint_names") or ())),
        trunk_joint_names=tuple(str(x) for x in (raw.get("trunk_joint_names") or ())),
        finger_bodies=finger_bodies,
        gripper_opening=gripper_opening,
        has_grippers=_req_bool(raw.get("has_grippers", bool(gripper_opening or any(j.group == "gripper" for j in joints))), "has_grippers"),
        action_space=action_space,
        dynamics=dynamics,
        observations=observations,
    )
