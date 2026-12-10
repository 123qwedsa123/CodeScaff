"""Static and physical MuJoCo audit for any URDF or MJCF declared in a ``RobotProfile``."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from codescaff.robot.profile import RobotProfile, canonical_model_fingerprint


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class AuditReport:
    robot_id: str
    model_path: str
    model_fingerprint: str
    passed: bool
    checks: tuple[AuditCheck, ...]

    @property
    def ok(self) -> bool:
        return self.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "robot_id": self.robot_id,
            "model_path": self.model_path,
            "model_fingerprint": self.model_fingerprint,
            "passed": self.passed,
            "ok": self.passed,
            "checks": [asdict(c) for c in self.checks],
        }

    def format_text(self) -> str:
        header = "PASS" if self.passed else "FAIL"
        lines = [f"Model Audit ({self.robot_id}): {header} [fp={self.model_fingerprint[:12]}]"]
        for c in self.checks:
            tag = "PASS" if c.passed else "FAIL"
            lines.append(f"  [{tag}] {c.name}: {c.detail}")
        return "\n".join(lines)


def audit_robot_model(profile: RobotProfile, *, out_json: Path | None = None) -> AuditReport:
    """Validate XML integrity, asset closure, MuJoCo compilation, joints, cameras, and dynamics stability."""
    checks: list[AuditCheck] = []
    model_path = profile.assets.physics_model
    fp = ""

    # 1. File & asset closure fingerprint
    try:
        fp, assets = canonical_model_fingerprint(model_path, package_roots=profile.assets.package_roots)
        checks.append(AuditCheck("model.asset_closure", True, f"fp={fp[:12]} assets={len(assets)}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(AuditCheck("model.asset_closure", False, f"{type(exc).__name__}: {exc}"))
        report = AuditReport(profile.robot_id, str(model_path), fp, False, tuple(checks))
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return report

    # 2. XML root sanity
    root = ET.parse(model_path).getroot()
    is_mjcf = root.tag == "mujoco"
    checks.append(AuditCheck("model.xml_root", root.tag in ("mujoco", "robot"), f"root=<{root.tag}>"))

    # 3. Compile in MuJoCo
    try:
        m = mujoco.MjModel.from_xml_path(str(model_path))
        checks.append(
            AuditCheck(
                "mujoco.compile",
                True,
                f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} ncam={m.ncam}",
            )
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(AuditCheck("mujoco.compile", False, f"{type(exc).__name__}: {exc}"))
        report = AuditReport(profile.robot_id, str(model_path), fp, False, tuple(checks))
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return report

    # 4. Every profile joint exists in compiled model
    missing_joints = [
        j.name for j in profile.joints if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name) < 0
    ]
    checks.append(
        AuditCheck(
            "robot.joints_present",
            not missing_joints,
            "all profile joints found" if not missing_joints else f"missing joints: {missing_joints}",
        )
    )

    # 5. Actuators present for actuated joints (MJCF) or warn if pure URDF
    if is_mjcf:
        missing_act = [
            j.effective_actuator
            for j in profile.actuated_joints
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j.effective_actuator) < 0
        ]
        checks.append(
            AuditCheck(
                "robot.actuators_present",
                not missing_act,
                "all actuated joints have MuJoCo actuators"
                if not missing_act
                else f"missing actuators: {missing_act}",
            )
        )

    # 6. Closed-loop cameras present in MJCF
    if is_mjcf and profile.closed_loop_cameras:
        missing_cams = [
            c.effective_mujoco_camera
            for c in profile.closed_loop_cameras
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c.effective_mujoco_camera) < 0
        ]
        checks.append(
            AuditCheck(
                "robot.cameras_present",
                not missing_cams,
                f"{len(profile.closed_loop_cameras)} closed-loop camera(s) found"
                if not missing_cams
                else f"missing cameras: {missing_cams}",
            )
        )

    # 7. Positive finite masses & inertias for non-world bodies
    bad_mass = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        for b in range(1, m.nbody)
        if not np.isfinite(m.body_mass[b]) or m.body_mass[b] < 0.0 or not np.all(np.isfinite(m.body_inertia[b]))
    ]
    checks.append(
        AuditCheck(
            "physics.inertia_finite",
            not bad_mass,
            "all body masses & inertias finite" if not bad_mass else f"invalid bodies: {bad_mass}",
        )
    )

    # 8. Forward & 10-step rollout numerical stability
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(10):
        mujoco.mj_step(m, d)
    stable = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
    checks.append(AuditCheck("physics.step_stability", stable, "10-step forward rollout finite"))

    passed = all(c.passed for c in checks)
    report = AuditReport(profile.robot_id, str(model_path), fp, passed, tuple(checks))
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
