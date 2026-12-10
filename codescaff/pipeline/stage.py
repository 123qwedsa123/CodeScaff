"""Stage manifest, atomic JSON persistence, and content-addressed stage caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON atomically via a sibling temporary file + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def compute_stage_digest(
    stage_name: str,
    config: Mapping[str, Any],
    upstream_digests: Mapping[str, str] | None = None,
) -> str:
    """Deterministic SHA-256 input digest for stage caching."""
    blob = json.dumps(
        {
            "stage": stage_name,
            "config": config,
            "upstream": dict(sorted((upstream_digests or {}).items())),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


@dataclass
class StageManifest:
    """Immutable record saved at ``<stage_dir>/manifest.json`` on stage completion."""

    stage: str
    status: str  # "completed", "failed", "skipped"
    input_digest: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    outputs: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def save(self, stage_dir: str | Path) -> Path:
        return atomic_write_json(Path(stage_dir) / "manifest.json", asdict(self))

    @classmethod
    def load(cls, stage_dir: str | Path) -> "StageManifest | None":
        p = Path(stage_dir) / "manifest.json"
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            stage=str(data["stage"]),
            status=str(data["status"]),
            input_digest=str(data["input_digest"]),
            created_at=str(data.get("created_at", "")),
            outputs=dict(data.get("outputs") or {}),
            metrics=dict(data.get("metrics") or {}),
        )
