"""CodeScaff Portable Pipeline Schema, Runners, Overlap Gate, Catalog, and Doctor."""

from codescaff.pipeline.catalog import (
    CATALOG_SECTIONS,
    SHOW_CONFIG_SECTIONS,
    build_catalog,
    build_show_config,
    default_configs_dir,
    format_catalog_text,
)
from codescaff.pipeline.doctor import DoctorCheck, DoctorReport, run_doctor
from codescaff.pipeline.overlap import EXAM_LINF, near_mask, overlap_count, repeats
from codescaff.pipeline.runner import LocalRunner, RunResult, SlurmRunner
from codescaff.pipeline.schema import PIPELINE_STAGES, PipelineSpec, RuntimeEnv, apply_dotted_overrides
from codescaff.pipeline.stage import StageManifest, atomic_write_json, compute_stage_digest

__all__ = [
    "CATALOG_SECTIONS",
    "DoctorCheck",
    "DoctorReport",
    "EXAM_LINF",
    "LocalRunner",
    "PIPELINE_STAGES",
    "PipelineSpec",
    "RunResult",
    "RuntimeEnv",
    "SHOW_CONFIG_SECTIONS",
    "SlurmRunner",
    "StageManifest",
    "apply_dotted_overrides",
    "atomic_write_json",
    "build_catalog",
    "build_show_config",
    "compute_stage_digest",
    "default_configs_dir",
    "format_catalog_text",
    "near_mask",
    "overlap_count",
    "repeats",
    "run_doctor",
]
