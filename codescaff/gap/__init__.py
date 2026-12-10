"""CodeScaff Stage 0.5 — Graph-as-Policy Scaffold Synthesis & Demo Table Builder."""

from codescaff.gap.scaffold import (
    ExternalAgentBridge,
    ScaffoldCollectionConfig,
    ScaffoldCollectionReport,
    ScaffoldProgram,
    collect_scaffold_demos,
    load_demo_table,
    load_upstream_pins,
    save_demo_table,
)

__all__ = [
    "ExternalAgentBridge",
    "ScaffoldCollectionConfig",
    "ScaffoldCollectionReport",
    "ScaffoldProgram",
    "collect_scaffold_demos",
    "load_demo_table",
    "load_upstream_pins",
    "save_demo_table",
]
