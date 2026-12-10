"""CodeScaff Stages 2-5: Visual Dataset, Multi-Camera BC, Iterative DAgger, and Evaluation."""

from codescaff.distill.bc import (
    TeacherRolloutConfig,
    VisualBCConfig,
    collect_teacher_visual_demos,
    train_visual_bc,
)
from codescaff.distill.dagger import DaggerConfig, run_dagger
from codescaff.distill.dataset import PolicyDataContract, VisualDemoDataset, VisualEpisode
from codescaff.distill.evaluate import (
    EvalConfig,
    check_exam_disjoint,
    evaluate_state_policy,
    evaluate_visual_policy,
)
from codescaff.distill.policy import (
    VisualActionChunkPolicy,
    VisualPolicyConfig,
    average_checkpoints_swa,
)

__all__ = [
    "DaggerConfig",
    "EvalConfig",
    "PolicyDataContract",
    "TeacherRolloutConfig",
    "VisualActionChunkPolicy",
    "VisualBCConfig",
    "VisualDemoDataset",
    "VisualEpisode",
    "VisualPolicyConfig",
    "average_checkpoints_swa",
    "check_exam_disjoint",
    "collect_teacher_visual_demos",
    "evaluate_state_policy",
    "evaluate_visual_policy",
    "run_dagger",
    "train_visual_bc",
]
