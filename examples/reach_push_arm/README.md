# Minimal Standalone Example: 3-DoF Reach-and-Push Arm

This example verifies the entire **CodeScaff** method end-to-end using a 100% procedural MuJoCo robot (`robot.xml`, zero proprietary assets or external mesh downloads):

1. **Robot Model Audit** (`codescaff.robot.audit_robot_model`)
2. **Stage 0.5 — Graph-as-Policy Scaffold** (`GraphAsPolicyPushScaffold` → canonical `table.npz` + exam-disjoint `exam_starts.npz`)
3. **Stage 1 — Demonstration-Guided FlashSAC** (`PerDemoRFCLCurriculum` reverse/forward curriculum + Shared Frontier + `DemoGuideController` JSRL prefixes + Nair Q-filtered BC)
4. **Stage 2 — Teacher Visual Rollouts** (real multi-camera `overhead` + `wrist` MuJoCo offscreen RGB rendering)
5. **Stage 3 — Visual Action-Chunk BC + SWA** + `PolicyDataContract` validation
6. **Stage 4 — Iterative DAgger** (student rollouts + exact-state MuJoCo save/restore teacher relabelling + acceptance gating)
7. **Stage 5 — Held-Out Exam Evaluation**

## Quick Run

```bash
# 1. Inspect & audit the robot profile
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml

# 2. Run the full 5-stage pipeline
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

[CUDA, Warp and multi-GPU commands](../../README.md#cuda-mujoco-warp-and-multi-gpu-training)
