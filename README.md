# CodeScaff

**English** · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

[Project website and demos](https://123qwedsa123.github.io/CodeScaff/)

**CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies**

Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi — *The University of Sydney* (arXiv preprint, 2026)

---

**CodeScaff** is a robot-agnostic framework for turning brittle agent-written or scripted manipulation programs (*scaffolds*) into closed-loop visuomotor policies without hand-crafted dense reward engineering:

1. **Stage 0.5 — Graph-as-Policy Scaffold Synthesis (`codescaff.gap`)**: Execute an agent-written or scripted `ScaffoldProgram` to collect seed demonstrations (`table.npz`) and exam-disjoint opening sets (`exam_starts.npz`).
2. **Stage 1 — Demonstration-Guided FlashSAC (`codescaff.rl`)**: Train a state-based teacher policy with **FlashSAC** (unit-normalized categorical distributional critic), **Per-Demo Reverse/Forward Curriculum**, **Shared Frontier** (SPRT-gated normalized frontier), **Jump-RFCL + Probe-Teleport**, **JSRL DemoGuide** prefixes, and **Nair Q-filtered BC**.
3. **Stage 2 — Teacher Visual Rollouts (`codescaff.distill.bc`)**: Render multi-camera RGB observations and proprioception from the trained teacher on exam-disjoint openings, saving a self-describing `PolicyDataContract`.
4. **Stage 3 — Visual Action-Chunk BC + SWA (`codescaff.distill.bc`, `codescaff.distill.policy`)**: Distill the teacher into a multi-camera visuomotor action-chunk student policy with Stochastic Weight Averaging (SWA) and automated deploy-contract validation.
5. **Stage 4 — Iterative DAgger (`codescaff.distill.dagger`)**: Roll out the visual student under a configurable `beta` schedule, relabel every visited state with exact simulator state save/restore (`env.save_state()` / `env.load_state()`), pool trajectories, fine-tune with SWA, and gate round acceptance.
6. **Stage 5 — Closed-Loop Evaluation (`codescaff.distill.evaluate`)**: Evaluate scaffold, RL teacher, visual BC student, and DAgger student on strictly L-inf exam-disjoint held-out openings.

This public repository is **100% robot-agnostic and contains zero proprietary robot models, calibration files, or hardware drivers**. Any researcher can bring their own robot (URDF or MuJoCo MJCF) via a single YAML `RobotProfile`.

---

## Repository Layout

```text
codescaff/
  robot/        # Unified RobotProfile, RobotAdapter, GenericMujocoEnv, VectorMujocoEnv, URDF/MJCF audit
  gap/          # Stage 0.5 Graph-as-Policy scaffold protocol, demo table builder, upstream pins
  rl/           # Stage 1 FlashSAC, Reverse/Forward Curriculum, Shared Frontier, JSRL DemoGuide, recipes, trainer
  distill/      # Stages 2-5 VisualDemoDataset, VisualActionChunkPolicy + SWA, BC, DAgger, closed-loop eval
  pipeline/     # Portable YAML schema (extends/--set), stage manifests, Local/Slurm runners, overlap gate, CLI
  cli.py        # `python -m codescaff` entry point
configs/
  robots/       # Generic BYOR templates (single-arm, bimanual, mobile-bimanual)
  envs/         # Portable local & standard Slurm environment configs
  base/         # Base unified recipe and generic task template
examples/
  reach_push_arm/  # Completely standalone 3-DoF tabletop pushing example (procedural MuJoCo XML)
tests/          # Unit, integration, and end-to-end tests
```

---

## Installation

Python 3.10+ is recommended.

```bash
pip install -e ".[dev]"
```

On headless Linux servers without an X11 display, `GenericMujocoEnv` automatically selects `MUJOCO_GL=egl` before importing `mujoco` so multi-camera RGB rendering works out of the box.

Check your environment with:

```bash
python -m codescaff doctor
```

---

## Quick Start: Run the Minimal End-to-End Example

The standalone 3-DoF tabletop reach-and-push example (`examples/reach_push_arm/`) requires **zero external assets** and runs all 5 CodeScaff stages on CPU or GPU:

```bash
# 1. Inspect and audit the example robot model
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml

# 2. Run the complete 5-stage CodeScaff pipeline end-to-end
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

This verifies:
- MuJoCo model & profile audit
- Stage 0.5 Graph-as-Policy scaffold demo collection + exam-disjointness (`exam_overlap == 0`)
- Stage 1 FlashSAC updates, JSRL guided prefixes, Q-filtered BC, and Reverse/Forward + Shared Frontier curriculum progression
- Stage 2 multi-camera (`overhead`, `wrist`) RGB rendering
- Stage 3 Visual BC + SWA training loss decrease & deploy-contract validation
- Stage 4 Iterative DAgger exact-state relabelling & dataset pooling
- Stage 5 Held-out exam evaluation (`runs/reach_push_arm/summary.json`)

---

## CUDA, MuJoCo Warp and multi-GPU training

Install a CUDA-enabled build of PyTorch, then run from the repository root.

```bash
python -m pip install -e ".[warp]"
# Single GPU
python -m examples.reach_push_arm.run_end_to_end --device cuda --backend warp --out runs/warp
# Two GPUs on one host
torchrun --standalone --nproc-per-node=2 -m examples.reach_push_arm.run_end_to_end --device cuda --backend warp --out runs/ddp
```

The example selects Warp automatically when CUDA and the optional backend are available. Use `--backend mujoco` for CPU physics, or `--device cpu` to run entirely on CPU with a software rendering backend. The first Warp run may take extra time to compile kernels.

- Stage 1 runs batched MuJoCo Warp physics on each GPU. FlashSAC averages actor, critic and temperature gradients across workers and synchronizes curriculum outcomes and normalization statistics.
- Visual BC and DAgger fine-tuning use PyTorch DistributedDataParallel and a distributed sampler. Rank 0 collects the small example datasets, renders cameras, selects students and writes the checkpoints. Demonstration collection and evaluation use standard MuJoCo.
- `--steps` and `--num-envs` are per worker. Check `device`, `physics_backend`, `world_size`, `global_env_steps` and `distill_expert_source` in `summary.json`. Short example runs may use the scaffold for visual labels when the teacher has not learned the task.

To use a custom task, supply the same observation features and reward in a batched Torch callback for [WarpMujocoEnv](codescaff/robot/warp_env.py). See [the paired CPU and GPU hooks](examples/reach_push_arm/scaffold_program.py). The Warp path uses the profile's nominal dynamics and supports observation and action noise. CPU model randomization callbacks do not run on Warp.

## Bring Your Own Robot (BYOR)

1. Copy one of the generic robot templates in `configs/robots/`:
   - `configs/robots/generic_single_arm.yaml`
   - `configs/robots/generic_bimanual.yaml`
   - `configs/robots/mobile_bimanual_template.yaml`
2. Point `assets.physics_model` to your robot's URDF or MuJoCo MJCF file, declare your joints, cameras, action space (`delta_qpos`, `target_qpos`, or `torque`), dynamics, and observation keys.
3. Verify your model and profile with zero GPU usage:
   ```bash
   python -m codescaff audit-urdf --robot path/to/your_robot.yaml
   python -m codescaff doctor --robot path/to/your_robot.yaml
   ```
4. Implement your task's `TaskHooks` (`reset_fn`, `reward_fn`, `obs_fn`) and a `ScaffoldProgram` (or attach an LLM/Graph-as-Policy synthesizer via `codescaff.gap.ExternalAgentBridge`), then run `FlashRFCLTrainer`, `collect_teacher_visual_demos`, `train_visual_bc`, and `run_dagger`.

### Opt-in Experimental Sim2Real Domain Randomization

In addition to standard damping, frictionloss, body mass, and observation/action noise DR, `DynamicsSpec` exposes three **opt-in** robot-agnostic Sim2Real DR mechanisms (all **disabled by default**, consuming zero RNG when off; not enabled in the paper's reported results):

- `dynamics.joint_zero_bias_rad`: per-joint encoder zero-offset randomization (`joint_name: [lo, hi]` in radians), applied consistently to observed joint positions and position targets.
- `dynamics.support_real_friction`: realistic sliding/torsional friction randomization on auto-discovered static support surfaces (floor/table geoms on `worldbody`).
- `dynamics.contact_mechanics_adr`: sliding/torsional/rolling friction randomization with geometric-mean `<pair>` propagation and log-uniform contact `solref` time constants bounded below by MuJoCo's `2 * dt` `refsafe` floor.

---

## CLI Reference

```bash
python -m codescaff list                     # List robot templates, teacher presets, envs, stages
python -m codescaff list --section presets   # Show exact parent-relative ablation deltas
python -m codescaff show-config --task examples/reach_push_arm/task.yaml --preset unified_no_guide
python -m codescaff doctor --env configs/envs/local.yaml --robot examples/reach_push_arm/robot.yaml
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
```

---

## Running Tests

```bash
pytest -q tests
```

---

## License

Released under the [Apache License 2.0](LICENSE).

## Citation

```bibtex
@article{tang2026codescaff,
  title   = {CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies},
  author  = {Tang, Jinhe and Wei, Yuhao and Dai, Ruixiao and Zhou, Yanan and Zhi, Weiming},
  journal = {arXiv preprint},
  year    = {2026}
}
```
