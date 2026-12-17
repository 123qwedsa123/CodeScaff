# CodeScaff

[English](README.md) · **中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

**从智能体编写的程序到可零样本部署的移动双臂视觉运动策略**

Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi — *The University of Sydney* (arXiv preprint, 2026)

[项目主页与演示](https://123qwedsa123.github.io/CodeScaff/)

CodeScaff 用操作程序引导强化学习。程序先示范怎样完成任务，教师策略再从中间状态练习，学习处理滑落等偏差。最后，学生策略从相机图像和机器人自身状态预测动作。训练完成后，学生可以独立执行任务。

## 快速开始

请在仓库根目录使用 Python 3.10 或更高版本。无显示器的 Linux 服务器需要可用的 EGL 环境。未指定渲染后端时，通用 MuJoCo 环境可自动选择 EGL。

```bash
pip install -e ".[dev]"
python -m codescaff doctor
```

三自由度桌面推物示例会自动生成模型，无需额外下载机器人资产。先检查模型和任务配置，再运行完整流程。

```bash
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

[CUDA、MuJoCo Warp 与多卡训练](README.md#cuda-mujoco-warp-and-multi-gpu-training)

结果写入 `runs/reach_push_arm/summary.json`。可检查训练与测试起点是否隔离、视觉训练和闭环评估是否完成。示例用于验证流程，复现论文中的具体任务还需要相应的机器人、场景和实验配置。

## 训练流程

**[0.5 · Graph-as-Policy](codescaff/gap)**

执行智能体生成或手写的程序，收集成功示范，单独保留测试起点。

训练与测试起点 · `table.npz`, `exam_starts.npz`, `exam_overlap == 0`

**[1 · FlashSAC](codescaff/rl)**

用 FlashSAC 训练基于状态的教师策略。逆向与正向课程决定从哪里练习。程序可先执行一小段动作，Q-filter 决定哪些动作值得模仿。

算法组件 · FlashSAC, Reverse/Forward Curriculum, Shared Frontier (SPRT), Jump-RFCL, Probe-Teleport, JSRL DemoGuide, Q-filtered BC

**[2 · RGB](codescaff/distill/bc.py)**

采集教师轨迹，保存多相机图像、本体感觉和动作，并记录数据格式。

示例使用俯视和腕部两路相机。 `overhead` · `wrist` · `PolicyDataContract`

**[3 · BC + SWA](codescaff/distill/policy.py)**

通过行为克隆训练一次预测多个动作的视觉学生策略，使用随机权重平均并检查部署接口。

**[4 · DAgger](codescaff/distill/dagger.py)**

让学生访问新的状态，保存和恢复仿真状态，请教师提供纠正动作。合并数据并迭代微调。

教师介入概率 · `beta`

状态保存与恢复 · `env.save_state()` / `env.load_state()`

**[5 · 闭环评估](codescaff/distill/evaluate.py)**

在留出的初始条件下闭环评估程序、教师、行为克隆学生和经过纠正的学生。

## 接入自己的机器人 (BYOR)

公开仓库不附带专有机器人模型、标定文件或硬件驱动。选择单臂、双臂或移动双臂模板，复制后按自己的平台修改。

- [generic_bimanual.yaml](configs/robots/generic_bimanual.yaml)
- [generic_single_arm.yaml](configs/robots/generic_single_arm.yaml)
- [mobile_bimanual_template.yaml](configs/robots/mobile_bimanual_template.yaml)

将模型路径指向 URDF 或 MJCF，填写关节、相机、动作模式、动力学和观测字段。把下方命令中的路径替换为自己的配置文件。

- `assets.physics_model` → URDF / MJCF
- `delta_qpos` · `target_qpos` · `torque`

```bash
python -m codescaff audit-urdf --robot path/to/your_robot.yaml
python -m codescaff doctor --robot path/to/your_robot.yaml
```

为任务实现重置、奖励和观测函数，再提供示范程序。也可以通过外部智能体接口接入程序生成器。

`TaskHooks(reset_fn, reward_fn, obs_fn)` · `ScaffoldProgram` · `codescaff.gap.ExternalAgentBridge`

`FlashRFCLTrainer` → `collect_teacher_visual_demos` → `train_visual_bc` → `run_dagger`

### 可选的仿真到现实随机化

以下三项实验功能默认关闭，论文报告的结果未使用它们。

- `dynamics.joint_zero_bias_rad` — 逐关节随机化编码器零偏，观测和目标使用同一偏移量，单位为弧度。
- `dynamics.support_real_friction` — 随机化桌面、地面等静态支撑面的滑动与扭转摩擦。
- `dynamics.contact_mechanics_adr` — 随机化接触摩擦和接触时间常数，并遵守 MuJoCo 的稳定性下限。

## 目录与命令

- [codescaff/robot](codescaff/robot) — 机器人接口与模型检查
- [configs](configs) — 任务、机器人和运行环境配置
- [codescaff/pipeline](codescaff/pipeline) — 配置合并、阶段记录及本地或 Slurm 执行

```bash
python -m codescaff list

python -m codescaff list --section presets
python -m codescaff show-config --task examples/reach_push_arm/task.yaml --preset unified_no_guide
python -m codescaff doctor --env configs/envs/local.yaml --robot examples/reach_push_arm/robot.yaml
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
```

## 运行测试

```bash
pytest -q tests
```

## 许可证

[Apache License 2.0](LICENSE)

## 引用

```bibtex
@article{tang2026codescaff,
  title   = {CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies},
  author  = {Tang, Jinhe and Wei, Yuhao and Dai, Ruixiao and Zhou, Yanan and Zhi, Weiming},
  journal = {arXiv preprint},
  year    = {2026}
}
```
