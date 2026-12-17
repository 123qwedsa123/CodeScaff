# CodeScaff

[English](README.md) · [中文](README.zh.md) · [日本語](README.ja.md) · **한국어** · [Español](README.es.md)

**에이전트가 작성한 프로그램에서 실제 이동형 양팔 로봇에 추가 학습 없이 적용할 수 있는 시각 운동 정책까지**

Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi — *The University of Sydney* (arXiv preprint, 2026)

[프로젝트 홈페이지와 데모](https://123qwedsa123.github.io/CodeScaff/)

CodeScaff는 조작 프로그램으로 강화학습을 안내합니다. 교사 정책은 성공한 시연의 중간 상태에서 연습하며 물체를 놓쳤을 때 다시 잡는 방법을 배웁니다. 학생 정책은 카메라 영상과 로봇의 자체 상태를 바탕으로 행동을 예측하며 학습 후에는 독립적으로 작업을 수행합니다.

## 빠른 시작

저장소 최상위 디렉터리에서 Python 3.10 이상을 사용하세요. 디스플레이가 없는 Linux 서버에서는 EGL을 사용할 수 있어야 합니다. 렌더링 방식을 지정하지 않으면 범용 MuJoCo 환경이 EGL을 자동으로 선택할 수 있습니다.

```bash
pip install -e ".[dev]"
python -m codescaff doctor
```

3자유도 로봇이 탁자 위 물체를 미는 예제입니다. 모델을 자동으로 생성하므로 별도 파일을 내려받을 필요가 없습니다. 먼저 모델과 작업 설정을 확인한 뒤 전체 과정을 실행하세요.

```bash
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

[CUDA, MuJoCo Warp 및 다중 GPU 학습](README.md#cuda-mujoco-warp-and-multi-gpu-training)

결과는 `runs/reach_push_arm/summary.json`에 저장됩니다. 학습과 평가의 시작 상태가 분리되었는지, 시각 정책 학습과 폐루프 평가가 완료되었는지 확인할 수 있습니다. 논문의 개별 실험을 재현하려면 해당 로봇, 장면, 실험 설정도 필요합니다.

## 학습 과정

**[0.5 · Graph-as-Policy](codescaff/gap)**

에이전트나 사람이 작성한 프로그램을 실행해 성공한 시연을 수집하고 평가용 시작 상태를 따로 확보합니다.

학습 및 평가 시작 상태 · `table.npz`, `exam_starts.npz`, `exam_overlap == 0`

**[1 · FlashSAC](codescaff/rl)**

FlashSAC로 상태 기반 교사 정책을 학습합니다. 역방향과 순방향 커리큘럼으로 연습 시작점을 고릅니다. 필요하면 프로그램이 처음 몇 동작을 수행하며 Q-filter가 모방할 행동을 선택합니다.

학습 기법 · FlashSAC, Reverse/Forward Curriculum, Shared Frontier (SPRT), Jump-RFCL, Probe-Teleport, JSRL DemoGuide, Q-filtered BC

**[2 · RGB](codescaff/distill/bc.py)**

교사 궤적에서 여러 카메라 영상, 고유감각 정보, 행동을 수집해 데이터 형식과 함께 저장합니다.

예제에서는 상단 카메라와 손목 카메라를 사용합니다. `overhead` · `wrist` · `PolicyDataContract`

**[3 · BC + SWA](codescaff/distill/policy.py)**

행동 복제로 여러 시점의 행동을 한 번에 예측하는 학생 정책을 학습합니다. 가중치를 평균하고 배포 환경의 입출력을 검사합니다.

**[4 · DAgger](codescaff/distill/dagger.py)**

학생이 방문한 시뮬레이터 상태를 저장하고 복원해 교사의 교정 행동을 얻습니다. 데이터를 합쳐 미세 조정을 반복합니다.

교사 개입 확률 · `beta`

상태 저장 및 복원 · `env.save_state()` / `env.load_state()`

**[5 · 폐루프 평가](codescaff/distill/evaluate.py)**

학습에서 제외한 초기 조건에서 프로그램, 교사, 행동 복제 학생, 교정 학습을 마친 학생을 폐루프로 평가합니다.

## 자체 로봇 연결 (BYOR)

공개 저장소에는 독점 로봇 모델, 보정 파일, 하드웨어 드라이버가 포함되지 않습니다. 단일 팔, 양팔, 이동형 양팔 중 적합한 템플릿을 복사하세요.

- [generic_bimanual.yaml](configs/robots/generic_bimanual.yaml)
- [generic_single_arm.yaml](configs/robots/generic_single_arm.yaml)
- [mobile_bimanual_template.yaml](configs/robots/mobile_bimanual_template.yaml)

URDF 또는 MJCF 경로, 관절, 카메라, 행동 형식, 동역학, 관측 항목을 설정하세요. 다음 명령의 경로를 실제 설정 파일 경로로 바꾸세요.

- `assets.physics_model` → URDF / MJCF
- `delta_qpos` · `target_qpos` · `torque`

```bash
python -m codescaff audit-urdf --robot path/to/your_robot.yaml
python -m codescaff doctor --robot path/to/your_robot.yaml
```

작업의 초기화, 보상, 관측 함수를 구현하고 시연 프로그램을 준비하세요. 외부 에이전트를 연결해 프로그램을 생성할 수도 있습니다.

`TaskHooks(reset_fn, reward_fn, obs_fn)` · `ScaffoldProgram` · `codescaff.gap.ExternalAgentBridge`

`FlashRFCLTrainer` → `collect_teacher_visual_demos` → `train_visual_bc` → `run_dagger`

### 실제 로봇 전이를 위한 선택적 무작위화

아래 실험 기능은 기본적으로 꺼져 있으며 논문에 보고한 결과에는 사용하지 않았습니다.

- `dynamics.joint_zero_bias_rad` — 관절별 엔코더 영점 오차를 라디안 단위로 무작위화하고 관측값과 목표값에 같은 오차를 적용합니다.
- `dynamics.support_real_friction` — 탁자와 바닥 등 고정된 지지면의 미끄럼 마찰과 비틀림 마찰을 무작위화합니다.
- `dynamics.contact_mechanics_adr` — MuJoCo의 안정성 하한을 유지하면서 접촉 마찰과 접촉 시간 상수를 무작위화합니다.

## 디렉터리와 명령어

- [codescaff/robot](codescaff/robot) — 로봇 인터페이스와 모델 검사
- [configs](configs) — 작업, 로봇, 실행 환경 설정
- [codescaff/pipeline](codescaff/pipeline) — 설정 병합, 단계별 기록, 로컬 및 Slurm 실행

```bash
python -m codescaff list

python -m codescaff list --section presets
python -m codescaff show-config --task examples/reach_push_arm/task.yaml --preset unified_no_guide
python -m codescaff doctor --env configs/envs/local.yaml --robot examples/reach_push_arm/robot.yaml
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
```

## 테스트 실행

```bash
pytest -q tests
```

## 라이선스

[Apache License 2.0](LICENSE)

## 인용

```bibtex
@article{tang2026codescaff,
  title   = {CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies},
  author  = {Tang, Jinhe and Wei, Yuhao and Dai, Ruixiao and Zhou, Yanan and Zhi, Weiming},
  journal = {arXiv preprint},
  year    = {2026}
}
```
