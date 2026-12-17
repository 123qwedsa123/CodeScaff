# CodeScaff

[English](README.md) · [中文](README.zh.md) · **日本語** · [한국어](README.ko.md) · [Español](README.es.md)

**エージェントが書いたプログラムから、実機にゼロショットで転移できる移動型双腕ロボットの視覚運動方策へ**

Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi — *The University of Sydney* (arXiv preprint, 2026)

[プロジェクトサイトとデモ](https://123qwedsa123.github.io/CodeScaff/)

CodeScaff は操作プログラムを強化学習の手がかりに使います。教師方策は成功した実演の途中から練習し、把持した物体が滑った場合などにも対応できるように学習します。生徒方策はカメラ画像とロボットの自己状態から動作を予測し、学習後は単独でタスクを実行します。

## クイックスタート

リポジトリのルートで Python 3.10 以降を使います。画面のない Linux 環境では EGL を利用できるようにしてください。描画方式を指定しなければ、汎用 MuJoCo 環境が EGL を自動選択できます。

```bash
pip install -e ".[dev]"
python -m codescaff doctor
```

卓上の物体を押す 3 自由度の例では、モデルを自動生成します。追加のアセットは不要です。モデルと設定を確認してから、一連の処理を実行します。

```bash
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

[CUDA、MuJoCo Warp とマルチ GPU 学習](README.md#cuda-mujoco-warp-and-multi-gpu-training)

結果は `runs/reach_push_arm/summary.json` に保存されます。訓練用と評価用の初期状態の分離、視覚方策の学習、閉ループ評価を確認できます。論文の各実験を再現するには、対応するロボット、シーン、実験設定も必要です。

## 学習の流れ

**[0.5 · Graph-as-Policy](codescaff/gap)**

エージェントまたは人が書いたプログラムを実行し、成功した実演を集めます。評価用の初期状態は別に確保します。

訓練用と評価用の初期状態 · `table.npz`, `exam_starts.npz`, `exam_overlap == 0`

**[1 · FlashSAC](codescaff/rl)**

FlashSAC で状態入力の教師方策を学習します。逆向き・順向きのカリキュラムで開始状態を選び、必要に応じて最初の数動作をプログラムに任せます。Q-filter で模倣する動作を選びます。

学習に使う手法 · FlashSAC, Reverse/Forward Curriculum, Shared Frontier (SPRT), Jump-RFCL, Probe-Teleport, JSRL DemoGuide, Q-filtered BC

**[2 · RGB](codescaff/distill/bc.py)**

教師の軌跡から複数カメラの画像、固有感覚、動作を収集し、データ形式とともに保存します。

この例では俯瞰カメラと手首カメラを使います。 `overhead` · `wrist` · `PolicyDataContract`

**[3 · BC + SWA](codescaff/distill/policy.py)**

行動クローニングで複数ステップの動作をまとめて予測する生徒方策を学習し、重みを平均して実行時の入出力を検証します。

**[4 · DAgger](codescaff/distill/dagger.py)**

生徒が訪れたシミュレータの状態を保存・復元し、教師から修正動作を取得します。データを統合して追加学習を繰り返します。

教師が介入する確率 · `beta`

状態の保存と復元 · `env.save_state()` / `env.load_state()`

**[5 · 閉ループ評価](codescaff/distill/evaluate.py)**

訓練から除外した初期状態で、プログラム、教師、模倣学習後の生徒、修正学習後の生徒を閉ループで評価します。

## 独自のロボットを使う (BYOR)

専有のロボットモデル、キャリブレーションファイル、実機ドライバは含まれません。単腕、双腕、移動型双腕のいずれかのテンプレートをコピーします。

- [generic_bimanual.yaml](configs/robots/generic_bimanual.yaml)
- [generic_single_arm.yaml](configs/robots/generic_single_arm.yaml)
- [mobile_bimanual_template.yaml](configs/robots/mobile_bimanual_template.yaml)

URDF または MJCF のパス、関節、カメラ、動作形式、動力学、観測項目を設定します。次のコマンドのパスは手元の設定ファイルに置き換えてください。

- `assets.physics_model` → URDF / MJCF
- `delta_qpos` · `target_qpos` · `torque`

```bash
python -m codescaff audit-urdf --robot path/to/your_robot.yaml
python -m codescaff doctor --robot path/to/your_robot.yaml
```

タスクのリセット、報酬、観測を実装し、実演用プログラムを用意します。外部エージェントを接続してプログラムを生成することもできます。

`TaskHooks(reset_fn, reward_fn, obs_fn)` · `ScaffoldProgram` · `codescaff.gap.ExternalAgentBridge`

`FlashRFCLTrainer` → `collect_teacher_visual_demos` → `train_visual_bc` → `run_dagger`

### 実機転移向けの追加ランダム化

以下の実験機能は初期設定では無効で、論文の報告値には使われていません。

- `dynamics.joint_zero_bias_rad` — 関節ごとのエンコーダのゼロ点をラジアン単位で変化させ、観測と目標に同じ偏差を適用します。
- `dynamics.support_real_friction` — 机や床などの静止した支持面の滑り摩擦とねじり摩擦を変化させます。
- `dynamics.contact_mechanics_adr` — MuJoCo の安定性下限を守りながら、接触摩擦と接触時定数を変化させます。

## ディレクトリとコマンド

- [codescaff/robot](codescaff/robot) — ロボットのインターフェースとモデル検査
- [configs](configs) — タスク、ロボット、実行環境の設定
- [codescaff/pipeline](codescaff/pipeline) — 設定の統合、各段階の記録、ローカルまたは Slurm での実行

```bash
python -m codescaff list

python -m codescaff list --section presets
python -m codescaff show-config --task examples/reach_push_arm/task.yaml --preset unified_no_guide
python -m codescaff doctor --env configs/envs/local.yaml --robot examples/reach_push_arm/robot.yaml
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
```

## テスト

```bash
pytest -q tests
```

## ライセンス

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
