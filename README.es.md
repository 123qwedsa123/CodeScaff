# CodeScaff

[English](README.md) · [中文](README.zh.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español**

**De programas escritos por agentes a políticas visuomotoras para robots móviles de dos brazos, sin entrenamiento adicional en el robot real**

Jinhe Tang, Yuhao Wei, Ruixiao Dai, Yanan Zhou, Weiming Zhi — *The University of Sydney* (arXiv preprint, 2026)

[Sitio del proyecto y demostraciones](https://123qwedsa123.github.io/CodeScaff/)

CodeScaff utiliza programas de manipulación para guiar el aprendizaje por refuerzo. La política docente practica desde estados intermedios de demostraciones exitosas y aprende a recuperarse, por ejemplo, cuando se le escapa un objeto. La política estudiante predice acciones a partir de las cámaras y del estado del robot. Una vez entrenada, puede ejecutar la tarea por sí sola.

## Inicio rápido

Ejecuta los comandos desde la raíz del repositorio con Python 3.10 o posterior. En servidores Linux sin pantalla, comprueba que EGL esté disponible. El entorno genérico de MuJoCo puede seleccionarlo automáticamente si no se ha especificado otro motor de renderizado.

```bash
pip install -e ".[dev]"
python -m codescaff doctor
```

En este ejemplo, un brazo de tres grados de libertad empuja un objeto sobre una mesa. El modelo se genera localmente y no requiere recursos externos. Comprueba el modelo y la configuración antes de ejecutar el proceso completo.

```bash
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
python -m codescaff show-config --task examples/reach_push_arm/task.yaml
python -m examples.reach_push_arm.run_end_to_end --out ./runs/reach_push_arm
```

[CUDA, MuJoCo Warp y entrenamiento con varias GPU](README.md#cuda-mujoco-warp-and-multi-gpu-training)

Consulta `runs/reach_push_arm/summary.json` para comprobar la separación de los estados iniciales de entrenamiento y evaluación, el aprendizaje visual y la evaluación en bucle cerrado. Para reproducir cada experimento del artículo también se necesitan el robot, la escena y la configuración correspondientes.

## Etapas del entrenamiento

**[0.5 · Graph-as-Policy](codescaff/gap)**

Ejecuta un programa escrito por un agente o por una persona. Recoge demostraciones exitosas y reserva estados iniciales independientes para la evaluación.

Demostraciones y estados iniciales de evaluación · `table.npz`, `exam_starts.npz`, `exam_overlap == 0`

**[1 · FlashSAC](codescaff/rl)**

Entrena la política docente con FlashSAC a partir del estado del simulador. El currículo hacia atrás y hacia delante determina dónde empezar. El programa puede ejecutar las primeras acciones y el filtro Q selecciona cuáles conviene imitar.

Componentes del entrenamiento · FlashSAC, Reverse/Forward Curriculum, Shared Frontier (SPRT), Jump-RFCL, Probe-Teleport, JSRL DemoGuide, Q-filtered BC

**[2 · RGB](codescaff/distill/bc.py)**

Registra imágenes de varias cámaras, propiocepción y acciones durante las ejecuciones de la política docente. Guarda también el formato de los datos.

El ejemplo usa una cámara cenital y otra en la muñeca. `overhead` · `wrist` · `PolicyDataContract`

**[3 · BC + SWA](codescaff/distill/policy.py)**

Entrena por clonación de comportamiento una política visual que predice secuencias de acciones. Promedia los pesos y valida las entradas y salidas para el despliegue.

**[4 · DAgger](codescaff/distill/dagger.py)**

Guarda y restaura los estados que visita la política estudiante para obtener correcciones de la docente. Incorpora los nuevos datos y repite el ajuste.

Probabilidad de intervención docente · `beta`

Guardado y restauración del estado · `env.save_state()` / `env.load_state()`

**[5 · Evaluación en bucle cerrado](codescaff/distill/evaluate.py)**

Evalúa en bucle cerrado el programa, la política docente y la estudiante antes y después de las correcciones, con estados iniciales reservados.

## Usar tu propio robot (BYOR)

El repositorio público no incluye modelos propietarios, archivos de calibración ni controladores de hardware específicos. Copia la plantilla para un brazo, dos brazos o una plataforma móvil de dos brazos.

- [generic_bimanual.yaml](configs/robots/generic_bimanual.yaml)
- [generic_single_arm.yaml](configs/robots/generic_single_arm.yaml)
- [mobile_bimanual_template.yaml](configs/robots/mobile_bimanual_template.yaml)

Indica la ruta al URDF o MJCF y configura las articulaciones, las cámaras, el tipo de acción, la dinámica y las observaciones. Sustituye la ruta del ejemplo por la de tu archivo.

- `assets.physics_model` → URDF / MJCF
- `delta_qpos` · `target_qpos` · `torque`

```bash
python -m codescaff audit-urdf --robot path/to/your_robot.yaml
python -m codescaff doctor --robot path/to/your_robot.yaml
```

Implementa el reinicio, la recompensa y las observaciones de la tarea. Proporciona un programa de demostración o conecta un agente externo que lo genere.

`TaskHooks(reset_fn, reward_fn, obs_fn)` · `ScaffoldProgram` · `codescaff.gap.ExternalAgentBridge`

`FlashRFCLTrainer` → `collect_teacher_visual_demos` → `train_visual_bc` → `run_dagger`

### Aleatorización opcional para la transferencia al robot real

Estas tres funciones experimentales están desactivadas por defecto y no se usaron para obtener los resultados del artículo.

- `dynamics.joint_zero_bias_rad` — Varía el cero del codificador de cada articulación en radianes. Aplica el mismo desplazamiento a las observaciones y a las posiciones objetivo.
- `dynamics.support_real_friction` — Varía la fricción de deslizamiento y torsión en superficies de apoyo estáticas, como mesas y suelos.
- `dynamics.contact_mechanics_adr` — Varía la fricción y las constantes de tiempo de contacto respetando el límite inferior de estabilidad de MuJoCo.

## Directorios y comandos

- [codescaff/robot](codescaff/robot) — Interfaces del robot y comprobación del modelo
- [configs](configs) — Configuración de tareas, robots y entornos
- [codescaff/pipeline](codescaff/pipeline) — Combinación de configuraciones, registro de etapas y ejecución local o con Slurm

```bash
python -m codescaff list

python -m codescaff list --section presets
python -m codescaff show-config --task examples/reach_push_arm/task.yaml --preset unified_no_guide
python -m codescaff doctor --env configs/envs/local.yaml --robot examples/reach_push_arm/robot.yaml
python -m codescaff robot-info --robot examples/reach_push_arm/robot.yaml
python -m codescaff audit-urdf --robot examples/reach_push_arm/robot.yaml
```

## Pruebas

```bash
pytest -q tests
```

## Licencia

[Apache License 2.0](LICENSE)

## Cita bibliográfica

```bibtex
@article{tang2026codescaff,
  title   = {CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies},
  author  = {Tang, Jinhe and Wei, Yuhao and Dai, Ruixiao and Zhou, Yanan and Zhi, Weiming},
  journal = {arXiv preprint},
  year    = {2026}
}
```
