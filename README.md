# Unitree G1 + MJX: learning to walk with PPO, from a free Colab GPU to MuJoCo on a laptop
mujoco, mjx, reinforcement-learning, unitree-g1, ppo
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/enriquebp/humanoid_g1-mjx-RL_1st_test/blob/main/step4_colab.ipynb)

A step-by-step learning project with the **Unitree G1** humanoid in **MuJoCo MJX** and **MuJoCo Playground**.
A locomotion policy is trained with **PPO (Brax)** on a **free Google Colab GPU (T4)**, checked with video and plots,
exported to **ONNX**, and tested in **plain MuJoCo (CPU)** on a laptop with no GPU (*sim2sim*).

It is the groundwork for the main project: a G1 that turns its torso and hands tools from a side table to a worker
standing on a raised platform, with the worker's shoulder effort as part of the reward.

<p align="center">
  <img src="media/g1_sim2sim.gif" alt="G1 walking in MuJoCo CPU with the trained policy" width="480"><br>
  <em>The policy trained on Colab (MJX, GPU) driving the G1 in MuJoCo C (CPU):
  3 s straight, 3 s turning, 2 s side step, 2 s stop. Zero falls.</em>
</p>

## Results

| | |
|---|---|
| Task | `G1JoystickFlatTerrain` (follow joystick commands: forward, lateral and turn velocity) |
| Training | PPO, 8,192 robots in parallel, **102.7 M steps in 58.5 min** on a Tesla T4 |
| Episode reward | **−6.44 → +11.97** (still rising at the end) |
| CPU test (sim2sim) | **0 falls** in 10 s of changing commands |

<p align="center">
  <img src="media/reward_curve.png" width="420" alt="Reward curve">
  <img src="media/velocity_tracking_cpu.png" width="420" alt="Commanded vs actual velocity">
</p>

**Reward curve** (left): a quick early jump (it learns not to fall), a plateau, a steep climb between 27 M and 75 M
steps (it discovers how to walk) and slower growth at the end. With 200 M steps (what the Playground authors use)
it would most likely keep improving.

**Joystick tracking in MuJoCo CPU** (right), mean over the second half of each segment:

| Command | Commanded | Actual (CPU) |
|---|---|---|
| Straight | 0.5 m/s | 0.44 m/s ✅ |
| Turn | 0.8 rad/s | 0.30 rad/s ⚠️ turns, but slowly |
| Side step | 0.3 m/s | 0.21 m/s ✅ |
| Stop | 0 | 0.00 ✅ |

The same check in MJX on Colab (`step5_view_g1.py`) gave the same picture: good forward tracking, slow turning,
weak side stepping, zero falls. Turning and side stepping are learned later in training, which matches a curve that
had not flattened yet.

![Frames](media/g1_frames.png)

## The full pipeline

```mermaid
flowchart LR
    A["Steps 1-2<br/>Scene on the PC<br/>(MuJoCo CPU)"] --> B["Step 3<br/>Thousands of worlds<br/>on the GPU (MJX)"]
    B --> C["Step 4<br/>Train with PPO<br/>(Colab T4)"]
    C --> D["Step 5<br/>Verify:<br/>video + plot"]
    D --> E["Step 6a<br/>Export<br/>.npz + ONNX"]
    E --> F["Step 6b<br/>sim2sim<br/>MuJoCo CPU"]
    F -.-> G["Next:<br/>own environment<br/>tool handover"]
```

What the policy does at every control step (every 0.02 s):

```mermaid
flowchart LR
    O["Observation (103)<br/>pelvis vel 3 · gyro 3 · gravity 3<br/>joystick command 3 · joint angles 29<br/>joint velocities 29 · last action 29 · gait clock 4"]
    --> N["Normalize<br/>(x − mean) / std"]
    --> R["MLP<br/>512 → 256 → 128<br/>(swish)"]
    --> T["tanh → action (29)<br/>between −1 and 1"]
    --> M["Motor targets<br/>default pose + 0.5 · action"]
    --> S["10 physics substeps<br/>of 2 ms"]
```

## The steps

| Step | File | Where | What it does |
|---|---|---|---|
| 1 | [`step1_test_g1.py`](step1_test_g1.py) | PC | Loads the G1 and steps it on CPU and in MJX (`--view` opens the viewer) |
| 2 | [`step2_scene.py`](step2_scene.py) | PC | Task scene: table, hammer, platform and the worker's hand (mocap) |
| 3 | [`step3_many_worlds.py`](step3_many_worlds.py) · [`step3_colab.ipynb`](step3_colab.ipynb) | Colab | `jax.vmap` + `jax.jit`: 4,096 worlds at once (~47,000 physics steps/s) |
| 4 | [`step4_train_g1.py`](step4_train_g1.py) · [`step4_colab.ipynb`](step4_colab.ipynb) | Colab | Trains PPO and saves the policy, curve and history |
| 5 | [`step5_view_g1.py`](step5_view_g1.py) | Colab | Video with joystick commands and a commanded-vs-actual velocity plot |
| 6a | [`step6_export.py`](step6_export.py) | Colab | Policy → `policy_g1.npz` and `policy_g1.onnx`; checks JAX = numpy = ONNX |
| 6b | [`step6_sim2sim.py`](step6_sim2sim.py) | PC | The policy drives the G1 in MuJoCo CPU; keyboard viewer, `--test`, `--video` |

The full guide, with explanations, diagrams and RL concepts, is in [`docs/index.html`](docs/index.html).

<p align="center">
  <img src="docs/img/scene.png" width="400" alt="Task scene">
  <img src="docs/img/collisions.png" width="400" alt="Collision geometry">
</p>

## Try it on your PC (no GPU needed)

The trained policy is already in the repository (`policy_g1.npz`, `policy_g1.onnx`).

```bash
python -m venv .venv
.venv\Scripts\pip install mujoco==4.1.0 numpy pillow matplotlib onnxruntime   # Linux/macOS: .venv/bin/pip
.venv\Scripts\python step6_sim2sim.py            # viewer: ↑↓ speed, ←→ turn, J/L side step, space stop
.venv\Scripts\python step6_sim2sim.py --test     # no window, prints commanded vs actual
.venv\Scripts\python step6_sim2sim.py --onnx     # use the ONNX model
```

To push the robot in the viewer: double-click it, then **Ctrl + right-drag**.

Steps 1 to 3 also need `mujoco-mjx==4.1.0` and `jax` (CPU is enough).

## Train on Colab

Open [`step4_colab.ipynb`](step4_colab.ipynb) in Colab with a T4 GPU and run the cells in order. Versions that work
(December 2026):

```
jax[cuda13]==0.12.1  mujoco==4.1.0  mujoco-mjx==4.1.0  playground==0.2.0  brax==0.14.2  flax==0.12.12
```

Lessons learned the hard way:
- **`playground==0.2.0`** is the last release built on JAX/MJX/Brax; 1.x moved to MuJoCo Warp + PyTorch and has no `registry`.
- Brax 0.14.2 calls `jax.device_put_replicated`, which no longer exists in JAX 0.12: the scripts include a small patch.
- Colab installs `jax[cuda12]` plugins next to CUDA 13 and JAX fails to start: uninstall the cuda12 plugins first.
- Colab wipes files when the session is recycled: the notebook works inside Google Drive (`MyDrive/G1`).
- Warp's `linesearch iterations limit reached` messages are warnings, not errors; the notebook filters them with `grep`.

## Layout

```
├── step1 … step6 *.py / *.ipynb   tutorial steps
├── policy_g1.npz / .onnx          trained policy (100 M steps)
├── models/
│   ├── unitree_g1/                G1 from MuJoCo Menagerie + tools_scene.xml (ours)
│   └── g1_playground/             G1 XML from MuJoCo Playground (used for sim2sim)
├── media/                         GIF, frames, reward curve, tracking plot, history CSV
└── docs/                          HTML guide and figures
```

## Next

1. Own environment `G1ToolHandover` with the step 2 scene and phase-based rewards.
2. Worker's hand driven by real data (HOH dataset, later Xsens DOT and video) with IK (mink) and the myoArm model.
3. Human shoulder effort from `mj_inverse` inside the reward.
4. Observations that can be measured on the real robot (human hand with noise and delay) and ONNX deployment in `unitree_mujoco`.

## Credits and licenses

- Unitree G1 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (license in `models/unitree_g1/LICENSE`).
- G1 XML and the `G1JoystickFlatTerrain` environment: [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (Apache 2.0).
- Training: [Brax](https://github.com/google/brax) PPO.
