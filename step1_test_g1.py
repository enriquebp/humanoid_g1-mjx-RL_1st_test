"""Step 1: check that MuJoCo and MJX can load the Unitree G1 robot.

Run:          python step1_test_g1.py
With viewer:  python step1_test_g1.py --view
"""
import sys
import time
from pathlib import Path

import mujoco                    # "classic" simulator (CPU, written in C)
from mujoco import mjx           # the same physics rewritten in JAX (GPU/TPU)
import jax

SCENE = Path(__file__).parent / "models/unitree_g1/scene_mjx.xml"

# 1) Read the XML -> MjModel (the fixed description of the robot: bodies, joints, masses)
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)      # MjData = the changing state (positions, velocities...)
print(f"G1 loaded: {model.nbody} bodies, {model.njnt} joints, {model.nu} motors")

# 2) One physics step on the CPU
mujoco.mj_step(model, data)
print("CPU step OK. Pelvis height:", round(float(data.qpos[2]), 3), "m")

# 3) The same in MJX: copy model and state to the JAX device
print("JAX device:", jax.devices())
mjx_model = mjx.put_model(model)
mjx_data = mjx.put_data(model, data)
step = jax.jit(mjx.step)          # jit = compile the function once so it runs fast afterwards
t0 = time.time()
mjx_data = step(mjx_model, mjx_data)
print(f"First MJX step (includes compiling): {time.time() - t0:.1f} s")
t0 = time.time()
for _ in range(100):
    mjx_data = step(mjx_model, mjx_data)
mjx_data.qpos.block_until_ready()
print(f"100 MJX steps: {time.time() - t0:.2f} s. Pelvis height: {float(mjx_data.qpos[2]):.3f} m")

# 4) Optional: open the interactive viewer (CPU)
if "--view" in sys.argv:
    import mujoco.viewer
    mujoco.viewer.launch(model, data)
