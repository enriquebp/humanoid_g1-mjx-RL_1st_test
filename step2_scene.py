"""Step 2: G1 + table + hammer + worker's hand (mocap) scene.

Without viewer:  python step2_scene.py
With viewer:     python step2_scene.py --view
"""
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
from mujoco import mjx
import jax

SCENE = Path(__file__).parent / "models/unitree_g1/tools_scene.xml"

model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

# Start in the "home" pose (standing) defined in the G1 XML
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
# The keyframe does not know about the hammer: put it back on the table
hammer_adr = model.jnt_qposadr[model.joint("hammer_free").id]
data.qpos[hammer_adr:hammer_adr + 3] = model.body("hammer").pos
data.qpos[hammer_adr + 3:hammer_adr + 7] = [1, 0, 0, 0]
mujoco.mj_forward(model, data)

print(f"Scene: {model.nbody} bodies, nq={model.nq} (36 for the G1 + 7 for the hammer), "
      f"{model.nmocap} mocap hand")


def move_hand(t):
    """Test trajectory for the human hand (later: real data from the HOH dataset)."""
    return np.array([0.75, 0.25 * np.sin(t), 1.45 + 0.1 * np.sin(2 * t)])


# --- Simulation in MJX (what we will use to train on the GPU) ---
mjx_model = mjx.put_model(model)
mjx_data = mjx.put_data(model, data)
step = jax.jit(mjx.step)
t0 = time.time()
for i in range(250):  # 250 steps x 4 ms = 1 simulated second
    mjx_data = mjx_data.replace(mocap_pos=mjx_data.mocap_pos.at[0].set(move_hand(i * model.opt.timestep)))
    mjx_data = step(mjx_model, mjx_data)
z = float(mjx_data.qpos[hammer_adr + 2])
print(f"MJX on {jax.devices()[0]}: 1 simulated second in {time.time() - t0:.1f} s")
print(f"Hammer at {z:.3f} m height (the table top is at 0.72 m: still on it = OK)")
print("Human hand at:", np.round(np.array(mjx_data.mocap_pos[0]), 2))

# --- Viewer (CPU): watch the scene and the moving hand ---
if "--view" in sys.argv:
    import mujoco.viewer
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[hammer_adr:hammer_adr + 3] = model.body("hammer").pos
    data.qpos[hammer_adr + 3:hammer_adr + 7] = [1, 0, 0, 0]
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            data.mocap_pos[0] = move_hand(data.time)
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(max(0, model.opt.timestep - (time.time() - start)))
