"""Step 3: simulate MANY worlds at once with MJX (what makes RL fast on a GPU).

Usage:  python step3_many_worlds.py 64        (on your PC, few worlds)
        python step3_many_worlds.py 4096      (on Colab with a GPU)
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

N_WORLDS = int(sys.argv[1]) if len(sys.argv) > 1 else 64
N_STEPS = 250  # 250 x 4 ms = 1 simulated second

SCENE = Path(__file__).parent / "models/unitree_g1/tools_scene.xml"
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
adr = model.jnt_qposadr[model.joint("hammer_free").id]
data.qpos[adr:adr + 3] = model.body("hammer").pos
data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]

mjx_model = mjx.put_model(model)
mjx_data = mjx.put_data(model, data)


def make_world(key):
    """A different world: the hammer at a random spot on the table (+-10 cm)."""
    offset = jax.random.uniform(key, (2,), minval=-0.1, maxval=0.1)
    qpos = mjx_data.qpos.at[adr:adr + 2].add(offset)
    return mjx_data.replace(qpos=qpos)


def simulate(d):
    """N_STEPS physics steps in a row (lax.scan = a for loop that JAX can compile)."""
    def one_step(d, _):
        return mjx.step(mjx_model, d), None
    d, _ = jax.lax.scan(one_step, d, None, length=N_STEPS)
    return d


# vmap = "do this for every world at once";  jit = compile it for the device
keys = jax.random.split(jax.random.PRNGKey(0), N_WORLDS)
worlds = jax.jit(jax.vmap(make_world))(keys)
simulate_all = jax.jit(jax.vmap(simulate))

print(f"Device: {jax.devices()[0]}   Worlds: {N_WORLDS}")
t0 = time.time()
final = simulate_all(worlds)
final.qpos.block_until_ready()
print(f"1st run (compile + simulate): {time.time() - t0:.1f} s")

t0 = time.time()
final = simulate_all(worlds)
final.qpos.block_until_ready()
dt = time.time() - t0
steps_per_s = N_WORLDS * N_STEPS / dt
print(f"2nd run (simulate only): {dt:.2f} s  ->  {steps_per_s:,.0f} physics steps per second")

z = final.qpos[:, adr + 2]
print(f"Hammers still on the table: {int(jnp.sum(z > 0.7))} of {N_WORLDS}")
