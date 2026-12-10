"""Step 5: SEE whether the trained G1 really walks.

Loads the trained brain (policy_g1.pkl), drives it with joystick commands and:
  1) records a video                                  -> video_g1.mp4
  2) plots commanded vs. actual velocity              -> velocity_tracking.png

Usage on Colab (in the folder that contains policy_g1.pkl):
    python step5_view_g1.py
"""
import os
import pickle

os.environ.setdefault("MUJOCO_GL", "egl")  # render without a screen (Colab has no monitor)

import jax
import jax.numpy as jnp
import numpy as np

# --- Same compatibility patch as in step 4 (Brax + new JAX) -------------------
def _mesh(devices):
    mesh = jax.sharding.Mesh(np.array(devices), ("d",))
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))


jax.device_put_replicated = lambda x, devs: jax.device_put(
    jax.tree.map(lambda a: jnp.stack([jnp.asarray(a)] * len(devs)), x), _mesh(devs))
jax.device_put_sharded = lambda xs, devs: jax.device_put(
    jax.tree.map(lambda *a: jnp.stack(a), *xs), _mesh(devs))
# ------------------------------------------------------------------------------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco_playground import registry
from mujoco_playground.config import locomotion_params

ENV_NAME = "G1JoystickFlatTerrain"

# 1) The same environment as in training
env = registry.load(ENV_NAME)
dt = env.dt  # duration of one control step (0.02 s)

# 2) Rebuild the network with the SAME shape as in training and load the saved weights
net_config = dict(locomotion_params.brax_ppo_config(ENV_NAME).network_factory)
networks = ppo_networks.make_ppo_networks(
    env.observation_size, env.action_size,
    preprocess_observations_fn=running_statistics.normalize, **net_config)
with open("policy_g1.pkl", "rb") as f:
    params = pickle.load(f)  # (normalizer, policy, critic)
policy = jax.jit(ppo_networks.make_inference_fn(networks)(params, deterministic=True))

# 3) The joystick "script": (seconds, [forward m/s, lateral m/s, turn rad/s])
SCRIPT = [
    (3.0, [0.5, 0.0, 0.0]),   # walk straight
    (3.0, [0.5, 0.0, 0.8]),   # walk while turning left
    (2.0, [0.0, 0.3, 0.0]),   # side step
    (2.0, [0.0, 0.0, 0.0]),   # stop
]
commands = np.concatenate([np.tile(c, (int(s / dt), 1)) for s, c in SCRIPT])

# 4) Run one episode (a single robot, on the GPU)
reset = jax.jit(env.reset)
step = jax.jit(env.step)
state = reset(jax.random.PRNGKey(0))
key = jax.random.PRNGKey(1)

frames, commanded, actual, falls = [], [], [], 0
for i, cmd in enumerate(commands):
    state.info["command"] = jnp.array(cmd)          # we "move the joystick"
    key, sub = jax.random.split(key)
    action, _ = policy(state.obs, sub)              # the policy decides
    state = step(state, action)                     # physics moves forward
    v = np.array(env.get_local_linvel(state.data, "pelvis"))
    w = np.array(env.get_gyro(state.data, "pelvis"))
    commanded.append(cmd)
    actual.append([v[0], v[1], w[2]])
    if i % 2 == 0:
        frames.append(state)                        # 25 frames per second for the video
    if bool(state.done):
        falls += 1
        print(f"  It fell at t = {i * dt:.1f} s!")
        state = reset(jax.random.PRNGKey(i))

print(f"Episode of {len(commands) * dt:.0f} s, falls: {falls}")

# 5) Video with the camera that follows the robot
images = env.render(frames, height=480, width=640, camera="track")
mediapy.write_video("video_g1.mp4", images, fps=1.0 / (2 * dt))
print("Saved: video_g1.mp4")

# 6) Plot: does it do what we ask?
commanded, actual = np.array(commanded), np.array(actual)
t = np.arange(len(commanded)) * dt
fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
for k, label in enumerate(["forward (m/s)", "lateral (m/s)", "turn (rad/s)"]):
    axes[k].plot(t, commanded[:, k], "k--", label="commanded (joystick)")
    axes[k].plot(t, actual[:, k], label="actual (robot)")
    axes[k].set_ylabel(label)
    axes[k].grid(alpha=0.3)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("time (s)")
fig.suptitle("Joystick tracking: if the lines stay together, it obeys")
fig.tight_layout()
fig.savefig("velocity_tracking.png", dpi=100)
print("Saved: velocity_tracking.png")
