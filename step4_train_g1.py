"""Step 4: first PPO training run, using a G1 environment that ships with Playground.

The G1 learns to walk following a commanded velocity (a "joystick").
This is not our task yet: it is for learning how a training run works.

Usage on Colab:  python step4_train_g1.py 100000000           (100 million steps)
Quick test:      python step4_train_g1.py 20000 64            (few steps, 64 worlds)
"""
import functools
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

# --- Compatibility patch ------------------------------------------------------
# Brax 0.14.2 calls jax.device_put_replicated / device_put_sharded, which newer
# JAX versions removed. We re-create them here with jax.device_put.
# (You do not need to understand this to follow the rest of the script.)
def _mesh(devices):
    mesh = jax.sharding.Mesh(np.array(devices), ("d",))
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))


def _device_put_replicated(x, devices):
    n = len(devices)
    return jax.device_put(jax.tree.map(lambda a: jnp.stack([jnp.asarray(a)] * n), x), _mesh(devices))


def _device_put_sharded(xs, devices):
    return jax.device_put(jax.tree.map(lambda *a: jnp.stack(a), *xs), _mesh(devices))


jax.device_put_replicated = _device_put_replicated
jax.device_put_sharded = _device_put_sharded
# ------------------------------------------------------------------------------

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

ENV_NAME = "G1JoystickFlatTerrain"
TOTAL_STEPS = int(float(sys.argv[1])) if len(sys.argv) > 1 else 20_000_000

# 1) The environment: scene + observations + reward + reset (all in JAX/MJX)
env = registry.load(ENV_NAME)

# 2) The PPO hyperparameters Playground uses for this environment
ppo_params = locomotion_params.brax_ppo_config(ENV_NAME)
ppo_params.num_timesteps = TOTAL_STEPS    # the original uses 200 M; we use fewer on free Colab
if len(sys.argv) > 2:                     # quick tests: number of worlds
    ppo_params.num_envs = int(sys.argv[2])
    ppo_params.batch_size = min(ppo_params.batch_size, ppo_params.num_envs)
    ppo_params.num_minibatches = 2
    ppo_params.num_evals = 2
    ppo_params.unroll_length = 5

print(f"Device: {jax.devices()[0]}")
print(f"Environment {ENV_NAME}: observes {env.observation_size}, controls {env.action_size} motors")
print(f"Parallel worlds: {ppo_params.num_envs}   Total steps: {ppo_params.num_timesteps:,}")

# 3) The networks: the policy (chooses actions) and the critic/value (estimates how well it is going)
params = dict(ppo_params)
net_config = params.pop("network_factory")
network_factory = functools.partial(ppo_networks.make_ppo_networks, **net_config)

# 4) Each evaluation prints the mean episode reward: it should go UP
history = {"steps": [], "reward": []}
t0 = time.time()


def progress(step, metrics):
    r = float(metrics["eval/episode_reward"])
    history["steps"].append(step)
    history["reward"].append(r)
    print(f"  step {step:>12,}   reward {r:8.2f}   ({time.time() - t0:5.0f} s)", flush=True)


train = functools.partial(ppo.train, **params, network_factory=network_factory, progress_fn=progress)
make_policy, policy_params, _ = train(
    environment=env,
    eval_env=registry.load(ENV_NAME),
    wrap_env_fn=wrapper.wrap_for_brax_training,
)
print(f"Training finished in {(time.time() - t0) / 60:.1f} min")

# 5) Save the learned "brain", the curve and the history
with open("policy_g1.pkl", "wb") as f:
    pickle.dump(policy_params, f)
plt.plot(history["steps"], history["reward"], "o-")
plt.xlabel("environment steps")
plt.ylabel("mean episode reward")
plt.title(ENV_NAME)
plt.grid(alpha=0.3)
plt.savefig("reward_curve.png", dpi=100)
with open("reward_history.csv", "w") as f:
    f.write("steps,reward\n")
    for s, r in zip(history["steps"], history["reward"]):
        f.write(f"{s},{r}\n")
print("Saved: policy_g1.pkl, reward_curve.png and reward_history.csv")
