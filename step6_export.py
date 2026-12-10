"""Step 6a (on Colab): take the "brain" out of JAX/Brax into formats anyone can read.

Reads policy_g1.pkl (which can only be opened with Brax installed) and saves:
  - policy_g1.npz  : the network numbers (weights) in numpy format
  - policy_g1.onnx : the same network in ONNX, the standard format for the real robot

Then it checks that the three versions (JAX, numpy and ONNX) give the SAME action.

Usage on Colab:
    pip install onnx onnxruntime
    python step6_export.py
"""
import numpy as np

N_ACTIONS = 29


# ---------- The network, written by hand with numpy (no JAX) ----------
def swish(x):
    return x / (1.0 + np.exp(-x))


def numpy_policy(weights, obs):
    """obs (103,) -> action (29,). The same as Brax does in deterministic mode."""
    x = (obs - weights["mean"]) / weights["std"]         # 1) normalize the observation
    n = sum(1 for k in weights if k.startswith("W"))
    for i in range(n):                                    # 2) layers: 512 -> 256 -> 128 -> 58
        x = x @ weights[f"W{i}"] + weights[f"b{i}"]
        if i < n - 1:
            x = swish(x)
    return np.tanh(x[:N_ACTIONS])                         # 3) mean action, between -1 and 1


# ---------- The same network in ONNX ----------
def build_onnx(weights, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    init = lambda name, a: numpy_helper.from_array(np.asarray(a, np.float32), name)
    inits = [init("mean", weights["mean"]), init("std", weights["std"])]
    inits += [numpy_helper.from_array(np.array([v], np.int64), name)  # to cut 58 -> 29
              for name, v in [("start", 0), ("end", N_ACTIONS), ("axis", 1)]]
    nodes = [helper.make_node("Sub", ["obs", "mean"], ["c"]),
             helper.make_node("Div", ["c", "std"], ["x0"])]
    n = sum(1 for k in weights if k.startswith("W"))
    for i in range(n):
        inits += [init(f"W{i}", weights[f"W{i}"]), init(f"b{i}", weights[f"b{i}"])]
        nodes += [helper.make_node("MatMul", [f"x{i}", f"W{i}"], [f"m{i}"]),
                  helper.make_node("Add", [f"m{i}", f"b{i}"], [f"z{i}"])]
        if i < n - 1:  # swish(z) = z * sigmoid(z)
            nodes += [helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]),
                      helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"x{i + 1}"])]
    nodes += [helper.make_node("Slice", [f"z{n - 1}", "start", "end", "axis"], ["action_mean"]),
              helper.make_node("Tanh", ["action_mean"], ["action"])]
    n_obs = len(weights["mean"])
    graph = helper.make_graph(
        nodes, "policy_g1",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", n_obs])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, ["batch", N_ACTIONS])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    import pickle

    import jax
    import jax.numpy as jnp

    # Same compatibility patch as in steps 4 and 5
    def _mesh(devs):
        mesh = jax.sharding.Mesh(np.array(devs), ("d",))
        return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))
    jax.device_put_replicated = lambda x, devs: jax.device_put(
        jax.tree.map(lambda a: jnp.stack([jnp.asarray(a)] * len(devs)), x), _mesh(devs))
    jax.device_put_sharded = lambda xs, devs: jax.device_put(
        jax.tree.map(lambda *a: jnp.stack(a), *xs), _mesh(devs))

    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from mujoco_playground import registry
    from mujoco_playground.config import locomotion_params

    ENV_NAME = "G1JoystickFlatTerrain"
    with open("policy_g1.pkl", "rb") as f:
        normalizer, policy_net, _ = pickle.load(f)

    # 1) Extract the numbers
    weights = {"mean": np.asarray(normalizer.mean["state"], np.float32),
               "std": np.asarray(normalizer.std["state"], np.float32)}
    layers = policy_net["params"]
    for i in range(len(layers)):
        weights[f"W{i}"] = np.asarray(layers[f"hidden_{i}"]["kernel"], np.float32)
        weights[f"b{i}"] = np.asarray(layers[f"hidden_{i}"]["bias"], np.float32)
    np.savez("policy_g1.npz", **weights)
    print("Saved: policy_g1.npz  layers:",
          [weights[f"W{i}"].shape for i in range(len(layers))])

    # 2) Build the ONNX file
    build_onnx(weights, "policy_g1.onnx")
    print("Saved: policy_g1.onnx")

    # 3) Check with real observations that JAX, numpy and ONNX agree
    env = registry.load(ENV_NAME)
    net_config = dict(locomotion_params.brax_ppo_config(ENV_NAME).network_factory)
    networks = ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=running_statistics.normalize, **net_config)
    with open("policy_g1.pkl", "rb") as f:
        params = pickle.load(f)
    jax_policy = jax.jit(ppo_networks.make_inference_fn(networks)(params, deterministic=True))

    import onnxruntime as ort
    session = ort.InferenceSession("policy_g1.onnx")
    worst_np, worst_onnx = 0.0, 0.0
    for seed in range(5):
        obs = env.reset(jax.random.PRNGKey(seed)).obs
        a_jax = np.asarray(jax_policy(obs, jax.random.PRNGKey(0))[0])
        o = np.asarray(obs["state"], np.float32)
        a_np = numpy_policy(weights, o)
        a_onnx = session.run(None, {"obs": o[None]})[0][0]
        worst_np = max(worst_np, np.abs(a_jax - a_np).max())
        worst_onnx = max(worst_onnx, np.abs(a_jax - a_onnx).max())
    print(f"Max difference from JAX -> numpy: {worst_np:.1e}   ONNX: {worst_onnx:.1e}")
    print("OK: all three give the same action" if max(worst_np, worst_onnx) < 1e-3
          else "WARNING: they do not match")


if __name__ == "__main__":
    main()
