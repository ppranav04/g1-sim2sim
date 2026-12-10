import numpy as np
import jax
import json
import sys
from pathlib import Path

from brax.training.agents.ppo import checkpoint, networks as ppo
from brax.training.acme import running_statistics
from brax.training import networks

def policy_forward(
        obs: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        layers: list,
    ) -> np.ndarray:


    x = (obs - mean) / std

    # Forward pass through hidden layers
    for i in range(0,3):
        weight, bias = layers[i]
        x = x @ weight + bias
        x = x / (1.0 + np.exp(-x))

    weight, bias = layers[3]
    x = x @ weight + bias

    action = np.tanh(x[:,:29])
    return action


def main():
    ckpt_dir = Path(sys.argv[1])
    cfg = json.loads(Path.read_text(ckpt_dir / "ppo_network_config.json"))
    kw = cfg["network_factory_kwargs"]

    observation_size = {}

    for name, entry in cfg["observation_size"].items():
        observation_size[name] = tuple(entry["shape"])

    params = checkpoint.load(ckpt_dir)

    mean = params[0].mean['state']
    std = params[0].std['state']

    layers = []
    layers.append((params[1]['params']['hidden_0']['kernel'], params[1]['params']['hidden_0']['bias']))
    layers.append((params[1]['params']['hidden_1']['kernel'], params[1]['params']['hidden_1']['bias']))
    layers.append((params[1]['params']['hidden_2']['kernel'], params[1]['params']['hidden_2']['bias']))
    layers.append((params[1]['params']['hidden_3']['kernel'], params[1]['params']['hidden_3']['bias']))

    obs = np.random.default_rng(42).standard_normal((1000, 103)) * std + mean
    obs = obs.astype(np.float32)

    output = policy_forward(obs, mean, std, layers)

    activation_var = networks.ACTIVATION[kw["activation"]]

    ppo_network = ppo.make_ppo_networks(
        observation_size,
        cfg["action_size"],
        preprocess_observations_fn = running_statistics.normalize,
        policy_hidden_layer_sizes = tuple(kw["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes = tuple(kw["value_hidden_layer_sizes"]),
        activation = activation_var,
        policy_obs_key = kw["policy_obs_key"],
        value_obs_key = kw["value_obs_key"],
        distribution_type = kw["distribution_type"],
        )

    make_policy = ppo.make_inference_fn(ppo_network)
    inference_func = make_policy(params, deterministic=True)

    result = np.asarray(inference_func({'state': obs}, jax.random.PRNGKey(0))[0])

    print("Output shape: ", output.shape)
    print("Result shape: ", result.shape)
    print("Output Max: ", np.max(output))
    print("Output Min: ", np.min(output))

    max_list = []
    for i in range(1000):
        for j in range(29):
            max_list.append(abs(output[i][j] - result[i][j]))

    print("Max abs diff: ", max(max_list))


if __name__ == "__main__":
    main()
