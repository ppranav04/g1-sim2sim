import json
import jax
import numpy as np
import sys
from pathlib import Path
from reference import policy_forward

from brax.training.agents.ppo import checkpoint, networks as ppo
from brax.training.acme import running_statistics
from brax.training import networks

import onnx
import onnxruntime
from onnx import TensorProto, numpy_helper
from onnx.helper import (
    make_model, make_node, make_graph,
    make_tensor_value_info, make_opsetid)
from onnx.checker import check_model



def build_model_graph(
        mean: np.ndarray,
        std: np.ndarray,
        w_b: list,
        opset_version: int = 17
    ):

    nodes = []
    ini = []
    obs = make_tensor_value_info('obs', TensorProto.FLOAT, ['batch', 103])

    sub = np.array(mean, dtype = np.float32)
    sub = numpy_helper.from_array(sub, name='sub')
    obs_node_sub = make_node('Sub', ['obs', 'sub'], ['obs_node_sub'])
    nodes.append(obs_node_sub)

    ini.append(sub)

    div = np.array(std, dtype = np.float32)
    div = numpy_helper.from_array(div, name='div')
    obs_node_div = make_node('Div', ['obs_node_sub', 'div'], ['obs_node'])
    nodes.append(obs_node_div)

    ini.append(div)

    node = 'obs_node'
    for i in range(len(w_b)):
        weights, bias = w_b[i]

        weights = np.array(weights, dtype = np.float32)
        bias = np.array(bias, dtype = np.float32)
        weights = numpy_helper.from_array(weights, name=f'weights_{i}')
        bias = numpy_helper.from_array(bias, name=f'bias_{i}')
        ini.append(weights)
        ini.append(bias)

        node_matmul = make_node('MatMul', [node, f'weights_{i}'], [f'node_matmul_{i}'])
        nodes.append(node_matmul)
        node_add = make_node('Add', [f'node_matmul_{i}', f'bias_{i}'], [f'node_add_{i}'])
        nodes.append(node_add)
        if i != len(w_b)-1:
            node_sigmoid = make_node('Sigmoid', [f'node_add_{i}'], [f'node_sigmoid_{i}'])
            nodes.append(node_sigmoid)
            node_SiLU = make_node('Mul', [f'node_add_{i}', f'node_sigmoid_{i}'], [f'node_{i}'])
            nodes.append(node_SiLU)
            node = f'node_{i}'
        else:
            node = f'node_add_{i}'

    starts = np.array([0], dtype=np.int64)
    starts = numpy_helper.from_array(starts, name='starts')

    ends = np.array([29], dtype=np.int64)
    ends = numpy_helper.from_array(ends, name='ends')

    axes = np.array([1], dtype=np.int64)
    axes = numpy_helper.from_array(axes, name='axes')

    ini.append(starts)
    ini.append(ends)
    ini.append(axes)

    slice_node = make_node('Slice', [node, 'starts', 'ends', 'axes'], ['slice_node'])
    nodes.append(slice_node)

    tanh_node = make_node('Tanh', ['slice_node'], ['result'])
    nodes.append(tanh_node)

    output = make_tensor_value_info('result', TensorProto.FLOAT, ['batch', 29])

    graph = make_graph(nodes,  # nodes
                    'policy',  # a name
                    [obs],  # inputs
                    [output], # outputs
                    initializer=ini,
                    )

    opset = make_opsetid("", opset_version)
    onnx_model = make_model(graph, opset_imports=[opset])
    return onnx_model


layers = []

def main():
    ckpt_dir = Path(sys.argv[1])
    cfg = json.loads(Path(ckpt_dir / "ppo_network_config.json").read_text())
    kw = cfg["network_factory_kwargs"]

    observation_size = {}

    for name, entry in cfg["observation_size"].items():
        observation_size[name] = tuple(entry["shape"])

    params = checkpoint.load(ckpt_dir)

    mean = params[0].mean['state']
    std = params[0].std['state']

    w_b = []
    w_b.append((params[1]['params']['hidden_0']['kernel'], params[1]['params']['hidden_0']['bias']))
    w_b.append((params[1]['params']['hidden_1']['kernel'], params[1]['params']['hidden_1']['bias']))
    w_b.append((params[1]['params']['hidden_2']['kernel'], params[1]['params']['hidden_2']['bias']))
    w_b.append((params[1]['params']['hidden_3']['kernel'], params[1]['params']['hidden_3']['bias']))

    obs = np.random.default_rng(42).standard_normal((1000, 103)) * std + mean
    obs = obs.astype(np.float32)

    model = build_model_graph(mean, std, w_b)
    print(onnx.printer.to_text(model.graph))


    onnx_policy_path = Path(sys.argv[2])
    onnx_policy_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, onnx_policy_path)
    policy = onnx.load_model(onnx_policy_path)

    check_model(policy, full_check=True)

    sess = onnxruntime.InferenceSession(onnx_policy_path,
                                        providers=["CPUExecutionProvider"])
    feeds = {'obs': obs}

    onnx_results = sess.run(None, feeds)[0]
    print("ONNX result shape: ", onnx_results.shape)


    # NUMPY model
    numpy_output = policy_forward(obs, mean, std, w_b)
    activation_var = networks.ACTIVATION[kw["activation"]]

    # BRAX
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

    brax_output = np.asarray(inference_func({'state': obs}, jax.random.PRNGKey(0))[0])

    # Output analysis

    print("Brax result shape: ", brax_output.shape)

    print("ONNX vs brax:")
    onnx_brax_max_list = []
    for i in range(1000):
        for j in range(29):
            onnx_brax_max_list.append(abs(onnx_results[i][j] - brax_output[i][j]))

    print("Max abs diff: ", max(onnx_brax_max_list))

    if max(onnx_brax_max_list) >= 1e-4:
        print("FAIL, max abs diff: ", max(onnx_brax_max_list))
        sys.exit(1)
    else:
        print("PASS, max abs diff: ", max(onnx_brax_max_list))
    print("ONNX vs numpy:")
    onnx_numpy_max_list = []
    for i in range(1000):
        for j in range(29):
            onnx_numpy_max_list.append(abs(onnx_results[i][j] - numpy_output[i][j]))

    print("Max abs diff: ", max(onnx_numpy_max_list))

    print("brax vs numpy:")
    brax_numpy_max_list = []
    for i in range(1000):
        for j in range(29):
            brax_numpy_max_list.append(abs(numpy_output[i][j] - brax_output[i][j]))

    print("Max abs diff: ", max(brax_numpy_max_list))

if __name__ == "__main__":
    main()
