import mujoco
import mujoco.viewer
import onnxruntime
import numpy as np
import time
import argparse
import csv
from pathlib import Path
from collections import deque


from deploy.observations import build_observation, default_pose_array

from deploy.spec import (
    load_spec,
    load_model,
    check_joint_order,
    check_dimension,
    check_substeps,
    check_actuators,
    apply_spec,
)


def control(obs_result, last_act, phase, command, setup, queue):
    policy_input = obs_result.reshape(1, 103)

    feeds = {'obs': policy_input}

    t_start = time.perf_counter()
    action = setup['sess'].run(None, feeds)[0][0]
    t_end = time.perf_counter()
    tt = t_end-t_start
    queue.append(action)
    applied = queue.popleft()

    setup['model_data'].ctrl[:] = setup['default_pose'] + setup['spec']['action_scale'] * applied

    for _ in range(setup['substep']):
        mujoco.mj_step(setup['model'], setup['model_data'])

    obs_result = build_observation(setup['model'], setup['model_data'], setup['default_pose'], command, last_act, phase)

    # Update
    last_act = action

    new_phase = phase + 2*np.pi * setup['spec']['ctrl_dt'] * setup['gait_freq']
    new_phase = ((new_phase + np.pi) % (2*np.pi)) - np.pi

    return obs_result, last_act, new_phase, tt

end_time = 20

def command_at(t):

    if 0 <= t < 2:
        command = [0.0, 0.0, 0.0]
    elif 2 <= t < 7:
        command = [0.5, 0.0, 0.0]
    elif 7 <= t < 11:
        command = [1.0, 0.0, 0.0]
    elif 11 <= t < 15:
        command = [1.0, 0.0, 0.5]
    elif 15 <= t < 18:
        command = [0.0, 0.0, 1.0]
    elif 18 <= t < end_time:
        command = [0.0, 0.0, 0.0]
    else:
        raise ValueError("t ≥ 20 or a negative t")
    return command

pushes = {200: np.array([0., 1.]), 450: np.array([-1., 0.]), 650: np.array([0., -1.])}

def main():
    parser = argparse.ArgumentParser(description="Run the G1 ONNX walking policy in MuJoCo from a policy spec")
    parser.add_argument("spec_path", type=Path, help="Path to the spec file")
    parser.add_argument("model_path", type=Path, help="Path to the model file")
    parser.add_argument("policy_path", type=Path, help="Path to the policy file")
    parser.add_argument('--headless', action='store_true', help='Enable headless mode')
    parser.add_argument(
        "--log",
        default=None,
        type=Path,
        help="logging argument"
    )
    parser.add_argument('--delay-steps', default=0, type=int, help='control steps of action delay (1 step = ctrl_dt, 20 ms for this spec)')
    parser.add_argument('--push-mps', default=0, type=float, help='Enable headless mode')

    args = parser.parse_args()

    spec_path = args.spec_path
    model_path = args.model_path
    policy_path = args.policy_path
    headless = args.headless
    log = args.log
    delay_steps = args.delay_steps
    if delay_steps < 0:
        parser.error("delay-steps must be ≥ 0")

    push_mps = args.push_mps
    if push_mps < 0:
        parser.error("push-mps must be ≥ 0")

    spec = load_spec(str(spec_path))
    model = load_model(str(model_path))

    check_joint_order(spec, model)
    print("Joint order OK")

    check_dimension(spec)
    print("Observations size OK")

    substep = check_substeps(spec)
    print("Substeps OK")

    check_actuators(spec, model)
    print("Actuators OK")

    apply_spec(spec, model)
    sess = onnxruntime.InferenceSession(policy_path, providers = ["CPUExecutionProvider"])

    model_data = mujoco.MjData(model)

    model_data.qpos[0:3] = spec['base_pose']['position']
    model_data.qpos[3:7] = spec['base_pose']['orientation']
    default_pose = default_pose_array(spec)
    model_data.qpos[7:36] = default_pose

    for block in spec['observation']['blocks']:
        if block['name'] == 'phase':
            gait_freq = block['gait_freq']

    mujoco.mj_forward(model, model_data)

    forward_speed = []
    inference_durations = []

    if headless:
        command = [0.0, 0.0, 0.0]
    else:
        command = [0.0, 0.0, 0.0]
    def keys(code):
        if code == 265: # up
            command[0] += 0.1
        elif code == 264:
            command[0] -= 0.1
        elif code == 263:
            command[2] += 0.1
        elif code == 262:
            command[2] -= 0.1
        elif code == 257:
            command[0] = 0.0
            command[2] = 0.0

        command[0] = np.clip(command[0], spec['command']['lin_vel']['x'][0], spec['command']['lin_vel']['x'][1])
        command[2] = np.clip(command[2], spec['command']['ang_vel_yaw'][0], spec['command']['ang_vel_yaw'][1])
        command[0] = round(command[0],1)
        command[2] = round(command[2],1)
        print(command)

    last_act = np.zeros(29)
    phase = np.array([0, np.pi])
    obs_result = build_observation(model, model_data, default_pose, command, last_act, phase)

    setup = {'sess':sess, 'model':model, 'model_data':model_data, 'default_pose':default_pose, 'spec':spec, 'substep':substep, 'gait_freq':gait_freq}

    queue = []
    for _ in range(delay_steps):
        queue.append(np.zeros(29))

    queue = deque(queue)

    if headless:
        steps = round(end_time / spec['ctrl_dt'])
        rows = []

        for i in range(steps):
            t = i * spec['ctrl_dt']
            command = command_at(t)
            if i in pushes:
                model_data.qvel[0:2] += pushes[i] * push_mps
                log_push = push_mps
            else:
                log_push = 0
            obs_result, last_act, phase, tt = control(obs_result, last_act, phase, command, setup, queue)
            inference_durations.append(tt)
            rows.append([t, command[0], command[2], obs_result[0], obs_result[5], model_data.qpos[2], tt*1000, log_push])

        if log is not None:
            with open(log, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['t_s', 'cmd_vx_mps', 'cmd_yaw_radps', 'vx_mps', 'yaw_rate_radps', 'height_m', 'infer_ms', 'push_mps'])
                writer.writerows(rows)

        print(f"Sim time: {model_data.time}")
        print(f"Base height: {model_data.qpos[2]}")
        print(f"p50: {np.percentile(inference_durations, 50) * 1000} ms")
        print(f"p99: {np.percentile(inference_durations, 99) * 1000} ms")
    else:
        with mujoco.viewer.launch_passive(model, model_data, key_callback=keys) as viewer:
            while viewer.is_running():
                t_start = time.perf_counter()

                obs_result, last_act, phase, _ = control(obs_result, last_act, phase, command, setup, queue)
                forward_speed.append(obs_result[0])

                viewer.sync()
                t_end = time.perf_counter()
                tt = spec['ctrl_dt'] - (t_end-t_start)
                if tt > 0:
                    time.sleep(tt)
        print(f"Sim time: {model_data.time}")
        print(f"Base height: {model_data.qpos[2]}")
        print(f"Forward speed avg: {np.mean(forward_speed[100:])}")

if __name__ == "__main__":
    main()
