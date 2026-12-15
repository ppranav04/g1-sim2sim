import sys
import mujoco
import mujoco.viewer
import onnxruntime
import numpy as np
import time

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


def control(obs_result, last_act, phase, command, setup):
    policy_input = obs_result.reshape(1, 103)

    feeds = {'obs': policy_input}
    action = setup['sess'].run(None, feeds)[0][0]

    setup['model_data'].ctrl[:] = setup['default_pose'] + setup['spec']['action_scale'] * action

    for _ in range(setup['substep']):
        mujoco.mj_step(setup['model'], setup['model_data'])

    obs_result = build_observation(setup['model'], setup['model_data'], setup['default_pose'], command, last_act, phase)

    # Update
    last_act = action

    new_phase = phase + 2*np.pi * setup['spec']['ctrl_dt'] * setup['gait_freq']
    new_phase = ((new_phase + np.pi) % (2*np.pi)) - np.pi

    return obs_result, last_act, new_phase

def main():
    spec_path = sys.argv[1]
    model_path = sys.argv[2]
    policy_path = sys.argv[3]

    spec = load_spec(spec_path)
    model = load_model(model_path)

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

    with mujoco.viewer.launch_passive(model, model_data, key_callback=keys) as viewer:
        while viewer.is_running():
            t_start = time.perf_counter()

            obs_result, last_act, phase = control(obs_result, last_act, phase, command, setup)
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
