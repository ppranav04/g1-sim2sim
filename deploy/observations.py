import sys
import numpy as np
from deploy import spec
import mujoco

def build_observation(model, model_data, default_pose, command, last_act, phase):

    move_array = np.zeros(6)
    mujoco.mj_objectVelocity(model, model_data, mujoco.mjtObj.mjOBJ_SITE, model.site('imu_in_pelvis').id, move_array, 1)

    gyro = move_array[0:3]
    linvel = move_array[3:6]

    rotation = model_data.site('imu_in_pelvis').xmat.reshape(3,3)
    gravity = rotation.T @ np.array([0, 0, -1])

    obs = np.concatenate([linvel, gyro , gravity, command, model_data.qpos[7:] - default_pose, model_data.qvel[6:], last_act, np.cos(phase), np.sin(phase)])

    return obs.astype(np.float32)

def default_pose_array(spec_load):
    result = []
    for i in spec_load['joint_order']:
        if i in spec_load['default_pose'].keys():
            result.append(spec_load['default_pose'][i])
        else:
            raise ValueError(f"{i} not in default_pose")

    return result

def main():
    spec_path = sys.argv[1]
    model_path = sys.argv[2]

    spec_load = spec.load_spec(spec_path)
    model = spec.load_model(model_path)

    model_data = mujoco.MjData(model)

    model_data.qpos[0:3] = spec_load['base_pose']['position']
    model_data.qpos[3:7] = spec_load['base_pose']['orientation']
    default_pose = default_pose_array(spec_load)
    model_data.qpos[7:36] = default_pose



    model_data.qvel[0] = 0.5
    model_data.qvel[5] = 0.3
    mujoco.mj_forward(model, model_data)

    command = [0.5, 0, 0.2]
    last_act = np.full(29, 0.1)
    phase = [0, np.pi]
    obs_result = build_observation(model, model_data, default_pose, command, last_act, phase)
    print(obs_result)


if __name__ == "__main__":
    main()
