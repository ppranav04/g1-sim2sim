import yaml
import sys
import math
from mujoco import MjModel


def load_spec(spec_path):
    with open(spec_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return data

def load_model(model_path):
    model = MjModel.from_binary_path(model_path)

    return model

def check_joint_order(spec, model):
    model_joints = []

    for i in range(1, model.njnt):
        model_joints.append(model.joint(i).name)

    if len(model_joints) != len(spec['joint_order']):
        raise ValueError (f"The number of model joints {len(model_joints)} and joint orders {len(spec['joint_order'])} is not equal")

    for i in range(len(model_joints)):
        if model_joints[i] != spec['joint_order'][i]:
            raise ValueError(f"At position {i} Model joint {model_joints[i]} and spec joint {spec['joint_order'][i]} are not the same")

def check_dimension(spec):
    spec_dims = 0
    for i in spec['observation']['blocks']:
        spec_dims += i['dim']

    if spec_dims != spec['observation']['size']:
        raise ValueError(f"spec dims: {spec_dims} is not equal to obs size: {spec['observation']['size']}")

def check_substeps(spec):
    ctrl_dt = spec['ctrl_dt']
    sim_dt = spec['sim_dt']

    result = ctrl_dt/sim_dt
    if math.isclose(result, round(result)):
        return round(result)
    else:
        raise ValueError(f"unrounded value {result} isn't very close to the rounded one {round(result)}")

def check_actuators(spec, model):
    if len(spec['joint_order']) != model.nu:
        raise ValueError (f"The number of joint orders: {len(spec['joint_order'])} and model actuators: {model.nu} is not equal")
    if len(spec['actuation']) != len(spec["joint_order"]):
        raise ValueError (f"The number of spec actuators: {len(spec['actuation'])} and joint orders: {len(spec["joint_order"])} is not equal")
    for i in range(len(spec['joint_order'])):
        if model.actuator_trnid[i,0] != i+1:
            raise ValueError(f"Spec actuator no: {i} and model actuator no:{model.actuator_trnid[i,0]} not equal")
        if spec['joint_order'][i] != model.actuator(i).name:
            raise ValueError(f"Spec joint order: {spec['joint_order'][i]} and model joint order:{model.actuator(i).name} not equal")
        if spec['joint_order'][i] != spec['actuation'][i]['name']:
            raise ValueError(f"Spec joint order: {spec['joint_order'][i]} and spec actuation order:{spec['actuation'][i]['name']} not equal")


def main():
    spec_path = sys.argv[1]
    model_path = sys.argv[2]

    spec_data = load_spec(spec_path)
    model_data = load_model(model_path)

    check_joint_order(spec_data, model_data)
    print("Joint order OK")

    check_dimension(spec_data)
    print("Observations size OK")

    substep = check_substeps(spec_data)
    print("Substeps OK")

    check_actuators(spec_data, model_data)
    print("Actuators OK")


if __name__ == "__main__":
    main()
