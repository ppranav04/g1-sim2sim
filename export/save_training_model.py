import mujoco
from pathlib import Path
from mujoco import MjModel
from mujoco_playground import registry
load = registry.load('G1JoystickFlatTerrain').mj_model

mujoco.mj_saveModel(load, str(Path.home() / "g1_ws" / "g1_outputs" / "g1_training_flat.mjb"))

model = MjModel.from_binary_path(str(Path.home() / "g1_ws" / "g1_outputs" / "g1_training_flat.mjb"))
print(f"Positions: {model.nq}, DOF: {model.nv} and Scalar actuator controls: {model.nu}")
