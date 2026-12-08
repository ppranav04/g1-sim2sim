## Goal
g1-sim2sim aims to take a reinforcement-learning locomotion policy for the Unitree G1 humanoid out of its training framework and run it in a standalone MuJoCo + ONNX Runtime setup, using only the policy file and a spec.

## Status

![G1 baseline policy walking in the Playground training environment](./docs/rollout/g1_baseline_rollout.gif)

Baseline PPO policy done (~200M steps, MuJoCo Playground G1JoystickFlatTerrain), training environment rollout.

Final eval reward: 17.36 at 202M steps, single seed

Command following has not been checked yet.
