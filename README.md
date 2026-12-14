# g1-sim2sim

Take a reinforcement-learning walking policy for the Unitree G1 humanoid out of its training framework, and run it in plain MuJoCo + ONNX Runtime from two files: a policy and a spec.

![G1 walking and turning on the MuJoCo Menagerie model](./docs/rollout/g1_menagerie_walk_turn.gif)

  *The policy running in standalone MuJoCo on the Menagerie G1, driven by 'policy.onnx' and 'policy_spec.yaml'. No training code was installed. Policy was trained with PPO*

## How to run

Requires [uv](https://docs.astral.sh/uv/) and a desktop session.

```bash
git clone https://github.com/ppranav04/g1-sim2sim.git
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
git -C mujoco_menagerie sparse-checkout set unitree_g1
git -C mujoco_menagerie checkout 1b86ece576591213e2b666ebf59508454200ca97
cd g1-sim2sim
uv run python -m deploy.runner artifacts/policy_spec.yaml ../mujoco_menagerie/unitree_g1/scene.xml artifacts/policy.onnx
```

| Key | Action |
|---|---|
| Up / Down | Forward speed ±0.1 m/s |
| Left / Right | Turn rate ±0.1 rad/s |
| Enter | Stop |

## Results
| Check | Result |
|---|---|
| ONNX vs original policy, 1000 observations | max difference 1.3e-6 ([details](docs/parity.md)) |
| Forward command 0.5 m/s, training model, one 10 s run | mean 0.439 m/s, no fall |

## Training
The policy was trained with PPO on MuJoCo Playground's existing `G1JoystickFlatTerrain` task, using its default rewards and settings: about 200M steps, one seed, final eval reward 17.36. The contribution of this repo is the deployment side, not the task or the rewards.

![Policy in the Playground training environment](./docs/rollout/g1_baseline_rollout.gif)

*The same policy in the training environment.*

## Known limits

- Simulation only. Nothing here has been run on a real robot.
- Flat ground only.
- Command tracking has been measured at one forward speed. Turning, latency, sensor noise and pushes have not been measured yet.

## Credits

- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground): training task
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): G1 model, under its own license in `unitree_g1/LICENSE`

Code in this repo is under the [MIT License](LICENSE.md).
