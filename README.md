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

All runs: Menagerie G1 `scene.xml` (commit 1b86ece) with the spec's gains and physics applied, a 20 s command sequence, one run per condition, CPU only. Tracking is measured after a 1 s settling window in each segment. A fall means base height below 0.5 m.

**Export and deployment**

| Check | Result |
|---|---|
| ONNX vs original policy, 1000 observations | max difference 1.3e-6 ([details](docs/parity.md)) |
| Spec vs training model (gains, damping, armature, friction, torque limits, solver settings) | identical: a 10 s run with and without the spec applied is bit-identical |
| Policy inference, ONNX Runtime CPU | p50 0.03 ms, p99 0.04-0.09 ms over 9 runs of 1000 steps (first 10 skipped as warm-up); worst p99 is about 0.5% of the 20 ms control step |

**Command tracking, nominal** (mean measured value per segment)

| Segment | Command | Training model | Menagerie |
|---|---|---|---|
| 0-2 s | stand | 0.004 m/s | 0.005 m/s |
| 2-7 s | forward 0.5 m/s | 0.416 m/s | 0.419 m/s |
| 7-11 s | forward 1.0 m/s | 0.937 m/s | 0.936 m/s |
| 11-15 s | forward 1.0 m/s + turn 0.5 rad/s | 0.949 m/s, turn 0.130 rad/s | 0.946 m/s, turn 0.113 rad/s |
| 15-18 s | turn 1.0 rad/s on the spot | 0.695 rad/s | 0.691 rad/s |
| 18-20 s | stop | 0.005 m/s | 0.006 m/s |

The two models agree to within 0.003 m/s and 0.02 rad/s: changing the simulator model barely changes the behaviour.

**Robustness (Menagerie)**

| Condition | Fell? | Survived | Forward speed at 1.0 m/s command |
|---|---|---|---|
| Nominal | no | 20.0 s | 0.936 m/s |
| +20 ms action delay (1 step) | no | 20.0 s | 0.954 m/s |
| +40 ms action delay (2 steps) | yes | 12.5 s | 0.911 m/s (before the fall) |
| +60 ms action delay (3 steps) | yes | 7.6 s | fell in this segment |
| Pushes 0.5 m/s | no | 20.0 s | 0.844 m/s |
| Pushes 1.0 m/s | no | 20.0 s | 0.723 m/s |
| Pushes 2.0 m/s | yes | 13.6 s (after the third push) | 0.390 m/s |
| Pushes 3.0 m/s | yes | 4.7 s (after the first push) | fell before this segment |

## How the tests work

- **Command sequence:** stand (0-2 s), forward 0.5 m/s (2-7 s), forward 1.0 m/s (7-11 s), forward 1.0 m/s with turn 0.5 rad/s (11-15 s), turn 1.0 rad/s on the spot (15-18 s), stop (18-20 s).
- **Action delay:** the motors receive the action the policy computed N control steps earlier (1 step = 20 ms). The policy still sees its own latest action in its observation, as it would on a robot that doesn't know about the delay.
- **Pushes:** a sudden change of the base's horizontal velocity, applied the same way as during training, at 4 s (sideways), 9 s (backwards) and 13 s (sideways, the other way).
- **Measurements:** forward speed and turn rate are read from the policy's own observation (pelvis IMU frame). Each headless run writes a per-step CSV with `--log`, and `qa/report.py` summarises it per segment.
- **Options:** `--headless` runs the fixed sequence without a viewer, `--delay-steps N` adds action delay, `--push-mps X` sets the push size.

## Training
The policy was trained with PPO on MuJoCo Playground's existing `G1JoystickFlatTerrain` task, using its default rewards and settings: about 200M steps, one seed, final eval reward 17.36. The contribution of this repo is the deployment side, not the task or the rewards.

![Policy in the Playground training environment](./docs/rollout/g1_baseline_rollout.gif)

*The same policy in the training environment.*

## Known limits

- **Simulation only.** Nothing here has been run on a real robot.
- **Flat ground only.**
- **Turning is weak.** While walking at 1.0 m/s, a 0.5 rad/s turn command gives about 0.12 rad/s; on the spot, 1.0 rad/s gives about 0.69. It's the same on both models, so it comes from the trained policy, not the deployment.
- **Little tolerance for delay.** The policy was trained with no action delay. It walks with 20 ms but falls with 40 ms. Training with randomised delay is the usual fix; it isn't done here.
- **One push sequence.** Pushes were tested at one fixed set of times and directions, one run per size. The simulation is deterministic, so the results are exact for this sequence, but they're a single sample, not a general robustness estimate.
- **After a fall,** per-segment numbers describe a robot lying on the ground; they're left out of the tables.
- **Not tested:** sensor noise and a different simulation timestep.
- **The quickstart** clones Menagerie next to the repo. Development used Playground's bundled copy of the same Menagerie commit; the quickstart path itself hasn't been checked from a fresh clone.

## Credits

- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground): training task
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): G1 model, under its own license in `unitree_g1/LICENSE`
