# Booster K1 handstand walking

Train two independent policies from random weights. Each controls all 22 joints at 50 Hz with four 5 ms physics steps per action.

- **hold** follows a 2,499-frame sequence from standing through inversion, a sustained handstand and the return to standing. Half of resets use a perturbed standing pose. The rest sample the reference adaptively. Five penalties ramp up over 2,000 updates, with an exploration standard deviation floor of 0.25 during that interval.
- **walk** starts near an inverted pose from frame 1059. Its reference stays fixed while commands change. Forward and lateral speeds range from −0.2 to 0.2 m/s and yaw rate from −0.3 to 0.3 rad/s. Draws are 30% stationary, 40% single axis, 20% mixed and 10% extended stationary.

## Setup

For training and evaluation, use Linux with CUDA, Git and uv. Run commands from the repository root. The setup script installs the pinned Isaac Lab checkout and its locked dependencies, checks and applies the MuJoCo Warp kernels, and converts the included K1 MJCF to USD.

```sh
bash bootstrap.sh
. vendor/IsaacLab/.venv/bin/activate
python -m pytest -q -m gpu
```

For CPU tests and ONNX generation alone, use Python 3.12 on a platform with a current PyTorch wheel.

```sh
uv venv --python 3.12
uv pip install -e '.[test]'
. .venv/bin/activate
python -m pytest -q -m 'not gpu'
```

## Train

Use the Isaac Lab environment and an empty output directory for each run.

```sh
python -m handstand_walk.train hold --output runs/hold
python -m handstand_walk.train walk --output runs/walk
```

Defaults are 4,096 worlds, seed 42 and 30,000 PPO updates per policy. Each update collects 24 steps per world. The actor and critic use separate normalized ELU networks with widths 512, 256 and 128. Muon updates matrices and Adam updates the remaining parameters. Each run saves the configuration, TensorBoard events and a checkpoint every 500 updates and at the final update.

For a short simulator check, use a separate run directory.

```sh
python -m handstand_walk.train walk --num-envs 64 --iterations 2 --output runs/smoke
```

## Evaluate

```sh
python -m handstand_walk.eval --checkpoint runs/hold/model_030000.pt --output runs/hold/eval.json
python -m handstand_walk.eval --checkpoint runs/walk/model_030000.pt --output runs/walk/eval.json
```

Hold evaluation measures falls, completed returns to standing, observed hold time and shoulder saturation across 256 worlds. Walk evaluation uses 512 worlds initialized from the noisy inverted pose. It measures falls and heading-relative velocity before a fall for seven 20-second commands, then measures yaw drift during a 60-second stationary command. Set `--num-envs` and `--seed` to change the sample size and random draws.

## Export

```sh
python -m handstand_walk.export --checkpoint runs/hold/model_030000.pt --output runs/hold/actor.onnx
python -m handstand_walk.export --checkpoint runs/walk/model_030000.pt --output runs/walk/actor.onnx
```

The exporter checks the checkpoint against the model, joint table and reference, then compares ONNX Runtime outputs with PyTorch at four ticks. The graph contains the frozen observation normalization and reference.

| Float32 input | Shape | Meaning |
| --- | --- | --- |
| `obs` | [1, 122] or [1, 125] | Raw hold or walk observation |
| `time_step` | [1, 1] | Nonnegative reference tick capped at the final frame |

Observation order is reference joint positions and velocities (44), relative trunk orientation (6), body angular velocity (3), joint offsets (22), joint velocities (22), previous raw action (22) and projected gravity (3). Walk aligns the reference yaw to the robot and appends the forward, lateral and yaw command (3). Orientation uses the first two rotation matrix columns flattened in row order. Both critics have 355 inputs.

Outputs in order are `actions`, `joint_pos`, `joint_vel` (each [1, 22]), `body_pos_w`, `body_quat_w`, `body_lin_vel_w` and `body_ang_vel_w` (each [1, 25, 3] except quaternions [1, 25, 4] in wxyz order). Joint targets equal `HOME_POSITION + ACTION_SCALE * actions`. Use the full precision constants in [robot.py](handstand_walk/k1/robot.py). Graph metadata rounds numeric lists to three decimals.

See the [K1 asset attribution](handstand_walk/k1/assets/ATTRIBUTION.md) and [license notices](licenses/).
