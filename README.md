# Booster K1 handstand walking

Two policies trained from scratch: **hold** (stand → handstand → stand) and **walk** (omnidirectional walking on the hands). Both control all 22 joints at 50 Hz.

<table>
  <tr>
    <th>Real K1</th>
    <th>Simulation (1.15× speed; arrow = walk command)</th>
  </tr>
  <tr>
    <td><img src="docs/media/real.webp" width="360" alt="Real K1 handstand walking"></td>
    <td><img src="docs/media/sim.webp" width="360" alt="Simulated K1 handstand walking"></td>
  </tr>
</table>

| Policy | Starts from | Commands |
| --- | --- | --- |
| hold | standing (half of resets perturbed) | follows a 2,499-frame stand → inversion → hold → return reference |
| walk | inverted pose (reference frame 1059) | forward / lateral ±0.2 m/s, yaw ±0.3 rad/s |

## Setup

Linux with CUDA, Git and uv. `bootstrap.sh` installs the pinned Isaac Lab, patches MuJoCo Warp and converts the K1 MJCF to USD.

```sh
bash bootstrap.sh
. vendor/IsaacLab/.venv/bin/activate
```

CPU-only (tests and ONNX export): `uv venv --python 3.12 && uv pip install -e '.[test]'`.

## Train, evaluate, export

```sh
python -m omnihandwalk.train hold --output runs/hold        # 4,096 worlds, 30k PPO updates
python -m omnihandwalk.eval --checkpoint runs/hold/model_030000.pt --output runs/hold/eval.json
python -m omnihandwalk.export --checkpoint runs/hold/model_030000.pt --output runs/hold/actor.onnx
```

Replace `hold` with `walk` for the walk policy. Quick check: `python -m omnihandwalk.train walk --num-envs 64 --iterations 2 --output runs/smoke`. Tests: `python -m pytest -q -m 'not gpu'` (add `-m gpu` on a CUDA machine).

## ONNX interface

| Input (float32) | Shape | Meaning |
| --- | --- | --- |
| `obs` | [1, 122] hold / [1, 125] walk | reference joint pos+vel (44), trunk orientation (6), angular velocity (3), joint offsets (22), joint velocities (22), previous action (22), projected gravity (3); walk appends the command (3) |
| `time_step` | [1, 1] | reference tick, capped at the final frame |

The first output `actions` [1, 22] gives joint targets `HOME_POSITION + ACTION_SCALE * actions` (constants in [robot.py](omnihandwalk/k1/robot.py)). The graph includes the frozen observation normalization and reference.

See the [K1 asset attribution](omnihandwalk/k1/assets/ATTRIBUTION.md).
