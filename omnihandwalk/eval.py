"""Evaluate the complete handstand sequence or fixed hand-walk commands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from .checkpoint import load_actor
from .env.config import HandstandConfig
from .sim.contact_lock import checked_simulation_launcher

COMMANDS = [
    (0.0, 0.0, 0.0),
    (0.15, 0.0, 0.0),
    (-0.15, 0.0, 0.0),
    (0.0, 0.15, 0.0),
    (0.0, -0.15, 0.0),
    (0.0, 0.0, 0.3),
    (0.0, 0.0, -0.3),
]


def yaw(env):
    x, y, z, w = env.robot.data.root_link_quat_w.torch.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rollout(env, actor, command=None, seconds=20):
    n = env.num_envs
    obs, _ = env.reset(seed=env.experiment.seed)
    active = torch.ones(n, dtype=torch.bool, device=env.device)
    if command is None:
        steps = env.motion.num_frames - env.experiment.eval_start_frame
        held = torch.zeros_like(active, dtype=torch.long)
        saturated = torch.zeros(2, device=env.device)
    else:
        steps = round(seconds / env.step_dt)
        env.velocity_command[:] = env.actions.new_tensor(command)
        obs["policy"][:, -3:] = env.velocity_command
        previous = yaw(env)
        drift = torch.zeros(n, device=env.device)
        achieved = torch.zeros(3, device=env.device, dtype=torch.float64)
        samples = torch.zeros((), device=env.device, dtype=torch.long)

    for tick in range(steps):
        obs, *_ = env.step(actor(TensorDict(obs, batch_size=[n])))
        active &= ~env.step_fall
        if command is None:
            held += env.step_hold_ticks
            if 200 <= tick <= 350:
                saturated += env.step_shoulder_hits[:, (0, 2)].sum(0)
        else:
            active &= ~torch.stack(tuple(env.termination_terms.values())).any(0)
            velocity, rate = env.heading_velocity()
            achieved += torch.cat((velocity, rate[:, None]), -1)[active].double().sum(0)
            samples += active.sum()
            current = yaw(env)
            delta = current - previous
            drift += torch.where(active, torch.atan2(delta.sin(), delta.cos()), 0.0)
            previous = current

    result = dict(worlds=n, falls=int((~active).sum()))
    if command is None:
        state = env.evaluation_state()
        standing = (state["up"] > 0.9) & state["foot"] & ~state["hand"] & ~state["other"]
        result.update(
            completed=int((active & standing).sum()),
            mean_hold_s=float(held.float().mean() * env.physics_dt),
            shoulder_pitch_saturation_pct=(100 * saturated / (151 * n * env.cfg.decimation)).tolist(),
        )
    else:
        result.update(
            command=command,
            seconds=seconds,
            prefall_samples=int(samples),
            mean_velocity=(achieved / samples).tolist() if samples else None,
        )
        if not any(command):
            result["mean_abs_yaw_drift_rad"] = float(drift.abs().mean())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start-frame", type=int, default=0, help="Hold only: start on the reference at this frame"
    )
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    task = checkpoint["experiment"]["task"]
    walk = task == "walk"
    count = args.num_envs if args.num_envs is not None else (512 if walk else 256)
    cfg = HandstandConfig(
        task,
        count,
        args.seed,
        args.device,
        evaluation=True,
        fixed_velocity_command=COMMANDS[0] if walk else None,
        eval_start_frame=args.start_frame,
    )
    launch = checked_simulation_launcher()
    from .env.isaac import HandstandEnv
    from .sim.scene import make_env_cfg

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    actor = load_actor(checkpoint).to(args.device).eval()
    scene = make_env_cfg(cfg)
    with launch(scene), torch.inference_mode():
        env = HandstandEnv(scene, cfg)
        try:
            if walk:
                results = [rollout(env, actor, c) for c in COMMANDS]
                results.append(rollout(env, actor, COMMANDS[0], 60))
            else:
                results = [rollout(env, actor)]
        finally:
            env.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(
        dict(task=task, seed=args.seed, start_frame=args.start_frame, results=results), indent=2
    )
    args.output.write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
