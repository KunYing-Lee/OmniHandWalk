"""Train a K1 handstand or hand-walk policy from scratch."""

import argparse
import json
import random
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .checkpoint import identity, transfer_state
from .env.config import HandstandConfig, observation_contract
from .sim.contact_lock import checked_simulation_launcher

STD_FLOOR, STD_FLOOR_UNTIL = 0.25, 2000


def ppo_config(seed=42, iterations=30000):
    return {
        "seed": seed,
        "num_steps_per_env": 24,
        "max_iterations": iterations,
        "save_interval": 500,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "handstand_walk.ppo:MuonPPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 0.001,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.005,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "normalize_advantage_per_mini_batch": False,
            "optimizer": "adam",
            "muon_weight_decay": 0.0,
            "muon_momentum": 0.95,
            "muon_ns_steps": 5,
        },
        "logger": "tensorboard",
        "experiment_name": "k1_handstand",
    }


def train(env, wrapped, output, iterations, init=None, resume=None):
    from rsl_rl.runners import OnPolicyRunner
    from rsl_rl.utils import check_nan

    experiment = env.experiment
    config = ppo_config(experiment.seed, iterations)
    run = identity(experiment)
    run.update(ppo_config=config, experiment=asdict(experiment), solver=asdict(experiment.solver))
    (output / "config.json").write_text(json.dumps(run, indent=2))
    runner = OnPolicyRunner(wrapped, deepcopy(config), str(output), experiment.device)
    if init is not None:
        for name in ("actor", "critic"):
            network = getattr(runner.alg, name)
            network.load_state_dict(
                transfer_state(
                    init[f"{name}_state_dict"],
                    network.state_dict(),
                    init["observation_contract"][f"{name}_fields"],
                    observation_contract(experiment)[f"{name}_fields"],
                ),
                strict=True,
            )
        run["init_checkpoint_sha256"] = init["sha256"]
        (output / "config.json").write_text(json.dumps(run, indent=2))
    start = 0
    if resume is not None:
        # Restore networks, normalizers and optimizer; the reference-sampler failure bins start empty.
        runner.alg.load(resume, None, strict=True)
        start = resume["updates_completed"]
        run["resume_checkpoint_sha256"] = resume["sha256"]
        (output / "config.json").write_text(json.dumps(run, indent=2))
    print(f"Resume iteration {start}; start frame weight {experiment.start_frame_weight or None}", flush=True)
    runner.alg.train_mode()
    env.stagger_episodes()
    runner.logger.init_logging_writer()
    try:
        obs = wrapped.get_observations().to(experiment.device)
        for iteration in range(start, iterations):
            env.set_iteration(iteration)
            begin = time.perf_counter()
            with torch.inference_mode():
                for _ in range(config["num_steps_per_env"]):
                    obs, rewards, dones, extras = wrapped.step(runner.alg.act(obs))
                    check_nan(obs, rewards, dones)
                    runner.alg.process_env_step(obs, rewards, dones, extras)
                    runner.logger.process_env_step(rewards, dones, extras, None)
                runner.alg.compute_returns(obs)
            collected = time.perf_counter()
            losses = runner.alg.update()
            if experiment.task == "hold" and iteration < STD_FLOOR_UNTIL:
                with torch.no_grad():
                    for module in runner.alg.actor.modules():
                        if hasattr(module, "std_param"):
                            module.std_param.clamp_(min=STD_FLOOR)
                        if hasattr(module, "log_std_param"):
                            module.log_std_param.clamp_(min=float(torch.log(torch.tensor(STD_FLOOR))))
            if not all(np.isfinite(float(value)) for value in losses.values()):
                raise FloatingPointError("Non-finite handstand PPO losses")
            if not all(
                torch.isfinite(parameter).all()
                for model in (runner.alg.actor, runner.alg.critic)
                for parameter in model.parameters()
            ):
                raise FloatingPointError("Non-finite handstand network parameters")
            elapsed = time.perf_counter() - begin
            runner.logger.log(
                it=iteration,
                start_it=start,
                total_it=iterations,
                collect_time=collected - begin,
                learn_time=elapsed - (collected - begin),
                loss_dict=losses,
                learning_rate=runner.alg.learning_rate,
                action_std=runner.alg.get_policy().output_std,
                rnd_weight=None,
            )
            completed = iteration + 1

            if completed % config["save_interval"] == 0 or completed == iterations:
                state = runner.alg.save()
                state.update(**run, updates_completed=completed)
                torch.save(state, output / f"model_{completed:06d}.pt")
    finally:
        runner.logger.stop_logging_writer()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("hold", "walk"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--come-down-start-share",
        type=float,
        help="Share of resets starting in the come-down (default 0.2 for hold, 0 for walk)",
    )
    parser.add_argument(
        "--start-frame-weight",
        type=float,
        nargs=3,
        metavar=("FIRST", "LAST", "WEIGHT"),
        help="Multiply the adaptive sampling probability of bins whose centers lie in FIRST..LAST frames",
    )
    parser.add_argument("--resume", type=Path, help="Continue training from a checkpoint of the same recipe")
    parser.add_argument("--init-checkpoint", type=Path, help="Warm start from a checkpoint (hold to walk transfer)")
    args = parser.parse_args(argv)
    if args.iterations < 1 or args.num_envs < 1:
        parser.error("Environment count and iterations must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Select an empty output directory")
    share = args.come_down_start_share
    if share is None:
        share = 0.0 if args.task == "walk" else 0.2
    experiment = HandstandConfig(
        args.task,
        args.num_envs,
        args.seed,
        args.device,
        come_down_start_share=share,
        start_frame_weight=tuple(args.start_frame_weight or ()),
    )
    init = resume = None
    if args.resume is not None:
        import hashlib

        if args.init_checkpoint is not None:
            parser.error("Choose --resume or --init-checkpoint")
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume["sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
        saved = resume["experiment"]
        for field, value in asdict(experiment).items():
            if field not in ("device", "start_frame_weight") and saved.get(field) != value:
                parser.error(f"Resume checkpoint mismatch for {field}")
        for field, value in identity(experiment).items():
            if resume[field] != value:
                parser.error(f"Resume checkpoint mismatch for {field}")
        if resume["updates_completed"] >= args.iterations:
            parser.error("Resume checkpoint is already at the requested iteration count")
    if args.init_checkpoint is not None:
        import hashlib

        init = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        init["sha256"] = hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest()
        for field, value in identity(experiment).items():
            if field not in ("observation_contract", "motion_sha256") and init[field] != value:
                parser.error(f"Initial checkpoint mismatch for {field}")
    launch = checked_simulation_launcher()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(8)
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from .env.isaac import HandstandEnv
    from .sim.scene import make_env_cfg

    args.output.mkdir(parents=True, exist_ok=True)
    with launch(make_env_cfg(experiment)):
        env = HandstandEnv(make_env_cfg(experiment), experiment)
        try:
            train(env, RslRlVecEnvWrapper(env), args.output, args.iterations, init, resume)
        finally:
            env.close()


if __name__ == "__main__":
    main()
