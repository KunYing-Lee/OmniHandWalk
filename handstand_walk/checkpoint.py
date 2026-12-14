"""Validate the model and packaged reference before inference."""

import hashlib
from copy import deepcopy

import torch

from .env.config import HandstandConfig, observation_contract
from .k1.robot import ASSET_PATH, JOINT_TABLE_PATH


def identity(experiment):
    return dict(
        observation_contract=observation_contract(experiment),
        robot_sha256=hashlib.sha256(ASSET_PATH.read_bytes()).hexdigest(),
        joints_sha256=hashlib.sha256(JOINT_TABLE_PATH.read_bytes()).hexdigest(),
        motion_sha256=hashlib.sha256(experiment.motion_file.read_bytes()).hexdigest(),
    )


def load_actor(checkpoint):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    experiment = HandstandConfig(checkpoint["experiment"]["task"])
    for field, value in identity(experiment).items():
        if checkpoint[field] != value:
            raise ValueError(f"Checkpoint mismatch for {field}")
    contract = checkpoint["observation_contract"]
    config = deepcopy(checkpoint["ppo_config"]["actor"])
    if config.pop("class_name") != "MLPModel":
        raise ValueError("Handstand export requires the reference MLPModel")
    actor = MLPModel(
        TensorDict({"policy": torch.zeros(1, contract["actor"])}, batch_size=[1]),
        checkpoint["ppo_config"]["obs_groups"],
        "actor",
        22,
        **config,
    ).eval()
    actor.load_state_dict(checkpoint["actor_state_dict"], strict=True)
    return actor
