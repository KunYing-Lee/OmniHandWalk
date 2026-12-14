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


def transfer_state(source, target, source_fields, target_fields):
    """Transfer weights by named observation term, including normalizer statistics.

    Columns for new terms keep the target's initial values (zero weights, mean 0,
    standard deviation 1), so extending the command preserves the source function.
    """

    def offsets(fields):
        result, start = {}, 0
        for name, width in fields:
            result[name] = slice(start, start + width)
            start += width
        if len(result) != len(fields):
            raise ValueError("Observation term names must be unique")
        return result

    old, new = offsets(source_fields), offsets(target_fields)
    if source.keys() != target.keys():
        raise ValueError("Incompatible checkpoint parameter names")
    state = {key: value.clone() for key, value in target.items()}
    for key, value in source.items():
        if key == "mlp.0.weight" or key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
            if key == "mlp.0.weight":
                state[key].zero_()
            for name in old.keys() & new.keys():
                if old[name].stop - old[name].start != new[name].stop - new[name].start:
                    raise ValueError(f"Observation field changed size: {name}")
                state[key][..., new[name]] = value[..., old[name]]
        elif state[key].shape != value.shape:
            raise ValueError(f"Incompatible checkpoint parameter: {key}")
        else:
            state[key] = value.clone()
    return state
