from copy import deepcopy

import onnx
import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from handstand_walk.checkpoint import identity, load_actor
from handstand_walk.env.config import HandstandConfig
from handstand_walk.export import export_checkpoint
from handstand_walk.train import ppo_config


def test_reference_ppo_configuration():
    config = ppo_config()
    assert config["num_steps_per_env"] == 24 and config["save_interval"] == 500
    assert config["actor"]["hidden_dims"] == [512, 256, 128]
    assert config["actor"]["distribution_cfg"]["init_std"] == 1.0
    assert config["actor"]["obs_normalization"] and config["critic"]["obs_normalization"]
    assert config["algorithm"]["entropy_coef"] == 0.005
    assert config["algorithm"]["gamma"] == 0.99
    assert config["algorithm"]["class_name"].endswith(":MuonPPO")


@pytest.mark.parametrize("task,width", [("hold", 122), ("walk", 125)])
def test_policy_graph(tmp_path, task, width):
    cfg = HandstandConfig(task)
    opts = ppo_config()
    args = {k: v for k, v in opts["actor"].items() if k != "class_name"}
    sample = TensorDict({"policy": torch.zeros(1, width)}, batch_size=[1])
    actor = MLPModel(sample, opts["obs_groups"], "actor", 22, **deepcopy(args)).eval()
    actor.obs_normalizer._mean.copy_(torch.linspace(-1.0, 1.0, width))
    checkpoint = dict(
        **identity(cfg), experiment={"task": task}, ppo_config=opts, actor_state_dict=actor.state_dict()
    )
    path = tmp_path / "actor.onnx"
    export_checkpoint(checkpoint, path)
    model = onnx.load(path)

    def signature(values):
        return [
            (v.name, v.type.tensor_type.elem_type, tuple(d.dim_value for d in v.type.tensor_type.shape.dim))
            for v in values
        ]

    assert signature(model.graph.input) == [("obs", 1, (1, width)), ("time_step", 1, (1, 1))]
    assert signature(model.graph.output) == [
        (name, 1, (1, 22)) for name in ("actions", "joint_pos", "joint_vel")
    ] + [
        (name, 1, (1, 25, 4 if name == "body_quat_w" else 3))
        for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    ]
    metadata = {p.key: p.value for p in model.metadata_props}
    assert metadata.keys() == set(
        "run_path joint_names joint_stiffness joint_damping default_joint_pos action_scale command_names observation_names observation_terms_scale observation_terms_flatten_history_dim observation_terms_history_length observation_terms_clip anchor_body_name body_names task".split()
    )
    assert metadata["observation_names"].split(",") == [
        name for name, _ in identity(cfg)["observation_contract"]["actor_fields"]
    ]
    checkpoint["motion_sha256"] = "invalid"
    with pytest.raises(ValueError, match="motion_sha256"):
        load_actor(checkpoint)
