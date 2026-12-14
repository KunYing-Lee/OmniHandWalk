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


def test_hold_to_walk_transfer_preserves_actions_at_zero_command():
    from handstand_walk.checkpoint import transfer_state

    opts = ppo_config()
    args = {k: v for k, v in opts["actor"].items() if k != "class_name"}
    torch.manual_seed(0)

    def build(width):
        sample = TensorDict({"policy": torch.zeros(1, width)}, batch_size=[1])
        return MLPModel(sample, opts["obs_groups"], "actor", 22, **deepcopy(args)).eval()

    hold, walk = build(122), build(125)
    with torch.no_grad():
        for parameter in hold.parameters():
            parameter.normal_(0, 0.1)
        hold.obs_normalizer._mean.normal_()
        hold.obs_normalizer._std.uniform_(0.5, 2.0)
        hold.distribution.std_param.uniform_(0.2, 0.9)
    hold_contract = identity(HandstandConfig("hold"))["observation_contract"]
    walk_contract = identity(HandstandConfig("walk"))["observation_contract"]
    state = transfer_state(
        hold.state_dict(), walk.state_dict(), hold_contract["actor_fields"], walk_contract["actor_fields"]
    )
    walk.load_state_dict(state, strict=True)
    assert torch.equal(walk.distribution.std_param, hold.distribution.std_param)
    obs = torch.randn(300, 122)
    command = torch.zeros(300, 3)
    with torch.no_grad():
        expected = hold(TensorDict({"policy": obs}, batch_size=[300]))
        actual = walk(TensorDict({"policy": torch.cat((obs, command), -1)}, batch_size=[300]))
    assert (expected - actual).abs().max() <= 1e-5
    # Nonzero commands change nothing yet: the new input weights are zero.
    shifted = walk(TensorDict({"policy": torch.cat((obs, torch.ones(300, 3)), -1)}, batch_size=[300]))
    assert (expected - shifted).abs().max() <= 1e-5
