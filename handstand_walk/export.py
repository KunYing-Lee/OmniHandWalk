"""Export a handstand actor with the K1 ONNX interface and embedded reference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from handstand_walk.k1.robot import JOINT_NAMES

from .checkpoint import load_actor
from .env.config import HandstandConfig
from .env.motion import Motion
from .k1.robot import ACTION_SCALE, HOME_POSITION, KD, KP

REFERENCE_KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
OUTPUT_NAMES = ("actions", *REFERENCE_KEYS)


class MotionPolicy(nn.Module):
    def __init__(self, policy, motion):
        super().__init__()
        self.policy = policy.cpu().eval()
        for key in REFERENCE_KEYS:
            self.register_buffer(key, torch.as_tensor(motion[key], dtype=torch.float32).cpu())
        self.time_step_total = self.joint_pos.shape[0]

    def forward(self, obs, time_step):
        index = torch.clamp(time_step.long().squeeze(-1), max=self.time_step_total - 1)
        return (
            self.policy(obs),
            self.joint_pos[index],
            self.joint_vel[index],
            self.body_pos_w[index],
            self.body_quat_w[index],
            self.body_lin_vel_w[index],
            self.body_ang_vel_w[index],
        )


def export_policy(actor, motion, output, metadata):
    import onnx
    import onnxruntime as ort

    model = MotionPolicy(actor.as_onnx(verbose=False), motion).eval()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    obs = torch.zeros(1, model.policy.input_size)
    time_step = torch.zeros(1, 1)
    from torch.onnx.utils import export

    export(
        model,
        (obs, time_step),
        str(output),
        export_params=True,
        opset_version=18,
        input_names=["obs", "time_step"],
        output_names=list(OUTPUT_NAMES),
        dynamic_axes={},
    )
    graph = onnx.load(output)
    for key, value in metadata.items():
        prop = graph.metadata_props.add()
        prop.key = key
        prop.value = (
            value
            if isinstance(value, str)
            else ",".join(f"{item:.3f}" if isinstance(item, (int, float)) else str(item) for item in value)
        )
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    generator = torch.Generator().manual_seed(314)
    max_error = 0.0
    for index in (0, model.time_step_total // 2, model.time_step_total - 1, model.time_step_total + 5):
        obs = torch.randn(1, model.policy.input_size, generator=generator)
        time_step = torch.tensor([[index]], dtype=torch.float32)
        with torch.inference_mode():
            expected = model(obs, time_step)
        actual = session.run(None, {"obs": obs.numpy(), "time_step": time_step.numpy()})
        for reference, result in zip(expected, actual, strict=True):
            error = float(np.max(np.abs(reference.numpy() - result)))
            max_error = max(max_error, error)
            np.testing.assert_allclose(result, reference.numpy(), atol=1e-5, rtol=1e-5)
    return max_error


def export_checkpoint(checkpoint, output):
    task = checkpoint["experiment"]["task"]
    motion_path = HandstandConfig(task).motion_file
    actor = load_actor(checkpoint)
    reference = Motion.load(motion_path)
    motion = {key: getattr(reference, key) for key in REFERENCE_KEYS}
    if task == "walk":
        stationary = all(torch.equal(value, value[:1].expand_as(value)) for value in motion.values())
        if (
            reference.num_frames != 50
            or not stationary
            or any(motion[key].count_nonzero() for key in REFERENCE_KEYS if "vel" in key)
        ):
            raise ValueError("walk export requires the 50-frame static hold with zero velocities")
    elif reference.num_frames != 2499:
        raise ValueError("Chain export requires a 2499-frame travel reference")
    names = [name for name, _ in checkpoint["observation_contract"]["actor_fields"]]
    walk = checkpoint["observation_contract"]["actor"] == 125
    metadata = {
        "run_path": "local",
        "joint_names": list(JOINT_NAMES),
        "joint_stiffness": list(KP),
        "joint_damping": list(KD),
        "default_joint_pos": list(HOME_POSITION),
        "action_scale": list(ACTION_SCALE),
        "command_names": ["motion", "base_velocity"] if walk else ["motion"],
        "observation_names": names,
        "observation_terms_scale": [1.0] * len(names),
        "observation_terms_flatten_history_dim": [1.0] * len(names),
        "observation_terms_history_length": [0.0] * len(names),
        "observation_terms_clip": ["-inf;inf"] * len(names),
        "anchor_body_name": "Trunk",
        "body_names": list(reference.body_names),
    }
    metadata["task"] = "walk-motor" if walk else "entry-motor-robust"
    return export_policy(actor, motion, output, metadata)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    error = export_checkpoint(checkpoint, a.output)
    print(f"ONNX output comparison passed (atol=rtol=1e-5). Maximum absolute error {error:.8g}")


if __name__ == "__main__":
    main()
