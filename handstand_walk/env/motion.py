"""Validated, device-resident tracking references in K1 MJCF body order.

Adapted from mjlab, see licenses/mjlab_Apache-2.0.txt.
"""

from dataclasses import dataclass

import numpy as np
import torch

from handstand_walk.k1.robot import JOINT_NAMES

BODY_NAMES = (
    "Trunk",
    "Head_1",
    "Head_2",
    "Left_Arm_1",
    "Left_Arm_2",
    "Left_Arm_3",
    "left_hand_link",
    "left_hand_end_ball",
    "Right_Arm_1",
    "Right_Arm_2",
    "Right_Arm_3",
    "right_hand_link",
    "right_hand_end_ball",
    "Left_Hip_Pitch_link",
    "Left_Hip_Roll_link",
    "Left_Hip_Yaw_link",
    "Left_Shank",
    "Left_Ankle_Cross",
    "left_foot_link",
    "Right_Hip_Pitch_link",
    "Right_Hip_Roll_link",
    "Right_Hip_Yaw_link",
    "Right_Shank",
    "Right_Ankle_Cross",
    "right_foot_link",
)


@dataclass
class Motion:
    fps: float
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    body_pos_w: torch.Tensor
    body_quat_w: torch.Tensor
    body_lin_vel_w: torch.Tensor
    body_ang_vel_w: torch.Tensor

    @property
    def num_frames(self):
        return self.joint_pos.shape[0]

    @classmethod
    def load(cls, path, device="cpu"):
        with np.load(path, allow_pickle=False) as source:
            fps = float(source["fps"][0])
            names = tuple(source["body_names"].tolist())
            joints = tuple(source["joint_names"].tolist())
            frames = len(source["joint_pos"])
            if (
                fps != 50
                or frames < 2
                or len(joints) != 22
                or len(set(names)) != len(names)
                or names[0] != "Trunk"
            ):
                raise ValueError("Expected a 50 Hz K1 reference with unique K1 body names and Trunk first")
            if joints != JOINT_NAMES or names != BODY_NAMES:
                raise ValueError("Motion joint/body order must match the K1 MJCF")
            fields = {}
            for name, shape in (
                ("joint_pos", (frames, 22)),
                ("joint_vel", (frames, 22)),
                ("body_pos_w", (frames, len(names), 3)),
                ("body_quat_w", (frames, len(names), 4)),
                ("body_lin_vel_w", (frames, len(names), 3)),
                ("body_ang_vel_w", (frames, len(names), 3)),
            ):
                value = source[name]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid motion field {name}: expected finite {shape}")
                fields[name] = torch.as_tensor(value.astype(np.float32), device=device)
            if not torch.allclose(
                fields["body_quat_w"].norm(dim=-1), torch.ones((frames, len(names)), device=device), atol=1e-5
            ):
                raise ValueError("Motion quaternions must be normalized wxyz")
        return cls(fps, names, joints, **fields)
