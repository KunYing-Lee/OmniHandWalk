"""Direct joint travel and randomized shoulder pitch stops."""

import numpy as np
import torch

from handstand_walk.k1.robot import JOINT_NAMES, JOINTS, MOTOR_TRAVEL

DIRECT = tuple(i for i, travel in enumerate(MOTOR_TRAVEL) if travel is not None)
PITCH = tuple(JOINT_NAMES.index(side + "_Shoulder_Pitch") for side in ("Left", "Right"))
PITCH_STOP = JOINTS[PITCH[0]].measured_stops


def physical_ranges(mjcf):
    """(22,2) compiled MJCF ranges -> (22,2) hard stops: MJCF ∩ travel, shoulder-pitch lower = PITCH_STOP[0].

    Never widens the compiled range except for the shoulder-pitch lower bound, which must already be at or
    below PITCH_STOP[0] in the MJCF (checked).
    """
    mjcf = np.asarray(mjcf, dtype=np.float64)
    ranges = mjcf.copy()
    for i in DIRECT:
        ranges[i] = max(mjcf[i, 0], MOTOR_TRAVEL[i][0]), min(mjcf[i, 1], MOTOR_TRAVEL[i][1])
    if np.any(mjcf[list(PITCH), 0] > PITCH_STOP[0]):
        raise ValueError("Measured shoulder stops would widen the compiled joint range")
    ranges[list(PITCH), 0] = PITCH_STOP[0]
    return ranges


def write_real_stops(robot, template, ids, *, generator=None):
    """Write per-env hard stops for env `ids` and return the articulation's full soft limits tensor.

    robot: Isaac Lab articulation whose joint order is JOINT_NAMES. template: (22,2) tensor from physical_ranges
    on robot.device. The shoulder-pitch lower bound is drawn U(PITCH_STOP) independently per env and side.
    The new range reaches MJWarp's solver model on the next physics step. Soft limits follow the articulation's
    `soft_joint_pos_limit_factor` (handstand uses 0.9).
    """
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise RuntimeError("write_real_stops expects the policy joint order")
    hard = template.expand(len(ids), -1, -1).clone()
    hard[:, PITCH, 0] = hard.new_empty((len(ids), len(PITCH))).uniform_(*PITCH_STOP, generator=generator)
    robot.write_joint_position_limit_to_sim_index(
        limits=hard[:, DIRECT].contiguous(),
        joint_ids=torch.tensor(DIRECT, device=template.device, dtype=torch.int32),
        env_ids=ids.to(device=template.device, dtype=torch.int32),
        warn_limit_violation=False,
    )
    return robot.data.soft_joint_pos_limits.torch
