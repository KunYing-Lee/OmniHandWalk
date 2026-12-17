"""Pure Torch laws shared by Isaac and native MuJoCo."""

import torch


def torque_bounds(velocity, peaks, vmax, vknee, scale, hardware_caps):
    """Symmetric Booster knee-speed envelope, then the independent wire ceiling."""
    limit = scale * peaks * ((vmax - velocity.abs()) / (vmax - vknee).clamp_min(1e-6)).clamp(0.0, 1.0)
    limit = torch.minimum(limit, hardware_caps)
    return -limit, limit


def pd_effort(target, position, velocity, kp, kd, bounds):
    return (kp * (target - position) - kd * velocity).clamp(min=bounds[0], max=bounds[1])
