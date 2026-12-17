"""Pure Torch frame math (xyzw), adapted from mjlab.

See licenses/mjlab_Apache-2.0.txt.
"""

import torch


def quat_inv(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_mul(a, b):
    av, bv = torch.broadcast_tensors(a[..., :3], b[..., :3])
    return torch.cat(
        (
            a[..., 3:] * bv + b[..., 3:] * av + torch.cross(av, bv, dim=-1),
            a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )


def quat_apply(q, v):
    xyz, v = torch.broadcast_tensors(q[..., :3], v)
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(xyz, t, dim=-1)


def quat_apply_inverse(q, v):
    return quat_apply(quat_inv(q), v)


def quat_matrix(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def orientation_6d(q):
    return quat_matrix(q)[..., :2].flatten(-2)


def yaw_quat(q):
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return torch.stack(
        (torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)), -1
    )


def quat_from_euler(euler):
    roll, pitch, yaw = (euler / 2).unbind(-1)
    cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
    return torch.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        -1,
    )


def quat_error(a, b):
    delta = quat_mul(a, quat_inv(b))
    return 2 * torch.atan2(torch.linalg.vector_norm(delta[..., :3], dim=-1), delta[..., 3].abs())


def yaw_aligned_reference(reference, robot):
    return quat_mul(quat_mul(yaw_quat(robot), quat_inv(yaw_quat(reference))), reference)
