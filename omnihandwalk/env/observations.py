"""Composable tracking observation terms and field assembly, adapted from mjlab.

See licenses/mjlab_Apache-2.0.txt.
"""

import torch

from .config import ACTOR_FIELDS, CRITIC_FIELDS
from .quat import orientation_6d, quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_aligned_reference

DEFAULT_OBS_NOISE_AMPLITUDES = {
    "motion_anchor_ori_b": 0.05,
    "base_ang_vel": 0.2,
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "projected_gravity": 0.05,
}


def tracking_observation_terms(command, robot_data, home, actions, *, yaw_free=False):
    """Compute generic tracking observation terms from command and robot kinematics."""
    q = command.robot_anchor_quat_w
    ref = yaw_aligned_reference(command.anchor_quat_w, q) if yaw_free else command.anchor_quat_w
    gravity = quat_apply_inverse(q, home.new_tensor((0.0, 0.0, -1.0)))
    return {
        "command": command.command,
        "motion_anchor_pos_b": quat_apply_inverse(q, command.anchor_pos_w - command.robot_anchor_pos_w),
        "motion_anchor_ori_b": orientation_6d(quat_mul(quat_inv(q), ref)),
        "body_pos": quat_apply_inverse(
            q[:, None], command.robot_body_pos_w - command.robot_anchor_pos_w[:, None]
        ).flatten(1),
        "body_ori": orientation_6d(quat_mul(quat_inv(q[:, None]), command.robot_body_quat_w)).flatten(1),
        "base_lin_vel": quat_apply_inverse(q, robot_data.root_link_lin_vel_w.torch),
        "base_ang_vel": quat_apply_inverse(q, robot_data.root_link_ang_vel_w.torch),
        "joint_pos": robot_data.joint_pos.torch - home,
        "joint_vel": robot_data.joint_vel.torch,
        "actions": actions,
        "projected_gravity": gravity,
    }


def _assemble_actor(terms, fields, extra=None, noise=False, noise_amplitudes=DEFAULT_OBS_NOISE_AMPLITUDES):
    values = [
        terms[name] + (2 * torch.rand_like(terms[name]) - 1) * noise_amplitudes[name]
        if noise and name in noise_amplitudes
        else terms[name]
        for name, _ in fields
    ]
    if extra is not None:
        values.append(extra)
    return torch.cat(values, -1)


def _assemble_critic(terms, fields, extra=None, exclude=()):
    values = [terms[name] for name, _ in fields if name not in exclude]
    if extra is not None:
        values.append(extra)
    return torch.cat(values, -1)


def assemble_actor(terms, velocity_command=None, noise=False):
    return _assemble_actor(terms, ACTOR_FIELDS, extra=velocity_command, noise=noise)


def assemble_critic(terms, velocity_command=None):
    exclude = ("motion_anchor_pos_b",) if velocity_command is not None else ()
    return _assemble_critic(terms, CRITIC_FIELDS, extra=velocity_command, exclude=exclude)


def observations(env):
    c, r = env.command, env.robot.data
    terms = tracking_observation_terms(c, r, env.home, env.actions, yaw_free=env.experiment.walk)
    foot_q = r.body_link_quat_w.torch[:, env.foot_ids]
    site_q = quat_mul(foot_q, env.sole_rotations)
    site_pos = r.body_link_pos_w.torch[:, env.foot_ids] + quat_apply(foot_q, env.sole_offsets)
    points = site_pos[:, :, None] + quat_apply(site_q[:, :, None], env.sole_grid)
    terms["foot_height"] = (
        (points[..., 2] - env.scene.env_origins[:, None, None, 2]).clamp(0, 1).min(-1).values
    )
    velocity = env.velocity_command if env.experiment.walk else None
    critic = assemble_critic(terms, velocity)
    env._capture_actuator_proprio()
    delayed = env.actuator_adapter.runtime.delayed_proprio()
    actor_q = delayed[:, :4]
    actor_ref = yaw_aligned_reference(c.anchor_quat_w, actor_q) if env.experiment.walk else c.anchor_quat_w
    terms.update(
        motion_anchor_ori_b=orientation_6d(quat_mul(quat_inv(actor_q), actor_ref)),
        base_ang_vel=delayed[:, 4:7],
        joint_pos=delayed[:, 7:29] - env.home,
        joint_vel=delayed[:, 29:51],
        projected_gravity=quat_apply_inverse(actor_q, env.home.new_tensor((0.0, 0.0, -1.0))),
    )
    terms["joint_pos"] = terms["joint_pos"] + env.encoder_bias
    return {"policy": assemble_actor(terms, velocity, True), "critic": critic}
