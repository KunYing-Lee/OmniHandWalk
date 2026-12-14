"""Generic tracking reward terms, adapted from mjlab.

See licenses/mjlab_Apache-2.0.txt.
"""

import torch

from .quat import quat_error, yaw_aligned_reference


def tracking_reward_terms(
    command,
    joint_pos,
    actions,
    previous_actions,
    soft_limits,
    *,
    self_found=None,
    foot_ids=None,
    yaw_free=False,
    root_pos_sigma=0.3,
    root_ori_sigma=0.4,
    body_pos_sigma=0.3,
    body_ori_sigma=0.4,
    body_lin_vel_sigma=1.0,
    body_ang_vel_sigma=3.14,
    foot_pos_sigma=0.1,
):
    """Compute generic mjlab tracking reward terms."""
    ref_ori = (
        yaw_aligned_reference(command.anchor_quat_w, command.robot_anchor_quat_w)
        if yaw_free
        else command.anchor_quat_w
    )
    position_error = (command.anchor_pos_w - command.robot_anchor_pos_w).square()
    body_error = (command.body_pos_relative_w - command.robot_body_pos_w).square().sum(-1)
    lin_vel_mse = (command.body_lin_vel_w - command.robot_body_lin_vel_w).square().sum(-1).mean(-1)
    ang_vel_mse = (command.body_ang_vel_w - command.robot_body_ang_vel_w).square().sum(-1).mean(-1)
    terms = {
        "motion_global_root_pos": 0.5 * torch.exp(-position_error.sum(-1) / root_pos_sigma**2),
        "motion_global_root_ori": 0.5
        * torch.exp(-quat_error(ref_ori, command.robot_anchor_quat_w).square() / root_ori_sigma**2),
        "motion_body_pos": torch.exp(-body_error.mean(-1) / body_pos_sigma**2),
        "motion_body_ori": torch.exp(
            -quat_error(command.body_quat_relative_w, command.robot_body_quat_w).square().mean(-1)
            / body_ori_sigma**2
        ),
        "motion_body_lin_vel": torch.exp(
            -lin_vel_mse if body_lin_vel_sigma == 1.0 else -lin_vel_mse / body_lin_vel_sigma**2
        ),
        "motion_body_ang_vel": torch.exp(-ang_vel_mse / body_ang_vel_sigma**2),
        "action_rate_l2": -0.1 * (actions - previous_actions).square().sum(-1),
        "joint_limit": -10
        * (
            (soft_limits[..., 0] - joint_pos).clamp_min(0) + (joint_pos - soft_limits[..., 1]).clamp_min(0)
        ).sum(-1),
    }
    if self_found is not None:
        terms["self_collisions"] = -10 * self_found
    if foot_ids is not None:
        terms["motion_foot_pos"] = 2 * torch.exp(-body_error[:, foot_ids].mean(-1) / foot_pos_sigma**2)
    return terms


def reward_terms(env):
    c, r = env.command, env.robot.data
    q = r.joint_pos.torch
    terms = tracking_reward_terms(
        c,
        q,
        env.actions,
        env.previous_actions,
        env.soft_limits,
        self_found=env.contact_state.self_found,
        foot_ids=env.command_foot_ids,
        yaw_free=env.experiment.walk,
    )
    if env.experiment.walk:
        position_error = (c.anchor_pos_w - c.robot_anchor_pos_w).square()
        velocity, yaw_rate = env.heading_velocity()
        terms["motion_global_root_pos"] = 0.5 * torch.exp(-position_error[:, 2] / 0.1**2)
        terms["motion_body_lin_vel"] = torch.zeros_like(terms["motion_body_lin_vel"])
        terms["track_planar_velocity"] = 2 * torch.exp(
            -(velocity - env.velocity_command[:, :2]).square().sum(-1) / 0.1**2
        )
        terms["track_yaw_rate"] = torch.exp(-(yaw_rate - env.velocity_command[:, 2]).square() / 0.25**2)
    terms["arm_torque_saturation"] = -(env.applied_torque[:, 2:10].abs() - 12).clamp_min(0).sum(-1) / 2
    terms.update(motor_reward_terms(env))
    if not env.experiment.walk:
        terms.update(entry_reward_terms(q, c.joint_pos, env.actions, env.previous_actions, c.time_steps))

    terms["joint_speed_over_cap"] = -0.2 * (r.joint_vel.torch.abs() - env.joint_speed_caps).clamp_min(0).sum(
        -1
    )
    if env.experiment.task == "hold":
        ramp = min(1.0, getattr(env, "iteration", 0) / RAMP_ITERATIONS)
        for name in RAMPED_TERMS:
            if name in terms:
                terms[name] = terms[name] * ramp
    return terms


RAMP_ITERATIONS = 2000
RAMPED_TERMS = (
    "joint_speed_over_cap",
    "motor_target_out_of_bounds",
    "entry_elbow_yaw_dev",
    "entry_action_rate",
    "shoulder_sustained_saturation",
)


def entry_reward_terms(q, q_ref, action, prev_action, frame):
    active = frame < 470
    return {
        "entry_elbow_yaw_dev": -1.5 * (q[:, (5, 9)] - q_ref[:, (5, 9)]).square().sum(-1) * active,
        "entry_action_rate": -0.2 * (action - prev_action).square().sum(-1) * active,
    }


def motor_reward_terms(env):
    shoulders = (2, 3, 6, 7)
    saturated = env.applied_torque[:, shoulders].abs() >= 0.97 * env.last_envelope[:, shoulders]
    elapsed = env.shoulder_time_at_limit
    elapsed.copy_(torch.where(saturated, elapsed + env.step_dt, (elapsed - 2 * env.step_dt).clamp_min(0.0)))
    # Charge the current policy command once, independent of the sampled transport delay.
    excess = (env.targets - env.actuator_adapter.runtime.clamp_target(env.targets)).abs()
    return {
        "shoulder_sustained_saturation": -(elapsed - 0.1).clamp_min(0.0).sum(-1),
        "motor_target_out_of_bounds": -2.0 * excess.sum(-1),
    }
