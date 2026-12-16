"""Numerical contracts independent of Isaac Lab/CUDA."""

from types import SimpleNamespace

import numpy as np
import torch

from handstand_walk.env.command import sample_velocity
from handstand_walk.env.config import ACTOR_FIELDS, CRITIC_FIELDS, HandstandConfig
from handstand_walk.env.entry import ANKLES, EntryImpulses, sample_ankle_offsets
from handstand_walk.env.observations import assemble_actor, assemble_critic
from handstand_walk.env.quat import (
    orientation_6d,
    quat_apply,
    quat_error,
    quat_from_euler,
    quat_inv,
    quat_matrix,
    quat_mul,
    yaw_aligned_reference,
    yaw_quat,
)
from handstand_walk.env.terminations import termination_terms


def test_observation_order_and_sizes():
    terms = {name: torch.full((2, width), float(i)) for i, (name, width) in enumerate(CRITIC_FIELDS)}
    expected = torch.cat([terms[name] for name, _ in ACTOR_FIELDS], -1)
    torch.testing.assert_close(assemble_actor(terms), expected)
    assert expected.shape == (2, 122)
    assert assemble_critic(terms).shape == (2, 355)
    velocity = torch.tensor([[0.1, 0.2, 0.3]]).expand(2, -1)
    assert assemble_actor(terms, velocity).shape == (2, 125)
    torch.testing.assert_close(assemble_critic(terms, velocity)[:, -3:], velocity)
    torch.testing.assert_close(assemble_critic(terms, velocity)[:, 44:50], terms["motion_anchor_ori_b"])


def test_obs_noise_matches_configured_ranges():
    terms = {name: torch.zeros(1024, width) for name, width in ACTOR_FIELDS}
    noisy = assemble_actor(terms, noise=True)
    assert torch.count_nonzero(noisy[:, :44]) == 0
    assert torch.count_nonzero(noisy[:, 97:119]) == 0
    limits = torch.tensor(
        [0.0] * 44 + [0.05] * 6 + [0.2] * 3 + [0.01] * 22 + [0.5] * 22 + [0.0] * 22 + [0.05] * 3
    )
    assert torch.all(noisy.abs() <= limits)


def test_rotation6d_is_first_two_columns_row_major():
    q = quat_from_euler(torch.tensor([[0.4, -1.1, 2.2]], dtype=torch.float64))
    np.testing.assert_allclose(quat_matrix(q)[0].numpy() @ quat_matrix(q)[0].numpy().T, np.eye(3), atol=3e-7)
    torch.testing.assert_close(orientation_6d(q), quat_matrix(q)[:, :, :2].reshape(1, 6))
    v = q.new_tensor([[0.2, -0.6, 1.0]])
    torch.testing.assert_close(quat_apply(quat_inv(q), quat_apply(q, v)), v)
    torch.testing.assert_close(quat_error(q, -q), q.new_zeros(1), atol=1e-6, rtol=0)


def test_inverted_relative_yaw_and_yaw_free_use_distinct_reference_formulas():
    ref = quat_from_euler(torch.tensor([[0.3, 2.8, 0.7]]))
    robot = quat_from_euler(torch.tensor([[-0.2, 2.6, 1.1]]))
    relative_alignment = yaw_quat(quat_mul(robot, quat_inv(ref)))
    heading_alignment = quat_mul(yaw_quat(robot), quat_inv(yaw_quat(ref)))
    assert not torch.allclose(relative_alignment, heading_alignment, atol=0.01)
    torch.testing.assert_close(yaw_aligned_reference(ref, robot), quat_mul(heading_alignment, ref))


def test_terminations_are_z_only_and_found_not_force():
    env = SimpleNamespace(experiment=HandstandConfig(task="walk"), command_ee_ids=[0], illegal_body_ids=[0])
    env.command = SimpleNamespace(
        anchor_pos_w=torch.tensor([[100.0, 100.0, 1.0]]),
        robot_anchor_pos_w=torch.tensor([[0.0, 0.0, 1.0]]),
        anchor_quat_w=quat_from_euler(torch.tensor([[0.0, 0.0, 0.0]])),
        robot_anchor_quat_w=quat_from_euler(torch.tensor([[0.0, 0.0, 2.0]])),
        body_pos_relative_w=torch.tensor([[[100.0, 100.0, 0.2]]]),
        robot_body_pos_w=torch.tensor([[[0.0, 0.0, 0.2]]]),
    )
    env.contact_state = SimpleNamespace(found=torch.zeros(1, 1))
    result = termination_terms(env)
    assert not any(bool(x) for x in result.values())
    env.contact_state.found[0, 0] = 1
    assert termination_terms(env)["illegal_ground_contact"].item()
    env.command.robot_anchor_pos_w[:, 2] = 0.7
    assert termination_terms(env)["anchor_pos"].item()
    env.experiment = HandstandConfig(task="hold")
    assert not termination_terms(env)["anchor_pos"].item()


def test_ankle_offsets_resample_selected_rows():
    torch.manual_seed(72)
    bias = torch.full((512, 22), 0.012)
    sample_ankle_offsets(bias, torch.arange(512), 0.1)
    ankles = bias[:, ANKLES]
    assert (
        (ankles.abs() <= 0.1).all()
        and (ankles.min(0).values < -0.09).all()
        and (ankles.max(0).values > 0.09).all()
    )
    assert torch.corrcoef(ankles.T).triu(1).abs().max() < 0.2
    old = bias.clone()
    sample_ankle_offsets(bias, torch.tensor([1]), 0.1)
    assert torch.equal(bias[2:], old[2:]) and not torch.equal(bias[1, ANKLES], old[1, ANKLES])
    assert (bias[:, [i for i in range(22) if i not in ANKLES]] == 0.012).all()


def test_impulses_use_motion_clock_and_consume_only_due_rows():
    torch.manual_seed(119)
    schedule = EntryImpulses(1024, "cpu")
    ids = torch.arange(1024)
    schedule.reset(ids, torch.zeros_like(ids))
    first, second = schedule.frames.clone().T
    assert 0.75 < (first >= 0).float().mean() < 0.85
    assert 0.23 < (second[first >= 0] >= 0).float().mean() < 0.37
    assert ((second == -1) | ((second > first) & (second <= 200))).all()
    for f in range(79, 202):
        clocks = torch.full_like(ids, f)
        clocks[::2] += 300  # later-starting rows never traverse the entry window
        fired, delta = schedule.take(clocks)
        expected = ids[((first == clocks) | (second == clocks)) & (ids % 2 == 1)]
        assert torch.equal(fired, expected)
        assert schedule.take(clocks)[0].numel() == 0
        primary = first[fired] == f
        for impulses, scale in ((delta[primary], 1.0), (delta[~primary], 0.5)):
            assert (impulses[:, 2] == 0.0).all()
            assert ((impulses[:, 0].abs() >= 0.2 * scale) & (impulses[:, 0].abs() <= 0.8 * scale)).all()
            assert ((impulses[:, 1].abs() >= 0.3 * scale) & (impulses[:, 1].abs() <= 1.2 * scale)).all()
    assert torch.equal(schedule.frames[::2, 0], first[::2])
    schedule.reset(ids, torch.full_like(ids, 190))
    assert ((schedule.frames == -1) | ((schedule.frames >= 190) & (schedule.frames <= 200))).all()


def test_velocity_resampling():
    torch.manual_seed(15)
    cmd, timer = sample_velocity(torch.arange(60000), torch.zeros(22))
    shares = [0.3, 0.4, 0.2, 0.1]
    assert (cmd.abs() <= torch.tensor([0.2, 0.2, 0.3])).all()
    axes = cmd.count_nonzero(-1)
    short, long = (timer >= 3) & (timer <= 6), (timer >= 8) & (timer <= 15)
    assert (short | long).all() and (axes[long] == 0).all()
    actual = [(short & (axes == n)).float().mean() for n in (0, 1, 3)] + [long.float().mean()]
    np.testing.assert_allclose(actual, shares, atol=0.008)
    np.testing.assert_allclose((cmd[axes == 1] != 0).float().mean(0), 1 / 3, atol=0.014)


def test_reward_weights_and_entry_ramp():
    from handstand_walk.actuation.runtime import ActuatorRuntime
    from handstand_walk.env.rewards import reward_terms

    root = torch.zeros(2, 3)
    q = torch.zeros(2, 22)
    identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(2, -1)
    command = SimpleNamespace(
        anchor_pos_w=root,
        robot_anchor_pos_w=root,
        anchor_quat_w=identity,
        robot_anchor_quat_w=identity,
        body_pos_relative_w=root[:, None],
        robot_body_pos_w=root[:, None],
        body_quat_relative_w=identity[:, None],
        robot_body_quat_w=identity[:, None],
        body_lin_vel_w=root[:, None],
        robot_body_lin_vel_w=root[:, None],
        body_ang_vel_w=root[:, None],
        robot_body_ang_vel_w=root[:, None],
        joint_pos=q,
        time_steps=torch.tensor([469, 470]),
    )
    data = SimpleNamespace(
        joint_pos=SimpleNamespace(torch=q.clone()), joint_vel=SimpleNamespace(torch=q.clone())
    )
    data.joint_pos.torch[:, 5] = 0.5
    data.joint_vel.torch[:, 0] = 8
    env = SimpleNamespace(
        command=command,
        robot=SimpleNamespace(data=data),
        actions=q.clone(),
        previous_actions=q,
        soft_limits=torch.stack((q - 1, q + 1), -1),
        contact_state=SimpleNamespace(self_found=torch.tensor([1.0, 0.0])),
        command_foot_ids=[0],
        applied_torque=q.clone(),
        last_envelope=q + 14,
        shoulder_time_at_limit=torch.zeros(2, 4),
        step_dt=0.02,
        targets=q,
        actuator_adapter=SimpleNamespace(runtime=ActuatorRuntime(2, "cpu")),
        joint_speed_caps=q + 7.85,
        experiment=HandstandConfig("hold"),
        iteration=1000,
    )
    env.actions[:, 0] = 1
    env.applied_torque[:, 2] = 13
    terms = reward_terms(env)
    assert len(terms) == 16
    for key, value in dict(
        motion_global_root_ori=0.5,
        motion_global_root_pos=0.5,
        motion_foot_pos=2.0,
        arm_torque_saturation=-0.5,
        joint_speed_over_cap=-0.015,
        action_rate_l2=-0.1,
    ).items():
        torch.testing.assert_close(terms[key], torch.full((2,), value))
    torch.testing.assert_close(terms["self_collisions"], torch.tensor([-10.0, 0.0]))
    torch.testing.assert_close(terms["entry_elbow_yaw_dev"], torch.tensor([-0.1875, 0.0]))
    torch.testing.assert_close(terms["entry_action_rate"], torch.tensor([-0.1, 0.0]))
    env.iteration = 0
    assert not reward_terms(env)["entry_action_rate"].any()
    env.iteration = 2000
    assert reward_terms(env)["entry_action_rate"][0].item() == torch.tensor(-0.2).item()
    env.experiment = HandstandConfig("walk")
    env.velocity_command = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.25]])
    env.heading_velocity = lambda: (root[:, :2], root[:, 2])
    terms = reward_terms(env)
    assert len(terms) == 16 and not terms["motion_body_lin_vel"].any()
    torch.testing.assert_close(terms["track_planar_velocity"], 2 * torch.tensor([0.0, -1.0]).exp())
    torch.testing.assert_close(terms["track_yaw_rate"], torch.tensor([0.0, -1.0]).exp())


def test_reference_end_without_standing_is_charged_to_come_down_bin():
    import torch
    from types import SimpleNamespace

    from handstand_walk.env.command import COME_DOWN_FRAME, MotionCommand

    command = object.__new__(MotionCommand)
    command.motion = SimpleNamespace(num_frames=2499)
    command.bin_count = 51
    command.end_bin_failed = torch.zeros(51)
    command.reference_wraps = command.reference_wraps_standing = 0
    standing = torch.tensor([True, False, True, False, False])
    command.record_reference_end(torch.tensor([0, 1, 2]), standing)  # one crouched, two standing
    bin_index = COME_DOWN_FRAME * 51 // 2499
    assert command.end_bin_failed[bin_index] == 1
    assert command.end_bin_failed.sum() == 1
    command.record_reference_end(torch.tensor([0, 2]), standing)  # all standing: success adds nothing
    assert command.end_bin_failed.sum() == 1
    command.record_reference_end(torch.tensor([3, 4]), standing)
    assert command.end_bin_failed[bin_index] == 3
    # Sampling probabilities follow the same formula as MotionCommand.sample.
    probabilities = command.end_bin_failed + 0.1 / 51
    assert probabilities.argmax() == bin_index


def test_solver_overflow_print_is_off_by_default():
    from handstand_walk.env.config import Solver

    assert Solver().warn_overflow is False


def test_come_down_start_share_and_frame_range():
    import pytest
    import torch

    from handstand_walk.env.command import COME_DOWN_START_FRAME, draw_come_down_starts
    from handstand_walk.env.config import HandstandConfig

    generator = torch.Generator().manual_seed(0)
    chosen, frames = draw_come_down_starts(200_000, 0.05, 2499, "cpu", generator)
    assert chosen.float().mean().item() == pytest.approx(0.05, abs=0.003)
    assert frames.min().item() >= COME_DOWN_START_FRAME == 2200
    assert frames.max().item() == 2498
    assert frames.float().mean().item() == pytest.approx((2200 + 2498) / 2, abs=3)
    assert not draw_come_down_starts(1000, 0.0, 2499, "cpu", generator)[0].any()
    assert HandstandConfig("hold").come_down_start_share == 0.0
    with pytest.raises(ValueError):
        HandstandConfig("walk", come_down_start_share=0.05)


def test_evaluation_start_frame():
    import pytest
    import torch
    from types import SimpleNamespace

    from handstand_walk.env.command import MotionCommand
    from handstand_walk.env.config import HandstandConfig

    cfg = HandstandConfig("hold", evaluation=True, eval_start_frame=2200)
    command = object.__new__(MotionCommand)
    command.env = SimpleNamespace(experiment=cfg)
    command.reference_rotation = None
    command.time_steps = torch.zeros(4, dtype=torch.long)
    command.sample(torch.tensor([1, 3]), torch.zeros(2, dtype=torch.bool))
    assert command.time_steps.tolist() == [0, 2200, 0, 2200]
    assert HandstandConfig("hold", evaluation=True).eval_start_frame == 0
    for bad in (dict(task="hold", eval_start_frame=5), dict(task="walk", evaluation=True, eval_start_frame=5)):
        with pytest.raises(ValueError):
            HandstandConfig(**bad)


def test_start_frame_weight_scales_bins_by_center():
    import torch

    from handstand_walk.env.command import bin_weights
    from handstand_walk.env.config import HandstandConfig

    weights = bin_weights(50, 2499, (280, 380, 4.0), "cpu")
    centers = (torch.arange(50) + 0.5) / 50 * 2498
    assert torch.equal(weights != 1, (centers >= 280) & (centers <= 380))
    assert weights.max().item() == 4.0 and weights.sum().item() == 50 + 3 * (weights != 1).sum().item()
    assert torch.equal(bin_weights(50, 2499, (), "cpu"), torch.ones(50))
    assert HandstandConfig("hold", start_frame_weight=(280, 380, 4.0)).start_frame_weight == (280, 380, 4.0)
