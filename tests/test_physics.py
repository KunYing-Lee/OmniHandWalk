from types import SimpleNamespace

import numpy as np
import torch

from handstand_walk.actuation.runtime import ActuatorRuntime
from handstand_walk.actuation.stops import PITCH, PITCH_STOP, physical_ranges
from handstand_walk.env.command import MotionCommand
from handstand_walk.env.config import HandstandConfig
from handstand_walk.env.motion import BODY_NAMES, Motion
from handstand_walk.env.stand_starts import StandStartSampler
from handstand_walk.k1.robot import JOINT_NAMES, TORQUE_LIMIT


def test_references_and_standing_distribution():
    entry = Motion.load(HandstandConfig("hold").motion_file)
    static = Motion.load(HandstandConfig("walk").motion_file)
    assert (entry.num_frames, static.num_frames) == (2499, 50)
    pose = ("joint_pos", "body_pos_w", "body_quat_w")
    for name in pose:
        assert torch.equal(getattr(static, name), getattr(entry, name)[1059].expand_as(getattr(static, name)))
    for name in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        assert not getattr(static, name).count_nonzero()
    sampler = StandStartSampler({k: getattr(entry, k)[0].numpy() for k in pose})
    states = sampler.sample(128, np.random.default_rng(7))
    assert np.max(np.abs(states["joint_pos"] - entry.joint_pos[0].numpy())) <= 0.03
    assert np.max(np.abs(states["joint_vel"])) <= 0.2
    assert np.max(np.abs(states["root_lin_vel"])) <= 0.05
    assert np.max(np.abs(states["root_ang_vel"])) <= 0.1
    np.testing.assert_allclose(np.linalg.norm(states["root_quat"], axis=1), 1.0)
    ranges = physical_ranges([sampler.model.joint(name).range for name in JOINT_NAMES])
    assert (ranges[list(PITCH), 0] == PITCH_STOP[0]).all()


def test_adaptive_reference_and_fixed_walk_clock():
    n = 4096
    for name in ("hold", "walk"):
        cfg = HandstandConfig(name, num_envs=n, device="cpu")
        env = SimpleNamespace(
            experiment=cfg,
            robot=SimpleNamespace(body_names=BODY_NAMES),
            num_envs=n,
            device="cpu",
            step_dt=0.02,
        )
        cmd = MotionCommand(env, Motion.load(cfg.motion_file))
        cmd.bin_failed_count[-1] = 5
        cmd.sample(
            torch.arange(n), torch.zeros(n, dtype=torch.bool), generator=torch.Generator().manual_seed(14)
        )
        if cfg.walk:
            assert not cmd.time_steps.any()
        else:
            assert (cmd.time_steps >= 2449).float().mean() > 0.95
            assert cmd.time_steps.max() < 2498


def test_delay_backfill_and_partial_reset():
    runtime = ActuatorRuntime(2, "cpu")
    target = torch.zeros(2, 22)
    ids = torch.arange(2)
    runtime.reset(ids, target)
    assert runtime.action_delay.max_lag == 6 and runtime.proprio_delay.max_lag == 1
    runtime.action_delay.lag.fill_(2)
    for value in (0.1, 0.2):
        assert torch.equal(runtime.delay_target(target + value), target)
    runtime.reset(ids[:1], target[:1] + 0.4)
    runtime.action_delay.lag.fill_(2)
    delivered = runtime.delay_target(target + 0.3)
    torch.testing.assert_close(delivered[:, 0], torch.tensor([0.4, 0.1]))
    runtime.proprio_delay.lag.fill_(1)
    runtime.capture_proprio(torch.ones(2, 51), tick=6)
    runtime.capture_proprio(torch.zeros(2, 51), tick=7)
    assert runtime.delayed_proprio().eq(1).all()


def test_motor_limits_and_randomization():
    runtime = ActuatorRuntime(512, "cpu", generator=torch.Generator().manual_seed(42))
    q = torch.zeros_like(runtime.scale)
    runtime.reset(runtime.ids, q)
    runtime.sample_ankle_gains(runtime.ids)
    caps = runtime.scale * torch.tensor(TORQUE_LIMIT)
    assert caps[:, 2:10].amin() >= 10 and caps[:, 2:10].amax() <= 14
    for gains, base in zip(runtime.ankle_gains, (50, 2), strict=True):
        assert (gains >= 0.8 * base).all() and (gains <= 1.2 * base).all()
    (lo, hi), effort = runtime.command(q + 1, q, q)
    assert (effort >= lo).all() and (effort <= hi).all()
    torch.testing.assert_close(hi[:, :14], caps[:, :14])
    assert runtime.motor_effort.abs().max() <= 30
    assert runtime.command(q + 1, q, runtime.vmax.expand_as(q))[0][1][:, :14].eq(0).all()
