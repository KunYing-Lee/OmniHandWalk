"""Episode-local delay queues and motor limits at 200 Hz."""

import torch

from handstand_walk.k1.robot import (
    GEOMETRY,
    JOINT_NAMES,
    JOINTS,
    KD,
    KP,
    MOTOR_BOUNDS,
    TORQUE_LIMIT,
    VELOCITY_LIMIT,
    target_bounds,
)

from .latency import SampleDelay, delay_ticks
from .law import pd_effort, torque_bounds
from .parallel_ankle import ParallelAnkle


class ActuatorRuntime:
    def __init__(self, num_envs, device, dt=0.005, *, generator=None):
        self.generator = generator
        dtype = torch.float32
        self.kp = torch.tensor(KP, device=device)
        self.kd = torch.tensor(KD, device=device)
        self.peaks = torch.tensor(TORQUE_LIMIT, device=device)
        self.vmax = torch.tensor(VELOCITY_LIMIT, device=device)
        self.vknee = torch.tensor([j.knee_speed for j in JOINTS], device=device)
        self.hardware_caps = torch.tensor(
            [GEOMETRY.wire_cap if "Ankle_" in n else float("inf") for n in JOINT_NAMES], device=device
        )
        self.scale = torch.ones(num_envs, 22, device=device)
        self.deploy_lo, self.deploy_hi = self.scale.new_tensor([target_bounds(i) for i in range(22)]).unbind(
            -1
        )
        self.target_lo, self.target_hi = self.scale.new_tensor(
            [pair or (-float("inf"), float("inf")) for pair in MOTOR_BOUNDS]
        ).unbind(-1)
        self.scale_lo, self.scale_hi = self.scale.new_tensor(
            [(0.7, 1.0)] * 2 + [(10 / 14, 1.0)] * 8 + [(0.7, 1.0)] * 12
        ).unbind(-1)
        self.ankle_gains = None
        self.ids = torch.arange(num_envs, device=device)
        self.action_delay = SampleDelay(num_envs, 22, delay_ticks((0, 30), dt), device, generator=generator)
        self.proprio_delay = SampleDelay(num_envs, 51, delay_ticks((0, 5), dt), device, generator=generator)
        self.ankle_ids = torch.tensor([[14, 15], [20, 21]], device=device)
        self.feet = torch.tensor([0, 1], device=device)
        self.parallel_ankle = ParallelAnkle(device, dtype)

    def reset(self, ids, target, proprio=None):
        draw = torch.rand(
            (len(ids), len(JOINT_NAMES)),
            device=self.scale.device,
            dtype=self.scale.dtype,
            generator=self.generator,
        )
        self.scale[ids] = torch.lerp(self.scale_lo, self.scale_hi, draw)
        self.action_delay.reset(ids, target)
        self.proprio_delay.reset(ids, proprio)

    def sample_ankle_gains(self, ids, *, generator=None):
        # Actual serial-coordinate PD gains, independent of A/B motor derating.
        base = torch.stack((self.kp[self.ankle_ids], self.kd[self.ankle_ids]))
        if self.ankle_gains is None:
            self.ankle_gains = base[:, None].expand(-1, len(self.ids), -1, -1).clone()
        scale = self.scale.new_empty((2, len(ids), 2, 2)).uniform_(
            0.8, 1.2, generator=self.generator if generator is None else generator
        )
        self.ankle_gains[:, ids] = base[:, None] * scale

    def clamp_target(self, target):
        """Motor travel guard alone, also used by the direct-joint reward."""
        return target.clamp(self.target_lo, self.target_hi)

    def clamp_deploy_target(self, target):
        return target.clamp(self.deploy_lo, self.deploy_hi)

    def delay_target(self, target):
        delayed = self.action_delay.capture(target)
        self.last_target = self.clamp_deploy_target(delayed)
        return self.last_target.clone()

    def capture_proprio(self, sample, *, tick=None):
        self.proprio_delay.capture(sample, read=False, tick=tick)

    def delayed_proprio(self):
        return self.proprio_delay.read()

    def command(self, target, position, velocity):
        lower, upper = torque_bounds(
            velocity, self.peaks, self.vmax, self.vknee, self.scale, self.hardware_caps
        )
        effort = pd_effort(target, position, velocity, self.kp, self.kd, (lower, upper))
        ids = self.ankle_ids
        kp, kd = (self.kp[ids], self.kd[ids]) if self.ankle_gains is None else self.ankle_gains
        ankle_position, ankle_velocity = position[:, ids], velocity[:, ids]
        ankle_target = target[:, ids]

        serial, self.motor_effort, self.motor_speed, bound = self.parallel_ankle.torque(
            ankle_target, ankle_position, ankle_velocity, kp, kd, self.scale[:, ids], self.feet
        )
        effort[:, ids] = serial
        # Exact coordinate maxima of J^T [-L,L]. This enclosing box cannot
        # clip the explicit coupled effort; it is not the control saturation.
        upper[:, ids], lower[:, ids] = bound, -bound
        return (lower, upper), effort
