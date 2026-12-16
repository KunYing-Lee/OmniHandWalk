"""Reference motion command and adaptive sampling, adapted from mjlab.

See licenses/mjlab_Apache-2.0.txt. Runtime quaternions are xyzw.
"""

import torch

from .motion import BODY_NAMES
from .quat import quat_apply, quat_inv, quat_mul, yaw_quat

# Reference frame where the landing and push-up from the handstand begins. A reference that ends
# without the robot standing is charged to the bin holding this frame, so starts are drawn there.
COME_DOWN_FRAME = 2300
# First frame of the come-down start range used by the optional fixed share of resets.
COME_DOWN_START_FRAME = 2200


def bin_weights(bin_count, num_frames, start_frame_weight, device):
    """Per-bin multiplier from a (first frame, last frame, weight) range, judged by bin center."""
    weights = torch.ones(bin_count, device=device)
    if start_frame_weight:
        first, last, weight = start_frame_weight
        centers = (torch.arange(bin_count, device=device) + 0.5) / bin_count * (num_frames - 1)
        weights[(centers >= first) & (centers <= last)] = float(weight)
    return weights


def draw_come_down_starts(count, share, num_frames, device, generator=None):
    """Pick which of `count` resets start in the come-down and the frames they start at."""
    chosen = torch.rand(count, device=device, generator=generator) < share
    frames = torch.randint(COME_DOWN_START_FRAME, num_frames, (count,), device=device, generator=generator)
    return chosen, frames


class MotionCommand:
    """Track entry frames and failure bins, or hold the inverted pose for walking."""

    def __init__(self, env, motion):
        self.env, self.motion = env, motion

        self.body_indexes = torch.tensor(
            [env.robot.body_names.index(n) for n in BODY_NAMES], device=env.device
        )
        self.motion_indexes = torch.tensor(
            [motion.body_names.index(n) for n in BODY_NAMES], device=env.device
        )
        self.time_steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.bin_count = int(motion.num_frames // (1 / env.step_dt)) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, device=env.device)
        self.current_bin_failed = torch.zeros_like(self.bin_failed_count)
        self.end_bin_failed = torch.zeros_like(self.bin_failed_count)
        self.bin_weights = bin_weights(
            self.bin_count, motion.num_frames, env.experiment.start_frame_weight, env.device
        )
        # Running totals for logging: come-down starts, reference wraps, wraps ending standing.
        self.come_down_starts = self.reference_wraps = self.reference_wraps_standing = 0
        self.body_pos_relative_w = torch.zeros(env.num_envs, len(BODY_NAMES), 3, device=env.device)
        self.body_quat_relative_w = torch.zeros(env.num_envs, len(BODY_NAMES), 4, device=env.device)
        self.reference_rotation = None
        if not env.experiment.walk:
            self.reference_rotation = torch.zeros(env.num_envs, 4, device=env.device)
            self.reference_rotation[:, 3] = 1

    @property
    def joint_pos(self):
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self):
        return self.motion.joint_vel[self.time_steps]

    @property
    def command(self):
        return torch.cat((self.joint_pos, self.joint_vel), -1)

    @property
    def body_pos_w(self):
        position = self.motion.body_pos_w[self.time_steps][:, self.motion_indexes]
        if self.reference_rotation is not None:
            position = quat_apply(self.reference_rotation[:, None], position)
        return position + self.env.scene.env_origins[:, None]

    @property
    def body_quat_w(self):
        orientation = self.motion.body_quat_w[self.time_steps][:, self.motion_indexes][..., (1, 2, 3, 0)]
        return (
            orientation
            if self.reference_rotation is None
            else quat_mul(self.reference_rotation[:, None], orientation)
        )

    @property
    def body_lin_vel_w(self):
        velocity = self.motion.body_lin_vel_w[self.time_steps][:, self.motion_indexes]
        return (
            velocity
            if self.reference_rotation is None
            else quat_apply(self.reference_rotation[:, None], velocity)
        )

    @property
    def body_ang_vel_w(self):
        velocity = self.motion.body_ang_vel_w[self.time_steps][:, self.motion_indexes]
        return (
            velocity
            if self.reference_rotation is None
            else quat_apply(self.reference_rotation[:, None], velocity)
        )

    @property
    def anchor_pos_w(self):
        return self.body_pos_w[:, 0]

    @property
    def anchor_quat_w(self):
        return self.body_quat_w[:, 0]

    @property
    def robot_body_pos_w(self):
        return (
            self.env.reward_body_pos if self.env._reward_phase else self.env.robot.data.body_link_pos_w.torch
        )[:, self.body_indexes]

    @property
    def robot_body_quat_w(self):
        return (
            self.env.reward_body_quat
            if self.env._reward_phase
            else self.env.robot.data.body_link_quat_w.torch
        )[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self):
        return (
            self.env.reward_body_lin_vel
            if self.env._reward_phase
            else self.env.robot.data.body_link_lin_vel_w.torch
        )[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self):
        return (
            self.env.reward_body_ang_vel
            if self.env._reward_phase
            else self.env.robot.data.body_link_ang_vel_w.torch
        )[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self):
        return self.robot_body_pos_w[:, 0]

    @property
    def robot_anchor_quat_w(self):
        return self.robot_body_quat_w[:, 0]

    def sample(self, ids, terminated, *, generator=None):
        if self.reference_rotation is not None:
            self.reference_rotation[ids] = self.reference_rotation.new_tensor((0.0, 0.0, 0.0, 1.0))
        if self.env.experiment.walk or self.env.experiment.evaluation:
            self.time_steps[ids] = self.env.experiment.eval_start_frame
            return
        failed_bins = ((self.time_steps[ids][terminated] * self.bin_count) // self.motion.num_frames).clamp(
            0, self.bin_count - 1
        )
        if len(failed_bins):
            self.current_bin_failed[:] = torch.bincount(failed_bins, minlength=self.bin_count)
        # Resolved adaptive_kernel_size=1 makes the reference convolution the identity.
        probabilities = (self.bin_failed_count + 0.1 / self.bin_count) * self.bin_weights
        probabilities /= probabilities.sum()
        bins = torch.multinomial(probabilities, len(ids), replacement=True, generator=generator)
        self.time_steps[ids] = (
            (bins + torch.rand(len(ids), device=ids.device, generator=generator))
            / self.bin_count
            * (self.motion.num_frames - 1)
        ).long()
        return

    def record_reference_end(self, ids, standing):
        """Charge references that ended without the robot standing to the come-down bin.

        Termination-only failure counts miss a policy that never falls but stays crouched, because
        the loose hold thresholds do not end the episode. Standing means upright, feet down, no hands.
        """
        failed = int((~standing[ids]).sum())
        self.reference_wraps += len(ids)
        self.reference_wraps_standing += len(ids) - failed
        if failed:
            bin_index = min(COME_DOWN_FRAME * self.bin_count // self.motion.num_frames, self.bin_count - 1)
            self.end_bin_failed[bin_index] += failed

    def update_relative_body_poses(self):
        position = self.robot_anchor_pos_w.clone()
        position[:, 2] = self.anchor_pos_w[:, 2]
        rotation = yaw_quat(quat_mul(self.robot_anchor_quat_w, quat_inv(self.anchor_quat_w)))
        self.body_pos_relative_w = position[:, None] + quat_apply(
            rotation[:, None], self.body_pos_w - self.anchor_pos_w[:, None]
        )
        self.body_quat_relative_w = quat_mul(rotation[:, None], self.body_quat_w)

    def advance(self, ids=None):
        if self.env.experiment.walk:
            # No reference clock or wrap-induced state writes when holding the clock.
            self.update_relative_body_poses()
            return
        if ids is None:
            self.time_steps += 1
        else:
            self.time_steps[ids] += 1
        skipped = self.env.stand_first_frame.clone()
        if ids is not None:
            skipped[:] = False
            skipped[ids] = self.env.stand_first_frame[ids]
        self.time_steps[skipped] -= 1
        self.env.stand_first_frame[skipped] = False
        wrapped = (self.time_steps >= self.motion.num_frames).nonzero().flatten()
        if len(wrapped) and self.env.experiment.evaluation:
            # The final evaluation step must retain the solved terminal state.
            self.time_steps[wrapped] = self.motion.num_frames - 1
        elif len(wrapped):
            if not self.env.experiment.walk:
                state = self.env.evaluation_state()
                standing = (state["up"] > 0.9) & state["foot"] & ~state["hand"] & ~state["other"]
                self.record_reference_end(wrapped, standing)
            # A reference wrap repositions an ongoing episode.
            self.sample(wrapped, torch.zeros(len(wrapped), device=wrapped.device, dtype=torch.bool))
            self.env.write_reference_state(wrapped)
            self.env.sim.forward()
        self.update_relative_body_poses()
        if ids is None and not self.env.experiment.evaluation:
            self.bin_failed_count.mul_(0.999).add_(self.current_bin_failed + self.end_bin_failed, alpha=0.001)
            self.current_bin_failed.zero_()
            self.end_bin_failed.zero_()


def sample_velocity(ids, home):
    """Draw heading-relative commands and their lifetimes in seconds."""
    command = (2 * torch.rand(len(ids), 3, device=ids.device) - 1) * home.new_tensor((0.2, 0.2, 0.3))
    u = torch.rand(len(ids), device=ids.device)
    axis = torch.randint(0, 3, (len(ids),), device=ids.device)
    single = (u >= 0.3) & (u < 0.7)
    command = torch.where(
        single[:, None] & (torch.arange(3, device=ids.device)[None] != axis[:, None]), 0.0, command
    )
    command[u < 0.3] = 0
    duration = torch.rand(len(ids), device=ids.device)
    timer = 3 + 3 * duration
    long_zero = u >= 0.9
    command[long_zero] = 0
    timer = torch.where(long_zero, 8 + 7 * duration, timer)
    return command, timer
