"""Reference handstand MDP on Isaac Lab DirectRLEnv and Newton/MJWarp.

Tracking algorithms adapted from mjlab (licenses/mjlab_Apache-2.0.txt).
"""

import xml.etree.ElementTree as ET

import torch
from isaaclab.envs import DirectRLEnv

from handstand_walk.actuation.stops import physical_ranges, write_real_stops
from handstand_walk.env.quat import (
    quat_apply,
    quat_apply_inverse,
    quat_from_euler,
    quat_inv,
    quat_mul,
    yaw_quat,
)
from handstand_walk.k1.robot import ACTION_SCALE, ASSET_PATH, HOME_POSITION, JOINT_NAMES, TORQUE_LIMIT

from .command import MotionCommand, draw_come_down_starts, sample_velocity
from .config import EE_BODIES, ROBUST_ARM_ARMATURE, SUPPORT_BODIES
from .entry import SHOULDERS, EntryImpulses, sample_ankle_offsets
from .motion import BODY_NAMES, Motion
from .observations import observations
from .physics import ContactState, collision_builder_scope
from .rewards import reward_terms
from .terminations import termination_terms


class HandstandEnv(DirectRLEnv):
    def __init__(self, cfg, experiment, render_mode=None):
        self.experiment = experiment
        with collision_builder_scope():
            super().__init__(cfg, render_mode)
        self.sim.physics_manager.set_decimation(1)
        self._physics_handles_decimation = False
        self.robot = self.scene["robot"]
        if tuple(self.robot.joint_names) != JOINT_NAMES:
            raise RuntimeError("Articulation joint ordering violates the handstand contract")
        self.motion = Motion.load(experiment.motion_file, device=self.device)
        if self.motion.fps != 50.0:
            raise ValueError("Handstand reference must run at 50 Hz")
        self.command = MotionCommand(self, self.motion)
        self.time_steps = self.command.time_steps

        self.home, self.peak, self.scale = [
            torch.tensor(x, device=self.device) for x in (HOME_POSITION, TORQUE_LIMIT, ACTION_SCALE)
        ]
        self.actions = torch.zeros(self.num_envs, 22, device=self.device)
        self.previous_actions = torch.zeros_like(self.actions)
        self.targets = self.home.expand(self.num_envs, -1).clone()
        self.encoder_bias = torch.zeros_like(self.actions)
        self.joint_speed_caps = self.home.new_tensor((7.85, 7.85) + (12.0,) * 20)
        self.actuator_tick = 0
        from handstand_walk.actuation.isaac import IsaacActuatorAdapter
        from handstand_walk.actuation.runtime import ActuatorRuntime

        self.shoulder_time_at_limit = self.actions.new_zeros((self.num_envs, 4))
        self.actuator_adapter = IsaacActuatorAdapter(
            ActuatorRuntime(self.num_envs, self.device, self.physics_dt), self.robot
        )
        if not experiment.walk:
            self.entry_impulses = EntryImpulses(self.num_envs, self.device)
            self.step_shoulder_hits = self.actions.new_zeros(
                (self.num_envs, 5)
            )  # four joints and their union
            self.episode_shoulder_hits = torch.zeros_like(self.step_shoulder_hits)
            self.episode_physics_ticks = torch.zeros_like(self.time_steps)
            self.max_chain_frame = torch.zeros_like(self.time_steps)
            self.step_hold_ticks = torch.zeros_like(self.time_steps)
            self.step_held_pitch_hits = self.actions.new_zeros((self.num_envs, 2))
        self.walk_eval_contacts = experiment.evaluation and experiment.task == "walk"
        if not experiment.walk or self.walk_eval_contacts:
            self.step_fall = torch.zeros_like(self.time_steps, dtype=torch.bool)
        self.velocity_command = torch.zeros(self.num_envs, 3, device=self.device)
        self.velocity_timer = torch.zeros(self.num_envs, device=self.device)
        self.push_timer = 1.5 + 2.5 * torch.rand(self.num_envs, device=self.device)
        self.contact_state = ContactState(self)
        self.illegal_body_ids = [i for i, n in enumerate(self.robot.body_names) if n not in SUPPORT_BODIES]
        self.command_foot_ids = [BODY_NAMES.index(n) for n in ("left_foot_link", "right_foot_link")]
        self.command_ee_ids = [BODY_NAMES.index(n) for n in EE_BODIES]
        self.foot_ids = [self.robot.body_names.index(n) for n in ("left_foot_link", "right_foot_link")]
        self.hand_ids = [self.robot.body_names.index(n) for n in SUPPORT_BODIES[:4]]

        source = ET.parse(ASSET_PATH)
        sole_sites = [source.find(f".//site[@name='{side}_foot_sole']") for side in ("left", "right")]
        self.sole_offsets = self.home.new_tensor(
            [[float(v) for v in site.get("pos").split()] for site in sole_sites]
        )
        self.sole_rotations = self.home.new_tensor(
            [[float(v) for v in site.get("quat", "1 0 0 0").split()] for site in sole_sites]
        )[:, (1, 2, 3, 0)]
        gx, gy = torch.meshgrid(
            torch.linspace(-0.065, 0.065, 5, device=self.device),
            torch.linspace(-0.03, 0.03, 3, device=self.device),
            indexing="xy",
        )
        self.sole_grid = torch.stack((gx.flatten(), gy.flatten(), torch.zeros(15, device=self.device)), -1)
        self.terms, self.termination_terms = {}, {}
        self.extras["log"] = {}
        self.episode_sums = {}
        self.iteration = 0
        self._reward_phase = False
        self._substep = 0
        self.last_envelope = self.peak.expand(self.num_envs, -1).clone()
        self.max_torque_violation = torch.zeros((), device=self.device)
        self._bind_solver()
        from .randomization import randomize_startup

        randomize_startup(self)
        self.stand_first_frame = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if not experiment.walk:
            from .stand_starts import StandStartSampler

            if (
                self.motion.num_frames != 2499
                or not torch.allclose(self.motion.joint_pos[:25], self.motion.joint_pos[0].expand(25, -1))
                or self.motion.joint_vel[:25].abs().max() > 1e-6
            ):
                raise ValueError("Stand starts require the 2499-frame standprefix motion with 25 rest frames")
            self.stand_sampler = StandStartSampler(
                {
                    key: getattr(self.motion, key)[0].cpu().numpy()
                    for key in ("joint_pos", "body_pos_w", "body_quat_w")
                }
            )

    def _bind_solver(self):
        """Bind MJWarp actuator forces and the compiled joint ranges by name.

        Isaac Lab does not expose solved implicit torque on ArticulationData.
        This backend-specific boundary is validated once against named joints.
        """
        import mujoco
        import warp as wp

        solver = self.sim.physics_manager._solver
        # Overflow still shows in solver_niter and the contact overflow flag; only the per-step print goes.
        solver.mjw_model.opt.warn_overflow = self.experiment.solver.warn_overflow
        model = solver.mj_model
        newton_model = self.sim.physics_manager.get_model()
        labels = {
            label.rsplit("/", 1)[-1]: label for label in newton_model.joint_label if "/env_0/Robot/" in label
        }
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, labels[n].replace("/", "_"))
            for n in JOINT_NAMES
        ]
        if any(index < 0 for index in joint_ids):
            raise RuntimeError("Newton-to-MuJoCo named joint mapping is incomplete")
        self._torque_dofs = torch.tensor(
            [int(model.jnt_dofadr[index]) for index in joint_ids], device=self.device
        )
        self._actual_torque = wp.to_torch(solver.mjw_data.qfrc_actuator)
        self._applied_effort = wp.to_torch(solver.mjw_data.qfrc_applied)
        self.stop_template = self.home.new_tensor(physical_ranges(model.jnt_range[joint_ids]))
        self._reset_robust_plant(torch.arange(self.num_envs, device=self.device))
        if self._actual_torque.shape[0] != self.num_envs:
            raise RuntimeError("Unexpected MJWarp actuator force world layout")

    def _reset_robust_plant(self, ids):
        self.soft_limits = write_real_stops(self.robot, self.stop_template, ids)
        self.robot.write_joint_armature_to_sim_index(
            armature=self.stop_template.new_empty((len(ids), 10)).uniform_(*ROBUST_ARM_ARMATURE),
            joint_ids=torch.arange(10, device=ids.device, dtype=torch.int32),
            env_ids=ids.to(torch.int32),
        )

    @property
    def applied_torque(self):
        return (self._actual_torque + self._applied_effort)[:, self._torque_dofs]

    def set_iteration(self, iteration):
        self.iteration = iteration

    def stagger_episodes(self):
        self.episode_length_buf[:] = torch.randint_like(
            self.episode_length_buf, high=int(self.max_episode_length)
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)
        ids = torch.arange(self.num_envs, device=self.device)
        self._reset_idx(ids)
        self._write_actuator_control()
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.command.advance(ids)
        self.obs_buf = self._compute_observations()
        return self.obs_buf, self.extras

    def write_reference_state(self, ids):
        c = self.command
        position, orientation = c.body_pos_w[ids, 0].clone(), c.body_quat_w[ids, 0].clone()
        linear, angular = c.body_lin_vel_w[ids, 0].clone(), c.body_ang_vel_w[ids, 0].clone()
        joints = c.joint_pos[ids].clone()
        noise = (2 * torch.rand(len(ids), 6, device=self.device) - 1) * self.home.new_tensor(
            (0.05, 0.05, 0.01, 0.1, 0.1, 0.2)
        )
        position += noise[:, :3]
        orientation = quat_mul(quat_from_euler(noise[:, 3:]), orientation)
        velocity = (2 * torch.rand(len(ids), 6, device=self.device) - 1) * self.home.new_tensor(
            (0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
        )
        linear += velocity[:, :3]
        angular += velocity[:, 3:]
        joints += 0.2 * torch.rand_like(joints) - 0.1
        limits = self.soft_limits[ids]
        joints = joints.clamp(limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(joints, c.joint_vel[ids], env_ids=ids)
        self.robot.write_root_link_state_to_sim(
            torch.cat((position, orientation, linear, angular), -1), env_ids=ids
        )
        self.robot.reset(ids)
        self._reset_actuator(ids)

    def _reset_actuator(self, ids):
        self.targets[ids] = self.robot.data.joint_pos.torch[ids]
        self.actuator_adapter.runtime.reset(ids, self.targets[ids])

    def write_stand_start(self, ids):
        state = {
            key: torch.as_tensor(value, device=self.device, dtype=self.home.dtype)
            for key, value in self.stand_sampler.sample(len(ids)).items()
        }
        orientation = state["root_quat"][:, (1, 2, 3, 0)]
        reference_heading = yaw_quat(self.motion.body_quat_w[0, 0, (1, 2, 3, 0)].expand(len(ids), -1))
        self.command.reference_rotation[ids] = quat_mul(yaw_quat(orientation), quat_inv(reference_heading))
        self.command.time_steps[ids] = 0
        self.robot.write_joint_state_to_sim(state["joint_pos"], state["joint_vel"], env_ids=ids)
        position = state["root_pos"] + self.scene.env_origins[ids]
        self.robot.write_root_link_state_to_sim(
            torch.cat((position, orientation, state["root_lin_vel"], state["root_ang_vel"]), -1), env_ids=ids
        )
        self.robot.reset(ids)
        self._reset_actuator(ids)
        self.stand_first_frame[ids] = True

    def _sample_velocity(self, ids):
        if self.experiment.fixed_velocity_command is not None:
            self.velocity_command[ids] = self.home.new_tensor(self.experiment.fixed_velocity_command)
            self.velocity_timer[ids] = 1e9
            return
        command, timer = sample_velocity(ids, self.home)
        self.velocity_command[ids] = command
        self.velocity_timer[ids] = timer

    def _reset_idx(self, env_ids):
        self._reward_phase = False
        ids = env_ids.long()
        if self.episode_sums:
            self.extras["log"].update(
                {
                    f"Episode_Reward/{name}": values[ids].mean() / self.experiment.episode_seconds
                    for name, values in self.episode_sums.items()
                }
            )
            for values in self.episode_sums.values():
                values[ids] = 0
        if not self.experiment.walk:
            if self.episode_sums:
                log = self.extras["log"]
                for j, name in enumerate(("left_pitch", "left_roll", "right_pitch", "right_roll", "any")):
                    log[f"Episode/shoulder_saturation_{name}"] = self.episode_shoulder_hits[
                        ids, j
                    ].sum() / self.episode_physics_ticks[ids].sum().clamp_min(1)
                log["Episode/max_chain_frame"] = self.max_chain_frame[ids].float().mean()
                log["Episode/come_down_starts_total"] = float(self.command.come_down_starts)
                log["Episode/reference_wraps_total"] = float(self.command.reference_wraps)
                log["Episode/reference_wraps_standing_total"] = float(self.command.reference_wraps_standing)
                for reason, flags in self.termination_terms.items():
                    log[f"Termination/{reason}"] = flags[ids].float().mean()
                log["Termination/time_out"] = (
                    (self.episode_length_buf[ids] >= self.max_episode_length).float().mean()
                )
            self.episode_shoulder_hits[ids] = 0
            self.episode_physics_ticks[ids] = 0
            self.max_chain_frame[ids] = 0
        reference_ids = ids
        stand_ids = ids[:0]
        come_down = None
        if not self.experiment.walk:
            if self.experiment.evaluation:
                # Evaluation starts at the perturbed standing pose, or on the reference at a later frame.
                selected = torch.full(
                    (len(ids),), not self.experiment.eval_start_frame, device=self.device, dtype=torch.bool
                )
            else:
                selected = torch.rand(len(ids), device=self.device) < 0.5
            if self.experiment.come_down_start_share and not self.experiment.evaluation:
                come_down, come_down_frames = draw_come_down_starts(
                    len(ids), self.experiment.come_down_start_share, self.motion.num_frames, self.device
                )
                selected &= ~come_down
            stand_ids, reference_ids = ids[selected], ids[~selected]
        if len(reference_ids):
            self.command.sample(reference_ids, self.reset_terminated[reference_ids])
        if come_down is not None and come_down.any():
            self.command.time_steps[ids[come_down]] = come_down_frames[come_down]
            self.command.come_down_starts += int(come_down.sum())
        super()._reset_idx(ids)
        self._reset_robust_plant(ids)
        if len(reference_ids):
            self.write_reference_state(reference_ids)
        if len(stand_ids):
            self.write_stand_start(stand_ids)
        self.actions[ids] = self.previous_actions[ids] = 0
        self.shoulder_time_at_limit[ids] = 0
        sample_ankle_offsets(self.encoder_bias, ids, 0.1)
        self.actuator_adapter.runtime.sample_ankle_gains(ids)
        if not self.experiment.walk:
            self.entry_impulses.reset(ids, self.time_steps[ids])
        if self.experiment.walk:
            self._sample_velocity(ids)
        # mjlab EventManager.reset resamples every non-global interval event
        # after the command manager resets, including when no push occurred.
        self.push_timer[ids] = 1.5 + 2.5 * torch.rand(len(ids), device=self.device)

    def _pre_physics_step(self, actions):
        self.previous_actions.copy_(self.actions)
        self.actions.copy_(actions)
        self.targets = self.home + self.scale * actions - self.encoder_bias
        self._substep = 0
        self._reward_phase = False
        if not self.experiment.walk:
            ids, delta_body = self.entry_impulses.take(self.time_steps)
            if len(ids):
                r = self.robot.data
                delta_world = quat_apply(r.root_link_quat_w.torch[ids], delta_body)
                velocity = torch.cat(
                    (r.root_link_lin_vel_w.torch[ids], r.root_link_ang_vel_w.torch[ids] + delta_world), -1
                )
                self.robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
        if not self.experiment.walk or self.walk_eval_contacts:
            self.step_fall.zero_()
        if not self.experiment.walk:
            self.step_shoulder_hits.zero_()
            self.step_hold_ticks.zero_()
            self.step_held_pitch_hits.zero_()
            self.max_chain_frame = torch.maximum(self.max_chain_frame, self.time_steps)

    def _record_entry_substep(self):
        hits = self.applied_torque[:, SHOULDERS].abs() >= 0.97 * self.last_envelope[:, SHOULDERS]
        self.step_shoulder_hits[:, :4] += hits
        self.step_shoulder_hits[:, 4] += hits.any(-1)
        if self.experiment.evaluation:
            inverted_clear = self._record_evaluation_contacts()
            hand = (self.contact_state.found[:, self.hand_ids] > 0).any(-1)
            straight = (self.robot.data.joint_pos.torch[:, (5, 9)].abs() < torch.pi / 6).all(-1)
            hold = inverted_clear & hand & straight
            self.step_hold_ticks += hold
            self.step_held_pitch_hits += hits[:, (0, 2)] & hold[:, None]

    def _record_evaluation_contacts(self):
        # The final substep is already sampled by _get_dones.
        if self._substep < self.cfg.decimation:
            self.contact_state.update()
        found = self.contact_state.found
        q = self.robot.data.root_link_quat_w.torch
        inverted = 1 - 2 * q[:, :2].square().sum(-1) < -0.8
        fallen = (found[:, self.illegal_body_ids] > 0).any(-1) | (
            inverted & (found[:, self.foot_ids] > 0).any(-1)
        )
        self.step_fall |= fallen
        return inverted & ~fallen

    def _apply_action(self):
        if self._substep:
            if not self.experiment.walk:
                self._record_entry_substep()
            elif self.walk_eval_contacts:
                self._record_evaluation_contacts()
            self.max_torque_violation = torch.maximum(
                self.max_torque_violation, (self.applied_torque.abs() - self.last_envelope).max()
            )
        if self._substep == self.cfg.decimation - 1:
            # mjlab rewards use link kinematics from before the final mj_step;
            # joint qpos/qd and solved forces are current. Newton eagerly runs FK,
            # so preserve the matching pre-integration link frame explicitly.
            r = self.robot.data
            self.reward_body_pos = r.body_link_pos_w.torch.clone()
            self.reward_body_quat = r.body_link_quat_w.torch.clone()
            self.reward_body_lin_vel = r.body_link_lin_vel_w.torch.clone()
            self.reward_body_ang_vel = r.body_link_ang_vel_w.torch.clone()
        self._write_actuator_control(physics_step=True)
        self._substep += 1

    def _capture_actuator_proprio(self):
        r = self.robot.data
        q = r.root_link_quat_w.torch
        self.actuator_adapter.runtime.capture_proprio(
            torch.cat(
                (q, quat_apply_inverse(q, r.root_link_ang_vel_w.torch), r.joint_pos.torch, r.joint_vel.torch),
                -1,
            ),
            tick=self.actuator_tick,
        )

    def _write_actuator_control(self, physics_step=False):
        # Reset-only writes must not advance either physics-clock queue.
        if physics_step:
            self._capture_actuator_proprio()
            self.actuator_adapter.apply(
                self.targets, self.robot.data.joint_pos.torch, self.robot.data.joint_vel.torch
            )
            self.last_envelope = self.actuator_adapter.last_bounds[1]
            self.actuator_tick += 1
        else:
            runtime = self.actuator_adapter.runtime
            self.robot.set_joint_position_target(runtime.clamp_deploy_target(self.targets))
            self.robot.set_joint_effort_target(torch.zeros_like(self.targets))

    def _get_dones(self):
        self._reward_phase = True
        self.contact_state.update()
        self.max_torque_violation = torch.maximum(
            self.max_torque_violation, (self.applied_torque.abs() - self.last_envelope).max()
        )
        if not self.experiment.walk:
            self._record_entry_substep()
            self.episode_shoulder_hits += self.step_shoulder_hits
            self.episode_physics_ticks += self.cfg.decimation
        if self.walk_eval_contacts:
            self._record_evaluation_contacts()
        self.termination_terms = termination_terms(self)
        terminated = torch.stack(tuple(self.termination_terms.values())).any(0)
        timed_out = self.episode_length_buf >= self.max_episode_length
        if self.experiment.evaluation:
            return torch.zeros_like(terminated), torch.zeros_like(timed_out)
        return terminated, timed_out

    def _get_rewards(self):
        self.terms = reward_terms(self)
        if not self.experiment.walk:
            # RSL retains this dictionary for the whole PPO rollout. A fresh
            # snapshot also prevents reset-only episode statistics being replayed.
            self.extras["log"] = {
                "Physics/shoulder_saturation_any": self.step_shoulder_hits[:, 4].mean() / self.cfg.decimation
            }
        self.extras["log"].update({f"Reward/{name}": value.mean() for name, value in self.terms.items()})
        for name, value in self.terms.items():
            if name not in self.episode_sums:
                self.episode_sums[name] = torch.zeros_like(value)
            self.episode_sums[name] += value * self.step_dt
        self.apply_interval_pushes()
        return sum(self.terms.values()) * self.step_dt

    def apply_interval_pushes(self):
        self.push_timer -= self.step_dt
        ids = (self.push_timer <= 0).nonzero().flatten()
        if len(ids):
            velocity = torch.cat(
                (self.command.robot_body_lin_vel_w[ids, 0], self.command.robot_body_ang_vel_w[ids, 0]), -1
            )
            velocity += (2 * torch.rand_like(velocity) - 1) * self.home.new_tensor(
                (0.14, 0.14, 0.1, 0.26, 0.26, 0.39)
            )
            self.robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
            self.push_timer[ids] = 1.5 + 2.5 * torch.rand(len(ids), device=self.device)

    def _reset_envs_from_buffer(self):
        ids = super()._reset_envs_from_buffer()
        self._reward_phase = False
        if len(ids):
            self._write_actuator_control()
            self.scene.write_data_to_sim()
        self.sim.forward()
        # Reference compute increments the motion even on newly reset rows;
        # dt=0 only preserves their resampling timer, not their frame index.
        self.command.advance()
        if self.experiment.walk and not self.experiment.evaluation:
            self.velocity_timer -= self.step_dt
            self.velocity_timer[ids] += self.step_dt
            self._sample_velocity((self.velocity_timer <= 0).nonzero().flatten())
        return ids

    def heading_velocity(self):
        q = self.command.robot_anchor_quat_w
        forward = quat_apply(q, self.home.new_tensor((1.0, 0.0, 0.0)))
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        v = self.command.robot_body_lin_vel_w[:, 0]
        return torch.stack(
            (
                heading.cos() * v[:, 0] + heading.sin() * v[:, 1],
                -heading.sin() * v[:, 0] + heading.cos() * v[:, 1],
            ),
            -1,
        ), self.command.robot_body_ang_vel_w[:, 0, 2]

    def _get_observations(self):
        return observations(self)

    def get_observations(self):
        return self.obs_buf

    def evaluation_state(self):
        self.contact_state.update()
        gravity = quat_apply_inverse(
            self.robot.data.root_link_quat_w.torch, self.home.new_tensor((0.0, 0.0, -1.0))
        )
        return dict(
            up=-gravity[:, 2],
            hand=(self.contact_state.found[:, self.hand_ids] > 0).any(-1),
            foot=(self.contact_state.found[:, self.foot_ids] > 0).any(-1),
            other=(self.contact_state.found[:, self.illegal_body_ids] > 0).any(-1),
        )
