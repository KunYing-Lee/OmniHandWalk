"""Small Isaac/Newton binding; the law itself can be exercised on CPU."""

import torch

from handstand_walk.k1.robot import (
    GEOMETRY,
    JOINT_NAMES,
    JOINTS,
    KD,
    KP,
    TORQUE_LIMIT,
    VELOCITY_LIMIT,
)


class IsaacActuatorAdapter:
    def __init__(self, runtime, articulation):
        self.runtime = runtime
        self.articulation = articulation
        joint_ids = [articulation.joint_names.index(name) for name in JOINT_NAMES]
        self.limit_writer = NewtonJointLimitWriter.bind(articulation, joint_ids)
        self.position_joint_ids = torch.tensor(joint_ids, device=runtime.scale.device, dtype=torch.int32)
        self.ankle_slots = runtime.ankle_ids.flatten()
        self.ankle_joint_ids = self.position_joint_ids[self.ankle_slots]

    def apply(self, target, position, velocity):
        target = self.runtime.delay_target(target)
        self.last_bounds, effort = self.runtime.command(target, position, velocity)
        self.limit_writer(self.last_bounds[1])
        self.articulation.set_joint_position_target(target, joint_ids=self.position_joint_ids)
        self.articulation.set_joint_effort_target(effort[:, self.ankle_slots], joint_ids=self.ankle_joint_ids)


class NewtonJointLimitWriter:
    """Persistent tensor views; no allocation/rebinding of solver arrays in a step.

    Binding is a one-time CPU boundary. Rebuild this binding if the entire physics
    model is recreated (ordinary episode resets do not recreate it).
    """

    def __init__(
        self,
        live_ranges,
        model_limits,
        newton_dofs,
        solver_joints,
        backend_limits,
        backend_joints,
        user_limits,
        user_joints,
    ):
        self.live_ranges = live_ranges
        self.model_limits = model_limits
        self.newton_dofs = newton_dofs
        self.solver_joints = solver_joints
        self.backend_limits = backend_limits
        self.backend_joints = backend_joints
        self.user_limits = user_limits
        self.user_joints = user_joints
        self.warp = None

    @classmethod
    def bind(cls, articulation, joint_ids):
        import mujoco
        import numpy as np
        import torch
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        solver = NewtonManager._solver
        if solver.use_mujoco_cpu or solver.enable_sleeping:
            raise NotImplementedError("Live joint limits require MuJoCo-Warp with sleeping disabled")
        labels = {label.rsplit("/", 1)[-1]: label for label in articulation.root_view.joint_labels}
        joints = np.array(
            [
                mujoco.mj_name2id(
                    solver.mj_model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    labels[articulation.joint_names[i]].replace("/", "_"),
                )
                for i in joint_ids
            ]
        )
        if (joints < 0).any() or len(np.unique(joints)) != len(joint_ids):
            raise ValueError("Incomplete or ambiguous Newton-to-MuJoCo joint mapping")
        if not solver.mj_model.jnt_actfrclimited[joints].all():
            raise ValueError("Compiled joints must enable total actuator-force limiting")
        live = wp.to_torch(solver.mjw_model.jnt_actfrcrange)
        dofs = solver.mjc_jnt_to_newton_dof.numpy()[:, joints]
        if live.shape[0] != articulation.num_instances or dofs.shape[0] != live.shape[0] or (dofs < 0).any():
            raise ValueError("Live limits require one mapped MuJoCo world per environment")
        user_joints = torch.tensor(joint_ids, device=live.device, dtype=torch.long)
        backend_joints = user_joints
        user_limits = None
        if articulation.data.has_joint_ordering:
            backend_joints = wp.to_torch(articulation.data.joint_ordering.user_to_backend).long()[user_joints]
            user_limits = wp.to_torch(articulation.data._joint_effort_limits_user)
        result = cls(
            live,
            wp.to_torch(NewtonManager.get_model().joint_effort_limit),
            torch.tensor(dofs, device=live.device, dtype=torch.long),
            torch.tensor(joints, device=live.device, dtype=torch.long),
            wp.to_torch(articulation.data._sim_bind_joint_effort_limits_sim),
            backend_joints,
            user_limits,
            user_joints,
        )
        result.compiled_ranges = solver.mj_model.jnt_range[joints].copy()
        result.warp = wp
        return result

    def __call__(self, limits, *, lower=None):
        upper = limits
        # Torch and Warp normally share the stream. If a caller uses distinct
        # streams, order the shared-memory writes with GPU events, never a host wait.
        different_streams = False
        if self.warp is not None:
            current_stream = torch.cuda.current_stream(upper.device)
            warp_stream = self.warp.get_stream(str(upper.device))
            different_streams = (current_stream.cuda_stream or 0) != (warp_stream.cuda_stream or 0)
            if different_streams:
                torch_stream = self.warp.stream_from_torch(current_stream)
                torch_stream.wait_stream(warp_stream)
        # Newton/Isaac scalar mirrors carry the outer capacity. MJWarp clamps
        # total joint effort to the two signed endpoints in live_ranges.
        capacity = upper if lower is None else torch.maximum(-lower, upper)
        self.model_limits[self.newton_dofs] = capacity
        self.backend_limits[:, self.backend_joints] = capacity
        if self.user_limits is not None:
            self.user_limits[:, self.user_joints] = capacity
        self.live_ranges[:, self.solver_joints, 0] = -upper if lower is None else lower
        self.live_ranges[:, self.solver_joints, 1] = upper
        if different_streams:
            warp_stream.wait_stream(torch_stream)


def make_actuator_cfg():
    from isaaclab.actuators import ImplicitActuatorCfg

    return ImplicitActuatorCfg(
        joint_names_expr=list(JOINT_NAMES),
        stiffness={n: 0.0 if "Ankle_" in n else p for n, p in zip(JOINT_NAMES, KP, strict=True)},
        damping={n: 0.0 if "Ankle_" in n else d for n, d in zip(JOINT_NAMES, KD, strict=True)},
        effort_limit_sim={
            n: min(p, GEOMETRY.wire_cap) if "Ankle_" in n else p
            for n, p in zip(JOINT_NAMES, TORQUE_LIMIT, strict=True)
        },
        velocity_limit_sim=dict(zip(JOINT_NAMES, VELOCITY_LIMIT, strict=True)),
        armature={j.name: j.armature for j in JOINTS},
    )
