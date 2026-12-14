"""Isaac/Newton observation ownership and live solver plant checks."""

from importlib.util import find_spec

import numpy as np
import pytest
import torch

from handstand_walk.actuation.stops import PITCH, PITCH_STOP
from handstand_walk.env.config import ROBUST_ARM_ARMATURE, HandstandConfig
from handstand_walk.sim.contact_lock import checked_simulation_launcher

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        find_spec("isaaclab") is None or find_spec("newton") is None or not torch.cuda.is_available(),
        reason="Requires Isaac Lab, Newton and CUDA",
    ),
]


@pytest.mark.parametrize("task", ["walk", "hold"])
def test_step_preserves_returned_observations_and_live_plant(task):
    launch_simulation = checked_simulation_launcher()
    from handstand_walk.env.isaac import HandstandEnv
    from handstand_walk.sim.scene import make_env_cfg

    experiment = HandstandConfig(task=task, num_envs=64)
    cfg = make_env_cfg(experiment)
    assert cfg.scene.robot.soft_joint_pos_limit_factor == 0.9
    with launch_simulation(cfg), torch.inference_mode():
        env = HandstandEnv(cfg, experiment)
        try:
            previous, _ = env.reset()
            for _ in range(10 if task == "walk" else 2):
                saved = {key: tensor.clone() for key, tensor in previous.items()}
                current, *_ = env.step(torch.randn_like(env.actions))
                for key, tensor in previous.items():
                    assert tensor.data_ptr() != current[key].data_ptr()
                    assert torch.equal(tensor, saved[key]) and current[key].isfinite().all()
                previous = current
            solver = env.sim.physics_manager._solver
            joints = env.actuator_adapter.limit_writer.solver_joints.cpu().numpy()
            stops = solver.mjw_model.jnt_range.numpy()[:, joints[list(PITCH)], 0]
            armature = solver.mjw_model.dof_armature.numpy()[:, solver.mj_model.jnt_dofadr[joints[:10]]]
            for values, bounds, width in ((stops, PITCH_STOP, 2), (armature, ROBUST_ARM_ARMATURE, 10)):
                assert values.shape == (64, width)
                assert ((values >= bounds[0]) & (values <= bounds[1])).all()
                assert (np.ptp(values, axis=0) > 0).all()
        finally:
            env.close()
