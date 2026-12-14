"""Shared randomized standing-state construction for Isaac and plain MuJoCo."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from handstand_walk.k1.robot import ASSET_PATH, JOINT_NAMES


class StandStartSampler:
    """Perturb reference frame zero, then place its exact sole geometry on z=0.

    This constructs an initial condition; it does not settle or stabilize it.
    Angular perturbations are about the reference body's roll and pitch axes.
    Root velocities use world axes, in SI units.
    """

    def __init__(self, reference):
        self.model = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.jnt_qposadr[self.model.joint(name).id] for name in JOINT_NAMES])
        self.joints = np.asarray(reference["joint_pos"], dtype=np.float64)
        self.position = np.asarray(reference["body_pos_w"][0], dtype=np.float64)
        self.orientation = np.asarray(reference["body_quat_w"][0], dtype=np.float64)
        if self.joints.shape != (22,) or self.position.shape != (3,) or self.orientation.shape != (4,):
            raise ValueError("Stand reference must contain 22 joints and a Trunk pose")
        if not all(np.isfinite(value).all() for value in (self.joints, self.position, self.orientation)):
            raise ValueError("Stand reference must be finite")
        if not np.isclose(np.linalg.norm(self.orientation), 1.0, atol=1e-4):
            raise ValueError("Stand reference requires a unit wxyz quaternion")

    def sample(self, count, rng=np.random):
        noise = rng.uniform(-1.0, 1.0, (count, 52))
        angles = np.c_[noise[:, 22:24] * np.deg2rad(3.0), np.zeros(count)]
        orientation = (
            Rotation.from_quat(self.orientation, scalar_first=True) * Rotation.from_euler("xyz", angles)
        ).as_quat(scalar_first=True)
        states = {
            "joint_pos": self.joints + 0.03 * noise[:, :22],
            "joint_vel": 0.2 * noise[:, 24:46],
            "root_pos": np.repeat(self.position[None], count, axis=0),
            "root_quat": orientation,
            "root_lin_vel": 0.05 * noise[:, 46:49],
            "root_ang_vel": 0.1 * noise[:, 49:52],
        }
        for index in range(count):
            self.data.qpos[:3] = states["root_pos"][index]
            self.data.qpos[3:7] = states["root_quat"][index]
            self.data.qpos[self.qadr] = states["joint_pos"][index]
            mujoco.mj_kinematics(self.model, self.data)
            states["root_pos"][index, 2] -= foot_min_height(self.model, self.data)
        return states


def sole_geometry(model):
    """Return actual ground-contact sole capsules, excluding foot hull geoms."""
    import mujoco

    ids = np.asarray([i for i in range(model.ngeom) if "_sole_" in model.geom(i).name], dtype=np.int32)
    if len(ids) == 0 or not np.all(model.geom_type[ids] == mujoco.mjtGeom.mjGEOM_CAPSULE):
        raise ValueError("Expected the existing K1 capsule sole geometry")
    return ids, model.geom_size[ids, 0].copy(), model.geom_size[ids, 1].copy()


def foot_min_height(model, data):
    """Lowest exact sole surface z; caller must update forward kinematics."""
    ids, radius, half_length = sole_geometry(model)
    return float(np.min(data.geom_xpos[ids, 2] - np.abs(data.geom_xmat[ids, 8]) * half_length - radius))
