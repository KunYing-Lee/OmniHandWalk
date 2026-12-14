"""Analytic linkage Jacobian and coupled torque allocation for the two ankles."""

import torch

from handstand_walk.k1.robot import GEOMETRY

from .law import torque_bounds


def solve_pair(matrix, value, *, check=True):
    """Exact batched 2x2 solve, without a CUDA-synchronizing linalg dispatch."""
    a, b = matrix[..., 0, 0], matrix[..., 0, 1]
    c, d = matrix[..., 1, 0], matrix[..., 1, 1]
    det = a * d - b * c
    if check:
        torch._assert_async(
            (torch.isfinite(det) & (det.abs() > 1e-14)).all(), "Singular parallel ankle Jacobian"
        )
    return (
        torch.stack((d * value[..., 0] - b * value[..., 1], a * value[..., 1] - c * value[..., 0]), -1)
        / det[..., None]
    )


JACOBIAN_BOX_LO, JACOBIAN_BOX_HI = zip(*GEOMETRY.jacobian_box)
JACOBIAN_GAIN_LIMIT = GEOMETRY.jacobian_gain_limit  # Numerical guard, not a hardware torque/angle limit.


class ParallelAnkle:
    def __init__(self, device, dtype):
        self.serial_torque_limit = GEOMETRY.serial_torque_limit
        self.projection_low = torch.tensor(JACOBIAN_BOX_LO, device=device, dtype=dtype)
        self.projection_high = torch.tensor(JACOBIAN_BOX_HI, device=device, dtype=dtype)
        self.axis = torch.tensor(GEOMETRY.crank_axis_origins, device=device, dtype=dtype) - torch.tensor(
            GEOMETRY.ankle_shift, device=device, dtype=dtype
        )
        self.serial_zero = torch.tensor(GEOMETRY.serial_zero_position, device=device, dtype=dtype)
        self.length = torch.tensor(GEOMETRY.link_lengths, device=device, dtype=dtype)
        self.lateral = torch.tensor(
            [GEOMETRY.heel_in_foot[1] + sign * 0.5 * GEOMETRY.heel_width for sign in (1, -1)],
            device=device,
            dtype=dtype,
        )
        self.motor_zero = torch.tensor(GEOMETRY.motor_zero, device=device, dtype=dtype)
        self.mirror = torch.tensor(GEOMETRY.mirror, device=device, dtype=torch.long)
        self.radius = GEOMETRY.crank_radius
        self.peak = torch.tensor(GEOMETRY.peak, device=device, dtype=dtype)
        self.vmax = torch.tensor(GEOMETRY.vmax, device=device, dtype=dtype)
        self.vknee = torch.tensor(GEOMETRY.vknee, device=device, dtype=dtype)
        self.wire_cap = torch.tensor(GEOMETRY.wire_cap, device=device, dtype=dtype)

    def _heel(self, serial, foot):
        mirror = 1 - 2 * self.mirror[foot]
        orientation = serial - self.serial_zero[foot]
        p, r = orientation[..., 0, None], orientation[..., 1, None] * mirror[..., None]
        cp, sp, cr, sr = p.cos(), p.sin(), r.cos(), r.sin()
        yy, zz = (
            cr * self.lateral - sr * GEOMETRY.heel_in_foot[2],
            sr * self.lateral + cr * GEOMETRY.heel_in_foot[2],
        )
        heel = torch.stack(
            (cp * GEOMETRY.heel_in_foot[0] + sp * zz, yy, -sp * GEOMETRY.heel_in_foot[0] + cp * zz), -1
        )
        dp = torch.stack(
            (
                -sp * GEOMETRY.heel_in_foot[0] + cp * zz,
                torch.zeros_like(yy),
                -cp * GEOMETRY.heel_in_foot[0] - sp * zz,
            ),
            -1,
        )
        dr = torch.stack((sp * yy, -zz, cp * yy), -1) * mirror[..., None, None]
        return heel, dp, dr

    def _inverse_data(self, heel, *, interior=False):
        vector = self.axis - heel
        x, z = vector[..., 0], vector[..., 2]
        projection = (self.length.square() - self.radius**2 - vector.square().sum(-1)) / (2 * self.radius)
        xz = x.square() + z.square()
        radicand = xz - projection.square()
        tolerance = 1e-12 * xz.clamp_min(1.0)
        # IK admits a tangency, but its velocity Jacobian needs the strict interior.
        valid = (
            (xz > 1e-16)
            & (radicand > tolerance if interior else radicand >= -tolerance)
            & torch.isfinite(radicand)
        )
        root = radicand.clamp_min(0.0).sqrt()  # C++ discriminant roundoff tolerance.
        if GEOMETRY.ik_clockwise:
            root = -root
        raw = torch.atan2(projection * x + z * root, projection * z - x * root)
        return torch.remainder(raw - self.motor_zero + torch.pi, 2 * torch.pi) - torch.pi, valid.all(-1)

    def _closure(self, serial, motor, foot, geometry=None):
        heel, dp, dr = self._heel(serial, foot) if geometry is None else geometry
        theta = motor + self.motor_zero
        st, ct = theta.sin(), theta.cos()
        tip = self.axis + self.radius * torch.stack((st, torch.zeros_like(st), ct), -1)
        rod = tip - heel
        residual = (rod.square().sum(-1) - self.length.square()) / (2 * self.length)
        serial_derivative = -torch.stack(((rod * dp).sum(-1), (rod * dr).sum(-1)), -1) / self.length[:, None]
        motor_derivative = self.radius * (rod[..., 0] * ct - rod[..., 2] * st) / self.length
        return residual, serial_derivative, motor_derivative

    def jacobian_data(self, serial, foot=0):
        """Unchecked geometric probe: J, rod reachability, usable transmission.

        Invalid rows get a finite provisional denominator and are never used by
        torque(). This permits fixed-shape selection without CUDA asserts/syncs.
        """
        geometry = self._heel(serial, foot)
        motor, reachable = self._inverse_data(geometry[0])
        _, ds, dm = self._closure(serial, motor, foot, geometry)
        regular = dm.abs() > torch.finfo(serial.dtype).eps * self.radius
        matrix = -ds / torch.where(regular, dm, 1.0)[..., None]
        a, b, c, d = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 0], matrix[..., 1, 1]
        aa, bb, ab = a * a + c * c, b * b + d * d, a * b + c * d
        largest = 0.5 * (aa + bb + ((aa - bb).square() + 4 * ab.square()).sqrt())
        det = (a * d - b * c).abs()
        # lambda_max(J^T J)/abs(det(J)) = cond_2(J). Also bound both
        # forward and inverse gain; condition alone misses isotropic blow-up.
        usable = (
            reachable
            & regular.all(-1)
            & (det > 0)
            & torch.isfinite(matrix).all(dim=(-2, -1))
            & (largest <= JACOBIAN_GAIN_LIMIT * det)
            & (largest <= JACOBIAN_GAIN_LIMIT**2)
            & (det.square() >= largest / JACOBIAN_GAIN_LIMIT**2)
        )
        return matrix, reachable, usable

    def torque_jacobian(self, serial, foot=0, *, record=False):
        """Preserve usable measured J, otherwise use nearest point in a safe box.

        This is Euclidean projection onto a reachable subset, not projection onto
        the entire nonconvex linkage workspace. It changes only J's evaluation
        point. Evaluate both candidates together to keep a fixed CUDA work shape.
        """
        projected = serial.clamp(min=self.projection_low, max=self.projection_high)
        candidates = torch.stack((serial, projected), -2)
        matrices, _, usable = self.jacobian_data(
            candidates, torch.as_tensor(foot, device=serial.device)[..., None]
        )
        unreachable = ~usable[..., 0]
        if record:
            self.unreachable = unreachable
            self.jacobian_position = torch.where(unreachable[..., None], projected, serial)
        return torch.where(unreachable[..., None, None], matrices[..., 1, :, :], matrices[..., 0, :, :])

    def torque(self, target, position, velocity, kp, kd, scale, foot=0, *, record=True):
        """Host serial PD -> elementwise motor clamp -> serial delivered effort.

        This is the torque-command chain, not C++ position gain conversion.
        Inputs use CURRENT encoder-equivalent state; target may be delayed.
        Returns serial effort, motor effort, motor speed, and enclosing serial box.
        The box encloses the coupled motor-feasible parallelogram, not vice versa.
        """
        jacobian = self.torque_jacobian(position, foot, record=record)
        transpose = jacobian.transpose(-1, -2)
        motor_speed = (jacobian @ velocity[..., None])[..., 0]
        serial_pd = kp * (target - position) - kd * velocity
        requested = solve_pair(
            transpose, serial_pd.clamp(-self.serial_torque_limit, self.serial_torque_limit), check=False
        )

        lower, upper = torque_bounds(motor_speed, self.peak, self.vmax, self.vknee, scale, self.wire_cap)
        if record:
            self.motor_cap = upper
        motor_effort = requested.clamp(min=lower, max=upper)
        serial_effort = (transpose @ motor_effort[..., None])[..., 0]
        serial_bound = (transpose.abs() @ upper[..., None])[..., 0]
        return serial_effort, motor_effort, motor_speed, serial_bound
