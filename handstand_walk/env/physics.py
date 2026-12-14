"""Newton model bindings preserving MJCF contacts and reference motor physics."""

import torch

CONTACT_PARAMETERS = {
    "ground": ((0.6, 0.005, 0.0001), 1, 3, (0.02, 1.0), (0.9, 0.95, 0.001, 0.5, 2.0)),
    "sole": ((0.6, 0.005, 0.0001), 2, 3, (0.02, 1.0), (0.9, 0.95, 0.001, 0.5, 2.0)),
    "foot_ball": ((0.3, 0.05, 0.02), 3, 6, (0.055, 0.14), (0.85, 0.95, 0.001, 0.5, 2.0)),
}


def collision_builder_scope():
    """Apply the K1 unchanged ground/sole contracts without introducing a ball asset."""
    import mujoco
    import warp as wp
    from isaaclab_newton.cloner import newton_builder_world_hook

    from handstand_walk.k1.robot import ASSET_PATH, JOINT_NAMES, MASSLESS_FIXED_BODY_NAMES

    source = mujoco.MjModel.from_xml_path(str(ASSET_PATH))
    limits = {n: (tuple(source.joint(n).solref), tuple(source.joint(n).solimp)) for n in JOINT_NAMES}
    previous_shapes, previous_joints = 0, 0
    global_ground = []

    def apply(builder, world, position, orientation):
        nonlocal previous_shapes, previous_joints, global_ground
        for i in range(previous_joints, builder.joint_count):
            name = builder.joint_label[i].rsplit("/", 1)[-1]
            if name in limits:
                index = builder.joint_qd_start[i]
                builder.custom_attributes["mujoco:solreflimit"].values[index] = limits[name][0]
                builder.custom_attributes["mujoco:solreflimit_mode"].values[index] = 1
                builder.custom_attributes["mujoco:solimplimit"].values[index] = limits[name][1]
        previous_joints = builder.joint_count
        fresh = [i for i in range(previous_shapes, builder.shape_count) if builder.shape_flags[i] & 2]
        previous_shapes = builder.shape_count
        if world == 0:
            global_ground = [
                i
                for i in fresh
                if builder.shape_label[i].startswith("/World/ground") and builder.shape_world[i] == -1
            ]
        ground = global_ground + [
            i
            for i in fresh
            if builder.shape_label[i].startswith("/World/ground") and builder.shape_world[i] == world
        ]
        bodies = [i for i in fresh if "/Robot/" in builder.shape_label[i]]
        hulls = [i for i in bodies if "_foot_ball" in builder.shape_label[i]]
        soles = [i for i in bodies if "_sole_" in builder.shape_label[i]]
        if len(hulls) != 2 or len(soles) != 14 or not ground:
            raise RuntimeError(f"Unexpected foot/ground shape layout in world {world}")
        for i in fresh:
            kind = "foot_ball" if i in hulls else "sole" if i in soles else "ground"
            friction, priority, condim, solref, solimp = CONTACT_PARAMETERS[kind]
            (
                builder.shape_material_mu[i],
                builder.shape_material_mu_torsional[i],
                builder.shape_material_mu_rolling[i],
            ) = friction
            for key, value in {
                "mujoco:geom_priority": priority,
                "mujoco:condim": condim,
                "mujoco:solref": solref,
                "mujoco:geom_solimp": solimp,
                "mujoco:solref_mode": 1,
            }.items():
                builder.custom_attributes[key].values[i] = value
        massless = {
            builder.shape_body[i]
            for i in bodies
            if any(f"/{n}/" in builder.shape_label[i] for n in MASSLESS_FIXED_BODY_NAMES)
        }
        if len(massless) != 2:
            raise RuntimeError("Expected massless hand endpoint frames")
        for i in massless:
            builder.body_mass[i] = builder.body_inv_mass[i] = 0.0
            builder.body_inertia[i] = builder.body_inv_inertia[i] = wp.mat33(0.0)
        for hull in hulls:
            for other in bodies + ground:
                if hull != other:
                    builder.add_shape_collision_filter_pair(hull, other)

    return newton_builder_world_hook(apply)


class ContactState:
    """Count actual contact pairs, including zero-force contacts (mjlab `found`).

    Newton's force sensor cannot represent `found`: a pair may exist before its
    force becomes nonzero. Count the solver's exported contact records instead.
    """

    def __init__(self, env):
        import warp as wp

        self.env = env
        model = env.sim.physics_manager.get_model()
        self.contacts = env.sim.physics_manager.get_contacts()
        if self.contacts is None:
            raise RuntimeError("Handstand requires Newton contact reporting")
        shape_bodies = model.shape_body.numpy()
        body_names = [label.rsplit("/", 1)[-1] for label in model.body_label]
        # The explicit joint/body order remains independent of Newton import order.
        indices = {name: i for i, name in enumerate(env.robot.body_names)}
        self.shape_robot_body = torch.tensor(
            [
                indices[body_names[b]] if b >= 0 and "/Robot/" in model.shape_label[i] else -1
                for i, b in enumerate(shape_bodies)
            ],
            device=env.device,
        )
        self.shape_world = wp.to_torch(model.shape_world).long()
        self.shape_ground = torch.tensor(
            [s.startswith("/World/ground") for s in model.shape_label], device=env.device
        )
        self.contact_count = wp.to_torch(self.contacts.rigid_contact_count)
        self.shape0 = wp.to_torch(self.contacts.rigid_contact_shape0).long()
        self.shape1 = wp.to_torch(self.contacts.rigid_contact_shape1).long()
        self.contact_indices = torch.arange(self.shape0.numel(), device=env.device)
        self.found = torch.zeros(env.num_envs, len(indices), device=env.device)
        self.self_found = torch.zeros(env.num_envs, device=env.device)

    def update(self):
        import warp as wp

        # .long() allocates for int32 buffers, so read these mutable arrays each tick.
        a = wp.to_torch(self.contacts.rigid_contact_shape0).long()
        b = wp.to_torch(self.contacts.rigid_contact_shape1).long()
        valid = (self.contact_indices < self.contact_count[0]) & (a >= 0) & (b >= 0)
        a, b = a.clamp_min(0), b.clamp_min(0)
        ba, bb = self.shape_robot_body[a], self.shape_robot_body[b]
        ground_a, ground_b = self.shape_ground[a], self.shape_ground[b]
        robot_body = torch.where(ground_a, bb, ba)
        robot_shape = torch.where(ground_a, b, a)
        on_ground = valid & (ground_a | ground_b) & (robot_body >= 0)
        flat = self.shape_world[robot_shape].clamp_min(0) * self.found.shape[1] + robot_body.clamp_min(0)
        self.found.zero_()
        self.found.view(-1).scatter_add_(0, flat, on_ground.float())
        self.self_found.zero_()
        self.self_found.scatter_add_(
            0, self.shape_world[a].clamp_min(0), (valid & (ba >= 0) & (bb >= 0)).float()
        )
