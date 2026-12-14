"""Startup inertia, friction and encoder randomization.

Adapted from mjlab (licenses/mjlab_Apache-2.0.txt).
"""

import torch


def randomize_body_inertial_properties(
    model,
    body_ids,
    *,
    mass_width,
    trunk_mask,
    trunk_com_range=0.05,
    body_com_range=0.025,
    trunk_override_range=None,
    device="cpu",
):
    """Scale body mass/inertia and shift COM in-place on a Newton model."""
    import warp as wp

    mass, inverse_mass = wp.to_torch(model.body_mass), wp.to_torch(model.body_inv_mass)
    inertia, inverse_inertia = wp.to_torch(model.body_inertia), wp.to_torch(model.body_inv_inertia)
    com = wp.to_torch(model.body_com)
    default_com = com[body_ids].clone()
    n = len(body_ids)
    scale = torch.exp(2 * (2 * torch.rand(n, device=device) - 1) * mass_width)
    mass[body_ids] *= scale
    inverse_mass[body_ids] /= scale
    inertia[body_ids] *= scale[:, None, None]
    inverse_inertia[body_ids] /= scale[:, None, None]
    shift = (2 * torch.rand(n, 3, device=device) - 1) * torch.where(
        trunk_mask, trunk_com_range, body_com_range
    )[:, None]
    com[body_ids] += shift
    if trunk_override_range is not None:
        com[body_ids[trunk_mask]] = (
            default_com[trunk_mask]
            + (2 * torch.rand(int(trunk_mask.sum()), 3, device=device) - 1) * trunk_override_range
        )


def randomize_shape_friction(
    model,
    shape_ids,
    foot_mask,
    num_envs,
    *,
    body_mu_range=(0.3, 0.6),
    foot_mu_range=(0.75, 1.25),
    device="cpu",
):
    """Randomize per-env body and foot friction coefficients in-place on a Newton model."""
    import warp as wp

    world = wp.to_torch(model.shape_world).long()[shape_ids]
    body_lo, body_hi = body_mu_range
    foot_lo, foot_hi = foot_mu_range
    body_mu = body_lo + (body_hi - body_lo) * torch.rand(num_envs, device=device)
    # shared_random=True in the reference: one draw for BOTH feet per environment.
    foot_mu = (foot_lo + (foot_hi - foot_lo) * torch.rand(num_envs, device=device))[world]
    wp.to_torch(model.shape_material_mu)[shape_ids] = torch.where(foot_mask, foot_mu, body_mu[world])


def randomize_startup(env):
    from newton import ModelFlags

    model = env.sim.physics_manager.get_model()
    # Preserve the two gain draws before the bias. The motor controller uses fixed gains.
    torch.rand(env.num_envs, 22, device=env.device)
    torch.rand(env.num_envs, 22, device=env.device)
    env.encoder_bias[:] = 0.03 * torch.rand_like(env.encoder_bias) - 0.015
    robot_body_ids = torch.tensor(
        [i for i, name in enumerate(model.body_label) if "/Robot/" in name], device=env.device
    )
    names = [model.body_label[i].rsplit("/", 1)[-1] for i in robot_body_ids.tolist()]
    trunk = torch.tensor([n == "Trunk" for n in names], device=env.device)
    randomize_body_inertial_properties(
        model,
        robot_body_ids,
        mass_width=0.1,
        trunk_mask=trunk,
        trunk_override_range=0.02,
        device=env.device,
    )

    flags = model.shape_flags.numpy()
    shape_ids = torch.tensor(
        [i for i, name in enumerate(model.shape_label) if flags[i] & 2 and "/Robot/" in name],
        device=env.device,
    )
    soles = torch.tensor(
        [
            "_sole_" in model.shape_label[i] or "_foot_ball" in model.shape_label[i]
            for i in shape_ids.tolist()
        ],
        device=env.device,
    )
    randomize_shape_friction(
        model,
        shape_ids,
        soles,
        env.num_envs,
        body_mu_range=(0.2, 0.6),
        foot_mu_range=(0.4, 1.25),
        device=env.device,
    )
    env.sim.physics_manager.add_model_change(
        ModelFlags.BODY_INERTIAL_PROPERTIES | ModelFlags.SHAPE_PROPERTIES
    )
