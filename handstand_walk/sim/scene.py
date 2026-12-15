"""Isaac Lab 3.0 configuration, Newton MuJoCo-Warp only."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ..actuation.isaac import make_actuator_cfg
from ..k1 import robot


def newton_physics(solver):
    options = asdict(solver)
    use_graph = options.pop("use_cuda_graph")
    options.pop("warn_overflow")  # applied to the compiled solver model in HandstandEnv
    return NewtonCfg(solver_cfg=MJWarpSolverCfg(**options), use_cuda_graph=use_graph)


@configclass
class K1SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim.GroundPlaneCfg(
            physics_material=sim.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.6)
        ),
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim.UsdFileCfg(usd_path=""),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.5125),
            joint_pos=dict(zip(robot.JOINT_NAMES, robot.HOME_POSITION, strict=True)),
        ),
        joint_ordering=robot.JOINT_NAMES,
        actuators={"body": make_actuator_cfg()},
        soft_joint_pos_limit_factor=0.9,
    )


def converted_robot_path():
    conversion_dir = Path(os.environ.get("K1_USD_DIR", "runtime/k1_usd"))
    conversion = json.loads((conversion_dir / "conversion.json").read_text())
    if conversion["source_sha256"] != hashlib.sha256(robot.ASSET_PATH.read_bytes()).hexdigest():
        raise RuntimeError("K1 MJCF changed after USD conversion; run python -m handstand_walk.sim.convert")
    return str((conversion_dir / conversion["usd_path"]).resolve(strict=True))


def make_env_cfg(experiment):
    import isaaclab.sim as sim_utils
    from isaaclab.utils import configclass

    @configclass
    class HandstandSceneCfg(K1SceneCfg):
        ground_contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=0, filter_shape_prim_expr=["/World/ground/.*"]
        )

    @configclass
    class HandstandEnvCfg(DirectRLEnvCfg):
        decimation = 4
        episode_length_s = experiment.episode_seconds
        action_space = 22
        observation_space = {"policy": experiment.actor_dim, "critic": experiment.critic_dim}
        state_space = 0
        compute_final_obs = True
        sim = sim_utils.SimulationCfg(dt=0.005, render_interval=4, physics=newton_physics(experiment.solver))
        scene = HandstandSceneCfg(
            num_envs=experiment.num_envs, env_spacing=2.0, replicate_physics=True, lazy_sensor_update=False
        )

    cfg = HandstandEnvCfg()
    cfg.scene.robot.spawn.usd_path = converted_robot_path()
    cfg.sim.device = experiment.device
    cfg.seed = experiment.seed
    return cfg
