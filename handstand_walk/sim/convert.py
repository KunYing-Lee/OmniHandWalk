"""Convert the K1 MJCF with Isaac Lab's official standalone MJCF importer.

Requires Linux Isaac Lab 3 and the optional ``isaacsim-asset-isolated`` wheel.
The result is audited for K1 joints and foot collision geometry. Adapted from
K1 reference, scripts/convert_k1.py.
"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
    from pxr import Usd, UsdPhysics

    from handstand_walk.k1.robot import ASSET_PATH
    from handstand_walk.k1.robot import JOINT_NAMES as joint_names

    converter = MjcfConverter(
        MjcfConverterCfg(
            asset_path=str(ASSET_PATH),
            usd_dir=str(args.output.resolve()),
            force_usd_conversion=True,
            self_collision=True,
            fix_base=False,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            import_physics_scene=False,
            robot_type="Humanoid",
        )
    )
    stage = Usd.Stage.Open(converter.usd_path)
    if not stage:
        raise RuntimeError("Official converter did not produce a readable USD stage")
    # The importer instances repeated visual/collision meshes. Physics material
    # overrides cannot be authored inside an instance proxy; deinstance only
    # colliding mesh instances, keeping referenced geometry bytes shared.
    for prim in list(stage.Traverse()):
        if prim.IsInstance() and any(
            child.HasAPI(UsdPhysics.CollisionAPI)
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
        ):
            prim.SetInstanceable(False)
    stage.GetRootLayer().Save()
    joints = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
    missing = set(joint_names) - {prim.GetName() for prim in joints}
    if missing or len(joints) != len(joint_names):
        raise RuntimeError(
            f"Expected {len(joint_names)} K1 revolute joints, got {len(joints)}; missing {sorted(missing)}"
        )
    roots = [
        prim
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        or prim.HasAPI("NewtonArticulationRootAPI")
        or prim.HasAPI("PhysicsArticulationRootAPI")
    ]
    if not roots:
        raise RuntimeError("Converted K1 has no articulation root")
    geoms = [
        prim
        for prim in stage.Traverse()
        if prim.HasAPI(UsdPhysics.CollisionAPI)
        or prim.HasAPI("NewtonCollisionAPI")
        or prim.HasAPI("PhysicsCollisionAPI")
    ]
    for side in ("left", "right"):
        if not any(f"{side}_foot_ball" in str(prim.GetPath()) for prim in geoms):
            raise RuntimeError(f"Converted asset lost {side} convex foot-ball collider")
        if len([p for p in geoms if f"{side}_sole_" in str(p.GetPath())]) != 7:
            raise RuntimeError(f"Converted asset lost one of {side}'s seven sole capsules")
    result = {
        # The official importer may number output directories; record its actual
        # result relative to this report so the asset is portable across hosts.
        "usd_path": str(Path(converter.usd_path).resolve().relative_to(args.output.resolve())),
        "source_sha256": hashlib.sha256(ASSET_PATH.read_bytes()).hexdigest(),
        "joint_names": [prim.GetName() for prim in joints],
        "articulation_roots": [str(prim.GetPath()) for prim in roots],
        "collision_paths": [str(prim.GetPath()) for prim in geoms],
        "contact_attribute_audit": {
            str(prim.GetPath()): {
                attr.GetName(): str(attr.Get())
                for attr in prim.GetAttributes()
                if any(
                    term in attr.GetName().lower()
                    for term in ("friction", "solref", "solimp", "contype", "conaffinity")
                )
            }
            for prim in geoms
        },
    }
    (args.output / "conversion.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
