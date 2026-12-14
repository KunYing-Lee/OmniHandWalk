"""Policy joint order, SI units and the handstand controller gains."""

from pathlib import Path
from types import SimpleNamespace

import yaml

ASSET_PATH = Path(__file__).with_name("assets") / "k1.xml"
_table = yaml.safe_load(Path(__file__).with_name("joints.yaml").read_text())
JOINTS = tuple(SimpleNamespace(**row) for row in _table["joints"])
GEOMETRY = SimpleNamespace(**_table["parallel_ankle"])
JOINT_NAMES = tuple(j.name for j in JOINTS)
HOME_POSITION = tuple(j.home for j in JOINTS)
TORQUE_LIMIT = tuple(j.effort for j in JOINTS)
VELOCITY_LIMIT = tuple(j.velocity for j in JOINTS)
MOTOR_TRAVEL = tuple(j.hardware_travel for j in JOINTS)
MOTOR_BOUNDS = tuple(
    tuple(_table["motor_limit_ratio"] * x for x in travel) if travel else None for travel in MOTOR_TRAVEL
)
MASSLESS_FIXED_BODY_NAMES = ("left_hand_end_ball", "right_hand_end_ball")
KP = (4.0, 4.0) + (20.0,) * 8 + (80.0, 80.0, 80.0, 80.0, 50.0, 50.0) * 2
KD = (0.25, 0.25) + (2.0,) * 8 + (4.0, 4.0, 4.0, 4.0, 2.0, 2.0) * 2
EFFORT_LIMIT = TORQUE_LIMIT
SPEED_LIMIT = VELOCITY_LIMIT
ACTION_SCALE = tuple(
    (0.5 if 2 <= i < 10 else 0.25) * t / p for i, (t, p) in enumerate(zip(EFFORT_LIMIT, KP, strict=True))
)


def target_bounds(index):
    lo, hi = JOINTS[index].deploy_command_limits
    motor = MOTOR_BOUNDS[index]
    return (max(lo, motor[0]), min(hi, motor[1])) if motor else (lo, hi)
