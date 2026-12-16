"""The two independent handstand training modes."""

from dataclasses import dataclass
from pathlib import Path

from handstand_walk.k1.robot import JOINT_NAMES

ASSETS = Path(__file__).with_name("assets")
ROBUST_ARM_ARMATURE = (0.005, 0.012)
SUPPORT_BODIES = (
    "left_hand_link",
    "left_hand_end_ball",
    "right_hand_link",
    "right_hand_end_ball",
    "left_foot_link",
    "right_foot_link",
)
EE_BODIES = ("left_foot_link", "right_foot_link", "left_hand_end_ball", "right_hand_end_ball")
ACTOR_TERMS = (
    "command",
    "motion_anchor_ori_b",
    "base_ang_vel",
    "joint_pos",
    "joint_vel",
    "actions",
    "projected_gravity",
)
ACTOR_FIELDS = tuple(zip(ACTOR_TERMS, (44, 6, 3, 22, 22, 22, 3), strict=True))
CRITIC_FIELDS = (
    ("command", 44),
    ("motion_anchor_pos_b", 3),
    ("motion_anchor_ori_b", 6),
    ("body_pos", 75),
    ("body_ori", 150),
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("joint_pos", 22),
    ("joint_vel", 22),
    ("actions", 22),
    ("projected_gravity", 3),
    ("foot_height", 2),
)


@dataclass(frozen=True)
class Solver:
    njmax: int = 250
    nconmax: int = 35
    integrator: str = "implicitfast"
    cone: str = "pyramidal"
    iterations: int = 10
    ls_iterations: int = 20
    ccd_iterations: int = 50
    tolerance: float = 1e-8
    use_mujoco_contacts: bool = True
    use_cuda_graph: bool = True
    warn_overflow: bool = False


@dataclass(frozen=True)
class HandstandConfig:
    task: str
    num_envs: int = 4096
    seed: int = 42
    device: str = "cuda:0"
    evaluation: bool = False
    fixed_velocity_command: tuple[float, float, float] | None = None
    # Share of all training resets that start uniformly in the come-down (frames 2200 to the end).
    come_down_start_share: float = 0.0
    # Training only: (first frame, last frame, weight) multiplying the sampling probability of the bins
    # whose centers lie in that frame range. Empty means no reweighting.
    start_frame_weight: tuple = ()
    # Evaluation only: begin the reference at this frame instead of the standing start at frame 0.
    eval_start_frame: int = 0
    solver = Solver()

    def __post_init__(self):
        if self.task not in ("hold", "walk") or self.num_envs < 1:
            raise ValueError("Choose hold or walk and a positive environment count")
        if self.fixed_velocity_command is not None and not (self.walk and self.evaluation):
            raise ValueError("Fixed commands require walk evaluation")
        if not 0.0 <= self.come_down_start_share <= 1.0 or (self.walk and self.come_down_start_share):
            raise ValueError("The come-down start share is a hold fraction in [0, 1]")
        if self.start_frame_weight and (
            len(self.start_frame_weight) != 3
            or self.start_frame_weight[0] > self.start_frame_weight[1]
            or self.start_frame_weight[2] <= 0
            or self.walk
            or self.evaluation
        ):
            raise ValueError("A start frame weight is (first, last, positive weight) for hold training")
        if self.eval_start_frame < 0 or (self.eval_start_frame and (self.walk or not self.evaluation)):
            raise ValueError("A start frame is a nonnegative hold evaluation option")

    @property
    def walk(self):
        return self.task == "walk"

    @property
    def motion_file(self):
        return ASSETS / ("hold_static_travel.npz" if self.walk else "entry_travel.npz")

    @property
    def episode_seconds(self):
        return 20.0 if self.walk else 10.0

    @property
    def actor_dim(self):
        return 125 if self.walk else 122

    critic_dim = 355


def observation_contract(experiment):

    actor = list(ACTOR_FIELDS)
    critic = list(CRITIC_FIELDS)
    if experiment.walk:
        actor.append(("velocity_command", 3))
        critic = [field for field in critic if field[0] != "motion_anchor_pos_b"]
        critic.append(("velocity_command", 3))
    return {
        "actor_fields": actor,
        "critic_fields": critic,
        "actor": sum(width for _, width in actor),
        "critic": sum(width for _, width in critic),
        "joint_names": list(JOINT_NAMES),
        "action": 22,
        "quaternion": "xyzw",
    }
