"""Z-only tracking termination conditions, adapted from mjlab.

See licenses/mjlab_Apache-2.0.txt.
"""

from .quat import quat_apply_inverse


def tracking_termination_terms(
    command,
    ee_body_ids,
    *,
    loose=False,
    anchor_pos_threshold=None,
    anchor_ori_threshold=None,
    ee_body_pos_threshold=None,
):
    """Compute z-only tracking termination flags for anchor and end-effectors."""
    pos_thresh = anchor_pos_threshold if anchor_pos_threshold is not None else (0.5 if loose else 0.25)
    ori_thresh = anchor_ori_threshold if anchor_ori_threshold is not None else (1.6 if loose else 0.8)
    ee_thresh = ee_body_pos_threshold if ee_body_pos_threshold is not None else (0.6 if loose else 0.25)
    gravity = command.anchor_pos_w.new_tensor((0.0, 0.0, -1.0))
    ref_g = quat_apply_inverse(command.anchor_quat_w, gravity)
    actual_g = quat_apply_inverse(command.robot_anchor_quat_w, gravity)
    return {
        "anchor_pos": (command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]).abs() > pos_thresh,
        "anchor_ori": (ref_g[:, 2] - actual_g[:, 2]).abs() > ori_thresh,
        "ee_body_pos": (
            (
                command.body_pos_relative_w[:, ee_body_ids, 2] - command.robot_body_pos_w[:, ee_body_ids, 2]
            ).abs()
            > ee_thresh
        ).any(-1),
    }


def termination_terms(env):
    terms = tracking_termination_terms(env.command, env.command_ee_ids, loose=not env.experiment.walk)
    terms["illegal_ground_contact"] = (env.contact_state.found[:, env.illegal_body_ids] > 0).any(-1)
    return terms
