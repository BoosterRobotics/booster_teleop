"""Runtime contract for BoosterTeleop-multimodal-261120, without model sidecars."""
from types import SimpleNamespace

import numpy as np

from booster_deploy.robots.t2_contract import (
    CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS_CONTROL, POLICY_JOINT_NAMES,
)
from booster_deploy.utils.actuator_profiles import apply_t2_actuator_profile

MODEL_PATH = "booster_deploy/assets/models/BoosterTeleop-multimodal-261120.onnx"
ACTUATOR_PROFILE = "joint_config_release_1010"
ACTION_SCALE_FACTOR = 0.25
CLIP_ACTIONS = 10.0
SKELETON_SHA256 = "1ab3cfc9bd3892d07fa643f16f4fe1d44f5db9fa99be981635990f765fbfa58c"
SMPL_LAYOUT = "joints720_root6d60_wrist6d120"


def configure_robot(robot):
    apply_t2_actuator_profile(robot, ACTUATOR_PROFILE)
    positions = dict(zip(CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS_CONTROL))
    robot.default_joint_pos = [positions[name] for name in robot.joint_names]
    robot.action_scale_factor = ACTION_SCALE_FACTOR


def validate_robot_contract(robot):
    """Reject incompatible joint ordering, nominal pose, PD, scale or effort limits."""
    if tuple(robot.cfg.sim_joint_names) != POLICY_JOINT_NAMES:
        raise ValueError("Multimodal policy joint order differs from runtime")
    expected = SimpleNamespace(joint_names=CONTROL_JOINT_NAMES)
    apply_t2_actuator_profile(expected, ACTUATOR_PROFILE)
    positions = dict(zip(CONTROL_JOINT_NAMES, DEFAULT_JOINT_POS_CONTROL))
    order = robot.data.real2sim_joint_indexes
    actual = robot.default_joint_pos[order].detach().cpu().numpy()
    if not np.allclose(actual, [positions[name] for name in POLICY_JOINT_NAMES], rtol=1e-5, atol=1e-6):
        raise ValueError("Multimodal default pose differs from runtime")
    for field in ("joint_stiffness", "joint_damping", "effort_limit"):
        values = dict(zip(CONTROL_JOINT_NAMES, getattr(expected, field)))
        actual = getattr(robot.cfg, field)
        if not np.allclose(actual, [values[name] for name in robot.cfg.joint_names], rtol=1e-5, atol=1e-6):
            raise ValueError(f"Multimodal {field} differs from runtime")
    scales = dict(zip(CONTROL_JOINT_NAMES,
                      ACTION_SCALE_FACTOR * np.asarray(expected.effort_limit) / expected.joint_stiffness))
    actual = robot.action_scale[order].detach().cpu().numpy()
    if not np.allclose(actual, [scales[name] for name in POLICY_JOINT_NAMES], rtol=1e-5, atol=1e-6):
        raise ValueError("Multimodal action scale differs from runtime")
