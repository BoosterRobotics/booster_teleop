"""Recording conversions using the shared teleoperation T2 contract."""

from __future__ import annotations

import numpy as np

from booster_deploy.robots.t2_contract import (
    CONTROL_JOINT_NAMES,
    DEFAULT_JOINT_POS_CONTROL as _DEFAULT_JOINT_POS_CONTROL,
    POLICY_JOINT_NAMES,
)

EG2_COLLECTION_RATE_HZ = 50.0

HAND_JOINT_NAMES = {
    "left": (
        "left_thumb_proximal_joint",
        "left_thumb_metacarpal_joint",
        "left_index_proximal_joint",
        "left_middle_proximal_joint",
        "left_ring_proximal_joint",
        "left_pinky_proximal_joint",
    ),
    "right": (
        "right_thumb_proximal_joint",
        "right_thumb_metacarpal_joint",
        "right_index_proximal_joint",
        "right_middle_proximal_joint",
        "right_ring_proximal_joint",
        "right_pinky_proximal_joint",
    ),
}

DEFAULT_JOINT_POS_CONTROL = np.asarray(
    _DEFAULT_JOINT_POS_CONTROL,
    dtype=np.float32,
)

CONTROL_TO_POLICY = np.asarray(
    [CONTROL_JOINT_NAMES.index(name) for name in POLICY_JOINT_NAMES], dtype=np.int64
)


def _finite_vector(value: np.ndarray, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(
            f"{name} must contain {size} finite values, got {result.shape}"
        )
    return result


def yaw_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _finite_vector(quaternion, 4, "quaternion")
    quaternion /= max(float(np.linalg.norm(quaternion)), 1.0e-12)
    w, x, y, z = quaternion
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = yaw * 0.5
    return np.asarray((np.cos(half), 0.0, 0.0, np.sin(half)), dtype=np.float32)


def rotation_6d_from_quat_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = _finite_vector(quaternion, 4, "quaternion")
    quaternion /= max(float(np.linalg.norm(quaternion)), 1.0e-12)
    w, x, y, z = quaternion
    matrix = np.asarray(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dtype=np.float32,
    ).reshape(3, 3)
    return matrix[:, :2].reshape(6)


def make_state_row(
    *,
    base_ang_vel: np.ndarray,
    joint_pos_control: np.ndarray,
    joint_vel_control: np.ndarray,
    root_quat_canonical_wxyz: np.ndarray,
) -> np.ndarray:
    """Build the exact 71D T2 collection state in policy joint order."""

    joint_pos = _finite_vector(joint_pos_control, 31, "joint_pos_control")[
        CONTROL_TO_POLICY
    ]
    joint_vel = _finite_vector(joint_vel_control, 31, "joint_vel_control")[
        CONTROL_TO_POLICY
    ]
    default_pos = DEFAULT_JOINT_POS_CONTROL[CONTROL_TO_POLICY]
    orientation = rotation_6d_from_quat_wxyz(root_quat_canonical_wxyz)
    angular_velocity = _finite_vector(base_ang_vel, 3, "base_ang_vel")
    row = np.concatenate(
        (joint_pos - default_pos, joint_vel, orientation, angular_velocity)
    )
    return _finite_vector(row, 71, "T2 collection state")
