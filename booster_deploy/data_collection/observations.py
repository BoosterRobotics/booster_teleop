"""Conversions shared by the exporter and collection checks."""

import numpy as np
from typing import Any
from .contract import CONTROL_TO_POLICY, make_state_row, yaw_quat_wxyz

FPS = 50.0


def _rpy_to_quat_wxyz(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    value = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float32,
    )
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def _state_row(
    state: dict[str, Any], initial_yaw_inverse: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    quat = _rpy_to_quat_wxyz(np.asarray(state["rpy"], dtype=np.float32))
    yaw = yaw_quat_wxyz(quat)
    if initial_yaw_inverse is None:
        initial_yaw_inverse = np.asarray(
            [yaw[0], -yaw[1], -yaw[2], -yaw[3]], dtype=np.float32
        )
    qw, qx, qy, qz = initial_yaw_inverse
    rw, rx, ry, rz = quat
    canonical = np.asarray(
        [
            qw * rw - qx * rx - qy * ry - qz * rz,
            qw * rx + qx * rw + qy * rz - qz * ry,
            qw * ry - qx * rz + qy * rw + qz * rx,
            qw * rz + qx * ry - qy * rx + qz * rw,
        ],
        dtype=np.float32,
    )
    canonical /= max(float(np.linalg.norm(canonical)), 1.0e-12)
    row = make_state_row(
        base_ang_vel=np.asarray(state["gyro"], dtype=np.float32),
        joint_pos_control=np.asarray(state["joint_pos_control"], dtype=np.float32),
        joint_vel_control=np.asarray(state["joint_vel_control"], dtype=np.float32),
        root_quat_canonical_wxyz=canonical,
    )
    return row, initial_yaw_inverse


def _wbc_row(policy: dict[str, Any]) -> np.ndarray:
    """Return the final controller action in policy joint order."""

    target = np.asarray(
        policy.get("action_control", policy["dof_target_control"]), dtype=np.float32
    ).reshape(31)
    target = target[CONTROL_TO_POLICY]
    if not np.all(np.isfinite(target)):
        raise ValueError("invalid final policy target")
    return target
