"""Small, dependency-free geometry primitives for the shared motion schema."""

from __future__ import annotations

import numpy as np

from .schema import CanonicalHumanFrame, SkeletonSpec


def _normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1.0e-12):
        raise ValueError("zero-norm quaternion")
    return q / norm


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = _normalize(a), _normalize(b)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def quat_inv(q: np.ndarray) -> np.ndarray:
    q = _normalize(q)
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(_normalize(q), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), axis=-1).reshape(np.shape(w) + (3, 3))


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    v = np.asarray(axis_angle, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / theta.clip(1.0e-12)
    x, y, z = np.moveaxis(axis, -1, 0)
    c, s = np.cos(theta[..., 0]), np.sin(theta[..., 0])
    one = 1.0 - c
    return np.stack((c + x*x*one, x*y*one-z*s, x*z*one+y*s,
                     y*x*one+z*s, c+y*y*one, y*z*one-x*s,
                     z*x*one-y*s, z*y*one+x*s, c+z*z*one), axis=-1).reshape(v.shape[:-1] + (3, 3))


def matrix_to_6d(matrix: np.ndarray) -> np.ndarray:
    """Return first two columns flattened by rows: ``[r00,r01,r10,...]``."""
    m = np.asarray(matrix)
    return m[..., :, :2].reshape(m.shape[:-2] + (6,))


def fk_local_rotations(local_rot: np.ndarray, skeleton: SkeletonSpec) -> np.ndarray:
    """Forward-kinematics joint locations from explicit local rotations."""
    local_rot = np.asarray(local_rot, dtype=np.float64)
    if local_rot.shape != (24, 3, 3):
        raise ValueError(f"local_rot must have shape (24, 3, 3), got {local_rot.shape}")
    world_rot = np.empty_like(local_rot)
    joints = np.empty((24, 3), dtype=np.float64)
    for i, parent in enumerate(skeleton.parents):
        if parent < 0:
            world_rot[i] = local_rot[i]
            joints[i] = skeleton.rest_offsets[i]
        else:
            world_rot[i] = world_rot[parent] @ local_rot[i]
            joints[i] = joints[parent] + world_rot[parent] @ skeleton.rest_offsets[i]
    return joints


def canonicalize_smpl_frame(joints: np.ndarray, root_quat_w: np.ndarray,
                            wrist_local_rot: np.ndarray) -> CanonicalHumanFrame:
    """Canonicalize world-oriented SMPL positions into the root-local frame."""
    joints = np.asarray(joints, dtype=np.float32)
    if joints.shape != (24, 3):
        raise ValueError("SMPL joints must have shape (24, 3)")
    root_rot = quat_to_matrix(root_quat_w)
    joints_local = (joints - joints[0]) @ root_rot
    return CanonicalHumanFrame(joints_local=joints_local, root_quat_w=root_quat_w,
                               wrist_local_rot=wrist_local_rot)


def canonicalize_pico_frame(local_rot: np.ndarray, root_quat_w: np.ndarray,
                            skeleton: SkeletonSpec) -> CanonicalHumanFrame:
    """Convert PICO local rotations to the same frame.

    A measured ``SkeletonSpec`` is mandatory; no guessed human bone lengths are
    used.  The wrist indices follow the SMPL24 convention (20, 21).
    """
    local_rot = np.asarray(local_rot, dtype=np.float64)
    # FK starts at the canonical root and descendants are expressed relative to
    # it; the root's world orientation belongs only in root_quat_w.
    local = local_rot.copy()
    local[0] = np.eye(3)
    joints = fk_local_rotations(local, skeleton).astype(np.float32)
    return CanonicalHumanFrame(joints_local=joints - joints[0], root_quat_w=root_quat_w,
                               wrist_local_rot=local_rot[[20, 21]].astype(np.float32))


def pack_smpl_future(frames: list[CanonicalHumanFrame] | tuple[CanonicalHumanFrame, ...],
                     robot_trunk_quat_now: np.ndarray) -> np.ndarray:
    """Pack 10 frames as ``[720 joints | 60 root6d | 120 wrists6d]``."""
    if len(frames) != 10:
        raise ValueError(f"future window must contain exactly 10 frames, got {len(frames)}")
    anchor = np.asarray(robot_trunk_quat_now, dtype=np.float64)
    anchor_inv = quat_inv(anchor)
    joints = np.concatenate([f.joints_local.reshape(-1) for f in frames])
    roots = np.concatenate([matrix_to_6d(quat_to_matrix(quat_mul(anchor_inv, f.root_quat_w))).reshape(-1) for f in frames])
    wrists = np.concatenate([matrix_to_6d(f.wrist_local_rot).reshape(-1) for f in frames])
    result = np.concatenate((joints, roots, wrists)).astype(np.float32)
    if result.shape != (900,) or not np.isfinite(result).all():
        raise RuntimeError("packed SMPL feature is not finite 900D")
    return result

