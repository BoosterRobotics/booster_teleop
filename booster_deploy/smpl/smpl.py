"""SMPL and PICO raw pose decoders."""

from __future__ import annotations

import numpy as np

from .geometry import axis_angle_to_matrix, quat_to_matrix


SMPL_WRIST_INDICES = (20, 21)


def decode_smpl_pose(record: dict) -> dict:
    """Decode one Seed-SMPL record without applying unverified axis calibration."""
    pose = np.asarray(record["pose_aa"], dtype=np.float32)
    joints = np.asarray(record["smpl_joints"], dtype=np.float32)
    transl = np.asarray(record["transl"], dtype=np.float32)
    if pose.ndim != 2 or pose.shape[1] != 72 or joints.shape != (pose.shape[0], 24, 3):
        raise ValueError("Seed-SMPL record must contain pose_aa [T,72], smpl_joints [T,24,3]")
    if transl.shape != (pose.shape[0], 3):
        raise ValueError("transl must have shape [T,3]")
    if not all(np.isfinite(a).all() for a in (pose, joints, transl)):
        raise ValueError("Seed-SMPL record contains non-finite values")
    local_rot = axis_angle_to_matrix(pose.reshape(-1, 24, 3)).astype(np.float32)
    return {"pose_aa": pose, "joints": joints, "transl": transl,
            "local_rot": local_rot, "fps": float(np.asarray(record["fps"]).reshape(-1)[0])}


def smpl_frames_from_record(record: dict, canonicalizer):
    """Build canonical frames from one already-loaded Seed-SMPL record."""
    decoded = decode_smpl_pose(record)
    return [canonicalizer.from_smpl_pose(pose) for pose in decoded["pose_aa"]]


def decode_pico_pose(body_poses: np.ndarray, parents: np.ndarray) -> dict:
    """Decode PICO ``[x,y,z,qx,qy,qz,qw,...]`` poses to local rotations."""
    raw = np.asarray(body_poses, dtype=np.float64)
    parents = np.asarray(parents, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[0] != 24 or raw.shape[1] < 7 or parents.shape != (24,):
        raise ValueError("PICO body_poses must be [24,>=7] with 24 parents")
    if not np.isfinite(raw).all():
        raise ValueError("PICO pose contains non-finite values")
    global_q = raw[:, [6, 3, 4, 5]]
    global_rot = quat_to_matrix(global_q)
    local_rot = np.empty_like(global_rot)
    for i, parent in enumerate(parents):
        local_rot[i] = global_rot[i] if parent < 0 else global_rot[parent].T @ global_rot[i]
    return {"root_position": raw[0, :3].copy(), "root_quat_w": global_q[0].copy(),
            "local_rot": local_rot}

