"""Versioned fixed-skeleton FK shared by Seed-SMPL and PICO.

This reproduces the geometry convention of the inspected GR00T input path.
Hardware calibration is still required before this is used for robot control.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import numpy as np

from .geometry import axis_angle_to_matrix, quat_mul, quat_inv, quat_to_matrix
from .schema import CanonicalHumanFrame, SCHEMA_ID
from .smpl import decode_pico_pose


# Global-to-local rotation decoding must use the same body hierarchy as FK:
# collars attach to Spine3 (9), not Neck (12), or neck motion rotates the arms.
PICO_PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
                         9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
Q_X90 = np.array([np.sqrt(.5), np.sqrt(.5), 0., 0.])
Q_Y180 = np.array([0., 0., 1., 0.])
Q_SMPL_BASE = np.array([.5, .5, .5, .5])


def axis_angle_to_quat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = .5 * np.sinc(theta / (2 * np.pi))
    return np.concatenate([np.cos(theta / 2), v * scale], axis=-1)


class HumanCanonicalizer:
    """Convert both sources to ``t2_smpl24_v1`` without copying geometry code."""

    def __init__(self, skeleton_file: str | Path | None = None):
        path = Path(skeleton_file) if skeleton_file else Path(__file__).parent / "data" / "human_skeleton_v1.json"
        raw = path.read_bytes()
        spec = json.loads(raw)
        self.skeleton_sha256 = hashlib.sha256(raw).hexdigest()
        self.schema = spec["schema"]
        self.parents = np.asarray(spec["parents"], dtype=np.int64)
        self.rest_joints = np.asarray(spec["rest_joints"], dtype=np.float64)
        self.output_indices = np.asarray(spec["output_indices"], dtype=np.int64)
        if self.parents.shape != (55,) or self.rest_joints.shape != (55, 3) or self.output_indices.shape != (24,):
            raise ValueError("canonical skeleton must contain 55 joints and 24 output indices")
        if self.schema != SCHEMA_ID:
            raise ValueError(f"canonical skeleton schema must be {SCHEMA_ID}")
        if (self.parents[0] != -1 or np.any(self.parents[1:] < 0)
                or np.any(self.parents[1:] >= np.arange(1, 55))):
            raise ValueError("canonical skeleton must have one root and topologically ordered parents")
        if not np.isfinite(self.rest_joints).all():
            raise ValueError("canonical skeleton rest joints must be finite")
        if not np.array_equal(self.output_indices, np.r_[np.arange(22), 39, 54]):
            raise ValueError("canonical skeleton output order must be 0..21,39,54")
        self.offsets = self.rest_joints.copy()
        self.offsets[1:] -= self.rest_joints[self.parents[1:]]

    def _canonicalize(self, local_rot24: np.ndarray, root_quat_raw: np.ndarray) -> CanonicalHumanFrame:
        local = np.broadcast_to(np.eye(3), (55, 3, 3)).copy()
        # Seed-SMPL pose_aa[22:24] are SMPL hand joints. The fixed SMPL-X
        # skeleton instead uses thumb tips with zero finger pose, matching the
        # stored 24-point Seed-SMPL array.
        local[:22] = local_rot24[:22]
        q_root_fk = quat_mul(Q_X90, root_quat_raw)
        local[0] = quat_to_matrix(q_root_fk)
        q_root_robot = quat_mul(q_root_fk, quat_inv(Q_SMPL_BASE))
        world = np.empty_like(local)
        points = np.empty((55, 3), dtype=np.float64)
        for i, parent in enumerate(self.parents):
            if parent < 0:
                world[i] = local[i]
                points[i] = self.offsets[i]
            else:
                world[i] = world[parent] @ local[i]
                points[i] = points[parent] + world[parent] @ self.offsets[i]
        positions = points[self.output_indices] - points[0]
        positions = positions @ quat_to_matrix(q_root_robot)
        return CanonicalHumanFrame(positions, q_root_robot, local_rot24[[20, 21]], local[:24].copy())

    def from_smpl_pose(self, pose_aa: np.ndarray) -> CanonicalHumanFrame:
        pose = np.asarray(pose_aa, dtype=np.float64)
        if pose.shape == (72,):
            pose = pose.reshape(24, 3)
        if pose.shape != (24, 3) or not np.isfinite(pose).all():
            raise ValueError("SMPL pose_aa must be finite [72] or [24,3]")
        return self._canonicalize(axis_angle_to_matrix(pose), axis_angle_to_quat(pose[0]))

    def from_pico_body_poses(self, body_poses: np.ndarray) -> CanonicalHumanFrame:
        raw = np.asarray(body_poses, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] != 24 or raw.shape[1] < 7 or not np.isfinite(raw).all():
            raise ValueError("PICO body poses must be finite [24,>=7] position+XYZW quaternion")
        # GR00T rotates every SDK global frame by Ry(180) before extracting
        # parent-relative rotations. Positions are deliberately unused.
        corrected = raw.copy()
        q = quat_mul(raw[:, [6, 3, 4, 5]], Q_Y180)
        corrected[:, 3:7] = q[:, [1, 2, 3, 0]]
        decoded = decode_pico_pose(corrected, PICO_PARENTS)
        return self._canonicalize(decoded["local_rot"], decoded["root_quat_w"])

