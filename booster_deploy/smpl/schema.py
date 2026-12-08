"""Canonical human-motion data structures.

The module intentionally contains no robot- or simulator-specific dependency.
Quaternions use scalar-first ``[w, x, y, z]`` and rotations use right-handed
3x3 matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np

SCHEMA_ID = "t2_smpl24_v1"


@dataclass(frozen=True)
class CanonicalHumanFrame:
    """One frame consumed by the SMPL encoder packing code.

    ``joints_local`` is root-local and has the fixed 24-joint order selected by
    the input adapter. ``root_quat_w`` remains in the shared world/robot frame;
    :func:`pack_smpl_future` makes it relative to the current robot anchor.
    ``wrist_local_rot`` stores left/right wrist rotations in their respective
    parent frames.
    """

    joints_local: np.ndarray
    root_quat_w: np.ndarray
    wrist_local_rot: np.ndarray
    # Optional fixed-skeleton FK pose for bone-preserving input takeover.
    # Root is reconstructed from root_quat_w after world/yaw transforms.
    local_rot: np.ndarray | None = None
    source_ids: tuple = ()
    identity: dict | None = None
    # Optional same-frame absolute robot-reference auxiliary angles (radians).
    # None keeps all legacy human-only producers unchanged.
    robot_aux: np.ndarray | None = None

    def __post_init__(self) -> None:
        joints = np.asarray(self.joints_local, dtype=np.float32)
        root = np.asarray(self.root_quat_w, dtype=np.float32)
        wrists = np.asarray(self.wrist_local_rot, dtype=np.float32)
        if joints.shape != (24, 3):
            raise ValueError(f"joints_local must have shape (24, 3), got {joints.shape}")
        if root.shape != (4,):
            raise ValueError(f"root_quat_w must have shape (4,), got {root.shape}")
        if wrists.shape != (2, 3, 3):
            raise ValueError(f"wrist_local_rot must have shape (2, 3, 3), got {wrists.shape}")
        if not np.isfinite(joints).all() or not np.isfinite(root).all() or not np.isfinite(wrists).all():
            raise ValueError("canonical human frame contains non-finite values")
        if np.linalg.norm(root) < 1.0e-8:
            raise ValueError("root_quat_w must have non-zero norm")
        object.__setattr__(self, "joints_local", joints)
        object.__setattr__(self, "root_quat_w", root)
        object.__setattr__(self, "wrist_local_rot", wrists)
        if self.robot_aux is not None:
            aux = np.asarray(self.robot_aux, dtype=np.float32)
            if aux.shape != (6,) or not np.isfinite(aux).all():
                raise ValueError('paired robot auxiliary angles must be finite [6]')
            object.__setattr__(self, 'robot_aux', aux)


def blend_robot_aux(start, end, alpha):
    """Interpolate paired reference angles with the same input-window weight."""
    if start.robot_aux is None and end.robot_aux is None:
        return None
    if start.robot_aux is None or end.robot_aux is None:
        raise ValueError('both input blend endpoints require paired robot auxiliary angles')
    return (1.0 - alpha) * start.robot_aux + alpha * end.robot_aux


@dataclass(frozen=True)
class SkeletonSpec:
    """Explicit skeleton metadata required for PICO FK.

    ``rest_offsets`` must be measured from the selected source skeleton.  The
    package does not ship guessed offsets because that would silently change
    the input distribution.
    """

    parents: np.ndarray
    rest_offsets: np.ndarray

    def __post_init__(self) -> None:
        parents = np.asarray(self.parents, dtype=np.int64)
        offsets = np.asarray(self.rest_offsets, dtype=np.float32)
        if parents.shape != (24,) or offsets.shape != (24, 3):
            raise ValueError("SkeletonSpec requires parents (24,) and rest_offsets (24, 3)")
        if parents[0] != -1 or np.any(parents[1:] < 0) or np.any(parents[1:] >= np.arange(1, 24)):
            raise ValueError("skeleton must be topologically ordered with parent[i] < i")
        if not np.isfinite(offsets).all():
            raise ValueError("skeleton offsets contain non-finite values")
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "rest_offsets", offsets)

    @property
    def sha256(self) -> str:
        payload = self.parents.astype("<i8").tobytes() + self.rest_offsets.astype("<f4").tobytes()
        return hashlib.sha256(payload).hexdigest()

