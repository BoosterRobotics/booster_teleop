"""Fixed human-motion canonicalizer shared by PICO SMPL deployments.

Vendored from the training repository's ``teleop_motion`` package so that the
deployed feature is byte-identical to the trained input schema
(``t2_smpl24_v1``, skeleton ``human_skeleton_v1.json``). Only the modules needed
at deployment time are carried over; dataset/pairing utilities stay in the
training repository.

Do not edit the geometry here without retraining: the skeleton JSON's SHA-256 is
pinned by every exported ONNX sidecar.
"""

from .canonical import HumanCanonicalizer, PICO_PARENTS
from .geometry import (axis_angle_to_matrix, canonicalize_pico_frame,
                       canonicalize_smpl_frame, fk_local_rotations, matrix_to_6d,
                       pack_smpl_future, quat_inv, quat_mul, quat_to_matrix)
from .schema import SCHEMA_ID, CanonicalHumanFrame, SkeletonSpec
from .smpl import decode_pico_pose, decode_smpl_pose

__all__ = [
    "SCHEMA_ID", "CanonicalHumanFrame", "SkeletonSpec", "HumanCanonicalizer", "PICO_PARENTS",
    "axis_angle_to_matrix", "canonicalize_pico_frame", "canonicalize_smpl_frame",
    "fk_local_rotations", "matrix_to_6d", "pack_smpl_future", "quat_inv", "quat_mul",
    "quat_to_matrix", "decode_pico_pose", "decode_smpl_pose",
]
