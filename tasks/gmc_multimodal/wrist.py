"""Spine3 reference axes without retargeting or robot-wrist angle conversion."""
import numpy as np
from scipy.spatial.transform import Rotation

from booster_deploy.smpl.canonical import Q_SMPL_BASE
from booster_deploy.smpl.geometry import quat_to_matrix


def reference_rotation(frame, reference_body):
    if reference_body == 'pelvis':
        return np.eye(3)
    if reference_body != 'spine3':
        raise ValueError(f'unsupported SMPL reference body: {reference_body}')
    local = np.asarray(frame.local_rot, dtype=np.float64)
    if local.shape != (24, 3, 3) or not np.isfinite(local).all():
        raise ValueError('spine3 reference requires finite SMPL24 local_rot[24,3,3]')
    basis = quat_to_matrix(Q_SMPL_BASE)
    return basis @ local[3] @ local[6] @ local[9] @ basis.T


def reference_quaternion(frame, reference_body):
    rotation = quat_to_matrix(frame.root_quat_w) @ reference_rotation(frame, reference_body)
    return Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
