"""Time-limited interpolation from a held window to the live window.

Mirror of ``booster_deploy/retargeting/rt_reference_transition.py`` for the SMPL
input: after a resume the encoder keeps being fed the window it held while
paused, interpolated towards the live window over ``resume_transition_s`` with a
smoothstep weight -- the same 1 s default the retargeted path uses.

Both windows must already be expressed in the same robot-relative frame
(:func:`.alignment.to_relative_frames`), which is what makes the two ends of the
interpolation directly comparable. Canonical frames carry no velocity, so unlike
the retargeted path there is no tangent term. Frames with local rotations use
parent-local SLERP and fixed-skeleton FK; legacy geometry uses point interpolation.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from booster_deploy.smpl import CanonicalHumanFrame, quat_to_matrix
from booster_deploy.smpl.schema import blend_robot_aux as _blend_robot_aux


def _slerp_wxyz(start: np.ndarray, end: np.ndarray, ratio: float) -> np.ndarray:
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        out = a + float(ratio) * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta = float(np.arccos(dot))
    sin_theta = float(np.sin(theta))
    out = (np.sin((1.0 - ratio) * theta) / sin_theta * a
           + np.sin(float(ratio) * theta) / sin_theta * b)
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _matrix_to_quat(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrix to ``[w, x, y, z]`` (inverse of ``quat_to_matrix``)."""

    m = np.asarray(matrix, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        quat = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s,
                         (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                         (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                         0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                         (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


@lru_cache(maxsize=1)
def _seed_builder():
    """Share only read-only skeleton geometry, never per-transition pose state."""
    from booster_deploy.smpl.robot_to_human_seed import RobotToHumanSeed

    return RobotToHumanSeed()


def blend_canonical_windows(
    start: Sequence[CanonicalHumanFrame],
    live: Sequence[CanonicalHumanFrame],
    *,
    elapsed_s: float,
    duration_s: float,
) -> tuple[list[CanonicalHumanFrame], bool]:
    """Smoothstep interpolation from ``start`` to ``live``; returns (frames, finished)."""

    if len(start) != len(live) or not start:
        raise ValueError("canonical transition windows must have equal non-zero length")
    duration = float(duration_s)
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("canonical transition duration must be finite and >= 0")
    if duration == 0.0 or elapsed_s >= duration:
        return list(live), True
    u = min(max(float(elapsed_s) / duration, 0.0), 1.0)
    alpha = 3.0 * u ** 2 - 2.0 * u ** 3
    output: list[CanonicalHumanFrame] = []
    for held, target in zip(start, live):
        if held.local_rot is not None and target.local_rot is not None:
            # Reconstruct roots from frame quaternions inside blend_frames:
            # local_rot[0] may still precede the common-frame/yaw transform.
            output.append(_seed_builder().blend_frames(held, target, alpha))
            continue
        joints = (1.0 - alpha) * np.asarray(held.joints_local, dtype=np.float64) \
            + alpha * np.asarray(target.joints_local, dtype=np.float64)
        root = _slerp_wxyz(held.root_quat_w, target.root_quat_w, alpha)
        wrists = np.stack([
            quat_to_matrix(_slerp_wxyz(_matrix_to_quat(held.wrist_local_rot[i]),
                                       _matrix_to_quat(target.wrist_local_rot[i]), alpha))
            for i in range(2)
        ])
        output.append(CanonicalHumanFrame(joints_local=joints, root_quat_w=root,
                                          wrist_local_rot=wrists, local_rot=None,
                                          robot_aux=_blend_robot_aux(held, target, alpha)))
    return output, u >= 1.0


__all__ = ["blend_canonical_windows"]
