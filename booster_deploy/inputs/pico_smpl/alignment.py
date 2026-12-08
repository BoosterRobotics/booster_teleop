"""Robot-relative yaw anchoring for the SMPL encoder window.

``pack_smpl_future`` expresses the 60D root block as
``inv(robot_trunk_quat) * human_root_quat`` on every tick. Anchoring to the
*current* trunk turns the human's absolute heading into an error signal, so
entering teleoperation or resuming after a pause with a heading mismatch steps
the 60D block and the encoder snaps the robot towards it.

The retargeted path already solves this in ``RtReferenceAlignment``
(``tasks/gmc_rt/gmc_rt.py``): it freezes one yaw offset between the robot and the
reference at the anchor instant and rotates the whole stream by it. This module is
the same correction for the SMPL window: the human's yaw at the anchor instant is
mapped onto the robot's yaw, and only relative turning drives the robot
afterwards. The 720D joint block is root-local and therefore yaw invariant, and
the 990D robot state uses the gravity vector, so the offset only changes the yaw
component of the 60D root block.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np

from booster_deploy.smpl import CanonicalHumanFrame, quat_inv, quat_mul

QUAT_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def yaw_quat(quat: np.ndarray) -> np.ndarray:
    """Return the yaw-only ``[w, x, y, z]`` component of a rotation."""

    w, x, y, z = np.asarray(quat, dtype=np.float64).reshape(4)
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def to_relative_frames(frames: Sequence[CanonicalHumanFrame],
                       anchor: np.ndarray) -> list[CanonicalHumanFrame]:
    """Express the root orientation of each frame relative to ``anchor``.

    The result carries exactly the quantity the encoder consumes, so windows with
    different anchors can be interpolated (see :mod:`.transition`).
    """

    anchor_inv = quat_inv(np.asarray(anchor, dtype=np.float64).reshape(4))
    return [
        replace(frame, root_quat_w=quat_mul(anchor_inv, frame.root_quat_w))
        for frame in frames
    ]


class SmplYawAlignment:
    """Freeze the robot/human yaw offset at the anchor instant."""

    def __init__(self) -> None:
        self._offset: np.ndarray | None = None
        self._pending = True

    @property
    def needs_anchor(self) -> bool:
        return self._pending

    @property
    def yaw_offset_deg(self) -> float:
        """Signed robot-minus-human yaw offset in degrees (0 before the anchor)."""

        if self._offset is None:
            return 0.0
        w, x, y, z = self._offset
        return float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))

    def reset(self) -> None:
        self._offset = None
        self._pending = True

    def request_reanchor(self) -> None:
        """Re-anchor on the next tick, e.g. after a pause."""

        self._offset = None
        self._pending = True

    def align(self, *, robot_trunk_quat_w, base_root_quat_w) -> None:
        """Map the human's yaw of the window's first frame onto the robot's yaw."""

        robot_yaw = yaw_quat(robot_trunk_quat_w)
        human_yaw = yaw_quat(base_root_quat_w)
        self._offset = quat_mul(robot_yaw, quat_inv(human_yaw))
        self._pending = False

    def pack_anchor(self, robot_trunk_quat_w) -> np.ndarray:
        """Anchor to pass to ``pack_smpl_future`` for the current trunk pose."""

        trunk = np.asarray(robot_trunk_quat_w, dtype=np.float64).reshape(4)
        if self._offset is None:
            return trunk
        return quat_mul(quat_inv(self._offset), trunk)


__all__ = ["QUAT_IDENTITY", "SmplYawAlignment", "to_relative_frames", "yaw_quat"]
