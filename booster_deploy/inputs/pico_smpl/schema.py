"""Typed frames for the experimental PICO-to-SMPL encoder input path."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from booster_deploy.types.pico_types import PicoBodyRawFrameNs


@dataclass(frozen=True, slots=True)
class PicoSmplFrame:
    """One canonical body frame on the producer's 50 Hz index."""

    sample_idx: int
    recv_ns: int
    source_ns: int | None
    frame: object
    source_ids: tuple = ()
    identity: dict | None = None

    def __post_init__(self) -> None:
        if self.sample_idx < 0 or self.recv_ns <= 0:
            raise ValueError("sample_idx and recv_ns must be positive/non-negative")


def raw_frame_to_input(frame: PicoBodyRawFrameNs) -> tuple[np.ndarray, int, int | None]:
    """Return validated raw SDK poses and their independent clock fields."""

    poses = np.asarray(frame.poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[0] != 24 or poses.shape[1] < 7:
        raise ValueError(f"PICO raw poses must have shape (24, >=7), got {poses.shape}")
    if not np.isfinite(poses[:, :7]).all():
        raise ValueError("PICO raw poses contain non-finite position/quaternion values")
    if np.any(np.linalg.norm(poses[:, 3:7], axis=-1) < 1e-8):
        raise ValueError("PICO raw poses contain zero-norm quaternions")
    if int(frame.seq) < 0 or int(frame.body_recv_ns) <= 0:
        raise ValueError("PICO seq must be non-negative and body_recv_ns positive")
    return poses, int(frame.body_recv_ns), frame.source_ns


__all__ = ["PicoSmplFrame", "raw_frame_to_input"]
