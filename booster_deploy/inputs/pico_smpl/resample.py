"""Resample SDK global quaternions onto a monotonic local 50 Hz timeline."""

from __future__ import annotations

import numpy as np

from booster_deploy.types.pico_types import PicoBodyRawFrameNs
from .schema import raw_frame_to_input


def slerp_xyzw(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """Shortest-arc quaternion interpolation, including q/-q continuity."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.abs(dot).clip(0, 1)
    theta = np.arccos(dot)
    denom = np.sin(theta)
    safe = np.maximum(denom, 1e-8)
    spherical = (np.sin((1 - weight) * theta) * a + np.sin(weight * theta) * b) / safe
    linear = (1 - weight) * a + weight * b
    result = np.where(dot > .9995, linear, spherical)
    return result / np.linalg.norm(result, axis=-1, keepdims=True)


class PicoRawResampler50Hz:
    """Interpolate bracketing SDK frames; never extrapolate into the future.

    Receive times define the uniform grid. SDK source times remain a separate
    clock used only for duplicate/session detection. Only a stream/clock restart
    starts a new session. Gaps retain the grid; work is bounded to the newest
    buffer-sized segment, rather than replaying an entire disconnected interval.
    """

    period_ns = 20_000_000

    def __init__(self, *, max_gap_ns: int = 500_000_000, max_output_frames: int = 120):
        self.max_output_frames = max(int(max_output_frames), 11)
        self.max_gap_ns = int(max_gap_ns)
        if self.max_gap_ns < self.period_ns:
            raise ValueError("max_gap_ns must be at least one 50 Hz period")
        self.session = 0
        self.reset()

    def reset(self):
        self.previous: PicoBodyRawFrameNs | None = None
        self.previous_grid_ns = None
        self.next_time_ns: int | None = None
        self.next_index = 0
        self.last_source_ns: int | None = None
        self.last_recv_ns: int | None = None
        self.session += 1

    def push(self, raw: PicoBodyRawFrameNs) -> list[PicoBodyRawFrameNs]:
        poses, recv_ns, source_ns = raw_frame_to_input(raw)
        actual_recv_ns = recv_ns
        recv_ns = int(raw.offline_sample_ns) if raw.offline_sample_ns is not None else recv_ns
        old = self.previous
        if old is not None:
            if raw.seq == old.seq:
                return []
            if source_ns is not None and source_ns == self.last_source_ns:
                return []
            restart = (raw.seq < old.seq or recv_ns <= self.previous_grid_ns
                       or (source_ns is not None and self.last_source_ns is not None
                           and source_ns < self.last_source_ns))
            if restart:
                self.reset()
                old = None
        if old is None:
            self.previous = raw
            self.previous_grid_ns = recv_ns
            self.next_time_ns = recv_ns + self.period_ns
            self.next_index = 1
            self.last_source_ns = source_ns
            self.last_recv_ns = actual_recv_ns
            from booster_deploy.telemetry.postprocess import identity, output
            lineage=identity('resample',raw.source_ids,source_channel='raw_body',parameters={'sample_idx':0,'sample_ns':recv_ns,'session':self.session})
            output(lineage,source_ids=raw.source_ids,poses=poses[:, :7],sample_ns=recv_ns)
            return [PicoBodyRawFrameNs(0,recv_ns,source_ns,poses[:, :7].copy(),source_ids=raw.source_ids,identity=lineage)]
        out = []
        # Skip grid points that the bounded input buffer cannot retain anyway.
        # Preserve absolute grid indices/times without unbounded outage catchup.
        pending = (recv_ns - self.next_time_ns) // self.period_ns + 1
        skip = max(0, pending - self.max_output_frames)
        self.next_index += skip
        self.next_time_ns += skip * self.period_ns
        while self.next_time_ns <= recv_ns:
            weight = (self.next_time_ns - self.previous_grid_ns) / (recv_ns - self.previous_grid_ns)
            interpolated = np.empty((24, 7), dtype=np.float64)
            interpolated[:, :3] = (1 - weight) * old.poses[:, :3] + weight * poses[:, :3]
            interpolated[:, 3:7] = slerp_xyzw(old.poses[:, 3:7], poses[:, 3:7], weight)
            # A timestamp is not fabricated in the SDK clock for synthetic frames.
            from booster_deploy.telemetry.postprocess import identity, output
            sources=tuple(dict.fromkeys(old.source_ids+raw.source_ids))
            lineage=identity('interpolation',sources,weight=weight,source_channel='raw_body',parameters={
                'sample_idx':self.next_index,'sample_ns':self.next_time_ns,'session':self.session,
                'left_ns':self.previous_grid_ns,'right_ns':recv_ns,'offline_sample_clock':raw.offline_sample_ns is not None})
            output(lineage,source_ids=sources,poses=interpolated,sample_ns=self.next_time_ns)
            out.append(PicoBodyRawFrameNs(self.next_index,self.next_time_ns,None,interpolated,
                       source_ids=sources,identity=lineage))
            self.next_index += 1
            self.next_time_ns += self.period_ns
        self.previous = raw
        self.previous_grid_ns = recv_ns
        self.last_recv_ns = actual_recv_ns
        if source_ns is not None:
            self.last_source_ns = source_ns
        return out


__all__ = ["PicoRawResampler50Hz", "slerp_xyzw"]
