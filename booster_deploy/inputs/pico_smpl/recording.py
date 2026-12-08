"""Deterministic offline PICO recording source on the 50 Hz control grid.

The live path (:mod:`booster_deploy.inputs.pico_smpl.runtime`) resamples SDK
frames against the receiver clock and runs 200 ms behind the newest frame. For
simulation verification we instead need a repeatable reference: the recording's
own 59.5 s timeline is resampled once onto a 50 Hz grid, and control tick ``k``
reads exactly frames ``k .. k+10``. No wall clock, no lag, no dropped frames, so
two runs of the same model produce the same inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from booster_deploy.inputs.pico.offline_recording import load_pico_raw_recording
from booster_deploy.types.pico_types import PicoBodyRawFrameNs

from .resample import slerp_xyzw

NOMINAL_HZ = 50.0
PERIOD_NS = int(round(1e9 / NOMINAL_HZ))


def resample_to_grid(poses: np.ndarray, time_s: np.ndarray, hz: float = NOMINAL_HZ, *, details=False
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Linear position / shortest-arc quaternion resampling onto a uniform grid.

    The grid starts at the first sample and never extrapolates past the last
    sample, so the returned length is ``floor(duration * hz) + 1``.
    """

    poses = np.asarray(poses, dtype=np.float64)
    time_s = np.asarray(time_s, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (24, 7):
        raise ValueError(f"expected raw PICO poses [T,24,7], got {poses.shape}")
    if time_s.shape != (len(poses),) or np.any(np.diff(time_s) <= 0):
        raise ValueError("recording timestamps must be one strictly increasing value per frame")
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("grid rate must be finite and positive")
    duration = float(time_s[-1])
    count = int(np.floor(duration * hz)) + 1
    grid_s = np.arange(count, dtype=np.float64) / hz
    index = np.searchsorted(time_s, grid_s, side="right") - 1
    index = np.clip(index, 0, len(poses) - 2)
    span = time_s[index + 1] - time_s[index]
    weight = np.clip((grid_s - time_s[index]) / span, 0.0, 1.0)[:, None, None]
    window = poses[index]
    after = poses[index + 1]
    out = np.empty((count, 24, 7), dtype=np.float64)
    out[:, :, :3] = (1.0 - weight) * window[:, :, :3] + weight * after[:, :, :3]
    out[:, :, 3:7] = slerp_xyzw(window[:, :, 3:7], after[:, :, 3:7], weight)
    if not np.isfinite(out).all():
        raise ValueError("resampled recording contains non-finite poses")
    grid_ns = np.rint(grid_s * 1e9).astype(np.int64)
    return (out,grid_ns,index,weight[:,0,0]) if details else (out,grid_ns)


@dataclass(frozen=True)
class PicoSmplRecording:
    """A 50 Hz raw-pose recording ready for ``PicoSmplFeatureBuilder``."""

    path: Path
    poses: np.ndarray
    grid_ns: np.ndarray
    time_source: str
    native_fps: float
    duration_s: float
    source_ids: tuple = ()
    native: object = None
    left: object = None
    weights: object = None
    publication: dict = field(default_factory=dict,compare=False)
    native_ids: dict = field(default_factory=dict,compare=False)

    @property
    def frame_count(self) -> int:
        return int(len(self.poses))

    @property
    def rate_hz(self) -> float:
        return NOMINAL_HZ

    def frame(self, index: int, *, loop: bool = True) -> PicoBodyRawFrameNs:
        """Synthesize the raw SDK frame for one grid index."""

        count = self.frame_count
        if count == 0:
            raise ValueError("recording has no frames")
        if loop:
            position = int(index) % count
        else:
            position = min(max(int(index), 0), count - 1)
        if self.native is None:
            return PicoBodyRawFrameNs(int(position),int(self.grid_ns[position])+1,int(self.grid_ns[position]),self.poses[position].copy())
        from booster_deploy.telemetry.publish import Source
        from booster_deploy.telemetry.postprocess import identity,output
        if 'source' not in self.publication: self.publication['source']=Source('smpl_recording')
        source=self.publication['source']
        cycle=int(index)//count if loop else 0
        left=int(self.left[position]); weight=float(self.weights[position])
        parents=[]
        for idx in ([left] if weight<=0 else [left+1] if weight>=1 else [left,left+1]):
            key=(cycle,idx)
            if key not in self.native_ids:
                sid=source.next(native_seq=int(self.native.body_seq[idx]),native_index=idx,loop=cycle)
                self.native_ids[key]=sid
                source.published(sid,channel='direct_recording',poses=self.native.poses[idx],recording_time_s=float(self.native.time_s[idx]))
            parents.append(self.native_ids[key])
        for key in list(self.native_ids):
            if abs(key[0]-cycle)>1: del self.native_ids[key]
        lineage=identity('interpolation' if 0<weight<1 else 'grid_copy',parents,weight=weight,source_channel='direct_recording',
            parameters={'grid_index':position,'loop':cycle,'recording_ns':int(self.grid_ns[position])})
        output(lineage,source_ids=parents,poses=self.poses[position])
        return PicoBodyRawFrameNs(int(position),int(self.grid_ns[position])+1,int(self.grid_ns[position]),
            self.poses[position].copy(),source_ids=tuple(parents),identity=lineage)

    def window(self, index: int, *, future_count: int = 10, stride: int = 1,
               loop: bool = True) -> list[PicoBodyRawFrameNs]:
        """Raw frames for ``index + stride * [0, future_count)``, clamped inside the clip."""

        count = self.frame_count
        offsets = np.arange(int(future_count), dtype=np.int64) * int(stride)
        if loop:
            base = int(index) % count
            ids = base + offsets
        else:
            ids = min(max(int(index), 0), count - 1) + offsets
        ids = np.clip(ids, 0, count - 1)
        cycle=int(index)//count if loop else 0
        return [self.frame(cycle*count+int(item),loop=loop) for item in ids]


def load_pico_smpl_recording(path: str | Path, hz: float = NOMINAL_HZ) -> PicoSmplRecording:
    """Load a raw PICO NPZ recording and resample it onto the control grid."""

    path = Path(path).expanduser().resolve()
    raw = load_pico_raw_recording(path)
    poses,grid_ns,left,weights=resample_to_grid(raw.poses,raw.time_s,hz=hz,details=True)
    return PicoSmplRecording(path=path, poses=poses, grid_ns=grid_ns,native=raw,left=left,weights=weights,
                             time_source=raw.time_source, native_fps=raw.fps,
                             duration_s=float(raw.time_s[-1]))


__all__ = ["NOMINAL_HZ", "PicoSmplRecording", "load_pico_smpl_recording", "resample_to_grid"]
