"""Input runtime that joins PICO canonical frames and robot-relative packing."""

from __future__ import annotations

import threading

from .buffer import PicoSmplFutureWindow
from .feature import PicoSmplFeatureBuilder
from .resample import PicoRawResampler50Hz
from booster_deploy.smpl import CanonicalHumanFrame
from booster_deploy.types.pico_types import PicoBodyRawFrameNs


class PicoSmplInputRuntime:
    """Convert SDK frames, maintain the delayed input window, hand out one window per tick."""

    def __init__(self, feature_builder: PicoSmplFeatureBuilder, *, capacity: int = 120,
                 max_gap_ns: int = 250_000_000) -> None:
        self.feature_builder = feature_builder
        self.window = PicoSmplFutureWindow(target_lag_frames=10, capacity=capacity)
        self.resampler = PicoRawResampler50Hz(
            max_gap_ns=max_gap_ns, max_output_frames=self.window.buffer.capacity)
        self._lock = threading.Lock()
        self.last_recv_ns: int | None = None
        self.consumed_identity = ()
        self.consumed_window = None

    @property
    def minimum_startup_samples(self) -> int:
        return self.window.minimum_startup_samples

    def push_raw_frame(self, raw_frame: PicoBodyRawFrameNs) -> None:
        with self._lock:
            session = self.resampler.session
            frames = self.resampler.push(raw_frame)
            if self.resampler.session != session:
                self.window.reset()
            for frame in frames:
                self.window.append(self.feature_builder.convert(frame))
            # A valid packet between grid points is still evidence that the
            # producer is alive; duplicate source/sequence packets are not.
            self.last_recv_ns = self.resampler.last_recv_ns

    def consume_window(self) -> list[CanonicalHumanFrame] | None:
        """Consume/hold ten frames each policy tick; None only before the first frame."""

        with self._lock:
            frames = self.window.consume()
            self.consumed_identity = tuple(dict.fromkeys(
                identity for frame in (frames or []) for identity in frame.source_ids))
            self.consumed_window = None if frames is None else dict(session=self.resampler.session,
                positions=[dict(index=f.sample_idx,identity=f.identity,source_ids=f.source_ids) for f in frames])
        return None if frames is None else [frame.frame for frame in frames]

    def rebase_to_latest(self) -> None:
        """Drop the backlog so a resume continues from the newest human frame.

        Mirrors ``RtReferenceConsumer.request_rebase_to_latest``: without it the
        pause would be replayed as a burst of catch-up windows.
        """

        with self._lock:
            self.window.consumer.request_rebase_to_latest()

    def reset(self) -> None:
        with self._lock:
            self.window.reset()
            self.resampler.reset()
            self.last_recv_ns = None


__all__ = ["PicoSmplInputRuntime"]
