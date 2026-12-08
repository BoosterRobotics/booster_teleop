"""50 Hz indexed PICO frame buffer and 10-frame/10-frame-lag consumer."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

from booster_deploy.retargeting.rt_reference_consumer import RtReferenceConsumer, RtReferenceConsumerCfg

from .schema import PicoSmplFrame


class PicoSmplFrameBuffer:
    """Bounded indexed frame store with independent source/local timestamps."""

    def __init__(self, capacity: int = 120) -> None:
        self.capacity = max(int(capacity), 11)
        self._frames: OrderedDict[int, PicoSmplFrame] = OrderedDict()
        self._latest: int | None = None
        self._session: int = 0
        self._last_recv_ns: int | None = None
        self._last_source_ns: int | None = None

    @property
    def session(self) -> int:
        return self._session

    def reset(self) -> None:
        self._frames.clear()
        self._latest = None
        self._last_recv_ns = None
        self._last_source_ns = None
        self._session += 1

    def append(self, frame: PicoSmplFrame) -> None:
        idx = int(frame.sample_idx)
        if self._latest is not None and idx <= self._latest:
            raise ValueError(f"duplicate or out-of-order PICO sample index {idx}; reset explicitly for a new session")
        if self._last_recv_ns is not None and frame.recv_ns <= self._last_recv_ns:
            raise ValueError("PICO local receive clock must be strictly increasing")
        if (frame.source_ns is not None and self._last_source_ns is not None
                and frame.source_ns <= self._last_source_ns):
            raise ValueError("PICO source clock must be strictly increasing within a session")
        self._frames[idx] = frame
        self._frames.move_to_end(idx)
        self._latest = idx
        self._last_recv_ns = int(frame.recv_ns)
        if frame.source_ns is not None:
            self._last_source_ns = frame.source_ns
        while len(self._frames) > self.capacity:
            self._frames.popitem(last=False)

    def latest_ready_idx(self) -> int | None:
        return self._latest

    def get_window(self, indices: Sequence[int]) -> list[PicoSmplFrame] | None:
        # Only the start of a session is padded. Never substitute an evicted
        # frame or an interior hole: that would stall normal timeline progress.
        first = self._frames.get(0)
        result = [first if int(idx) < 0 else self._frames.get(int(idx)) for idx in indices]
        return None if any(item is None for item in result) else result  # type: ignore[return-value]

    def size(self) -> int:
        return len(self._frames)


class PicoSmplFutureWindow:
    """Consume at lag ten; pad the first frame and hold on missing input."""

    def __init__(self, *, target_lag_frames: int = 10, capacity: int = 120) -> None:
        self.buffer = PicoSmplFrameBuffer(capacity)
        self.consumer = RtReferenceConsumer(
            RtReferenceConsumerCfg(
                target_lag_frames=target_lag_frames,
                catchup_trigger_lag_frames=target_lag_frames + 2,
                catchup_target_lag_frames=target_lag_frames,
                max_extra_base_skip_per_inference=1,
            ),
            future_count=10,
            stride=1,
        )

    @property
    def minimum_startup_samples(self) -> int:
        return 1

    def append(self, frame: PicoSmplFrame) -> None:
        self.buffer.append(frame)

    def consume(self) -> list[PicoSmplFrame] | None:
        base = self.consumer.consume_base_idx
        latest = self.buffer.latest_ready_idx()
        if base is not None and latest is not None and latest - base >= self.buffer.capacity:
            # The old window was evicted (e.g. a long outage). Resume from the
            # retained timeline, without resetting policy history or yaw.
            self.consumer.request_rebase_to_latest()
        return self.consumer.consume(self.buffer)

    def reset(self) -> None:
        self.buffer.reset()
        self.consumer.reset()


__all__ = ["PicoSmplFrameBuffer", "PicoSmplFutureWindow"]
