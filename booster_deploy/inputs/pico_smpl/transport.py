"""Receive the raw PICO body stream published by the onboard teleoperation stack.

The publisher writes JSON packets on ``pico_rt.raw`` (see
``booster_deploy.inputs.pico.raw_stream``); this subscriber keeps only the
newest ``kind == "body"`` packet and stamps it with the *receiver's* monotonic
clock. The publisher's ``body_recv_ns`` belongs to another machine and is only
usable for ordering, never for the 50 Hz grid.
"""

from __future__ import annotations

import time

import numpy as np

from booster_deploy.inputs.pico.raw_stream import PICO_RAW_TOPIC, decode_pico_raw
from booster_deploy.types.pico_types import PicoBodyRawFrameNs


class PicoRawBodySubscriber:
    """Bounded-drain SUB socket returning the newest raw body frame."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5555", topic: bytes | str = PICO_RAW_TOPIC,
                 *, max_drain: int = 16) -> None:
        self.endpoint = endpoint
        self.topic = topic.encode() if isinstance(topic, str) else topic
        self.max_drain = max(1, int(max_drain))
        self._context = None
        self._socket = None
        self._latest: PicoBodyRawFrameNs | None = None
        self.received = 0
        self.rejected = 0

    def start(self) -> None:
        if self._socket is not None:
            return
        import zmq

        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.RCVHWM, 8)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SUBSCRIBE, self.topic)
        self._socket.connect(self.endpoint)

    def latest_body(self) -> PicoBodyRawFrameNs | None:
        """Drain at most ``max_drain`` packets so a fast publisher cannot starve control."""

        if self._socket is None:
            raise RuntimeError("PicoRawBodySubscriber.start() must be called first")
        import zmq

        for _ in range(self.max_drain):
            try:
                parts = self._socket.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            if len(parts) != 2 or parts[0] != self.topic:
                self.rejected += 1
                continue
            try:
                packet = decode_pico_raw(parts[1])
            except ValueError:
                self.rejected += 1
                continue
            if packet.get("kind") != "body":
                continue
            poses = np.asarray(packet["poses"], dtype=np.float64)
            if poses.ndim != 2 or poses.shape[0] != 24 or poses.shape[1] < 7:
                self.rejected += 1
                continue
            recv_ns = time.monotonic_ns()
            self._latest = PicoBodyRawFrameNs(
                int(packet["seq"]), recv_ns, packet.get("source_ns"), poses[:, :7].copy(),
                publish_ns=packet.get("publish_ns"),
                offline_sample_ns=packet.get("offline_sample_ns"),
                offline_cycle=int(packet.get("offline_cycle",0)),
                sdk_recv_ns=packet.get("body_recv_ns"),
                stream_id=packet.get("stream_id"),
                clock_domain=packet.get("clock_domain"),
                source_ids=tuple(tuple(x) for x in packet.get("source_ids", ())),
            )
            self.received += 1
        return self._latest

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close(linger=0)
            self._context.term()
        self._socket = self._context = None


__all__ = ["PICO_RAW_TOPIC", "PicoRawBodySubscriber"]
