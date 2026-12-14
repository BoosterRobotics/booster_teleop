"""Optional pre-retarget PICO stream and episode-scoped, loss-audited archives."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import threading
import time
from typing import Any

import zmq

from .raw import RawPacketArchive, read_raw_packets


PICO_RAW_TOPIC = b"pico_rt.raw"
PICO_RAW_VERSION = 1


def encode_pico_raw(packet: dict[str, Any]) -> bytes:
    return json.dumps(
        {"pico_raw_version": PICO_RAW_VERSION, **packet},
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def decode_pico_raw(payload: bytes) -> dict[str, Any]:
    packet = json.loads(payload)
    if not isinstance(packet, dict) or packet.get("pico_raw_version") != PICO_RAW_VERSION:
        raise ValueError("unsupported PICO raw packet version")
    if packet.get("kind") not in {"metadata", "sdk", "body", "control"}:
        raise ValueError("unsupported PICO raw packet kind")
    if not isinstance(packet.get("stream_id"), str) or not packet["stream_id"]:
        raise ValueError("missing PICO raw stream ID")
    for key, minimum in (("packet_seq", 1), ("source_drops", 0)):
        value = packet.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"invalid PICO raw {key}")
    return packet


def read_pico_archive(path: Path):
    """Yield reception timestamps and decoded packets, including archive events."""

    for wall_ns, mono_ns, payload in read_raw_packets(path):
        packet = json.loads(payload) if payload.startswith(b'{"archive_event":') else decode_pico_raw(payload)
        yield wall_ns, mono_ns, packet


class PicoRawRecorder:
    """Receive independently of the robot/video bridge; write only active episodes."""

    def __init__(self, endpoint: str, directory: Path) -> None:
        self.endpoint = endpoint
        self.directory = Path(directory)
        self.enabled = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._archive: RawPacketArchive | None = None
        self._capture_index = 0
        self._metadata: dict[str, Any] | None = None
        self._stream_id: str | None = None
        self._last_seq: int | None = None
        self._last_body_ns = 0
        self._last_control_ns = 0
        self._latest_body: dict[str, Any] | None = None
        self._latest_control: dict[str, Any] | None = None
        self._source_drops = 0
        self._drop_baseline = 0
        self._counts: Counter[str] = Counter()
        self._last_result: dict[str, Any] | None = None
        self._error: str | None = None
        self._thread = threading.Thread(target=self._receive, name="pico-raw-receiver", daemon=True)
        self._thread.start()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._archive is not None:
                try:
                    self._archive.check()
                except RuntimeError as error:
                    self._error = str(error)
            now_ns = time.monotonic_ns()
            age_s = None if not self._last_body_ns else (now_ns - self._last_body_ns) / 1e9
            return {
                "enabled": self.enabled,
                "recording": self._archive is not None,
                "ready": self._ready(now_ns),
                "age_ms": None if age_s is None else age_s * 1000,
                "counts": dict(self._counts),
                "last_result": self._last_result,
                "error": self._error,
                "endpoint": self.endpoint,
            }

    def _ready(self, mono_ns: int) -> bool:
        return (
            self._metadata is not None
            and self._last_body_ns > 0 and self._last_control_ns > 0
            and mono_ns - min(self._last_body_ns, self._last_control_ns) < 1_000_000_000
            and self._error is None
        )

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._archive is not None:
                raise ValueError("PICO raw recording can only change between episodes")
            self.enabled = enabled

    def begin(self, *, episode: int, task: str, wall_ns: int, mono_ns: int) -> None:
        with self._lock:
            if not self.enabled:
                return
            if self._archive is not None:
                raise RuntimeError("PICO raw capture is already active")
            if self._error is not None:
                raise RuntimeError(self._error)
            if not self._ready(time.monotonic_ns()):
                raise RuntimeError("wait for fresh PICO body and controller streams")
            archive = RawPacketArchive(self.directory / f"capture_{self._capture_index:06d}")
            self._capture_index += 1
            self._counts.clear()
            self._drop_baseline = self._source_drops
            archive.event(
                wall_ns, mono_ns, kind="start", episode=episode, task=task,
                endpoint=self.endpoint, metadata=self._metadata,
                initial_body=self._latest_body, initial_control=self._latest_control,
                semantics="SDK snapshots before deduplication, pre-retarget body poses and raw/routed published controls; no collector resampling",
            )
            self._archive = archive

    def end(self, *, wall_ns: int, mono_ns: int, discarded: bool, auto_saved: bool = False) -> None:
        with self._lock:
            archive = self._archive
            if archive is None:
                return
            self._archive = None
            result = {
                "kind": "stop", "discarded": discarded, "auto_saved": auto_saved,
                "counts": dict(self._counts),
                "complete": bool(self._counts["body"] and self._counts["control"])
                and not any(self._counts[key] for key in ("missing_packets", "restarts", "source_drops", "stale_intervals"))
                and self._error is None and mono_ns - min(self._last_body_ns, self._last_control_ns) < 1_000_000_000,
                "path": str(archive.path), "error": self._error,
            }
            self._last_result = result
        try:
            try:
                archive.event(wall_ns, mono_ns, **result)
            finally:
                archive.close()
        except Exception as error:
            with self._lock:
                self._error = str(error)
                self._last_result.update(complete=False, error=str(error))
            raise

    def _accept(self, payload: bytes) -> None:
        packet = decode_pico_raw(payload)
        with self._lock:
            mono_ns, wall_ns = time.monotonic_ns(), time.time_ns()
            stream_id, seq = packet["stream_id"], int(packet["packet_seq"])
            restarted = self._stream_id is not None and stream_id != self._stream_id
            missing = 0 if self._last_seq is None or restarted else max(0, seq - self._last_seq - 1)
            if restarted:
                self._metadata = None
                self._last_body_ns = 0
                self._last_control_ns = 0
                self._latest_body = None
                self._latest_control = None
                self._drop_baseline = 0
            self._stream_id, self._last_seq = stream_id, seq
            self._source_drops = int(packet.get("source_drops", 0))
            if packet["kind"] == "metadata":
                self._metadata = packet
            elif packet["kind"] == "body":
                if self._archive is not None and self._last_body_ns and mono_ns - self._last_body_ns >= 1_000_000_000:
                    self._counts["stale_intervals"] += 1
                self._last_body_ns = mono_ns
                self._latest_body = packet
            elif packet["kind"] == "control":
                if self._archive is not None and self._last_control_ns and mono_ns - self._last_control_ns >= 1_000_000_000:
                    self._counts["stale_intervals"] += 1
                self._last_control_ns = mono_ns
                self._latest_control = packet
            if self._archive is not None:
                self._counts[packet["kind"]] += 1
                self._counts["missing_packets"] += missing
                self._counts["restarts"] += int(restarted)
                self._counts["source_drops"] += max(0, self._source_drops - self._drop_baseline)
                self._drop_baseline = self._source_drops
                self._archive.append(wall_ns, mono_ns, payload)

    def _receive(self) -> None:
        sock = zmq.Context.instance().socket(zmq.SUB)
        try:
            sock.setsockopt(zmq.RCVHWM, 0)
            sock.setsockopt(zmq.LINGER, 0)
            sock.subscribe(PICO_RAW_TOPIC)
            sock.connect(self.endpoint)
            while not self._stop.is_set():
                if sock.poll(100):
                    parts = sock.recv_multipart()
                    if len(parts) != 2 or parts[0] != PICO_RAW_TOPIC:
                        raise ValueError("invalid PICO raw multipart packet")
                    self._accept(parts[1])
        except Exception as error:
            with self._lock:
                self._error = str(error)
        finally:
            sock.close(linger=0)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self.end(wall_ns=time.time_ns(), mono_ns=time.monotonic_ns(), discarded=False, auto_saved=True)
