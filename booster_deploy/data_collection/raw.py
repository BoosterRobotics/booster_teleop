"""Lossless archive of bridge payloads, independent of LeRobot resampling."""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path
import queue
import struct
import threading


MAGIC = b"T2RAW1\n"
HEADER = struct.Struct("<QQI")  # collector wall ns, monotonic ns, payload bytes


def read_raw_packets(path: Path) -> Iterator[tuple[int, int, bytes]]:
    """Read exact wire payloads; report an interrupted/truncated final record."""

    with Path(path).open("rb") as source:
        if source.read(len(MAGIC)) != MAGIC:
            raise ValueError("invalid T2 raw archive header")
        while header := source.read(HEADER.size):
            if len(header) != HEADER.size:
                raise ValueError("truncated T2 raw record header")
            wall_ns, monotonic_ns, size = HEADER.unpack(header)
            payload = source.read(size)
            if len(payload) != size:
                raise ValueError("truncated T2 raw payload")
            yield wall_ns, monotonic_ns, payload


class RawPacketArchive:
    """Spool every received payload in FIFO order without blocking sampling."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        if self.directory.exists():
            raise FileExistsError(f"refusing to replace raw archive: {directory}")
        self.path = self.directory / "packets.bin"
        self._queue: queue.Queue[tuple[int, int, bytes] | None] = queue.Queue()
        self._error: Exception | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._write_loop, name="t2-raw-writer", daemon=True
        )
        self._thread.start()

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"raw archive write failed: {self._error}") from self._error

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def append(self, wall_ns: int, monotonic_ns: int, payload: bytes) -> None:
        self.check()
        if self._closed:
            raise RuntimeError("raw archive is closed")
        self._queue.put((wall_ns, monotonic_ns, payload))

    def event(self, wall_ns: int, monotonic_ns: int, **values: object) -> None:
        self.append(
            wall_ns, monotonic_ns,
            json.dumps({"archive_event": values}, separators=(",", ":")).encode(),
        )

    def _write_loop(self) -> None:
        output = None
        try:
            while True:
                try:
                    record = self._queue.get(timeout=0.5)
                except queue.Empty:
                    if output is not None:
                        output.flush()
                    continue
                if record is None:
                    break
                if output is None:
                    self.directory.mkdir(parents=True, exist_ok=False)
                    output = self.path.open("xb", buffering=1024 * 1024)
                    output.write(MAGIC)
                wall_ns, monotonic_ns, payload = record
                output.write(HEADER.pack(wall_ns, monotonic_ns, len(payload)))
                output.write(payload)
            if output is not None:
                output.flush()
                os.fsync(output.fileno())
        except Exception as error:
            self._error = error
        finally:
            if output is not None:
                try:
                    output.close()
                except Exception as error:
                    if self._error is None:
                        self._error = error

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()
        self.check()
