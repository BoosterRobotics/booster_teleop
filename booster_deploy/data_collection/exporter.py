#!/usr/bin/env python3
"""Direct LeRobot exporter for passive Booster T2 collection.

The exporter gets robot observations from the bridge at ``:5560``. During an
episode it records the bridge's measured LowState/head RGB plus the exact
tracking-policy telemetry copied on the robot: the joint-limit-clamped command
in Portal's synced action buffer, the policy target diagnostic, and the 64D motion token. It
never subscribes to GMR reference data or publishes recorded samples as commands.
The optional shared VLA dashboard forwards explicit operator requests to the
existing adapter control API; it does not arm or start the robot automatically.
An optional, independently archived pre-retarget PICO stream uses ``:5581``.

Typical server invocation:

    .venv_data_collection/bin/python scripts/data_collection/run_exporter.py \
        --task-prompt "walk forward" --dataset-name t2_walk_001

Controls: ``c`` starts/stops and saves, ``x`` saves an episode as discarded.
The same single-character events can optionally arrive through the existing
local keyboard PUB (default ``tcp://127.0.0.1:5580``). That channel is for
recording controls only, not a source of recorded robot/GMR samples.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.client import HTTPException
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import select
import shlex
import signal
import sys
import subprocess
import termios
import threading
import time
import tty
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

try:
    import cv2
except ModuleNotFoundError as exc:
    if exc.name == "cv2":
        raise SystemExit(
            "T2 exporter requires cv2. Install with: "
            "uv pip install --python .venv_data_collection/bin/python "
            "-r requirements-data-collection.txt"
        ) from exc
    raise
import numpy as np
import zmq


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from booster_deploy.data_collection.end_effector_monitor import (  # noqa: E402
    DEFAULT_POSITION_LIMITS,
    EndEffectorMonitor,
)
from booster_deploy.data_collection.observations import FPS, _state_row, _wbc_row  # noqa: E402
from booster_deploy.data_collection.writer import T2Dataset, _atomic_json, _atomic_text  # noqa: E402
from booster_deploy.data_collection.raw import RawPacketArchive  # noqa: E402
from booster_deploy.data_collection.pico_raw import PicoRawRecorder  # noqa: E402
from booster_deploy.data_collection.services import RobotServices  # noqa: E402
from booster_deploy.data_collection.vla_monitor import (  # noqa: E402
    TeleopDashboardClient,
    VlaMonitorClient,
    validate_http_origin,
    validate_monitor_url,
)
from booster_deploy.data_collection.contract import (  # noqa: E402
    CONTROL_TO_POLICY,
    HAND_JOINT_NAMES,
    POLICY_JOINT_NAMES,
)
from booster_deploy.data_collection.protocol import (  # noqa: E402
    CONTROL_SOURCE_HUMAN,
    HAND_DIM,
    HAND_TYPE_IDS,
    SMPL_INPUT_DIM,
    decode,
    hand_vector,
    topic_payload,
)
from booster_deploy.vla.recording import VlaEventReceiver  # noqa: E402
from booster_deploy.data_collection.console_deployment import ConsoleDeployment, DeploymentConflict  # noqa: E402


STATE_DIM = 71
ACTION_DIM = 31
MOTION_TOKEN_DIM = 64
VLA_VISUAL_STATES = {
    "idle": {"state": "walking", "label": "WALKING", "color": "green"},
    "vla": {"state": "vla", "label": "VLA DEPLOYMENT", "color": "purple"},
    "paused": {
        "state": "pico_paused",
        "label": "PICO TAKEOVER PAUSED · HOLD",
        "color": "yellow",
    },
    "pico": {"state": "pico", "label": "PICO TAKEOVER", "color": "red"},
    "unknown": {
        "state": "unknown",
        "label": "VLA STATE UNKNOWN",
        "color": "gray",
    },
}
POLICY_DIMS = {
    "motion_cmd": 680,
    "smpl_input": SMPL_INPUT_DIM,
    "robot_state": 990,
    "normalized_action": 31,
}
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
WEB_TERMINAL_EXIT_CODE = 20


_BANNER_COLORS = {
    "ready": "\033[1;36m",
    "recording": "\033[1;31m",
    "saving": "\033[1;33m",
    "saved": "\033[1;32m",
    "discarded": "\033[1;35m",
    "warning": "\033[1;33m",
}


def _operator_banner(kind: str, title: str, lines: list[str]) -> str:
    """Format a high-visibility operator update without requiring a UI client."""

    use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    color = _BANNER_COLORS.get(kind, "\033[1m") if use_color else ""
    reset = "\033[0m" if use_color else ""
    width = max(76, min(110, max([len(title), *(len(line) for line in lines)])))
    border = "=" * width
    return "\n".join(
        [
            "",
            f"{color}{border}",
            f"  {title}",
            *(f"  {line}" for line in lines),
            f"{border}{reset}",
            "",
        ]
    )


@dataclass(frozen=True)
class BridgeSample:
    state: dict[str, Any] | None
    camera: dict[str, Any] | None
    policy: dict[str, Any] | None
    hand_left: dict[str, Any] | None = None
    hand_right: dict[str, Any] | None = None
    wrist_left: dict[str, Any] | None = None
    wrist_right: dict[str, Any] | None = None
    hand_state_left: dict[str, Any] | None = None
    hand_state_right: dict[str, Any] | None = None
    modality_valid: dict[str, bool] | None = None
    sample_wall_ns: int = -1
    sample_monotonic_ns: int = -1
    processing_delay_ns: int = 0
    control_source: int | None = None


class RecordingControls:
    """Read local terminal keys and optional existing keyboard-PUB events."""

    def __init__(
        self, host: str, port: int, read_terminal: bool, remote_events: bool = True
    ) -> None:
        self._socket: zmq.Socket | None = None
        if remote_events:
            self._context = zmq.Context.instance()
            self._socket = self._context.socket(zmq.SUB)
            self._socket.setsockopt(zmq.RCVHWM, 32)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.subscribe(b"")
            self._socket.connect(f"tcp://{host}:{port}")
        self._terminal_fd: int | None = None
        self._terminal_settings: list[Any] | None = None
        if read_terminal and sys.stdin.isatty():
            self._terminal_fd = sys.stdin.fileno()
            self._terminal_settings = termios.tcgetattr(self._terminal_fd)
            tty.setcbreak(self._terminal_fd)

    def poll(self) -> list[str]:
        keys: list[str] = []
        if self._terminal_fd is not None:
            ready, _, _ = select.select([self._terminal_fd], [], [], 0)
            if ready:
                key = sys.stdin.buffer.read1(1).decode(errors="ignore").lower()
                if key:
                    keys.append(key)
        while self._socket is not None:
            try:
                key = self._socket.recv_string(flags=zmq.NOBLOCK).strip().lower()
            except zmq.Again:
                break
            if len(key) == 1:
                keys.append(key)
        return keys

    def close(self) -> None:
        if self._terminal_fd is not None and self._terminal_settings is not None:
            try:
                termios.tcsetattr(
                    self._terminal_fd, termios.TCSADRAIN, self._terminal_settings
                )
            except (OSError, termios.error):
                # A closed desktop terminal no longer has settings to restore.
                pass
            self._terminal_fd = None
        if self._socket is not None:
            self._socket.close(linger=0)


class TaskSelector:
    def __init__(self, task_prompt: str, task_file: str | None) -> None:
        self.task_file = (
            None if task_file is None else Path(task_file).expanduser().resolve()
        )
        self.tasks = self._load_tasks(task_prompt)
        self.index = 0

    def _load_tasks(self, fallback: str) -> list[str]:
        if self.task_file is None:
            task = fallback.strip()
            if not task:
                raise ValueError("task prompt must be non-empty")
            return [task]
        lines = [
            line.strip()
            for line in self.task_file.read_text(encoding="utf-8").splitlines()
        ]
        tasks = [line for line in lines if line and not line.startswith("#")]
        if not tasks:
            raise ValueError(f"task file has no task prompts: {self.task_file}")
        return tasks

    @property
    def current(self) -> str:
        return self.tasks[self.index]

    @property
    def position(self) -> str:
        return f"{self.index + 1}/{len(self.tasks)}"

    def move(self, offset: int) -> bool:
        next_index = min(max(self.index + offset, 0), len(self.tasks) - 1)
        changed = next_index != self.index
        self.index = next_index
        return changed

    def set_current(self, prompt: str) -> bool:
        """Replace the selected task prompt for this exporter process only."""

        value = str(prompt).strip()
        if not value:
            raise ValueError("task prompt must be non-empty")
        changed = value != self.current
        self.tasks[self.index] = value
        return changed

    def reload(self) -> bool:
        if self.task_file is None:
            return False
        previous = self.current
        self.tasks = self._load_tasks("")
        self.index = self.tasks.index(previous) if previous in self.tasks else 0
        return True


class RobotBridgeSubscriber:
    """Receive every bridge packet and apply FIFO history at sample times."""

    def __init__(
        self, endpoint: str, *, archive_directory: Path | None = None,
        archive_enabled: bool = True,
        end_effector_limits: dict[str, float] | None = None,
        max_hand_age_ms: float = 250.0,
    ) -> None:
        self._archive_enabled = archive_enabled
        self._archive_lock = threading.Lock()
        self.archive = (
            None if archive_directory is None else RawPacketArchive(archive_directory)
        )
        self._receive_error: Exception | None = None
        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.RCVHWM, 0)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(endpoint)
        for topic in (
            b"t2.state",
            b"t2.camera",
            b"t2.policy",
            b"t2.hand",
            b"t2.feedback.hand",
        ):
            self._socket.subscribe(topic)
        self.state: dict[str, Any] | None = None
        self.camera: dict[str, Any] | None = None
        self.wrist_left: dict[str, Any] | None = None
        self.wrist_right: dict[str, Any] | None = None
        self.policy: dict[str, Any] | None = None
        self.hand_left: dict[str, Any] | None = None
        self.hand_right: dict[str, Any] | None = None
        self.hand_state_left: dict[str, Any] | None = None
        self.hand_state_right: dict[str, Any] | None = None
        self.counts: Counter[str] = Counter()
        self._lock = threading.Lock()
        self._minimum_received_monotonic_ns = 0
        self._stop = threading.Event()
        self._packets: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pending_packet: dict[str, Any] | None = None
        self._last_applied_seq: dict[str, int] = {}
        stream_keys = (
            "state",
            "camera",
            "wrist_left",
            "wrist_right",
            "policy",
            "hand_left",
            "hand_right",
            "hand_state_left",
            "hand_state_right",
        )
        self._metric_events: dict[str, deque[tuple[float, float, float, int]]] = {
            key: deque() for key in stream_keys
        }
        self._web_cameras: dict[str, dict[str, Any]] = {}
        self._end_effectors = {
            side: EndEffectorMonitor(max_hand_age_ms, end_effector_limits)
            for side in ("left", "right")
        } if end_effector_limits is not None else {}
        self._thread = threading.Thread(
            target=self._receive_loop, name="t2-bridge-receiver", daemon=True
        )
        self._thread.start()

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self._socket.poll(timeout=100) == 0:
                    continue
                parts = self._socket.recv_multipart()
                received_mono_ns = time.monotonic_ns()
                received_wall_ns = time.time_ns()
                _topic, payload = topic_payload(parts)
                with self._archive_lock:
                    if self.archive is not None and self._archive_enabled:
                        self.archive.append(received_wall_ns, received_mono_ns, payload)
                item = decode(payload)
            except (zmq.Again, zmq.ZMQError):
                if self._stop.is_set():
                    return
                continue
            except ValueError:
                self.counts["decode_error"] += 1
                continue
            except Exception as error:
                self._receive_error = error
                return
            item["server_received_wall_ns"] = received_wall_ns
            item["server_received_monotonic_ns"] = received_mono_ns
            kind = str(item.get("kind", "unknown"))
            stream = str(item.get("stream", "ego_view")) if kind == "camera" else ""
            metric_key = kind
            if kind == "camera":
                metric_key = "camera" if stream == "ego_view" else stream
            elif kind == "hand":
                metric_key = f"hand_{str(item.get('side', '')).lower()}"
            elif kind == "hand_state":
                metric_key = f"hand_state_{str(item.get('side', '')).lower()}"
            with self._lock:
                if received_mono_ns < self._minimum_received_monotonic_ns:
                    continue
                if metric_key in self._metric_events:
                    now_m = time.monotonic()
                    recv_ns = int(item["server_received_wall_ns"])
                    bridge_ns = int(item.get("received_wall_ns", 0) or 0)
                    source_ns = int(item.get("source_wall_ns", 0) or 0)
                    net_ms = (recv_ns - bridge_ns) / 1e6 if bridge_ns else float("nan")
                    src_ms = (recv_ns - source_ns) / 1e6 if source_ns else float("nan")
                    events = self._metric_events[metric_key]
                    events.append((now_m, net_ms, src_ms, int(item.get("seq", -1))))
                    while events and now_m - events[0][0] > 5.0:
                        events.popleft()
                if kind == "camera" and stream in {"ego_view", "wrist_left", "wrist_right"}:
                    self._web_cameras[stream] = item
                if kind in {"hand", "hand_state"}:
                    monitor = self._end_effectors.get(str(item.get("side", "")).lower())
                    if monitor is not None:
                        try:
                            monitor.ingest(item)
                        except (KeyError, TypeError, ValueError, OverflowError):
                            monitor.reset()
                self._packets.put(item)

    def check(self) -> None:
        if self._receive_error is not None:
            raise RuntimeError(
                f"bridge receiver failed: {self._receive_error}"
            ) from self._receive_error
        if self.archive is not None:
            self.archive.check()

    def reset_observations(self, *, reason: str = "bridge_restart") -> None:
        """Drop samples from the previous bridge lifetime before resuming."""

        with self._lock:
            self._minimum_received_monotonic_ns = time.monotonic_ns()
            self.state = None
            self.camera = None
            self.wrist_left = None
            self.wrist_right = None
            self.policy = None
            self.hand_left = None
            self.hand_right = None
            self.hand_state_left = None
            self.hand_state_right = None
            self._web_cameras.clear()
            self._last_applied_seq.clear()
            for events in self._metric_events.values():
                events.clear()
            for monitor in self._end_effectors.values():
                monitor.reset()
            self._pending_packet = None
            while True:
                try:
                    self._packets.get_nowait()
                except queue.Empty:
                    break
        with self._archive_lock:
            if self.archive is not None and self._archive_enabled:
                self.archive.event(time.time_ns(), time.monotonic_ns(), kind=reason)

    def set_archiving(self, enabled: bool) -> None:
        with self._archive_lock:
            if self._archive_enabled == enabled:
                return
            if self.archive is not None:
                self.archive.event(
                    time.time_ns(), time.monotonic_ns(),
                    kind="collection_resume" if enabled else "collection_suspend",
                )
            self._archive_enabled = enabled

    @property
    def pending_packets(self) -> int:
        return self._packets.qsize() + int(self._pending_packet is not None)

    def drain(self, *, until_monotonic_ns: int | None = None) -> None:
        """Apply FIFO packets through a sample's receive time, retaining later ones."""

        self.check()
        # Bound this pass to the current queue, even if the producer stays busy.
        for _ in range(self.pending_packets):
            if self._pending_packet is not None:
                item, self._pending_packet = self._pending_packet, None
            else:
                try:
                    item = self._packets.get_nowait()
                except queue.Empty:
                    return
            if until_monotonic_ns is not None and int(
                item["server_received_monotonic_ns"]
            ) > until_monotonic_ns:
                self._pending_packet = item
                return
            kind = str(item.get("kind", "unknown"))
            seq = int(item.get("seq", -1))
            if kind == "hand":
                seq_key = f"hand_{str(item.get('side', '')).lower()}"
            elif kind == "hand_state":
                seq_key = f"hand_state_{str(item.get('side', '')).lower()}"
            elif kind == "camera":
                stream = str(item.get("stream", "ego_view"))
                seq_key = "camera" if stream == "ego_view" else stream
            else:
                seq_key = kind
            previous_seq = self._last_applied_seq.get(seq_key)
            # Policy publishers may be recreated by B/Y reset and restart
            # their local sequence at zero. Policy matching is timestamp
            # based, so sequence continuity is diagnostic only for state,
            # camera, and optional hand streams.
            track_sequence = seq_key != "policy"
            if track_sequence and previous_seq is not None and seq > previous_seq + 1:
                self.counts[f"seq_gap.{seq_key}"] += seq - previous_seq - 1
            if track_sequence and previous_seq is not None and seq <= previous_seq:
                self.counts[f"seq_non_monotonic.{seq_key}"] += 1
            if seq >= 0:
                self._last_applied_seq[seq_key] = seq
            with self._lock:
                if kind == "state":
                    self.state = item
                elif kind == "camera":
                    stream = item.get("stream", "ego_view")
                    if stream == "ego_view":
                        self.camera = item
                    elif stream in {"wrist_left", "wrist_right"}:
                        setattr(self, stream, item)
                elif kind == "policy":
                    self.policy = item
                elif kind == "hand":
                    side = str(item.get("side", "")).lower()
                    if side not in {"left", "right"}:
                        continue
                    setattr(self, f"hand_{side}", item)
                elif kind == "hand_state":
                    side = str(item.get("side", "")).lower()
                    if side not in {"left", "right"}:
                        continue
                    setattr(self, f"hand_state_{side}", item)

    def begin_capture(
        self,
        *,
        episode: int = 0,
        task: str = "",
        wall_ns: int | None = None,
        monotonic_ns: int | None = None,
    ) -> tuple[int, int]:
        """Keep received observations and anchor the episode's sampling clock."""

        mono_ns = time.monotonic_ns() if monotonic_ns is None else int(monotonic_ns)
        wall_ns = time.time_ns() if wall_ns is None else int(wall_ns)
        self.drain(until_monotonic_ns=mono_ns)
        if self.archive is not None:
            self.archive.event(wall_ns, mono_ns, kind="start", episode=episode, task=task)
        return wall_ns, mono_ns

    def end_capture(self, wall_ns: int, mono_ns: int, *, discarded: bool) -> None:
        if self.archive is not None:
            self.archive.event(wall_ns, mono_ns, kind="stop", discarded=discarded)

    def _snapshot(self) -> tuple[dict[str, Any] | None, ...]:
        with self._lock:
            return (
                self.state,
                self.camera,
                self.policy,
                self.wrist_left,
                self.wrist_right,
                self.hand_left,
                self.hand_right,
                self.hand_state_left,
                self.hand_state_right,
            )

    def latest_sample(
        self,
        *,
        max_state_age_ms: float,
        max_camera_age_ms: float,
        max_policy_age_ms: float,
        max_hand_age_ms: float = 250.0,
        sample_wall_ns: int | None = None,
        sample_monotonic_ns: int | None = None,
    ) -> tuple[BridgeSample | None, str | None]:
        if sample_monotonic_ns is not None:
            self.drain(until_monotonic_ns=sample_monotonic_ns)
        else:
            self.check()
        with self._lock:
            state, camera, policy = self.state, self.camera, self.policy
            wrist_left = getattr(self, "wrist_left", None)
            wrist_right = getattr(self, "wrist_right", None)
            hand_left = getattr(self, "hand_left", None)
            hand_right = getattr(self, "hand_right", None)
            hand_state_left = getattr(self, "hand_state_left", None)
            hand_state_right = getattr(self, "hand_state_right", None)
        now_ns = time.time_ns() if sample_wall_ns is None else sample_wall_ns
        mono_ns = (
            time.monotonic_ns()
            if sample_monotonic_ns is None
            else sample_monotonic_ns
        )

        def fresh(item: dict[str, Any] | None, age_ms: float) -> bool:
            if item is None:
                return False
            age_ns = (
                mono_ns - int(item["server_received_monotonic_ns"])
                if "server_received_monotonic_ns" in item
                else now_ns - int(item["server_received_wall_ns"])
            )
            return 0 <= age_ns <= int(age_ms * 1e6)

        validity = {
            "state": fresh(state, max_state_age_ms),
            "camera": fresh(camera, max_camera_age_ms),
            "policy": fresh(policy, max_policy_age_ms),
            "wrist_left": fresh(wrist_left, max_camera_age_ms),
            "wrist_right": fresh(wrist_right, max_camera_age_ms),
            "hand_left": fresh(hand_left, max_hand_age_ms),
            "hand_right": fresh(hand_right, max_hand_age_ms),
            "hand_state_left": fresh(hand_state_left, max_hand_age_ms),
            "hand_state_right": fresh(hand_state_right, max_hand_age_ms),
        }
        return BridgeSample(
            state=state,
            camera=camera,
            policy=policy,
            hand_left=hand_left,
            hand_right=hand_right,
            wrist_left=wrist_left,
            wrist_right=wrist_right,
            hand_state_left=hand_state_left,
            hand_state_right=hand_state_right,
            modality_valid=validity,
            sample_wall_ns=now_ns,
            sample_monotonic_ns=mono_ns,
            processing_delay_ns=max(0, time.monotonic_ns() - mono_ns),
        ), None

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._socket.close(linger=0)
        if self.archive is not None:
            self.archive.close()
        self.check()

    def health(self) -> str:
        """Describe latest bridge packet ages for the operator console."""

        now = time.time_ns()

        def age(item: dict[str, Any] | None) -> str:
            if item is None:
                return "missing"
            age_ms = (now - int(item["server_received_wall_ns"])) / 1e6
            if age_ms < 0:
                return "clock-skew"
            bridge_received_ns = int(item.get("received_wall_ns", 0) or 0)
            transport_ms = (
                (int(item["server_received_wall_ns"]) - bridge_received_ns) / 1e6
                if bridge_received_ns > 0
                else None
            )
            seq = item.get("seq", "?")
            if transport_ms is None:
                return f"{age_ms:.0f}ms(seq={seq})"
            return f"{age_ms:.0f}ms(net={transport_ms:.1f}ms,seq={seq})"

        (
            state,
            camera,
            policy,
            wrist_left,
            wrist_right,
            hand_left,
            hand_right,
            hand_state_left,
            hand_state_right,
        ) = self._snapshot()
        return (
            f"state={age(state)} camera={age(camera)} policy={age(policy)} "
            f"wrist_left={age(wrist_left)} wrist_right={age(wrist_right)} "
            f"hand_left={age(hand_left)} hand_right={age(hand_right)} "
            f"hand_state_left={age(hand_state_left)} hand_state_right={age(hand_state_right)}"
        )

    def metrics_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        out: dict[str, Any] = {}
        with self._lock:
            for key, events in self._metric_events.items():
                while events and now - events[0][0] > 5.0:
                    events.popleft()
                latest = events[-1] if events else None
                metric = {
                    "fps": (len(events) / max(now - events[0][0], 1e-3))
                    if len(events) > 1
                    else 0.0,
                    "age_ms": ((now - latest[0]) * 1000.0) if latest else None,
                    "net_ms": latest[1] if latest and latest[1] == latest[1] else None,
                    "source_ms": latest[2]
                    if latest and latest[2] == latest[2]
                    else None,
                    "seq": latest[3] if latest else None,
                }
                out["ego_view" if key == "camera" else key] = metric
        return out

    def end_effector_snapshot(self) -> dict[str, Any]:
        with self._lock:
            now_ns = time.monotonic_ns()
            return {side: monitor.snapshot(now_ns) for side, monitor in self._end_effectors.items()}

    def camera_snapshot(self, stream: str) -> dict[str, Any] | None:
        """Return the latest immutable JPEG for the exporter web dashboard."""

        if stream not in {"ego_view", "wrist_left", "wrist_right"}:
            raise ValueError(f"unsupported camera stream: {stream!r}")
        with self._lock:
            item = self._web_cameras.get(stream)
            if item is None:
                return None
            jpeg = item.get("jpeg")
            if not isinstance(jpeg, bytes) or not jpeg:
                return None
            return {
                "jpeg": jpeg,
                "seq": int(item.get("seq", -1)),
                "frame_key": (int(item.get("seq", -1)), item.get("server_received_monotonic_ns")),
            }


class ExporterWebDashboard:
    """Small LAN dashboard backed by the exporter's existing bridge subscription."""

    _STREAMS = ("ego_view", "wrist_left", "wrist_right")
    _ACTIONS = frozenset((
        "start", "stop_save", "discard", "set_task_prompt",
        "stop_robot_teleop", "stop_exporter", "teleop_only",
        "resume_monitoring", "enter_collection", "stop_viser",
        "start_viser", "stop_bridge", "start_bridge", "set_pico_raw_recording",
    ))

    _PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>T2 Control &amp; Recording</title>
<style>
:root { color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #f2f5f1; }
* { box-sizing: border-box; }
body { --page: #0d3026; --panel: #17362d; --subpanel: #1d4437; --line: #5e9d85; --viewport-height: 100dvh; margin: 0; min-width: 320px; background: var(--page); transition: background-color .16s ease; }
body.status-recording { --page: #9b2019; --panel: #71221e; --subpanel: #852923; --line: #ffb8ae; }
body.status-vla { --page: #271535; --panel: #3a2050; --subpanel: #4b2b63; --line: #d4a6ff; }
body.status-pico-paused { --page: #40350f; --panel: #5a4913; --subpanel: #705b1c; --line: #ffe17c; }
body.status-pico { --page: #4a1717; --panel: #641e1e; --subpanel: #7a2929; --line: #ff9e91; }
body.status-unknown { --page: #26302c; --panel: #35413b; --subpanel: #435049; --line: #aab9b1; }
.topbar { display: grid; grid-template-columns: minmax(420px, 1fr) auto; gap: 8px; align-items: center; padding: 6px 10px; border-bottom: 2px solid var(--line); background: var(--panel); }
.topbar > div:first-child { display: grid; grid-template-columns: auto minmax(180px, 1fr); gap: 10px; align-items: center; }
.state-wrap { display: flex; align-items: baseline; flex-wrap: wrap; gap: 10px; }
.state { font-size: 24px; font-weight: 850; line-height: 1; letter-spacing: 0; color: #64e0b8; }
body.status-vla .state { color: #e1b8ff; }
body.status-pico-paused .state { color: #ffe17c; }
body.status-pico .state { color: #ff9e91; }
body.status-unknown .state { color: #b8c5be; }
.recording .state { color: #fff; }
.recording { background: #b42318; border-color: #ffb4ab; }
.recording .muted, .recording .task { color: #fff4f2; }
.muted { color: #aebbb4; font-size: 13px; }
.task { display: none; }
.task-editor { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 5px; min-width: 0; }
.task-editor input { min-width: 0; height: 32px; border: 2px solid #64756d; border-radius: 5px; padding: 4px 8px; background: #0d1914; color: #fff; font: inherit; }
.task-editor input:focus { outline: 3px solid #f3cf63; outline-offset: 1px; border-color: #f3cf63; }
.task-editor button { min-width: 86px; min-height: 32px; padding: 4px 8px; }
.task-editor-note { display: none; }
.recording .task-editor-note { color: #fff4f2; }
.prompt-history { grid-column: 1 / -1; display: grid; grid-template-columns: minmax(0, 1fr) minmax(140px, .4fr); gap: 5px; min-width: 0; }
.prompt-history[hidden] { display: none; }
.prompt-shortcuts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 5px; min-width: 0; }
.prompt-shortcuts button { min-width: 0; min-height: 30px; padding: 4px 7px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; text-align: left; font-size: 12px; }
.prompt-history select { width: 100%; min-width: 0; height: 30px; border: 2px solid #64756d; border-radius: 5px; background: #0d1914; color: #fff; font: inherit; }
@media (max-width: 560px) { .prompt-history { grid-template-columns: 1fr; } }
.actions { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px; }
.service-actions { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 5px; }
.topbar > .service-actions { display: flex; grid-column: 1 / -1; }
.service-actions button { min-width: 0; min-height: 30px; padding: 4px 7px; font-size: 12px; }
#teleop-controls[hidden] { display: none; }
.topbar > .service-actions[hidden] { display: none; }
#deployment-model { min-height: 32px; max-width: 75vw; padding: 4px 8px; background: #0d1914; color: #fff; border: 2px solid #64756d; border-radius: 5px; font: inherit; }
#deployment-controls details { width: 100%; }
dialog.teleop-dialog { width: 96vw; height: 90vh; max-width: none; background: #101914; color: #fff; border: 1px solid #64756d; }
dialog.teleop-dialog iframe { width: 100%; height: calc(100% - 45px); border: 0; margin-top: 8px; }
button { min-width: 94px; min-height: 34px; border: 2px solid #64756d; border-radius: 5px; padding: 5px 8px; background: #2a332e; color: #fff; font: inherit; font-weight: 750; cursor: pointer; }
button:hover:not(:disabled) { background: #3b4942; border-color: #9bb4a8; }
button:focus-visible { outline: 3px solid #f3cf63; outline-offset: 2px; }
button:disabled { opacity: .42; cursor: not-allowed; }
button.save { background: #0b6951; border-color: #62d9b1; }
button.discard { background: #63324f; border-color: #d38aac; }
button.stop { background: #7b2c22; border-color: #ff9d8e; }
.vla-controls { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; }
.vla-controls[hidden] { display: none; }
body.vla-mode .service-actions:not(#deployment-controls), body.vla-mode #start, body.vla-mode #save, body.vla-mode #discard, body.vla-mode #stop-robot { display: none; }
#vla-control-status { overflow-wrap: anywhere; }
.workspace { flex: 1 1 0; height: 0; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) clamp(260px, 24vw, 340px); gap: 6px; padding: 6px; }
.rail { min-height: 0; display: grid; grid-template-rows: auto auto auto minmax(0, 1fr) minmax(0, 1fr); gap: 6px; }
.summary { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 1px; background: var(--line); }
.summary div { min-width: 0; padding: 4px 5px; background: var(--panel); }
.summary strong { display: block; font-size: 16px; line-height: 1.1; }
.summary span { color: #aebbb4; font-size: 12px; }
.duration-summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; background: var(--line); }
.duration-summary div { min-width: 0; padding: 4px 5px; background: var(--panel); }
.duration-summary strong { display: block; font-size: 15px; line-height: 1.1; }
.duration-summary span { color: #aebbb4; font-size: 12px; }
.health { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1px; background: var(--line); }
.health-card { min-width: 0; padding: 4px 6px; background: var(--panel); }
.health-head, .health-meta { display: flex; justify-content: space-between; gap: 8px; }
.health-head { font-weight: 800; }
.health-meta { margin-top: 2px; color: #b8c5be; font: 10px ui-monospace, SFMono-Regular, Menlo, monospace; overflow: hidden; }
.health-card .signal { color: #ffb4ab; }
.health-card.online .signal { color: #67e5ba; }
.effector-card .health-head { flex-wrap: wrap; gap: 2px 6px; }
.effector-card .health-meta { display: block; white-space: pre-line; overflow-wrap: anywhere; }
.effector-card[data-status="ok"] .signal { color: #67e5ba; }
.effector-card[data-status="above_limit"] .signal { color: #ffe17c; }
.effector-card[data-status="warning"] { outline: 2px solid #ffb4ab; outline-offset: -2px; }
.stream { min-width: 0; display: grid; grid-template-rows: auto minmax(0, 1fr) auto; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; background: var(--panel); }
.stream.ego-view { min-height: 0; }
.stream-head, .stream-meta { display: flex; justify-content: space-between; gap: 10px; padding: 7px 10px; background: var(--subpanel); }
.stream-head { border-bottom: 1px solid var(--line); font-weight: 800; }
.stream-meta { border-top: 1px solid var(--line); color: #b8c5be; font: 13px ui-monospace, SFMono-Regular, Menlo, monospace; }
.signal { color: #ffb4ab; font-size: 13px; }
.online .signal { color: #67e5ba; }
.image-wrap { position: relative; min-height: 220px; background: #080a09; }
img { width: 100%; height: 100%; min-height: 220px; display: block; object-fit: contain; }
.no-signal { position: absolute; inset: 0; display: grid; place-items: center; padding: 20px; text-align: center; background: rgba(8, 10, 9, .78); color: #ffb4ab; font-size: 21px; font-weight: 800; opacity: 0; pointer-events: none; }
.stale .no-signal { opacity: 1; }
@media (min-width: 801px) { html, body { height: 100%; overflow: hidden; } body { height: var(--viewport-height); display: flex; flex-direction: column; } .stream, .image-wrap, img { min-height: 0; } }
@media (max-width: 800px) { .topbar { grid-template-columns: 1fr; } .topbar > div:first-child { grid-template-columns: 1fr; } .actions { justify-content: flex-start; } .workspace { display: flex; height: auto; flex-direction: column; } .stream.ego-view { min-height: 60vh; } .rail { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-template-rows: auto auto minmax(220px, 1fr); } .summary, .duration-summary, .health { grid-column: span 2; } .stream { min-height: 240px; } }
@media (max-width: 560px) { button { flex: 1; min-width: 0; } .rail { display: flex; flex-direction: column; } .summary, .duration-summary, .health { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
</style>
</head>
<body>
<header class="topbar" id="topbar">
  <div>
    <div class="state-wrap"><div class="state" id="phase">CONNECTING</div><div class="muted" id="notice"></div></div>
    <div class="muted" id="vla-recording-status"></div>
    <div class="task" id="task">Loading current task...</div>
    <form class="task-editor" id="task-editor"><input id="task-prompt" type="text" autocomplete="off" aria-label="Task prompt"><button id="apply-prompt" type="submit">Apply prompt</button></form>
    <div class="task-editor-note" id="task-prompt-note"></div>
    <div class="muted" id="pico-recording-shortcuts" hidden>Left Grip + A to start or save · + B to discard · + X/Y to change task</div>
    <div class="prompt-history" id="prompt-history" hidden>
      <div class="prompt-shortcuts" id="prompt-shortcuts" role="group" aria-label="Four most recent VLA prompts"></div>
      <select id="prompt-history-select" aria-label="Choose a prompt from this session"><option value="">Session prompt history</option></select>
    </div>
  </div>
  <div class="actions">
    <button id="recording-sound" type="button" aria-pressed="true" title="Mute recording sounds">Sound: on</button>
    <button id="start" type="button" disabled>Start</button>
    <button id="save" class="save" type="button">Stop and save</button>
    <button id="discard" class="discard" type="button">Discard</button>
    <button id="stop-robot" class="stop" type="button">Stop robot teleop</button>
    <button id="stop-exporter" class="stop" type="button">Stop local web</button>
  </div>
  <div class="service-actions">
    <button id="teleop-only" type="button">Teleop only</button>
    <button id="resume-monitoring" type="button">Resume monitoring</button>
    <button id="enter-collection" class="save" type="button">Enter collection</button>
    <button id="stop-viser" type="button">Stop Viser</button>
    <button id="start-viser" type="button">Start Viser</button>
    <button id="stop-bridge" class="stop" type="button">Stop video bridge</button>
    <button id="start-bridge" type="button">Start video bridge</button>
    <label id="pico-raw-control" class="muted" hidden><input id="pico-raw-enabled" type="checkbox"> Record pre-retarget PICO stream (next episode)</label>
    <span class="muted" id="pico-raw-status"></span>
    <span class="muted" id="service-status">Checking optional services...</span>
  </div>
  <section class="service-actions" id="teleop-controls" hidden>
    <button data-teleop-action="enter_tracking" type="button" disabled>进入遥操 / A</button>
    <button data-teleop-action="pause_toggle" type="button" disabled>暂停 / 恢复 / Y</button>
    <button data-teleop-action="return_to_walk" type="button" disabled>返回行走 / B</button>
    <button data-teleop-action="reset_retarget" type="button" disabled>重置重定向 / X</button>
    <button id="open-teleop-panel" type="button">完整遥操面板</button>
    <span class="muted" id="teleop-control-status">Waiting for robot dashboard...</span>
  </section>
  <section class="service-actions" id="deployment-controls" hidden>
    <label id="deployment-choice">部署模型 <select id="deployment-model" aria-label="部署模型"></select></label>
    <button id="deployment-launch" type="button" disabled>启动部署</button>
    <div id="checkpoint-menu"></div>
    <span class="muted" id="deployment-status" role="status"></span>
    <details hidden><summary>部署日志</summary><pre id="deployment-logs" style="white-space:pre-wrap;max-height:220px;overflow:auto"></pre></details>
  </section>
  <section class="vla-controls" id="vla-controls" hidden>
    <strong id="vla-robot-state">VLA CONNECTING</strong>
    <span class="muted" id="vla-inference">Inference: -</span>
    <button data-vla-action="walking" type="button" disabled>Walking</button>
    <button data-vla-action="start_vla" type="button" disabled>Start VLA / Tracking</button>
    <button data-vla-action="pause" type="button" disabled>Pause VLA</button>
    <button data-vla-action="resume" type="button" disabled>Resume VLA</button>
    <button data-vla-action="shutdown" class="stop" type="button" disabled>Shutdown robot deployment</button>
    <span class="muted" id="vla-control-status">Waiting for VLA backend; recording is independent.</span>
  </section>
</header>
<main class="workspace">
  <article class="stream ego-view" data-stream="ego_view"><div class="stream-head"><span>ego_view</span><span class="signal">NO SIGNAL</span></div><div class="image-wrap"><img src="/stream/ego_view.mjpg" alt="ego_view video"><div class="no-signal">EGO VIEW UNAVAILABLE</div></div><div class="stream-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <aside class="rail">
<section class="summary">
  <div><strong id="episode">-</strong><span>current episode</span></div>
  <div><strong id="frames">-</strong><span>frames in buffer</span></div>
  <div><strong id="recorded-rows">-</strong><span>captured data rows</span></div>
  <div><strong id="saved">-</strong><span>saved episodes</span></div>
  <div><strong id="discarded">-</strong><span>discarded episodes</span></div>
</section>
<section class="duration-summary">
  <div><strong id="total-duration">-</strong><span>total duration</span></div>
  <div><strong id="valid-duration">-</strong><span>valid duration</span></div>
  <div><strong id="discarded-duration">-</strong><span>discarded duration</span></div>
  <div><strong id="intervention-duration">-</strong><span>PICO intervention</span></div>
</section>
<section class="health">
  <article class="health-card" data-health="state"><div class="health-head"><span>state</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card" data-health="policy"><div class="health-head"><span>policy</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card" data-health="hand_left"><div class="health-head"><span>hand_left</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card" data-health="hand_right"><div class="health-head"><span>hand_right</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card" data-health="hand_state_left"><div class="health-head"><span>hand_state_left</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card" data-health="hand_state_right"><div class="health-head"><span>hand_state_right</span><span class="signal">NO SIGNAL</span></div><div class="health-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>NET <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="health-card effector-card" data-effector="left" hidden><div class="health-head"><span>Left end effector</span><span class="signal">NO COMMAND</span></div><div class="health-meta"></div></article>
  <article class="health-card effector-card" data-effector="right" hidden><div class="health-head"><span>Right end effector</span><span class="signal">NO COMMAND</span></div><div class="health-meta"></div></article>
</section>
  <article class="stream" data-stream="wrist_left"><div class="stream-head"><span>wrist_left</span><span class="signal">NO SIGNAL</span></div><div class="image-wrap"><img src="/stream/wrist_left.mjpg" alt="wrist_left video"><div class="no-signal">LEFT WRIST UNAVAILABLE</div></div><div class="stream-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  <article class="stream" data-stream="wrist_right"><div class="stream-head"><span>wrist_right</span><span class="signal">NO SIGNAL</span></div><div class="image-wrap"><img src="/stream/wrist_right.mjpg" alt="wrist_right video"><div class="no-signal">RIGHT WRIST UNAVAILABLE</div></div><div class="stream-meta"><span>FPS <b>-</b></span><span>AGE <b>-</b></span><span>SEQ <b>-</b></span></div></article>
  </aside>
</main>
<dialog class="teleop-dialog" id="teleop-dialog">
  <button id="close-teleop-panel" type="button">返回数采</button>
  <iframe id="teleop-frame" title="Upstream teleoperation dashboard"></iframe>
</dialog>
<script src="/checkpoint-menu.js"></script>
<script src="/deployment.js"></script>
<script>
const streams = ['ego_view', 'wrist_left', 'wrist_right'];
const nodes = Object.fromEntries(streams.map(name => [name, document.querySelector(`[data-stream="${name}"]`)]));
const healthNames = ['state', 'policy', 'hand_left', 'hand_right', 'hand_state_left', 'hand_state_right'];
const healthNodes = Object.fromEntries(healthNames.map(name => [name, document.querySelector(`[data-health="${name}"]`)]));
const effectorCards = document.querySelectorAll('[data-effector]');
function renderEndEffectors(effectors, disconnected = false) {
  const labels = {ok: 'WITHIN LIMIT', above_limit: 'ABOVE LIMIT', warning: 'HIGH ERROR',
    no_command: 'NO COMMAND', no_feedback: 'NO FEEDBACK', stale_command: 'STALE COMMAND',
    stale_feedback: 'STALE FEEDBACK', unmatched: 'NO MATCHED SAMPLE', disconnected: 'DISCONNECTED'};
  for (const card of effectorCards) {
    const item = effectors[card.dataset.effector];
    if (!disconnected) card.hidden = !item;
    if (card.hidden) continue;
    const status = disconnected ? 'disconnected' : item.status;
    card.dataset.status = status;
    card.querySelector('.signal').textContent = labels[status];
    const digits = item?.hand_type === 'eg2' ? 0 : 3;
    const joint = item?.joint ? ` · ${item.joint.replace(/^(left|right)_|_joint$/g, '')}` : '';
    card.querySelector('.health-meta').textContent = item?.error == null ? '' :
      `Cmd ${fmt(item.command, digits)} · Feedback ${fmt(item.feedback, digits)}\nΔ ${fmt(item.error, digits)} / ${fmt(item.limit, digits)} ${item.unit}${joint}`;
  }
}
const promptInput = document.querySelector('#task-prompt');
const promptNote = document.querySelector('#task-prompt-note');
let controlError = '';
let robotStopSending = false;
let exporterStopRequested = false;
let serviceRequestSending = false;
let teleopUrl = null;
const deploymentControls = installDeploymentControls();
let teleopControlSending = false;
let teleopPollBusy = false;
let teleopMessageUntil = 0;
let checkpointBlocked = true;
const checkpointMenu = installCheckpointMenu({container: document.querySelector('#checkpoint-menu'),
  catalogUrl: '/api/teleop/checkpoints', controlUrl: '/api/teleop/control',
  canSwitch: () => Boolean(teleopUrl) && !teleopControlSending && !checkpointBlocked,
  onBusy: value => { teleopControlSending = value; refreshTeleop(); },
  onChanged: () => { refreshTeleop(); refresh(); }});
let vlaEnabled = false;
let vlaStatus = null;
let vlaControlSending = false;
let exporterOnline = false;
let promptSending = false;
let promptHistoryKey = '';
let recordingSoundEnabled = true;
let recordingAudio = null;
let recordingAudioPlaying = false;
let recordingSoundRevision = 0;
let recordingCueSession = null;
let recordingCueSequence = 0;
const recordingAudioQueue = [];
const recordingSoundButton = document.querySelector('#recording-sound');
const recordingCueSpecs = {
  start: [
    {frequency: 660, durationMs: 100},
    {frequency: 0, durationMs: 55},
    {frequency: 880, durationMs: 150},
  ],
  stop: [{frequency: 440, durationMs: 260}],
};
function makePcmWavDataUri(parts) {
  const sampleRate = 44100;
  const samples = [];
  for (const part of parts) {
    const sampleCount = Math.round(part.durationMs * sampleRate / 1000);
    const fadeSamples = Math.min(Math.round(sampleRate * 8 / 1000), Math.floor(sampleCount / 2));
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex += 1) {
      if (!part.frequency) {
        samples.push(0);
        continue;
      }
      const fadeIn = fadeSamples && sampleIndex < fadeSamples ? sampleIndex / fadeSamples : 1;
      const fadeOut = fadeSamples && sampleIndex >= sampleCount - fadeSamples ?
        (sampleCount - sampleIndex) / fadeSamples : 1;
      const envelope = Math.min(fadeIn, fadeOut);
      samples.push(Math.round(0.42 * 32767 * envelope * Math.sin(2 * Math.PI * part.frequency * sampleIndex / sampleRate)));
    }
  }
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeAscii = (offset, value) => {
    for (let index = 0; index < value.length; index += 1) view.setUint8(offset + index, value.charCodeAt(index));
  };
  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, index) => view.setInt16(44 + index * 2, sample, true));
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let offset = 0; offset < bytes.length; offset += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + 0x8000, bytes.length)));
  }
  return `data:audio/wav;base64,${window.btoa(binary)}`;
}
function stopRecordingSound(label = 'Enable sound') {
  recordingSoundRevision += 1;
  recordingSoundEnabled = false;
  recordingAudioPlaying = false;
  recordingAudioQueue.length = 0;
  if (recordingAudio) recordingAudio.pause();
  recordingSoundButton.textContent = label;
  recordingSoundButton.ariaPressed = 'false';
  recordingSoundButton.title = 'Enable and test recording sounds on this device';
}
function playNextRecordingCue() {
  if (!recordingSoundEnabled || recordingAudioPlaying || !recordingAudioQueue.length) return;
  const revision = recordingSoundRevision;
  try {
    if (!recordingAudio) {
      recordingAudio = new window.Audio();
      recordingAudio.volume = 0.75;
      recordingAudio.onended = () => { recordingAudioPlaying = false; playNextRecordingCue(); };
      recordingAudio.onerror = () => stopRecordingSound('Enable sound (playback failed)');
    }
    recordingAudio.src = recordingAudioQueue.shift();
    recordingAudioPlaying = true;
    const playback = recordingAudio.play();
    if (playback && typeof playback.catch === 'function') {
      playback.catch(() => {
        if (revision === recordingSoundRevision) stopRecordingSound('Enable sound (playback failed)');
      });
    }
  } catch (_) {
    stopRecordingSound('Enable sound (playback failed)');
  }
}
function playRecordingCue(kind) {
  if (!recordingSoundEnabled || !recordingCueSpecs[kind]) return;
  recordingAudioQueue.push(makePcmWavDataUri(recordingCueSpecs[kind]));
  playNextRecordingCue();
}
recordingSoundButton.onclick = () => {
  if (recordingSoundEnabled) { stopRecordingSound(); return; }
  try {
    recordingSoundEnabled = true;
    recordingSoundButton.textContent = 'Sound: on';
    recordingSoundButton.ariaPressed = 'true';
    recordingSoundButton.title = 'Mute recording sounds';
    playRecordingCue('start');
  } catch (_) {
    stopRecordingSound('Sound unavailable');
  }
};
function updateRecordingCues(cues) {
  if (!cues) return;
  if (recordingCueSession === cues.session) {
    for (const event of cues.events) {
      if (event.id > recordingCueSequence && event.age_ms <= 2000) playRecordingCue(event.kind);
    }
    recordingCueSequence = Math.max(recordingCueSequence, cues.sequence);
  } else {
    recordingCueSession = cues.session;
    recordingCueSequence = cues.sequence;
  }
}
function updatePromptControls() {
  const disabled = promptSending || !exporterOnline || (vlaEnabled && !vlaStatus);
  document.querySelector('#apply-prompt').disabled = disabled;
  document.querySelector('#prompt-history-select').disabled = disabled || promptHistoryKey === '[]';
  for (const button of document.querySelector('#prompt-shortcuts').querySelectorAll('button')) button.disabled = disabled;
}
function renderPromptHistory(history) {
  document.querySelector('#prompt-history').hidden = !vlaEnabled;
  const key = JSON.stringify(history);
  if (key === promptHistoryKey) return;
  promptHistoryKey = key;
  const shortcuts = document.querySelector('#prompt-shortcuts');
  const select = document.querySelector('#prompt-history-select');
  shortcuts.replaceChildren();
  const placeholder = document.createElement('option');
  placeholder.value = '';
  placeholder.textContent = `Session prompts (${history.length})`;
  select.replaceChildren(placeholder);
  history.forEach((prompt, index) => {
    const option = document.createElement('option');
    option.value = prompt;
    option.textContent = prompt;
    select.append(option);
    if (index >= 4) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = prompt;
    button.title = `Switch VLA prompt: ${prompt}`;
    button.onclick = () => {
      promptInput.value = prompt;
      promptInput.dataset.dirty = 'true';
      applyPrompt();
    };
    shortcuts.append(button);
  });
}
document.querySelector('#prompt-history-select').onchange = event => {
  if (!event.target.value) return;
  promptInput.value = event.target.value;
  promptInput.dataset.dirty = 'true';
  event.target.value = '';
  promptInput.focus();
};
function updateVlaControls() {
  const robot = vlaStatus ? vlaStatus.robot : null;
  for (const button of document.querySelectorAll('[data-vla-action]')) button.disabled = vlaControlSending || !exporterOnline || !robot || !robot.available;
}
async function refreshVla() {
  try {
    if (!vlaEnabled) return;
    const response = await fetch('/api/vla/status', {cache: 'no-store', signal: AbortSignal.timeout(6000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `VLA backend HTTP ${response.status}`);
    vlaStatus = result;
    const inference = result.status.inference || {};
    const token = result.status.token || {};
    document.querySelector('#vla-inference').textContent = `Inference ${inference.online ? 'LIVE' : 'WAITING'} · ${fmt(inference.fps, 1)} Hz · ${fmt(inference.latency_ms, 1)} ms · RTC ${inference.rtc_mode ?? '-'} · token ${token.revision ?? '-'} / ${token.frame_index ?? '-'}`;
    document.querySelector('#vla-robot-state').textContent = result.robot.robot_state || 'CONTROL DISABLED';
    const commands = result.robot.commands || [];
    const latest = commands.length ? commands[commands.length - 1] : null;
    if (!vlaControlSending) document.querySelector('#vla-control-status').textContent = result.robot.error || (latest ? `${latest.action}: ${latest.status} · ${latest.message || ''}` : 'Recording follows Tracking / Walking automatically.');
  } catch (error) {
    vlaStatus = null;
    document.querySelector('#vla-robot-state').textContent = 'VLA BACKEND OFFLINE';
    document.querySelector('#vla-inference').textContent = 'Inference: unavailable';
    document.querySelector('#vla-control-status').textContent = `${error.message}; recording is independent.`;
  } finally {
    updateVlaControls();
    updatePromptControls();
    setTimeout(refreshVla, 1000);
  }
}
for (const button of document.querySelectorAll('[data-vla-action]')) button.onclick = async () => {
  const name = button.dataset.vlaAction;
  if (vlaControlSending || (name === 'shutdown' && !window.confirm('Return to Walking and shut down the robot deployment?'))) return;
  vlaControlSending = true;
  updateVlaControls();
  const status = document.querySelector('#vla-control-status');
  status.textContent = `Sending ${name}...`;
  try {
    const response = await fetch('/api/vla/robot', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: name}), signal: AbortSignal.timeout(5000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `VLA control HTTP ${response.status}`);
    status.textContent = `${name}: ${result.status || 'queued'} · ${result.message || 'waiting for robot acknowledgement'}`;
  } catch (error) { status.textContent = error.message; }
  finally { vlaControlSending = false; updateVlaControls(); }
};
function fitViewport() {
  const height = window.visualViewport ? window.visualViewport.height : window.innerHeight;
  document.body.style.setProperty('--viewport-height', `${Math.floor(height)}px`);
}
fitViewport();
window.addEventListener('resize', fitViewport);
if (window.visualViewport) window.visualViewport.addEventListener('resize', fitViewport);
const fmt = (value, digits = 0) => value == null ? '-' : Number(value).toFixed(digits);
const fmtDuration = value => {
  if (value == null || !Number.isFinite(Number(value))) return '-';
  const total = Math.max(0, Math.floor(Number(value)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  return `${String(hours).padStart(2, '0')}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
};
async function action(name, values = {}) {
  controlError = '';
  try {
    const response = await fetch('/api/control', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: name, ...values}), signal: AbortSignal.timeout(10000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || `Control request failed (${response.status}).`);
    return true;
  } catch (error) {
    controlError = error.message || 'Control request failed.';
    document.querySelector('#notice').textContent = controlError;
    return false;
  } finally { refresh(); }
}
document.querySelector('#start').onclick = () => action('start');
document.querySelector('#save').onclick = () => action('stop_save');
document.querySelector('#discard').onclick = () => action('discard');
document.querySelector('#stop-robot').onclick = async () => {
  if (robotStopSending) return;
  robotStopSending = true;
  document.querySelector('#stop-robot').disabled = true;
  document.querySelector('#stop-robot').textContent = 'Sending stop...';
  if (!await action('stop_robot_teleop')) robotStopSending = false;
  refresh();
};
document.querySelector('#stop-exporter').onclick = async () => {
  if (exporterStopRequested) return;
  exporterStopRequested = true;
  document.querySelector('#phase').textContent = 'STOPPING EXPORTER';
  document.querySelector('#stop-exporter').disabled = true;
  document.querySelector('#stop-exporter').textContent = 'Stopping local web...';
  if (!await action('stop_exporter')) exporterStopRequested = false;
  refresh();
};
for (const name of ['teleop_only', 'resume_monitoring', 'enter_collection', 'stop_viser', 'start_viser', 'stop_bridge', 'start_bridge']) {
  document.querySelector(`#${name.replaceAll('_', '-')}`).onclick = async () => {
    if (serviceRequestSending) return;
    serviceRequestSending = true;
    await action(name);
    serviceRequestSending = false;
    refresh();
  };
}
document.querySelector('#pico-raw-enabled').onchange = async event => {
  const checkbox = event.currentTarget;
  checkbox.disabled = true;
  await action('set_pico_raw_recording', {enabled: checkbox.checked});
  refresh();
};
async function applyPrompt() {
  if (promptSending || (vlaEnabled && (!exporterOnline || !vlaStatus))) return;
  const prompt = promptInput.value.trim();
  if (!prompt) { promptNote.textContent = 'Prompt cannot be empty.'; return; }
  promptSending = true;
  updatePromptControls();
  try {
    const response = await fetch(vlaEnabled ? '/api/vla/prompt' : '/api/control', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: 'set_task_prompt', prompt}), signal: AbortSignal.timeout(5000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Prompt update failed.');
    promptNote.textContent = result.message || 'Prompt updated.';
    promptInput.dataset.dirty = '';
  } catch (error) { promptNote.textContent = error.message || 'Prompt update failed.'; }
  finally { promptSending = false; updatePromptControls(); }
  refresh();
}
document.querySelector('#task-editor').onsubmit = event => { event.preventDefault(); applyPrompt(); };
promptInput.oninput = () => { promptInput.dataset.dirty = 'true'; };
async function refreshTeleop() {
  if (!teleopUrl || teleopPollBusy) return;
  teleopPollBusy = true;
  let ready = false;
  try {
    const response = await fetch('/api/teleop/status', {cache: 'no-store', signal: AbortSignal.timeout(3000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Robot dashboard unavailable');
    ready = true;
    if (!teleopControlSending && Date.now() >= teleopMessageUntil) {
      document.querySelector('#teleop-control-status').textContent = `遥操控制已连接 / ${result.control_state?.label || 'Unknown'}`;
    }
    const frame = document.querySelector('#teleop-frame');
    if (document.querySelector('#teleop-dialog').open && frame.dataset.url !== teleopUrl) {
      frame.src = teleopUrl;
      frame.dataset.url = teleopUrl;
    }
  } catch (error) {
    document.querySelector('#teleop-control-status').textContent = error.message;
  } finally {
    teleopPollBusy = false;
    for (const button of document.querySelectorAll('[data-teleop-action]')) button.disabled = !ready || teleopControlSending;
  }
}
for (const button of document.querySelectorAll('[data-teleop-action]')) {
  button.onclick = async () => {
    if (teleopControlSending) return;
    teleopControlSending = true;
    for (const control of document.querySelectorAll('[data-teleop-action]')) control.disabled = true;
    try {
      const response = await fetch('/api/teleop/control', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: button.dataset.teleopAction}), signal: AbortSignal.timeout(5000)});
      const result = await response.json();
      if (!response.ok || result.ok === false) throw new Error(result.error || 'Robot control failed');
      document.querySelector('#teleop-control-status').textContent = result.detail || result.label || '已发送';
    } catch (error) {
      document.querySelector('#teleop-control-status').textContent = error.message;
    } finally {
      teleopControlSending = false;
      teleopMessageUntil = Date.now() + 5000;
      refreshTeleop();
    }
  };
}
document.querySelector('#open-teleop-panel').onclick = () => {
  const frame = document.querySelector('#teleop-frame');
  if (teleopUrl) { frame.src = teleopUrl; frame.dataset.url = teleopUrl; }
  document.querySelector('#teleop-dialog').showModal();
};
document.querySelector('#close-teleop-panel').onclick = () => document.querySelector('#teleop-dialog').close();
setInterval(refreshTeleop, 3000);
async function refresh() {
  try {
    const response = await fetch('/api/status', {cache: 'no-store', signal: AbortSignal.timeout(3000)});
    if (!response.ok) throw new Error('status unavailable');
    const state = await response.json();
    const previousTeleopUrl = teleopUrl;
    teleopUrl = state.teleop_dashboard_url || null;
    deploymentControls.update(state.deployment, Boolean(teleopUrl));
    checkpointBlocked = Boolean(state.recording || state.services_busy || state.checkpoint_switching
      || (state.deployment && state.deployment.phase !== 'running'));
    document.querySelector('#teleop-controls').hidden = !teleopUrl;
    if (teleopUrl !== previousTeleopUrl) refreshTeleop();
    exporterOnline = true;
    vlaEnabled = Boolean(state.vla_monitor_enabled);
    document.body.classList.toggle('vla-mode', vlaEnabled);
    document.querySelector('#vla-controls').hidden = !vlaEnabled;
    renderPromptHistory(state.vla_prompt_history || []);
    updateVlaControls();
    const recording = Boolean(state.recording);
    updateRecordingCues(state.recording_cues);
    const vla = state.vla;
    const vlaRecordingEnabled = Boolean(vla && vla.enabled);
    const vlaPhase = vlaRecordingEnabled ? (vla.visual_state || vla.phase || 'unknown') : null;
    const controlStates = {
      walking: ['WALKING', 'status-walking'],
      vla: ['VLA DEPLOYMENT', 'status-vla'],
      pico_paused: ['PICO TAKEOVER PAUSED · HOLD', 'status-pico-paused'],
      pico: ['PICO TAKEOVER', 'status-pico'],
    };
    const controlState = controlStates[vlaPhase] || ['VLA STATE UNKNOWN', 'status-unknown'];
    for (const className of ['status-walking', 'status-vla', 'status-pico-paused', 'status-pico', 'status-unknown']) {
      document.body.classList.toggle(className, vlaRecordingEnabled && className === controlState[1]);
    }
    document.querySelector('#topbar').classList.toggle('recording', recording && !vlaRecordingEnabled);
    document.body.classList.toggle('status-recording', recording && !vlaRecordingEnabled);
    document.querySelector('#phase').textContent = vlaRecordingEnabled ? controlState[0] : state.phase;
    document.querySelector('#notice').textContent = controlError || state.robot_stop_error || state.service_error || state.notice || '';
    document.querySelector('#vla-recording-status').textContent = vla && vla.enabled ?
      `${vla.active ? 'CAPTURING' : 'CAPTURE IDLE'} · episode=${vla.episode} · samples=${fmt(vla.recorded_rows)} · total=${fmtDuration((state.durations || {}).total_s)} · PICO=${fmtDuration((state.durations || {}).intervention_s)} · pending saves=${vla.pending_saves} · storage=host · ${vla.output_dir}` : '';
    document.querySelector('#task').textContent = state.task || '-';
    if (document.activeElement !== promptInput && promptInput.dataset.dirty !== 'true') promptInput.value = state.task || '';
    if (state.pending_task) promptNote.textContent = `Queued for next episode: ${state.pending_task}`;
    else if (document.activeElement !== promptInput && promptInput.dataset.dirty !== 'true') promptNote.textContent = recording ? 'Changes apply to the next episode while recording.' : 'Applies to the next recorded episode.';
    if (vlaEnabled) {
      const prompt = vlaStatus && vlaStatus.prompt;
      if (prompt && document.activeElement !== promptInput && promptInput.dataset.dirty !== 'true') promptInput.value = prompt.requested || '';
      promptNote.textContent = prompt ? (prompt.error || (prompt.pending ? 'VLA prompt pending...' : `VLA: ${prompt.applied || 'waiting for first inference'}`)) : 'VLA backend unavailable; prompt cannot be updated.';
      if (state.pending_task) promptNote.textContent += ` · Recording label for next episode: ${state.pending_task}`;
    }
    document.querySelector('#episode').textContent = state.episode;
    document.querySelector('#frames').textContent = state.frames;
    document.querySelector('#recorded-rows').textContent = state.recorded_rows ?? 0;
    document.querySelector('#saved').textContent = state.saved;
    document.querySelector('#discarded').textContent = state.discarded;
    const durations = state.durations || {};
    document.querySelector('#total-duration').textContent = fmtDuration(durations.total_s);
    document.querySelector('#valid-duration').textContent = fmtDuration(durations.valid_s);
    document.querySelector('#discarded-duration').textContent = fmtDuration(durations.discarded_s);
    document.querySelector('#intervention-duration').textContent = fmtDuration(durations.intervention_s);
    const autoVla = Boolean(vla && vla.enabled);
    document.querySelector('#pico-recording-shortcuts').hidden = !state.pico_recording_shortcuts;
    document.querySelector('#start').disabled = autoVla || recording || !state.can_record;
    document.querySelector('#start').textContent = autoVla ? 'Start (robot VLA)' : 'Start';
    document.querySelector('#save').disabled = !recording;
    document.querySelector('#discard').disabled = !recording;
    const stopRobot = document.querySelector('#stop-robot');
    if (robotStopSending && !['ready', 'unavailable'].includes(state.robot_stop_status)) robotStopSending = false;
    stopRobot.disabled = robotStopSending || !state.robot_stop_available || ['stopping', 'stopped'].includes(state.robot_stop_status);
    stopRobot.textContent = robotStopSending ? 'Sending stop...' :
      (state.robot_stop_status === 'stopping' ? 'Stopping robot...' :
        (state.robot_stop_status === 'stopped' ? 'Teleop session closed' :
          (state.robot_stop_status === 'error' ? 'Retry robot stop' : 'Stop robot teleop')));
    const stopExporter = document.querySelector('#stop-exporter');
    stopExporter.disabled = exporterStopRequested || Boolean(state.exporter_stopping);
    stopExporter.textContent = stopExporter.disabled ? 'Stopping local web...' : 'Stop local web';
    const serviceDisabled = serviceRequestSending || !state.services_available || state.services_busy || ['stopping', 'stopped'].includes(state.robot_stop_status) || state.exporter_stopping;
    const viserAvailable = state.viser !== 'unavailable';
    const bridgeStatus = `Video bridge: ${state.bridge}${state.services_busy ? ' / switching...' : ''}`;
    document.querySelector('#service-status').textContent = viserAvailable ? `Viser: ${state.viser} / ${bridgeStatus}` : bridgeStatus;
    for (const id of ['teleop-only', 'resume-monitoring', 'enter-collection', 'stop-viser', 'start-viser', 'stop-bridge', 'start-bridge']) {
      document.querySelector(`#${id}`).disabled = serviceDisabled;
    }
    document.querySelector('#teleop-only').textContent = state.mode === 'teleop' ? 'Teleop only (active)' : 'Teleop only';
    document.querySelector('#resume-monitoring').textContent = state.mode === 'monitor' ? 'Monitoring (active)' : 'Resume monitoring';
    document.querySelector('#enter-collection').textContent = state.mode === 'collection' ? 'Collection (active)' : 'Enter collection';
    document.querySelector('#stop-viser').disabled = serviceDisabled || state.viser === 'stopped';
    document.querySelector('#start-viser').disabled = serviceDisabled || state.viser === 'running';
    document.querySelector('#stop-viser').hidden = !viserAvailable;
    document.querySelector('#start-viser').hidden = !viserAvailable;
    document.querySelector('#stop-bridge').disabled = serviceDisabled || state.bridge === 'stopped';
    document.querySelector('#start-bridge').disabled = serviceDisabled || state.bridge === 'running';
    const picoRaw = state.pico_raw;
    document.querySelector('#pico-raw-control').hidden = !picoRaw;
    document.querySelector('#pico-raw-status').hidden = !picoRaw;
    if (picoRaw) {
      const rawToggle = document.querySelector('#pico-raw-enabled');
      rawToggle.checked = Boolean(picoRaw.enabled);
      rawToggle.disabled = recording || Boolean(picoRaw.recording) || Boolean(state.exporter_stopping);
      document.querySelector('#pico-raw-status').textContent = picoRaw.error ? `PICO raw error: ${picoRaw.error}` :
        (!picoRaw.ready ? 'PICO raw stream waiting / stale' :
          (picoRaw.recording ? `PICO raw recording · ${JSON.stringify(picoRaw.counts)}` :
            (picoRaw.last_result ? `Last PICO raw episode: ${picoRaw.last_result.complete ? 'complete' : 'INCOMPLETE'}` : 'PICO raw stream ready')));
    }
    for (const name of streams) {
      const metric = state.streams[name] || {};
      const card = nodes[name];
      const online = Boolean(metric.online);
      card.classList.toggle('online', online);
      card.classList.toggle('stale', !online);
      card.querySelector('.signal').textContent = online ? 'LIVE' : (metric.age_ms == null ? 'NO SIGNAL' : 'STALE');
      const values = card.querySelectorAll('.stream-meta b');
      values[0].textContent = fmt(metric.fps, 1);
      values[1].textContent = metric.age_ms == null ? '-' : `${fmt(metric.age_ms)} ms`;
      values[2].textContent = metric.seq == null ? '-' : metric.seq;
    }
    for (const name of healthNames) {
      const metric = state.telemetry[name] || {};
      const card = healthNodes[name];
      const online = Boolean(metric.online);
      card.classList.toggle('online', online);
      card.querySelector('.signal').textContent = online ? 'LIVE' : (metric.age_ms == null ? 'NO SIGNAL' : 'STALE');
      const values = card.querySelectorAll('.health-meta b');
      values[0].textContent = fmt(metric.fps, 1);
      values[1].textContent = metric.age_ms == null ? '-' : `${fmt(metric.age_ms)} ms`;
      values[2].textContent = metric.net_ms == null ? '-' : `${fmt(metric.net_ms, 1)} ms`;
      values[3].textContent = metric.seq == null ? '-' : metric.seq;
    }
    renderEndEffectors(state.end_effectors || {});
  } catch (_) {
    exporterOnline = false;
    updateVlaControls();
    document.querySelector('#phase').textContent = 'DASHBOARD DISCONNECTED';
    document.querySelector('#topbar').classList.remove('recording');
    document.body.classList.remove('status-recording', 'status-walking', 'status-vla', 'status-pico-paused', 'status-pico', 'status-unknown');
    for (const card of Object.values(nodes)) card.classList.add('stale');
    for (const card of Object.values(healthNodes)) card.classList.remove('online');
    renderEndEffectors({}, true);
  } finally {
    updatePromptControls();
  }
}
setInterval(refresh, 400);
refresh();
refreshVla();
</script>
</body>
</html>
"""

    def __init__(
        self,
        *,
        bind: str,
        port: int,
        bridge: RobotBridgeSubscriber,
        status_provider: Callable[[], dict[str, Any]],
        vla_monitor_url: str | None = None,
        teleop_dashboard_url: str | None = None,
        deployment: ConsoleDeployment | None = None,
        console_config: dict[str, Any] | None = None,
    ) -> None:
        self.bind = bind
        self.port = port
        self.bridge = bridge
        self._status_provider = status_provider
        self._vla_monitor = None if vla_monitor_url is None else VlaMonitorClient(vla_monitor_url)
        self._teleop_dashboard = None if teleop_dashboard_url is None else TeleopDashboardClient(teleop_dashboard_url)
        self.deployment = deployment
        self.console_config = console_config
        self._vla_prompt_history: list[str] = []
        self._vla_prompt_history_lock = threading.Lock()
        self._recording_cue_session = str(time.monotonic_ns())
        self._recording_cue_sequence = 0
        self._recording_cues: deque[tuple[int, str, int]] = deque(maxlen=32)
        self._recording_cue_lock = threading.Lock()
        self.checkpoint_lock = threading.RLock()
        self._checkpoint_busy = threading.Event()
        self._checkpoint_request_active = False
        self._checkpoint_pending_key = None
        self._actions: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
        self._stopping = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def checkpoint_switching(self) -> bool:
        return self._checkpoint_busy.is_set()

    @property
    def address(self) -> str:
        return f"http://{self.bind}:{self.port}/"

    def start(self) -> None:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                dashboard._handle_get(self)

            def do_POST(self) -> None:  # noqa: N802
                dashboard._handle_post(self)

        self._server = ThreadingHTTPServer((self.bind, self.port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="t2-exporter-web-dashboard",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stopping.set()
        if self.deployment is not None:
            self.deployment.close()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def poll_actions(self) -> list[dict[str, Any]]:
        actions: list[dict[str, Any]] = []
        while True:
            try:
                actions.append(self._actions.get_nowait())
            except queue.Empty:
                return actions

    def notify_recording(self, kind: str) -> None:
        with self._recording_cue_lock:
            self._recording_cue_sequence += 1
            self._recording_cues.append(
                (self._recording_cue_sequence, kind, time.monotonic_ns())
            )

    def _recording_cue_snapshot(self) -> dict[str, Any]:
        with self._recording_cue_lock:
            now_ns = time.monotonic_ns()
            return {
                "session": self._recording_cue_session,
                "sequence": self._recording_cue_sequence,
                "events": [
                    {"id": sequence, "kind": kind, "age_ms": (now_ns - created_ns) / 1e6}
                    for sequence, kind, created_ns in self._recording_cues
                ],
            }

    def _write(
        self,
        handler: BaseHTTPRequestHandler,
        status: int,
        content_type: str,
        body: bytes,
    ) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(body)

    def _write_json(
        self, handler: BaseHTTPRequestHandler, status: int, value: dict[str, Any]
    ) -> None:
        self._write(
            handler,
            status,
            "application/json; charset=utf-8",
            json.dumps(value).encode("utf-8"),
        )

    def _handle_get(self, handler: BaseHTTPRequestHandler) -> None:
        path = urlparse(handler.path).path
        if path == "/api/console":
            self._write_json(handler, 503 if self.console_config is None else 200,
                             self.console_config or {"error": "Not a managed VLA console"})
            return
        if path == "/":
            self._write(
                handler, 200, "text/html; charset=utf-8", self._PAGE.encode("utf-8")
            )
            return
        if path == "/checkpoint-menu.js":
            filename = Path(__file__).resolve().parents[1] / "dashboard/static/checkpoints.js"
            self._write(handler, 200, "application/javascript; charset=utf-8", filename.read_bytes())
            return
        if path == "/deployment.js":
            filename = Path(__file__).resolve().parents[1] / "dashboard/static/deployment.js"
            self._write(handler, 200, "application/javascript; charset=utf-8", filename.read_bytes())
            return
        if path == "/api/deployment":
            self._write_json(handler, 200, {} if self.deployment is None else self.deployment.snapshot())
            return
        if path == "/api/status":
            status = dict(self._status_provider())
            status["vla_monitor_enabled"] = self._vla_monitor is not None
            status["teleop_dashboard_url"] = None if self._teleop_dashboard is None else self._teleop_dashboard.url
            status["deployment"] = None if self.deployment is None else self.deployment.snapshot()
            status["checkpoint_switching"] = self.checkpoint_switching
            status["vla_prompt_history"] = self._vla_prompt_history_snapshot()
            status["recording_cues"] = self._recording_cue_snapshot()
            self._write_json(handler, 200, status)
            return
        if path == "/api/teleop/status":
            self._handle_teleop_request(handler)
            return
        if path == "/api/teleop/checkpoints":
            self._handle_teleop_request(handler, checkpoints=True)
            return
        if path == "/api/vla/status":
            if self._vla_monitor is None:
                self._write_json(handler, 503, {"error": "VLA backend is not configured"})
                return
            try:
                snapshot = self._vla_monitor.snapshot()
            except (OSError, HTTPException, ValueError) as error:
                self._write_json(handler, 502, {"error": f"VLA backend unavailable: {error}"})
                return
            prompt = snapshot.get("prompt", {})
            self._remember_vla_prompt(prompt.get("requested") or prompt.get("applied"), initial=True)
            self._write_json(handler, 200, snapshot)
            return
        prefix = "/stream/"
        suffix = ".mjpg"
        if path.startswith(prefix) and path.endswith(suffix):
            stream = path[len(prefix) : -len(suffix)]
            if stream in self._STREAMS:
                self._stream_mjpeg(handler, stream)
                return
        self._write_json(handler, 404, {"error": "not found"})

    def _handle_post(self, handler: BaseHTTPRequestHandler) -> None:
        if urlparse(handler.path).path.startswith("/api/deployment/"):
            self._handle_deployment_post(handler)
            return
        if urlparse(handler.path).path == "/api/teleop/control":
            self._handle_teleop_request(handler, control=True)
            return
        if urlparse(handler.path).path in {"/api/vla/prompt", "/api/vla/robot"}:
            self._handle_vla_post(handler)
            return
        if urlparse(handler.path).path != "/api/control":
            self._write_json(handler, 404, {"error": "not found"})
            return
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("invalid request body size")
            body = json.loads(handler.rfile.read(length))
            action = str(body["action"])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            self._write_json(handler, 400, {"error": "expected a valid action"})
            return
        if action not in self._ACTIONS:
            self._write_json(handler, 400, {"error": "unsupported action"})
            return
        event = {"action": action}
        if action == "set_task_prompt":
            prompt = body.get("prompt")
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or len(prompt.strip()) > 1024
            ):
                self._write_json(
                    handler, 400, {"error": "prompt must be 1-1024 characters"}
                )
                return
            event["prompt"] = prompt.strip()
        if action == "set_pico_raw_recording":
            if not isinstance(body.get("enabled"), bool):
                self._write_json(handler, 400, {"error": "enabled must be a boolean"})
                return
            event["enabled"] = body["enabled"]
        try:
            self._actions.put_nowait(event)
        except queue.Full:
            self._write_json(handler, 429, {"error": "control queue is full"})
            return
        response = {"accepted": action}
        if action == "set_task_prompt":
            response["message"] = "Prompt queued for the exporter."
        self._write_json(handler, 202, response)

    def _handle_deployment_post(self, handler: BaseHTTPRequestHandler) -> None:
        path = urlparse(handler.path).path
        if path not in {"/api/deployment/launch", "/api/deployment/robot"}:
            self._write_json(handler, 404, {"error": "not found"})
            return
        if self.deployment is None:
            self._write_json(handler, 503, {"error": "Deployment is not configured"})
            return
        origin = handler.headers.get("Origin")
        if origin and urlparse(origin).netloc != handler.headers.get("Host"):
            self._write_json(handler, 403, {"error": "Cross-origin request rejected"})
            return
        try:
            handler.connection.settimeout(3)
            length = int(handler.headers.get("Content-Length", "0"))
            if handler.headers.get_content_type() != "application/json" or not 0 < length <= 8192:
                raise ValueError("Expected JSON under 8 KiB")
            body = json.loads(handler.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if path == "/api/deployment/robot":
                result = self.deployment.robot_request(body)
            else:
                with self.checkpoint_lock:
                    state = self._status_provider()
                    if state.get("recording") or state.get("services_busy") or self.checkpoint_switching:
                        raise DeploymentConflict("Stop recording and wait for service operations before deployment")
                    result = self.deployment.launch(body.get("model"), state.get("mode", "collection"),
                        before_start=lambda: self.bridge.reset_observations(reason="console_deployment"))
        except DeploymentConflict as error:
            self._write_json(handler, 409, {"error": str(error)})
            return
        except (OSError, ValueError, TypeError) as error:
            self._write_json(handler, 400, {"error": str(error)})
            return
        self._write_json(handler, 202 if path.endswith("/launch") else 200, result)

    def _handle_teleop_request(self, handler: BaseHTTPRequestHandler, *, control: bool = False,
                              checkpoints: bool = False) -> None:
        if self._teleop_dashboard is None:
            self._write_json(handler, 503, {"error": "Robot dashboard is not configured"})
            return
        body = None
        if control:
            origin = handler.headers.get("Origin")
            if origin and urlparse(origin).netloc != handler.headers.get("Host"):
                self._write_json(handler, 403, {"error": "cross-origin request rejected"})
                return
            try:
                length = int(handler.headers.get("Content-Length", "0"))
                if handler.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                    raise ValueError("expected JSON under 4 KiB")
                handler.connection.settimeout(5.0)
                payload = json.loads(handler.rfile.read(length))
                if not isinstance(payload, dict) or payload.get("action") not in {
                    "enter_tracking", "pause_toggle", "return_to_walk", "reset_retarget", "switch_checkpoint",
                }:
                    raise ValueError("unsupported teleoperation action")
                body = {"action": payload["action"]}
                if payload["action"] == "switch_checkpoint":
                    if not isinstance(payload.get("checkpoint"), str) or payload.get("ack_supported") is not True:
                        raise ValueError("checkpoint and explicit support acknowledgement are required")
                    body.update(checkpoint=payload["checkpoint"], ack_supported=True)
            except (OSError, TypeError, ValueError) as error:
                self._write_json(handler, 400, {"error": str(error)})
                return
        switching = body is not None and body["action"] == "switch_checkpoint"
        if switching:
            with self.checkpoint_lock:
                state = self._status_provider()
                if self.checkpoint_switching or state.get("recording") or state.get("services_busy"):
                    self._write_json(handler, 409, {"error": "Stop recording and wait for service operations before switching checkpoints"})
                    return
                self._checkpoint_busy.set()
                self._checkpoint_request_active = True
                self._checkpoint_pending_key = body["checkpoint"]
        try:
            path = "/api/checkpoints" if checkpoints else "/api/control" if control else "/api/status"
            if switching:
                status, result = self._teleop_dashboard.request(path, body, timeout_s=60)
                if status == 200 and result.get("ok"):
                    self.bridge.reset_observations(reason=f"checkpoint_switch:{body['checkpoint']}")
                elif result.get("ready") is not False:
                    self._checkpoint_busy.clear()
                else:
                    self._checkpoint_pending_key = None
            else:
                status, result = self._teleop_dashboard.request(path, body)
                if checkpoints:
                    with self.checkpoint_lock:
                        if (status == 200 and not self._checkpoint_request_active and result.get("switch_allowed")
                                and (self._checkpoint_pending_key is None or result.get("current") == self._checkpoint_pending_key)):
                            self._checkpoint_busy.clear()
        except (OSError, HTTPException, ValueError) as error:
            if switching:
                self._checkpoint_pending_key = None
            self._write_json(handler, 502, {"error": f"Robot dashboard unavailable: {error}"})
            return
        finally:
            if switching:
                with self.checkpoint_lock:
                    self._checkpoint_request_active = False
        self._write_json(handler, status, result)

    def _remember_vla_prompt(self, prompt: str | None, *, initial: bool = False) -> None:
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1024:
            return
        prompt = prompt.strip()
        with self._vla_prompt_history_lock:
            if initial and self._vla_prompt_history:
                return
            if prompt in self._vla_prompt_history:
                self._vla_prompt_history.remove(prompt)
            self._vla_prompt_history.insert(0, prompt)

    def _vla_prompt_history_snapshot(self) -> list[str]:
        with self._vla_prompt_history_lock:
            return list(self._vla_prompt_history)

    def _handle_vla_post(self, handler: BaseHTTPRequestHandler) -> None:
        handler.close_connection = True
        if self._vla_monitor is None:
            self._write_json(handler, 503, {"error": "VLA backend is not configured"})
            return
        origin = handler.headers.get("Origin")
        if origin and urlparse(origin).netloc != handler.headers.get("Host"):
            self._write_json(handler, 403, {"error": "cross-origin request rejected"})
            return
        path = urlparse(handler.path).path.removeprefix("/api/vla")
        try:
            length = int(handler.headers.get("Content-Length", "0"))
            if handler.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                raise ValueError("expected JSON under 4 KiB")
            handler.connection.settimeout(5.0)
            body = json.loads(handler.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("expected JSON object")
            if path == "/prompt":
                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1024:
                    raise ValueError("prompt must be 1-1024 characters")
                body = {"prompt": prompt.strip()}
            else:
                if body.get("action") not in {"walking", "start_vla", "pause", "resume", "shutdown"}:
                    raise ValueError("unsupported VLA action")
                body = {"action": body["action"]}
        except (OSError, TypeError, ValueError) as error:
            self._write_json(handler, 400, {"error": str(error)})
            return
        try:
            status, result = self._vla_monitor.request("/api" + path, body)
        except (OSError, HTTPException, ValueError) as error:
            self._write_json(handler, 502, {"error": f"VLA backend unavailable: {error}"})
            return
        if path == "/prompt" and 200 <= status < 300:
            self._remember_vla_prompt(body["prompt"])
            try:
                self._actions.put_nowait({"action": "set_task_prompt", "prompt": body["prompt"]})
            except queue.Full:
                self._write_json(handler, 503, {"error": "VLA prompt updated, but recording prompt queue is full; retry"})
                return
            result["message"] = "VLA prompt queued; recording label applies to the next episode."
        self._write_json(handler, status, result)

    def _stream_mjpeg(self, handler: BaseHTTPRequestHandler, stream: str) -> None:
        boundary = b"frame"
        handler.send_response(200)
        handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        last_frame_key: object = None
        try:
            while not self._stopping.is_set():
                frame = self.bridge.camera_snapshot(stream)
                frame_key = None if frame is None else frame.get("frame_key", frame["seq"])
                if frame is not None and frame_key != last_frame_key:
                    jpeg = frame["jpeg"]
                    handler.wfile.write(
                        b"--"
                        + boundary
                        + b"\r\n"
                        + b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                        + jpeg
                        + b"\r\n"
                    )
                    handler.wfile.flush()
                    last_frame_key = frame_key
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            return


def _state_names() -> list[str]:
    names = [f"joint_pos.{name}" for name in POLICY_JOINT_NAMES]
    names.extend(f"joint_vel.{name}" for name in POLICY_JOINT_NAMES)
    names.extend(f"root_orientation_6d.{axis}" for axis in range(6))
    names.extend(("base_ang_vel.x", "base_ang_vel.y", "base_ang_vel.z"))
    return names


def _features(
    width: int, height: int, wrist_shapes: dict[str, tuple[int, int]] | None = None
) -> dict[str, dict[str, Any]]:
    scalar_int = {"dtype": "int64", "shape": (1,), "names": None}
    features = {
        "observation.images.ego_view": {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": _state_names(),
        },
        "observation.hand_left.position": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_position.{name}" for name in HAND_JOINT_NAMES["left"]],
        },
        "observation.hand_left.velocity": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_velocity.{name}" for name in HAND_JOINT_NAMES["left"]],
        },
        "observation.hand_left.effort": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_effort.{name}" for name in HAND_JOINT_NAMES["left"]],
        },
        "observation.hand_right.position": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_position.{name}" for name in HAND_JOINT_NAMES["right"]],
        },
        "observation.hand_right.velocity": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_velocity.{name}" for name in HAND_JOINT_NAMES["right"]],
        },
        "observation.hand_right.effort": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_effort.{name}" for name in HAND_JOINT_NAMES["right"]],
        },
        "action.wbc": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": [f"joint_target.{name}" for name in POLICY_JOINT_NAMES],
        },
        "action.hand_left": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_target.{name}" for name in HAND_JOINT_NAMES["left"]],
        },
        "action.hand_right": {
            "dtype": "float32",
            "shape": (HAND_DIM,),
            "names": [f"joint_target.{name}" for name in HAND_JOINT_NAMES["right"]],
        },
        "action.motion_token": {
            "dtype": "float32",
            "shape": (MOTION_TOKEN_DIM,),
            "names": None,
        },
        "telemetry.policy_motion_cmd": {
            "dtype": "float32",
            "shape": (POLICY_DIMS["motion_cmd"],),
            "names": None,
        },
        "telemetry.policy_smpl_input": {
            "dtype": "float32",
            "shape": (POLICY_DIMS["smpl_input"],),
            "names": None,
        },
        "telemetry.policy_input_kind": {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        },
        "telemetry.policy_robot_state": {
            "dtype": "float32",
            "shape": (POLICY_DIMS["robot_state"],),
            "names": None,
        },
        "telemetry.policy_normalized_action": {
            "dtype": "float32",
            "shape": (POLICY_DIMS["normalized_action"],),
            "names": [f"normalized_action.{name}" for name in POLICY_JOINT_NAMES],
        },
        "telemetry.policy_dof_target_control": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": [f"joint_target.{name}" for name in POLICY_JOINT_NAMES],
        },
        "telemetry.state_server_received_wall_ns": scalar_int,
        "telemetry.camera_server_received_wall_ns": scalar_int,
        "telemetry.policy_server_received_wall_ns": scalar_int,
        "telemetry.sample_wall_ns": scalar_int,
        "telemetry.sample_monotonic_ns": scalar_int,
        "telemetry.processing_delay_ns": scalar_int,
        "telemetry.state_seq": scalar_int,
        "telemetry.camera_seq": scalar_int,
        "telemetry.policy_seq": scalar_int,
        "telemetry.state_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "telemetry.camera_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "telemetry.policy_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "telemetry.hand_left_server_received_wall_ns": scalar_int,
        "telemetry.hand_right_server_received_wall_ns": scalar_int,
        "telemetry.hand_left_source_wall_ns": scalar_int,
        "telemetry.hand_right_source_wall_ns": scalar_int,
        "telemetry.hand_left_seq": scalar_int,
        "telemetry.hand_right_seq": scalar_int,
        "telemetry.hand_left_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "telemetry.hand_right_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "telemetry.hand_left_state_server_received_wall_ns": scalar_int,
        "telemetry.hand_right_state_server_received_wall_ns": scalar_int,
        "telemetry.hand_left_state_source_wall_ns": scalar_int,
        "telemetry.hand_right_state_source_wall_ns": scalar_int,
        "telemetry.hand_left_state_seq": scalar_int,
        "telemetry.hand_right_state_seq": scalar_int,
        "telemetry.hand_left_state_valid": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "telemetry.hand_right_state_valid": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
        "telemetry.policy_inference_latency_ns": scalar_int,
        "telemetry.control_source": scalar_int,
        "teleop.gmr_valid": {"dtype": "bool", "shape": (1,), "names": None},
        "teleop.gmr_joint_position": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": [f"joint_position.{name}" for name in POLICY_JOINT_NAMES],
        },
        "teleop.gmr_joint_velocity": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": [f"joint_velocity.{name}" for name in POLICY_JOINT_NAMES],
        },
        "teleop.gmr_root_orientation": {
            "dtype": "float32",
            "shape": (4,),
            "names": None,
        },
        "teleop.gmr_frame_index": scalar_int,
        "teleop.gmr_source_timestamp_ns": scalar_int,
    }
    for side in ("left", "right"):
        features[f"action.gripper_{side}"] = {
            "dtype": "float32", "shape": (1,), "names": ["opening_raw"],
        }
        features[f"telemetry.hand_{side}_type"] = scalar_int
        features[f"telemetry.hand_{side}_state_type"] = scalar_int
        features[f"telemetry.gripper_{side}_hand_id"] = scalar_int
        for suffix in ("valid", "state_valid"):
            features[f"telemetry.gripper_{side}_{suffix}"] = {
                "dtype": "bool", "shape": (1,), "names": None,
            }
        for field in ("position", "velocity", "effort"):
            features[f"telemetry.hand_{side}_state_{field}_valid"] = {
                "dtype": "bool",
                "shape": (1,),
                "names": None,
            }
            features[f"observation.gripper_{side}.{field}"] = {
                "dtype": "float32", "shape": (1,),
                "names": ["opening_raw" if field == "position" else f"{field}_raw"],
            }
            features[f"telemetry.gripper_{side}_state_{field}_valid"] = {
                "dtype": "bool", "shape": (1,), "names": None,
            }
    for stream in ("state", "camera", "policy"):
        features[f"telemetry.{stream}_source_wall_ns"] = scalar_int
        features[f"telemetry.{stream}_bridge_received_wall_ns"] = scalar_int
        features[f"telemetry.{stream}_server_received_monotonic_ns"] = scalar_int
    for stream, (stream_height, stream_width) in (wrist_shapes or {}).items():
        features[f"observation.images.{stream}"] = {
            "dtype": "video",
            "shape": (stream_height, stream_width, 3),
            "names": ["height", "width", "channel"],
        }
        features[f"telemetry.{stream}_server_received_wall_ns"] = scalar_int
        features[f"telemetry.{stream}_source_wall_ns"] = scalar_int
        features[f"telemetry.{stream}_seq"] = scalar_int
        features[f"telemetry.{stream}_valid"] = {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        }
    return features


def _modality(*, wrist_cameras: bool = False) -> dict[str, Any]:
    video = {"ego_view": {"original_key": "observation.images.ego_view"}}
    if wrist_cameras:
        video.update(
            {
                "wrist_left": {"original_key": "observation.images.wrist_left"},
                "wrist_right": {"original_key": "observation.images.wrist_right"},
            }
        )
    modality = {
        "state": {
            "joint_pos": {"start": 0, "end": 31, "original_key": "observation.state"},
            "joint_vel": {"start": 31, "end": 62, "original_key": "observation.state"},
            "root_orientation_6d": {
                "start": 62,
                "end": 68,
                "original_key": "observation.state",
            },
            "base_ang_vel": {
                "start": 68,
                "end": 71,
                "original_key": "observation.state",
            },
            "hand_left_position": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_left.position",
            },
            "hand_left_velocity": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_left.velocity",
            },
            "hand_left_effort": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_left.effort",
            },
            "hand_right_position": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_right.position",
            },
            "hand_right_velocity": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_right.velocity",
            },
            "hand_right_effort": {
                "start": 0,
                "end": 6,
                "original_key": "observation.hand_right.effort",
            },
        },
        "action": {
            "wbc": {"start": 0, "end": 31, "original_key": "action.wbc"},
            "hand_left": {"start": 0, "end": 6, "original_key": "action.hand_left"},
            "hand_right": {"start": 0, "end": 6, "original_key": "action.hand_right"},
            "motion_token": {
                "start": 0,
                "end": 64,
                "original_key": "action.motion_token",
            },
        },
        "video": video,
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    for side in ("left", "right"):
        modality["action"][f"gripper_{side}"] = {
            "start": 0, "end": 1, "original_key": f"action.gripper_{side}",
        }
        for field in ("position", "velocity", "effort"):
            modality["state"][f"gripper_{side}_{field}"] = {
                "start": 0, "end": 1,
                "original_key": f"observation.gripper_{side}.{field}",
            }
    return modality


def _dataset_writer_main(
    config: dict[str, Any], work: Any, results: Any, error_event: Any
) -> None:
    """Start the writer without inheriting OpenCV or ZMQ threads/sockets."""
    # Terminal signals belong to the session process. The writer must finish
    # accepted samples/save requests even when that terminal closes.
    os.setsid()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    writer = T2DataExporter.__new__(T2DataExporter)
    writer.__dict__.update(config)
    writer.dataset = None
    writer.initial_yaw_inverse = None
    writer._outcomes = []
    writer._worker_error = None
    writer._work = work
    writer._results = results
    writer._worker_error_event = error_event
    writer._writer_loop()


class T2DataExporter:
    """Create a dataset lazily, then append/save one direct episode at a time."""

    def __init__(
        self,
        root: Path,
        task_selector: TaskSelector,
        robot_endpoint: str,
        *,
        wrist_cameras: bool = False,
        camera_width: int = DEFAULT_CAMERA_WIDTH,
        camera_height: int = DEFAULT_CAMERA_HEIGHT,
    ) -> None:
        if root.exists():
            raise FileExistsError(f"refusing to replace existing dataset: {root}")
        self.root = root
        self.task_selector = task_selector
        self.robot_endpoint = robot_endpoint
        self.wrist_cameras = wrist_cameras
        self.camera_width = int(camera_width)
        self.camera_height = int(camera_height)
        self.dataset: T2Dataset | None = None
        self.initial_yaw_inverse: np.ndarray | None = None
        self._outcomes: list[dict[str, Any]] = []
        context = mp.get_context("spawn")
        self._work = context.Queue()
        self._results = context.Queue()
        self._responses: dict[int, Any] = {}
        self._pending_saves: dict[int, bool] = {}
        self._next_request_id = 0
        self._worker_error: str | None = None
        self._worker_error_event = context.Event()
        self._closed = False
        self._pending_close_metadata: dict[str, Any] | None = None
        self._queued_frames = 0
        self._episode_index = 0
        self._recorded_episode_count = 0
        self._successful_episode_count = 0
        self._discarded_episode_count = 0
        config = dict(
            root=self.root,
            robot_endpoint=self.robot_endpoint,
            wrist_cameras=self.wrist_cameras,
            camera_width=self.camera_width,
            camera_height=self.camera_height,
        )
        self._worker = context.Process(
            target=_dataset_writer_main,
            args=(config, self._work, self._results, self._worker_error_event),
            name="t2-dataset-writer",
        )
        self._worker.daemon = True
        self._worker.start()

    @property
    def current_episode_index(self) -> int:
        return self._episode_index

    @property
    def buffered_frames(self) -> int:
        return self._queued_frames

    @property
    def recorded_episode_count(self) -> int:
        """Number of non-empty episodes successfully written so far."""

        return self._recorded_episode_count

    @property
    def successful_episode_count(self) -> int:
        """Number of written episodes that the operator did not discard."""

        return self._successful_episode_count

    @property
    def discarded_episode_count(self) -> int:
        """Number of written episodes explicitly marked as discarded."""

        return self._discarded_episode_count

    @property
    def collection_stats(self) -> dict[str, int]:
        """Return the live episode totals used by the operator status line."""

        if hasattr(self, "_results"):
            self._poll_results()
        return {
            "recorded": self.recorded_episode_count,
            "successful": self.successful_episode_count,
            "discarded": self.discarded_episode_count,
        }

    def reset_episode_orientation(self) -> None:
        self._raise_worker_error()
        self._wait_for("reset", None)

    def reset_episode_orientation_async(self) -> None:
        """Queue the reset at the next episode boundary without waiting for an older save."""

        self._raise_worker_error()
        self._work.put(("reset", None, None))

    def _create_dataset(
        self,
        width: int,
        height: int,
        wrist_shapes: dict[str, tuple[int, int]] | None = None,
    ) -> T2Dataset:
        dataset = T2Dataset.create(
            root=self.root,
            fps=int(FPS),
            features=_features(width, height, wrist_shapes),
            robot_type="booster_t2_eqds",
        )
        dataset.set_extra_info(
            {
                "script_config": {
                    "collector": "scripts/data_collection/run_exporter.py",
                    "robot_endpoint": self.robot_endpoint,
                    "data_source": "robot bridge only; no separate GMR subscription",
                    "policy_telemetry_is_required": False,
                    "modality_validity_semantics": (
                        "Validity is evaluated at the scheduled sample receive time using the collector's monotonic clock, "
                        "independently of processing delay. Received values are retained even when stale; "
                        "Missing values use zero placeholders; malformed state/policy/hand values are invalid. "
                        "Post-processing must check validity."
                    ),
                    "raw_archive": str(
                        self.root.with_name(self.root.name + ".raw") / "packets.bin"
                    ),
                    "raw_archive_semantics": (
                        "Recording sessions archive all received bridge wire payloads with collector wall/monotonic "
                        "timestamps independently of resampling; see booster_deploy.data_collection.raw.read_raw_packets. "
                        "Archive events mark episode boundaries. Direct T2DataExporter calls do not create a raw archive."
                    ),
                    "camera_placeholder_shape": [
                        self.camera_height,
                        self.camera_width,
                        3,
                    ],
                    "image_quality": {
                        "reference": "bridge JPEG decoded to uint8 RGB after legacy schema resize, before checkpoint preprocessing",
                        "spool_encoding": "bridge JPEG decoded once to uint8 RGB; incrementally encoded as lossless RGB video without raw-frame disk spooling",
                        "video_encoder": "libx264rgb",
                        "video_crf": 0,
                        "video_lossless": True,
                        "spatial_transform": "legacy INTER_AREA resize to first-frame schema on dimension mismatch; no crop",
                    },
                    "wrist_camera_semantics": "left/right wrist RGB streams from /boostercamera/lefthand/rgb and /boostercamera/righthand/rgb; dataset columns are enabled by default and can be disabled with --no-wrist-cameras; missing streams are retained as zero placeholders with validity metadata",
                    "hand_command_semantics": (
                        "action.hand_left/right are six-joint ROS Float64MultiArray command "
                        "targets from the configured left/right Revo2 position controller /commands "
                        "topics, in radians and canonical repository joint order; absent commands are zero, marked by "
                        "hand_*_valid=false, with telemetry sequence/timestamps set to -1"
                    ),
                    "hand_state_semantics": (
                        "observation.hand_left/right position, velocity, and effort are measured "
                        "six-joint ROS JointState feedback from /hand_left/joint_states and "
                        "/hand_right/joint_states, reordered by canonical joint name; stale feedback is retained "
                        "and marked hand_*_state_valid=false; absent or malformed feedback is zero-filled. "
                        "JointState velocity/effort may be absent: position is retained, missing fields "
                        "are zero with individual hand_*_state_<field>_valid=false; aggregate validity "
                        "requires all three measured fields"
                    ),
                    "end_effector_type_codes": {"missing_or_unobserved": 0, **HAND_TYPE_IDS},
                    "gripper_command_semantics": (
                        "action.gripper_left/right are independent EG2 SetInt32 value scalars in raw opening "
                        "units [0,1000], 0 closed and 1000 open; hand_id is recorded without conversion. "
                        "Six-joint action.hand_left/right remain Revo2-only. Each modality has separate validity. "
                        "telemetry.hand_*_type and hand_*_state_type identify command and feedback types independently; "
                        "shared telemetry.hand_* sequence/timestamps describe either interface."
                    ),
                    "gripper_state_semantics": (
                        "observation.gripper_left/right contain measured EG2 feedback. Live collection reads "
                        "open_len_act from /hand_left/state and /hand_right/state as position in raw opening units [0,1000]. "
                        "JointState feedback, when configured, retains driver units for velocity and effort. "
                        "No command-to-feedback substitution. Missing fields are zero and individually invalid; "
                        "aggregate state validity requires all fields. Stale values are retained but invalid. "
                        "Absent sides/modalities are zero-filled and invalid."
                    ),
                    "motion_token_semantics": "64D quantized motion token from the active EQDS or SMPL encoder",
                    "policy_input_kind_semantics": "0=missing, 1=EQDS motion_cmd[680], 2=SMPL smpl_input[900]; inactive input feature is zero-filled",
                    "wbc_semantics": (
                        "joint-limit-clamped command in Portal synced_action, before the later "
                        "effort-based LowCmd limit; converted from control to policy joint order"
                    ),
                    "policy_target_semantics": (
                        "dof_target_control is the policy-computed target retained as telemetry; "
                        "it is not the action.wbc training target"
                    ),
                    "gmr_semantics": (
                        "optional post-alignment RT reference from the same policy telemetry message; "
                        "teleop.gmr_valid is false when absent"
                    ),
                    "control_source_semantics": "telemetry.control_source: 0=paused/hold, 1=human/teleop, 2=VLA",
                },
                "discarded_episode_indices": [],
            }
        )
        modality_path = dataset.root / "meta" / "modality.json"
        modality_path.write_text(
            json.dumps(_modality(wrist_cameras=bool(wrist_shapes)), indent=2) + "\n",
            encoding="utf-8",
        )
        return dataset

    @staticmethod
    def _rgb(camera: dict[str, Any]) -> np.ndarray:
        bgr = cv2.imdecode(
            np.frombuffer(camera["jpeg"], dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if bgr is None:
            raise ValueError("cannot decode bridge JPEG")
        height, width = int(camera["height"]), int(camera["width"])
        if bgr.shape[:2] != (height, width):
            raise ValueError("bridge JPEG dimensions do not match its telemetry header")
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    @staticmethod
    def _reference_frame(policy: dict[str, Any]) -> dict[str, np.ndarray]:
        reference = policy.get("consumed_reference")
        if reference is None:
            return {
                "valid": np.asarray([False], dtype=np.bool_),
                "position": np.zeros(ACTION_DIM, dtype=np.float32),
                "velocity": np.zeros(ACTION_DIM, dtype=np.float32),
                "orientation": np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
                "frame_index": np.asarray([-1], dtype=np.int64),
                "source_timestamp": np.asarray([-1], dtype=np.int64),
            }
        # Retain only human teleoperation references in the GMR columns.
        if int(reference.get("control_source", 3)) not in (CONTROL_SOURCE_HUMAN, 3):
            return {
                "valid": np.asarray([False], dtype=np.bool_),
                "position": np.zeros(ACTION_DIM, dtype=np.float32),
                "velocity": np.zeros(ACTION_DIM, dtype=np.float32),
                "orientation": np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
                "frame_index": np.asarray([-1], dtype=np.int64),
                "source_timestamp": np.asarray([-1], dtype=np.int64),
            }
        return {
            "valid": np.asarray([True], dtype=np.bool_),
            "position": np.asarray(
                reference["joint_pos_control"], dtype=np.float32
            ).reshape(ACTION_DIM)[CONTROL_TO_POLICY],
            "velocity": np.asarray(
                reference["joint_vel_control"], dtype=np.float32
            ).reshape(ACTION_DIM)[CONTROL_TO_POLICY],
            "orientation": np.asarray(reference["root_quat"], dtype=np.float32).reshape(
                4
            ),
            "frame_index": np.asarray([int(reference["sample_idx"])], dtype=np.int64),
            "source_timestamp": np.asarray(
                [int(reference["sample_ns"])], dtype=np.int64
            ),
        }

    @staticmethod
    def _hand_row(hand: dict[str, Any] | None, side: str) -> np.ndarray:
        if hand is None:
            return np.zeros(HAND_DIM, dtype=np.float32)
        if hand.get("hand_type", "revo2") != "revo2":
            raise ValueError("six-joint hand columns only accept Revo2 commands")
        names = hand.get("joint_names")
        expected = HAND_JOINT_NAMES[side]
        if not isinstance(names, list) or len(names) != HAND_DIM:
            raise ValueError(f"{side} hand packet is missing six joint names")
        if len(set(names)) != HAND_DIM or set(names) != set(expected):
            raise ValueError(
                f"{side} hand joint names do not match configured canonical names"
            )
        positions = np.asarray(hand.get("position"), dtype=np.float32).reshape(-1)
        if positions.shape != (HAND_DIM,) or not np.all(np.isfinite(positions)):
            raise ValueError(f"{side} hand position must contain six finite values")
        return positions[[names.index(name) for name in expected]]

    @staticmethod
    def _hand_state_rows(
        hand_state: dict[str, Any] | None, side: str
    ) -> dict[str, np.ndarray]:
        zeros = {
            field: np.zeros(HAND_DIM, dtype=np.float32)
            for field in ("position", "velocity", "effort")
        }
        if hand_state is None:
            return zeros
        if hand_state.get("hand_type", "revo2") != "revo2":
            raise ValueError("six-joint hand columns only accept Revo2 feedback")
        names = hand_state.get("joint_names")
        expected = HAND_JOINT_NAMES[side]
        if not isinstance(names, list) or len(names) != HAND_DIM:
            raise ValueError(f"{side} hand state packet is missing six joint names")
        if len(set(names)) != HAND_DIM or set(names) != set(expected):
            raise ValueError(
                f"{side} hand state joint names do not match configured canonical names"
            )
        order = [names.index(name) for name in expected]
        rows: dict[str, np.ndarray] = {}
        for field in ("position", "velocity", "effort"):
            values = np.asarray(hand_state.get(field), dtype=np.float32).reshape(-1)
            if values.shape != (HAND_DIM,) or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"{side} hand state {field} must contain six finite values"
                )
            rows[field] = (
                values[order]
                if hand_state.get("field_valid", {}).get(field, True)
                else np.zeros(HAND_DIM, dtype=np.float32)
            )
        return rows

    @staticmethod
    def _gripper_frame(side: str, command, feedback, validity) -> dict[str, np.ndarray]:
        frame = {}
        for suffix, packet in (("type", command), ("state_type", feedback)):
            hand_type = (packet or {}).get("hand_type", "revo2")
            type_id = HAND_TYPE_IDS.get(hand_type, 0) if isinstance(hand_type, str) and packet is not None else 0
            frame[f"telemetry.hand_{side}_{suffix}"] = np.asarray([type_id], dtype=np.int64)

        def value(packet, field):
            if packet is None or packet.get("hand_type", "revo2") != "eg2":
                return np.zeros(1, dtype=np.float32), False
            names = packet.get("joint_names")
            try:
                if names is not None and (
                    not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str) or not names[0]
                ):
                    raise ValueError("EG2 requires one joint name")
                return hand_vector(f"gripper_{side}.{field}", packet.get(field), hand_type="eg2", field=field), True
            except (TypeError, ValueError, OverflowError):
                return np.zeros(1, dtype=np.float32), False

        positions, readable = value(command, "position")
        frame[f"action.gripper_{side}"] = positions
        frame[f"telemetry.gripper_{side}_valid"] = np.asarray(
            [readable and bool(validity.get(f"hand_{side}", command is not None))], dtype=np.bool_
        )
        hand_id = (command or {}).get("hand_id", -1) if readable else -1
        if type(hand_id) is not int or not 0 <= hand_id <= 255:
            hand_id = -1
        frame[f"telemetry.gripper_{side}_hand_id"] = np.asarray([hand_id], dtype=np.int64)
        field_validity = []
        for field in ("position", "velocity", "effort"):
            values, readable = value(feedback, field)
            measured = bool((feedback or {}).get("field_valid", {}).get(field, True))
            valid = readable and measured and bool(validity.get(f"hand_state_{side}", feedback is not None))
            frame[f"observation.gripper_{side}.{field}"] = values if measured else np.zeros(1, dtype=np.float32)
            frame[f"telemetry.gripper_{side}_state_{field}_valid"] = np.asarray([valid], dtype=np.bool_)
            field_validity.append(valid)
        frame[f"telemetry.gripper_{side}_state_valid"] = np.asarray([all(field_validity)], dtype=np.bool_)
        return frame

    def _add_sample_sync(self, sample: BridgeSample, *, task: str) -> None:
        if sample.control_source is not None:
            self._vla_episode_sources = getattr(self, "_vla_episode_sources", None) or set()
            self._vla_episode_sources.add(sample.control_source)
        validity = sample.modality_valid or {}
        rgb = (
            self._rgb(sample.camera)
            if sample.camera is not None
            else np.zeros((self.camera_height, self.camera_width, 3), dtype=np.uint8)
        )
        height, width = rgb.shape[:2]
        wrists = (
            {"wrist_left": sample.wrist_left, "wrist_right": sample.wrist_right}
            if self.wrist_cameras
            else {}
        )
        wrist_rgb = {
            name: self._rgb(camera)
            for name, camera in wrists.items()
            if camera is not None
        }
        if self.wrist_cameras:
            # Keep the fixed LeRobot video schema even when a wrist stream is
            # absent at a tick; the validity bit tells post-processing that
            # this placeholder must not be used as an observation.
            fallback = next(iter(wrist_rgb.values()), rgb)
            for name in ("wrist_left", "wrist_right"):
                if name not in wrist_rgb:
                    wrist_rgb[name] = np.zeros_like(fallback)
        wrist_shapes = {name: image.shape[:2] for name, image in wrist_rgb.items()}
        if self.dataset is None:
            self.dataset = self._create_dataset(width, height, wrist_shapes)
        else:
            expected_height, expected_width = self.dataset.meta.shapes[
                "observation.images.ego_view"
            ][:2]
            if (height, width) != (expected_height, expected_width):
                rgb = cv2.resize(
                    rgb, (expected_width, expected_height), interpolation=cv2.INTER_AREA
                )
        for name, image in wrist_rgb.items():
            expected_height, expected_width = self.dataset.meta.shapes[
                f"observation.images.{name}"
            ][:2]
            if image.shape[:2] != (expected_height, expected_width):
                wrist_rgb[name] = cv2.resize(
                    image,
                    (expected_width, expected_height),
                    interpolation=cv2.INTER_AREA,
                )

        state_valid = bool(
            (sample.modality_valid or {}).get("state", sample.state is not None)
        )
        policy_valid = bool(
            (sample.modality_valid or {}).get("policy", sample.policy is not None)
        ) and bool((sample.policy or {}).get("action_valid", True))
        try:
            state, self.initial_yaw_inverse = (
                _state_row(sample.state, self.initial_yaw_inverse)
                if sample.state is not None
                else (np.zeros(STATE_DIM, dtype=np.float32), self.initial_yaw_inverse)
            )
        except (KeyError, TypeError, ValueError):
            state, state_valid = np.zeros(STATE_DIM, dtype=np.float32), False
        policy = sample.policy or {}
        motion_cmd = np.zeros(POLICY_DIMS["motion_cmd"], dtype=np.float32)
        smpl_input = np.zeros(POLICY_DIMS["smpl_input"], dtype=np.float32)
        policy_input_kind = 0
        robot_state = np.zeros(POLICY_DIMS["robot_state"], dtype=np.float32)
        normalized_action = np.zeros(POLICY_DIMS["normalized_action"], dtype=np.float32)
        dof_target = np.zeros(ACTION_DIM, dtype=np.float32)
        motion_token = np.zeros(MOTION_TOKEN_DIM, dtype=np.float32)
        action_wbc = np.zeros(ACTION_DIM, dtype=np.float32)
        policy_readable = sample.policy is not None
        if policy_readable:
            try:
                if "motion_cmd" in policy:
                    motion_cmd = np.asarray(policy["motion_cmd"], dtype=np.float32).reshape(
                        POLICY_DIMS["motion_cmd"]
                    )
                    policy_input_kind = 1
                elif "smpl_input" in policy:
                    smpl_input = np.asarray(policy["smpl_input"], dtype=np.float32).reshape(
                        POLICY_DIMS["smpl_input"]
                    )
                    policy_input_kind = 2
                else:
                    policy_input_kind = 0
                robot_state = np.asarray(
                    policy["robot_state"], dtype=np.float32
                ).reshape(POLICY_DIMS["robot_state"])
                normalized_action = np.asarray(
                    policy["normalized_action"], dtype=np.float32
                ).reshape(POLICY_DIMS["normalized_action"])
                dof_target = np.asarray(
                    policy["dof_target_control"], dtype=np.float32
                ).reshape(ACTION_DIM)
                motion_token = np.asarray(
                    policy["motion_token"], dtype=np.float32
                ).reshape(MOTION_TOKEN_DIM)
                action_wbc = _wbc_row(policy)
            except (KeyError, TypeError, ValueError):
                policy_readable = False
        policy_valid = policy_valid and policy_readable
        if not policy_readable:
            motion_cmd = np.zeros(POLICY_DIMS["motion_cmd"], dtype=np.float32)
            smpl_input = np.zeros(POLICY_DIMS["smpl_input"], dtype=np.float32)
            policy_input_kind = 0
            robot_state = np.zeros(POLICY_DIMS["robot_state"], dtype=np.float32)
            normalized_action = np.zeros(ACTION_DIM, dtype=np.float32)
            dof_target = np.zeros(ACTION_DIM, dtype=np.float32)
            motion_token = np.zeros(MOTION_TOKEN_DIM, dtype=np.float32)
            action_wbc = np.zeros(ACTION_DIM, dtype=np.float32)
        reference = self._reference_frame(policy if policy_readable else {})
        reference["valid"] &= policy_valid
        latency = policy.get("inference_latency_ns")
        try:
            hand_left_valid = bool(
                validity.get("hand_left", sample.hand_left is not None)
            )
            hand_left_row = self._hand_row(sample.hand_left, "left")
        except (KeyError, TypeError, ValueError):
            hand_left_row = np.zeros(HAND_DIM, dtype=np.float32)
            hand_left_valid = False
        try:
            hand_right_valid = bool(
                validity.get("hand_right", sample.hand_right is not None)
            )
            hand_right_row = self._hand_row(sample.hand_right, "right")
        except (KeyError, TypeError, ValueError):
            hand_right_row = np.zeros(HAND_DIM, dtype=np.float32)
            hand_right_valid = False
        hand_state_validity = sample.modality_valid or {}
        try:
            hand_state_left_valid = bool(
                hand_state_validity.get(
                    "hand_state_left", sample.hand_state_left is not None
                )
            )
            hand_state_left_rows = self._hand_state_rows(
                sample.hand_state_left, "left"
            )
        except (KeyError, TypeError, ValueError):
            hand_state_left_rows = self._hand_state_rows(None, "left")
            hand_state_left_valid = False
        try:
            hand_state_right_valid = bool(
                hand_state_validity.get(
                    "hand_state_right", sample.hand_state_right is not None
                )
            )
            hand_state_right_rows = self._hand_state_rows(
                sample.hand_state_right, "right"
            )
        except (KeyError, TypeError, ValueError):
            hand_state_right_rows = self._hand_state_rows(None, "right")
            hand_state_right_valid = False
        field_flags = {}
        for side, feedback, fresh in (
            ("left", sample.hand_state_left, hand_state_left_valid),
            ("right", sample.hand_state_right, hand_state_right_valid),
        ):
            for field in ("position", "velocity", "effort"):
                field_flags[f"telemetry.hand_{side}_state_{field}_valid"] = np.asarray(
                    [
                        fresh
                        and bool(
                            (feedback or {}).get("field_valid", {}).get(field, True)
                        )
                    ],
                    dtype=np.bool_,
                )
        hand_state_left_valid = all(
            bool(field_flags[f"telemetry.hand_left_state_{field}_valid"][0])
            for field in ("position", "velocity", "effort")
        )
        hand_state_right_valid = all(
            bool(field_flags[f"telemetry.hand_right_state_{field}_valid"][0])
            for field in ("position", "velocity", "effort")
        )
        frame = {
            **field_flags,
            **self._gripper_frame("left", sample.hand_left, sample.hand_state_left, validity),
            **self._gripper_frame("right", sample.hand_right, sample.hand_state_right, validity),
            "task": task,
            "telemetry.sample_wall_ns": np.asarray(
                [sample.sample_wall_ns], dtype=np.int64
            ),
            "telemetry.sample_monotonic_ns": np.asarray(
                [sample.sample_monotonic_ns], dtype=np.int64
            ),
            "telemetry.processing_delay_ns": np.asarray(
                [sample.processing_delay_ns], dtype=np.int64
            ),
            "observation.images.ego_view": rgb,
            "observation.state": np.asarray(state, dtype=np.float32).reshape(STATE_DIM),
            "observation.hand_left.position": hand_state_left_rows["position"],
            "observation.hand_left.velocity": hand_state_left_rows["velocity"],
            "observation.hand_left.effort": hand_state_left_rows["effort"],
            "observation.hand_right.position": hand_state_right_rows["position"],
            "observation.hand_right.velocity": hand_state_right_rows["velocity"],
            "observation.hand_right.effort": hand_state_right_rows["effort"],
            "action.wbc": action_wbc,
            "action.hand_left": hand_left_row,
            "action.hand_right": hand_right_row,
            "action.motion_token": motion_token,
            "telemetry.policy_motion_cmd": motion_cmd,
            "telemetry.policy_smpl_input": smpl_input,
            "telemetry.policy_input_kind": np.asarray([policy_input_kind], dtype=np.int64),
            "telemetry.policy_robot_state": robot_state,
            "telemetry.policy_normalized_action": normalized_action,
            "telemetry.policy_dof_target_control": dof_target[CONTROL_TO_POLICY],
            "telemetry.state_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.state is None
                    else sample.state["server_received_wall_ns"]
                ],
                dtype=np.int64,
            ),
            "telemetry.camera_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.camera is None
                    else sample.camera["server_received_wall_ns"]
                ],
                dtype=np.int64,
            ),
            "telemetry.policy_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.policy is None
                    else sample.policy["server_received_wall_ns"]
                ],
                dtype=np.int64,
            ),
            "telemetry.state_seq": np.asarray(
                [-1 if sample.state is None else int(sample.state["seq"])],
                dtype=np.int64,
            ),
            "telemetry.camera_seq": np.asarray(
                [-1 if sample.camera is None else int(sample.camera["seq"])],
                dtype=np.int64,
            ),
            "telemetry.policy_seq": np.asarray(
                [-1 if sample.policy is None else int(sample.policy["seq"])],
                dtype=np.int64,
            ),
            "telemetry.state_valid": np.asarray([state_valid], dtype=np.bool_),
            "telemetry.camera_valid": np.asarray(
                [
                    bool(
                        (sample.modality_valid or {}).get(
                            "camera", sample.camera is not None
                        )
                    )
                ],
                dtype=np.bool_,
            ),
            "telemetry.policy_valid": np.asarray([policy_valid], dtype=np.bool_),
            "telemetry.hand_left_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_left is None
                    else int(sample.hand_left["server_received_wall_ns"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_right_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_right is None
                    else int(sample.hand_right["server_received_wall_ns"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_left_source_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_left is None
                    else int(sample.hand_left.get("source_wall_ns", -1))
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_right_source_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_right is None
                    else int(sample.hand_right.get("source_wall_ns", -1))
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_left_seq": np.asarray(
                [-1 if sample.hand_left is None else int(sample.hand_left["seq"])],
                dtype=np.int64,
            ),
            "telemetry.hand_right_seq": np.asarray(
                [-1 if sample.hand_right is None else int(sample.hand_right["seq"])],
                dtype=np.int64,
            ),
            "telemetry.hand_left_valid": np.asarray([hand_left_valid], dtype=np.bool_),
            "telemetry.hand_right_valid": np.asarray(
                [hand_right_valid], dtype=np.bool_
            ),
            "telemetry.hand_left_state_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_state_left is None
                    else int(sample.hand_state_left["server_received_wall_ns"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_right_state_server_received_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_state_right is None
                    else int(sample.hand_state_right["server_received_wall_ns"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_left_state_source_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_state_left is None
                    else int(sample.hand_state_left.get("source_wall_ns", -1))
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_right_state_source_wall_ns": np.asarray(
                [
                    -1
                    if sample.hand_state_right is None
                    else int(sample.hand_state_right.get("source_wall_ns", -1))
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_left_state_seq": np.asarray(
                [
                    -1
                    if sample.hand_state_left is None
                    else int(sample.hand_state_left["seq"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_right_state_seq": np.asarray(
                [
                    -1
                    if sample.hand_state_right is None
                    else int(sample.hand_state_right["seq"])
                ],
                dtype=np.int64,
            ),
            "telemetry.hand_left_state_valid": np.asarray(
                [hand_state_left_valid], dtype=np.bool_
            ),
            "telemetry.hand_right_state_valid": np.asarray(
                [hand_state_right_valid], dtype=np.bool_
            ),
            "telemetry.policy_inference_latency_ns": np.asarray(
                [-1 if latency is None else latency], dtype=np.int64
            ),
            "telemetry.control_source": np.asarray(
                [int(sample.control_source if sample.control_source is not None
                     else policy.get("control_source", CONTROL_SOURCE_HUMAN))],
                dtype=np.int64,
            ),
            "teleop.gmr_valid": reference["valid"],
            "teleop.gmr_joint_position": reference["position"],
            "teleop.gmr_joint_velocity": reference["velocity"],
            "teleop.gmr_root_orientation": reference["orientation"],
            "teleop.gmr_frame_index": reference["frame_index"],
            "teleop.gmr_source_timestamp_ns": reference["source_timestamp"],
        }
        for name, packet in (
            ("state", sample.state),
            ("camera", sample.camera),
            ("policy", sample.policy),
        ):
            for field, source in (
                ("source_wall_ns", "source_wall_ns"),
                ("bridge_received_wall_ns", "received_wall_ns"),
                ("server_received_monotonic_ns", "server_received_monotonic_ns"),
            ):
                frame[f"telemetry.{name}_{field}"] = np.asarray(
                    [int((packet or {}).get(source, -1))], dtype=np.int64
                )
        for name, image in wrist_rgb.items():
            camera = wrists[name]
            frame[f"observation.images.{name}"] = image
            frame[f"telemetry.{name}_server_received_wall_ns"] = np.asarray(
                [-1 if camera is None else camera["server_received_wall_ns"]],
                dtype=np.int64,
            )
            frame[f"telemetry.{name}_source_wall_ns"] = np.asarray(
                [-1 if camera is None else camera.get("source_wall_ns", -1)],
                dtype=np.int64,
            )
            frame[f"telemetry.{name}_seq"] = np.asarray(
                [-1 if camera is None else int(camera["seq"])], dtype=np.int64
            )
            frame[f"telemetry.{name}_valid"] = np.asarray(
                [bool(validity.get(name, camera is not None))], dtype=np.bool_
            )
        self.dataset.add_frame(frame)
        models = getattr(self, "_episode_models", [])
        model = (sample.policy or {}).get("model")
        if isinstance(model, dict) and model not in models:
            models.append(dict(model))
        self._episode_models = models

    def add_sample(self, sample: BridgeSample) -> None:
        """Queue the capture-time snapshot; writer latency never changes its validity."""
        self._raise_worker_error()
        self._work.put(("sample", (sample, self.task_selector.current), None))
        self._queued_frames += 1

    def _save_episode_sync(
        self,
        *,
        discarded: bool,
        task: str,
        auto_saved: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        if self.dataset is None:
            return None
        length = int(self.dataset.episode_buffer["size"])
        if length == 0:
            return None
        episode_index = int(self.dataset.episode_buffer["episode_index"])
        self.dataset.save_episode(discarded=discarded)
        self._outcomes.append(
            {
                "episode_index": episode_index,
                "outcome": "discarded" if discarded else "unreviewed",
                "length": length,
                "sample_count": length,
                "task": task,
                "auto_saved_on_exit": auto_saved,
                "models": getattr(self, "_episode_models", []),
            }
        )
        if metadata:
            self._outcomes[-1].update(
                {key: value for key, value in metadata.items() if key != "session_stats"}
            )
            session_stats = metadata.get("session_stats")
        else:
            session_stats = None
        sources = getattr(self, "_vla_episode_sources", None)
        if sources is not None:
            self._outcomes[-1].update(
                data_source="vla_intervention" if 1 in sources else "vla",
                control_sources=sorted(sources),
            )
            self._vla_episode_sources = None
        self._write_outcomes()
        self._episode_models = []
        if session_stats:
            stats_path = self.dataset.root / "meta" / "recording_stats.json"
            _atomic_json(stats_path, session_stats)
        return length

    def _write_outcomes(self) -> None:
        if self.dataset is None:
            return
        output = self.dataset.root / "meta" / "episode_outcomes.jsonl"
        _atomic_text(
            output,
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in self._outcomes),
        )
        self.dataset.persist_extra_info()

    def _writer_loop(self) -> None:
        while True:
            kind, payload, request_id = self._work.get()
            try:
                if kind == "sample":
                    sample, task = payload
                    self._add_sample_sync(sample, task=task)
                elif kind == "save":
                    discarded, task, metadata = payload
                    value = self._save_episode_sync(
                        discarded=bool(discarded), task=str(task), metadata=metadata
                    )
                    self._results.put((request_id, "ok", value))
                elif kind == "reset":
                    self.initial_yaw_inverse = None
                    if request_id is not None:
                        self._results.put((request_id, "ok", None))
                elif kind == "close":
                    task, metadata = (
                        payload if isinstance(payload, tuple) else (payload, None)
                    )
                    length = None
                    if self.dataset is not None:
                        length = self._save_episode_sync(
                            discarded=False,
                            task=str(task),
                            auto_saved=True,
                            metadata=metadata,
                        )
                        self.dataset.finalize()
                    self._results.put((request_id, "ok", length))
                    return
            except Exception as error:
                self._worker_error = f"{type(error).__name__}: {error}"
                self._worker_error_event.set()
                self._results.put(
                    (request_id, "error", f"{type(error).__name__}: {error}")
                )
                # A failed writer cannot safely continue consuming later
                # frames. Exit so the foreground process reports a hard
                # capture failure instead of appearing to make progress.
                return

    def _raise_worker_error(self) -> None:
        self._poll_results()
        if self._worker_error is not None:
            raise RuntimeError(
                f"asynchronous dataset writer failed: {self._worker_error}"
            )
        if not self._worker.is_alive() and self._worker.exitcode not in (None, 0):
            raise RuntimeError(
                f"asynchronous dataset writer exited with status {self._worker.exitcode}"
            )

    def _poll_results(self) -> None:
        if getattr(self, "_closed", False):
            return
        while True:
            try:
                request_id, status, value = self._results.get_nowait()
            except queue.Empty:
                return
            self._handle_result(request_id, status, value)

    def _handle_result(self, request_id: int, status: str, value: Any) -> None:
        if status == "error":
            self._worker_error = str(value)
            self._worker_error_event.set()
            return
        request_key = int(request_id)
        discarded = self._pending_saves.pop(request_key, None)
        if discarded is not None:
            length = None if value is None else int(value)
            if length is not None:
                self._recorded_episode_count += 1
                if discarded:
                    self._discarded_episode_count += 1
                else:
                    self._successful_episode_count += 1
            return
        self._responses[request_key] = value

    def _wait_for(self, kind: str, payload: Any) -> Any:
        request_id = self._next_request_id
        self._next_request_id += 1
        self._work.put((kind, payload, request_id))
        while request_id not in self._responses:
            self._poll_results()
            self._raise_worker_error()
            try:
                response_id, status, value = self._results.get(timeout=0.2)
            except queue.Empty:
                if self._worker_error_event.is_set():
                    self._raise_worker_error()
                if not self._worker.is_alive():
                    self._poll_results()
                    if request_id not in self._responses:
                        raise RuntimeError(
                            f"dataset writer exited before completing {kind} "
                            f"(exit status {self._worker.exitcode})"
                        )
                continue
            self._handle_result(response_id, status, value)
            self._raise_worker_error()
        return self._responses.pop(request_id)

    def save_episode(
        self, *, discarded: bool, metadata: dict[str, Any] | None = None
    ) -> int | None:
        self._raise_worker_error()
        value = self._wait_for(
            "save", (discarded, self.task_selector.current, metadata)
        )
        length = None if value is None else int(value)
        self._queued_frames = 0
        if length is not None:
            self._episode_index += 1
            self._recorded_episode_count += 1
            if discarded:
                self._discarded_episode_count += 1
            else:
                self._successful_episode_count += 1
        return length

    def save_episode_async(
        self, *, discarded: bool, metadata: dict[str, Any] | None = None
    ) -> bool:
        """Queue an episode save and return immediately so capture can continue."""

        self._raise_worker_error()
        if self._queued_frames == 0:
            return False
        request_id = self._next_request_id
        self._next_request_id += 1
        self._pending_saves[request_id] = bool(discarded)
        self._work.put(
            (
                "save",
                (bool(discarded), self.task_selector.current, dict(metadata or {})),
                request_id,
            )
        )
        self._queued_frames = 0
        self._episode_index += 1
        return True

    @property
    def pending_save_count(self) -> int:
        self._poll_results()
        return len(self._pending_saves)

    def close(self) -> None:
        """Finish queued saves and preserve any unsaved frames before exiting."""

        if self._closed:
            return
        try:
            self._raise_worker_error()
            if not self._worker.is_alive():
                raise RuntimeError(
                    "dataset writer exited before shutdown "
                    f"(exit status {self._worker.exitcode})"
                )
            had_unsaved_frames = self._queued_frames > 0
            close_metadata = self._pending_close_metadata
            self._pending_close_metadata = None
            length = self._wait_for(
                "close", (self.task_selector.current, close_metadata)
            )
            if had_unsaved_frames and length is not None:
                self._episode_index += 1
                self._recorded_episode_count += 1
                self._successful_episode_count += 1
            self._queued_frames = 0
            self._worker.join(timeout=5.0)
            self._raise_worker_error()
        finally:
            if self._worker.is_alive():
                self._worker.terminate()
                self._worker.join(timeout=5.0)
                if self._worker.is_alive():
                    self._worker.kill()
                    self._worker.join()
            # A failed child may leave a full input pipe; never wait for that
            # feeder to deliver data after the consumer has exited.
            self._work.cancel_join_thread()
            self._work.close()
            self._results.close()
            self._results.join_thread()
            self._closed = True


class T2RecordingSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.tasks = TaskSelector(args.task_prompt, args.task_file)
        name = args.dataset_name or f"t2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output = Path(args.root_output_dir).expanduser().resolve() / name
        archive_directory = self.output.with_name(self.output.name + ".raw")
        if archive_directory.exists():
            raise FileExistsError(f"refusing to replace raw archive: {archive_directory}")
        pico_directory = self.output.with_name(self.output.name + ".pico.raw")
        if args.input_source in {"pico", "vla"} and pico_directory.exists():
            raise FileExistsError(f"refusing to replace PICO raw archive: {pico_directory}")
        self.exporter = T2DataExporter(
            self.output,
            self.tasks,
            args.robot_endpoint,
            wrist_cameras=args.enable_wrist_cameras,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
        )
        self.bridge = RobotBridgeSubscriber(
            args.robot_endpoint,
            archive_directory=archive_directory,
            archive_enabled=args.mode == "collection",
            end_effector_limits={
                hand_type: getattr(args, f"{hand_type}_max_position_error", default)
                for hand_type, default in DEFAULT_POSITION_LIMITS.items()
            },
            max_hand_age_ms=args.max_hand_age_ms,
        )
        pico_host = urlparse(args.robot_endpoint).hostname or args.keyboard_host
        self.pico_raw = (
            PicoRawRecorder(
                getattr(args, "pico_raw_endpoint", None) or f"tcp://{pico_host}:5581",
                pico_directory,
            )
            if args.input_source in {"pico", "vla"} else None
        )
        if self.pico_raw is not None and args.input_source == "vla":
            self.pico_raw.set_enabled(True)
        self.vla_events = (
            VlaEventReceiver(args.vla_event_bind)
            if getattr(args, "vla_event_bind", None) else None
        )
        self.controls = RecordingControls(
            args.keyboard_host,
            args.keyboard_port,
            read_terminal=not args.no_terminal_controls and not getattr(args, "deployment_config", None),
            remote_events=args.input_source == "pico",
        )
        self.recording = False
        self._capture_wall_ns = 0
        self._capture_monotonic_ns = 0
        self._sample_index = 0
        self._invalid_modalities: list[str] = []
        self._processing_delay_ns = 0
        self.counts: Counter[str] = Counter()
        self._last_warning_reason: str | None = None
        self._last_status_s = -float("inf")
        self._status_inline = bool(sys.stdout.isatty())
        self._status_line_active = False
        self._status_line_count = 0
        self._panel_notice: str | None = None
        self._last_save_discarded = False
        self._pending_task_prompt: str | None = None
        self._exporter_status_lock = threading.Lock()
        self._exporter_status = {
            "recorded": 0, "successful": 0, "discarded": 0, "pending_saves": 0,
        }
        self._vla_control_source = 2
        self._vla_control_generation: int | None = None
        self._vla_phase_ns = 0
        self._vla_phase = "idle"
        self._vla_last_event: str | None = None
        self._total_recording_duration_s = 0.0
        self._discarded_recording_duration_s = 0.0
        self._total_intervention_duration_ns = 0
        self._episode_intervention_duration_ns = 0
        self._pico_intervention_start_ns: int | None = None
        self._duration_lock = threading.Lock()
        self._shutdown_signal: str | None = None
        self._shutting_down = False
        self._robot_stop_available = bool(getattr(args, "teleop_dashboard_url", None)) or all(
            getattr(args, name, None)
            for name in (
                "robot_stop_target",
                "robot_stop_control_socket",
                "robot_stop_session",
            )
        )
        self._robot_stop_lock = threading.Lock()
        self._robot_stop_status = "ready" if self._robot_stop_available else "unavailable"
        self._robot_stop_error: str | None = None
        self._robot_stop_thread: threading.Thread | None = None
        self._mode = args.mode
        self._pending_service_operation: str | None = None
        self._pending_bridge_reset = False
        self.robot_services = RobotServices(
            target=getattr(args, "robot_stop_target", None),
            control_socket=getattr(args, "robot_stop_control_socket", None),
            session=getattr(args, "robot_stop_session", None),
        )
        self._robot_services_started = False
        deployment = None
        if getattr(args, "deployment_config", None):
            deployment = ConsoleDeployment.from_file(REPO_ROOT, args.deployment_config, args.input_source)
        elif getattr(args, "vla_deployment", False):
            deployment = ConsoleDeployment(root=REPO_ROOT, remote=True)
        self.web_dashboard = (
            None
            if args.no_web_dashboard
            else ExporterWebDashboard(
                bind=args.web_bind,
                port=args.web_port,
                bridge=self.bridge,
                status_provider=self._web_status,
                vla_monitor_url=getattr(args, "vla_monitor_url", None),
                teleop_dashboard_url=getattr(args, "teleop_dashboard_url", None),
                deployment=deployment,
                console_config=None if args.input_source != "vla" else {
                    "kind": "booster-vla-console", "version": 1,
                    "robot_endpoint": args.robot_endpoint,
                    "event_bind": getattr(args, "vla_event_bind", None),
                    "monitor_url": getattr(args, "vla_monitor_url", None) or "off",
                    "model_selection": "web" if getattr(args, "vla_deployment", False) else "off",
                    "task_prompt": args.task_prompt,
                    "root_output_dir": str(self.output.parent),
                    "dataset_name": self.output.name,
                },
            )
        )

    def _clear_status_line(self) -> None:
        """Remove the live status line before printing a persistent message."""

        if not self._status_line_active:
            return
        if self._status_inline:
            print("\033[2J\033[H", end="", flush=True)
        self._status_line_active = False

    def _print_task(self) -> None:
        self._clear_status_line()
        print(
            _operator_banner(
                "ready",
                "TASK SELECTED",
                [
                    f"Task [{self.tasks.position}]: {self.tasks.current}",
                    "Task changes apply to the next episode.",
                ],
            ),
            flush=True,
        )

    def _print_status(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_status_s < self.args.status_interval:
            return
        self._last_status_s = now
        vla_enabled = getattr(self, "vla_events", None) is not None
        control_phase = getattr(self, "_vla_phase", "idle")
        control_labels = {
            "idle": "WALKING",
            "vla": "VLA DEPLOYMENT",
            "paused": "PICO TAKEOVER PAUSED · HOLD",
            "pico": "PICO TAKEOVER",
        }
        phase = (
            control_labels.get(control_phase, "VLA STATE UNKNOWN")
            if vla_enabled
            else ("RECORDING" if self.recording else "IDLE")
        )
        if self._panel_notice and not vla_enabled:
            phase = self._panel_notice
        capture_stats = self._recording_duration_stats()
        stats = self._exporter_status_snapshot()
        metrics = self.bridge.metrics_snapshot()
        effector_line = ""
        if self._mode == "collection":
            effector_status = []
            for side, item in self.bridge.end_effector_snapshot().items():
                status = item["status"].replace("_", " ")
                if "error" in item:
                    joint = f" {item['joint']}" if item["joint"] else ""
                    status += (
                        f" ({item['command']:.3g} cmd, {item['feedback']:.3g} feedback, "
                        f"Δ={item['error']:.3g}/{item['limit']:.3g} {item['unit']}{joint})"
                    )
                effector_status.append(f"{side}: {status}")
            effector_line = "End effectors | " + " | ".join(effector_status)
        deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
        if deployment is not None:
            deployment.observe(metrics)
        lines = [
            f"T2 DATA EXPORTER | {phase} | task={self.tasks.current}"
            + (f" | capture={'RECORDING' if self.recording else self._panel_notice or 'IDLE'}" if vla_enabled else ""),
            f"episode={self.exporter.current_episode_index} frames={self.exporter.buffered_frames} | "
            f"recorded={stats['recorded']} successful={stats['successful']} discarded={stats['discarded']}",
            f"samples={self.counts.get('recorded', 0)} total={capture_stats['total_s']:.1f}s "
            f"PICO intervention={capture_stats['intervention_s']:.1f}s",
            "",
            "STREAM             FPS   AGE ms  NET ms  SRC ms   SEQ",
        ]
        for key in (
            "state",
            "ego_view",
            "policy",
            "wrist_left",
            "wrist_right",
            "hand_left",
            "hand_right",
        ):
            m = metrics[key]

            def fmt(value: Any, spec: str) -> str:
                return "-" if value is None else format(value, spec)

            lines.append(
                f"{key:<16} {fmt(m['fps'], '5.1f')} {fmt(m['age_ms'], '7.0f')} {fmt(m['net_ms'], '7.1f')} {fmt(m['source_ms'], '7.1f')} {fmt(m['seq'], '6.0f')}"
            )
        if effector_line:
            lines.append(effector_line)
        lines += [
            "",
            f"queue={self.bridge.pending_packets} raw_queue={self.bridge.archive.pending if self.bridge.archive else 0} "
            f"processing_delay={self._processing_delay_ns / 1e6:.0f}ms "
            f"decode_errors={self.bridge.counts.get('decode_error', 0)}",
            f"Invalid modalities: {', '.join(self._invalid_modalities) or 'none'}",
            "Controls: c=start/stop/save  x=discard  n/arrow=task",
        ]
        status = "\n".join(lines)
        if self._status_inline:
            if vla_enabled:
                color = {
                    "idle": "\033[32m",
                    "vla": "\033[35m",
                    "paused": "\033[33m",
                    "pico": "\033[31m",
                }.get(control_phase, "\033[36m")
            else:
                color = (
                    "\033[32m"
                    if phase == "RECORDING"
                    else (
                        "\033[33m"
                        if phase in {"SAVING", "DISCARDING", "WAITING"}
                        else "\033[36m"
                    )
                )
            print("\033[2J\033[H" + color + status + "\033[0m", end="\n", flush=True)
            self._status_line_active = True
        else:
            print(
                f"[T2 collection] {phase} episode={self.exporter.current_episode_index} "
                f"frames={self.exporter.buffered_frames} samples={self.counts.get('recorded', 0)} "
                f"total={capture_stats['total_s']:.1f}s PICO={capture_stats['intervention_s']:.1f}s",
                flush=True,
            )
            if effector_line:
                print(effector_line, flush=True)

    def _web_status(self) -> dict[str, Any]:
        """Return one dashboard state snapshot without touching recording state."""

        metrics = self.bridge.metrics_snapshot()

        def web_metric(name: str) -> dict[str, Any]:
            metric = metrics[name]
            age_ms = metric["age_ms"]
            return {
                "fps": metric["fps"],
                "age_ms": age_ms,
                "net_ms": metric["net_ms"],
                "seq": metric["seq"],
                "online": age_ms is not None
                and age_ms <= self.args.web_stream_stale_ms,
            }

        streams = {
            name: web_metric(name) for name in ("ego_view", "wrist_left", "wrist_right")
        }
        telemetry = {
            name: web_metric(name)
            for name in ("state", "policy", "hand_left", "hand_right", "hand_state_left", "hand_state_right")
        }
        stats = self._exporter_status_snapshot()
        durations = self._recording_duration_stats()
        phase = "RECORDING" if self.recording else (self._panel_notice or self._mode.upper())
        with self._robot_stop_lock:
            robot_stop_status = self._robot_stop_status
            robot_stop_error = self._robot_stop_error
        services = self.robot_services.snapshot()
        return {
            "phase": phase,
            "mode": self._mode,
            "can_record": self._can_record(),
            "pico_recording_shortcuts": self._mode == "collection" and self.args.input_source == "pico",
            "notice": self._panel_notice
            if self.recording or (self._panel_notice or "").startswith(("SAVE ERROR:", "PICO RAW:"))
            else None,
            "recording": self.recording,
            "task": self.tasks.current,
            "pending_task": self._pending_task_prompt,
            "episode": self.exporter.current_episode_index,
            "frames": self.exporter.buffered_frames,
            "recorded_rows": self.counts.get("recorded", 0),
            "saved": stats["successful"],
            "discarded": stats["discarded"],
            "durations": durations,
            "streams": streams,
            "telemetry": telemetry,
            "end_effectors": self.bridge.end_effector_snapshot() if self._mode == "collection" else {},
            "pending_packets": self.bridge.pending_packets,
            "processing_delay_ms": self._processing_delay_ns / 1e6,
            "invalid_modalities": self._invalid_modalities,
            "robot_stop_available": self._robot_stop_available,
            "robot_stop_status": robot_stop_status,
            "robot_stop_error": robot_stop_error,
            "services_available": services["available"],
            "services_busy": services["busy"],
            "service_error": services["error"],
            "viser": services["viser"],
            "bridge": services["bridge"],
            "exporter_stopping": self._shutdown_signal is not None,
            "pico_raw": None if getattr(self, "pico_raw", None) is None else self.pico_raw.snapshot(),
            "vla": self._vla_status(),
        }

    def _vla_status(self) -> dict[str, Any] | None:
        receiver = getattr(self, "vla_events", None)
        if receiver is None:
            return None
        status = receiver.snapshot()
        exporter_status = self._exporter_status_snapshot()
        status.update(
            storage="host",
            output_dir=str(self.output),
            active=bool(self.recording),
            phase=self._vla_phase,
            episode=self.exporter.current_episode_index,
            frames=self.exporter.buffered_frames,
            pending_saves=exporter_status["pending_saves"],
            saved_episodes=exporter_status["recorded"],
            recorded_rows=getattr(self, "counts", {}).get("recorded", 0),
            last_event=self._vla_last_event,
            visual_state=VLA_VISUAL_STATES.get(
                self._vla_phase, VLA_VISUAL_STATES["unknown"]
            )["state"],
            visual_label=VLA_VISUAL_STATES.get(
                self._vla_phase, VLA_VISUAL_STATES["unknown"]
            )["label"],
            visual_color=VLA_VISUAL_STATES.get(
                self._vla_phase, VLA_VISUAL_STATES["unknown"]
            )["color"],
        )
        return status

    def _refresh_exporter_status(self) -> dict[str, int]:
        stats = self.exporter.collection_stats
        snapshot = {
            **stats,
            "pending_saves": self.exporter.pending_save_count,
        }
        with self._exporter_status_lock:
            self._exporter_status = snapshot
        return snapshot

    def _exporter_status_snapshot(self) -> dict[str, int]:
        lock = getattr(self, "_exporter_status_lock", None)
        if lock is None:
            stats = self.exporter.collection_stats
            return {**stats, "pending_saves": self.exporter.pending_save_count}
        with lock:
            return dict(self._exporter_status)

    def _recording_duration_stats(self, *, now_monotonic_ns: int | None = None) -> dict[str, float]:
        """Return completed duration totals plus the currently active capture."""

        with self._duration_lock:
            total_s = self._total_recording_duration_s
            discarded_s = self._discarded_recording_duration_s
            intervention_ns = getattr(self, "_total_intervention_duration_ns", 0)
            if self.recording:
                now_ns = time.monotonic_ns() if now_monotonic_ns is None else now_monotonic_ns
                active_s = max(0.0, (now_ns - self._capture_monotonic_ns) / 1e9)
                total_s += active_s
                intervention_start_ns = getattr(self, "_pico_intervention_start_ns", None)
                if intervention_start_ns is not None:
                    intervention_ns += max(0, now_ns - intervention_start_ns)
        return {
            "total_s": total_s,
            "valid_s": max(0.0, total_s - discarded_s),
            "discarded_s": discarded_s,
            "intervention_s": intervention_ns / 1e9,
        }

    def _set_vla_control_phase(self, control_source: int, monotonic_ns: int) -> None:
        phase = {0: "paused", 1: "pico", 2: "vla"}.get(control_source, "unknown")
        duration_lock = getattr(self, "_duration_lock", None)
        if duration_lock is None:
            duration_lock = threading.Lock()
            self._duration_lock = duration_lock
        with duration_lock:
            previous_phase = getattr(self, "_vla_phase", "idle")
            intervention_start_ns = getattr(self, "_pico_intervention_start_ns", None)
            if (
                previous_phase == "pico"
                and phase != "pico"
                and intervention_start_ns is not None
            ):
                elapsed_ns = max(0, monotonic_ns - intervention_start_ns)
                self._episode_intervention_duration_ns = (
                    getattr(self, "_episode_intervention_duration_ns", 0) + elapsed_ns
                )
                self._total_intervention_duration_ns = (
                    getattr(self, "_total_intervention_duration_ns", 0) + elapsed_ns
                )
                self._pico_intervention_start_ns = None
            elif previous_phase != "pico" and phase == "pico" and self.recording:
                self._pico_intervention_start_ns = monotonic_ns
            self._vla_phase = phase

    def _finish_recording_duration(
        self, stop_monotonic_ns: int, *, discarded: bool
    ) -> dict[str, int]:
        duration_ns = max(0, stop_monotonic_ns - self._capture_monotonic_ns)
        with self._duration_lock:
            intervention_start_ns = getattr(self, "_pico_intervention_start_ns", None)
            if intervention_start_ns is not None:
                elapsed_ns = max(0, stop_monotonic_ns - intervention_start_ns)
                self._episode_intervention_duration_ns = (
                    getattr(self, "_episode_intervention_duration_ns", 0) + elapsed_ns
                )
                self._total_intervention_duration_ns = (
                    getattr(self, "_total_intervention_duration_ns", 0) + elapsed_ns
                )
                self._pico_intervention_start_ns = None
            intervention_ns = getattr(self, "_episode_intervention_duration_ns", 0)
            self._total_recording_duration_s += duration_ns / 1e9
            if discarded:
                self._discarded_recording_duration_s += duration_ns / 1e9
            self.recording = False
        dashboard = getattr(self, "web_dashboard", None)
        if dashboard is not None:
            dashboard.notify_recording("stop")
        return {
            "duration_ns": duration_ns,
            "pico_intervention_duration_ns": intervention_ns,
        }

    def _recording_stats_payload(self) -> dict[str, Any]:
        stats = self._recording_duration_stats()
        return {
            "sample_count": int(self.counts.get("recorded", 0)),
            "total_duration_s": stats["total_s"],
            "valid_duration_s": stats["valid_s"],
            "discarded_duration_s": stats["discarded_s"],
            "pico_intervention_duration_s": stats["intervention_s"],
            "updated_wall_ns": time.time_ns(),
        }

    def _start(
        self,
        *,
        vla_event: dict[str, Any] | None = None,
        capture_wall_ns: int | None = None,
        capture_monotonic_ns: int | None = None,
    ) -> None:
        deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
        if deployment is not None:
            deployment.observe(self.bridge.metrics_snapshot())
            if deployment.phase != "running":
                self._panel_notice = "Wait for robot deployment before recording."
                return
        with ExitStack() as stack:
            lock = getattr(getattr(self, "web_dashboard", None), "checkpoint_lock", None)
            if lock is not None:
                stack.enter_context(lock)
            self._start_episode(vla_event=vla_event, capture_wall_ns=capture_wall_ns,
                                capture_monotonic_ns=capture_monotonic_ns)

    def _start_episode(
        self,
        *,
        vla_event: dict[str, Any] | None = None,
        capture_wall_ns: int | None = None,
        capture_monotonic_ns: int | None = None,
    ) -> None:
        if self.recording:
            return
        if not self._can_record():
            self._panel_notice = (
                "Wait for the data bridge before recording." if self._mode == "collection"
                else "Enter collection before recording."
            )
            self._print_status(force=True)
            return
        pico_raw = getattr(self, "pico_raw", None)
        capture_kwargs = {}
        if capture_wall_ns is not None:
            capture_kwargs["wall_ns"] = capture_wall_ns
        if capture_monotonic_ns is not None:
            capture_kwargs["monotonic_ns"] = capture_monotonic_ns
        self._capture_wall_ns, self._capture_monotonic_ns = self.bridge.begin_capture(
            episode=self.exporter.current_episode_index,
            task=self.tasks.current,
            **capture_kwargs,
        )
        pico_raw_notice = None
        if pico_raw is not None:
            try:
                pico_raw.begin(
                    episode=self.exporter.current_episode_index, task=self.tasks.current,
                    wall_ns=self._capture_wall_ns, mono_ns=self._capture_monotonic_ns,
                )
            except Exception as error:
                # PICO raw capture is optional; it must not prevent the main
                # robot episode from recording when the input is unavailable.
                pico_raw_notice = f"PICO RAW: unavailable; continuing episode ({error})"
        self._sample_index = 0
        self.recording = True
        dashboard = getattr(self, "web_dashboard", None)
        if dashboard is not None:
            dashboard.notify_recording("start")
        if getattr(self, "vla_events", None) is not None:
            fields = vla_event or {}
            self._vla_control_source = int(fields.get("control_source", 2))
            self._vla_control_generation = fields.get("control_generation")
            self._vla_phase_ns = self._capture_monotonic_ns
            self._vla_phase = {0: "paused", 1: "pico", 2: "vla"}.get(
                self._vla_control_source, "unknown"
            )
            with self._duration_lock:
                self._episode_intervention_duration_ns = 0
                self._pico_intervention_start_ns = (
                    self._capture_monotonic_ns if self._vla_phase == "pico" else None
                )
        self._panel_notice = pico_raw_notice or (
            "SAVING" if self.exporter.pending_save_count else None
        )
        self.exporter.reset_episode_orientation_async()
        self._print_status(force=True)

    def _stop(
        self,
        *,
        discarded: bool,
        stop_wall_ns: int | None = None,
        stop_monotonic_ns: int | None = None,
    ) -> None:
        if not self.recording:
            return
        stop_mono_ns = (
            time.monotonic_ns() if stop_monotonic_ns is None else int(stop_monotonic_ns)
        )
        stop_wall_ns = time.time_ns() if stop_wall_ns is None else int(stop_wall_ns)
        self._end_pico_raw(stop_wall_ns, stop_mono_ns, discarded=discarded)
        self._panel_notice = "DISCARDING" if discarded else "SAVING"
        self._print_status(force=True)
        duration_metadata = None
        try:
            self._flush_pending_samples(until_monotonic_ns=stop_mono_ns)
            self.bridge.end_capture(stop_wall_ns, stop_mono_ns, discarded=discarded)
        finally:
            duration_metadata = self._finish_recording_duration(
                stop_mono_ns, discarded=discarded
            )
        if getattr(self, "vla_events", None) is not None:
            duration_metadata["session_stats"] = self._recording_stats_payload()
            submitted = self.exporter.save_episode_async(
                discarded=discarded, metadata=duration_metadata
            )
        else:
            submitted = self.exporter.save_episode_async(discarded=discarded)
        self._last_save_discarded = bool(discarded)
        self._apply_pending_task_prompt()
        if not submitted:
            self._panel_notice = "NO DATA"
            self._print_status(force=True)
            if getattr(self, "vla_events", None) is not None:
                self._vla_phase = "idle"
            return
        if getattr(self, "vla_events", None) is not None:
            self._vla_phase = "idle"
        self._print_status(force=True)

    def _handle_vla_event(self, event: dict[str, Any]) -> None:
        event_name = str(event.get("event", ""))
        received_wall_ns = int(event.get("received_wall_ns", time.time_ns()))
        received_monotonic_ns = int(
            event.get("received_monotonic_ns", time.monotonic_ns())
        )
        fields = {
            key: value
            for key, value in event.items()
            if key not in {"protocol", "event", "received_wall_ns", "received_monotonic_ns"}
        }
        archive = self.bridge.archive
        if archive is not None:
            archive.event(
                received_wall_ns,
                received_monotonic_ns,
                kind="vla_event",
                event=event_name,
                **fields,
            )
        self._vla_last_event = event_name
        if event_name == "start":
            self._start(
                vla_event=fields,
                capture_wall_ns=received_wall_ns,
                capture_monotonic_ns=received_monotonic_ns,
            )
            return
        if event_name == "control":
            if not self.recording:
                return
            self._record_until(received_monotonic_ns, max_samples=None)
            self._vla_phase_ns = received_monotonic_ns
            self._vla_control_source = int(fields.get("control_source", 0))
            self._vla_control_generation = fields.get("control_generation")
            self._set_vla_control_phase(
                self._vla_control_source, received_monotonic_ns
            )
            return
        if event_name == "stop":
            self._record_until(received_monotonic_ns, max_samples=None)
            self._stop(
                discarded=False,
                stop_wall_ns=received_wall_ns,
                stop_monotonic_ns=received_monotonic_ns,
            )

    def _poll_vla_events(self) -> None:
        receiver = getattr(self, "vla_events", None)
        if receiver is None:
            return
        receiver.check()
        for event in receiver.poll():
            self._handle_vla_event(event)

    def _end_pico_raw(self, wall_ns: int, mono_ns: int, *, discarded: bool, auto_saved: bool = False) -> None:
        pico_raw = getattr(self, "pico_raw", None)
        if pico_raw is not None:
            try:
                pico_raw.end(wall_ns=wall_ns, mono_ns=mono_ns, discarded=discarded, auto_saved=auto_saved)
            except Exception as error:
                print(f"PICO raw save failed; preserving robot dataset: {error}", file=sys.stderr, flush=True)

    def _refresh_save_status(self) -> None:
        snapshot = self._refresh_exporter_status()
        pending = snapshot["pending_saves"]
        if pending > 0:
            if self._panel_notice in {None, "SAVED", "DISCARDED"}:
                self._panel_notice = "SAVING"
        elif self._panel_notice in {"SAVING", "DISCARDING"}:
            self._panel_notice = "DISCARDED" if self._last_save_discarded else "SAVED"

    def _record_one_sample(
        self, *, sample_wall_ns: int | None = None, sample_monotonic_ns: int | None = None
    ) -> tuple[bool, str | None]:
        sample, reason = self.bridge.latest_sample(
            max_state_age_ms=self.args.max_state_age_ms,
            max_camera_age_ms=self.args.max_camera_age_ms,
            max_policy_age_ms=self.args.max_policy_age_ms,
            max_hand_age_ms=self.args.max_hand_age_ms,
            sample_wall_ns=sample_wall_ns,
            sample_monotonic_ns=sample_monotonic_ns,
        )
        if sample is None:
            self.counts[f"waiting.{reason}"] += 1
            return False, reason
        if getattr(self, "vla_events", None) is not None:
            validity = dict(sample.modality_valid or {})
            policy = sample.policy or {}
            policy_valid = bool(validity.get("policy")) and (
                int(policy.get("server_received_monotonic_ns", -1)) >= self._vla_phase_ns
                and int(policy.get("control_source", -1)) == self._vla_control_source
                and (
                    self._vla_control_generation is None
                    or policy.get("control_generation") == self._vla_control_generation
                )
            )
            validity["policy"] = policy_valid
            sample = replace(
                sample,
                modality_valid=validity,
                control_source=self._vla_control_source,
            )
        try:
            self.exporter.add_sample(sample)
        except (KeyError, TypeError, ValueError, cv2.error) as error:
            # A malformed sample is a capture failure, not a reason to make a
            # shorter apparently-valid episode.
            raise RuntimeError(f"invalid bridge sample: {error}") from error
        self.counts["recorded"] += 1
        required = ["state", "camera", "policy"]
        if self.args.enable_wrist_cameras:
            required += ["wrist_left", "wrist_right"]
        self._invalid_modalities = [
            name for name in required if not (sample.modality_valid or {}).get(name, True)
        ]
        for name in self._invalid_modalities:
            self.counts[f"invalid.{name}"] += 1
        self._processing_delay_ns = sample.processing_delay_ns
        return True, None

    def _record_until(self, monotonic_ns: int, *, max_samples: int | None = 128) -> None:
        """Reconstruct each due tick from FIFO receive times, including after a stall."""

        count = 0
        while self.recording:
            offset_ns = round(self._sample_index * 1e9 / self.args.frequency)
            target_ns = self._capture_monotonic_ns + offset_ns
            if target_ns > monotonic_ns or (max_samples is not None and count >= max_samples):
                break
            self._record_tick(
                sample_wall_ns=self._capture_wall_ns + offset_ns,
                sample_monotonic_ns=target_ns,
            )
            self._sample_index += 1
            count += 1

    def _flush_pending_samples(self, *, until_monotonic_ns: int | None = None) -> None:
        """Finish all scheduled ticks before save; later packets stay in the raw archive."""

        self._record_until(
            time.monotonic_ns() if until_monotonic_ns is None else until_monotonic_ns,
            max_samples=None,
        )

    def _handle_key(self, key: str) -> None:
        if key in {"s", "c"}:
            if self.recording:
                self._stop(discarded=False)
            else:
                self._start()
            return
        if key in {"f", "x"}:
            self._stop(discarded=True)
            return
        if self.recording:
            return
        if key == "[":
            self.tasks.move(-1)
            self._print_task()
        elif key == "]":
            self.tasks.move(1)
            self._print_task()
        elif key == "t":
            self._print_task()
        elif key == "r":
            if self.tasks.reload():
                self._clear_status_line()
                print("Task file reloaded.", flush=True)
                self._print_task()

    def _apply_pending_task_prompt(self) -> None:
        if self._pending_task_prompt is None:
            return
        self.tasks.set_current(self._pending_task_prompt)
        self._pending_task_prompt = None
        self._print_task()

    def _set_task_prompt(self, prompt: str) -> None:
        value = str(prompt).strip()
        if not value:
            return
        if self.recording:
            self._pending_task_prompt = value
            return
        if self.tasks.set_current(value):
            self._print_task()

    def _handle_web_action(self, event: dict[str, Any]) -> None:
        with ExitStack() as stack:
            lock = getattr(getattr(self, "web_dashboard", None), "checkpoint_lock", None)
            if lock is not None:
                stack.enter_context(lock)
            self._handle_web_action_locked(event)

    def _handle_web_action_locked(self, event: dict[str, Any]) -> None:
        action = event["action"]
        if action == "start":
            self._start()
        elif action == "stop_save":
            self._stop(discarded=False)
        elif action == "discard":
            self._stop(discarded=True)
        elif action == "set_task_prompt":
            self._set_task_prompt(event.get("prompt", ""))
        elif action == "set_pico_raw_recording":
            pico_raw = getattr(self, "pico_raw", None)
            if self.recording:
                self._panel_notice = "PICO RAW: stop the current episode before changing raw recording."
            elif pico_raw is not None and isinstance(event.get("enabled"), bool):
                pico_raw.set_enabled(event["enabled"])
                self._panel_notice = "PICO RAW: enabled for the next episode." if pico_raw.enabled else "PICO RAW: disabled."
        elif action in {
            "teleop_only", "resume_monitoring", "enter_collection",
            "stop_viser", "start_viser", "stop_bridge", "start_bridge",
        }:
            deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
            if deployment is not None and deployment.phase != "running":
                mode = {"teleop_only": "teleop", "resume_monitoring": "monitor", "enter_collection": "collection"}.get(action)
                if mode is not None and not deployment.remote and deployment.phase in {"idle", "failed"}:
                    self._mode = mode
                    self.bridge.set_archiving(mode == "collection")
                    self._panel_notice = None
                else:
                    self._panel_notice = "Wait for robot deployment before changing services."
                return
            if getattr(getattr(self, "web_dashboard", None), "checkpoint_switching", False) is True:
                self._panel_notice = "Wait for checkpoint switching before changing services."
                return
            operation = {
                "teleop_only": "teleop",
                "resume_monitoring": "monitor",
                "enter_collection": "collect",
            }.get(action, action)
            services = self.robot_services.snapshot()
            if not services["available"]:
                self._panel_notice = "SERVICE UNAVAILABLE: use the one-click launcher for service controls."
                return
            if services["busy"] or self._pending_service_operation is not None:
                self._panel_notice = "SERVICE BUSY"
                return
            with self._robot_stop_lock:
                if self._robot_stop_status in {"stopping", "stopped"}:
                    return
            if operation == "collect" and self._mode == "collection" and services["bridge"] == "running":
                return
            if operation in {"start_bridge", "stop_bridge"} and services["bridge"] == ("running" if operation == "start_bridge" else "stopped"):
                return
            bridge_reset = operation in {"teleop", "stop_bridge", "start_bridge"} or (
                operation in {"monitor", "collect"} and services["bridge"] != "running"
            )
            if (operation in {"teleop", "monitor"} or bridge_reset) and self.recording:
                try:
                    self._stop(discarded=False)
                except Exception as error:
                    self._panel_notice = f"SAVE ERROR: {str(error)[:480]}"
                    self._print_status(force=True)
                    return
            self._pending_bridge_reset = bridge_reset
            if self._pending_bridge_reset:
                self.bridge.reset_observations(reason="bridge_restart_begin")
            if self.robot_services.request(operation):
                self._pending_service_operation = operation
                self._panel_notice = "SWITCHING SERVICES"
        elif action == "stop_robot_teleop":
            deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
            if deployment is not None and deployment.phase not in {"running", "starting"}:
                return
            if not self._robot_stop_available:
                return
            with self._robot_stop_lock:
                if self._robot_stop_status in {"stopping", "stopped"}:
                    return
                self._robot_stop_status = "stopping"
                self._robot_stop_error = None
            try:
                stop_thread = threading.Thread(
                    target=self._stop_robot_teleop,
                    name="t2-stop-robot-teleop",
                    daemon=True,
                )
                stop_thread.start()
                self._robot_stop_thread = stop_thread
            except Exception as error:
                with self._robot_stop_lock:
                    self._robot_stop_status = "error"
                    self._robot_stop_error = str(error)[:512]
            # Send the remote stop before flushing samples or encoding videos.
            # Recording still stops and saves locally if the SSH command fails.
            try:
                self._stop(discarded=False)
            except Exception as error:
                self._panel_notice = f"SAVE ERROR: {str(error)[:480]}"
                self._print_status(force=True)
        elif action == "stop_exporter":
            self._panel_notice = "STOPPING WEB"
            self._shutdown_signal = "WEB"

    def _refresh_service_status(self) -> None:
        deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
        if deployment is not None:
            deployment.observe(self.bridge.metrics_snapshot())
            if deployment.phase != "running":
                return
        if not getattr(self, "_robot_services_started", True):
            self.robot_services.start()
            self._robot_services_started = True
        for operation, success in self.robot_services.poll_results():
            if self._pending_bridge_reset:
                self.bridge.reset_observations(reason="bridge_restart_ready" if success else "bridge_restart_failed")
            self._pending_service_operation = None
            self._pending_bridge_reset = False
            if success:
                self._mode = {
                    "teleop": "teleop", "monitor": "monitor", "collect": "collection",
                    "stop_bridge": "monitor", "start_bridge": "monitor" if self._mode == "teleop" else self._mode,
                }.get(operation, self._mode)
                self.bridge.set_archiving(self._mode == "collection")
                self._panel_notice = None
            else:
                self._panel_notice = "SERVICE ERROR"
        services = self.robot_services.snapshot()
        if services["available"] and not services["busy"] and services["bridge"] != "running":
            if self.recording:
                self._stop(discarded=False)
                self._panel_notice = "Bridge unavailable; episode saved. Restore the bridge before recording."

    def _can_record(self) -> bool:
        deployment = getattr(getattr(self, "web_dashboard", None), "deployment", None)
        if deployment is not None and deployment.phase != "running":
            return False
        if getattr(getattr(self, "web_dashboard", None), "checkpoint_switching", False) is True:
            return False
        if getattr(self, "_shutdown_signal", None) is not None:
            return False
        if getattr(self, "_robot_stop_status", None) in {"stopping", "stopped"}:
            return False
        if getattr(self, "_mode", "collection") != "collection":
            return False
        if getattr(self, "_pending_service_operation", None) is not None:
            return False
        manager = getattr(self, "robot_services", None)
        if manager is not None:
            services = manager.snapshot()
            if services["available"] and (
                services["busy"]
                or services["bridge"] != "running"
                or services["error"]
            ):
                return False
        return True

    def _stop_robot_teleop(self) -> None:
        try:
            dashboard_url = getattr(self.args, "teleop_dashboard_url", None)
            if dashboard_url:
                TeleopDashboardClient(dashboard_url).shutdown()
            else:
                self._stop_robot_session_over_ssh()
            manager = getattr(self, "robot_services", None)
            if manager is not None:
                manager.stop()
            with self._robot_stop_lock:
                self._robot_stop_status = "stopped"
            close_file = getattr(self.args, "robot_stop_close_file", None)
            if close_file:
                try:
                    Path(close_file).write_text("stopped\n", encoding="utf-8")
                except OSError as error:
                    with self._robot_stop_lock:
                        self._robot_stop_error = f"Teleop stopped; could not close its terminal: {error}"
        except Exception as error:
            with self._robot_stop_lock:
                self._robot_stop_status = "error"
                self._robot_stop_error = str(error)[:512]

    def _stop_robot_session_over_ssh(self) -> None:
        session = self.args.robot_stop_session
        target = shlex.quote(f"={session}:")
        remote_command = (
            f"root=$(tmux show-options -v -t {target} @booster_repo_root) "
            f'&& exec bash "$root/scripts/teleop/teleop_shutdown.sh" --session {shlex.quote(session)}'
        )
        command = [
            "ssh", "-S", self.args.robot_stop_control_socket,
            "-o", "ControlMaster=no", "-o", "BatchMode=yes",
            "-o", "ClearAllForwardings=yes", "-o", "ConnectTimeout=5",
            self.args.robot_stop_target, remote_command,
        ]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=180, check=False
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                detail[-512:] or f"remote stop command exited {result.returncode}"
            )

    def _request_shutdown(self, signum: int, _frame: Any) -> None:
        """Turn terminal/session shutdown into the same path as Ctrl-C."""

        if self._shutting_down:
            return
        self._shutdown_signal = signal.Signals(signum).name

    def _install_shutdown_handlers(self) -> dict[int, Any]:
        previous: dict[int, Any] = {}
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is not None:
                previous[signum] = signal.signal(signum, self._request_shutdown)
        return previous

    @staticmethod
    def _restore_shutdown_handlers(previous: dict[int, Any]) -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    def _auto_save_on_exit(self) -> None:
        """Save an active episode when an operator exits without stopping it."""

        if not self.recording:
            return
        self._clear_status_line()
        print(
            "Exit requested while recording; automatically saving the active episode.",
            flush=True,
        )
        # The writer's close request saves all queued frames and tags this
        # episode as auto-saved, without changing its original task label.
        stop_mono_ns, stop_wall_ns = time.monotonic_ns(), time.time_ns()
        self._end_pico_raw(stop_wall_ns, stop_mono_ns, discarded=False, auto_saved=True)
        duration_metadata = None
        try:
            self._flush_pending_samples(until_monotonic_ns=stop_mono_ns)
            self.bridge.end_capture(stop_wall_ns, stop_mono_ns, discarded=False)
        finally:
            duration_metadata = self._finish_recording_duration(
                stop_mono_ns, discarded=False
            )
        if getattr(self, "vla_events", None) is not None:
            duration_metadata["session_stats"] = self._recording_stats_payload()
            self.exporter._pending_close_metadata = duration_metadata

    def _record_tick(
        self, *, sample_wall_ns: int | None = None, sample_monotonic_ns: int | None = None
    ) -> None:
        recorded, reason = self._record_one_sample(
            sample_wall_ns=sample_wall_ns, sample_monotonic_ns=sample_monotonic_ns
        )
        if recorded:
            self._last_warning_reason = None
            if self._invalid_modalities:
                self._panel_notice = "DATA GAP"
            elif self._panel_notice in {"WAITING", "DATA GAP"}:
                self._panel_notice = None
            return
        reason_text = str(reason)
        if reason_text != self._last_warning_reason:
            self._panel_notice = "WAITING"
            self._print_status(force=True)
            self._last_warning_reason = reason_text

    def run(self) -> None:
        previous_shutdown_handlers = self._install_shutdown_handlers()
        try:
            self._run()
        finally:
            self._shutting_down = True
            try:
                with ExitStack() as cleanup:
                    cleanup.callback(self.exporter.close)
                    cleanup.callback(self.bridge.close)
                    cleanup.callback(self.controls.close)
                    if getattr(self, "vla_events", None) is not None:
                        cleanup.callback(self.vla_events.close)
                    if getattr(self, "pico_raw", None) is not None:
                        cleanup.callback(self.pico_raw.close)
                    cleanup.callback(self.robot_services.close)
                    if self.web_dashboard is not None:
                        cleanup.callback(self.web_dashboard.close)
                    # A closed terminal can no longer accept status text.
                    # Register all cleanup before redirecting so a logging
                    # failure cannot leave the writer or dashboard running.
                    if self._shutdown_signal == "SIGHUP":
                        self.output.parent.mkdir(parents=True, exist_ok=True)
                        log_path = self.output.parent / f".{self.output.name}.shutdown.log"
                        with log_path.open("a", encoding="utf-8") as shutdown_log:
                            os.dup2(shutdown_log.fileno(), sys.stdout.fileno())
                            os.dup2(shutdown_log.fileno(), sys.stderr.fileno())
                        self._status_inline = False
                    self._clear_status_line()
                    self._auto_save_on_exit()
                    if self._robot_stop_thread is not None:
                        self._robot_stop_thread.join()
                    if self.exporter.pending_save_count or self.exporter.buffered_frames:
                        print(
                            "Waiting for episode data and videos to finish saving...",
                            flush=True,
                        )
                stats = self.exporter.collection_stats
                print(
                    "Episode totals: "
                    f"recorded={stats['recorded']} "
                    f"successful={stats['successful']} "
                    f"discarded={stats['discarded']}",
                    flush=True,
                )
                if self.counts:
                    print(f"Capture counts: {dict(self.counts)}", flush=True)
            finally:
                self._restore_shutdown_handlers(previous_shutdown_handlers)

    def _run(self) -> None:
        if getattr(self.web_dashboard, "deployment", None) is None:
            self.robot_services.start()
            self._robot_services_started = True
        self._clear_status_line()
        source_controls = (
            [
                "PICO: A/Y/B control tracking/pause/walking; X resets retargeting in Walking.",
                "PICO collection: Left Grip + A starts or stops and saves; + B discards; + X/Y selects the previous/next task.",
            ]
            if self.args.input_source == "pico"
            else ["Mocap: control episodes in the exporter terminal or web dashboard."]
        )
        if self.args.input_source == "vla":
            source_controls = [
                "VLA lifecycle events arrive from the robot; this host exports the dataset and serves the web dashboard.",
                "Walking ends the current VLA episode; pause and PICO intervention stay in the same episode.",
            ]
        print(
            _operator_banner(
                "ready",
                "T2 TELEOP CONSOLE READY",
                [
                    f"Robot bridge: {self.args.robot_endpoint}",
                    f"Dataset: {self.output}",
                    f"Console mode: {self._mode}; switch modes and observer services from the web dashboard.",
                    *source_controls,
                    "Terminal: c=start/stop/save, x=discard, [ ]=task, t=show task, r=reload tasks.",
                    "Exiting saves the active episode and waits for pending video writes.",
                ],
            ),
            flush=True,
        )
        self._print_task()
        deadline = None if self.args.duration <= 0 else time.monotonic() + self.args.duration
        try:
            if self.web_dashboard is not None:
                self.web_dashboard.start()
                if getattr(self.args, "open_browser", False):
                    try:
                        subprocess.Popen(["xdg-open", f"http://127.0.0.1:{self.args.web_port}/"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    except OSError:
                        pass
                print(
                    _operator_banner(
                        "ready",
                        "WEB DASHBOARD READY",
                        [
                            f"Listening on {self.web_dashboard.address}",
                            "Open http://<data-exporter-ip>:{}/ in a browser.".format(
                                self.args.web_port
                            ),
                        ],
                    ),
                    flush=True,
                )
            while self._shutdown_signal is None and (
                deadline is None or time.monotonic() < deadline
            ):
                self.bridge.check()
                self._poll_vla_events()
                if not self.recording:
                    self.bridge.drain(until_monotonic_ns=time.monotonic_ns())
                self._refresh_save_status()
                for key in self.controls.poll():
                    self._handle_key(key)
                if self.web_dashboard is not None:
                    for action in self.web_dashboard.poll_actions():
                        self._handle_web_action(action)
                        if self._shutdown_signal is not None:
                            break
                self._refresh_service_status()
                self._print_status()
                if self.recording:
                    self._record_until(time.monotonic_ns())
                    next_ns = self._capture_monotonic_ns + round(
                        self._sample_index * 1e9 / self.args.frequency
                    )
                    delay_s = (next_ns - time.monotonic_ns()) / 1e9
                    if delay_s > 0:
                        time.sleep(min(delay_s, 0.005))
                else:
                    time.sleep(0.005)
        except KeyboardInterrupt:
            self._clear_status_line()
            reason = (
                f" ({self._shutdown_signal})" if self._shutdown_signal is not None else ""
            )
            print(f"Shutdown requested{reason}.", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("teleop", "monitor", "collection"), default="collection")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--root-output-dir", default="outputs")
    parser.add_argument("--task-prompt", default="demo")
    parser.add_argument("--task-file", default=None)
    parser.add_argument("--robot-endpoint", default="tcp://192.168.10.102:5560")
    parser.add_argument(
        "--input-source",
        choices=("pico", "mocap", "vla"),
        default="pico",
        help="input source; vla receives automatic episode events from the robot",
    )
    parser.add_argument(
        "--enable-wrist-cameras",
        dest="enable_wrist_cameras",
        action="store_true",
        default=True,
        help="record left/right wrist RGB streams when available (default: enabled)",
    )
    parser.add_argument(
        "--no-wrist-cameras",
        dest="enable_wrist_cameras",
        action="store_false",
        help="disable wrist video columns explicitly",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=DEFAULT_CAMERA_WIDTH,
        help="fallback ego-view width when no head frame is available",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=DEFAULT_CAMERA_HEIGHT,
        help="fallback ego-view height when no head frame is available",
    )
    parser.add_argument("--frequency", type=float, default=FPS)
    parser.add_argument("--max-state-age-ms", type=float, default=100.0)
    parser.add_argument(
        "--max-camera-age-ms",
        type=float,
        default=200.0,
        help="mark camera data fresh within this receive-age window at the scheduled sample time; stale images are retained",
    )
    parser.add_argument("--max-policy-age-ms", type=float, default=100.0)
    parser.add_argument("--max-hand-age-ms", type=float, default=250.0)
    for hand_type, default in DEFAULT_POSITION_LIMITS.items():
        env_name = f"BOOSTER_{hand_type.upper()}_MAX_POSITION_ERROR"
        units = "opening units" if hand_type == "eg2" else "rad"
        parser.add_argument(
            f"--{hand_type}-max-position-error", type=float, default=os.getenv(env_name, str(default)),
            help=f"{hand_type.upper()} monitoring limit in {units} (default {default:g}; env {env_name})",
        )
    parser.add_argument("--keyboard-host", default="127.0.0.1")
    parser.add_argument("--keyboard-port", type=int, default=5580)
    parser.add_argument(
        "--vla-event-bind",
        default=None,
        help="host bind endpoint for robot VLA recording events, e.g. tcp://0.0.0.0:5567",
    )
    parser.add_argument(
        "--pico-raw-endpoint", default=None,
        help="pre-retarget PICO stream (default: robot endpoint host, port 5581); enable recording in the web dashboard",
    )
    parser.add_argument("--no-terminal-controls", action="store_true")
    parser.add_argument(
        "--status-interval",
        type=float,
        default=0.5,
        help="Live dashboard refresh period in seconds",
    )
    parser.add_argument(
        "--web-bind", default="0.0.0.0", help="web dashboard listen address"
    )
    parser.add_argument(
        "--web-port", type=int, default=8090, help="web dashboard listen port"
    )
    parser.add_argument("--open-browser", action="store_true", help="open the console after its listener is ready")
    parser.add_argument(
        "--web-stream-stale-ms",
        type=float,
        default=1000.0,
        help="mark a web video tile stale after this receive age",
    )
    parser.add_argument(
        "--no-web-dashboard",
        action="store_true",
        help="disable the built-in web dashboard",
    )
    parser.add_argument(
        "--vla-monitor-url", type=validate_monitor_url, default=None,
        help="VLA adapter HTTP origin for the shared control/recording page",
    )
    parser.add_argument(
        "--teleop-dashboard-url", type=validate_http_origin, default=None,
        help="upstream robot dashboard origin for teleoperation controls and previews",
    )
    parser.add_argument("--robot-stop-target", default=None)
    parser.add_argument("--deployment-config", help="local deployment command managed by this console")
    parser.add_argument("--vla-deployment", action="store_true", help="select the robot VLA model in this console")
    parser.add_argument("--robot-stop-control-socket", default=None)
    # Accepted for older launchers; the shutdown script's path comes from tmux metadata.
    parser.add_argument("--robot-stop-root", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--robot-stop-session", default=None)
    parser.add_argument("--robot-stop-close-file", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--duration", type=float, default=0.0, help="seconds; 0 means until Ctrl-C"
    )
    args = parser.parse_args(argv)
    if args.deployment_config and args.vla_deployment:
        parser.error("Choose local deployment or VLA deployment, not both")
    if (args.deployment_config or args.vla_deployment) and args.no_web_dashboard:
        parser.error("Console deployment requires the web dashboard")
    if args.vla_deployment and args.input_source != "vla":
        parser.error("--vla-deployment requires --input-source vla")
    if args.input_source == "vla" and not args.vla_event_bind:
        parser.error("--vla-event-bind is required with --input-source vla")
    if args.input_source != "vla" and args.vla_event_bind:
        parser.error("--vla-event-bind is only valid with --input-source vla")
    if args.input_source == "vla" and args.mode != "collection":
        parser.error("--input-source vla requires --mode collection")
    if args.robot_stop_close_file and (
        not Path(args.robot_stop_close_file).is_absolute()
        or not args.robot_stop_target
    ):
        parser.error("robot-stop-close-file requires an absolute path and robot stop configuration")
    robot_stop_values = (
        args.robot_stop_target,
        args.robot_stop_control_socket,
        args.robot_stop_session,
    )
    if any(robot_stop_values) and not all(robot_stop_values):
        parser.error("robot stop requires target, control socket, and session")
    if all(robot_stop_values):
        if args.robot_stop_target.startswith("-") or any(
            char.isspace() for char in args.robot_stop_target
        ):
            parser.error("robot-stop-target must be a valid SSH target")
        if not Path(args.robot_stop_control_socket).is_absolute():
            parser.error("robot-stop-control-socket must be an absolute path")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.robot_stop_session):
            parser.error("invalid robot-stop-session")
    if (
        args.frequency <= 0
        or args.duration < 0
        or args.status_interval <= 0
        or args.camera_width <= 0
        or args.camera_height <= 0
    ):
        parser.error(
            "frequency, status-interval, camera-width, and camera-height must be positive; duration must be non-negative"
        )
    if not 1 <= args.keyboard_port <= 65535 or not 1 <= args.web_port <= 65535:
        parser.error("keyboard-port and web-port must be in [1, 65535]")
    for name in (
        "max_state_age_ms",
        "max_camera_age_ms",
        "max_policy_age_ms",
        "max_hand_age_ms",
        "eg2_max_position_error",
        "revo2_max_position_error",
        "web_stream_stale_ms",
    ):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be positive")
    return args


def main() -> None:
    session = T2RecordingSession(parse_args())
    session.run()
    if session._shutdown_signal == "WEB":
        raise SystemExit(WEB_TERMINAL_EXIT_CODE)


if __name__ == "__main__":
    main()
