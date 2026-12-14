"""Episode-scoped, lossless VLA capture independent of source clocks."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import zmq

from booster_deploy.data_collection.raw import RawPacketArchive


VLA_EVENT_PROTOCOL = "booster.t2.vla_recording_event.v1"
VLA_EVENTS = frozenset({"prepare", "start", "control", "stop", "retarget_reset"})


class VlaEventPublisher:
    """Forward VLA lifecycle events to the host-side data exporter."""

    def __init__(self, endpoint: str) -> None:
        if not endpoint:
            raise ValueError("VLA event endpoint must be non-empty")
        self.endpoint = endpoint
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PUSH)
        self._socket.setsockopt(zmq.SNDHWM, 64)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.connect(endpoint)
        self._lock = threading.Lock()
        self._sent = 0
        self._dropped = 0
        self._last_error: str | None = None
        self._closed = False

    def publish(self, event: str, **fields: Any) -> bool:
        if event not in VLA_EVENTS:
            raise ValueError(f"unsupported VLA recording event: {event}")
        payload = {
            "protocol": VLA_EVENT_PROTOCOL,
            "event": event,
            "robot_wall_ns": time.time_ns(),
            "robot_monotonic_ns": time.monotonic_ns(),
            **fields,
        }
        with self._lock:
            if self._closed:
                return False
            try:
                self._socket.send_json(payload, flags=zmq.NOBLOCK)
            except (zmq.Again, zmq.ZMQError) as error:
                self._dropped += 1
                self._last_error = str(error)
                return False
            self._sent += 1
            return True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "endpoint": self.endpoint,
                "sent": self._sent,
                "dropped": self._dropped,
                "error": self._last_error,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._socket.close(linger=0)
            self._context.term()


class VlaEventReceiver:
    """Receive robot VLA events in the host-side exporter process."""

    def __init__(self, bind: str) -> None:
        if not bind:
            raise ValueError("VLA event bind must be non-empty")
        self.bind = bind
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.PULL)
        self._socket.setsockopt(zmq.RCVHWM, 256)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.bind(bind)
        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._received = 0
        self._thread = threading.Thread(
            target=self._receive, name="t2-vla-event-receiver", daemon=True
        )
        self._thread.start()

    def _receive(self) -> None:
        try:
            while not self._stop.is_set():
                if self._socket.poll(100) == 0:
                    continue
                received_wall_ns = time.time_ns()
                received_monotonic_ns = time.monotonic_ns()
                payload = self._socket.recv_json()
                if not isinstance(payload, dict):
                    continue
                if payload.get("protocol") != VLA_EVENT_PROTOCOL:
                    continue
                event = payload.get("event")
                if event not in VLA_EVENTS:
                    continue
                payload["received_wall_ns"] = received_wall_ns
                payload["received_monotonic_ns"] = received_monotonic_ns
                self._events.put(payload)
                self._received += 1
        except (ValueError, json.JSONDecodeError) as error:
            self._error = error
        except zmq.ZMQError as error:
            if not self._stop.is_set():
                self._error = error

    def poll(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "bind": self.bind,
            "received": self._received,
            "pending": self._events.qsize(),
            "error": None if self._error is None else str(self._error),
        }

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"VLA event receiver failed: {self._error}") from self._error

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._socket.close(linger=0)
        self._context.term()
        self.check()


class VlaRecorder:
    """Standalone host-side recorder retained for offline capture tests.

    The live robot deployment uses :class:`VlaEventPublisher`; the production
    LeRobot writer is the host-side data exporter session.
    """

    def __init__(
        self, endpoints: list[str], root: str = "outputs", task: str = "demo",
        *, export_dataset: bool = True, wrist_cameras: bool = True,
    ) -> None:
        self.root = Path(root).expanduser() / (
            time.strftime("vla_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        )
        self.task = task
        self._endpoints = endpoints
        self._export_dataset = export_dataset
        self._wrist_cameras = wrist_cameras
        self._commands: queue.Queue = queue.Queue()
        self._enqueue_lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._ready = threading.Event()
        self._writer_ready = threading.Event()
        self._error: Exception | None = None
        self._status_lock = threading.Lock()
        self._status = {
            "active": False, "phase": "idle", "output_dir": str(self.root.resolve()),
            "episode_index": 0, "frames": 0, "buffered_frames": 0,
            "pending_saves": 0, "saved_episodes": 0,
            "last_episode_index": None, "last_dataset_episode_index": None,
            "error": None,
        }
        self._thread = threading.Thread(target=self._run, name="vla-recorder", daemon=True)
        self._receiver = threading.Thread(
            target=self._receive, args=(endpoints,), name="vla-record-receiver", daemon=True
        )
        self._thread.start()
        self._receiver.start()
        try:
            if not self._ready.wait(5) or not self._writer_ready.wait(10):
                raise RuntimeError("VLA recorder did not start")
            self.check()
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"VLA recording failed: {self._error}") from self._error

    def status_snapshot(self) -> dict:
        with self._status_lock:
            snapshot = dict(self._status)
        if self._error is not None:
            snapshot["error"] = str(self._error)
        return snapshot

    def event(self, event: str, **fields) -> None:
        self.check()
        with self._enqueue_lock:
            if self._closed:
                raise RuntimeError("VLA recorder is closed")
            self._commands.put((event, time.time_ns(), time.monotonic_ns(), fields))

    def close(self) -> None:
        self._stop.set()
        self._receiver.join()
        with self._enqueue_lock:
            if not self._closed:
                self._closed = True
                self._commands.put(("close", time.time_ns(), time.monotonic_ns(), {}))
        self._thread.join()
        self.check()

    def _receive(self, endpoints: list[str]) -> None:
        context = zmq.Context()
        subscriber = context.socket(zmq.SUB)
        subscriber.setsockopt(zmq.RCVHWM, 0)
        subscriber.setsockopt(zmq.LINGER, 0)
        try:
            for endpoint in dict.fromkeys(endpoints):
                subscriber.connect(endpoint)
            subscriber.subscribe(b"")
            self._ready.set()
            while not self._stop.is_set():
                if subscriber.poll(20):
                    parts = subscriber.recv_multipart()
                    with self._enqueue_lock:
                        self._commands.put((
                            "packet", time.time_ns(), time.monotonic_ns(), parts[-1]
                        ))
        except Exception as error:
            self._error = error
        finally:
            self._ready.set()
            subscriber.close()
            context.term()

    def _run(self) -> None:
        archive = None
        bridge = None
        exporter = None
        episode = 0
        started_ns = 0
        started_wall_ns = 0
        sample_index = 0
        phase_ns = 0
        control_source = 2
        control_generation = None
        sources: set[int] = set()
        phase = "idle"
        last_episode_index = None
        last_dataset_episode_index = None
        last_status_ns = 0

        def publish_status(*, force: bool = False) -> None:
            nonlocal last_status_ns
            now_ns = time.monotonic_ns()
            if not force and now_ns - last_status_ns < 100_000_000:
                return
            pending = exporter.pending_save_count if exporter is not None else 0
            saved = exporter.collection_stats["recorded"] if exporter is not None else 0
            with self._status_lock:
                self._status.update(
                    active=archive is not None, phase=phase,
                    episode_index=episode, frames=sample_index if archive is not None else 0,
                    buffered_frames=exporter.buffered_frames if exporter is not None else 0,
                    pending_saves=pending, saved_episodes=saved,
                    last_episode_index=last_episode_index,
                    last_dataset_episode_index=last_dataset_episode_index,
                    error=str(self._error) if self._error is not None else None,
                )
            last_status_ns = now_ns

        def record_until(until_ns: int) -> None:
            nonlocal sample_index
            if bridge is None or exporter is None:
                return
            if archive is None:
                bridge.drain(until_monotonic_ns=until_ns)
                return
            while True:
                offset_ns = sample_index * 20_000_000
                sample_ns = started_ns + offset_ns
                if sample_ns >= until_ns:
                    publish_status()
                    return
                sample, _ = bridge.latest_sample(
                    max_state_age_ms=100, max_camera_age_ms=200,
                    max_policy_age_ms=100, max_hand_age_ms=250,
                    sample_wall_ns=started_wall_ns + offset_ns,
                    sample_monotonic_ns=sample_ns,
                )
                valid = dict(sample.modality_valid or {})
                policy = sample.policy or {}
                valid["policy"] = bool(valid.get("policy")) and (
                    int(policy.get("server_received_monotonic_ns", -1)) >= phase_ns
                    and int(policy.get("control_source", -1)) == control_source
                    and (control_generation is None
                         or policy.get("control_generation") == control_generation)
                )
                exporter.add_sample(replace(sample, modality_valid=valid, control_source=control_source))
                sample_index += 1

        try:
            if self._export_dataset:
                from booster_deploy.data_collection.exporter import (
                    RobotBridgeSubscriber,
                    T2DataExporter,
                    TaskSelector,
                )

                bridge = RobotBridgeSubscriber(self._endpoints[0])
                exporter = T2DataExporter(
                    self.root / "lerobot", TaskSelector(self.task, None), self._endpoints[0],
                    wrist_cameras=self._wrist_cameras,
                )
            publish_status(force=True)
            self._writer_ready.set()
            closing = False
            while not closing:
                if exporter is not None:
                    exporter._raise_worker_error()
                    publish_status()
                try:
                    event, wall_ns, mono_ns, fields = self._commands.get(timeout=0.02)
                except queue.Empty:
                    with self._enqueue_lock:
                        watermark = time.monotonic_ns() if self._commands.empty() else None
                    if watermark is not None:
                        record_until(watermark)
                    continue
                record_until(mono_ns)
                if event == "packet":
                    if archive is not None:
                        archive.append(wall_ns, mono_ns, fields)
                    continue
                if event != "packet":
                    if event == "start" and archive is None:
                        archive = RawPacketArchive(
                            self.root / "raw" / f"episode_{episode:06d}.raw"
                        )
                        started_ns = mono_ns
                        started_wall_ns = wall_ns
                        sample_index = 0
                        phase_ns = mono_ns
                        control_source = 2
                        control_generation = fields.get("control_generation")
                        sources = {2}
                        phase = "vla"
                        if exporter is not None:
                            exporter.reset_episode_orientation_async()
                    elif event == "start":
                        continue
                    if event == "control":
                        phase_ns = mono_ns
                        control_source = int(fields["control_source"])
                        control_generation = fields.get("control_generation")
                        sources.add(control_source)
                        if archive is not None:
                            phase = {0: "paused", 1: "pico", 2: "vla"}[control_source]
                    if archive is not None:
                        archive.event(
                            wall_ns, mono_ns, event=event, episode_index=episode,
                            elapsed_ns=max(0, mono_ns - started_ns), **fields,
                        )
                    if event in {"stop", "close"} and archive is not None:
                        dataset_episode = None
                        if exporter is not None:
                            dataset_episode = exporter.current_episode_index
                            if not exporter.save_episode_async(discarded=False):
                                dataset_episode = None
                        archive.close()
                        metadata = self.root / "meta"
                        metadata.mkdir(parents=True, exist_ok=True)
                        with (metadata / "episode_outcomes.jsonl").open("a") as output:
                            output.write(json.dumps({
                                "episode_index": episode, "outcome": "unreviewed",
                                "task": self.task,
                                "data_source": "vla_intervention" if 1 in sources else "vla",
                                "dataset_episode_index": dataset_episode,
                                "control_sources": sorted(sources),
                                "duration_ns": max(0, mono_ns - started_ns),
                                "auto_saved_on_exit": event == "close",
                            }) + "\n")
                        last_episode_index = episode
                        last_dataset_episode_index = dataset_episode
                        archive = None
                        episode += 1
                        phase = "idle"
                    publish_status(force=True)
                    closing = event == "close"
                    if closing:
                        break
        except Exception as error:
            self._error = error
            logging.getLogger(__name__).exception("VLA recording stopped")
        finally:
            self._ready.set()
            self._writer_ready.set()
            if archive is not None:
                try:
                    archive.close()
                except Exception as error:
                    self._error = error
            for resource in (bridge, exporter):
                if resource is not None:
                    try:
                        resource.close()
                    except Exception as error:
                        self._error = error
            with self._status_lock:
                self._status.update(
                    active=False, phase="idle" if self._error is None else "error",
                    buffered_frames=0,
                    pending_saves=0 if self._error is None else self._status["pending_saves"],
                    saved_episodes=exporter.recorded_episode_count if exporter is not None else 0,
                    error=str(self._error) if self._error is not None else None,
                )
