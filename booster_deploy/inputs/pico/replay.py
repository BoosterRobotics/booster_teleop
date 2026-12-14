"""Offline PICO input replay using the live coordinate conversion and wire codecs."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import zmq

from booster_deploy.data_collection.pico_raw import read_pico_archive
from booster_deploy.types.pico_types import (
    PicoButtonBits,
    PicoControlFrameNs,
    PicoRetargetInputFrameNs,
)

from .codecs import encode_pico_control, encode_pico_retarget_input
from .coordinate import BODY_JOINT_NAMES, body_poses_to_human_frame


def archive_info(path: Path) -> dict:
    start = None
    stop = None
    counts: Counter[str] = Counter()
    for _wall_ns, _mono_ns, packet in read_pico_archive(path):
        event = packet.get("archive_event", {})
        if event.get("kind") == "start":
            if start is not None:
                raise ValueError("expected a single PICO capture per archive")
            start = event
        elif event.get("kind") == "stop":
            stop = event
        elif "kind" in packet:
            counts[packet["kind"]] += 1
    if start is None or start.get("metadata") is None:
        raise ValueError("PICO capture has no starting stream metadata")
    return {"start": start, "stop": stop, "counts": dict(counts)}


def replay_message(packet: dict, *, seq: int, now_ns: int, human_format: str = "xrobot", source_ids=()) -> tuple[bytes, bytes]:
    if packet["kind"] == "body":
        poses = np.asarray(packet["poses"], dtype=np.float64)
        if poses.shape != (len(BODY_JOINT_NAMES), 7) or not np.isfinite(poses).all():
            raise ValueError("invalid recorded PICO body poses")
        frame = PicoRetargetInputFrameNs(
            body_seq=seq, body_recv_ns=now_ns, convert_done_ns=now_ns, source_ids=source_ids,
            human_format=human_format, human_frame=body_poses_to_human_frame(poses),
        )
        return b"pico_rt.retarget_input", encode_pico_retarget_input(frame)
    if packet["kind"] == "control":
        values = dict(packet["routed_control"])
        values.update(
            seq=seq, recv_ns=now_ns, buttons=PicoButtonBits(values["buttons"]),
            left_axis=tuple(values["left_axis"]), right_axis=tuple(values["right_axis"]),
        )
        return b"pico_rt.control", encode_pico_control(PicoControlFrameNs(**values))
    raise ValueError("only body and control packets can be replayed")


def _wait_for_subscribers(publisher: zmq.Socket, wait_s: float) -> None:
    topics = (b"pico_rt.retarget_input", b"pico_rt.control")
    subscriptions: set[bytes] = set()
    deadline = time.monotonic() + wait_s
    while True:
        pending = [topic for topic in topics if not any(topic.startswith(prefix) for prefix in subscriptions)]
        if not pending:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("missing local replay subscribers: " + ", ".join(topic.decode() for topic in pending))
        if publisher.poll(100):
            subscription = publisher.recv()
            if subscription[:1] == b"\x01":
                subscriptions.add(subscription[1:])
            elif subscription[:1] == b"\x00":
                subscriptions.discard(subscription[1:])


def replay(path: Path, *, port: int = 15555, speed: float = 1.0, wait_s: float = 10.0, allow_incomplete: bool = False) -> dict:
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be positive and finite")
    if not math.isfinite(wait_s) or wait_s <= 0:
        raise ValueError("subscriber wait must be positive and finite")
    info = archive_info(path)
    if not allow_incomplete and (info["stop"] is None or not info["stop"].get("complete")):
        raise ValueError("incomplete PICO capture; inspect it first or use --allow-incomplete")
    metadata = info["start"]["metadata"]
    if metadata["joint_names"] != BODY_JOINT_NAMES or metadata["pose_columns"] != ["x", "y", "z", "qx", "qy", "qz", "qw"]:
        raise ValueError("unsupported PICO skeleton layout")
    context = zmq.Context()
    publisher = context.socket(zmq.XPUB)
    publisher.setsockopt(zmq.SNDHWM, 256)
    publisher.setsockopt(zmq.LINGER, 0)
    counts: Counter[str] = Counter()
    from booster_deploy.telemetry.publish import Source
    source=Source('pico_archive')
    def send(packet):
        now=time.monotonic_ns()
        identity=source.next(native_seq=packet.get('seq')) if packet['kind']=='body' else None
        message=replay_message(packet,seq=counts[packet['kind']],now_ns=now,
            human_format=metadata.get('human_format','xrobot'),source_ids=(identity,) if identity else ())
        publisher.send_multipart(message)
        if identity: source.published(identity,channel='retarget_input',poses=np.asarray(packet['poses']),body_recv_ns=now)
    try:
        publisher.bind(f"tcp://127.0.0.1:{port}")
        print(f"PICO replay (local simulation only): tcp://127.0.0.1:{port}", flush=True)
        _wait_for_subscribers(publisher, wait_s)
        time.sleep(0.1)
        first_mono_ns = None
        start_ns = time.monotonic_ns()
        for _wall_ns, mono_ns, packet in read_pico_archive(path):
            if first_mono_ns is None:
                first_mono_ns = mono_ns
            event = packet.get("archive_event", {})
            if event.get("kind") == "start":
                for key in ("initial_body", "initial_control"):
                    initial = event.get(key)
                    if initial is not None:
                        counts[initial["kind"]] += 1
                        send(initial)
            if packet.get("kind") not in {"body", "control"}:
                continue
            due_ns = start_ns + int((mono_ns - first_mono_ns) / speed)
            delay_s = (due_ns - time.monotonic_ns()) / 1e9
            if delay_s > 0:
                time.sleep(delay_s)
            counts[packet["kind"]] += 1
            send(packet)
        time.sleep(0.1)
    finally:
        publisher.close(linger=0)
        context.term()
    return dict(counts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="capture directory or packets.bin")
    parser.add_argument("--port", type=int, default=15555, help="loopback-only replay port; use an isolated simulator")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--wait-s", type=float, default=30.0)
    parser.add_argument("--inspect", action="store_true", help="validate and print capture metadata without publishing")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    path = args.archive / "packets.bin" if args.archive.is_dir() else args.archive
    try:
        result = archive_info(path) if args.inspect else replay(
            path, port=args.port, speed=args.speed, wait_s=args.wait_s,
            allow_incomplete=args.allow_incomplete,
        )
    except (OSError, KeyError, TypeError, ValueError, TimeoutError, zmq.ZMQError) as error:
        parser.exit(1, f"PICO replay: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "PICO replay stopped.\n")
    print(json.dumps(result, indent=2))
