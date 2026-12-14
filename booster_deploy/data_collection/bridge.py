#!/usr/bin/env python3
"""Passive Booster T2 telemetry and camera forwarder.

This process never publishes ROS commands and never calls a control API. It
only reads ``/low_state`` and the head/wrist RGB images, converts them to JPEG,
and publishes the latest samples to the collection server. Exact tracking-policy
telemetry can be forwarded from an explicitly configured local ZMQ stream; no
synthetic token, action, or observation is created when that stream is absent.
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
import time
import uuid
from collections import deque
from typing import Any

import cv2
import numpy as np
import zmq

from booster_deploy.controllers.collection_hand_control import eg2_message_type, hand_command_topic, resolve_hand_types
from booster_deploy.data_collection.contract import EG2_COLLECTION_RATE_HZ, HAND_JOINT_NAMES
from booster_deploy.data_collection.policy import collection_enabled
from booster_deploy.data_collection.protocol import (
    HAND_DIMENSIONS,
    decode,
    encode_camera,
    encode_hand,
    encode_hand_state,
    encode_state,
)


def _wall_stamp_ns(message: Any, fallback: int) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return fallback
    value = int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(
        getattr(stamp, "nanosec", 0)
    )
    return value if value > 0 else fallback


def _camera_rotation(value: str) -> int:
    try:
        degrees = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "camera rotation must be 0, 90, 180, or 270"
        ) from error
    if degrees not in (0, 90, 180, 270):
        raise argparse.ArgumentTypeError("camera rotation must be 0, 90, 180, or 270")
    return degrees


def _nv12_to_jpeg(
    message: Any, quality: int, rotate_degrees: int = 0
) -> tuple[bytes, int, int]:
    height = int(message.height)
    width = int(message.width)
    raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
    encoding = str(getattr(message, "encoding", "nv12")).lower().replace(" ", "")
    step = int(getattr(message, "step", width) or width)
    if encoding in {"nv12", "yuv420sp"}:
        if step < width or raw.size < height * 3 * step // 2:
            raise ValueError("NV12 payload is shorter than its dimensions require")
        yuv = raw[: height * 3 * step // 2].reshape(height * 3 // 2, step)[:, :width]
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
    elif encoding in {"rgb8", "bgr8"}:
        if step < width * 3 or raw.size < height * step:
            raise ValueError(
                f"{encoding} payload is shorter than its dimensions require"
            )
        image = (
            raw[: height * step]
            .reshape(height, step)[:, : width * 3]
            .reshape(height, width, 3)
        )
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if encoding == "rgb8" else image
    else:
        raise ValueError(f"unsupported head image encoding: {encoding!r}")
    rotate_code = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }.get(int(rotate_degrees))
    if rotate_code is not None:
        bgr = cv2.rotate(bgr, rotate_code)
    ok, encoded = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ValueError("OpenCV failed to encode head RGB frame")
    return encoded.tobytes(), int(bgr.shape[1]), int(bgr.shape[0])


class Bridge:
    """Forward passive robot observations and optional policy telemetry."""

    def __init__(self, args: argparse.Namespace) -> None:
        from booster_interface.msg import LowState
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import Float64MultiArray

        self._rclpy = rclpy
        self._stop = threading.Event()
        self._seq = 0
        self._observation_session_id = uuid.uuid4().hex
        self._camera_seq = {"ego_view": 0, "wrist_left": 0, "wrist_right": 0}
        self._hand_seq = {"left": 0, "right": 0}
        self._hand_state_seq = {"left": 0, "right": 0}
        self._configure_hand_interfaces(args)
        self._latest_eg2_feedback: dict[str, tuple[Any, int]] = {}
        hand_message_types = {"revo2": Float64MultiArray}
        if "eg2" in self._hand_types.values():
            hand_message_types["eg2"] = eg2_message_type()
        self._lock = threading.Lock()
        self._pub = zmq.Context.instance().socket(zmq.PUB)
        # Do not let a transient collector stall silently discard observations.
        # The collector owns backpressure through its FIFO and writer queue.
        self._pub.setsockopt(zmq.SNDHWM, 0)
        self._pub.setsockopt(zmq.LINGER, 0)
        self._pub.bind(f"tcp://*:{args.port}")
        self._inference_pub = None
        self._inference_pending: dict[tuple[bytes, str], bytes] = {}
        if getattr(args, "inference_port", 0):
            self._inference_pub = zmq.Context.instance().socket(zmq.PUB)
            self._inference_pub.setsockopt(zmq.SNDHWM, 32)
            self._inference_pub.setsockopt(zmq.LINGER, 0)
            self._inference_pub.bind(f"tcp://*:{args.inference_port}")
        self._policy_sub = None
        if args.policy_connect:
            self._policy_sub = zmq.Context.instance().socket(zmq.SUB)
            self._policy_sub.setsockopt(zmq.RCVHWM, 0)
            self._policy_sub.setsockopt(zmq.RCVTIMEO, 0)
            self._policy_sub.connect(args.policy_connect)
            self._policy_sub.subscribe(args.policy_topic.encode("utf-8"))
        self._jpeg_quality = args.jpeg_quality
        self._camera_rotate_degrees = args.camera_rotate_degrees
        self._pending_state: deque[bytes] = deque()
        self._pending_camera: deque[bytes] = deque()
        self._pending_policy: deque[bytes] = deque()
        self._pending_hand: dict[str, deque[bytes]] = {
            "left": deque(),
            "right": deque(),
        }
        self._pending_hand_state: dict[str, deque[bytes]] = {
            "left": deque(),
            "right": deque(),
        }
        self._camera_messages: dict[str, queue.Queue[tuple[Any, int]]] = {
            stream: queue.Queue(maxsize=4)
            for stream in ("ego_view", "wrist_left", "wrist_right")
        }
        self._camera_drop_counts: dict[str, int] = {
            stream: 0 for stream in self._camera_messages
        }
        self._camera_error_count = 0
        self._last_camera_error_report_s = -1.0
        self._camera_workers = [
            threading.Thread(
                target=self._camera_encode_loop,
                args=(stream,),
                name=f"t2-camera-encoder-{stream}",
                daemon=True,
            )
            for stream in self._camera_messages
        ]
        for worker in self._camera_workers:
            worker.start()

        rclpy.init(args=None)
        self._node = rclpy.create_node("t2_data_bridge_robot")
        self._node.create_subscription(LowState, args.state_topic, self._on_state, 100)
        # Camera drivers commonly offer BEST_EFFORT sensor-data QoS. Using
        # the matching profile is required for DDS endpoint discovery; the
        # default RELIABLE subscription can otherwise receive zero frames.
        self._node.create_subscription(
            Image, args.camera_topic, self._on_camera, qos_profile_sensor_data
        )
        # Wrist streams are best-effort: subscribe by default, but a missing
        # ROS topic simply yields no wrist packets and never blocks the bridge.
        if args.enable_wrist_cameras:
            self._node.create_subscription(
                Image,
                args.left_wrist_camera_topic,
                self._on_left_wrist_camera,
                qos_profile_sensor_data,
            )
            self._node.create_subscription(
                Image,
                args.right_wrist_camera_topic,
                self._on_right_wrist_camera,
                qos_profile_sensor_data,
            )
        self._subscribe_hands(hand_message_types, JointState, qos_profile_sensor_data)
        if self._sample_eg2_feedback:
            self._node.create_timer(1.0 / EG2_COLLECTION_RATE_HZ, self._sample_latest_eg2_feedback)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._period_s = 1.0 / args.publish_hz

    def _queue_inference(self, topic: bytes, payload: bytes, stream: str = "") -> None:
        if getattr(self, "_inference_pub", None) is not None:
            self._inference_pending[topic, stream] = payload

    def _configure_hand_interfaces(self, args: argparse.Namespace) -> None:
        overrides = {side: getattr(args, f"{side}_hand_topic") for side in ("left", "right")}
        self._hand_types = resolve_hand_types(topics=overrides)
        self._sample_eg2_feedback = (
            collection_enabled() or getattr(args, "eg2_native_feedback", False)
        ) and "eg2" in self._hand_types.values()
        self._hand_topics = {}
        self._hand_joint_names = {}
        self._hand_state_topics = {}
        for side, hand_type in self._hand_types.items():
            if hand_type is None:
                print(f"[bridge] {side}: no hand driver detected/side disabled", flush=True)
                continue
            topic = hand_command_topic(side, hand_type, topic=overrides[side])
            state_topic = getattr(args, f"{side}_hand_state_topic")
            if state_topic is None:
                joint_state_topic = f"/hand_{side}/joint_states"
                state_topic = os.getenv(f"BOOSTER_{side.upper()}_HAND_FEEDBACK_TOPIC", joint_state_topic)
                if self._sample_eg2_feedback and hand_type == "eg2" and state_topic == joint_state_topic:
                    state_topic = f"/hand_{side}/state"
            if not topic.startswith("/") or not state_topic.startswith("/"):
                raise ValueError(f"{side} hand topics must be absolute ROS topics")
            configured_names = getattr(args, f"{side}_hand_joint_names")
            names_env = f"BOOSTER_{side.upper()}_HAND_JOINT_NAMES"
            if configured_names is None:
                configured_names = os.getenv(names_env)
                if hand_type == "eg2" and configured_names and [
                    name.strip() for name in configured_names.split(",")
                ] == list(HAND_JOINT_NAMES[side]):
                    configured_names = None
            default_names = (
                [f"hand_{side}_gripper_joint"]
                if hand_type == "eg2" else list(HAND_JOINT_NAMES[side])
            )
            names = (
                [name.strip() for name in configured_names.split(",")]
                if configured_names else default_names
            )
            dimension = HAND_DIMENSIONS[hand_type]
            if len(names) != dimension or len(set(names)) != dimension or not all(names):
                raise ValueError(
                    f"{side} {hand_type} requires {dimension} distinct configured joint names; "
                    f"check --{side}-hand-joint-names or {names_env} (got {names!r})"
                )
            self._hand_topics[side] = topic
            self._hand_state_topics[side] = state_topic
            self._hand_joint_names[side] = names
            print(f"[bridge] {side}: {hand_type} commands={topic} feedback={state_topic}", flush=True)
        if len(set(self._hand_topics.values())) != len(self._hand_topics):
            raise ValueError("Left and right hand command topics must differ")

    def _subscribe_hands(self, message_types, joint_state_type, feedback_qos) -> None:
        pending_eg2 = {}
        for side, hand_type in self._hand_types.items():
            if hand_type is None:
                continue
            self._node.create_subscription(
                message_types[hand_type], self._hand_topics[side],
                lambda message, hand_side=side: self._on_hand(hand_side, message), 100,
            )
            state_topic = self._hand_state_topics[side]
            if hand_type == "eg2" and self._sample_eg2_feedback and state_topic != f"/hand_{side}/joint_states":
                pending_eg2[side] = state_topic
                continue
            self._node.create_subscription(
                joint_state_type, state_topic,
                lambda message, hand_side=side: self._on_hand_state(hand_side, message), feedback_qos,
            )
        if pending_eg2:
            self._discover_eg2_feedback(pending_eg2, feedback_qos)
            if pending_eg2:
                self._node.create_timer(
                    1.0, lambda: self._discover_eg2_feedback(pending_eg2, feedback_qos)
                )

    def _discover_eg2_feedback(self, pending: dict[str, str], qos) -> None:
        if not pending:
            return
        from rosidl_runtime_py.utilities import get_message

        for side, topic in list(pending.items()):
            type_names = {endpoint.topic_type for endpoint in self._node.get_publishers_info_by_topic(topic)}
            for type_name in sorted(type_names):
                try:
                    message_type = get_message(type_name)
                except (ImportError, AttributeError, ValueError):
                    continue
                if type_name != "sensor_msgs/msg/JointState" and "open_len_act" not in message_type.get_fields_and_field_types():
                    continue
                self._node.create_subscription(
                    message_type, topic,
                    lambda message, hand_side=side: self._on_hand_state(hand_side, message), qos,
                )
                print(f"[bridge] {side}: subscribed to {topic} ({type_name})", flush=True)
                del pending[side]
                break

    def _on_state(self, message: Any) -> None:
        now = time.time_ns()
        motors = list(message.motor_state_serial)
        if len(motors) != 31:
            return
        self._seq += 1
        payload = encode_state(
            seq=self._seq,
            received_monotonic_ns=time.monotonic_ns(),
            observation_session_id=self._observation_session_id,
            received_wall_ns=now,
            source_wall_ns=_wall_stamp_ns(message, now),
            joint_pos_control=np.asarray([motor.q for motor in motors]),
            joint_vel_control=np.asarray([motor.dq for motor in motors]),
            joint_torque_est_control=np.asarray([motor.tau_est for motor in motors]),
            rpy=np.asarray(message.imu_state.rpy),
            gyro=np.asarray(message.imu_state.gyro),
            acc=np.asarray(message.imu_state.acc),
        )
        with self._lock:
            self._pending_state.append(payload)
            self._queue_inference(b"t2.state", payload)

    def _on_camera(self, message: Any) -> None:
        # Keep the ROS callback short. JPEG conversion is performed by the
        # dedicated worker so DDS delivery cannot be blocked by image encoding.
        self._queue_camera("ego_view", message)

    def _on_left_wrist_camera(self, message: Any) -> None:
        self._queue_camera("wrist_left", message)

    def _on_right_wrist_camera(self, message: Any) -> None:
        self._queue_camera("wrist_right", message)

    def _queue_camera(self, stream: str, message: Any) -> None:
        item = (message, time.time_ns())
        messages = self._camera_messages[stream]
        try:
            messages.put_nowait(item)
        except queue.Full:
            # Recording consumes the latest-value snapshot. Drop the oldest
            # queued frame for this stream only, so a stalled head encoder can
            # never starve either wrist stream.
            try:
                messages.get_nowait()
            except queue.Empty:
                pass
            self._camera_drop_counts[stream] += 1
            try:
                messages.put_nowait(item)
            except queue.Full:
                self._camera_drop_counts[stream] += 1

    def _on_hand(self, side: str, message: Any) -> None:
        hand_type = self._hand_types[side]
        if hand_type is None:
            return
        now = time.time_ns()
        try:
            position = [message.value] if hand_type == "eg2" else message.data
            payload = encode_hand(
                side=side, seq=self._hand_seq[side] + 1,
                received_wall_ns=now, source_wall_ns=_wall_stamp_ns(message, now),
                position=position, joint_names=self._hand_joint_names[side],
                hand_type=hand_type, hand_id=message.hand_id if hand_type == "eg2" else None,
            )
        except (AttributeError, TypeError, ValueError, OverflowError):
            return
        self._hand_seq[side] += 1
        with self._lock:
            self._pending_hand[side].append(payload)

    def _on_left_hand(self, message: Any) -> None:
        self._on_hand("left", message)

    def _on_right_hand(self, message: Any) -> None:
        self._on_hand("right", message)

    def _on_hand_state(self, side: str, message: Any) -> None:
        if self._sample_eg2_feedback and self._hand_types[side] == "eg2":
            self._latest_eg2_feedback[side] = message, time.time_ns()
            return
        self._record_hand_state(side, message)

    def _sample_latest_eg2_feedback(self) -> None:
        # Both callbacks run in the same executor. Publish each ROS sample at most once.
        for side, (message, received_wall_ns) in self._latest_eg2_feedback.items():
            self._record_hand_state(side, message, received_wall_ns=received_wall_ns)
        self._latest_eg2_feedback.clear()

    def _record_hand_state(self, side: str, message: Any, *, received_wall_ns: int | None = None) -> None:
        hand_type = self._hand_types[side]
        if hand_type is None:
            return
        expected = list(self._hand_joint_names[side])
        if hand_type == "eg2" and hasattr(message, "open_len_act"):
            values = {"position": [message.open_len_act], "velocity": [0.0], "effort": [0.0]}
            validity = {"position": True, "velocity": False, "effort": False}
        else:
            parsed = self._joint_state_fields(hand_type, message, expected)
            if parsed is None:
                return
            values, validity = parsed
        if not validity["position"]:
            return
        now = time.time_ns() if received_wall_ns is None else received_wall_ns
        try:
            payload = encode_hand_state(
                side=side,
                seq=self._hand_state_seq[side] + 1,
                received_wall_ns=now,
                source_wall_ns=_wall_stamp_ns(message, now),
                position=values["position"],
                velocity=values["velocity"],
                effort=values["effort"],
                joint_names=expected,
                field_valid=validity,
                hand_type=hand_type,
            )
        except (TypeError, ValueError, OverflowError):
            return
        self._hand_state_seq[side] += 1
        with self._lock:
            self._pending_hand_state[side].append(payload)
            self._queue_inference(b"t2.feedback.hand", payload, side)

    @staticmethod
    def _joint_state_fields(hand_type: str, message: Any, expected: list[str]):
        names = list(getattr(message, "name", ()))
        if hand_type == "eg2" and len(names) <= 1:
            names = expected
        if len(names) != len(set(names)) or not set(expected).issubset(names):
            return None
        order = [names.index(name) for name in expected]
        values, validity = {}, {}
        for field in ("position", "velocity", "effort"):
            value = np.asarray(
                list(getattr(message, field, ())), dtype=np.float32
            ).reshape(-1)
            validity[field] = value.size == len(names) and bool(
                np.all(np.isfinite(value[order]))
            )
            values[field] = (
                value[order] if validity[field] else np.zeros(len(expected), dtype=np.float32)
            )
        return values, validity

    def _on_left_hand_state(self, message: Any) -> None:
        self._on_hand_state("left", message)

    def _on_right_hand_state(self, message: Any) -> None:
        self._on_hand_state("right", message)

    def _camera_encode_loop(self, stream: str) -> None:
        while not self._stop.is_set():
            try:
                message, callback_wall_ns = self._camera_messages[stream].get(
                    timeout=0.1
                )
            except queue.Empty:
                continue
            try:
                jpeg, width, height = _nv12_to_jpeg(
                    message, self._jpeg_quality, self._camera_rotate_degrees
                )
                self._camera_seq[stream] += 1
                payload = encode_camera(
                    seq=self._camera_seq[stream],
                    received_wall_ns=callback_wall_ns,
                    source_wall_ns=_wall_stamp_ns(message, callback_wall_ns),
                    width=width,
                    height=height,
                    jpeg=jpeg,
                    stream=stream,
                )
            except (ValueError, TypeError, cv2.error) as error:
                self._camera_error_count += 1
                now_s = time.monotonic()
                if now_s - self._last_camera_error_report_s >= 1.0:
                    self._last_camera_error_report_s = now_s
                    print(
                        "[t2 bridge] camera conversion failed "
                        f"count={self._camera_error_count} "
                        f"type={type(error).__name__}: {error}",
                        flush=True,
                    )
                continue
            with self._lock:
                self._pending_camera.append(payload)
                self._queue_inference(b"t2.camera", payload, stream)

    def _poll_policy(self) -> None:
        if self._policy_sub is None:
            return
        while True:
            try:
                parts = self._policy_sub.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            payload = parts[-1]
            try:
                if decode(payload).get("kind") != "policy":
                    continue
            except ValueError:
                continue
            with self._lock:
                self._pending_policy.append(payload)

    def run(self) -> None:
        next_tick = time.monotonic()
        try:
            while not self._stop.is_set() and self._rclpy.ok():
                self._executor.spin_once(timeout_sec=0.005)
                self._poll_policy()
                now = time.monotonic()
                if now < next_tick:
                    continue
                next_tick += self._period_s
                with self._lock:
                    pending = (
                        [(b"t2.state", payload) for payload in self._pending_state],
                        [(b"t2.camera", payload) for payload in self._pending_camera],
                        [(b"t2.policy", payload) for payload in self._pending_policy],
                        [
                            (b"t2.hand", payload)
                            for side in ("left", "right")
                            for payload in self._pending_hand[side]
                        ],
                        [
                            (b"t2.feedback.hand", payload)
                            for side in ("left", "right")
                            for payload in self._pending_hand_state[side]
                        ],
                    )
                    self._pending_state.clear()
                    self._pending_camera.clear()
                    self._pending_policy.clear()
                    for hand_queue in self._pending_hand.values():
                        hand_queue.clear()
                    for hand_state_queue in self._pending_hand_state.values():
                        hand_state_queue.clear()
                    inference_pending = list(getattr(self, "_inference_pending", {}).items())
                    if inference_pending:
                        self._inference_pending.clear()
                if getattr(self, "_inference_pub", None) is not None:
                    for (topic, _stream), payload in inference_pending:
                        self._inference_pub.send_multipart([topic, payload])
                for topic_packets in pending:
                    for topic, payload in topic_packets:
                        self._pub.send_multipart([topic, payload])
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        for worker in self._camera_workers:
            worker.join(timeout=2.0)
        try:
            self._node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        finally:
            self._pub.close(linger=0)
            if getattr(self, "_inference_pub", None) is not None:
                self._inference_pub.close(linger=0)
            if self._policy_sub is not None:
                self._policy_sub.close(linger=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5560)
    parser.add_argument(
        "--eg2-native-feedback", action="store_true",
        help="sample native EG2 feedback for VLA even outside collection mode",
    )
    parser.add_argument(
        "--inference-port", type=int, default=0,
        help="latest-per-stream inference PUB port; 0 disables; recording stays on --port",
    )
    parser.add_argument("--publish-hz", type=float, default=50.0)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument(
        "--camera-rotate-degrees",
        type=_camera_rotation,
        default=os.getenv("T2_CAMERA_ROTATE_DEGREES", "0"),
        help="clockwise RGB rotation; defaults to T2_CAMERA_ROTATE_DEGREES or 0",
    )
    parser.add_argument("--state-topic", default="/low_state")
    parser.add_argument("--camera-topic", default="/boostercamera/head/rgb")
    parser.add_argument(
        "--enable-wrist-cameras",
        dest="enable_wrist_cameras",
        action="store_true",
        default=True,
        help="subscribe to wrist camera topics (default: enabled; best-effort)",
    )
    parser.add_argument(
        "--no-wrist-cameras",
        dest="enable_wrist_cameras",
        action="store_false",
        help="disable wrist camera subscriptions",
    )
    parser.add_argument(
        "--left-wrist-camera-topic", default="/boostercamera/lefthand/rgb"
    )
    parser.add_argument(
        "--right-wrist-camera-topic", default="/boostercamera/righthand/rgb"
    )
    parser.add_argument(
        "--left-hand-topic",
        default=None,
    )
    parser.add_argument(
        "--right-hand-topic",
        default=None,
    )
    parser.add_argument(
        "--left-hand-joint-names",
        default=None,
        help="comma-separated names; defaults to BOOSTER_LEFT_HAND_JOINT_NAMES or detected hand type",
    )
    parser.add_argument(
        "--right-hand-joint-names",
        default=None,
        help="comma-separated names; defaults to BOOSTER_RIGHT_HAND_JOINT_NAMES or detected hand type",
    )
    parser.add_argument(
        "--left-hand-state-topic",
        help="override the left feedback topic selected for the hand type",
    )
    parser.add_argument(
        "--right-hand-state-topic",
        help="override the right feedback topic selected for the hand type",
    )
    parser.add_argument(
        "--policy-connect",
        default=None,
        help="explicit local JSON policy telemetry endpoint; disabled by default",
    )
    parser.add_argument("--policy-topic", default="t2.policy")
    args = parser.parse_args()
    if (
        not 1 <= args.port <= 65535
        or not 0 <= args.inference_port <= 65535
        or args.inference_port == args.port
        or args.publish_hz <= 0
        or not 1 <= args.jpeg_quality <= 100
    ):
        parser.error("invalid port, publish rate, or JPEG quality")
    Bridge(args).run()


if __name__ == "__main__":
    main()
