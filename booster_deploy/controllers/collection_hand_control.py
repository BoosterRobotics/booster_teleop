"""Hand interface discovery, EG2 commands and real-hand state gating."""

from dataclasses import dataclass
import math
import os
import time


def hand_type_from_env(side: str | None = None) -> str:
    name = f"BOOSTER_{side.upper()}_HAND_TYPE" if side else "BOOSTER_HAND_TYPE"
    hand_type = os.getenv(name, os.getenv("BOOSTER_HAND_TYPE", "auto")).strip().lower()
    if hand_type not in {"auto", "revo2", "eg2", "none"}:
        raise ValueError(f"{name} must be 'auto', 'revo2', 'eg2' or 'none'")
    return hand_type


def hand_command_topic(side: str, hand_type: str, *, topic: str | None = None) -> str:
    revo2_topic = f"/hand_{side}/{side}_revo2_hand_position_controller/commands"
    configured = os.getenv(f"BOOSTER_{side.upper()}_HAND_TOPIC")
    if hand_type == "eg2" and configured == revo2_topic:
        configured = None
    return topic or configured or (f"/hand_{side}/open_len_set" if hand_type == "eg2" else revo2_topic)


def detect_hand_types(node, *, timeout_s: float, requested=None, topics=None) -> dict[str, str | None]:
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("BOOSTER_HAND_DISCOVERY_TIMEOUT_S must be finite and positive")
    interfaces = {
        "eg2": "eg5cd1_interfaces/msg/SetInt32",
        "revo2": "std_msgs/msg/Float64MultiArray",
    }
    if requested is None:
        requested = {side: hand_type_from_env(side) for side in ("left", "right")}
    deadline = time.monotonic() + timeout_s
    while True:
        detected = {side: set() for side, kind in requested.items() if kind == "auto"}
        for hand_type, message_type in interfaces.items():
            for side in detected:
                topic = hand_command_topic(side, hand_type, topic=(topics or {}).get(side))
                subscribers = node.get_subscriptions_info_by_topic(topic)
                if any(
                    endpoint.topic_type == message_type
                    and not getattr(endpoint, "node_name", "").startswith(
                        ("t2_data_bridge_robot", "_ros2cli", "rosbag2_recorder")
                    )
                    for endpoint in subscribers
                ):
                    detected[side].add(hand_type)
        for side, candidates in detected.items():
            if len(candidates) > 1:
                raise RuntimeError(
                    f"Ambiguous {side} hand drivers: {sorted(candidates)}; stop unused drivers "
                    f"or set BOOSTER_{side.upper()}_HAND_TYPE=revo2/eg2/none explicitly. "
                    "No hand commands were sent."
                )
        if all(detected.values()) or time.monotonic() >= deadline:
            return {
                side: (next(iter(detected[side]), None) if kind == "auto" else
                       None if kind == "none" else kind)
                for side, kind in requested.items()
            }
        time.sleep(0.05)


def resolve_hand_types(sides=("left", "right"), *, topics=None) -> dict[str, str | None]:
    requested = {side: hand_type_from_env(side) for side in sides}
    if "auto" not in requested.values():
        return {side: None if kind == "none" else kind for side, kind in requested.items()}
    import rclpy
    from rclpy.context import Context

    timeout_s = float(os.getenv("BOOSTER_HAND_DISCOVERY_TIMEOUT_S", "5"))
    context = Context()
    rclpy.init(context=context)
    node = None
    try:
        node = rclpy.create_node("booster_hand_interface_probe", context=context)
        return detect_hand_types(node, timeout_s=timeout_s, requested=requested, topics=topics)
    finally:
        if node is not None:
            node.destroy_node()
        context.shutdown()


def validate_eg2_positions(values) -> list[float]:
    positions = [float(value) for value in values]
    if len(positions) != 1 or not math.isfinite(positions[0]) or not 0 <= positions[0] <= 1000:
        raise ValueError("EG2 opening must contain one finite value in [0, 1000]")
    return positions


def eg2_message_type():
    try:
        from eg5cd1_interfaces.msg import SetInt32
    except ImportError as exc:
        raise RuntimeError(
            "EG2 requires eg5cd1_interfaces.msg.SetInt32; source "
            "/opt/booster/BoosterHal/hand/inspire-control-ros2-interface/install/setup.bash"
        ) from exc
    return SetInt32


@dataclass(frozen=True)
class Eg2HandConfig:
    topic: str
    hand_id: int
    opened: tuple[float, ...]
    closed: tuple[float, ...]

    @classmethod
    def from_env(cls, side: str, *, topic: str | None = None):
        prefix = f"BOOSTER_{side.upper()}_HAND"
        topic = hand_command_topic(side, "eg2", topic=topic)
        if not topic.startswith("/"):
            raise ValueError(f"{prefix}_TOPIC must be an absolute ROS topic")
        hand_id = int(os.getenv(f"{prefix}_ID", "1"))
        if not 0 <= hand_id <= 255:
            raise ValueError(f"{prefix}_ID must be in [0, 255]")

        def position(pose: str, default: str) -> tuple[float, ...]:
            common = os.getenv(f"BOOSTER_EG2_{pose}_POSITION", default)
            raw = os.getenv(f"{prefix}_{pose}_POSITION", common)
            try:
                return tuple(validate_eg2_positions(raw.split(",")))
            except ValueError as exc:
                raise ValueError(f"{prefix}_{pose}_POSITION: {exc}") from exc

        opened = position("OPEN", "1000")
        closed = position("CLOSED", "0")
        if opened[0] <= closed[0]:
            raise ValueError("EG2 open position must be greater than closed position")
        return cls(topic, hand_id, opened, closed)

    def make_message(self, message_type, node, positions):
        opening = validate_eg2_positions(positions)[0]
        message = message_type()
        message.header.stamp = node.get_clock().now().to_msg()
        message.hand_id = self.hand_id
        message.value = int(round(opening))
        return message


def hand_control_active_for_state(
    control_state: str,
    output_mode: str,
    *,
    collection_enabled: bool,
) -> bool:
    """Gate live hands identically for teleoperation and collection Custom states."""
    state = getattr(control_state, "value", control_state)
    if state == "walking":
        return False
    if state == "pvt_hold":
        return output_mode == "hold"
    return state == "tracking" and output_mode == "policy"
