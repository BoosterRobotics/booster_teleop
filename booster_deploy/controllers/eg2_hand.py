"""Scalar EG2 opening commands for the standard PICO portal."""

from dataclasses import dataclass
import math
import os

EG2_CLOSED = 0
EG2_OPEN = 1000


def eg2_opening_from_trigger(trigger: float) -> float:
    """Map a released trigger to fully open and a pressed trigger to closed."""
    if not math.isfinite(trigger):
        raise ValueError("EG2 trigger must be finite")
    ratio = min(max(trigger, 0.0), 1.0)
    return EG2_OPEN + ratio * (EG2_CLOSED - EG2_OPEN)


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

    @classmethod
    def from_env(cls, side: str):
        name = f"BOOSTER_{side.upper()}_HAND_ID"
        try:
            hand_id = int(os.getenv(name, "1"))
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer in [0, 255]") from exc
        if not 0 <= hand_id <= 255:
            raise ValueError(f"{name} must be an integer in [0, 255]")
        return cls(f"/hand_{side}/open_len_set", hand_id)

    def make_message(self, message_type, node, opening: float):
        if not EG2_CLOSED <= opening <= EG2_OPEN:
            raise ValueError("EG2 opening must be in [0, 1000]")
        message = message_type()
        message.header.stamp = node.get_clock().now().to_msg()
        message.hand_id = self.hand_id
        message.value = int(round(opening))
        return message
