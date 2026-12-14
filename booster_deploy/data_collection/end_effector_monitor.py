"""Compare measured positions with commands from the same robot-side timeline."""

from collections import deque
from typing import Any

import numpy as np

from .protocol import hand_vector


DEFAULT_POSITION_LIMITS = {"eg2": 100.0, "revo2": 0.2}
_UNITS = {"eg2": "opening units", "revo2": "rad"}
_ALERT_DELAY_NS = 500_000_000


class EndEffectorMonitor:
    """Live state for one side. The bridge subscriber serializes access."""

    def __init__(self, max_age_ms: float, limits: dict[str, float]) -> None:
        self._max_age_ns = round(max_age_ms * 1e6)
        self._limits = limits
        self._commands: deque[dict[str, Any]] = deque(maxlen=128)
        self.reset()

    def reset(self) -> None:
        self._commands.clear()
        self._feedback: dict[str, Any] | None = None
        self._comparison: dict[str, Any] | None = None
        self._above_limit_since_ns: int | None = None

    def _fresh(self, packet: dict[str, Any], now_ns: int) -> bool:
        return 0 <= now_ns - packet["server_received_monotonic_ns"] <= self._max_age_ns

    def ingest(self, packet: dict[str, Any]) -> None:
        if packet["kind"] == "hand":
            if self._commands:
                previous = self._commands[-1]
                if (packet["seq"] < previous["seq"]
                        or packet.get("hand_type", "revo2") != previous.get("hand_type", "revo2")
                        or packet.get("hand_id") != previous.get("hand_id")):
                    self.reset()
            self._commands.append(packet)
            return

        now_ns = packet["server_received_monotonic_ns"]
        feedback_ns = packet["received_wall_ns"]
        previous = self._feedback
        if (
            previous is None
            or not self._fresh(previous, now_ns)
            or not 0 <= feedback_ns - previous["received_wall_ns"] <= self._max_age_ns
            or packet["seq"] <= previous["seq"]
        ):
            self._above_limit_since_ns = None
        self._feedback = packet
        command = next(
            (
                candidate for candidate in reversed(self._commands)
                if 0 <= feedback_ns - candidate["received_wall_ns"] <= self._max_age_ns
                and self._fresh(candidate, now_ns)
            ),
            None,
        )
        self._comparison = None if command is None else self._compare(command, packet)
        if self._comparison is None or self._comparison["error"] <= self._comparison["limit"]:
            self._above_limit_since_ns = None
        elif self._above_limit_since_ns is None:
            self._above_limit_since_ns = feedback_ns

    def _compare(self, command: dict[str, Any], feedback: dict[str, Any]) -> dict[str, Any] | None:
        hand_type = command.get("hand_type", "revo2")
        if hand_type != feedback.get("hand_type", "revo2"):
            return None
        feedback_id = feedback.get("hand_id")
        if feedback_id is not None and command.get("hand_id") not in {None, feedback_id}:
            return None
        if not (feedback.get("field_valid") or {}).get("position", True):
            return None
        target = hand_vector("command.position", command["position"], hand_type=hand_type)
        measured = hand_vector("feedback.position", feedback["position"], hand_type=hand_type)
        names = command.get("joint_names")
        if hand_type == "revo2":
            feedback_names = feedback.get("joint_names")
            if not names or not feedback_names:
                return None
            if not all(isinstance(name, str) and name for name in [*names, *feedback_names]):
                return None
            if len(set(names)) != len(target) or set(names) != set(feedback_names):
                return None
            measured = measured[[feedback_names.index(name) for name in names]]
        errors = np.abs(target.astype(np.float64) - measured)
        index = int(np.argmax(errors))
        return {
            "hand_type": hand_type,
            "joint": names[index] if names and hand_type == "revo2" else None,
            "command": float(target[index]),
            "feedback": float(measured[index]),
            "error": float(errors[index]),
            "limit": self._limits[hand_type],
            "unit": _UNITS[hand_type],
        }

    def snapshot(self, now_ns: int) -> dict[str, Any]:
        if not self._commands:
            return {"status": "no_command"}
        if self._feedback is None:
            return {"status": "no_feedback"}
        if not self._fresh(self._commands[-1], now_ns):
            return {"status": "stale_command"}
        if not self._fresh(self._feedback, now_ns):
            return {"status": "stale_feedback"}
        if self._comparison is None:
            return {"status": "unmatched"}

        status = "ok"
        if self._above_limit_since_ns is not None:
            elapsed_ns = self._feedback["received_wall_ns"] - self._above_limit_since_ns
            status = "warning" if elapsed_ns >= _ALERT_DELAY_NS else "above_limit"
        return {**self._comparison, "status": status}
