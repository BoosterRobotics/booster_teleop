"""End-effector adapters for collection; body control stays in the upstream portal."""

from contextlib import contextmanager
import os

import numpy as np

from booster_deploy.controllers.collection_robot_controller import (
    BoosterRobotPortal,
    BoosterControlState,
    Float64MultiArray,
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
)
from booster_deploy.controllers.collection_hand_control import Eg2HandConfig, eg2_message_type, resolve_hand_types, validate_eg2_positions
from booster_deploy.hand_retargeting.stall_recovery import HandStallRecovery


@contextmanager
def _revo2_configuration(hand_types):
    saved = {}
    for side, kind in hand_types.items():
        if kind != "revo2":
            for suffix in ("JOINT_NAMES", "OPEN_POSITION", "CLOSED_POSITION"):
                name = f"BOOSTER_{side.upper()}_HAND_{suffix}"
                if name in os.environ:
                    saved[name] = os.environ.pop(name)
    try:
        yield
    finally:
        os.environ.update(saved)


class _AbsentHandPublisher:
    def get_subscription_count(self):
        return 0

    def publish(self, _message):
        return None


class CollectionRobotPortal(BoosterRobotPortal):
    def _init_hand_trigger_config(self):
        self.hand_types = resolve_hand_types()
        self.eg2_hands = {
            side: Eg2HandConfig.from_env(side) for side, kind in self.hand_types.items() if kind == "eg2"
        }
        with _revo2_configuration(self.hand_types):
            super()._init_hand_trigger_config()
        self._upstream_hand_topics = {side: getattr(self, f"{side}_hand_topic") for side in self.hand_types}
        self.revo2_hand_sides = tuple(side for side, kind in self.hand_types.items() if kind == "revo2")
        self.hand_stall_recovery = HandStallRecovery(
            self.hand_stall_recovery.config,
            joint_names={side: getattr(self, f"{side}_hand_joint_names") for side in self.revo2_hand_sides},
            open_positions={side: getattr(self, f"{side}_hand_open_position") for side in self.revo2_hand_sides},
            closed_positions={side: getattr(self, f"{side}_hand_closed_position") for side in self.revo2_hand_sides},
            logger=self.logger,
        )
        for side, kind in self.hand_types.items():
            if kind == "eg2":
                config = self.eg2_hands[side]
                setattr(self, f"{side}_hand_topic", config.topic)
                setattr(self, f"{side}_hand_joint_names", [f"hand_{side}_gripper_joint"])
                setattr(self, f"{side}_hand_open_position", list(config.opened))
                setattr(self, f"{side}_hand_closed_position", list(config.closed))
            elif kind is None:
                setattr(self, f"{side}_hand_topic", None)
                setattr(self, f"{side}_hand_joint_names", [])
                setattr(self, f"{side}_hand_open_position", [])
                setattr(self, f"{side}_hand_closed_position", [])
                command = Float64MultiArray()
                command.data = []
                self._last_hand_commands[side] = command
        topics = [getattr(self, f"{side}_hand_topic") for side, kind in self.hand_types.items() if kind]
        if len(topics) != len(set(topics)):
            raise ValueError("Left and right hand command topics must differ")
        self.logger.info("Collection end effectors: %s", self.hand_types)

    def create_low_cmd_publisher(self, name):
        topics = {side: getattr(self, f"{side}_hand_topic") for side in self.hand_types}
        for side, topic in self._upstream_hand_topics.items():
            setattr(self, f"{side}_hand_topic", topic)
        try:
            publisher = super().create_low_cmd_publisher(name)
        finally:
            for side, topic in topics.items():
                setattr(self, f"{side}_hand_topic", topic)
        message_type = eg2_message_type() if self.eg2_hands else None
        for side, kind in self.hand_types.items():
            if kind == "revo2":
                continue
            previous = getattr(self, f"{side}_hand_cmd_publisher")
            self.publish_node.destroy_publisher(previous)
            replacement = _AbsentHandPublisher() if kind is None else self.publish_node.create_publisher(
                message_type, topics[side],
                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST),
            )
            setattr(self, f"{side}_hand_cmd_publisher", replacement)
        return publisher

    def _make_hand_command(self, names, position):
        for side, kind in self.hand_types.items():
            if list(names) != getattr(self, f"{side}_hand_joint_names"):
                continue
            if kind is None or kind == "eg2" and len(position) != 1:
                message = Float64MultiArray()
                message.data = []
                return message
            if kind == "eg2":
                message = Float64MultiArray()
                message.data = validate_eg2_positions(position)
                return message
        return super()._make_hand_command(names, position)

    def _publish_hand_command(self, hand_side, command):
        kind = self.hand_types[hand_side]
        if kind is None:
            return
        if kind == "eg2":
            if len(command.data) != 1:
                return
            if self.control_state != BoosterControlState.WALKING:
                self._walking_hand_close_starts = {}
            publisher = getattr(self, f"{hand_side}_hand_cmd_publisher")
            publisher.publish(self.eg2_hands[hand_side].make_message(eg2_message_type(), self.publish_node, command.data))
            self._last_hand_commands[hand_side] = command
            return
        return super()._publish_hand_command(hand_side, command)

    def _apply_hand_stall_recovery(self, hand_side, desired_positions, *, now_s):
        if self.hand_types[hand_side] != "revo2":
            return np.asarray(desired_positions, dtype=np.float64)
        return super()._apply_hand_stall_recovery(hand_side, desired_positions, now_s=now_s)

    def _hand_feedback_handler(self, hand_side, message):
        if self.hand_types[hand_side] == "revo2":
            return super()._hand_feedback_handler(hand_side, message)
