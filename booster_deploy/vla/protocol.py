"""Wire contract for GR00T T2 motion-token chunks."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


TOKEN_PROTOCOL = "booster.t2.token.v1"
TOKEN_SCHEMA = "t2.gr00t.motion_token.v1"
TARGET_PROTOCOL = "booster.t2.target.v1"
TARGET_SCHEMA = "t2.gr00t.decoded_target.v1"
TOKEN_HORIZON = 40
MOTION_TOKEN_DIM = 64
ACTION_DIM = 31
HAND_DIM = 6
END_EFFECTOR_ACTIONS = {"hand": HAND_DIM, "gripper": 1}


def _finite_array(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have shape {shape} and finite values")
    return array


def _end_effector_actions(value: dict[str, Any]) -> dict[str, np.ndarray]:
    prefixes = [
        prefix for prefix in END_EFFECTOR_ACTIONS
        if any(f"{prefix}_{side}" in value for side in ("left", "right"))
    ]
    if len(prefixes) != 1:
        raise ValueError("VLA token must contain one pair of hand or gripper actions")
    prefix = prefixes[0]
    shape = (TOKEN_HORIZON, END_EFFECTOR_ACTIONS[prefix])
    return {
        key: _finite_array(key, value.get(key), shape)
        for key in (f"{prefix}_left", f"{prefix}_right")
    }


def encode_token(
    *,
    revision: int,
    base_state_seq: int,
    created_ns: int,
    prompt: str,
    motion_token: np.ndarray,
    hand_left: np.ndarray | None = None,
    hand_right: np.ndarray | None = None,
    gripper_left: np.ndarray | None = None,
    gripper_right: np.ndarray | None = None,
    reference_joint_pos_control: np.ndarray | None = None,
    observation_session_id: str = "",
    base_state_monotonic_ns: int = 0,
) -> bytes:
    token = _finite_array(
        "motion_token", motion_token, (TOKEN_HORIZON, MOTION_TOKEN_DIM)
    )
    actions = _end_effector_actions({
        key: action for key, action in (
            ("hand_left", hand_left), ("hand_right", hand_right),
            ("gripper_left", gripper_left), ("gripper_right", gripper_right),
        ) if action is not None
    })
    if min(int(revision), int(base_state_seq), int(created_ns)) < 0:
        raise ValueError("token revision, base_state_seq, and created_ns must be non-negative")
    if not isinstance(observation_session_id, str) or len(observation_session_id) > 128:
        raise ValueError("invalid VLA observation_session_id")
    if int(base_state_monotonic_ns) < 0:
        raise ValueError("VLA base_state_monotonic_ns must be non-negative")
    value: dict[str, Any] = {
        "protocol": TOKEN_PROTOCOL,
        "kind": "token",
        "schema": TOKEN_SCHEMA,
        "revision": int(revision),
        "base_state_seq": int(base_state_seq),
        "created_ns": int(created_ns),
        "observation_session_id": str(observation_session_id),
        "base_state_monotonic_ns": int(base_state_monotonic_ns),
        "prompt": str(prompt),
        "motion_token": token.tolist(),
        **{key: action.tolist() for key, action in actions.items()},
        "action_semantics": (
            "normalized_residual_about_reference"
            if reference_joint_pos_control is not None
            else "normalized_residual_about_default"
        ),
    }
    if reference_joint_pos_control is not None:
        reference = _finite_array(
            "reference_joint_pos_control",
            reference_joint_pos_control,
            (TOKEN_HORIZON, ACTION_DIM),
        )
        value["reference_joint_pos_control"] = reference.tolist()
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_token(payload: bytes | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, dict):
        value = dict(payload)
    else:
        try:
            value = json.loads(
                payload.decode("utf-8") if isinstance(payload, bytes) else payload
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid VLA token JSON") from error
    if not isinstance(value, dict):
        raise ValueError("VLA token payload must be an object")
    if value.get("protocol") != TOKEN_PROTOCOL:
        raise ValueError("unsupported VLA token protocol")
    if value.get("kind") != "token" or value.get("schema") != TOKEN_SCHEMA:
        raise ValueError("unsupported VLA token schema")
    for field in ("revision", "base_state_seq", "created_ns"):
        try:
            value[field] = int(value[field])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid VLA token field {field}") from error
        if value[field] < 0:
            raise ValueError(f"VLA token field {field} must be non-negative")
    value["motion_token"] = _finite_array(
        "motion_token", value.get("motion_token"), (TOKEN_HORIZON, MOTION_TOKEN_DIM)
    )
    session_id = value.get("observation_session_id", "")
    if not isinstance(session_id, str) or len(session_id) > 128:
        raise ValueError("invalid VLA observation_session_id")
    value["observation_session_id"] = session_id
    try:
        value["base_state_monotonic_ns"] = int(value.get("base_state_monotonic_ns", 0))
    except (TypeError, ValueError) as error:
        raise ValueError("invalid VLA base_state_monotonic_ns") from error
    if value["base_state_monotonic_ns"] < 0:
        raise ValueError("VLA base_state_monotonic_ns must be non-negative")
    value.update(_end_effector_actions(value))
    reference = value.get("reference_joint_pos_control")
    if reference is not None:
        value["reference_joint_pos_control"] = _finite_array(
            "reference_joint_pos_control",
            reference,
            (TOKEN_HORIZON, ACTION_DIM),
        )
    return value


def encode_target(
    *, revision: int, index: int, action: np.ndarray, created_ns: int,
    control_generation: int | None = None,
    sequence: int | None = None,
    control_source: int | None = None,
) -> bytes:
    target = _finite_array("action", action, (ACTION_DIM,))
    if min(int(revision), int(index), int(created_ns)) < 0:
        raise ValueError("target revision, index, and created_ns must be non-negative")
    value = {
        "protocol": TARGET_PROTOCOL,
        "kind": "decoded_target",
        "schema": TARGET_SCHEMA,
        "revision": int(revision),
        "index": int(index),
        "created_ns": int(created_ns),
        "action": target.tolist(),
    }
    for field, item in (("control_generation", control_generation), ("sequence", sequence),
                        ("control_source", control_source)):
        if item is not None:
            if int(item) < 0:
                raise ValueError(f"target {field} must be non-negative")
            value[field] = int(item)
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def decode_target(payload: bytes | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload, dict):
        value = dict(payload)
    else:
        try:
            value = json.loads(
                payload.decode("utf-8") if isinstance(payload, bytes) else payload
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid VLA decoded target JSON") from error
    if not isinstance(value, dict):
        raise ValueError("VLA decoded target payload must be an object")
    if value.get("protocol") != TARGET_PROTOCOL:
        raise ValueError("unsupported VLA target protocol")
    if value.get("kind") != "decoded_target" or value.get("schema") != TARGET_SCHEMA:
        raise ValueError("unsupported VLA target schema")
    for field in ("revision", "index", "created_ns"):
        try:
            value[field] = int(value[field])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid VLA target field {field}") from error
        if value[field] < 0:
            raise ValueError(f"VLA target field {field} must be non-negative")
    if value["index"] >= TOKEN_HORIZON:
        raise ValueError(f"VLA target index must be less than {TOKEN_HORIZON}")
    for field in ("control_generation", "sequence", "control_source"):
        if field in value:
            value[field] = int(value[field])
            if value[field] < 0:
                raise ValueError(f"VLA target {field} must be non-negative")
    value["action"] = _finite_array(
        "action", value.get("action"), (ACTION_DIM,)
    )
    return value


def topic_payload(parts: list[bytes]) -> tuple[str, bytes]:
    if len(parts) >= 2:
        return parts[0].decode("utf-8"), parts[-1]
    if len(parts) != 1:
        raise ValueError("empty VLA token message")
    topic, separator, payload = parts[0].partition(b" ")
    if not separator:
        raise ValueError("VLA token message has no topic")
    return topic.decode("utf-8"), payload


__all__ = [
    "ACTION_DIM",
    "HAND_DIM",
    "MOTION_TOKEN_DIM",
    "TOKEN_HORIZON",
    "TOKEN_PROTOCOL",
    "TOKEN_SCHEMA",
    "TARGET_PROTOCOL",
    "TARGET_SCHEMA",
    "decode_target",
    "decode_token",
    "encode_target",
    "encode_token",
    "topic_payload",
]
