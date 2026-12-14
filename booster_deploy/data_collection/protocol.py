#!/usr/bin/env python3
"""Wire protocol shared by T2 policy telemetry and passive data collection."""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np


PROTOCOL = "booster.t2.data.v3"
EQDS_MOTION_CMD_DIM = 680
EQDS_ROBOT_STATE_DIM = 990
EQDS_ACTION_DIM = 31
MOTION_TOKEN_DIM = 64
SMPL_INPUT_DIM = 900
HAND_DIM = 6
HAND_DIMENSIONS = {"revo2": HAND_DIM, "eg2": 1}
HAND_TYPE_IDS = {"revo2": 1, "eg2": 2}

CONTROL_SOURCE_HUMAN = 1
CONTROL_SOURCE_VLA = 2
CONTROL_SOURCE_PAUSED = 0


def _finite_vector(name: str, value: Any, *, size: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if size is not None and array.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def hand_vector(name: str, value: Any, *, hand_type: str, field: str = "position") -> np.ndarray:
    if not isinstance(hand_type, str) or hand_type not in HAND_DIMENSIONS:
        raise ValueError(f"unsupported hand_type {hand_type!r}")
    array = _finite_vector(name, value, size=HAND_DIMENSIONS[hand_type])
    if hand_type == "eg2" and field == "position" and np.any((array < 0) | (array > 1000)):
        raise ValueError(f"{name} EG2 opening must be in [0, 1000]")
    return array


def _hand_metadata(hand_type: str, hand_id: int | None) -> dict[str, Any]:
    if not isinstance(hand_type, str) or hand_type not in HAND_DIMENSIONS:
        raise ValueError(f"unsupported hand_type {hand_type!r}")
    if hand_id is not None and (type(hand_id) is not int or not 0 <= hand_id <= 255):
        raise ValueError("hand_id must be an integer in [0, 255]")
    metadata = {"hand_type": hand_type}
    if hand_id is not None:
        metadata["hand_id"] = hand_id
    return metadata


def _pack(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _unpack(payload: bytes) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid JSON T2 telemetry payload") from error
    if not isinstance(value, dict) or value.get("protocol") != PROTOCOL:
        raise ValueError("invalid T2 telemetry protocol header")
    return value


def _reference_value(reference: Any, name: str) -> Any:
    if isinstance(reference, dict):
        return reference.get(name)
    return getattr(reference, name, None)


def _consumed_reference(reference: Any | None) -> dict[str, Any] | None:
    """Serialize an optional post-alignment RT reference consumed by policy."""

    if reference is None:
        return None
    values = {
        "joint_pos_control": _finite_vector(
            "consumed_reference.joint_pos_control",
            _reference_value(reference, "joint_pos_control")
            if _reference_value(reference, "joint_pos_control") is not None
            else _reference_value(reference, "joint_pos"),
            size=EQDS_ACTION_DIM,
        ),
        "joint_vel_control": _finite_vector(
            "consumed_reference.joint_vel_control",
            _reference_value(reference, "joint_vel_control")
            if _reference_value(reference, "joint_vel_control") is not None
            else _reference_value(reference, "joint_vel"),
            size=EQDS_ACTION_DIM,
        ),
        "root_pos": _finite_vector(
            "consumed_reference.root_pos",
            _reference_value(reference, "root_pos"),
            size=3,
        ),
        "root_quat": _finite_vector(
            "consumed_reference.root_quat",
            _reference_value(reference, "root_quat"),
            size=4,
        ),
    }
    sample_idx = _reference_value(reference, "sample_idx")
    sample_ns = _reference_value(reference, "sample_ns")
    if sample_idx is None or int(sample_idx) < 0:
        raise ValueError("consumed_reference.sample_idx must be non-negative")
    if sample_ns is None or int(sample_ns) < 0:
        raise ValueError("consumed_reference.sample_ns must be non-negative")
    item = {
        "sample_idx": int(sample_idx),
        "sample_ns": int(sample_ns),
        **{key: value.tolist() for key, value in values.items()},
    }
    return item


def encode_state(
    *,
    seq: int,
    received_wall_ns: int,
    source_wall_ns: int,
    joint_pos_control: np.ndarray,
    joint_vel_control: np.ndarray,
    joint_torque_est_control: np.ndarray,
    rpy: np.ndarray,
    gyro: np.ndarray,
    acc: np.ndarray,
    received_monotonic_ns: int = 0,
    observation_session_id: str = "",
) -> bytes:
    arrays = {
        "joint_pos_control": _finite_vector(
            "joint_pos_control", joint_pos_control, size=31
        ),
        "joint_vel_control": _finite_vector(
            "joint_vel_control", joint_vel_control, size=31
        ),
        "joint_torque_est_control": _finite_vector(
            "joint_torque_est_control", joint_torque_est_control, size=31
        ),
        "rpy": _finite_vector("rpy", rpy, size=3),
        "gyro": _finite_vector("gyro", gyro, size=3),
        "acc": _finite_vector("acc", acc, size=3),
    }
    return _pack(
        {
            "protocol": PROTOCOL,
            "kind": "state",
            "received_monotonic_ns": int(received_monotonic_ns),
            "observation_session_id": str(observation_session_id),
            "seq": int(seq),
            "received_wall_ns": int(received_wall_ns),
            "source_wall_ns": int(source_wall_ns),
            **{key: value.tolist() for key, value in arrays.items()},
        }
    )


def encode_camera(
    *,
    seq: int,
    received_wall_ns: int,
    source_wall_ns: int,
    width: int,
    height: int,
    jpeg: bytes,
    stream: str = "ego_view",
) -> bytes:
    if width <= 0 or height <= 0 or not jpeg:
        raise ValueError(
            "camera frame must have positive dimensions and non-empty JPEG"
        )
    stream = str(stream).strip()
    if stream not in {"ego_view", "wrist_left", "wrist_right"}:
        raise ValueError(f"unsupported camera stream: {stream!r}")
    return _pack(
        {
            "protocol": PROTOCOL,
            "kind": "camera",
            "stream": stream,
            "seq": int(seq),
            "received_wall_ns": int(received_wall_ns),
            "source_wall_ns": int(source_wall_ns),
            "width": int(width),
            "height": int(height),
            "encoding": "jpeg",
            "jpeg_b64": base64.b64encode(bytes(jpeg)).decode("ascii"),
        }
    )


def encode_hand(
    *,
    side: str,
    seq: int,
    received_wall_ns: int,
    source_wall_ns: int,
    position: np.ndarray,
    joint_names: list[str] | tuple[str, ...] | None = None,
    hand_type: str = "revo2",
    hand_id: int | None = None,
) -> bytes:
    """Encode a Revo2 radian vector or an EG2 raw opening scalar."""

    side = str(side).strip().lower()
    if side not in {"left", "right"}:
        raise ValueError(f"hand side must be left or right, got {side!r}")
    values = hand_vector(f"hand_{side}.position", position, hand_type=hand_type)
    names = None if joint_names is None else [str(name) for name in joint_names]
    if names is not None and len(names) != HAND_DIMENSIONS[hand_type]:
        raise ValueError("hand joint_names must match the hand_type dimension")
    return _pack(
        {
            "protocol": PROTOCOL,
            "kind": "hand",
            **_hand_metadata(hand_type, hand_id),
            "side": side,
            "seq": int(seq),
            "received_wall_ns": int(received_wall_ns),
            "source_wall_ns": int(source_wall_ns),
            "position": values.tolist(),
            "joint_names": names,
        }
    )


def encode_hand_state(
    *,
    side: str,
    seq: int,
    received_wall_ns: int,
    source_wall_ns: int,
    position: np.ndarray,
    velocity: np.ndarray,
    effort: np.ndarray,
    joint_names: list[str] | tuple[str, ...] | None = None,
    field_valid: dict[str, bool] | None = None,
    hand_type: str = "revo2",
    hand_id: int | None = None,
) -> bytes:
    """Encode measured feedback without substituting commanded positions."""

    side = str(side).strip().lower()
    if side not in {"left", "right"}:
        raise ValueError(f"hand state side must be left or right, got {side!r}")
    values = {
        field: hand_vector(f"hand_state_{side}.{field}", value, hand_type=hand_type, field=field)
        for field, value in (
            ("position", position),
            ("velocity", velocity),
            ("effort", effort),
        )
    }
    names = None if joint_names is None else [str(name) for name in joint_names]
    if names is not None and len(names) != HAND_DIMENSIONS[hand_type]:
        raise ValueError("hand state joint_names must match the hand_type dimension")
    return _pack(
        {
            "protocol": PROTOCOL,
            "kind": "hand_state",
            **_hand_metadata(hand_type, hand_id),
            "side": side,
            "seq": int(seq),
            "received_wall_ns": int(received_wall_ns),
            "source_wall_ns": int(source_wall_ns),
            **{key: value.tolist() for key, value in values.items()},
            "joint_names": names,
            "field_valid": {
                field: bool((field_valid or {}).get(field, True))
                for field in ("position", "velocity", "effort")
            },
        }
    )


def encode_policy(
    *,
    seq: int,
    received_wall_ns: int,
    source_wall_ns: int,
    source: str,
    motion_cmd: np.ndarray | None = None,
    smpl_input: np.ndarray | None = None,
    robot_state: np.ndarray,
    normalized_action: np.ndarray,
    dof_target_control: np.ndarray,
    motion_token: np.ndarray,
    action_control: np.ndarray | None = None,
    consumed_reference: Any | None = None,
    inference_latency_ns: int | None = None,
    control_source: int = CONTROL_SOURCE_HUMAN,
    action_valid: bool = True,
    control_generation: int | None = None,
    model: dict[str, Any] | None = None,
) -> bytes:
    """Encode one EQDS or SMPL policy step and an optional consumed reference."""

    values = {
        "robot_state": _finite_vector(
            "robot_state", robot_state, size=EQDS_ROBOT_STATE_DIM
        ),
        "normalized_action": _finite_vector(
            "normalized_action", normalized_action, size=EQDS_ACTION_DIM
        ),
        "dof_target_control": _finite_vector(
            "dof_target_control", dof_target_control, size=EQDS_ACTION_DIM
        ),
        "motion_token": _finite_vector(
            "motion_token", motion_token, size=MOTION_TOKEN_DIM
        ),
    }
    if motion_cmd is not None and smpl_input is not None:
        raise ValueError("policy telemetry accepts at most one of motion_cmd or smpl_input")
    if motion_cmd is not None:
        values["motion_cmd"] = _finite_vector(
            "motion_cmd", motion_cmd, size=EQDS_MOTION_CMD_DIM
        )
    elif smpl_input is not None:
        values["smpl_input"] = _finite_vector(
            "smpl_input", smpl_input, size=SMPL_INPUT_DIM
        )
    # ``action_control`` is the command action consumed by the controller
    # (the value written to Portal's synced action buffer). The policy target
    # remains available separately for diagnostics.
    values["action_control"] = _finite_vector(
        "action_control",
        dof_target_control if action_control is None else action_control,
        size=EQDS_ACTION_DIM,
    )
    item: dict[str, Any] = {
        "protocol": PROTOCOL,
        "kind": "policy",
        "seq": int(seq),
        "received_wall_ns": int(received_wall_ns),
        "source_wall_ns": int(source_wall_ns),
        "source": str(source),
        "control_source": int(control_source),
        "action_valid": bool(action_valid),
        **{key: value.tolist() for key, value in values.items()},
    }
    reference = _consumed_reference(consumed_reference)
    if model is not None:
        if not isinstance(model, dict) or not isinstance(model.get("onnx_path"), str):
            raise ValueError("policy model must contain an ONNX path")
        item["model"] = dict(model)
    if control_generation is not None:
        item["control_generation"] = int(control_generation)
    if reference is not None:
        item["consumed_reference"] = reference
    if inference_latency_ns is not None:
        if int(inference_latency_ns) < 0:
            raise ValueError("inference_latency_ns must be non-negative")
        item["inference_latency_ns"] = int(inference_latency_ns)
    return _pack(item)


def decode(payload: bytes) -> dict[str, Any]:
    value = _unpack(payload)
    kind = value.get("kind")
    if kind == "state":
        for key, size in (
            ("joint_pos_control", 31),
            ("joint_vel_control", 31),
            ("rpy", 3),
            ("gyro", 3),
            ("acc", 3),
            ("joint_torque_est_control", 31),
        ):
            _finite_vector(key, value.get(key), size=size)
    elif kind == "camera":
        stream = value.get("stream", "ego_view")
        if stream not in {"ego_view", "wrist_left", "wrist_right"}:
            raise ValueError("camera payload has invalid stream")
        value["stream"] = stream
        encoded = value.pop("jpeg_b64", None)
        if not isinstance(encoded, str):
            raise ValueError("camera payload is missing jpeg_b64")
        try:
            value["jpeg"] = base64.b64decode(encoded, validate=True)
        except (ValueError, UnicodeEncodeError) as error:
            raise ValueError("invalid base64 camera payload") from error
    elif kind == "hand":
        side = str(value.get("side", "")).strip().lower()
        if side not in {"left", "right"}:
            raise ValueError("hand payload has invalid side")
        hand_type = value.get("hand_type", "revo2")
        _hand_metadata(hand_type, value.get("hand_id"))
        hand_vector("hand.position", value.get("position"), hand_type=hand_type)
        names = value.get("joint_names")
        if names is not None and (
            not isinstance(names, list) or len(names) != HAND_DIMENSIONS[hand_type]
        ):
            raise ValueError("hand payload joint_names must match the hand_type dimension")
    elif kind == "hand_state":
        if value.get("protocol") != PROTOCOL:
            raise ValueError("hand state payload requires the current T2 data protocol")
        side = str(value.get("side", "")).strip().lower()
        if side not in {"left", "right"}:
            raise ValueError("hand state payload has invalid side")
        hand_type = value.get("hand_type", "revo2")
        _hand_metadata(hand_type, value.get("hand_id"))
        for field in ("position", "velocity", "effort"):
            hand_vector(f"hand_state.{field}", value.get(field), hand_type=hand_type, field=field)
        names = value.get("joint_names")
        if names is not None and (
            not isinstance(names, list) or len(names) != HAND_DIMENSIONS[hand_type]
        ):
            raise ValueError("hand state payload joint_names must match the hand_type dimension")
        validity = value.get("field_valid")
        if validity is not None and (
            not isinstance(validity, dict)
            or any(
                not isinstance(validity.get(field), bool)
                for field in ("position", "velocity", "effort")
            )
        ):
            raise ValueError("hand state field_valid must contain three boolean flags")
    elif kind == "policy":
        if "motion_cmd" in value and "smpl_input" in value:
            raise ValueError("policy telemetry accepts at most one policy input")
        if "motion_cmd" in value:
            _finite_vector("motion_cmd", value.get("motion_cmd"), size=EQDS_MOTION_CMD_DIM)
        elif "smpl_input" in value:
            _finite_vector(
                "smpl_input", value.get("smpl_input"), size=SMPL_INPUT_DIM
            )
        for key, size in (
            ("robot_state", EQDS_ROBOT_STATE_DIM),
            ("normalized_action", EQDS_ACTION_DIM),
            ("dof_target_control", EQDS_ACTION_DIM),
        ):
            _finite_vector(key, value.get(key), size=size)
        _finite_vector(
            "action_control", value.get("action_control"), size=EQDS_ACTION_DIM
        )
        _finite_vector("motion_token", value.get("motion_token"), size=MOTION_TOKEN_DIM)
        reference = _consumed_reference(value.get("consumed_reference"))
        if reference is not None:
            value["consumed_reference"] = reference
        try:
            value["control_source"] = int(
                value.get("control_source", CONTROL_SOURCE_HUMAN)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("invalid policy control_source") from error
    else:
        raise ValueError(f"unknown T2 telemetry kind: {kind!r}")
    return value


def topic_payload(parts: list[bytes]) -> tuple[str, bytes]:
    """Accept both [topic, payload] and single-frame ``topic payload`` forms."""

    if len(parts) >= 2:
        return parts[0].decode("utf-8"), parts[-1]
    if len(parts) != 1:
        raise ValueError("empty telemetry message")
    topic, separator, payload = parts[0].partition(b" ")
    if not separator:
        raise ValueError("telemetry message has no topic")
    return topic.decode("utf-8"), payload
