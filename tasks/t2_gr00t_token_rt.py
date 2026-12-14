"""GR00T motion-token policy running through the normal T2 deploy Portal."""

from __future__ import annotations

import json
import os
import time
from collections import deque

import numpy as np
import torch
import zmq

from booster_deploy.controllers.base_controller import Policy
from booster_deploy.controllers.controller_cfg import (
    BoosterRobotControllerCfg,
    ControllerCfg,
    MujocoControllerCfg,
    PolicyCfg,
)
from booster_deploy.data_collection.contract import CONTROL_TO_POLICY
from booster_deploy.data_collection.protocol import decode as decode_observation
from booster_deploy.data_collection.policy import PolicyTelemetryPublisher
from booster_deploy.data_collection.model_selection import model_metadata
from booster_deploy.inference.onnxruntime_session import OnnxRuntimeSession
from booster_deploy.robots.booster import T2_32DOF_CFG
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from booster_deploy.vla.protocol import (
    ACTION_DIM,
    MOTION_TOKEN_DIM,
    TOKEN_HORIZON,
    decode_token,
    encode_target,
    topic_payload,
)

POLICY_TO_CONTROL = np.argsort(CONTROL_TO_POLICY)
STATE_STEP_DIM = 99
STATE_HISTORY = 10
SESSION_RESUME_BROADCAST_S = 2.0
SESSION_RESUME_INTERVAL_S = 0.1
SESSION_CONTROL_HEARTBEAT_S = 1.0


def resolve_token_frame_index(base_source_ns: int, latest_source_ns: int) -> int | None:
    if base_source_ns <= 0 or latest_source_ns < base_source_ns:
        return 0
    age_frames = (latest_source_ns - base_source_ns) // 20_000_000
    return None if age_frames >= TOKEN_HORIZON else int(age_frames)


def normalized_action_target(
    action_policy: np.ndarray,
    *,
    offset_control: np.ndarray,
    scale_control: np.ndarray,
) -> np.ndarray:
    action = np.clip(np.asarray(action_policy, dtype=np.float32).reshape(ACTION_DIM), -10.0, 10.0)
    offset = np.asarray(offset_control, dtype=np.float32).reshape(ACTION_DIM)
    scale = np.asarray(scale_control, dtype=np.float32).reshape(ACTION_DIM)
    return offset + action[POLICY_TO_CONTROL] * scale


def _projected_gravity(quaternion: np.ndarray) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float32).reshape(4)
    value /= max(float(np.linalg.norm(value)), 1.0e-8)
    w, x, y, z = value
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    return rotation.T @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)


@configclass
class T2Gr00tTokenPolicyCfg(PolicyCfg):
    token_connect: str = "tcp://127.0.0.1:5562"
    token_topic: str = "t2.motion_token"
    observation_connect: str = "tcp://127.0.0.1:5560"
    decoder_mode: str = "direct"
    motion_token_decoder_onnx: str = ""
    kin_decoder_onnx: str = ""
    controller_onnx: str = ""
    token_timeout_s: float = 1.0
    target_bind: str = "0.0.0.0"
    target_port: int = 5563
    control_bind: str = "0.0.0.0"
    control_port: int = 5565
    web_control_bind: str = "0.0.0.0"
    web_control_port: int = 0
    target_connect: str = "tcp://127.0.0.1:5563"
    action_offset_source: str = "default_pos"
    decoder_output_semantics: str = "normalized_residual"
    parent_target_output: bool = True


class T2Gr00tTokenPolicy(Policy):
    def __init__(self, cfg: T2Gr00tTokenPolicyCfg, controller) -> None:
        super().__init__(cfg, controller)
        if cfg.decoder_mode not in {"direct", "two_stage"}:
            raise ValueError("decoder_mode must be direct or two_stage")
        if cfg.decoder_output_semantics not in {"normalized_residual", "absolute_target"}:
            raise ValueError(
                "decoder_output_semantics must be normalized_residual or absolute_target"
            )
        if cfg.decoder_mode == "direct" and cfg.action_offset_source != "default_pos":
            raise ValueError("direct token decoder requires default_pos action offset")

        context = zmq.Context()
        self._context = context
        self._token_sub = context.socket(zmq.SUB)
        self._token_sub.setsockopt(zmq.RCVHWM, 8)
        self._token_sub.connect(cfg.token_connect)
        self._token_sub.subscribe(cfg.token_topic.encode("utf-8"))
        self._observation_sub = context.socket(zmq.SUB)
        self._observation_sub.setsockopt(zmq.RCVHWM, 128)
        self._observation_sub.connect(cfg.observation_connect)
        self._observation_sub.subscribe(b"t2.state")
        self._target_pub = context.socket(zmq.PUB)
        self._target_pub.bind(f"tcp://{cfg.target_bind}:{int(cfg.target_port)}")
        self._control_pub = context.socket(zmq.PUB)
        self._control_pub.bind(f"tcp://{cfg.control_bind}:{int(cfg.control_port)}")

        if cfg.decoder_mode == "direct":
            if not cfg.motion_token_decoder_onnx:
                raise ValueError("direct token mode requires motion_token_decoder_onnx")
            self._direct_session = OnnxRuntimeSession(
                cfg.motion_token_decoder_onnx,
                input_shapes={
                    "motion_token": (1, MOTION_TOKEN_DIM),
                    "robot_state": (1, STATE_STEP_DIM * STATE_HISTORY),
                },
                output_shapes={"output": (1, ACTION_DIM)},
            )
            self._kin_session = None
            self._controller_session = None
        else:
            if not cfg.kin_decoder_onnx or not cfg.controller_onnx:
                raise ValueError("two_stage token mode requires both decoder models")
            self._direct_session = None
            self._kin_session = OnnxRuntimeSession(
                cfg.kin_decoder_onnx,
                input_shapes={"tokens_flat": (1, MOTION_TOKEN_DIM)},
                output_shapes={"output": (1, 680)},
            )
            self._controller_session = OnnxRuntimeSession(
                cfg.controller_onnx,
                input_shapes={
                    "motion_cmd": (1, 680),
                    "robot_state": (1, STATE_STEP_DIM * STATE_HISTORY),
                },
                output_shapes={"output": (1, ACTION_DIM)},
            )

        robot_cfg = controller.robot.cfg
        self._defaults = np.asarray(robot_cfg.default_joint_pos, dtype=np.float32)
        self._scale = np.asarray(controller.robot.action_scale.detach().cpu(), dtype=np.float32)
        if self._defaults.shape != (ACTION_DIM,) or self._scale.shape != (ACTION_DIM,):
            raise ValueError("T2 VLA requires a 31-DoF robot configuration")
        self._history: deque[np.ndarray] = deque(maxlen=STATE_HISTORY)
        self._state_source_ns: dict[int, int] = {}
        self._observation_session_id = ""
        self._retired_observation_sessions: set[str] = set()
        self._state_seq_order: deque[int] = deque(maxlen=4096)
        self._last_state_seq: int | None = None
        self._last_state_received_ns = 0
        self._latest_state_source_ns = -1
        self._chunk: np.ndarray | None = None
        self._hand_left_chunk: np.ndarray | None = None
        self._hand_right_chunk: np.ndarray | None = None
        self._reference_chunk: np.ndarray | None = None
        self._chunk_index = 0
        self._revision = -1
        self._token_ns = 0
        self._chunk_valid_until_ns = 0
        self._last_token_base_ns = 0
        self._paused = False
        self._session_resume_deadline_ns = 0
        self._next_session_resume_ns = 0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._vla_hand_command = getattr(controller.portal, "vla_hand_command", None)
        self._vla_hand_control_enabled = bool(
            getattr(controller.portal, "vla_hand_control_enabled", False)
        )
        hand_types = set(getattr(controller.portal, "hand_types", {}).values()) - {None}
        self._vla_hand_action_prefix = getattr(controller.portal, "vla_hand_action_prefix", "hand")
        if self._vla_hand_control_enabled and len(hand_types) > 1:
            raise ValueError("T2 VLA requires matching left and right end-effector types")
        self._data_telemetry = PolicyTelemetryPublisher(
            os.getenv("BOOSTER_DATA_POLICY_BIND", "tcp://127.0.0.1:5561"),
            model=model_metadata(
                cfg.motion_token_decoder_onnx if cfg.decoder_mode == "direct" else cfg.controller_onnx,
                task="t2_gr00t_token_rt",
                controller_path=cfg.controller_onnx or os.getenv("T2_GR00T_CONTROLLER_ONNX"),
            ),
        )
        self._control_mode = 0
        self._output_seq = 0
        self._pico_policy = None
        self._pico_ready = False
        self._pico_input_kind = "eqds"
        if os.getenv("T2_VLA_PICO_INTERVENTION", "0").lower() in {"1", "true", "yes"}:
            from booster_deploy.data_collection.smpl_policy import CollectionSmplPolicy
            from tasks.gmc_multimodal import make_task

            self._pico_input_kind = "smpl"
            pico_cfg = make_task("smpl").policy
            pico_cfg.device = cfg.device
            pico_cfg.onnx_model_path = cfg.controller_onnx
            self._pico_policy = CollectionSmplPolicy(pico_cfg, controller, telemetry=self._data_telemetry)

    def reset(self) -> None:
        self._history.clear()
        self._state_source_ns.clear()
        self._observation_session_id = ""
        self._retired_observation_sessions = set()
        self._state_seq_order.clear()
        self._last_state_seq = None
        self._last_state_received_ns = 0
        self._latest_state_source_ns = -1
        self._chunk = None
        self._hand_left_chunk = None
        self._hand_right_chunk = None
        self._reference_chunk = None
        self._chunk_index = 0
        self._revision = -1
        self._token_ns = 0
        self._chunk_valid_until_ns = 0
        self._last_token_base_ns = 0
        self._paused = False
        now_ns = time.monotonic_ns()
        self._session_resume_deadline_ns = now_ns + int(SESSION_RESUME_BROADCAST_S * 1e9)
        self._next_session_resume_ns = 0
        self._last_action.fill(0.0)
        self._clear_vla_hand_command()
        self._control_mode = 0
        self._output_seq = 0
        self._pico_ready = False
        self._accept_tokens_after_ns = time.monotonic_ns()

    def close(self) -> None:
        if self._pico_policy is not None:
            self._pico_policy.close()
        self._data_telemetry.close()
        for session in (self._direct_session, self._kin_session, self._controller_session):
            if session is not None:
                session.close()
        for socket in (
            self._token_sub,
            self._observation_sub,
            self._target_pub,
            self._control_pub,
        ):
            socket.close(linger=0)
        self._context.term()

    def _publish_pause_state(self, paused: bool) -> None:
        self._control_pub.send_multipart(
            [
                b"policy_control",
                json.dumps(
                    {
                        "kind": "policy_control",
                        "event": "pause_toggle",
                        "paused": bool(paused),
                    },
                    separators=(",", ":"),
                ).encode("utf-8"),
            ]
        )

    def _publish_session_resume_if_due(self) -> None:
        if self._paused:
            return
        now_ns = time.monotonic_ns()
        if now_ns < self._next_session_resume_ns:
            return
        self._publish_pause_state(False)
        interval_s = (
            SESSION_RESUME_INTERVAL_S
            if now_ns < self._session_resume_deadline_ns
            else SESSION_CONTROL_HEARTBEAT_S
        )
        self._next_session_resume_ns = now_ns + int(interval_s * 1e9)

    def toggle_reference_pause(self) -> bool:
        self.set_control_mode(0 if self._paused else 1)
        return self._paused

    def set_control_mode(self, mode: int, generation: int | None = None) -> None:
        if mode == getattr(self, "_control_mode", 0) and (
            generation is None or generation == getattr(self, "_control_generation", 0)
        ):
            return
        if mode not in {0, 1, 2}:
            raise ValueError("VLA control mode must be 0 (VLA), 1 (pause), or 2 (PICO)")
        self._control_mode = mode
        if generation is not None:
            self._control_generation = generation
        self._paused = mode != 0
        self._chunk = None
        self._hand_left_chunk = None
        self._hand_right_chunk = None
        self._reference_chunk = None
        self._chunk_index = 0
        self._revision = -1
        self._token_ns = 0
        self._chunk_valid_until_ns = 0
        self._last_token_base_ns = 0
        self._pico_ready = False
        self._history.clear()
        self._last_action.fill(0.0)
        self._accept_tokens_after_ns = time.monotonic_ns()
        self._discard_queued_tokens()
        self._session_resume_deadline_ns = 0
        self._publish_pause_state(self._paused)
        self._next_pause_broadcast_ns = time.monotonic_ns() + int(SESSION_RESUME_INTERVAL_S * 1e9)
        if mode == 0:
            self._session_resume_deadline_ns = time.monotonic_ns() + int(SESSION_RESUME_BROADCAST_S * 1e9)
            self._next_session_resume_ns = time.monotonic_ns() + int(SESSION_RESUME_INTERVAL_S * 1e9)
        self._clear_vla_hand_command()
        print(f"GR00T control: {('vla', 'paused', 'pico')[mode]}", flush=True)

    def _clear_vla_hand_command(self) -> None:
        if self._vla_hand_command is None or not self._vla_hand_control_enabled:
            return
        command = np.zeros((1,), dtype=self._vla_hand_command.dtype)
        command[0]["updated_ns"] = time.monotonic_ns()
        self._vla_hand_command.write(command)

    def _set_vla_hand_command(self, left: np.ndarray, right: np.ndarray, sample_idx: int) -> None:
        if self._vla_hand_command is None or not self._vla_hand_control_enabled:
            return
        command = np.zeros((1,), dtype=self._vla_hand_command.dtype)
        command[0]["left"] = left
        command[0]["right"] = right
        command[0]["valid"] = True
        command[0]["sample_idx"] = int(sample_idx)
        command[0]["updated_ns"] = time.monotonic_ns()
        if "control_generation" in command.dtype.names:
            command[0]["control_generation"] = getattr(self, "_control_generation", 0)
        self._vla_hand_command.write(command)

    def _drain_observations(self) -> None:
        while True:
            try:
                parts = self._observation_sub.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                _, payload = topic_payload(parts)
                value = decode_observation(payload)
                if value.get("kind") != "state":
                    continue
                seq = int(value["seq"])
                session_id = value.get("observation_session_id", "")
                if seq < 0 or not isinstance(session_id, str) or len(session_id) > 128:
                    continue
                if session_id and session_id in self._retired_observation_sessions:
                    continue
                received_ns = int(value.get("received_monotonic_ns", 0))
                if received_ns <= 0:
                    received_ns = time.monotonic_ns()
                if (
                    self._last_state_seq is not None
                    and received_ns <= self._last_state_received_ns
                ):
                    continue
                session_changed = bool(
                    session_id and session_id != self._observation_session_id
                )
                legacy_restart = bool(
                    not session_id
                    and self._last_state_seq is not None
                    and seq <= self._last_state_seq
                )
                if session_changed or legacy_restart:
                    if self._last_state_seq is not None:
                        self._discard_queued_tokens()
                    if self._observation_session_id:
                        self._retired_observation_sessions.add(self._observation_session_id)
                    self._state_source_ns.clear()
                    self._state_seq_order.clear()
                    self._history.clear()
                    self._chunk = None
                    self._hand_left_chunk = None
                    self._hand_right_chunk = None
                    self._reference_chunk = None
                    self._chunk_index = 0
                    self._token_ns = 0
                    self._chunk_valid_until_ns = 0
                    self._last_token_base_ns = 0
                    self._last_action.fill(0.0)
                    self._observation_session_id = session_id
                elif self._last_state_seq is not None and seq <= self._last_state_seq:
                    continue
                if seq not in self._state_source_ns:
                    if len(self._state_seq_order) == self._state_seq_order.maxlen:
                        self._state_source_ns.pop(self._state_seq_order.popleft(), None)
                    self._state_seq_order.append(seq)
                self._state_source_ns[seq] = received_ns
                self._latest_state_source_ns = received_ns
                self._last_state_seq = seq
                self._last_state_received_ns = received_ns
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue

    def _drain_tokens(self) -> None:
        while True:
            try:
                parts = self._token_sub.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                _, payload = topic_payload(parts)
                value = decode_token(payload)
                if getattr(self, "_control_mode", 0) != 0:
                    continue
                prefix = "gripper" if "gripper_left" in value else "hand"
                if self._vla_hand_control_enabled and prefix != self._vla_hand_action_prefix:
                    continue
                token_session = value.get("observation_session_id", "")
                if token_session and token_session != self._observation_session_id:
                    continue
                base_state_seq = value["base_state_seq"]
                if base_state_seq not in self._state_source_ns:
                    continue
                base_state_monotonic_ns = int(value.get("base_state_monotonic_ns", 0))
                if (
                    base_state_monotonic_ns
                    and base_state_monotonic_ns != self._state_source_ns[base_state_seq]
                ):
                    continue
                if self._state_source_ns[base_state_seq] < getattr(self, "_accept_tokens_after_ns", 0):
                    continue
                base_ns = self._state_source_ns[base_state_seq]
                if base_ns < self._last_token_base_ns:
                    continue
                age_frames = resolve_token_frame_index(
                    base_ns, max(self._latest_state_source_ns, time.monotonic_ns())
                )
                if age_frames is None:
                    continue
                self._chunk = value["motion_token"]
                self._hand_left_chunk = value[f"{prefix}_left"]
                self._hand_right_chunk = value[f"{prefix}_right"]
                reference = value.get("reference_joint_pos_control")
                self._reference_chunk = reference
                self._chunk_index = age_frames
                self._revision = value["revision"]
                self._token_ns = time.monotonic_ns()
                self._last_token_base_ns = base_ns
                self._chunk_valid_until_ns = base_ns + TOKEN_HORIZON * 20_000_000
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                continue

    def _robot_state(self) -> tuple[np.ndarray, np.ndarray]:
        robot = self.controller.robot
        pos = robot.data.joint_pos.detach().cpu().numpy().astype(np.float32)
        vel = robot.data.joint_vel.detach().cpu().numpy().astype(np.float32)
        gyro = robot.data.root_ang_vel_b.detach().cpu().numpy().astype(np.float32)
        gravity = _projected_gravity(robot.data.root_quat_w.detach().cpu().numpy())
        row = np.concatenate(
            (
                gravity,
                gyro,
                pos[CONTROL_TO_POLICY] - self._defaults[CONTROL_TO_POLICY],
                vel[CONTROL_TO_POLICY],
                self._last_action,
            )
        ).astype(np.float32)
        return pos, row

    def _build_state_history(self, row: np.ndarray) -> np.ndarray:
        if not self._history:
            self._history.extend(row.copy() for _ in range(STATE_HISTORY))
        else:
            self._history.append(row.copy())
        rows = np.stack(self._history, axis=0)
        return np.concatenate(
            [
                rows[:, 0:3].reshape(-1),
                rows[:, 3:6].reshape(-1),
                rows[:, 6:37].reshape(-1),
                rows[:, 37:68].reshape(-1),
                rows[:, 68:99].reshape(-1),
            ]
        )[None].astype(np.float32)

    def inference(self) -> torch.Tensor:
        portal = getattr(getattr(self, "controller", None), "portal", None)
        read_control = getattr(portal, "_read_vla_control_request", None)
        if callable(read_control):
            self.set_control_mode(*read_control())
        if self._paused and time.monotonic_ns() >= getattr(self, "_next_pause_broadcast_ns", 0):
            self._publish_pause_state(True)
            self._next_pause_broadcast_ns = time.monotonic_ns() + int(SESSION_RESUME_INTERVAL_S * 1e9)
        self._publish_session_resume_if_due()
        self._drain_observations()
        self._drain_tokens()
        pos, row = self._robot_state()
        state = self._build_state_history(row)
        mode = getattr(self, "_control_mode", 0)
        if mode == 2:
            return self._infer_pico(pos, state)
        if getattr(self, "_pico_input_kind", "eqds") == "smpl":
            self._pico_policy.poll_intervention_input()
        stale = self._chunk is None or (
            time.monotonic_ns() - self._token_ns > int(float(self.cfg.token_timeout_s) * 1e9)
        ) or (
            self._chunk_valid_until_ns > 0
            and time.monotonic_ns() >= self._chunk_valid_until_ns
        )
        if self._paused or stale:
            self._clear_vla_hand_command()
            self._publish_hold_telemetry(pos, state, paused=self._paused)
            return torch.from_numpy(pos)

        frame_index = min(self._chunk_index, TOKEN_HORIZON - 1)
        token_frame = self._chunk[frame_index]
        motion_cmd = np.zeros((1, 680), dtype=np.float32)
        if self.cfg.decoder_mode == "direct":
            output = self._direct_session.run(
                {"motion_token": token_frame[None], "robot_state": state}
            )
            action = output["output"].reshape(ACTION_DIM)
        else:
            motion_cmd = self._kin_session.run({"tokens_flat": token_frame[None]})["output"]
            action = self._controller_session.run(
                {"motion_cmd": motion_cmd, "robot_state": state}
            )["output"].reshape(ACTION_DIM)

        action = np.clip(np.asarray(action, dtype=np.float32), -10.0, 10.0)
        if self.cfg.decoder_output_semantics == "absolute_target":
            target = action[POLICY_TO_CONTROL]
        elif self.cfg.action_offset_source == "default_pos":
            target = normalized_action_target(
                action, offset_control=self._defaults, scale_control=self._scale
            )
        elif self._reference_chunk is not None:
            target = normalized_action_target(
                action,
                offset_control=self._reference_chunk[frame_index],
                scale_control=self._scale,
            )
        else:
            target = normalized_action_target(
                action,
                offset_control=motion_cmd[0, :ACTION_DIM][POLICY_TO_CONTROL],
                scale_control=self._scale,
            )

        self._last_action = action.copy()
        self._set_vla_hand_command(
            self._hand_left_chunk[frame_index],
            self._hand_right_chunk[frame_index],
            sample_idx=frame_index,
        )
        self._publish_target(target, frame_index=frame_index)
        telemetry = getattr(self, "_data_telemetry", None)
        if telemetry is not None:
            telemetry.publish(
                source="t2_gr00t_token_rt", control_source=2,
                control_generation=getattr(self, "_control_generation", 0),
                motion_cmd=motion_cmd, robot_state=state, normalized_action=action,
                dof_target_control=target, action_control=self._clamped_target(target),
                motion_token=token_frame,
            )
        self._chunk_index = min(frame_index + 1, TOKEN_HORIZON - 1)
        return torch.from_numpy(target.astype(np.float32))

    def _clamped_target(self, target: np.ndarray) -> np.ndarray:
        robot = self.controller.robot
        return np.clip(target, robot.joint_pos_limit_low.detach().cpu().numpy(),
                       robot.joint_pos_limit_high.detach().cpu().numpy())

    def _publish_target(self, target: np.ndarray, *, frame_index: int = 0) -> None:
        self._output_seq = getattr(self, "_output_seq", 0) + 1
        self._target_pub.send_multipart(
            [
                b"t2.decoded_target",
                encode_target(
                    revision=max(self._revision, 0),
                    index=frame_index,
                    action=target,
                    created_ns=time.time_ns(),
                    control_generation=getattr(self, "_control_generation", 0),
                    sequence=self._output_seq,
                    control_source=1 if getattr(self, "_control_mode", 0) == 2 else 2,
                ),
            ]
        )

    def _discard_queued_tokens(self) -> None:
        subscriber = getattr(self, "_token_sub", None)
        if subscriber is None:
            return
        while True:
            try:
                subscriber.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break

    def _publish_hold_telemetry(self, pos: np.ndarray, state: np.ndarray, *, paused: bool) -> None:
        telemetry = getattr(self, "_data_telemetry", None)
        if telemetry is not None:
            telemetry.publish(
                source="t2_gr00t_hold", control_source=0 if paused else 2,
                action_valid=False,
                control_generation=getattr(self, "_control_generation", 0),
                motion_cmd=np.zeros(680), robot_state=state,
                normalized_action=np.zeros(ACTION_DIM), dof_target_control=pos,
                action_control=self._clamped_target(pos), motion_token=np.zeros(MOTION_TOKEN_DIM),
            )

    def _infer_pico(self, pos: np.ndarray, state: np.ndarray) -> torch.Tensor:
        policy = getattr(self, "_pico_policy", None)
        if policy is not None:
            smpl = getattr(self, "_pico_input_kind", "eqds") == "smpl"
            if smpl:
                fresh = policy.poll_intervention_input()
            else:
                receiver = policy._reference_receiver
                fresh = time.monotonic_ns() - receiver.last_receive_monotonic_ns < 500_000_000
            if not fresh:
                self._pico_ready = False
            if fresh and not self._pico_ready:
                if smpl or policy._reference_consumer.initial_window_available(receiver):
                    policy.reset()
                    self._pico_ready = policy.poll_intervention_input() if smpl else True
            if fresh and self._pico_ready:
                target = policy.inference()
                values = target.detach().cpu().numpy().astype(np.float32)
                self._publish_target(values)
                policy.publish_control_action(
                    self._clamped_target(values),
                    control_generation=getattr(self, "_control_generation", 0),
                )
                return target
        self._clear_vla_hand_command()
        self._publish_hold_telemetry(pos, state, paused=True)
        self._publish_target(pos)
        return torch.from_numpy(pos)


@configclass
class T2Gr00tTokenControllerCfg(ControllerCfg):
    robot = T2_32DOF_CFG
    policy: T2Gr00tTokenPolicyCfg = T2Gr00tTokenPolicyCfg()
    booster = BoosterRobotControllerCfg()
    mujoco = MujocoControllerCfg()
    policy_dt: float = 0.02

    def __post_init__(self) -> None:
        super().__post_init__()
        self.policy.constructor = T2Gr00tTokenPolicy


register_task("t2_gr00t_token_rt", T2Gr00tTokenControllerCfg())
