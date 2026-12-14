"""VLA recording and PICO ownership layered on the upstream robot portal."""

import multiprocessing as mp
import os
import threading
import time

import numpy as np
import zmq

from booster_deploy.controllers.collection_robot_controller import BoosterControlState
from booster_deploy.data_collection.portal import CollectionRobotPortal
from booster_deploy.types.pico_types import PicoButtonBits
from booster_deploy.utils.remote_control_service import ControlEventType

from .protocol import END_EFFECTOR_ACTIONS, decode_target, topic_payload
from .recording import VlaEventPublisher


class _VlaRemoteControl:
    def __init__(self, service, portal):
        self.service = service
        self.portal = portal
        self._cycle_latched = False

    def __getattr__(self, name):
        return getattr(self.service, name)

    def consume_control_event(self):
        event = self.service.consume_control_event()
        mask = PicoButtonBits.LEFT_AXIS_CLICK | PicoButtonBits.RIGHT_AXIS_CLICK
        with self.service._lock:
            pressed = self.service._pico_last_buttons & mask == mask
        rising = pressed and not self._cycle_latched
        self._cycle_latched = pressed
        if event is not None:
            return event
        if rising and self.service.pico_control_fresh():
            return "cycle_vla_control"
        return None

    def consume_retarget_reset_request(self):
        requested = self.service.consume_retarget_reset_request()
        if requested and self.portal.control_state == BoosterControlState.TRACKING_PAUSED:
            try:
                self.service.publish_retarget_reset()
                self.portal._record_vla_event("retarget_reset", control_source=0, phase="paused")
            except Exception as error:
                self.portal.logger.warning("PICO reset failed: %s", error)
            return False
        return requested


class VlaRobotPortal(CollectionRobotPortal):
    def __init__(self, cfg, use_sim_time=False):
        self._vla_control_request = mp.Array("q", [0, 0])
        self._vla_resume_mode = 0
        self._vla_handoff_pending = False
        self._vla_session_active = False
        self._vla_event_publisher = None
        super().__init__(cfg, use_sim_time=use_sim_time)
        self.remoteControlService = _VlaRemoteControl(self.remoteControlService, self)
        endpoint = os.getenv("T2_VLA_RECORD_EVENT_ENDPOINT", "").strip()
        if endpoint:
            self._vla_event_publisher = VlaEventPublisher(endpoint)

    def _init_vla_hand_buffer(self):
        self.vla_hand_action_prefix = "gripper" if "eg2" in self.hand_types.values() else "hand"
        super()._init_vla_hand_buffer(
            END_EFFECTOR_ACTIONS[self.vla_hand_action_prefix], include_generation=True
        )

    def _limit_vla_hand_positions(self, positions):
        if self.vla_hand_action_prefix == "gripper":
            positions = np.asarray(positions, dtype=np.float64)
            if positions.shape != (1,) or not np.isfinite(positions).all():
                raise ValueError("VLA gripper commands must contain one finite value per side")
            return np.clip(positions, 0, 1000)
        return super()._limit_vla_hand_positions(positions)

    def _vla_hand_command_is_current(self, command):
        return (
            super()._vla_hand_command_is_current(command)
            and (0, command["control_generation"]) == self._read_vla_control_request()
        )

    def _read_vla_control_request(self):
        with self._vla_control_request.get_lock():
            return tuple(self._vla_control_request[:])

    def _record_vla_event(self, event, **fields):
        publisher = self._vla_event_publisher
        if publisher is not None:
            _, generation = self._read_vla_control_request()
            if not publisher.publish(event, control_generation=generation, **fields):
                self.logger.warning("VLA recording event delivery failed: %s", event)

    def _reset_vla_targets(self, mode):
        with self._vla_target_lock:
            with self._vla_control_request.get_lock():
                self._vla_control_request[0] = mode
                self._vla_control_request[1] += 1
            self._vla_target = None
            self._vla_target_ready.clear()
            self._vla_last_written_key = (-1, -1)

    def _set_vla_control_mode(self, mode):
        if mode not in {0, 1, 2}:
            raise ValueError("VLA control mode must be 0 (VLA), 1 (pause), or 2 (PICO)")
        self._set_hold_from_current_state()
        self._set_output_mode("hold")
        self.clear_vla_hand_command()
        self._reset_vla_targets(mode)
        self._vla_handoff_pending = mode != 1
        self.control_state = BoosterControlState.TRACKING_PAUSED
        self._record_vla_event(
            "control", control_source={0: 2, 1: 0, 2: 1}[mode], phase=("vla", "paused", "pico")[mode]
        )

    def _handle_control_event(self, event):
        active = self.control_state in {BoosterControlState.TRACKING, BoosterControlState.TRACKING_PAUSED}
        mode, _ = self._read_vla_control_request()
        if event == "cycle_vla_control":
            if active:
                self._set_vla_control_mode((mode + 1) % 3)
            return
        if event == ControlEventType.TOGGLE_TRACKING_PAUSE and active:
            if mode == 1:
                self._set_vla_control_mode(self._vla_resume_mode)
            else:
                self._vla_resume_mode = mode
                self._set_vla_control_mode(1)
            return
        return super()._handle_control_event(event)

    def _start_policy_session(self):
        if self.inference_process is not None:
            self._stop_inference_process()
        self._reset_vla_targets(0)
        self._vla_handoff_pending = False
        self._record_vla_event("prepare")
        return super()._start_policy_session()

    def _service_tracking_transition(self):
        super()._service_tracking_transition()
        if self.control_state == BoosterControlState.TRACKING and not self._vla_session_active:
            self._vla_session_active = True
            self._record_vla_event("start", control_source=2, phase="vla")

    def _stop_inference_process(self):
        if self._vla_session_active:
            self._record_vla_event("stop")
            self._vla_session_active = False
        self._vla_handoff_pending = False
        self._reset_vla_targets(0)
        return super()._stop_inference_process()

    def _publish_vla_target(self):
        if self._vla_handoff_pending and self._vla_target_ready.is_set():
            if self.control_state == BoosterControlState.TRACKING_PAUSED and not getattr(self, "_walking_transition", None):
                self._vla_handoff_pending = False
                self.control_state = BoosterControlState.TRACKING
                self._set_output_mode("policy")
        return super()._publish_vla_target()

    def _publish_vla_hand_commands(self):
        mode, _ = self._read_vla_control_request()
        if mode == 2:
            return super()._publish_hand_trigger_commands()
        if mode == 1:
            return super()._publish_paused_hand_commands()
        return super()._publish_vla_hand_commands()

    def _accept_vla_target(self, value):
        key = (int(value.get("sequence", value["revision"])), int(value["index"]))
        with self._vla_target_lock:
            mode, generation = self._read_vla_control_request()
            source = 1 if mode == 2 else 2
            if mode == 1 or value.get("control_generation", generation) != generation:
                return False
            if value.get("control_source", source) != source:
                return False
            if self._vla_target is not None and key <= self._vla_target[:2]:
                return False
            self._vla_target = (*key, np.asarray(value["action"], dtype=np.float64).copy(), time.monotonic_ns())
            self._vla_target_ready.set()
            return True

    def _start_vla_target_subscriber(self):
        if self._vla_target_thread is not None:
            return
        self._vla_target_stop_event.clear()
        endpoint = str(getattr(self.cfg.policy, "target_connect", f"tcp://127.0.0.1:{self.cfg.policy.target_port}"))

        def receive_targets():
            context = zmq.Context()
            subscriber = context.socket(zmq.SUB)
            subscriber.setsockopt(zmq.RCVHWM, 128)
            subscriber.setsockopt(zmq.LINGER, 0)
            subscriber.connect(endpoint)
            subscriber.subscribe(b"t2.decoded_target")
            try:
                while not self._vla_target_stop_event.is_set():
                    if not subscriber.poll(100):
                        continue
                    try:
                        topic, payload = topic_payload(subscriber.recv_multipart())
                        if topic == "t2.decoded_target":
                            self._accept_vla_target(decode_target(payload))
                    except (KeyError, TypeError, ValueError):
                        self.logger.warning("Discarding invalid VLA decoded target")
            except zmq.ZMQError as error:
                if not self._vla_target_stop_event.is_set():
                    self.logger.error("VLA target subscriber failed: %s", error)
            finally:
                subscriber.close(linger=0)
                context.term()

        self._vla_target_thread = threading.Thread(target=receive_targets, name="vla-target-subscriber", daemon=True)
        self._vla_target_thread.start()

    def _cleanup_resources(self, *, force=False):
        result = super()._cleanup_resources(force=force)
        if result and self._vla_event_publisher is not None:
            self._vla_event_publisher.close()
            self._vla_event_publisher = None
        return result
