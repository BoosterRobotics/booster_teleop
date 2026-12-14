"""Collection telemetry around the upstream SMPL policy."""

import os
import time

import numpy as np

from booster_deploy.inputs.pico_smpl.runtime import PicoSmplInputRuntime
from booster_deploy.inputs.pico_smpl.transport import PicoRawBodySubscriber
from tasks.gmc_multimodal.policy import Wrist12DPolicy
from tasks.gmc_multimodal.smpl_policy import ort
from booster_deploy.inference.multimodal import MultimodalRouteSession

from .policy import PolicyTelemetryPublisher, TokenOutputSession, model_with_motion_token
from .model_selection import model_metadata


class CollectionSmplPolicy(Wrist12DPolicy):
    def __init__(self, cfg, controller, *, telemetry=None):
        super().__init__(cfg, controller)
        self._collection_model = model_metadata(self._resolve(cfg.onnx_model_path), task="t2_gmc_multimodal_rt")
        self._owns_data_telemetry = telemetry is None
        self._data_telemetry = telemetry if telemetry is not None else PolicyTelemetryPublisher(
            os.getenv("BOOSTER_DATA_POLICY_BIND", "tcp://127.0.0.1:5561")
        )
        self._pending_telemetry = None
        self._entry = None

    @staticmethod
    def _make_onnx_session(path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            model_with_motion_token(path) or path, options, providers=["CPUExecutionProvider"]
        )
        return MultimodalRouteSession(TokenOutputSession(session), "smpl")

    def reset(self):
        self._pending_telemetry = None
        return super().reset()

    def inference(self):
        started = time.perf_counter_ns()
        previous_inferences = self._inferences
        target = super().inference()
        self._pending_telemetry = None
        if self._inferences != previous_inferences:
            self._pending_telemetry = {
                "model": self._collection_model,
                "smpl_input": np.asarray(self.session.session.inputs["smpl_input"], dtype=np.float32).reshape(-1).copy(),
                "robot_state": np.asarray(self.session.session.inputs[self._state_name], dtype=np.float32).reshape(-1).copy(),
                "normalized_action": self._last_action.detach().cpu().numpy().copy(),
                "dof_target_control": target.detach().cpu().numpy().copy(),
                "motion_token": self.session.session.motion_token.copy(),
                "inference_latency_ns": time.perf_counter_ns() - started,
            }
        return target

    def publish_control_action(self, action_control, **fields):
        pending = self._pending_telemetry
        self._pending_telemetry = None
        if pending is not None:
            self._data_telemetry.publish(
                source="t2_gmc_multimodal_rt", action_control=action_control, **pending, **fields
            )

    def poll_intervention_input(self):
        if self._runtime is None:
            self._runtime = PicoSmplInputRuntime(
                self.feature_builder, max_gap_ns=int(self.cfg.stale_timeout_s * 1e9)
            )
        if self._subscriber is None:
            self._subscriber = PicoRawBodySubscriber(self.cfg.pico_zmq_endpoint, self.cfg.pico_zmq_topic)
            self._subscriber.start()
        self._read_latest_raw()
        received_ns = self._runtime.last_recv_ns
        return received_ns is not None and 0 <= time.monotonic_ns() - received_ns < int(self.cfg.stale_timeout_s * 1e9)

    def close(self):
        try:
            super().close()
        finally:
            if self._owns_data_telemetry:
                self._data_telemetry.close()
