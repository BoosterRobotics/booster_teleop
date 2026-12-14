"""Collection telemetry around the upstream retarget policy."""

import os

import numpy as np

from tasks.gmc.gmc_rt import GmcRtPolicy
from tasks.gmc_multimodal.robot import Wrist12DRobotRtPolicy
from booster_deploy.inference.multimodal import MultimodalRouteSession

from .model_selection import model_metadata
from .policy import PolicyTelemetryPublisher, TokenOutputSession, model_with_motion_token


class CollectionRetargetPolicy(Wrist12DRobotRtPolicy):
    def __init__(self, cfg, controller, *, telemetry=None):
        super().__init__(cfg, controller)
        self._collection_model = model_metadata(cfg.onnx_model_path, task="t2_gmc_multimodal_rt", input_path="retarget")
        self._pending_telemetry = None
        self._owns_data_telemetry = telemetry is None
        self._data_telemetry = telemetry if telemetry is not None else PolicyTelemetryPublisher(
            os.getenv("BOOSTER_DATA_POLICY_BIND", "tcp://127.0.0.1:5561")
        )

    @staticmethod
    def _make_onnx_session(path):
        session = TokenOutputSession(GmcRtPolicy._make_onnx_session(model_with_motion_token(path)))
        return MultimodalRouteSession(session, "robot")

    def inference(self):
        target = super().inference()
        self._pending_telemetry = {
            "model": self._collection_model,
            "motion_cmd": np.asarray(self._session.session.inputs["robot_input"], dtype=np.float32).copy(),
            "robot_state": np.asarray(self._session.session.inputs[self._robot_state_input_name], dtype=np.float32).copy(),
            "normalized_action": self.last_action.detach().cpu().numpy().copy(),
            "dof_target_control": target.detach().cpu().numpy().copy(),
            "motion_token": self._session.session.motion_token.copy(),
            "consumed_reference": self._current_window[0] if self._current_window else None,
            "inference_latency_ns": self._session.session.elapsed_ns,
        }
        return target

    def publish_control_action(self, action_control, **fields):
        pending = self._pending_telemetry
        self._pending_telemetry = None
        if pending is not None:
            self._data_telemetry.publish(action_control=action_control, **pending, **fields)

    def close(self):
        try:
            super().close()
        finally:
            if self._owns_data_telemetry:
                self._data_telemetry.close()
