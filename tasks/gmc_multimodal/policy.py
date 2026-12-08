"""SMPL-only Wrist12D branch; native PICO lifecycle and term-major state."""
from dataclasses import replace
import numpy as np
from .smpl_policy import PicoSmplPolicy
from .wrist import reference_quaternion, reference_rotation
from booster_deploy.smpl import pack_smpl_future
from .runtime import CLIP_ACTIONS, SKELETON_SHA256, validate_robot_contract
from booster_deploy.inference.multimodal import MultimodalRouteSession


class Wrist12DPolicy(PicoSmplPolicy):
    @staticmethod
    def _make_onnx_session(path):
        return MultimodalRouteSession(PicoSmplPolicy._make_onnx_session(path), 'smpl')

    def _model_feeds(self, smpl, state):
        return self.session.prepare_feeds(super()._model_feeds(smpl, state))

    def _load_model(self):
        path = self._resolve(self.cfg.onnx_model_path)
        validate_robot_contract(self.robot)
        if self.feature_builder.canonicalizer.skeleton_sha256 != SKELETON_SHA256:
            raise ValueError('Multimodal skeleton differs from runtime')
        if self.cfg.clip_actions != CLIP_ACTIONS:
            raise ValueError('Multimodal action clipping differs from runtime')
        self.session = self._make_onnx_session(path)
        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = self.session.get_outputs()
        if set(inputs) != {'motion_cmd', 'robot_state'} or len(outputs) != 1 or outputs[0].name != 'actions':
            raise ValueError('Wrist12D ONNX tensor names differ')
        for node, width in [(inputs['motion_cmd'], 900), (inputs['robot_state'], 990), (outputs[0], 31)]:
            if node.type != 'tensor(float)' or len(node.shape) != 2 or node.shape[1] != width or (isinstance(node.shape[0], int) and node.shape[0] != 1):
                raise ValueError(f'Invalid Wrist12D tensor {node.name}')
        self._smpl_name, self._state_name, self._output_name = 'motion_cmd', 'robot_state', 'actions'

    def _reference_quat_w(self, frame):
        return reference_quaternion(frame, 'spine3')

    def _pack(self, frames):
        # Keep lifecycle/seed frames pelvis-based; transform once at the boundary.
        transformed = [replace(frame,
            joints_local=(frame.joints_local - frame.joints_local[9]) @ reference_rotation(frame, 'spine3'),
            root_quat_w=reference_quaternion(frame, 'spine3')) for frame in frames]
        return pack_smpl_future(transformed, np.array([1., 0., 0., 0.])).reshape(1, 900)

    def _model_route(self):
        return 'raw->SMPL900(spine3, parent-local wrist6D)+state990->actions31'
