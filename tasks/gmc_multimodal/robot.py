"""Robot-reference branch of BoosterTeleop-multimodal-261120."""
import numpy as np
import time
import torch
from tasks.gmc.gmc_rt import GmcRtPolicy
from .runtime import CLIP_ACTIONS, validate_robot_contract
from booster_deploy.inference.multimodal import MultimodalRouteSession


class RobotRoute:
    @staticmethod
    def _make_onnx_session(path):
        return MultimodalRouteSession(GmcRtPolicy._make_onnx_session(path), 'robot')

    def __init__(self, cfg, controller):
        validate_robot_contract(controller.robot)
        if cfg.clip_actions != CLIP_ACTIONS:
            raise ValueError('Multimodal action clipping differs from runtime')
        super().__init__(cfg, controller)
        inputs = {node.name: node for node in self._session.get_inputs()}
        outputs = self._session.get_outputs()
        if set(inputs) != {'motion_cmd', 'robot_state'} or len(outputs) != 1 or outputs[0].name != 'actions':
            raise ValueError('Wrist12D robot ONNX tensor names differ')
        for node, width in [(inputs['motion_cmd'], 680), (inputs['robot_state'], 990), (outputs[0], 31)]:
            if node.type != 'tensor(float)' or len(node.shape) != 2 or node.shape[1] != width or (isinstance(node.shape[0], int) and node.shape[0] != 1):
                raise ValueError(f'Invalid Wrist12D robot tensor {node.name}')


class Wrist12DRobotRtPolicy(RobotRoute, GmcRtPolicy):
    """Use the current reference lifecycle, but the native default-pose action target."""

    def inference(self):
        motion_cmd, robot_state = self.compute_inputs()
        feeds = {
            self._motion_input_name: motion_cmd.detach().cpu().numpy().astype(np.float32, copy=False),
            self._robot_state_input_name: robot_state.detach().cpu().numpy().astype(np.float32, copy=False),
        }
        feeds = self._session.prepare_feeds(feeds)
        from booster_deploy.telemetry.encoder import Encoder
        if not hasattr(self, '_encoder_telemetry'):
            self._encoder_telemetry = Encoder()
        window = self._current_window or []
        sources = tuple(dict.fromkeys(s for frame in window for s in frame.source_ids))
        tick = self._encoder_telemetry.begin(self.controller, feeds, sources,
            window=[{'sample_idx': f.sample_idx, 'identity': f.identity} for f in window],
            source_channel='retarget_input',
            layout={'robot_input': 'future10_joint_pos_joint_vel620_anchor6d60',
                    'smpl_input': 'unused_zero_reference', 'mode': 'scalar_int64_robot_0',
                    'robot_state': '10_frames_term_major_gravity3_ang_vel3_joint_pos31_joint_vel31_previous_action31',
                    'joint_order': 'policy_sim'})
        started = time.monotonic_ns()
        output = self._session.run(self._output_names, feeds)[0]
        elapsed = time.monotonic_ns() - started
        raw = np.asarray(output, dtype=np.float32)
        if raw.shape != (1, 31) or not np.isfinite(raw).all():
            raise ValueError('Wrist12D robot output must be finite [1,31]')
        self._inference_diagnostics.record_success(
            int(window[0].sample_idx) if window else None,
            track_continuity=self._standing_window is None and not self._reference_paused)
        action = torch.as_tensor(raw[0], dtype=torch.float32, device=self.cfg.device)
        if self.cfg.clip_actions is not None:
            action = action.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)
        if window and hasattr(self.controller, 'set_reference_qpos'):
            frame = window[0]
            self.controller.set_reference_qpos(torch.cat([
                torch.as_tensor(value, dtype=torch.float32, device=self.cfg.device)
                for value in (frame.root_pos, frame.root_quat, frame.joint_pos)]))
        self.current_frame += 1
        self.last_action = action
        target = self.default_joint_pos + action[self._sim2real_joint_indexes] * self.action_scale
        self._encoder_telemetry.result(tick, output, action, target)
        self._record_diag(elapsed, self._current_window, target=target)
        return target
