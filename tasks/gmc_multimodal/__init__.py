"""BoosterTeleop multimodal SMPL900/Robot680 deployment routes."""
import os
from functools import partial

from booster_deploy.controllers.controller_cfg import ControllerCfg, MujocoControllerCfg
from booster_deploy.robots.booster import T2_32DOF_CFG
from booster_deploy.utils.actuator_profiles import apply_t2_actuator_profile
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from tasks.gmc import T2GmcRtControllerCfg
from .smpl_policy import PicoSmplPolicyCfg
from .policy import Wrist12DPolicy
from .robot import Wrist12DRobotRtPolicy

from .runtime import CLIP_ACTIONS, MODEL_PATH, configure_robot


@configclass
class T2GmcMultimodalSmplControllerCfg(ControllerCfg):
    robot = T2_32DOF_CFG
    enable_velocity_commands = False
    mujoco = MujocoControllerCfg(init_pos=[0., 0., 1.], visualize_reference_ghost=False,
                                 disable_self_collision=False, decimation=10)
    policy: PicoSmplPolicyCfg = PicoSmplPolicyCfg(num_joints=31, num_actions=31)
    actuator_profile: str = 'joint_config_release_1010'

    def __post_init__(self):
        super().__post_init__()
        apply_t2_actuator_profile(self.robot, self.actuator_profile)


def make_task(input_path='smpl', realtime=True):
    """Build the realtime task; select_input_path rebuilds the entire native route."""
    if not realtime:
        raise ValueError('t2_gmc_multimodal_rt requires realtime input; use the offline raw publisher for recordings')
    if input_path not in {'smpl', 'retarget'}:
        raise ValueError('multimodal input_path must be smpl or retarget')
    if input_path == 'smpl':
        cfg = T2GmcMultimodalSmplControllerCfg()
        cfg.policy.constructor = Wrist12DPolicy
        cfg.policy.pico_input_mode = 'zmq_raw'
        cfg.policy.pico_zmq_endpoint = os.getenv('BOOSTER_PICO_RAW_ENDPOINT', 'tcp://127.0.0.1:5581')
        cfg.policy.pico_zmq_topic = os.getenv('BOOSTER_PICO_RAW_TOPIC', 'pico_rt.raw')
    else:
        cfg = T2GmcRtControllerCfg()
        cfg.policy.constructor = Wrist12DRobotRtPolicy
    cfg.policy.input_path = input_path
    cfg.policy.supported_input_paths = ('smpl', 'retarget')
    cfg.select_input_path = partial(make_task)
    cfg.policy.onnx_model_path = MODEL_PATH
    configure_robot(cfg.robot)
    cfg.policy.action_offset_source = 'default'
    cfg.policy.clip_actions = CLIP_ACTIONS
    if os.getenv('BOOSTER_MUJOCO_STATE_LOG'):
        cfg.mujoco.log_states = os.environ['BOOSTER_MUJOCO_STATE_LOG']
    return cfg


register_task('t2_gmc_multimodal_rt', make_task())
