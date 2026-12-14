"""Right-stick head control for live T2 teleoperation data collection."""

from dataclasses import replace
import multiprocessing as mp
import time

import numpy as np
import torch

from booster_deploy.controllers.booster_robot_controller import BoosterControlState, BoosterRobotPortal
from booster_deploy.controllers.collection_hand_control import hand_command_topic
from booster_deploy.data_collection.contract import EG2_COLLECTION_RATE_HZ


HEAD_JOINTS = ("aa_head_yaw_joint", "head_pitch_joint")
HEAD_SPEED_RAD_S = np.deg2rad([60.0, 35.0])


class CollectionTeleopPortal(BoosterRobotPortal):
    def __init__(self, cfg, use_sim_time=False):
        self._head_indices = [cfg.robot.joint_names.index(name) for name in HEAD_JOINTS]
        self._head_min = np.asarray(cfg.robot.joint_pos_limit_low)[self._head_indices]
        self._head_max = np.asarray(cfg.robot.joint_pos_limit_high)[self._head_indices]
        # The output thread owns joystick input. The inference process reads
        # its targets before publishing the joint command and collection action.
        self._head_target = mp.Array("d", (0.0, 0.0))
        self._head_centering = True
        self._head_stick_ready = False
        self._head_last_update_s = None
        super().__init__(cfg, use_sim_time=use_sim_time)

    def _init_eg2_control(self) -> None:
        super()._init_eg2_control()
        self.hand_publish_rate_hz = EG2_COLLECTION_RATE_HZ
        self._eg2_hands = {
            side: replace(config, topic=hand_command_topic(side, "eg2"))
            for side, config in self._eg2_hands.items()
        }

    def _start_policy_session(self) -> bool:
        with self._head_target.get_lock():
            self._head_target[:] = (0.0, 0.0)
            self._head_centering = False
            self._head_stick_ready = False
            self._head_last_update_s = None
        return super()._start_policy_session()

    def _begin_reference_exit(self) -> None:
        if getattr(self, "_shutdown_source", None) != "chord":
            with self._head_target.get_lock():
                self._head_centering = True
                self._head_target[:] = (0.0, 0.0)
        super()._begin_reference_exit()

    def _publish_latest_policy_action(self) -> bool:
        self._update_head_target()
        return super()._publish_latest_policy_action()

    def _update_head_target(self) -> None:
        with self._head_target.get_lock():
            if self._head_centering or self.control_state != BoosterControlState.TRACKING:
                self._head_last_update_s = None
                return
            now = time.monotonic()
            last_update = self._head_last_update_s
            self._head_last_update_s = now
            stick = self.remoteControlService.get_right_stick(now_s=now)
            if stick is None:
                self._head_stick_ready = False
                return
            if not self._head_stick_ready or last_update is None:
                self._head_stick_ready = stick == (0.0, 0.0)
                return
            dt = min(now - last_update, 2.0 * self.cfg.policy_dt)
            target = np.asarray(self._head_target[:]) - np.asarray(stick) * HEAD_SPEED_RAD_S * dt
            self._head_target[:] = np.clip(target, self._head_min, self._head_max)

    def _write_policy_action(self, dof_targets: torch.Tensor) -> np.ndarray:
        command = dof_targets.clone()
        command[self._head_indices] = command.new_tensor(self._head_target[:])
        return super()._write_policy_action(command)
