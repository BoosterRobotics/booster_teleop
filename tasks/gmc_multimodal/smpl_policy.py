"""T2 policy for ``[900D canonical SMPL, 990D robot state] -> 31D action``.

Two input modes share the identical model contract:

``recording``
    Drive the policy from a raw PICO NPZ recording on a fixed 50 Hz grid
    (deterministic; used for simulation verification and reproductions).
``zmq_raw``
    Subscribe to the onboard raw PICO stream (``pico_rt.raw``), resample against
    the receiver clock and run ten frames behind the newest sample.

Both modes share the same three continuity rules, which mirror the retargeted
``t2_gmc_rt`` path:

* the 60D root block is yaw-anchored once per anchor event
  (:class:`~booster_deploy.inputs.pico_smpl.alignment.SmplYawAlignment`), so
  entering teleoperation does not turn the human's absolute heading into a target;
* pause freezes the current window instead of letting the stream run on;
* resume drops the backlog, re-anchors and interpolates the held window towards
  the live one over ``resume_transition_s`` seconds.

The exported ONNX fixes the action contract (``default_pos + action * scale``),
so the runtime refuses a sidecar whose joint order, default pose or action scale
differs from this repository's T2 configuration.
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import PolicyCfg
from booster_deploy.inputs.pico_smpl import (
    QUAT_IDENTITY,
    PicoRawBodySubscriber,
    PicoSmplFeatureBuilder,
    PicoSmplInputRuntime,
    SmplYawAlignment,
    blend_canonical_windows,
    load_pico_smpl_recording,
    to_relative_frames,
)
from booster_deploy.smpl import CanonicalHumanFrame, pack_smpl_future, quat_inv
from booster_deploy.types.pico_types import PicoBodyRawFrameNs
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.input_health import InputHealth
from booster_deploy.utils.diag_report import below_floor, format_gap, format_lat, reporter
from booster_deploy.utils.offline_replay import offline_replay_enabled, offline_replay_end_timeout_s
from booster_deploy.utils.project_path import resolve_project_path
from .runtime import SMPL_LAYOUT

try:
    import onnxruntime as ort
except ImportError as exc:  # pragma: no cover - target runtime dependency
    ort = None
    _ORT_IMPORT_ERROR = exc
else:
    _ORT_IMPORT_ERROR = None

FEATURE_DIM = 900
STATE_DIM = 990
ACTION_DIM = 31
HISTORY = 10
FUTURE_COUNT = 10


@configclass
class PicoSmplPolicyCfg(PolicyCfg):
    """Configuration of the frozen SMPL-encoder teleoperation policy."""

    constructor = None
    input_path: str = "smpl"
    onnx_model_path: str = ""
    action_offset_source: str = "default_pos"
    clip_actions: float | None = 10.0
    motion_path: str = ""
    pico_input_mode: str = "recording"
    pico_zmq_endpoint: str = "tcp://127.0.0.1:5555"
    pico_zmq_topic: str = "pico_rt.raw"
    stale_timeout_s: float = 0.25
    resume_transition_s: float = 1.0
    input_transition_s: float = 1.0
    recording_loop: bool = True
    diagnostics_interval: int = 250
    history_length: int = HISTORY
    num_joints: int = ACTION_DIM
    num_actions: int = ACTION_DIM


class PicoSmplPolicy(Policy):
    """Infer T2 joint targets directly from raw PICO body poses."""

    @staticmethod
    def _make_onnx_session(path: str):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def __init__(self, cfg: PicoSmplPolicyCfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        if ort is None:
            raise ImportError("onnxruntime is required for the T2 SMPL tasks") from _ORT_IMPORT_ERROR
        if int(cfg.num_joints) != ACTION_DIM or int(cfg.num_actions) != ACTION_DIM:
            raise ValueError("T2 SMPL tasks require 31 joints and 31 actions")
        if cfg.pico_input_mode not in {"recording", "zmq_raw"}:
            raise ValueError(f"unsupported pico_input_mode {cfg.pico_input_mode!r}")
        if not np.isfinite(cfg.stale_timeout_s) or cfg.stale_timeout_s < 0.02:
            raise ValueError("stale_timeout_s must be finite and at least one 50 Hz period")
        if not np.isfinite(cfg.resume_transition_s) or cfg.resume_transition_s < 0.0:
            raise ValueError("resume_transition_s must be finite and >= 0")
        if not np.isfinite(cfg.input_transition_s) or cfg.input_transition_s < 0.0:
            raise ValueError("input_transition_s must be finite and >= 0")

        self.robot = controller.robot
        self.robot.data.to(cfg.device)
        self.default_joint_pos = self.robot.default_joint_pos.to(cfg.device)
        self.action_scale = self.robot.action_scale.to(cfg.device)
        self._real2sim = torch.as_tensor(self.robot.data.real2sim_joint_indexes,
                                        dtype=torch.long, device=cfg.device)
        self._sim2real = torch.as_tensor(self.robot.data.sim2real_joint_indexes,
                                        dtype=torch.long, device=cfg.device)

        self.feature_builder = PicoSmplFeatureBuilder()
        self._load_model()

        self._gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=cfg.device)
        self._alignment = SmplYawAlignment()
        self._history: list[torch.Tensor] = []
        self._last_action = torch.zeros(ACTION_DIM, dtype=torch.float32, device=cfg.device)
        self._last_targets = self.robot.data.joint_pos.clone().to(cfg.device)
        self._recording = None
        self._canonical_cache: dict[int, object] = {}
        self._runtime: PicoSmplInputRuntime | None = None
        self._subscriber: PicoRawBodySubscriber | None = None
        self._last_body_seq: int | None = None
        self._reference_paused = False
        self._paused_frames: list[CanonicalHumanFrame] | None = None
        self._last_frames: list[CanonicalHumanFrame] | None = None
        self._last_frames_trunk: np.ndarray | None = None
        self._transition_start: list[CanonicalHumanFrame] | None = None
        self._transition_elapsed_s = 0.0
        self._seed_builder = None
        self._seed_frame = None
        self._seed_elapsed_s = 0.0
        self._ticks = 0
        self._inferences = 0
        self.policy_action_ready = False
        self._holds = 0
        self._last_inference_ms = 0.0
        self._compute_ms_total = 0.0
        self._compute_ms_max = 0.0
        self._input_health = InputHealth()
        self._consumed_sources = ()
        self._consumed_window = None
        self._diag = reporter("deploy")
        self._diag.note(mode=self.cfg.pico_input_mode, task="smpl")
        self._last_raw_frame: PicoBodyRawFrameNs | None = None
        self._diag_holds = 0

    # ------------------------------------------------------------------ helpers

    def _model_feeds(self, smpl, state):
        return {
            self._smpl_name: np.asarray(smpl, dtype=np.float32),
            self._state_name: state.detach().cpu().numpy().astype(np.float32, copy=False),
        }

    def _resolve(self, path: str) -> str:
        if not path:
            raise ValueError("T2 SMPL tasks require an explicit ONNX path")
        return str(resolve_project_path(path))

    def _check_trunk_anchor(self) -> None:
        """The SMPL root orientation must be the T2 trunk, not another body."""

        import mujoco

        model = getattr(self.controller, "mj_model", None)
        if model is None:
            return
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1 or mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[free[0]])) != "trunk":
            raise ValueError("SMPL root orientation must be the T2 trunk anchor")

    def _state_input(self) -> torch.Tensor:
        data = self.robot.data
        joint_pos = data.joint_pos[self._real2sim] - self.default_joint_pos[self._real2sim]
        row = torch.cat(
            (lab_math.quat_apply_inverse(data.root_quat_w, self._gravity),
             data.root_ang_vel_b, joint_pos, data.joint_vel[self._real2sim], self._last_action),
            dim=-1,
        ).to(torch.float32)
        if row.shape != (99,) or not bool(torch.isfinite(row).all()):
            raise ValueError("T2 robot state row must be finite 99D")
        self._history.append(row)
        del self._history[:-HISTORY]
        while len(self._history) < HISTORY:
            self._history.insert(0, row.clone())
        rows = torch.stack(tuple(self._history), dim=0)
        # Term-major layout: gravity, angular velocity, joint pos, joint vel, last action.
        state = torch.cat((rows[:, :3].reshape(-1), rows[:, 3:6].reshape(-1),
                           rows[:, 6:37].reshape(-1), rows[:, 37:68].reshape(-1),
                           rows[:, 68:99].reshape(-1))).reshape(1, -1)
        if state.shape != (1, STATE_DIM) or not bool(torch.isfinite(state).all()):
            raise ValueError("T2 robot state input must be finite [1,990]")
        return state

    def _trunk_quat_w(self) -> np.ndarray:
        return self.robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64, copy=True)

    def _reference_quat_w(self, frame):
        """Human reference heading used for entry and resume yaw anchoring."""
        return frame.root_quat_w

    def _canonical_frame(self, raw: PicoBodyRawFrameNs) -> CanonicalHumanFrame:
        """Canonicalize each grid index once; the window slides by one frame per tick."""

        key=(int(raw.seq),tuple(raw.source_ids))
        cached = self._canonical_cache.get(key)
        if cached is None:
            cached = self.feature_builder.convert(raw).frame
            if len(self._canonical_cache) > 128:
                self._canonical_cache.clear()
            self._canonical_cache[key] = cached
        return cached

    def _relative_live_frames(self, frames: list[CanonicalHumanFrame]) -> list[CanonicalHumanFrame]:
        """Yaw-anchor the window against the robot trunk (once per anchor event)."""

        trunk = self._trunk_quat_w()
        if not self._tracking_active():
            self._seed_elapsed_s = 0.0
            return self._seed_relative_frames()
        if self._alignment.needs_anchor:
            self._alignment.align(robot_trunk_quat_w=trunk,
                                  base_root_quat_w=self._reference_quat_w(frames[0]))
            print("[smpl] yaw anchored: offset_deg="
                  f"{self._alignment.yaw_offset_deg:.1f}", flush=True)
        self._last_frames_trunk = trunk
        # Align live yaw only; prepared seed stays world-fixed so actual robot
        # attitude error is not cancelled by a new seed anchor on each tick.
        from booster_deploy.smpl import quat_mul
        offset = quat_mul(trunk, quat_inv(self._alignment.pack_anchor(trunk)))
        aligned = to_relative_frames(frames, quat_inv(offset))
        duration = float(self.cfg.input_transition_s)
        self._entry_final_input = duration <= 0 or self._seed_elapsed_s >= duration
        if duration > 0 and self._seed_elapsed_s < duration:
            u = min(self._seed_elapsed_s / duration, 1.0)
            alpha = 3.0 * u ** 2 - 2.0 * u ** 3
            from booster_deploy.telemetry.postprocess import blend_frames
            aligned = [blend_frames(self._seed_frame,frame,self._seed_builder.blend_frames(self._seed_frame,frame,alpha),
                alpha,method='measured_seed_to_live',elapsed_s=self._seed_elapsed_s,duration_s=duration) for frame in aligned]
            self._seed_elapsed_s += float(getattr(self.controller.cfg, "policy_dt", 0.02))
        return to_relative_frames(aligned, trunk)

    @property
    def entry_prepared(self):
        return getattr(self, "_entry", None) is not None and self._entry.window is not None

    @property
    def entry_complete(self):
        return self.entry_prepared and self._tracking_active() and bool(getattr(self, "_entry_final_input", False))

    def _controller_value(self, name):
        return getattr(getattr(self.controller, 'portal', self.controller), name, None)

    def _offline_cycle(self):
        return int(self._controller_value('offline_entry_cycle') or 0)

    def _entry_playing(self):
        event = self._controller_value('offline_playback_active')
        return event is None or event.is_set()

    def _tracking_active(self) -> bool:
        event = self._controller_value('reference_tracking_active')
        return event is None or event.is_set()

    def _prepare_input_seed(self) -> None:
        """Solve once per reset from measured named q/root, then freeze in world.

        Activation uses this prepared snapshot; no solve in the 50 Hz loop.
        Dependency errors block policy_ready rather than falling back to live.
        """
        try:
            import mujoco
            from booster_deploy.smpl.robot_to_human_seed import RobotToHumanSeed
        except ImportError as exc:
            raise RuntimeError("SMPL input takeover requires MuJoCo and SciPy in the policy environment") from exc
        from booster_deploy.utils.mjcf_path import resolve_mjcf_path
        model = getattr(self.controller, "mj_model", None)
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(resolve_mjcf_path(self.robot.cfg.mjcf_path)))
        q = self.robot.data.joint_pos.detach().cpu().numpy()
        names = list(self.robot.cfg.joint_names)
        if len(names) != len(q) or len(set(names)) != len(names):
            raise ValueError("seed requires complete unique measured joint names")
        self._seed_builder = RobotToHumanSeed()
        seed_started = time.monotonic_ns()
        snapshot_id = self._diag.policy_session + ":seed"
        self._diag.event("seed_fit_start", dict(snapshot_id=snapshot_id, q=q.tolist(),
                         root_quat_w=self._trunk_quat_w().tolist(),
                         root_pos_w=self.robot.data.root_pos_w.detach().cpu().tolist(),
                         state_source="sim" if getattr(self.controller, "mj_data", None) is not None else "real"))
        self.seed_fit = self._seed_builder.fit(
            model, dict(zip(names, q)), root_quat_w=self._trunk_quat_w(),
            root_pos_w=self.robot.data.root_pos_w.detach().cpu().numpy())
        self._diag.event("seed_fit_end", dict(snapshot_id=snapshot_id, duration_ns=time.monotonic_ns()-seed_started,
                         position_rmse_m=float(self.seed_fit["position_rmse_m"]),
                         evaluations=int(self.seed_fit["evaluations"])))
        from dataclasses import replace
        from booster_deploy.telemetry.postprocess import identity,output
        seed_identity=identity('measured_seed',[],parameters={'snapshot_id':snapshot_id})
        self._seed_frame = replace(self._seed_builder.canonical(self.seed_fit["local_rot"]),identity=seed_identity)
        output(seed_identity,snapshot_id=snapshot_id,joints_local=self._seed_frame.joints_local,
            root_quat_w=self._seed_frame.root_quat_w,wrist_local_rot=self._seed_frame.wrist_local_rot,
            local_rot=self._seed_frame.local_rot)
        self._seed_elapsed_s = 0.0
        # Preparation only. Never run least-squares in the B/control loop and
        # never reuse measured q as the desired default pose.
        default_q = self.default_joint_pos.detach().cpu().numpy()
        default_fit = self._seed_builder.fit(model, dict(zip(names, default_q)),
            root_quat_w=self._trunk_quat_w(), root_pos_w=self.robot.data.root_pos_w.detach().cpu().numpy())
        default_identity = identity('default_seed', [], parameters={'snapshot_id': snapshot_id + ':default'})
        self._default_seed_frame = replace(self._seed_builder.canonical(default_fit['local_rot']), identity=default_identity)
        output(default_identity, snapshot_id=snapshot_id + ':default',
            joints_local=self._default_seed_frame.joints_local,root_quat_w=self._default_seed_frame.root_quat_w,
            wrist_local_rot=self._default_seed_frame.wrist_local_rot,local_rot=self._default_seed_frame.local_rot)
        print(f"[smpl] prepared approximate default seed residual_m={default_fit['position_rmse_m']:.4f}", flush=True)
        print(f"[smpl] prepared measured seed: residual_m={self.seed_fit['position_rmse_m']:.4f}"
              f" evaluations={self.seed_fit['evaluations']} input_transition_s={self.cfg.input_transition_s:g}", flush=True)

    def _seed_relative_frames(self) -> list[CanonicalHumanFrame]:
        trunk = self._trunk_quat_w()
        self._last_frames_trunk = trunk
        return to_relative_frames([self._seed_frame] * FUTURE_COUNT, trunk)

    def _apply_transition(self, live: list[CanonicalHumanFrame]) -> list[CanonicalHumanFrame]:
        """Interpolate from the held window to the live window after a resume."""

        if not self._tracking_active():
            return live
        start = self._transition_start
        if start is None:
            return live
        duration = float(self.cfg.resume_transition_s)
        if duration <= 0.0:
            self._transition_start = None
            return live
        blended, finished = blend_canonical_windows(
            start, live, elapsed_s=self._transition_elapsed_s, duration_s=duration)
        from booster_deploy.telemetry.postprocess import blend_frames
        u=min(max(self._transition_elapsed_s/duration,0.),1.)
        blended=[blend_frames(a,b,c,3*u*u-2*u*u*u,method='resume',elapsed_s=self._transition_elapsed_s,duration_s=duration)
            for a,b,c in zip(start,live,blended)]
        self._transition_elapsed_s += float(getattr(self.controller.cfg, "policy_dt", 0.02))
        if finished:
            self._transition_start = None
        return blended

    def begin_reference_exit(self, token: str) -> None:
        """B: hold the last actual model window, then blend to prepared default.

        This is canonical input interpolation, not robot-q/SMPL shape mixing or
        output ramping. The default seed is an approximate FK fit, not a promise
        that ONNX will command the configured q exactly.
        """
        if not self._last_frames or self._default_seed_frame is None:
            raise RuntimeError('SMPL exit has no actual window or prepared default seed')
        from booster_deploy.smpl import quat_inv
        self._exit_reference_start = to_relative_frames(self._last_frames, quat_inv(self._last_frames_trunk))
        from booster_deploy.inputs.pico_smpl.alignment import yaw_quat
        # Anchor the pre-fitted default at this B heading, not reset world yaw.
        # Preserve default tilt; current roll/pitch remain physical error inputs.
        target = to_relative_frames([self._default_seed_frame], yaw_quat(self._default_seed_frame.root_quat_w))
        self._exit_reference_target = to_relative_frames(target, quat_inv(yaw_quat(self._trunk_quat_w())))[0]
        self._exit_reference_token = token
        self._exit_reference_elapsed_s = 0.0
        self._exit_reference_input_ready = False

    def _tick_frames(self) -> tuple[list[CanonicalHumanFrame] | None, str]:
        """Consume/hold the reference each 50 Hz tick; None before the first frame."""

        if getattr(self, '_exit_reference_token', None):
            trunk = self._trunk_quat_w()
            start = to_relative_frames(self._exit_reference_start, trunk)
            default = to_relative_frames([self._exit_reference_target] * FUTURE_COUNT, trunk)
            self._last_frames, finished = blend_canonical_windows(start, default,
                elapsed_s=self._exit_reference_elapsed_s, duration_s=float(self.cfg.resume_transition_s))
            if not finished:
                from booster_deploy.telemetry.postprocess import blend_frames
                u = min(max(self._exit_reference_elapsed_s / float(self.cfg.resume_transition_s), 0.), 1.)
                self._last_frames = [blend_frames(a, b, c, 3*u*u-2*u*u*u,
                    method='exit_to_default', elapsed_s=self._exit_reference_elapsed_s,
                    duration_s=float(self.cfg.resume_transition_s))
                    for a, b, c in zip(start, default, self._last_frames)]
            self._exit_reference_elapsed_s += float(getattr(self.controller.cfg, 'policy_dt', .02))
            self._exit_reference_input_ready = finished
            self._last_frames_trunk = trunk
            return self._last_frames, 'inference'
        if not self._tracking_active():
            self._seed_elapsed_s = 0.0
            if self._reference_paused:
                if self.cfg.pico_input_mode != "recording":
                    self._read_latest_raw()
                self._last_frames = self._seed_relative_frames()
                return self._last_frames, "inference"

        if self._reference_paused:
            if self.cfg.pico_input_mode != "recording":
                self._read_latest_raw()
            if self._paused_frames is None:
                return None, "paused_warmup"
            trunk = self._trunk_quat_w()
            self._last_frames = to_relative_frames(self._paused_frames, trunk)
            self._last_frames_trunk = trunk
            return self._last_frames, "paused"

        if self.entry_prepared and not self._entry_playing():
            self._last_frames = self._apply_transition(self._relative_live_frames(self._entry.window))
            return self._last_frames, "inference"
        if self.entry_prepared and not getattr(self, "_entry_released", False):
            self._entry_released = True
            self._reference_resume_ns = time.monotonic_ns()
        if self.cfg.pico_input_mode == "recording":
            window = self._recording.window(int(self.current_frame), future_count=FUTURE_COUNT,
                                            stride=1, loop=bool(self.cfg.recording_loop))
            self._consumed_sources = tuple(dict.fromkeys(s for raw in window for s in raw.source_ids))
            self._consumed_window = (self._diag.policy_session, int(self.current_frame), int(window[-1].seq))
            self.current_frame = int(self.current_frame) + 1
            live = self._relative_live_frames(
                [self._canonical_frame(frame) for frame in window])
        else:
            self._read_latest_raw()
            window = self._runtime.consume_window()
            if window is None:
                if not self._tracking_active() or self._last_frames is None:
                    self._last_frames = self._seed_relative_frames()
                return self._last_frames, "inference"
            if self._entry is not None and not self.entry_prepared:
                self._entry.prepared(window)
                self._entry_window_received.set()
                self._runtime.window.consumer.start_at(0)
                self._diag.event('offline_entry_prepared', dict(cycle=self._entry.cycle,
                    source='received_raw_prefix', input_transition_s=float(self.cfg.input_transition_s)))
            self._consumed_sources = self._runtime.consumed_identity
            self._consumed_window = self._runtime.consumed_window
            live = self._relative_live_frames(window)
        self._last_frames = self._apply_transition(live)
        return self._last_frames, "inference"

    def _read_latest_raw(self) -> None:
        if self._subscriber is None or self._runtime is None:
            return
        frame = self._subscriber.latest_body()
        if frame is None or frame.seq == self._last_body_seq:
            return
        if self._entry is not None and frame.offline_cycle != self._entry.cycle:
            return
        session = self._runtime.resampler.session
        self._runtime.push_raw_frame(frame)
        event = getattr(self, '_entry_first_received', None)
        if event is not None:
            event.set()
        if self._runtime.resampler.session != session:
            self._history.clear()
            self._last_action.zero_()
        self._last_body_seq = int(frame.seq)
        self._last_raw_frame = frame

    def _pack(self, frames: list[CanonicalHumanFrame]) -> np.ndarray:
        """Pack already robot-relative frames; the identity anchor keeps them as-is."""

        packed = pack_smpl_future(frames, QUAT_IDENTITY)
        return np.asarray(packed, dtype=np.float32).reshape(1, FEATURE_DIM)

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self._diag.start_policy_session()
        from booster_deploy.utils.offline_entry import EntryHandshake
        cycle = self._offline_cycle()
        self._offline_cycle_value = cycle
        self._entry = EntryHandshake(cycle) if cycle else None
        from booster_deploy.utils.offline_entry import record_startup
        record_startup(self,cycle)
        self._entry_final_input = False
        self._entry_released = False
        self._input_health = InputHealth()
        self._consumed_sources = ()
        self._consumed_window = None
        self.policy_action_ready = False
        self._history.clear()
        self._last_action.zero_()
        self._last_targets = self.robot.data.joint_pos.clone().to(self.cfg.device)
        self._last_body_seq = None
        self._alignment.reset()
        self._reference_paused = False
        self._paused_frames = None
        self._last_frames = None
        self._last_frames_trunk = None
        self._transition_start = None
        self._transition_elapsed_s = 0.0
        self._exit_reference_token = None
        self._exit_reference_input_ready = False
        self._prepare_input_seed()
        self._diag.event('policy_seed', dict(tick=0, seed_kind='canonical_robot_pose'))
        self._check_trunk_anchor()
        self.reset_motion_playback()
        if self.cfg.pico_input_mode == "recording":
            path = self.cfg.motion_path
            if not path:
                raise ValueError("recording mode requires policy.motion_path (raw PICO NPZ)")
            if self._recording is None:
                self._recording = load_pico_smpl_recording(self._resolve(path))
                print("[smpl] recording=" + str(self._recording.path)
                      + f" frames={self._recording.frame_count} hz={self._recording.rate_hz:g}"
                      + f" duration_s={self._recording.duration_s:.2f}"
                      + f" loop={bool(self.cfg.recording_loop)}", flush=True)
            # Honour the shared ``--start-frame`` override on the 50 Hz grid.
            self.current_frame = int(self.cfg.motion_start_frame) % self._recording.frame_count
            if self._entry is not None:
                window = self._recording.window(self.current_frame, future_count=FUTURE_COUNT, stride=1, loop=bool(self.cfg.recording_loop))
                self._entry.prepared([self._canonical_frame(frame) for frame in window])
        else:
            if self._runtime is None:
                self._runtime = PicoSmplInputRuntime(
                    self.feature_builder, max_gap_ns=int(self.cfg.stale_timeout_s * 1e9))
            else:
                self._runtime.reset()
            if self._subscriber is None:
                self._subscriber = PicoRawBodySubscriber(self.cfg.pico_zmq_endpoint,
                                                         self.cfg.pico_zmq_topic)
                self._subscriber.start()
            if self._entry is not None:
                from booster_deploy.utils.replay_control import _write_token
                from booster_deploy.utils.offline_entry import acknowledge_first
                self._entry_first_received = acknowledge_first(cycle)
                self._entry_window_received = acknowledge_first(cycle, "replay.prepared")
                self._runtime.window.consumer.start_at(0)
                if not _write_token(os.getenv('BOOSTER_DIAG_DIR'), 'replay.ready', cycle):
                    raise RuntimeError('offline consumer readiness could not be published')
        if self.entry_prepared:
            self._diag.event('offline_entry_prepared', dict(cycle=cycle, selection=getattr(self, '_entry_selection', None),
                input_transition_s=float(self.cfg.input_transition_s)))
        print("[smpl] mode=" + self.cfg.pico_input_mode + " route=" + self._model_route(),
              flush=True)

    def close(self) -> None:
        self._diag.event("policy_session_end")
        self._diag.emit(
            "closed",
            extra={"state": {"exit": "closed", "phase": "closed"}},
            force=True,
        )
        if self._subscriber is not None:
            self._subscriber.close()
            self._subscriber = None
        self._diag.close()

    def toggle_reference_pause(self) -> bool:
        """Pause/resume the SMPL reference, mirroring ``GmcRtPolicy``.

        Pause freezes the window that was last fed to the encoder. Resume drops
        the buffered backlog, re-anchors the yaw offset and interpolates from the
        frozen window to the live one over ``resume_transition_s``.
        """

        if not self._reference_paused:
            self._reference_paused = True
            self._held_window_identity=getattr(self,'_window_identity',None)
            self._offline_reference_paused = True
            self._paused_frames = (
                to_relative_frames(self._last_frames, quat_inv(self._last_frames_trunk))
                if self._last_frames is not None and self._last_frames_trunk is not None
                else None
            )
            self._transition_start = None
            self._transition_elapsed_s = 0.0
            print("[smpl] reference paused at window"
                  + (" (none yet)" if self._paused_frames is None else ""), flush=True)
        else:
            self._reference_paused = False
            self._offline_reference_paused = False
            self._reference_resume_ns = time.monotonic_ns()
            if self._runtime is not None:
                self._runtime.rebase_to_latest()
            self._alignment.request_reanchor()
            held = self._last_frames or self._paused_frames
            self._transition_start = list(held) if held else None
            self._transition_elapsed_s = 0.0
            self._paused_frames = None
            print("[smpl] reference resumed"
                  + (f" (transition {float(self.cfg.resume_transition_s):g}s)"
                     if self._transition_start is not None else " (no held window)"), flush=True)
        if hasattr(self, '_diag'):
            self._diag.event('reference_pause_control', dict(paused=self._reference_paused))
        return self._reference_paused

    def reference_finished(self) -> bool:
        """Offline replay: the raw stream stopped because the clip ended."""

        if getattr(self, '_exit_reference_token', None):
            return False
        if self._entry is not None and not self._entry_released:
            return False
        if not offline_replay_enabled() or self.cfg.pico_input_mode != "zmq_raw":
            return False
        if getattr(self, "_reference_paused", False):
            return False
        if self._runtime is None or self._runtime.last_recv_ns is None:
            return False
        last_progress_ns = max(int(self._runtime.last_recv_ns),
                               getattr(self, '_reference_resume_ns', 0))
        stalled_ns = time.monotonic_ns() - last_progress_ns
        return stalled_ns > offline_replay_end_timeout_s() * 1e9

    # ------------------------------------------------------------------ inference
    def inference(self) -> torch.Tensor:
        started = time.perf_counter()
        self._ticks += 1
        frames, phase = self._tick_frames()
        if frames is None:
            self._last_targets = self.robot.data.joint_pos.clone().to(self.cfg.device)
            self._report(phase, started)
            return self._last_targets
        smpl = self._pack(frames)

        state = self._state_input()
        from booster_deploy.telemetry.postprocess import window
        self._window_identity,self._consumed_sources=window(frames,paused=self._reference_paused)
        feeds = self._model_feeds(smpl, state)
        from booster_deploy.telemetry.encoder import Encoder
        if not hasattr(self,'_encoder_telemetry'): self._encoder_telemetry=Encoder()
        tick=self._encoder_telemetry.begin(self.controller,feeds,self._consumed_sources,
            window={'identity':self._window_identity},
            source_channel='direct_recording' if self.cfg.pico_input_mode=='recording' else 'raw_body',
            layout={'smpl':SMPL_LAYOUT,
                    'state':'10_frames_term_major_gravity3_ang_vel3_joint_pos31_joint_vel31_previous_action31',
                    'joint_order':'policy_sim'})
        output = self.session.run([self._output_name], feeds)[0]
        action_sim = np.asarray(output, dtype=np.float32)
        if action_sim.shape != (1, ACTION_DIM) or not np.isfinite(action_sim).all():
            raise ValueError(f"SMPL policy output must be finite float32 [1,31], got {action_sim.shape}")
        action = torch.as_tensor(action_sim[0], dtype=torch.float32, device=self.cfg.device)
        if self.cfg.clip_actions is not None:
            action = action.clamp(-self.cfg.clip_actions, self.cfg.clip_actions)
        self._last_action = action
        target = self.default_joint_pos + action[self._sim2real] * self.action_scale
        self._last_targets = target
        self.policy_action_ready = True
        self._inferences += 1
        now_ns = time.monotonic_ns()
        health_state = "active"
        if not self._tracking_active():
            health_state = "walking"
        elif self._reference_paused:
            health_state = "paused"
        elif self._consumed_window is None:
            health_state = "warmup"
        elif self._runtime is not None and getattr(self._runtime.window.consumer, "last_was_hold", False):
            health_state = "held"
        progress = self._input_health.observe(self._consumed_sources, now_ns, state=health_state)
        self._encoder_telemetry.result(tick,output,action,target,input_state=health_state)
        self._report(phase, started)
        return self._last_targets

    def _report(self, phase: str, started: float) -> None:
        self._last_inference_ms = (time.perf_counter() - started) * 1000
        self._compute_ms_total += self._last_inference_ms
        self._compute_ms_max = max(self._compute_ms_max, self._last_inference_ms)
        if phase not in {"inference", "paused"}:
            self._holds += 1
            self._diag_holds += 1
        self._diag.mark("tick")
        if phase == "inference":
            self._diag.count("infer")
            self._diag.sample("infer", self._last_inference_ms)
            frame = self._last_raw_frame
            if frame is not None and frame.sdk_recv_ns and frame.clock_domain == self._diag.clock_domain:
                self._diag.sample(
                    "e2e",
                    max((time.monotonic_ns() - int(frame.sdk_recv_ns)) / 1e6, 0.0),
                )
        self._emit_diag(phase)
        interval = int(self.cfg.diagnostics_interval)
        if interval > 0 and (self._ticks == 1 or self._ticks % interval == 0):
            self._diag.console_payload("[smpl] ", dict(
                phase=phase, mode=self.cfg.pico_input_mode, ticks=self._ticks,
                inferences=self._inferences, holds=self._holds, body_seq=self._last_body_seq,
                frame_index=int(getattr(self, "current_frame", 0)),
                paused=bool(self._reference_paused),
                transition=bool(self._transition_start is not None),
                yaw_offset_deg=round(self._alignment.yaw_offset_deg, 2),
                inference_ms=round(self._last_inference_ms, 3),
                compute_ms_mean=round(self._compute_ms_total / self._ticks, 3),
                compute_ms_max=round(self._compute_ms_max, 3),
                root_z=round(float(self.robot.data.root_pos_w[2]), 4),
                action_abs_max=round(float(self._last_action.abs().max()), 4),
            ))

    def _emit_diag(self, phase: str) -> None:
        """Human line: inference rate + end-to-end age; health alerts only."""

        diag = self._diag
        if not diag.due():
            return
        now_ns = time.monotonic_ns()
        window = diag.interval("tick")
        infer_hz = diag.rate("infer").hz(now_ns)
        gap = window.gap_stats(now_ns)
        stall = window.stall_ms(now_ns)
        e2e = diag.latency("e2e", now_ns)
        infer = diag.latency("infer", now_ns)
        alerts: list[str] = []
        if phase == "inference" and below_floor(infer_hz):
            alerts.append(f"infer {infer_hz:.1f} Hz < 50")
        if stall is not None and stall > 200.0:
            alerts.append(f"stall {stall:.0f} ms")
        if phase == "stale_or_waiting":
            alerts.append("input stale")
        if infer.count and infer.p95 > 15.0:
            alerts.append(f"infer_p95 {infer.p95:.1f} ms")
        line = diag.emit(
            f"infer {infer_hz:5.1f} Hz   e2e {format_lat(e2e)} ms",
            alerts=alerts,
            extra={"state": {
                "infer_p50_ms": round(infer.p50, 2),
                "infer_p95_ms": round(infer.p95, 2),
                "gap_p95_ms": round(gap.p95, 1),
                "holds_total": self._holds,
                "phase": phase,
                "input_progress": self._input_health.facts(),
            }},
            now_ns=now_ns,
        )
        if line is not None:
            self._diag_holds = 0

PicoSmplPolicyCfg.constructor = PicoSmplPolicy

__all__ = ["PicoSmplPolicy", "PicoSmplPolicyCfg"]
