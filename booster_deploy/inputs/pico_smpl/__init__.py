"""PICO raw-body input path for the T2 SMPL encoder deployments.

Feature geometry is shared with training (``booster_deploy.smpl``); this package
only carries the deployment-side buffering, 50 Hz resampling, yaw anchoring,
pause/resume transition, offline replay and raw-stream transport. See
``docs/``.
"""

from .alignment import QUAT_IDENTITY, SmplYawAlignment, to_relative_frames, yaw_quat
from .buffer import PicoSmplFrameBuffer, PicoSmplFutureWindow
from .feature import PicoSmplFeatureBuilder
from .recording import NOMINAL_HZ, PicoSmplRecording, load_pico_smpl_recording
from .runtime import PicoSmplInputRuntime
from .schema import PicoSmplFrame
from .transition import blend_canonical_windows
from .transport import PicoRawBodySubscriber

__all__ = [
    "NOMINAL_HZ",
    "QUAT_IDENTITY",
    "PicoRawBodySubscriber",
    "PicoSmplFeatureBuilder",
    "PicoSmplFrame",
    "PicoSmplFrameBuffer",
    "PicoSmplFutureWindow",
    "PicoSmplInputRuntime",
    "PicoSmplRecording",
    "SmplYawAlignment",
    "blend_canonical_windows",
    "load_pico_smpl_recording",
    "to_relative_frames",
    "yaw_quat",
]
