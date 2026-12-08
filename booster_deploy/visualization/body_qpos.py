"""Display-only expansion of measured T2 body joints into a selected model."""
from __future__ import annotations

import mujoco
import numpy as np

from booster_deploy.robots.t2_contract import CONTROL_JOINT_NAMES


def t2_body_qpos(model: mujoco.MjModel, compact: np.ndarray) -> np.ndarray:
    """Expand root + 31 control-order joints; keep unmeasured joints at rest."""
    compact = np.asarray(compact, dtype=np.float64).reshape(-1)
    if compact.size != 7 + len(CONTROL_JOINT_NAMES):
        raise ValueError(f"Invalid T2 body qpos shape {compact.shape}")
    qpos = model.qpos0.copy()
    qpos[:7] = compact[:7]
    for name, value in zip(CONTROL_JOINT_NAMES, compact[7:], strict=True):
        qpos[model.jnt_qposadr[model.joint(name).id]] = value
    return qpos


def is_revo2_model(model: mujoco.MjModel) -> bool:
    """Identify articulated Revo2 hands, not merely a non-body XML filename."""
    return all(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_thumb_metacarpal_joint") >= 0
        for side in ("left", "right")
    )
