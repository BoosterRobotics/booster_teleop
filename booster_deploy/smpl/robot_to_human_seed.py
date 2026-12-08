"""Fixed-human-skeleton robot pose lift and input-only SLERP takeover.

Fit once at policy preparation, never in the 50 Hz loop. This regularized
inverse mapping is not an exact model inverse or a hardware safety guarantee.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .canonical import HumanCanonicalizer, Q_X90
from .geometry import quat_inv, quat_mul, quat_to_matrix


class RobotToHumanSeed:
    """Corrected-world root + fixed-skeleton parent-local rotations.

    Fit uses the existing XRobot mapping, not an encoder inverse or learned
    human prior. Rotation-vector boxes are prototype limits, not anatomical
    certification. Consumers must inspect residuals and simulation results.
    """

    def __init__(self):
        self.canonicalizer = HumanCanonicalizer()

    def forward(self, local):
        local = np.asarray(local, dtype=np.float64)
        if local.shape != (24, 3, 3) or not np.isfinite(local).all():
            raise ValueError("local rotations must be finite [24,3,3]")
        if not np.allclose(local @ local.transpose(0, 2, 1), np.eye(3), atol=1e-6) or np.any(np.linalg.det(local) < 0.999):
            raise ValueError("local rotations must be proper SO(3)")
        c = self.canonicalizer
        rotations = np.broadcast_to(np.eye(3), (55, 3, 3)).copy()
        rotations[:22] = local[:22]
        world = np.empty_like(rotations)
        points = np.empty((55, 3))
        for i, parent in enumerate(c.parents):
            world[i] = rotations[i] if parent < 0 else world[parent] @ rotations[i]
            points[i] = c.offsets[i] if parent < 0 else points[parent] + world[parent] @ c.offsets[i]
        return points, world

    def fit(self, model, joint_positions, *, root_quat_w=None, root_pos_w=None, human_height=1.75,
            max_nfev=35):
        import json
        from pathlib import Path
        import mujoco
        from scipy.optimize import least_squares
        from .canonical import Q_Y180

        if not np.isfinite(human_height) or human_height <= 0:
            raise ValueError("human_height must be positive")
        data = mujoco.MjData(model)
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        if len(free) != 1 or model.body(int(model.jnt_bodyid[free[0]])).name != "trunk":
            raise ValueError("requires T2 free trunk root")
        root_quat = np.array([1., 0., 0., 0.]) if root_quat_w is None else np.asarray(root_quat_w, dtype=np.float64)
        if root_quat.shape != (4,) or not np.isfinite(root_quat).all() or np.linalg.norm(root_quat) < 1e-8:
            raise ValueError("root quaternion must be finite nonzero WXYZ [4]")
        data.qpos[3:7] = root_quat / np.linalg.norm(root_quat)
        if root_pos_w is not None:
            position = np.asarray(root_pos_w, dtype=np.float64)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("root position must be finite [3]")
            data.qpos[:3] = position
        for name, value in joint_positions.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0 or model.jnt_type[jid] not in (2, 3) or not np.isfinite(value):
                raise ValueError(f"invalid scalar robot joint {name!r}")
            if model.jnt_limited[jid] and not model.jnt_range[jid, 0] <= value <= model.jnt_range[jid, 1]:
                raise ValueError(f"robot joint {name!r} outside XML limits")
            data.qpos[model.jnt_qposadr[jid]] = value
        mujoco.mj_forward(model, data)
        path = Path(__file__).parent / "data/robot_seed_mapping.json"
        config = json.loads(path.read_text())
        names = {"Pelvis": 0, "Spine1": 3, "Left_Hip": 1, "Right_Hip": 2,
                 "Left_Knee": 4, "Right_Knee": 5, "Left_Foot_Mod": 10,
                 "Right_Foot_Mod": 11, "Left_Shoulder": 16, "Right_Shoulder": 17,
                 "Left_Elbow": 18, "Right_Elbow": 19, "Left_Wrist": 20, "Right_Wrist": 21}
        desired = {}
        positions = {}
        ratio = config["robot_height"] / human_height
        for body, spec in config["ik_joint_mappings"].items():
            index = names[spec["human_body"]]
            robot_rot = data.body(body).xmat.reshape(3, 3)
            offset = quat_to_matrix(np.asarray(spec["rot_offset"]))
            desired[index] = robot_rot @ offset.T @ quat_to_matrix(Q_Y180)
            position_index = {10: 7, 11: 8}.get(index, index)
            if spec["stage2_weights"]["position"]:
                positions[position_index] = (data.body(body).xpos - robot_rot @ spec["pos_offset"],
                                             config["human_scale_table"][spec["human_body"]] * ratio)
        origin = positions[0][0]
        targets = {i: (p - origin) / scale for i, (p, scale) in positions.items() if i}
        local = np.broadcast_to(np.eye(3), (24, 3, 3)).copy()
        worlds = []
        for i in range(22):
            parent = self.canonicalizer.parents[i]
            parent_rot = np.eye(3) if parent < 0 else worlds[parent]
            world = desired.get(i, parent_rot)
            local[i] = parent_rot.T @ world
            worlds.append(world)
        root = local[0].copy()
        prior = Rotation.from_matrix(local[1:22]).as_rotvec()
        lower = np.full((21, 3), -2.8)
        upper = -lower
        for joint in (3, 6, 9, 12, 15):
            lower[joint - 1] = -.8
            upper[joint - 1] = .8
        for joint in (4, 5):
            lower[joint - 1] = [0, -.4, -.4]
            upper[joint - 1] = [2.8, .4, .4]
        initial = np.clip(prior, lower + 1e-7, upper - 1e-7)
        ids = list(targets)
        orientation_ids = [i for i in desired if i]

        def decode(x):
            result = np.broadcast_to(np.eye(3), (24, 3, 3)).copy()
            result[0] = root
            result[1:22] = Rotation.from_rotvec(x.reshape(21, 3)).as_matrix()
            return result

        def residual(x):
            pose = decode(x)
            points, world = self.forward(pose)
            pos = np.concatenate([(points[i] - points[0] - targets[i]) * 3 for i in ids])
            ori = Rotation.from_matrix(np.stack([desired[i].T @ world[i] for i in orientation_ids])).as_rotvec().reshape(-1) * .35
            reg = (x - initial.reshape(-1)) * .08
            return np.r_[pos, ori, reg]

        solved = least_squares(residual, initial.reshape(-1), bounds=(lower.reshape(-1), upper.reshape(-1)),
                               max_nfev=max_nfev, ftol=1e-5, xtol=1e-5, gtol=1e-5)
        local = decode(solved.x)
        points, world = self.forward(local)
        errors = np.stack([points[i] - points[0] - targets[i] for i in ids])
        return dict(local_rot=local, pelvis_quat_w=self.canonical(local).root_quat_w,
                    position_rmse_m=float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))),
                    orientation_rmse_rad=float(np.sqrt(np.mean(Rotation.from_matrix(np.stack([
                        desired[i].T @ world[i] for i in orientation_ids])).magnitude() ** 2))),
                    max_constraint_violation=float(max(0, np.max(lower.reshape(-1) - solved.x),
                                                       np.max(solved.x - upper.reshape(-1)))),
                    evaluations=int(solved.nfev), converged=bool(solved.success),
                    target_joint_indices=ids, position_errors_m=errors)

    def from_pico(self, body_poses):
        from .canonical import PICO_PARENTS, Q_Y180
        from .smpl import decode_pico_pose

        raw = np.asarray(body_poses, dtype=np.float64).copy()
        if raw.shape != (24, 7) or not np.isfinite(raw).all():
            raise ValueError("PICO poses must be finite [24,7]")
        corrected = quat_mul(raw[:, [6, 3, 4, 5]], Q_Y180)
        raw[:, 3:7] = corrected[:, [1, 2, 3, 0]]
        local = decode_pico_pose(raw, PICO_PARENTS)["local_rot"]
        local[0] = quat_to_matrix(quat_mul(Q_X90, corrected[0]))
        return local

    def blend(self, start, end, alpha):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0,1]")
        self.forward(start)
        self.forward(end)
        delta = Rotation.from_matrix(np.swapaxes(start, -1, -2) @ end).as_rotvec()
        return start @ Rotation.from_rotvec(alpha * delta).as_matrix()

    def canonical(self, local):
        self.forward(local)
        root = Rotation.from_matrix(local[0]).as_quat(scalar_first=True)
        return self.canonicalizer._canonicalize(local, quat_mul(quat_inv(Q_X90), root))

    def blend_frames(self, start, end, alpha):
        """SLERP local rotations, then original FK; never lerp human points.

        Frames must share a coordinate frame (production uses world). Derive
        roots from the frame quaternions so yaw alignment is not lost.
        """
        from .canonical import Q_SMPL_BASE
        poses = []
        for frame in (start, end):
            if frame.local_rot is None:
                raise ValueError("input seed takeover requires canonical local rotations")
            local = np.array(frame.local_rot, dtype=np.float64, copy=True)
            local[0] = quat_to_matrix(quat_mul(frame.root_quat_w, Q_SMPL_BASE))
            poses.append(local)
        from dataclasses import replace
        from .schema import blend_robot_aux
        return replace(self.canonical(self.blend(*poses, alpha)),
                       robot_aux=blend_robot_aux(start, end, alpha))
