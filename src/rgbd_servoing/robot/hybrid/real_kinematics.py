"""Position IK and named differential displacement mapping for physical UR10.

Hardware replacement for Lula IK / Isaac Jacobian, using the same calibrated
base_link/ee_link chain as the Phase-3 Jacobian shadow. Never sends a command.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import PyKDL as kdl

from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import (
    JOINT_ORDER, build_chain, fk, jacobian_record, joint_array, ee_body_to_base_geometric,
)
from rgbd_servoing.robot.adapters.transforms.real_camera_transform import camera_twist_to_ee


class RealKinematics:
    # These are hardware IK convergence settings, not invented Lula parameters.
    IK_MAX_ITERATIONS = 100
    IK_EPSILON = 1e-6

    def __init__(self, xml, stack, mount):
        self.xml, self.stack, self.mount = xml, stack, mount
        self.chain, self.joints = build_chain(xml)
        active = [j for j in self.joints if j.get("type") != "fixed"]
        self.lower = np.array([float(j.find("limit").get("lower")) for j in active])
        self.upper = np.array([float(j.find("limit").get("upper")) for j in active])
        self.velocity = np.array([float(j.find("limit").get("velocity")) for j in active])
        self.seed = None
        # NR_JL stores C++ references to these objects. Keep Python owners alive
        # for the entire solver lifetime; temporary solver arguments can dangle.
        self.q_lower = joint_array(self.lower)
        self.q_upper = joint_array(self.upper)
        self.fk_solver = kdl.ChainFkSolverPos_recursive(self.chain)
        self.velocity_solver = kdl.ChainIkSolverVel_pinv(self.chain)
        self.position_solver = kdl.ChainIkSolverPos_NR_JL(self.chain,
            self.q_lower, self.q_upper, self.fk_solver, self.velocity_solver,
            self.IK_MAX_ITERATIONS, self.IK_EPSILON)

    def set_seed(self, q):
        q = np.asarray(q, float).reshape(6)
        if not np.isfinite(q).all() or np.any(q < self.lower) or np.any(q > self.upper):
            raise ValueError("Live joint seed invalid/outside URDF position limits")
        self.seed = q.copy()

    def compute_inverse_kinematics(self, *, target_position, target_orientation):
        if self.seed is None:
            raise RuntimeError("Physical IK requires actual current joint seed")
        rotation = self.stack.initializer.quat_wxyz_to_matrix(target_orientation)
        desired = kdl.Frame(kdl.Rotation(*np.asarray(rotation).ravel()),
                            kdl.Vector(*np.asarray(target_position)))
        result = kdl.JntArray(6)
        status = self.position_solver.CartToJnt(joint_array(self.seed), desired, result)
        q = np.array([result[i] for i in range(6)])
        valid = bool(status >= 0 and np.isfinite(q).all()
                     and np.all(q >= self.lower) and np.all(q <= self.upper))
        residual = None
        if valid:
            actual = fk(self.chain, q)
            residual = dict(position_m=float(np.linalg.norm(actual[:3, 3]-target_position)),
                rotation_deg=self.stack.initializer.rotation_error_deg(actual[:3, :3], rotation))
            valid &= residual["position_m"] <= self.IK_EPSILON
            valid &= residual["rotation_deg"] <= math.degrees(self.IK_EPSILON)
        self.last_ik_diagnostics = dict(status=int(status), residual=residual,
            source="PyKDL ChainIkSolverPos_NR_JL, actual-q seed", iterations=self.IK_MAX_ITERATIONS,
            epsilon=self.IK_EPSILON, success=valid)
        # Failure stays a rejected frozen candidate, never a replacement command.
        return SimpleNamespace(joint_positions=q if np.isfinite(q).all() else self.seed.copy()), valid

    def record(self, q):
        return jacobian_record(self.xml, q)

    def map_delta(self, q, camera_increment, limit):
        record = self.record(q)
        matrix = np.asarray(record["matrix"])
        ee_increment = camera_twist_to_ee(np.asarray(camera_increment), self.mount)
        base_increment = ee_body_to_base_geometric(ee_increment, record["base_T_ee_link"])
        # Exact frozen corner.damped_pinv formula (also used by A8 mapping).
        raw = self.stack.corner.damped_pinv_ibvs(matrix, damping=1e-4) @ base_increment
        limited = self.stack.scale.scale_joint_step(raw, limit)
        if not np.isfinite(raw).all() or not np.isfinite(limited).all():
            raise ValueError("Nonfinite mapped frozen joint displacement")
        raw_max = float(np.max(abs(raw)))
        return dict(joint_order=list(JOINT_ORDER), raw_dq=raw, dq=limited,
            q_target=np.asarray(q)+limited, max_abs_dq=float(np.max(abs(limited))),
            norm_dq=float(np.linalg.norm(limited)), max_joint_step_rad=limit,
            clipping_ratio=float(np.max(abs(limited))/raw_max) if raw_max > 1e-12 else 1.0,
            damping=1e-4, rank=record["rank"], condition_number=record["condition_number"],
            base_increment_at_ee_origin=base_increment,
            jacobian=record, semantics="joint displacement; no dt multiplier; not a speed command")
