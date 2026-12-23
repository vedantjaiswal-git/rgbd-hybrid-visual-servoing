#!/usr/bin/env python3
"""Pure URDF/PyKDL differential kinematics; returns records, never commands."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import PyKDL as kdl

JOINT_ORDER = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
               "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
LAB = Path((__import__('os').environ.get('THESIS_EXTERNAL_WORKSPACE', 'external_dependencies') + '/catkin_ws/src'))
FLAGS = {"shadow_only": True, "command_published": False,
         "robot_motion": False, "ready_for_robot_motion": False}


def source_record(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def named_vector(names, values, target=JOINT_ORDER):
    names = list(names)
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(names) != len(values) or len(names) != len(set(names)):
        raise ValueError("Joint names/values must be complete and unique")
    if not np.all(np.isfinite(values)) or any(name not in names for name in target):
        raise ValueError("Missing joint or nonfinite joint state")
    return values[[names.index(name) for name in target]]


def joint_path(xml, base, tip):
    robot = ET.fromstring(xml)
    parents = {}
    for joint in robot.findall("joint"):
        child = joint.find("child").get("link")
        if child in parents:
            raise ValueError("URDF child has multiple parents")
        parents[child] = joint
    path, visited, child = [], set(), tip
    while child != base:
        if child in visited or child not in parents:
            raise ValueError(f"No unique URDF path from {base} to {tip}")
        visited.add(child)
        joint = parents[child]
        path.append(joint)
        child = joint.find("parent").get("link")
    return path[::-1]


def vector_attribute(element, name, default):
    return np.asarray([float(x) for x in (element.get(name, default) if element is not None else default).split()])


def rotation_rpy(rpy):
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def origin_matrix(joint):
    origin = joint.find("origin")
    transform = np.eye(4)
    transform[:3, :3] = rotation_rpy(vector_attribute(origin, "rpy", "0 0 0"))
    transform[:3, 3] = vector_attribute(origin, "xyz", "0 0 0")
    return transform


def axis_of(joint):
    axis = vector_attribute(joint.find("axis"), "xyz", "1 0 0")
    if not np.isclose(np.linalg.norm(axis), 1., atol=1e-12):
        raise ValueError("URDF joint axis must be a unit vector")
    return axis


def build_chain(xml, base="base_link", tip="ee_link"):
    """URDF origin/axis conversion, including nonzero joint-origin offsets.

    KDL Segment pose = Joint.pose(q)*f_tip. RotAxis is in parent coordinates,
    through origin.p; its zero-pose segment transform is the URDF origin.
    Thus this yields origin*Rot(local_axis,q), not Rot(parent_axis,q)*origin
    about the parent origin. Unsupported joint types/mimics are refused.
    """
    joints = joint_path(xml, base, tip)
    chain, active = kdl.Chain(), []
    for joint in joints:
        transform = origin_matrix(joint)
        rotation = kdl.Rotation(*transform[:3, :3].reshape(-1))
        position = kdl.Vector(*transform[:3, 3])
        origin = kdl.Frame(rotation, position)
        if joint.find("mimic") is not None:
            raise ValueError("Mimic joint on arm chain refused")
        if joint.get("type") == "fixed":
            k_joint = kdl.Joint(joint.get("name"), getattr(kdl.Joint, "None"))
        elif joint.get("type") in ("revolute", "continuous"):
            k_joint = kdl.Joint(joint.get("name"), position,
                                rotation * kdl.Vector(*axis_of(joint)), kdl.Joint.RotAxis)
            active.append(joint.get("name"))
        else:
            raise ValueError("Only fixed/revolute UR10 chains are supported")
        chain.addSegment(kdl.Segment(joint.find("child").get("link"), k_joint, origin))
    if tuple(active) != JOINT_ORDER or chain.getNrOfJoints() != 6:
        raise ValueError(f"Unexpected source-derived Jacobian order: {active}")
    return chain, joints


def joint_array(q):
    q = np.asarray(q, dtype=float).reshape(6)
    if not np.all(np.isfinite(q)):
        raise ValueError("Nonfinite q")
    result = kdl.JntArray(6)
    for i, value in enumerate(q):
        result[i] = float(value)
    return result


def fk(chain, q):
    frame = kdl.Frame()
    if kdl.ChainFkSolverPos_recursive(chain).JntToCart(joint_array(q), frame) < 0:
        raise RuntimeError("KDL FK failed")
    transform = np.eye(4)
    transform[:3, :3] = [[frame.M[i, j] for j in range(3)] for i in range(3)]
    transform[:3, 3] = [frame.p[i] for i in range(3)]
    return transform


def independent_fk(joints, q):
    transform = np.eye(4)
    index = 0
    for joint in joints:
        transform = transform @ origin_matrix(joint)
        if joint.get("type") != "fixed":
            axis, angle = axis_of(joint), q[index]
            skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            step = np.eye(4)
            step[:3, :3] = np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew @ skew)
            transform = transform @ step
            index += 1
    return transform


def jacobian_record(xml, q, base="base_link"):
    chain, joints = build_chain(xml, base, "ee_link")
    wrist_chain, _ = build_chain(xml, base, "wrist_3_link")
    jac = kdl.Jacobian(6)
    if kdl.ChainJntToJacSolver(chain).JntToJac(joint_array(q), jac) < 0:
        raise RuntimeError("KDL Jacobian failed")
    matrix = np.array([[jac[i, j] for j in range(6)] for i in range(6)])
    tip = fk(chain, q)
    reference = independent_fk(joints, q)
    if not np.allclose(reference, tip, atol=1e-12, rtol=0):
        raise ValueError("URDF independent FK and KDL disagree")
    step, numerical = 1e-6, np.zeros((6, 6))
    for column in range(6):
        plus, minus = np.array(q, float), np.array(q, float)
        plus[column] += step
        minus[column] -= step
        tp, tm = independent_fk(joints, plus), independent_fk(joints, minus)
        numerical[:3, column] = (tp[:3, 3]-tm[:3, 3])/(2*step)
        omega = ((tp[:3, :3]-tm[:3, :3])/(2*step)) @ reference[:3, :3].T
        numerical[3:, column] = [(omega[2, 1]-omega[1, 2])/2,
                                 (omega[0, 2]-omega[2, 0])/2, (omega[1, 0]-omega[0, 1])/2]
    if not np.allclose(matrix, numerical, atol=1e-7, rtol=1e-6):
        raise ValueError("KDL Jacobian disagrees with independent URDF FK derivative")
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > 1e-9))
    return {**FLAGS, "source": "PyKDL.ChainJntToJacSolver.JntToJac on explicit URDF arm chain",
            "API_evidence": {"Jacobian_convention_header": source_record("/usr/include/kdl/chainjnttojacsolver.hpp"),
                             "twist_index_implementation": source_record("/usr/include/kdl/frames.inl"),
                             "PyKDL_binary": source_record(kdl.__file__)},
            "base_frame": base, "tip_frame": "ee_link", "reference_point": "ee_link origin",
            "twist_convention": "geometric endpoint velocity, both linear/angular expressed in chain base; not Lie spatial screw at base origin",
            "twist_order": ["vx", "vy", "vz", "wx", "wy", "wz"],
            "joint_order": list(JOINT_ORDER), "matrix": matrix.tolist(), "shape": [6, 6],
            "row_units": ["m/rad"]*3+["rad/rad"]*3, "q_units": "rad", "qdot_units": "rad/s",
            "singular_values": singular.tolist(), "rank": rank, "rank_tolerance": 1e-9,
            "condition_number": float(singular[0]/singular[-1]) if rank == 6 else None,
            "manipulability_abs_det": float(abs(np.linalg.det(matrix))),
            "manipulability_note": "unscaled 6x6 geometric |det J|=product(s); m^3 treating radians as dimensionless; mixed-unit spectrum",
            "base_T_ee_link": tip.tolist(), "base_T_wrist_3_link": fk(wrist_chain, q).tolist(),
            "URDF_chain": [{"name": j.get("name"), "type": j.get("type"),
                            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                            "origin": origin_matrix(j).tolist(),
                            "axis": axis_of(j).tolist() if j.get("type") != "fixed" else None,
                            "limit": j.find("limit").attrib if j.find("limit") is not None else None} for j in joints],
            "independent_check": {"method": "URDF matrix-product FK central differences; angular vee(dR R^T)",
                                  "step_rad": step, "numerical_jacobian": numerical.tolist(),
                                  "max_abs_J_residual": float(np.max(abs(matrix-numerical))),
                                  "max_abs_FK_residual": float(np.max(abs(reference-tip))), "passed": True}}


def ee_body_to_base_geometric(twist, base_T_ee):
    """Same physical reference point: rotate only, no second origin shift."""
    rotation = np.asarray(base_T_ee, float).reshape(4, 4)[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10) or not np.isclose(np.linalg.det(rotation), 1):
        raise ValueError("Invalid EE rotation")
    body = np.asarray(twist, float).reshape(6)
    if not np.all(np.isfinite(body)):
        raise ValueError("Nonfinite body twist")
    return np.concatenate((rotation @ body[:3], rotation @ body[3:]))


def candidate_qdot(matrix, body_twist, base_T_ee, damping=0., hypothetical_limits=(.01, .02, .05)):
    matrix = np.asarray(matrix, float).reshape(6, 6)
    target = ee_body_to_base_geometric(body_twist, base_T_ee)
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("Damping must be finite and nonnegative")
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    factors = singular/(singular**2+damping**2) if damping else np.array([1/x if x > 1e-9 else 0. for x in singular])
    inverse = vt.T @ np.diag(factors) @ u.T
    raw = inverse @ target
    if not np.all(np.isfinite(raw)):
        raise ValueError("Nonfinite shadow qdot")
    hypothetical = []
    for limit in hypothetical_limits:
        if not np.isfinite(limit) or limit <= 0:
            raise ValueError("Hypothetical velocity limit must be positive rad/s")
        scale = min(1., float(limit/max(abs(raw)))) if np.any(raw) else 1.
        scaled = raw*scale
        hypothetical.append({"status": "illustrative_unapproved_not_applied_to_raw", "limit_rad_s": limit,
                             "method": "uniform scaling preserves joint vector direction", "scale": scale,
                             "qdot_rad_s": scaled.tolist(), "max_abs_rad_s": float(max(abs(scaled))),
                             "geometric_twist_residual_norm": float(np.linalg.norm(matrix @ scaled-target))})
    return {**FLAGS, "joint_order": list(JOINT_ORDER), "ee_body_twist": list(body_twist),
            "base_geometric_twist_at_ee_origin": target.tolist(), "twist_units": ["m/s"]*3+["rad/s"]*3,
            "frame_mapping": "diag(base_R_ee,base_R_ee); translation already handled optical->EE",
            "inverse_method": "Moore-Penrose SVD, tolerance 1e-9" if damping == 0 else "SVD damped least squares s/(s^2+damping^2)",
            "jacobian_damping": damping, "inverse_factors": factors.tolist(), "inverse_matrix": inverse.tolist(),
            "raw_qdot_rad_s": raw.tolist(), "qdot_norm_rad_s": float(np.linalg.norm(raw)),
            "max_abs_qdot_rad_s": float(max(abs(raw))), "raw_clipping": None,
            "geometric_twist_residual": (matrix @ raw-target).tolist(),
            "hypothetical_limits": hypothetical,
            "driver_message": None, "pipeline_stop": "named_kinematic_qdot_log_only"}
