import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

# Reuse known-good Isaac/capture/extraction helpers.
import run_constant_goal_ibvs_sample_0001_numerical_jacobian as num

base = num.base

# Import pxr only after Isaac/SimulationApp has been initialized.
from pxr import UsdGeom, Usd


# =============================================================================
# Output
# =============================================================================
OUTPUT_DIR = base.THESIS_WS / "ibvs/dataset_A_v2/outputs/decoupled_centroid_area_ibvs_sample_0001_v8_late_plane_normal_control"


# =============================================================================
# Dataset goal source for moment reference
# =============================================================================
SAMPLE_DIR = base.THESIS_WS / "dataset/dataset_A_clean_cuboid_v2/sample_0001"
DATASET_GOAL_MASK = SAMPLE_DIR / "goal_extractor_outputs/top_surface_mask.png"


# =============================================================================
# Scene paths
# =============================================================================
ROBOT_PATH = getattr(base, "ROBOT_PATH", "/World/ur10")
CAMERA_PATH = getattr(base, "CAMERA_PATH", "/World/ur10/ee_link/EIH_Camera")
EE_LINK_PATH = "/World/ur10/ee_link"


# =============================================================================
# Camera intrinsics / Dataset A-v2 goal features
# =============================================================================
IMAGE_W = 1280
IMAGE_H = 720

FX = 606.32611084
FY = 606.06768799
CX0 = 636.87774658
CY0 = 366.11541748

# Real Dataset A-v2 goal features for sample_0001.
CX_DES = 629.0
CY_DES = 553.0
AREA_DES = 106028.0


# =============================================================================
# Controller settings
# =============================================================================
# v4:
# Start from v2-style safe behavior.
# Add normalized moment shape safety gate using eta20, eta02, eta11.
MAX_ITERS = 80

# Wrist-centering gains.
# v5 uses adaptive per-axis gains instead of fixed sample-specific gains.
K_CX = "adaptive"
K_CY = "adaptive"

CENTER_DEADBAND_PX = 25.0
ADAPTIVE_GAIN_LOW_ERR_PX = 30.0
ADAPTIVE_GAIN_HIGH_ERR_PX = 250.0
ADAPTIVE_GAIN_MIN = 0.18
ADAPTIVE_GAIN_MAX = 0.45

# Slopes measured by diagnostic on 17 June.
DCX_DQ_WRIST2 = 100.0
DCY_DQ_WRIST1 = -150.0

WRIST_1_INDEX = 3
WRIST_2_INDEX = 4

MAX_WRIST1_STEP_RAD = 0.010
MAX_WRIST2_STEP_RAD = 0.010
MAX_WRIST_STEP_RAD = max(MAX_WRIST1_STEP_RAD, MAX_WRIST2_STEP_RAD)

# Approach gating.
CENTER_ONLY_THRESHOLD_PX = 420.0
SLOW_APPROACH_THRESHOLD_PX = 220.0

SAFE_MARGIN_FOR_APPROACH_PX = 80.0
SAFE_MARGIN_FOR_STRONG_APPROACH_PX = 120.0
MIN_MARGIN_STOP_PX = 12.0

# Directional margin safety.
# The real goal view for sample_0001 has the object near the bottom edge,
# so bottom margin must not be treated the same as top/left/right.
MIN_LEFT_MARGIN_APPROACH_PX = 50.0
MIN_RIGHT_MARGIN_APPROACH_PX = 50.0
MIN_TOP_MARGIN_APPROACH_PX = 50.0
MIN_BOTTOM_MARGIN_APPROACH_PX = 5.0

MIN_LEFT_MARGIN_STRONG_PX = 80.0
MIN_RIGHT_MARGIN_STRONG_PX = 80.0
MIN_TOP_MARGIN_STRONG_PX = 80.0
MIN_BOTTOM_MARGIN_STRONG_PX = 5.0

# v2-safe approach schedule.
APPROACH_STEP_M_CENTER_ONLY = 0.0015
APPROACH_STEP_M_WEAK = 0.003
APPROACH_STEP_M_MEDIUM = 0.005
APPROACH_STEP_M_STRONG = 0.010

K_AREA_APPROACH = 0.40
DAMPING_CART = 0.08

MAX_APPROACH_JOINT_STEP_RAD = 0.020
MAX_TOTAL_JOINT_STEP_RAD = 0.018

# Active planar shape/orientation correction.
# Since the selected cube top face is planar, use the RANSAC plane normal
# as an analytical shape/alignment signal.
PLANE_NORMAL_DEADBAND_RAD = np.deg2rad(2.0)
K_PLANE_NORMAL = 0.35
MAX_PLANE_NORMAL_OMEGA_RAD = 0.004
MAX_PLANE_NORMAL_JOINT_STEP_RAD = 0.004
DAMPING_PLANE_NORMAL = 0.08

# Plane-normal correction should not disturb early centroid acquisition.
# Activate it only after the object is reasonably centered and shape starts drifting.
PLANE_NORMAL_ACTIVE_MAX_AXIS_ERR_PX = 120.0
PLANE_NORMAL_ACTIVE_ETA_ERR = 0.010
PLANE_NORMAL_ACTIVE_AXIS_RATIO = 1.10

# Moment-shape safety thresholds from v1/v2/v3 comparison:
# v1/v2 eta_error_norm ≈ 0.006–0.007
# v3 eta_error_norm ≈ 0.035
SHAPE_WARN_ERROR_NORM = 0.012
SHAPE_BLOCK_STRONG_ERROR_NORM = 0.016
SHAPE_HARD_BLOCK_ERROR_NORM = 0.026

# v3 axis ratio was ≈ 1.51, v1/v2 ≈ 1.09–1.10, goal ≈ 1.03
AXIS_RATIO_BLOCK_STRONG = 1.18
AXIS_RATIO_HARD_BLOCK = 1.32

# Segmentation safety.
MIN_VALID_AREA = 4000.0
MIN_VALID_SOLIDITY = 0.85
MIN_VALID_EXTENT = 0.55

# Stop thresholds.
CENTER_TOL_PX = 25.0
AREA_REL_TOL = 0.08
SHAPE_TOL_ERROR_NORM = 0.008

# Runtime steps.
N_STEPS_INITIAL = 80
N_STEPS_COMMAND = 45


# =============================================================================
# Math helpers
# =============================================================================
def damped_pinv(J, damping):
    J = np.asarray(J, dtype=float)
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (damping ** 2) * np.eye(m))


def scale_joint_step(q_step, max_abs):
    q_step = np.asarray(q_step, dtype=float)
    max_val = float(np.max(np.abs(q_step)))

    if max_val < 1e-12:
        return q_step

    if max_val <= max_abs:
        return q_step

    return q_step * (max_abs / max_val)


def skew(v):
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )


def center_error_px(features):
    dx = float(features["cx"] - CX_DES)
    dy = float(features["cy"] - CY_DES)
    return float(np.sqrt(dx * dx + dy * dy))


def area_rel_error(features):
    return float((features["area"] - AREA_DES) / AREA_DES)


def log_area_error(features):
    area = max(float(features["area"]), 1.0)
    return float(np.log(area / AREA_DES))


def bbox_margins_px(features):
    x = float(features["bbox_x"])
    y = float(features["bbox_y"])
    w = float(features["bbox_w"])
    h = float(features["bbox_h"])

    left = float(x)
    right = float(IMAGE_W - (x + w))
    top = float(y)
    bottom = float(IMAGE_H - (y + h))

    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "min": float(min(left, right, top, bottom)),
    }


def bbox_margin_px(features):
    return bbox_margins_px(features)["min"]


def approach_margin_safe(features):
    m = bbox_margins_px(features)

    if m["left"] < MIN_LEFT_MARGIN_APPROACH_PX:
        return False, f"left margin unsafe: {m['left']:.1f}"
    if m["right"] < MIN_RIGHT_MARGIN_APPROACH_PX:
        return False, f"right margin unsafe: {m['right']:.1f}"
    if m["top"] < MIN_TOP_MARGIN_APPROACH_PX:
        return False, f"top margin unsafe: {m['top']:.1f}"
    if m["bottom"] < MIN_BOTTOM_MARGIN_APPROACH_PX:
        return False, f"bottom margin unsafe: {m['bottom']:.1f}"

    return True, "directional margins safe"


def strong_approach_margin_safe(features):
    m = bbox_margins_px(features)

    if m["left"] < MIN_LEFT_MARGIN_STRONG_PX:
        return False, f"left margin not strong-safe: {m['left']:.1f}"
    if m["right"] < MIN_RIGHT_MARGIN_STRONG_PX:
        return False, f"right margin not strong-safe: {m['right']:.1f}"
    if m["top"] < MIN_TOP_MARGIN_STRONG_PX:
        return False, f"top margin not strong-safe: {m['top']:.1f}"
    if m["bottom"] < MIN_BOTTOM_MARGIN_STRONG_PX:
        return False, f"bottom margin not strong-safe: {m['bottom']:.1f}"

    return True, "directional margins strong-safe"


def is_segmentation_valid(features):
    area = float(features.get("area", 0.0))
    solidity = float(features.get("solidity", 1.0))
    extent = float(features.get("extent", 1.0))
    m = bbox_margins_px(features)

    if area < MIN_VALID_AREA:
        return False, f"area too small: {area:.1f} < {MIN_VALID_AREA:.1f}"

    if solidity < MIN_VALID_SOLIDITY:
        return False, f"solidity too low: {solidity:.3f} < {MIN_VALID_SOLIDITY:.3f}"

    if extent < MIN_VALID_EXTENT:
        return False, f"extent too low: {extent:.3f} < {MIN_VALID_EXTENT:.3f}"

    # Hard safety: do not let the mask leave the image.
    # Bottom is allowed to be close to zero because the true goal view is bottom-near-boundary.
    if m["left"] < MIN_MARGIN_STOP_PX:
        return False, f"left margin too small: {m['left']:.1f}"
    if m["right"] < MIN_MARGIN_STOP_PX:
        return False, f"right margin too small: {m['right']:.1f}"
    if m["top"] < MIN_MARGIN_STOP_PX:
        return False, f"top margin too small: {m['top']:.1f}"
    if m["bottom"] < 0.0:
        return False, f"bottom margin negative: {m['bottom']:.1f}"

    return True, "valid"


def apply_q(world, robot, q, n_steps):
    num.apply_q(world, robot, np.asarray(q, dtype=float), n_steps=n_steps)


# =============================================================================
# Moment helpers
# =============================================================================
def compute_moment_features_from_mask(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise RuntimeError(f"Could not read mask: {mask_path}")

    _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)

    M = cv2.moments(binary, binaryImage=True)

    area_m00 = float(M["m00"])
    if area_m00 <= 1e-9:
        raise RuntimeError(f"Empty mask for moment computation: {mask_path}")

    cx_m = float(M["m10"] / M["m00"])
    cy_m = float(M["m01"] / M["m00"])

    mu20 = float(M["mu20"])
    mu02 = float(M["mu02"])
    mu11 = float(M["mu11"])

    eta20 = float(M["nu20"])
    eta02 = float(M["nu02"])
    eta11 = float(M["nu11"])

    cov = np.array(
        [
            [mu20 / area_m00, mu11 / area_m00],
            [mu11 / area_m00, mu02 / area_m00],
        ],
        dtype=float,
    )

    eigvals, _ = np.linalg.eigh(cov)
    eigvals = np.sort(eigvals)

    lambda_minor = max(float(eigvals[0]), 1e-12)
    lambda_major = max(float(eigvals[1]), 1e-12)

    axis_ratio = float(math.sqrt(lambda_major / lambda_minor))

    theta_moment_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    theta_moment_deg = float(math.degrees(theta_moment_rad))

    shape_norm_eta = float(math.sqrt(eta20 * eta20 + eta02 * eta02 + 2.0 * eta11 * eta11))

    return {
        "moment_area_m00": area_m00,
        "moment_cx": cx_m,
        "moment_cy": cy_m,
        "mu20": mu20,
        "mu02": mu02,
        "mu11": mu11,
        "eta20": eta20,
        "eta02": eta02,
        "eta11": eta11,
        "axis_ratio": axis_ratio,
        "lambda_major": lambda_major,
        "lambda_minor": lambda_minor,
        "theta_moment_deg": theta_moment_deg,
        "shape_norm_eta": shape_norm_eta,
    }


def compute_shape_error(moment_features, goal_moment_features):
    d20 = float(moment_features["eta20"] - goal_moment_features["eta20"])
    d02 = float(moment_features["eta02"] - goal_moment_features["eta02"])
    d11 = float(moment_features["eta11"] - goal_moment_features["eta11"])

    err_norm = float(math.sqrt(d20 * d20 + d02 * d02 + d11 * d11))

    return {
        "eta20_error": d20,
        "eta02_error": d02,
        "eta11_error": d11,
        "eta_error_norm": err_norm,
        "axis_ratio_error": float(moment_features["axis_ratio"] - goal_moment_features["axis_ratio"]),
        "theta_moment_error_deg": float(moment_features["theta_moment_deg"] - goal_moment_features["theta_moment_deg"]),
    }


def load_goal_moment_reference():
    if not DATASET_GOAL_MASK.exists():
        raise FileNotFoundError(DATASET_GOAL_MASK)

    goal_moments = compute_moment_features_from_mask(DATASET_GOAL_MASK)

    print("\nLoaded saved Dataset A-v2 goal moment reference:")
    print(f"  mask: {DATASET_GOAL_MASK}")
    print(
        f"  eta20={goal_moments['eta20']:.8f}, "
        f"eta02={goal_moments['eta02']:.8f}, "
        f"eta11={goal_moments['eta11']:.8f}, "
        f"axis_ratio={goal_moments['axis_ratio']:.4f}, "
        f"theta_moment={goal_moments['theta_moment_deg']:.2f}"
    )

    return goal_moments



def normalize_vec(v):
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise RuntimeError(f"Cannot normalize near-zero vector: {v}")
    return v / n


def load_goal_plane_normal_reference():
    """
    Load desired plane normal from saved Dataset A-v2 goal features.

    The extractor's plane_normal_x/y/z are used as the desired top-surface
    normal in camera coordinates for the goal grasp-view.
    """
    goal_features_csv = SAMPLE_DIR / "goal_features.csv"
    if not goal_features_csv.exists():
        raise FileNotFoundError(goal_features_csv)

    df = pd.read_csv(goal_features_csv)
    if len(df) != 1:
        raise RuntimeError(f"Expected one row in {goal_features_csv}, got {len(df)}")

    row = df.iloc[0]

    n_goal = np.array(
        [
            float(row["plane_normal_x"]),
            float(row["plane_normal_y"]),
            float(row["plane_normal_z"]),
        ],
        dtype=float,
    )
    n_goal = normalize_vec(n_goal)

    # Keep normal facing positive camera z if extractor flips sign.
    if n_goal[2] < 0.0:
        n_goal = -n_goal

    print("\nLoaded saved Dataset A-v2 goal plane-normal reference:")
    print(f"  csv: {goal_features_csv}")
    print(f"  n_goal_camera = {n_goal}")

    return n_goal


def get_current_plane_normal_camera(features):
    n_cur = np.array(
        [
            float(features["plane_normal_x"]),
            float(features["plane_normal_y"]),
            float(features["plane_normal_z"]),
        ],
        dtype=float,
    )
    n_cur = normalize_vec(n_cur)

    if n_cur[2] < 0.0:
        n_cur = -n_cur

    return n_cur


def compute_plane_normal_shape_step(robot, world, features, goal_plane_normal_camera):
    """
    Active shape correction for planar top surface.

    For a static plane normal represented in camera coordinates:
        n_dot = -omega_c x n

    To rotate current normal n toward desired normal n*, use:
        omega_c proportional to n* x n

    This gives a camera angular correction, then maps it to robot joints
    through the camera kinematic Jacobian.
    """
    n_cur = get_current_plane_normal_camera(features)
    n_goal = normalize_vec(goal_plane_normal_camera)

    if np.dot(n_cur, n_goal) < 0.0:
        n_cur = -n_cur

    dot_val = float(np.clip(np.dot(n_cur, n_goal), -1.0, 1.0))
    normal_angle_error_rad = float(np.arccos(dot_val))
    normal_angle_error_deg = float(np.degrees(normal_angle_error_rad))

    # Late activation gate:
    # do not use plane-normal correction while centroid is still far away.
    ex_abs = abs(float(features["cx"] - CX_DES))
    ey_abs = abs(float(features["cy"] - CY_DES))
    max_axis_err = max(ex_abs, ey_abs)

    eta_err = float(features.get("eta_error_norm", 0.0))
    axis_ratio_current = float(features.get("axis_ratio", 1.0))

    plane_shape_active = (
        max_axis_err <= PLANE_NORMAL_ACTIVE_MAX_AXIS_ERR_PX
        and (
            eta_err >= PLANE_NORMAL_ACTIVE_ETA_ERR
            or axis_ratio_current >= PLANE_NORMAL_ACTIVE_AXIS_RATIO
        )
    )

    # Sign flipped compared with v7:
    # v7 increased normal error during the trajectory, so use n_cur x n_goal.
    axis_cam = np.cross(n_cur, n_goal)
    axis_norm = float(np.linalg.norm(axis_cam))

    if (
        not plane_shape_active
        or normal_angle_error_rad < PLANE_NORMAL_DEADBAND_RAD
        or axis_norm < 1e-12
    ):
        omega_shape_cam = np.zeros(3, dtype=float)
    else:
        axis_cam = axis_cam / axis_norm
        omega_mag = min(K_PLANE_NORMAL * normal_angle_error_rad, MAX_PLANE_NORMAL_OMEGA_RAD)
        omega_shape_cam = omega_mag * axis_cam

    J_cam_world, geom = get_camera_world_jacobian(robot, world)

    # Convert camera-frame angular velocity to world-frame angular velocity.
    omega_shape_world = geom["camera_R_wc"] @ omega_shape_cam

    desired_twist = np.zeros(6, dtype=float)
    desired_twist[3:] = omega_shape_world

    q_shape_raw = damped_pinv(J_cam_world, DAMPING_PLANE_NORMAL) @ desired_twist
    q_shape = scale_joint_step(q_shape_raw, MAX_PLANE_NORMAL_JOINT_STEP_RAD)

    actual_twist = J_cam_world @ q_shape

    return q_shape, q_shape_raw, actual_twist, {
        "n_cur_x": float(n_cur[0]),
        "n_cur_y": float(n_cur[1]),
        "n_cur_z": float(n_cur[2]),
        "n_goal_x": float(n_goal[0]),
        "n_goal_y": float(n_goal[1]),
        "n_goal_z": float(n_goal[2]),
        "normal_angle_error_rad": normal_angle_error_rad,
        "normal_angle_error_deg": normal_angle_error_deg,
        "plane_shape_active": bool(plane_shape_active),
        "max_axis_err_for_plane_shape": float(max_axis_err),
        "omega_shape_cam_x": float(omega_shape_cam[0]),
        "omega_shape_cam_y": float(omega_shape_cam[1]),
        "omega_shape_cam_z": float(omega_shape_cam[2]),
        "omega_shape_world_x": float(omega_shape_world[0]),
        "omega_shape_world_y": float(omega_shape_world[1]),
        "omega_shape_world_z": float(omega_shape_world[2]),
        "shape_actual_wx": float(actual_twist[3]),
        "shape_actual_wy": float(actual_twist[4]),
        "shape_actual_wz": float(actual_twist[5]),
    }


# =============================================================================
# USD transform helpers
# =============================================================================
def get_world_transform(stage, prim_path):
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Invalid prim path: {prim_path}")

    xform = UsdGeom.Xformable(prim)
    mat = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    arr = np.array(mat, dtype=float)

    pos = np.array([arr[3, 0], arr[3, 1], arr[3, 2]], dtype=float)
    R = np.array(arr[:3, :3], dtype=float)

    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt

    return pos, R


def get_camera_geometry(world):
    stage = world.stage

    cam_pos, cam_R_wc = get_world_transform(stage, CAMERA_PATH)
    ee_pos, ee_R_we = get_world_transform(stage, EE_LINK_PATH)

    r_world = cam_pos - ee_pos

    return {
        "camera_pos_world": cam_pos,
        "camera_R_wc": cam_R_wc,
        "ee_pos_world": ee_pos,
        "ee_R_we": ee_R_we,
        "r_world": r_world,
        "cam_x_world": cam_R_wc[:, 0],
        "cam_y_world": cam_R_wc[:, 1],
        "cam_z_world": cam_R_wc[:, 2],
    }


# =============================================================================
# Robot Jacobian helpers
# =============================================================================
def get_camera_world_jacobian(robot, world):
    jac = robot._articulation_view.get_jacobians()

    if jac.ndim != 4:
        raise RuntimeError(f"Unexpected Jacobian shape: {jac.shape}")

    ee_jac_index = 6
    ur10_slice = slice(0, 6)

    J_ee_world = np.array(jac[0, ee_jac_index, :, ur10_slice], dtype=float)

    geom = get_camera_geometry(world)
    r_world = geom["r_world"]

    A_offset = np.eye(6, dtype=float)
    A_offset[:3, 3:] = -skew(r_world)

    J_cam_world = A_offset @ J_ee_world

    return J_cam_world, geom


def compute_camera_minus_z_approach_step(robot, world, distance_m):
    if abs(distance_m) < 1e-12:
        q_zero = np.zeros(6, dtype=float)
        J_cam_world, geom = get_camera_world_jacobian(robot, world)
        predicted_twist = np.zeros(6, dtype=float)
        return q_zero, q_zero, predicted_twist, geom

    J_cam_world, geom = get_camera_world_jacobian(robot, world)

    cam_z_world = geom["cam_z_world"]
    approach_axis_world = -cam_z_world
    approach_axis_world = approach_axis_world / max(np.linalg.norm(approach_axis_world), 1e-12)

    desired_twist = np.zeros(6, dtype=float)
    desired_twist[:3] = distance_m * approach_axis_world
    desired_twist[3:] = 0.0

    q_step_raw = damped_pinv(J_cam_world, DAMPING_CART) @ desired_twist
    q_step = scale_joint_step(q_step_raw, MAX_APPROACH_JOINT_STEP_RAD)

    predicted_twist = J_cam_world @ q_step

    return q_step, q_step_raw, predicted_twist, geom


# =============================================================================
# Controller parts
# =============================================================================

def adaptive_gain(abs_err_px):
    """
    Error-dependent gain for each image axis.

    Small error  -> low gain / no correction near deadband.
    Large error  -> high gain.

    This prevents sample-specific behavior such as always favoring horizontal correction.
    """
    abs_err_px = float(abs_err_px)

    r = (abs_err_px - ADAPTIVE_GAIN_LOW_ERR_PX) / max(
        ADAPTIVE_GAIN_HIGH_ERR_PX - ADAPTIVE_GAIN_LOW_ERR_PX,
        1e-6,
    )
    r = float(np.clip(r, 0.0, 1.0))

    return float(ADAPTIVE_GAIN_MIN + r * (ADAPTIVE_GAIN_MAX - ADAPTIVE_GAIN_MIN))


def compute_wrist_centering_step(features):
    cx = float(features["cx"])
    cy = float(features["cy"])

    ex_px = cx - CX_DES
    ey_px = cy - CY_DES

    q_step = np.zeros(6, dtype=float)

    # Adaptive per-axis correction:
    # if one axis is already close, it is not forced to move.
    if abs(ex_px) > CENTER_DEADBAND_PX:
        kx = adaptive_gain(abs(ex_px))
        q_step[WRIST_2_INDEX] = -kx * ex_px / DCX_DQ_WRIST2
    else:
        kx = 0.0

    if abs(ey_px) > CENTER_DEADBAND_PX:
        ky = adaptive_gain(abs(ey_px))
        q_step[WRIST_1_INDEX] = -ky * ey_px / DCY_DQ_WRIST1
    else:
        ky = 0.0

    q_step[WRIST_2_INDEX] = float(
        np.clip(q_step[WRIST_2_INDEX], -MAX_WRIST2_STEP_RAD, MAX_WRIST2_STEP_RAD)
    )
    q_step[WRIST_1_INDEX] = float(
        np.clip(q_step[WRIST_1_INDEX], -MAX_WRIST1_STEP_RAD, MAX_WRIST1_STEP_RAD)
    )

    return q_step, ex_px, ey_px


def choose_approach_limit(features, center_err, shape_error):
    eta_err = float(shape_error["eta_error_norm"])
    axis_ratio = float(features["axis_ratio"])

    ex_abs = abs(float(features["cx"] - CX_DES))
    ey_abs = abs(float(features["cy"] - CY_DES))
    max_axis_err = max(ex_abs, ey_abs)

    margin_safe, margin_reason = approach_margin_safe(features)
    strong_margin_safe, strong_margin_reason = strong_approach_margin_safe(features)

    # Hard shape protection:
    # if projected surface becomes strongly skewed, stop approach.
    if eta_err > SHAPE_HARD_BLOCK_ERROR_NORM or axis_ratio > AXIS_RATIO_HARD_BLOCK:
        return 0.0, "shape_hard_block_center_only"

    # Directional field-of-view protection:
    # bottom is allowed to become small because the real goal is bottom-near-boundary.
    if not margin_safe:
        return 0.0, "center_only_" + margin_reason

    # Very far in either axis: tiny approach only.
    if max_axis_err > CENTER_ONLY_THRESHOLD_PX:
        return APPROACH_STEP_M_CENTER_ONLY, "tiny_approach_axis_far_but_margin_safe"

    # If either axis is still far, only weak approach.
    if max_axis_err > 180.0:
        return APPROACH_STEP_M_WEAK, "weak_approach_axis_not_centered"

    # Shape warning: approach is capped.
    if eta_err > SHAPE_BLOCK_STRONG_ERROR_NORM or axis_ratio > AXIS_RATIO_BLOCK_STRONG:
        return APPROACH_STEP_M_WEAK, "shape_blocks_medium_strong_weak_only"

    if eta_err > SHAPE_WARN_ERROR_NORM:
        return APPROACH_STEP_M_MEDIUM, "shape_warn_medium_approach"

    # Moderately off in either axis: medium approach only.
    if max_axis_err > 100.0:
        return APPROACH_STEP_M_MEDIUM, "medium_approach_axis_moderately_centered"

    # Strong approach only if directional margins are strong-safe.
    if not strong_margin_safe:
        return APPROACH_STEP_M_MEDIUM, "medium_approach_" + strong_margin_reason

    return APPROACH_STEP_M_STRONG, "strong_approach_axes_centered_shape_safe"


def compute_area_approach_step(robot, world, features, center_err, shape_error):
    e_log_area = log_area_error(features)

    approach_limit, approach_mode = choose_approach_limit(features, center_err, shape_error)

    if approach_limit <= 0.0:
        distance_m = 0.0
    else:
        distance_m = -K_AREA_APPROACH * e_log_area * approach_limit
        distance_m = float(np.clip(distance_m, -approach_limit, approach_limit))

    q_step, q_step_raw, predicted_twist, geom = compute_camera_minus_z_approach_step(
        robot=robot,
        world=world,
        distance_m=distance_m,
    )

    return q_step, q_step_raw, predicted_twist, geom, distance_m, e_log_area, approach_mode, approach_limit


def capture_features_with_moments(label, output_dir, goal_moment_features):
    features = num.capture_and_extract(label, output_dir)

    extractor_dir = output_dir / f"{label}_extractor_outputs"
    mask_path = extractor_dir / "top_surface_mask.png"
    features_csv = extractor_dir / "top_surface_features.csv"

    # capture_and_extract() prints all extractor fields, but its returned dict may
    # contain only a subset. Reload the full extractor CSV so plane_normal_x/y/z
    # are available for active plane-normal control.
    if features_csv.exists():
        df_full = pd.read_csv(features_csv)
        if len(df_full) != 1:
            raise RuntimeError(f"Expected one row in {features_csv}, got {len(df_full)}")

        full_features = df_full.iloc[0].to_dict()

        for key, value in full_features.items():
            try:
                features[key] = float(value)
            except Exception:
                features[key] = value
    else:
        raise FileNotFoundError(features_csv)

    moment_features = compute_moment_features_from_mask(mask_path)

    features.update(moment_features)

    shape_error = compute_shape_error(moment_features, goal_moment_features)
    features.update(shape_error)

    features["mask_path"] = str(mask_path)
    features["features_csv_path"] = str(features_csv)

    return features


# =============================================================================
# Main
# =============================================================================
def main():
    np.set_printoptions(precision=6, suppress=True)

    print("\n=== Decoupled Centroid-Area IBVS v8: Late Plane-Normal Shape Control — sample_0001 ===")
    print("Controller:")
    print("  centroid cx -> wrist_2")
    print("  centroid cy -> wrist_1")
    print("  area        -> gated camera_local_minus_z Cartesian approach")
    print("  shape gate  -> eta20, eta02, eta11 normalized moments")
    print("  active shape -> plane-normal alignment from RANSAC top-surface plane")
    print("\nNo numerical image-feature Jacobian. No candidate rollout search.")

    goal_moment_features = load_goal_moment_reference()
    goal_plane_normal_camera = load_goal_plane_normal_reference()

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(base.METADATA_PATH, "r") as f:
        metadata = json.load(f)

    q = np.array(metadata["current_joints"], dtype=float)

    print("\nOpening Isaac scene...")
    base.open_stage(str(base.SCENE_USD))

    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(base.SingleArticulation(prim_path=ROBOT_PATH, name="ur10"))

    world.reset()

    stage = world.stage
    base.setup_default_lighting(stage)
    base.set_cube_pose_usd(stage, metadata["current_cube_pose"])

    for _ in range(10):
        world.step(render=True)

    print("\nApplying initial joints:")
    print(q)
    apply_q(world, robot, q, n_steps=N_STEPS_INITIAL)

    rows = []

    success = False
    stop_reason = "reached max iterations"

    for it in range(MAX_ITERS + 1):
        label = f"iter_{it:03d}"
        features = capture_features_with_moments(label, OUTPUT_DIR, goal_moment_features)

        c_err = center_error_px(features)
        a_rel = area_rel_error(features)
        e_log_area = log_area_error(features)
        margin = bbox_margin_px(features)
        eta_err = float(features["eta_error_norm"])
        axis_ratio = float(features["axis_ratio"])

        seg_valid, seg_reason = is_segmentation_valid(features)

        print(
            f"iter {it:03d}: "
            f"cx={features['cx']:.1f}, cy={features['cy']:.1f}, area={features['area']:.1f}, "
            f"center_err={c_err:.2f}, log_area_err={e_log_area:+.3f}, "
            f"eta_err={eta_err:.5f}, axis_ratio={axis_ratio:.3f}, "
            f"margin={margin:.1f}, seg={seg_reason}"
        )

        row = {
            "iter": it,
            "cx": float(features["cx"]),
            "cy": float(features["cy"]),
            "area": float(features["area"]),
            "theta": float(features["theta"]),
            "bbox_x": float(features["bbox_x"]),
            "bbox_y": float(features["bbox_y"]),
            "bbox_w": float(features["bbox_w"]),
            "bbox_h": float(features["bbox_h"]),
            "solidity": float(features.get("solidity", np.nan)),
            "extent": float(features.get("extent", np.nan)),
            "bbox_margin_px": margin,
            "bbox_margin_left_px": bbox_margins_px(features)["left"],
            "bbox_margin_right_px": bbox_margins_px(features)["right"],
            "bbox_margin_top_px": bbox_margins_px(features)["top"],
            "bbox_margin_bottom_px": bbox_margins_px(features)["bottom"],
            "segmentation_valid": bool(seg_valid),
            "segmentation_reason": seg_reason,
            "center_err_px": c_err,
            "area_rel_err": a_rel,
            "log_area_err": e_log_area,
            "moment_area_m00": float(features["moment_area_m00"]),
            "moment_cx": float(features["moment_cx"]),
            "moment_cy": float(features["moment_cy"]),
            "eta20": float(features["eta20"]),
            "eta02": float(features["eta02"]),
            "eta11": float(features["eta11"]),
            "eta20_error": float(features["eta20_error"]),
            "eta02_error": float(features["eta02_error"]),
            "eta11_error": float(features["eta11_error"]),
            "eta_error_norm": eta_err,
            "axis_ratio": axis_ratio,
            "axis_ratio_error": float(features["axis_ratio_error"]),
            "theta_moment_deg": float(features["theta_moment_deg"]),
            "theta_moment_error_deg": float(features["theta_moment_error_deg"]),
            "shape_norm_eta": float(features["shape_norm_eta"]),
            "q0": float(q[0]),
            "q1": float(q[1]),
            "q2": float(q[2]),
            "q3": float(q[3]),
            "q4": float(q[4]),
            "q5": float(q[5]),
            "mask_path": features["mask_path"],
        }

        if not seg_valid:
            stop_reason = f"segmentation safety stop at iteration {it}: {seg_reason}"
            rows.append(row)
            break

        if c_err <= CENTER_TOL_PX and abs(a_rel) <= AREA_REL_TOL and eta_err <= SHAPE_TOL_ERROR_NORM:
            success = True
            stop_reason = "center, area, and shape tolerances reached"
            rows.append(row)
            break

        if it >= MAX_ITERS:
            rows.append(row)
            break

        q_wrist, ex_px, ey_px = compute_wrist_centering_step(features)

        # Shape-aware centering:
        # wrist centering itself changes camera orientation, so if the projected
        # top surface is already becoming skewed, reduce wrist correction speed.
        shape_wrist_scale = 1.0
        if eta_err > SHAPE_HARD_BLOCK_ERROR_NORM or axis_ratio > AXIS_RATIO_HARD_BLOCK:
            shape_wrist_scale = 0.25
        elif eta_err > SHAPE_BLOCK_STRONG_ERROR_NORM or axis_ratio > AXIS_RATIO_BLOCK_STRONG:
            shape_wrist_scale = 0.50
        elif eta_err > SHAPE_WARN_ERROR_NORM:
            shape_wrist_scale = 0.75

        q_wrist = q_wrist * shape_wrist_scale

        q_area, q_area_raw, predicted_twist, geom, distance_m, area_log_err_for_cmd, approach_mode, approach_limit = (
            compute_area_approach_step(
                robot=robot,
                world=world,
                features=features,
                center_err=c_err,
                shape_error={
                    "eta_error_norm": eta_err,
                    "axis_ratio": axis_ratio,
                },
            )
        )

        try:
            print("          computing active plane-normal shape step...", flush=True)

            q_shape, q_shape_raw, shape_actual_twist, normal_info = compute_plane_normal_shape_step(
                robot=robot,
                world=world,
                features=features,
                goal_plane_normal_camera=goal_plane_normal_camera,
            )

            print(
                "          shape step ok: "
                f"normal_err={normal_info['normal_angle_error_deg']:.3f} deg, "
                f"omega_cam=[{normal_info['omega_shape_cam_x']:+.5f}, "
                f"{normal_info['omega_shape_cam_y']:+.5f}, "
                f"{normal_info['omega_shape_cam_z']:+.5f}], "
                f"max|q_shape|={np.max(np.abs(q_shape)):.5f}",
                flush=True,
            )

        except Exception as exc:
            import traceback

            print("\n!!! Plane-normal shape step failed !!!", flush=True)
            print(f"Exception type: {type(exc).__name__}", flush=True)
            print(f"Exception message: {exc}", flush=True)
            traceback.print_exc()

            # Fall back to zero shape correction so the rest of the controller can still run.
            q_shape = np.zeros(6, dtype=float)
            q_shape_raw = np.zeros(6, dtype=float)
            shape_actual_twist = np.zeros(6, dtype=float)
            normal_info = {
                "normal_angle_error_deg": float("nan"),
                "normal_angle_error_rad": float("nan"),
                "plane_shape_active": False,
                "max_axis_err_for_plane_shape": float("nan"),
                "n_cur_x": float("nan"),
                "n_cur_y": float("nan"),
                "n_cur_z": float("nan"),
                "n_goal_x": float(goal_plane_normal_camera[0]),
                "n_goal_y": float(goal_plane_normal_camera[1]),
                "n_goal_z": float(goal_plane_normal_camera[2]),
                "omega_shape_cam_x": 0.0,
                "omega_shape_cam_y": 0.0,
                "omega_shape_cam_z": 0.0,
                "omega_shape_world_x": 0.0,
                "omega_shape_world_y": 0.0,
                "omega_shape_world_z": 0.0,
                "shape_actual_wx": 0.0,
                "shape_actual_wy": 0.0,
                "shape_actual_wz": 0.0,
            }

        q_step_raw_combined = q_wrist + q_area + q_shape
        q_step = scale_joint_step(q_step_raw_combined, MAX_TOTAL_JOINT_STEP_RAD)

        q_next = q + q_step

        row.update(
            {
                "ex_px": float(ex_px),
                "ey_px": float(ey_px),

                "shape_wrist_scale": float(shape_wrist_scale),
                "wrist_step_q3": float(q_wrist[3]),
                "wrist_step_q4": float(q_wrist[4]),

                "approach_mode": approach_mode,
                "approach_limit_m": float(approach_limit),
                "approach_distance_m": float(distance_m),

                "normal_angle_error_deg": float(normal_info["normal_angle_error_deg"]),
                "normal_angle_error_rad": float(normal_info["normal_angle_error_rad"]),
                "plane_shape_active": bool(normal_info["plane_shape_active"]),
                "max_axis_err_for_plane_shape": float(normal_info["max_axis_err_for_plane_shape"]),
                "n_cur_x": float(normal_info["n_cur_x"]),
                "n_cur_y": float(normal_info["n_cur_y"]),
                "n_cur_z": float(normal_info["n_cur_z"]),
                "n_goal_x": float(normal_info["n_goal_x"]),
                "n_goal_y": float(normal_info["n_goal_y"]),
                "n_goal_z": float(normal_info["n_goal_z"]),
                "omega_shape_cam_x": float(normal_info["omega_shape_cam_x"]),
                "omega_shape_cam_y": float(normal_info["omega_shape_cam_y"]),
                "omega_shape_cam_z": float(normal_info["omega_shape_cam_z"]),
                "shape_step_q0": float(q_shape[0]),
                "shape_step_q1": float(q_shape[1]),
                "shape_step_q2": float(q_shape[2]),
                "shape_step_q3": float(q_shape[3]),
                "shape_step_q4": float(q_shape[4]),
                "shape_step_q5": float(q_shape[5]),

                "area_step_q0": float(q_area[0]),
                "area_step_q1": float(q_area[1]),
                "area_step_q2": float(q_area[2]),
                "area_step_q3": float(q_area[3]),
                "area_step_q4": float(q_area[4]),
                "area_step_q5": float(q_area[5]),

                "applied_q_step0": float(q_step[0]),
                "applied_q_step1": float(q_step[1]),
                "applied_q_step2": float(q_step[2]),
                "applied_q_step3": float(q_step[3]),
                "applied_q_step4": float(q_step[4]),
                "applied_q_step5": float(q_step[5]),
                "max_abs_applied_q_step": float(np.max(np.abs(q_step))),

                "pred_vx": float(predicted_twist[0]),
                "pred_vy": float(predicted_twist[1]),
                "pred_vz": float(predicted_twist[2]),
                "pred_wx": float(predicted_twist[3]),
                "pred_wy": float(predicted_twist[4]),
                "pred_wz": float(predicted_twist[5]),

                "camera_pos_x": float(geom["camera_pos_world"][0]),
                "camera_pos_y": float(geom["camera_pos_world"][1]),
                "camera_pos_z": float(geom["camera_pos_world"][2]),
                "cam_z_world_x": float(geom["cam_z_world"][0]),
                "cam_z_world_y": float(geom["cam_z_world"][1]),
                "cam_z_world_z": float(geom["cam_z_world"][2]),
            }
        )

        rows.append(row)

        print(
            f"          step: "
            f"dq3={q_wrist[3]:+.5f}, dq4={q_wrist[4]:+.5f}, "
            f"mode={approach_mode}, "
            f"approach_limit={approach_limit:.4f} m, "
            f"approach_dist={distance_m:+.4f} m, "
            f"max|dq|={np.max(np.abs(q_step)):.5f}"
        )

        q = q_next
        apply_q(world, robot, q, n_steps=N_STEPS_COMMAND)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "decoupled_ibvs_log.csv", index=False)

    initial = rows[0]
    final = rows[-1]

    summary = {
        "sample_id": "sample_0001",
        "controller": "decoupled_centroid_area_ibvs_v8_late_plane_normal_control",
        "description": {
            "centroid_horizontal": "wrist_2 using measured slope dcx/dq=+100 px/rad",
            "centroid_vertical": "wrist_1 using measured slope dcy/dq=-150 px/rad",
            "area": "camera_local_minus_z Cartesian approach using robot kinematic Jacobian",
            "shape_gate": "normalized central moments eta20, eta02, eta11 compared to saved Dataset A-v2 goal mask",
            "image_feature_jacobian": "not used",
            "candidate_rollout_search": "not used",
        },
        "success": bool(success),
        "stop_reason": stop_reason,
        "max_iters": MAX_ITERS,
        "num_logged_iterations": len(rows),
        "settings": {
            "cx_des": CX_DES,
            "cy_des": CY_DES,
            "area_des": AREA_DES,
            "MAX_ITERS": MAX_ITERS,
            "K_CX": K_CX,
            "K_CY": K_CY,
            "CENTER_DEADBAND_PX": CENTER_DEADBAND_PX,
            "ADAPTIVE_GAIN_LOW_ERR_PX": ADAPTIVE_GAIN_LOW_ERR_PX,
            "ADAPTIVE_GAIN_HIGH_ERR_PX": ADAPTIVE_GAIN_HIGH_ERR_PX,
            "ADAPTIVE_GAIN_MIN": ADAPTIVE_GAIN_MIN,
            "ADAPTIVE_GAIN_MAX": ADAPTIVE_GAIN_MAX,
            "MAX_WRIST1_STEP_RAD": MAX_WRIST1_STEP_RAD,
            "MAX_WRIST2_STEP_RAD": MAX_WRIST2_STEP_RAD,
            "MAX_WRIST_STEP_RAD": MAX_WRIST_STEP_RAD,
            "CENTER_ONLY_THRESHOLD_PX": CENTER_ONLY_THRESHOLD_PX,
            "SLOW_APPROACH_THRESHOLD_PX": SLOW_APPROACH_THRESHOLD_PX,
            "SAFE_MARGIN_FOR_APPROACH_PX": SAFE_MARGIN_FOR_APPROACH_PX,
            "SAFE_MARGIN_FOR_STRONG_APPROACH_PX": SAFE_MARGIN_FOR_STRONG_APPROACH_PX,
            "MIN_LEFT_MARGIN_APPROACH_PX": MIN_LEFT_MARGIN_APPROACH_PX,
            "MIN_RIGHT_MARGIN_APPROACH_PX": MIN_RIGHT_MARGIN_APPROACH_PX,
            "MIN_TOP_MARGIN_APPROACH_PX": MIN_TOP_MARGIN_APPROACH_PX,
            "MIN_BOTTOM_MARGIN_APPROACH_PX": MIN_BOTTOM_MARGIN_APPROACH_PX,
            "MIN_LEFT_MARGIN_STRONG_PX": MIN_LEFT_MARGIN_STRONG_PX,
            "MIN_RIGHT_MARGIN_STRONG_PX": MIN_RIGHT_MARGIN_STRONG_PX,
            "MIN_TOP_MARGIN_STRONG_PX": MIN_TOP_MARGIN_STRONG_PX,
            "MIN_BOTTOM_MARGIN_STRONG_PX": MIN_BOTTOM_MARGIN_STRONG_PX,
            "APPROACH_STEP_M_CENTER_ONLY": APPROACH_STEP_M_CENTER_ONLY,
            "APPROACH_STEP_M_WEAK": APPROACH_STEP_M_WEAK,
            "APPROACH_STEP_M_MEDIUM": APPROACH_STEP_M_MEDIUM,
            "APPROACH_STEP_M_STRONG": APPROACH_STEP_M_STRONG,
            "SHAPE_WARN_ERROR_NORM": SHAPE_WARN_ERROR_NORM,
            "SHAPE_BLOCK_STRONG_ERROR_NORM": SHAPE_BLOCK_STRONG_ERROR_NORM,
            "SHAPE_HARD_BLOCK_ERROR_NORM": SHAPE_HARD_BLOCK_ERROR_NORM,
            "AXIS_RATIO_BLOCK_STRONG": AXIS_RATIO_BLOCK_STRONG,
            "AXIS_RATIO_HARD_BLOCK": AXIS_RATIO_HARD_BLOCK,
            "MAX_APPROACH_JOINT_STEP_RAD": MAX_APPROACH_JOINT_STEP_RAD,
            "MAX_TOTAL_JOINT_STEP_RAD": MAX_TOTAL_JOINT_STEP_RAD,
            "PLANE_NORMAL_DEADBAND_RAD": float(PLANE_NORMAL_DEADBAND_RAD),
            "K_PLANE_NORMAL": K_PLANE_NORMAL,
            "MAX_PLANE_NORMAL_OMEGA_RAD": MAX_PLANE_NORMAL_OMEGA_RAD,
            "MAX_PLANE_NORMAL_JOINT_STEP_RAD": MAX_PLANE_NORMAL_JOINT_STEP_RAD,
            "DAMPING_PLANE_NORMAL": DAMPING_PLANE_NORMAL,
            "PLANE_NORMAL_ACTIVE_MAX_AXIS_ERR_PX": PLANE_NORMAL_ACTIVE_MAX_AXIS_ERR_PX,
            "PLANE_NORMAL_ACTIVE_ETA_ERR": PLANE_NORMAL_ACTIVE_ETA_ERR,
            "PLANE_NORMAL_ACTIVE_AXIS_RATIO": PLANE_NORMAL_ACTIVE_AXIS_RATIO,
        },
        "goal_moment_reference": {
            "goal_mask": str(DATASET_GOAL_MASK),
            "eta20": goal_moment_features["eta20"],
            "eta02": goal_moment_features["eta02"],
            "eta11": goal_moment_features["eta11"],
            "axis_ratio": goal_moment_features["axis_ratio"],
            "theta_moment_deg": goal_moment_features["theta_moment_deg"],
        },
        "goal_plane_normal_reference": {
            "plane_normal_x": float(goal_plane_normal_camera[0]),
            "plane_normal_y": float(goal_plane_normal_camera[1]),
            "plane_normal_z": float(goal_plane_normal_camera[2]),
        },
        "initial_features": {
            "cx": initial["cx"],
            "cy": initial["cy"],
            "area": initial["area"],
            "center_err_px": initial["center_err_px"],
            "log_area_err": initial["log_area_err"],
            "eta_error_norm": initial["eta_error_norm"],
            "axis_ratio": initial["axis_ratio"],
            "bbox_margin_px": initial["bbox_margin_px"],
            "normal_angle_error_deg": initial.get("normal_angle_error_deg", None),
        },
        "final_features": {
            "cx": final["cx"],
            "cy": final["cy"],
            "area": final["area"],
            "center_err_px": final["center_err_px"],
            "log_area_err": final["log_area_err"],
            "eta_error_norm": final["eta_error_norm"],
            "axis_ratio": final["axis_ratio"],
            "bbox_margin_px": final["bbox_margin_px"],
            "normal_angle_error_deg": final.get("normal_angle_error_deg", None),
        },
        "improvements": {
            "center_err_reduction_px": float(initial["center_err_px"] - final["center_err_px"]),
            "area_gain_px2": float(final["area"] - initial["area"]),
            "log_area_error_reduction": float(abs(initial["log_area_err"]) - abs(final["log_area_err"])),
            "eta_error_change": float(final["eta_error_norm"] - initial["eta_error_norm"]),
            "axis_ratio_change": float(final["axis_ratio"] - initial["axis_ratio"]),
            "bbox_margin_change_px": float(final["bbox_margin_px"] - initial["bbox_margin_px"]),
        },
        "outputs": {
            "log_csv": str(OUTPUT_DIR / "decoupled_ibvs_log.csv"),
        },
    }

    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))

    print("\nSaved:")
    print(OUTPUT_DIR / "summary.json")
    print(OUTPUT_DIR / "decoupled_ibvs_log.csv")
    print("\n=== Complete ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        base.simulation_app.close()
