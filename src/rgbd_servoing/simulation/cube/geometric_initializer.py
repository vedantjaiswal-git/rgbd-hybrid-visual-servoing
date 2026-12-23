#!/usr/bin/env python3
"""
Dataset-calibrated open-loop geometric initializer for sample_0001.

This script is intentionally a single-sample diagnostic/run script.
It does not modify existing runners and does not run closed-loop IBVS.

Pipeline:
  current RGB-D top surface estimate
  -> dataset-calibrated object-to-camera goal transform with dimension-aware
     square/rectangular top symmetry
  -> desired EE pose via measured EE-to-camera transform
  -> Lula IK
  -> temporary actual-state RGB-D capture
  -> finalized top-surface feature extraction
  -> handoff metrics and selected candidate artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np


THESIS_WS = Path.home() / "thesis_ws"
SCRIPTS_DIR = THESIS_WS / "src/rgbd_servoing/simulation/cube"
ISAAC_SCRIPTS_DIR = THESIS_WS / "src/rgbd_servoing/perception"
for path in (SCRIPTS_DIR, ISAAC_SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from simulation_features import extract_top_surface_features  # noqa: E402
from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (  # noqa: E402
    generated_goal_candidate_metrics,
    generated_goal_handoff_selection_components,
    grasp_coupled_top_T_tcp_orientation,
    solve_visual_goal,
)
from rgbd_servoing.simulation.cube.utils.runtime_object_geometry import (  # noqa: E402
    configure_runtime_object_geometry,
)


SAMPLE_DIR = THESIS_WS / "dataset/dataset_A_clean_cuboid_v2/sample_0001"
OUTPUT_DIR = THESIS_WS / "ibvs/dataset_A_v2/outputs/geometric_open_loop_initializer_sample_0001"

ROBOT_PATH = "/World/ur10"
BASE_LINK_PATH = "/World/ur10/base_link"
EE_PATH = "/World/ur10/ee_link"
EE_FRAME_NAME = "ee_link"
CUBE_PATH = "/World/object_cube"
RESOLUTION = (1280, 720)

FX = 606.32611084
FY = 606.06768799
CX0 = 636.87774658
CY0 = 366.11541748

S_CV_TO_ISAAC = np.diag([1.0, -1.0, -1.0])

# Camera-frame convention selected by diagnose_geometric_motion_analysis_sample_0001.py
# Reprojection validation on current/alpha075/goal/best-geometric gave:
#   usd_prim | R_delta__flip_yz_posx_negy_negz
#   mean reprojection error ~= 2.27 px, max ~= 4.22 px, positive depth 4/4.
# Convention:
#   p_selected = diag([1,-1,-1]) @ (R_usd_cam @ (p_world - p_cam_world))
# This is intentionally different from the earlier OpenCV/Isaac transform used in
# the analytical IBVS code.  Here it is used only for geometric target generation
# and reprojection diagnostics in this open-loop initializer.
SELECTED_CAMERA_FLIP = np.diag([1.0, -1.0, -1.0])
SELECTED_CAMERA_CONVENTION = "usd_prim|R_delta__flip_yz_posx_negy_negz"

DEFAULT_OBJECT_DIMENSIONS_M = (0.10, 0.10, 0.10)
VERIFIED_TASK_GOAL_JSON = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs/task_coupled_visual_pregrasp_goal_evaluation"
    / "preferred_task_and_visual_goal.json"
)

R_OBJ_CAM_CALIB = np.array(
    [
        [0.999494849, 0.013872777, -0.028593598],
        [-0.014098766, 0.999870827, -0.007717075],
        [0.028482848, 0.008116311, 0.999561330],
    ],
    dtype=np.float64,
)

TRANSLATION_VARIANTS = [
    ("B_centered", np.array([0.0, 0.0, 0.232324], dtype=np.float64)),
    ("A_offset", np.array([0.000651, -0.034831, 0.232324], dtype=np.float64)),
]

SQUARE_YAW_VARIANTS_DEG = [0.0, 90.0, 180.0, 270.0]
RECTANGLE_YAW_VARIANTS_DEG = [0.0, 180.0]
SQUARE_DIMENSION_TOLERANCE_M = 1e-4
POSITION_ALPHAS = [0.25, 0.40, 0.55, 0.70, 0.85, 1.00]
APPROACH_TARGET_DISTANCES_M = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.32, 0.30, 0.28, 0.25]
CENTERED_TOP_DEPTHS_M = [0.45, 0.40, 0.36, 0.32, 0.30, 0.28, 0.26]

ORIENTATION_MODES = [
    ("calibrated_full", 1.0),
    ("keep_current_camera_R", 0.0),
    ("partial_slerp_R", 0.25),
    ("partial_slerp_R", 0.50),
    ("partial_slerp_R", 0.75),
]

EXPECTED_TOP_CENTER_DISTANCE_M = 0.192187
GOAL_DEPENDENCY_MODE = "initial_state_only"
ANALYTICAL_GOAL_SOURCE = "generated_geometry_grasp_goal"
ANALYTICAL_GOAL_MARGIN_PX = 10.0
ANALYTICAL_BASIN_MIN_AREA_PX = 18000.0

HANDOFF_MAX_CENTER_ERR_PX = 300.0
HANDOFF_MIN_AREA_PX = 25000.0
HANDOFF_MAX_AREA_PX = 120000.0
HANDOFF_MIN_BBOX_MARGIN_PX = 10.0
HANDOFF_MAX_L_COND = 100.0
HANDOFF_MIN_CENTER_BORDER_PX = 10.0
MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M = 0.05
MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG = 2.0

CORNER_DEPTH_WINDOW = 8
CORNER_MIN_DEPTH = 0.05
CORNER_MAX_DEPTH = 5.0


def log(msg: str = "") -> None:
    print(msg, flush=True)


def safe_float(value, default: float = math.nan) -> float:
    try:
        x = float(value)
    except Exception:
        return default
    return x if math.isfinite(x) else default


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def object_dimensions_from_metadata(meta: dict) -> tuple[float, float, float]:
    """Return length, width, height without requiring recorded goal metadata."""
    raw = meta.get("object_dimensions_m")
    if isinstance(raw, dict):
        values = (
            raw.get("length", raw.get("x")),
            raw.get("width", raw.get("y")),
            raw.get("height", raw.get("z")),
        )
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        values = tuple(raw)
    elif raw is None:
        values = DEFAULT_OBJECT_DIMENSIONS_M
    else:
        raise ValueError("object_dimensions_m must be [length,width,height] or a mapping")
    dimensions = tuple(float(value) for value in values)
    if not all(math.isfinite(value) and value > 0.0 for value in dimensions):
        raise ValueError(f"Invalid object_dimensions_m: {raw}")
    return dimensions


def object_top_symmetry_from_dimensions(
    object_dimensions_m: tuple[float, float, float],
) -> dict:
    length_m, width_m, _height_m = object_dimensions_m
    aspect_ratio = max(length_m, width_m) / min(length_m, width_m)
    square = abs(length_m - width_m) <= SQUARE_DIMENSION_TOLERANCE_M
    return {
        "object_top_symmetry": "square_d4" if square else "rectangle_c2",
        "object_top_aspect_ratio": float(aspect_ratio),
        "yaw_variants_deg_used": list(
            SQUARE_YAW_VARIANTS_DEG if square else RECTANGLE_YAW_VARIANTS_DEG
        ),
        "square_dimension_tolerance_m": SQUARE_DIMENSION_TOLERANCE_M,
    }


def initial_state_metadata_view(meta: dict) -> dict:
    """Validate and isolate metadata needed by the deployable initializer."""
    current_q = np.asarray(meta["current_joints"], dtype=np.float64).reshape(6)
    current_pose = meta["current_cube_pose"]
    for key in ("x", "y", "z", "rot_z_deg"):
        if not math.isfinite(float(current_pose[key])):
            raise ValueError(f"Non-finite current_cube_pose.{key}")
    return {
        "scene_path": str(meta["scene_path"]),
        "camera_path": str(meta["camera_path"]),
        "current_joints": current_q,
        "current_cube_pose": current_pose,
        "object_dimensions_m": object_dimensions_from_metadata(meta),
        "goal_joints_available": "goal_joints" in meta,
        "goal_features_available": isinstance(meta.get("goal_features"), dict),
    }


def run_initial_state_metadata_self_test() -> None:
    minimal = {
        "scene_path": "/tmp/scene.usd",
        "camera_path": "/World/robot/camera",
        "current_joints": [0.0] * 6,
        "current_cube_pose": {"x": 0.8, "y": 0.0, "z": 0.74, "rot_z_deg": 25.0},
        "object_dimensions_m": [0.12, 0.05, 0.04],
    }
    view = initial_state_metadata_view(minimal)
    assert view["current_joints"].shape == (6,)
    assert view["object_dimensions_m"] == (0.12, 0.05, 0.04)
    assert view["goal_joints_available"] is False
    assert view["goal_features_available"] is False


def load_verified_task_camera_optical(path: Path) -> np.ndarray:
    payload = read_json(path)
    matrix = np.asarray(payload["visual_top_T_camera_optical"], dtype=np.float64)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"Invalid visual_top_T_camera_optical: {path}")
    return matrix


def build_generated_analytical_goal(
    meta: dict,
    object_dimensions_m: tuple[float, float, float],
) -> dict:
    """Build the same initial-state-only grasp goal used by the analytical runner."""
    payload = read_json(VERIFIED_TASK_GOAL_JSON)
    length_m, width_m, height_m = object_dimensions_m
    tcp_T_camera_optical = np.asarray(
        meta.get(
            "tcp_T_camera_optical",
            payload["fixed_tcp_T_camera_optical"],
        ),
        dtype=np.float64,
    )
    square_baseline_orientation = np.asarray(
        payload["final_top_T_tcp"], dtype=np.float64
    )[:3, :3]
    goal_orientation, orientation_diagnostics = (
        grasp_coupled_top_T_tcp_orientation(
            width_m=width_m,
            length_m=length_m,
            square_baseline_top_T_tcp_orientation=square_baseline_orientation,
            tcp_T_camera_optical=tcp_T_camera_optical,
        )
    )
    result = solve_visual_goal(
        width_m=width_m,
        length_m=length_m,
        top_T_tcp_orientation=goal_orientation,
        tcp_T_camera_optical=tcp_T_camera_optical,
        intrinsics={"fx": FX, "fy": FY, "cx": CX0, "cy": CY0},
        image_width=RESOLUTION[0],
        image_height=RESOLUTION[1],
        min_tcp_height_m=0.250,
        max_tcp_height_m=0.600,
        required_margin_px=ANALYTICAL_GOAL_MARGIN_PX,
        minimum_corner_depth_m=0.18,
        maximum_bbox_area_ratio=0.80,
        height_step_m=0.005,
        binary_refinement=True,
        refinement_tolerance_m=0.0001,
    )
    if not bool(result.get("success")):
        raise RuntimeError(
            "Generated analytical goal failed: "
            f"{result.get('failure_reason')} / {result.get('failure_detail')}"
        )
    corners = np.asarray(result["desired_ordered_corners_uv"], dtype=np.float64)
    return {
        "analytical_goal_source": ANALYTICAL_GOAL_SOURCE,
        "generated_goal_centroid_uv": np.mean(corners, axis=0),
        "generated_goal_corners_uv": corners,
        "generated_goal_dimensions": {
            "length_m": float(length_m),
            "width_m": float(width_m),
            "height_m": float(height_m),
        },
        "generated_goal_symmetry": orientation_diagnostics["object_top_symmetry"],
        "generated_goal_top_T_camera_optical": np.asarray(
            result["top_T_camera_optical_visual"], dtype=np.float64
        ),
        "generated_goal_selected_tcp_height_m": float(
            result["selected_tcp_height_m"]
        ),
        "generated_goal_orientation_diagnostics": orientation_diagnostics,
    }


def read_one_row_csv(path: Path) -> dict:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one row in {path}, got {len(rows)}")
    return dict(rows[0])


def find_first(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def load_rgb(sample_dir: Path) -> tuple[np.ndarray, Path]:
    path = find_first(
        [
            sample_dir / "current_rgb.png",
            sample_dir / "current.png",
            sample_dir / "rgb.png",
            sample_dir / "current_pose_reference_rgb.png",
        ]
    )
    if path is None:
        raise FileNotFoundError("Could not find current RGB image for sample_0001")
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"Failed to load RGB image: {path}")
    return rgb, path


def load_depth(sample_dir: Path) -> tuple[np.ndarray, Path]:
    path = find_first(
        [
            sample_dir / "current_depth.npy",
            sample_dir / "depth.npy",
            sample_dir / "current_pose_reference_depth.npy",
        ]
    )
    if path is None:
        raise FileNotFoundError("Could not find current depth .npy for sample_0001")
    depth = np.load(str(path))
    depth = np.squeeze(depth).astype(np.float64)
    if depth.ndim != 2:
        raise RuntimeError(f"Expected 2D depth, got {depth.shape}: {path}")
    finite = depth[np.isfinite(depth)]
    if finite.size and float(np.nanmedian(finite)) > 10.0:
        depth = depth / 1000.0
    return depth, path


def load_mask(sample_dir: Path) -> tuple[np.ndarray, Path]:
    path = find_first(
        [
            sample_dir / "current_extractor_outputs/top_surface_mask.png",
            sample_dir / "current_pose_reference_extractor_outputs/top_surface_mask.png",
            sample_dir / "top_surface_mask.png",
            sample_dir / "current_mask.png",
            sample_dir / "mask.png",
        ]
    )
    if path is None:
        raise FileNotFoundError("Could not find current top-surface mask for sample_0001")
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Failed to load mask: {path}")
    return (mask > 0).astype(np.uint8), path


def load_feature_row(sample_dir: Path, prefix: str, meta: dict) -> dict:
    key = f"{prefix}_features"
    if isinstance(meta.get(key), dict):
        return dict(meta[key])
    path = find_first(
        [
            sample_dir / f"{prefix}_extractor_outputs/top_surface_features.csv",
            sample_dir / f"{prefix}_features.csv",
        ]
    )
    if path is None:
        return {}
    return read_one_row_csv(path)


def bbox_margin_from_features(features: dict, width: int = 1280, height: int = 720) -> float:
    x = safe_float(features.get("bbox_x"))
    y = safe_float(features.get("bbox_y"))
    w = safe_float(features.get("bbox_w"))
    h = safe_float(features.get("bbox_h"))
    if not all(math.isfinite(v) for v in [x, y, w, h]):
        return math.nan
    return float(min(x, y, width - (x + w), height - (y + h)))


def clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def orthonormalize_rotation(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64).reshape(3, 3))
    R_clean = U @ Vt
    if np.linalg.det(R_clean) < 0.0:
        U[:, -1] *= -1.0
        R_clean = U @ Vt
    return R_clean


def make_transform(p: np.ndarray, R: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = orthonormalize_rotation(R)
    T[:3, 3] = np.asarray(p, dtype=np.float64).reshape(3)
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def rotation_error_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_delta = orthonormalize_rotation(R_a).T @ orthonormalize_rotation(R_b)
    c = (float(np.trace(R_delta)) - 1.0) * 0.5
    return float(math.degrees(math.acos(max(-1.0, min(1.0, c)))))


def transform_position_residual_m(T_a: np.ndarray, T_b: np.ndarray) -> float:
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))


def transform_rotation_residual_deg(T_a: np.ndarray, T_b: np.ndarray) -> float:
    return rotation_error_deg(T_a[:3, :3], T_b[:3, :3])


def fmt_vec(v: np.ndarray) -> str:
    return " ".join(f"{float(x):.9f}" for x in np.asarray(v, dtype=np.float64).reshape(-1))


def fmt_mat(R: np.ndarray) -> str:
    return " ".join(f"{float(x):.9f}" for x in np.asarray(R, dtype=np.float64).reshape(-1))


def rotz(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c = math.cos(a)
    s = math.sin(a)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = orthonormalize_rotation(R)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return orthonormalize_rotation(
        np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
    )


def slerp_rotation(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = matrix_to_quat_wxyz(R0)
    q1 = matrix_to_quat_wxyz(R1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    alpha = float(alpha)
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return quat_wxyz_to_matrix(q)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * alpha
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return quat_wxyz_to_matrix(s0 * q0 + s1 * q1)


def get_world_pose(stage, UsdGeom, Usd, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    p = np.array(mat.ExtractTranslation(), dtype=np.float64)
    R_raw = np.array(mat.ExtractRotationMatrix(), dtype=np.float64)
    return p, orthonormalize_rotation(R_raw)


def set_cube_pose(stage, UsdGeom, Gf, cube_path: str, pose: dict) -> None:
    prim = stage.GetPrimAtPath(cube_path)
    if not prim.IsValid():
        raise RuntimeError(f"Cube prim not found: {cube_path}")
    common = UsdGeom.XformCommonAPI(UsdGeom.Xformable(prim))
    common.SetTranslate(Gf.Vec3d(float(pose["x"]), float(pose["y"]), float(pose["z"])))
    common.SetRotate(
        Gf.Vec3f(0.0, 0.0, float(pose.get("rot_z_deg", 0.0))),
        UsdGeom.XformCommonAPI.RotationOrderXYZ,
    )


def erode_mask(mask: np.ndarray, ksize: int = 9, iterations: int = 1) -> np.ndarray:
    if ksize <= 1 or iterations <= 0:
        return mask.astype(np.uint8)
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=iterations)


def backproject_masked_points(
    depth: np.ndarray,
    mask: np.ndarray,
    min_depth: float = 0.05,
    max_depth: float = 5.0,
    max_points: int = 30000,
) -> np.ndarray:
    if mask.shape != depth.shape:
        mask = cv2.resize(mask, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
    valid = (mask > 0) & np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    ys, xs = np.where(valid)
    z = depth[ys, xs]
    if xs.size < 100:
        raise RuntimeError(f"Too few masked depth points: {xs.size}")
    if xs.size > max_points:
        rng = np.random.default_rng(7)
        ids = rng.choice(xs.size, size=max_points, replace=False)
        xs = xs[ids]
        ys = ys[ids]
        z = z[ids]
    X = (xs.astype(np.float64) - CX0) * z / FX
    Y = (ys.astype(np.float64) - CY0) * z / FY
    return np.column_stack([X, Y, z.astype(np.float64)])


def fit_plane_ransac(points: np.ndarray, threshold_m: float = 0.006, iters: int = 1000):
    rng = np.random.default_rng(11)
    n_pts = points.shape[0]
    best_mask = None
    best_count = -1
    for _ in range(iters):
        ids = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[ids]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        d = np.abs((points - p0) @ n)
        mask = d < threshold_m
        count = int(mask.sum())
        if count > best_count:
            best_count = count
            best_mask = mask
    if best_mask is None:
        raise RuntimeError("RANSAC plane fit failed")
    inliers = points[best_mask]
    centroid = np.median(inliers, axis=0)
    centered = inliers - centroid
    cov = centered.T @ centered / max(len(inliers) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)
    normal = eigvecs[:, order[0]]
    x_axis = eigvecs[:, order[2]]
    if normal[2] > 0.0:
        normal = -normal
    x_axis = x_axis - normal * float(np.dot(x_axis, normal))
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, normal)
    x_axis = x_axis / np.linalg.norm(x_axis)
    return centroid, normal, x_axis, y_axis, inliers


def footprint_corners(centroid: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, points: np.ndarray):
    rel = points - centroid
    xp = rel @ x_axis
    yp = rel @ y_axis
    x_lo, x_hi = np.percentile(xp, [1.0, 99.0])
    y_lo, y_hi = np.percentile(yp, [1.0, 99.0])
    corners = []
    for x, y in [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]:
        corners.append(centroid + x * x_axis + y * y_axis)
    return np.asarray(corners, dtype=np.float64)


def build_estimated_object_frame_usd(
    p_usd_cam_cur: np.ndarray,
    R_usd_cam_cur: np.ndarray,
    centroid_cv: np.ndarray,
    normal_cv: np.ndarray,
    x_axis_cv: np.ndarray,
    y_axis_cv: np.ndarray,
    object_half_height_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert RGB-D top-surface geometry from image/OpenCV camera frame to USD.

    The masked depth backprojection returns coordinates in the same camera frame
    used by the pinhole intrinsics, i.e. the empirically selected render camera
    convention validated by diagnose_geometric_motion_analysis_sample_0001.py:

        p_selected = diag([1,-1,-1]) @ (R_usd_cam @ (p_world - p_cam_world))

    The previous version used R_usd_cam @ S_CV_TO_ISAAC @ p_cv, which produced
    a ~0.72 m top-center error for sample_0001.  Use the exact inverse of the
    selected convention instead.
    """
    T_usd_cam_cur = make_transform(p_usd_cam_cur, R_usd_cam_cur)

    centroid_usd = p_usd_cam_cur + selected_camera_delta_to_world(T_usd_cam_cur, centroid_cv)
    x_usd = selected_camera_delta_to_world(T_usd_cam_cur, x_axis_cv)
    y_usd = selected_camera_delta_to_world(T_usd_cam_cur, y_axis_cv)
    z_usd = selected_camera_delta_to_world(T_usd_cam_cur, normal_cv)

    z_usd = z_usd / np.linalg.norm(z_usd)
    # The visible top plane normal from RANSAC points toward the camera in the
    # selected camera frame.  For a tabletop cuboid top frame we want +Z to be
    # the physical object top normal, i.e. upward in the scene for sample_0001.
    # Flip it if it points downward in USD.
    if z_usd[2] < 0.0:
        z_usd = -z_usd
    x_usd = x_usd - z_usd * float(np.dot(x_usd, z_usd))
    x_usd = x_usd / np.linalg.norm(x_usd)
    y_usd = np.cross(z_usd, x_usd)
    y_usd = y_usd / np.linalg.norm(y_usd)
    x_usd = np.cross(y_usd, z_usd)
    x_usd = x_usd / np.linalg.norm(x_usd)

    R_usd_object_top = orthonormalize_rotation(np.column_stack([x_usd, y_usd, z_usd]))
    object_origin_usd = centroid_usd - float(object_half_height_m) * z_usd
    return object_origin_usd, R_usd_object_top, centroid_usd


def build_metadata_physical_top_frame_usd(
    current_object_pose: dict,
    top_center_usd: np.ndarray,
) -> np.ndarray:
    """Return a right-handed top frame with +X=width and +Y=length axes."""
    yaw = math.radians(float(current_object_pose["rot_z_deg"]))
    length_axis = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    width_axis = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    top_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rotation = orthonormalize_rotation(
        np.column_stack([width_axis, -length_axis, top_normal])
    )
    return make_transform(np.asarray(top_center_usd, dtype=np.float64), rotation)


def selected_camera_point_from_world(T_usd_cam: np.ndarray, p_usd: np.ndarray) -> np.ndarray:
    """Return point coordinates in the empirically selected render camera frame."""
    p_usd = np.asarray(p_usd, dtype=np.float64).reshape(3)
    delta_world = p_usd - T_usd_cam[:3, 3]
    return SELECTED_CAMERA_FLIP @ (T_usd_cam[:3, :3] @ delta_world)


def selected_camera_delta_to_world(T_usd_cam: np.ndarray, p_selected: np.ndarray) -> np.ndarray:
    """Inverse of selected_camera_point_from_world for a camera-frame delta."""
    p_selected = np.asarray(p_selected, dtype=np.float64).reshape(3)
    return T_usd_cam[:3, :3].T @ (SELECTED_CAMERA_FLIP @ p_selected)


def project_selected_camera_point(p_selected: np.ndarray) -> tuple[float, float, float]:
    p_selected = np.asarray(p_selected, dtype=np.float64).reshape(3)
    z = float(p_selected[2])
    if not math.isfinite(z) or z <= 1e-9:
        return math.nan, math.nan, z
    u = FX * float(p_selected[0]) / z + CX0
    v = FY * float(p_selected[1]) / z + CY0
    return float(u), float(v), z


def project_usd_points_into_camera(points_usd: np.ndarray, T_usd_cam: np.ndarray) -> dict:
    """Project USD points using the selected camera convention validated by reprojection."""
    pts_cv = np.asarray(
        [selected_camera_point_from_world(T_usd_cam, p) for p in np.asarray(points_usd, dtype=np.float64)],
        dtype=np.float64,
    )
    z = pts_cv[:, 2]
    uv = np.full((points_usd.shape[0], 2), np.nan, dtype=np.float64)
    valid = z > 1e-6
    uv[valid, 0] = FX * pts_cv[valid, 0] / z[valid] + CX0
    uv[valid, 1] = FY * pts_cv[valid, 1] / z[valid] + CY0
    if not np.any(valid):
        return {
            "valid": False,
            "projection_convention": SELECTED_CAMERA_CONVENTION,
            "center_u": math.nan,
            "center_v": math.nan,
            "bbox_min_u": math.nan,
            "bbox_min_v": math.nan,
            "bbox_max_u": math.nan,
            "bbox_max_v": math.nan,
            "margin_px": -math.inf,
            "area_px": math.nan,
            "center_depth_m": math.nan,
        }
    finite_uv = uv[valid]
    mn = np.nanmin(finite_uv, axis=0)
    mx = np.nanmax(finite_uv, axis=0)
    center = uv[0]
    margin = min(mn[0], mn[1], RESOLUTION[0] - mx[0], RESOLUTION[1] - mx[1])
    return {
        "valid": bool(np.all(np.isfinite(center))),
        "projection_convention": SELECTED_CAMERA_CONVENTION,
        "center_u": float(center[0]),
        "center_v": float(center[1]),
        "bbox_min_u": float(mn[0]),
        "bbox_min_v": float(mn[1]),
        "bbox_max_u": float(mx[0]),
        "bbox_max_v": float(mx[1]),
        "margin_px": float(margin),
        "area_px": float(max(0.0, (mx[0] - mn[0]) * (mx[1] - mn[1]))),
        "center_depth_m": float(pts_cv[0, 2]),
    }


def get_full_q(robot) -> np.ndarray:
    return np.asarray(robot.get_joint_positions(), dtype=np.float64).copy()


def set_arm_q(world, robot, q_arm: np.ndarray, settle_steps: int = 20) -> np.ndarray:
    q_arm = np.asarray(q_arm, dtype=np.float64).reshape(6)
    q_full = get_full_q(robot)
    if q_full.size < 6:
        raise RuntimeError(f"Unexpected robot DOF count: {q_full.size}")
    q_full[:6] = q_arm
    zeros = np.zeros_like(q_full)
    try:
        robot.set_joint_positions(q_full)
    except Exception:
        robot.set_joint_positions(positions=q_full)
    try:
        robot.set_joint_position_targets(q_full)
    except Exception:
        pass
    try:
        robot.set_joint_velocities(zeros)
    except Exception:
        pass
    av = getattr(robot, "_articulation_view", None)
    if av is not None:
        bq = np.asarray([q_full], dtype=np.float64)
        bz = np.asarray([zeros], dtype=np.float64)
        for fn in (
            lambda: av.set_joint_positions(bq),
            lambda: av.set_joint_position_targets(bq),
            lambda: av.set_joint_velocities(bz),
        ):
            try:
                fn()
            except Exception:
                pass
    for _ in range(int(settle_steps)):
        try:
            world.step(render=False)
        except TypeError:
            world.step()
    return get_full_q(robot)


def compute_fk_current_state(ik_solver, q_full: np.ndarray, q_arm: np.ndarray):
    attempts = [
        ("compute_end_effector_pose_len_14", q_full),
        ("compute_end_effector_pose_len_6", q_arm),
    ]
    for label, q in attempts:
        try:
            p, R = ik_solver.compute_end_effector_pose(np.asarray(q, dtype=np.float64))
            return np.asarray(p, dtype=np.float64).reshape(3), orthonormalize_rotation(R), label
        except Exception:
            continue
    raise RuntimeError("Could not compute Lula FK with len14 or len6 input")


def find_rgb_file(temp_dir: Path) -> Path | None:
    files = sorted(temp_dir.glob("rgb_*.png"))
    return files[0] if files else None


def find_depth_file(temp_dir: Path) -> Path | None:
    files = sorted(temp_dir.glob("*distance*.npy"))
    return files[0] if files else None


def setup_default_lighting(stage, UsdLux, Gf) -> None:
    dome_path = "/World/default_dataset_capture_dome_light"
    if stage.GetPrimAtPath(dome_path).IsValid():
        dome = UsdLux.DomeLight.Get(stage, dome_path)
    else:
        dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr(2500.0)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))


def capture_rgbd(rep, camera_path: str, capture_dir: Path, prefix: str) -> tuple[Path, Path]:
    temp_dir = capture_dir / f"{prefix}_tmp"
    clean_dir(temp_dir)
    rgb_out = capture_dir / f"{prefix}_rgb.png"
    depth_out = capture_dir / f"{prefix}_depth.npy"
    render_product = rep.create.render_product(camera_path, resolution=RESOLUTION)
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(output_dir=str(temp_dir), rgb=True, distance_to_camera=True)
    writer.attach([render_product])
    rep.orchestrator.step()
    writer.detach()
    time.sleep(0.3)
    rgb_src = find_rgb_file(temp_dir)
    depth_src = find_depth_file(temp_dir)
    if rgb_src is None or depth_src is None:
        raise RuntimeError("Replicator did not produce both RGB and depth outputs")
    if rgb_out.exists():
        rgb_out.unlink()
    if depth_out.exists():
        depth_out.unlink()
    rgb_src.rename(rgb_out)
    depth_src.rename(depth_out)
    shutil.rmtree(temp_dir)
    return rgb_out, depth_out


def run_feature_extraction(rgb_path: Path, depth_path: Path, output_dir: Path) -> dict:
    clean_dir(output_dir)
    extract_top_surface_features(rgb_path=rgb_path, depth_path=depth_path, output_dir=output_dir)
    features_csv = output_dir / "top_surface_features.csv"
    features = read_one_row_csv(features_csv)
    features["features_csv"] = str(features_csv)
    features["debug_image"] = str(output_dir / "top_surface_debug.png")
    features["mask_path"] = str(output_dir / "top_surface_mask.png")
    return features


def read_mask_u8(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return (img > 0).astype(np.uint8) * 255


def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def extract_quad_from_mask(mask_path: Path) -> np.ndarray:
    mask = read_mask_u8(mask_path)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("No contour found in mask")
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 50:
        raise RuntimeError(f"Contour too small: {area}")
    peri = cv2.arcLength(cnt, True)
    pts = None
    for eps in [0.015, 0.02, 0.025, 0.03, 0.04, 0.05]:
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(np.float64)
            break
    if pts is None:
        pts = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float64)
    return order_points_clockwise(pts)


def normalize_uv_points(uv: np.ndarray) -> np.ndarray:
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    x = (uv[:, 0] - CX0) / FX
    y = (uv[:, 1] - CY0) / FY
    return np.column_stack([x, y])


def sample_depth_at_uv(depth: np.ndarray, pts_uv: np.ndarray, window: int = CORNER_DEPTH_WINDOW) -> np.ndarray:
    zs = []
    h, w = depth.shape[:2]
    for u, v in np.asarray(pts_uv, dtype=np.float64):
        ui = int(round(u))
        vi = int(round(v))
        x0 = max(0, ui - window)
        x1 = min(w, ui + window + 1)
        y0 = max(0, vi - window)
        y1 = min(h, vi + window + 1)
        patch = depth[y0:y1, x0:x1].astype(np.float64)
        valid = patch[np.isfinite(patch) & (patch > CORNER_MIN_DEPTH) & (patch < CORNER_MAX_DEPTH)]
        zs.append(float(np.median(valid)) if valid.size else math.nan)
    return np.asarray(zs, dtype=np.float64)


def point_interaction_matrix(x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [-1.0 / z, 0.0, x / z, x * y, -(1.0 + x * x), y],
            [0.0, -1.0 / z, y / z, 1.0 + y * y, -x * y, -x],
        ],
        dtype=np.float64,
    )


def build_corner_L(current_uv: np.ndarray, depths: np.ndarray) -> np.ndarray:
    xy = normalize_uv_points(current_uv)
    blocks = []
    for (x, y), z in zip(xy, depths):
        if not math.isfinite(float(z)) or z <= CORNER_MIN_DEPTH:
            raise RuntimeError(f"Invalid corner depth: {z}")
        blocks.append(point_interaction_matrix(float(x), float(y), float(z)))
    return np.vstack(blocks)


def optional_legacy_goal_feature_diagnostics(
    features: dict,
    goal_features: dict,
) -> dict:
    """Return recorded-goal diagnostics only when all source fields exist."""
    goal_cx = safe_float(goal_features.get("cx"))
    goal_cy = safe_float(goal_features.get("cy"))
    goal_area = safe_float(goal_features.get("area"))
    if not all(math.isfinite(value) for value in (goal_cx, goal_cy, goal_area)):
        return {"legacy_goal_feature_diagnostic_available": False}
    cx = safe_float(features.get("cx"))
    cy = safe_float(features.get("cy"))
    area = max(safe_float(features.get("area")), 1e-9)
    goal_area = max(goal_area, 1e-9)
    center_err = math.hypot(cx - goal_cx, cy - goal_cy)
    log_area_err = math.log(area / goal_area)
    score = center_err / max(RESOLUTION) + 0.20 * abs(log_area_err)
    return {
        "legacy_goal_feature_diagnostic_available": True,
        "center_err_px": center_err,
        "log_area_err": log_area_err,
        "feature_score": score,
        "legacy_goal_center_err_px": center_err,
        "legacy_goal_log_area_err": log_area_err,
        "legacy_goal_feature_score": score,
    }


def draw_selected_overlay(rgb_path: Path, features: dict, overlay_path: Path) -> None:
    img = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read selected RGB: {rgb_path}")
    mask_path = Path(features["mask_path"])
    mask = read_mask_u8(mask_path)
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    overlay = img.copy()
    overlay[mask > 0] = (0, 220, 255)
    out = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)
    cx = int(round(safe_float(features.get("cx"))))
    cy = int(round(safe_float(features.get("cy"))))
    cv2.circle(out, (cx, cy), 7, (0, 0, 255), -1)
    text = f"actual=({cx},{cy}) A={safe_float(features.get('area')):.0f}"
    cv2.putText(out, text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.imwrite(str(overlay_path), out)


def handoff_ok(row: dict) -> bool:
    cx = safe_float(row.get("actual_cx_px"), math.nan)
    cy = safe_float(row.get("actual_cy_px"), math.nan)
    actual_pose_ok = row.get("actual_pose_ok")
    if actual_pose_ok is None:
        actual_pose_ok = True
    center_inside = (
        math.isfinite(cx)
        and math.isfinite(cy)
        and HANDOFF_MIN_CENTER_BORDER_PX < cx < (RESOLUTION[0] - HANDOFF_MIN_CENTER_BORDER_PX)
        and HANDOFF_MIN_CENTER_BORDER_PX < cy < (RESOLUTION[1] - HANDOFF_MIN_CENTER_BORDER_PX)
    )
    return (
        bool(row.get("corners_extractable"))
        and bool(row.get("depth_valid_at_corners"))
        and int(row.get("L_rank", 0)) == 6
        and safe_float(row.get("L_cond"), math.inf) < HANDOFF_MAX_L_COND
        and safe_float(row.get("bbox_margin_px"), -math.inf) > HANDOFF_MIN_BBOX_MARGIN_PX
        and HANDOFF_MIN_AREA_PX <= safe_float(row.get("area_px"), -1.0) <= HANDOFF_MAX_AREA_PX
        and center_inside
        and bool(actual_pose_ok)
    )


def candidate_score(row: dict) -> float:
    if row.get("status") != "ok":
        return math.inf
    return float(generated_goal_handoff_selection_components(row)["selection_score"])


def add_generated_goal_metrics(
    row: dict,
    *,
    quad: np.ndarray,
    generated_goal: dict,
    object_dimensions_m: tuple[float, float, float],
) -> None:
    length_m, width_m, _height_m = object_dimensions_m
    metrics = generated_goal_candidate_metrics(
        current_corners_uv=quad,
        current_centroid_uv=(row["actual_cx_px"], row["actual_cy_px"]),
        current_area_px=row["area_px"],
        goal_corners_uv=generated_goal["generated_goal_corners_uv"],
        length_m=length_m,
        width_m=width_m,
        fx=FX,
        fy=FY,
    )
    row.update(metrics)
    row["candidate_generated_goal_metrics"] = dict(metrics)


def finalize_generated_goal_handoff(row: dict) -> None:
    row["generated_goal_inside_analytical_basin"] = bool(
        row.get("handoff_ok") is True
        and safe_float(row.get("generated_goal_centroid_error_px"), math.inf)
        <= HANDOFF_MAX_CENTER_ERR_PX
        and safe_float(row.get("area_px"), -math.inf)
        >= ANALYTICAL_BASIN_MIN_AREA_PX
        and row.get("generated_goal_selected_permutation_preserves_axes") is True
    )
    components = generated_goal_handoff_selection_components(row)
    row["selection_score_components"] = dict(components)
    row.update(components)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def copy_if_exists(src: Path, dst: Path) -> None:
    if src and src.exists() and src.is_file():
        shutil.copy2(src, dst)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", default=str(SAMPLE_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--settle-steps", type=int, default=25)
    parser.add_argument("--max-delta-q-norm-rad", type=float, default=2.0)
    parser.add_argument("--max-delta-q-max-abs-rad", type=float, default=1.2)
    parser.add_argument("--min-predicted-depth-m", type=float, default=0.16)
    parser.add_argument("--min-predicted-margin-px", type=float, default=-50.0)
    args = parser.parse_args()

    sample_dir = Path(args.sample_dir)
    output_dir = Path(args.output_dir)
    clean_dir(output_dir)

    run_initial_state_metadata_self_test()
    meta = read_json(sample_dir / "metadata.json")
    initial_state = initial_state_metadata_view(meta)
    scene_path = initial_state["scene_path"]
    camera_path = initial_state["camera_path"]
    current_q = initial_state["current_joints"]
    object_length_m, object_width_m, object_height_m = initial_state[
        "object_dimensions_m"
    ]
    object_top_symmetry = object_top_symmetry_from_dimensions(
        (object_length_m, object_width_m, object_height_m)
    )
    yaw_variants_deg_used = object_top_symmetry["yaw_variants_deg_used"]
    object_half_height_m = 0.5 * object_height_m
    verified_top_T_camera_optical = load_verified_task_camera_optical(
        VERIFIED_TASK_GOAL_JSON
    )
    generated_goal = build_generated_analytical_goal(
        meta,
        (object_length_m, object_width_m, object_height_m),
    )
    goal_features = load_feature_row(sample_dir, "goal", meta)
    current_features = load_feature_row(sample_dir, "current", meta)

    rgb_ref, rgb_ref_path = load_rgb(sample_dir)
    depth_ref, depth_ref_path = load_depth(sample_dir)
    mask_ref, mask_ref_path = load_mask(sample_dir)
    image_h, image_w = rgb_ref.shape[:2]

    points_cv = backproject_masked_points(depth_ref, erode_mask(mask_ref), max_points=30000)
    centroid_cv, normal_cv, x_axis_cv, y_axis_cv, inlier_points_cv = fit_plane_ransac(points_cv)
    corners_cv = footprint_corners(centroid_cv, x_axis_cv, y_axis_cv, inlier_points_cv)

    log("\n=== Geometric Open-Loop Initializer: sample_0001 ===")
    log("This evaluates calibrated open-loop candidates, captures actual RGB-D,")
    log("runs the finalized extractor, and reports IBVS handoff metrics.")
    log("It does not run analytical IBVS.")
    log(f"sample_dir: {sample_dir}")
    log(f"output_dir: {output_dir}")
    log(f"current_rgb: {rgb_ref_path}")
    log(f"current_depth: {depth_ref_path}")
    log(f"current_mask: {mask_ref_path}")
    log(f"current metadata feature: cx={current_features.get('cx')} cy={current_features.get('cy')} area={current_features.get('area')}")
    log(f"goal_dependency_mode: {GOAL_DEPENDENCY_MODE}")
    log(
        "object_dimensions_m length/width/height: "
        f"{object_length_m:.6f}/{object_width_m:.6f}/{object_height_m:.6f}"
    )
    log(f"object_top_symmetry: {object_top_symmetry['object_top_symmetry']}")
    log(f"yaw_variants_deg_used: {yaw_variants_deg_used}")
    log(f"analytical_goal_source: {generated_goal['analytical_goal_source']}")
    log(
        "generated_goal_centroid_uv: "
        f"{np.asarray(generated_goal['generated_goal_centroid_uv']).tolist()}"
    )
    log(f"generated_goal_symmetry: {generated_goal['generated_goal_symmetry']}")
    log(
        "optional recorded-goal feature diagnostics available: "
        f"{initial_state['goal_features_available']}"
    )

    try:
        from isaacsim import SimulationApp
    except Exception:
        from omni.isaac.kit import SimulationApp

    simulation_app = SimulationApp({"headless": True})
    rows: list[dict] = []
    selected_row: dict | None = None

    try:
        try:
            from isaacsim.core.api import World
            from isaacsim.core.prims import SingleArticulation
            from isaacsim.core.utils.stage import open_stage
        except Exception:
            from omni.isaac.core import World
            from omni.isaac.core.articulations import Articulation as SingleArticulation
            from omni.isaac.core.utils.stage import open_stage

        try:
            from isaacsim.robot_motion.motion_generation import (
                ArticulationKinematicsSolver,
                LulaKinematicsSolver,
                load_supported_lula_kinematics_solver_config,
            )
        except Exception:
            from omni.isaac.motion_generation import (
                ArticulationKinematicsSolver,
                LulaKinematicsSolver,
                load_supported_lula_kinematics_solver_config,
            )
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Usd, UsdGeom, UsdLux

        log("[diagnostic] opening stage and seeding current_joints")
        open_stage(str(scene_path))
        world = World(stage_units_in_meters=1.0)
        robot = world.scene.add(SingleArticulation(prim_path=ROBOT_PATH, name="ur10"))
        world.reset()
        stage = omni.usd.get_context().get_stage()
        setup_default_lighting(stage, UsdLux, Gf)
        object_geometry = configure_runtime_object_geometry(
            stage=stage,
            world=world,
            Usd=Usd,
            UsdGeom=UsdGeom,
            Gf=Gf,
            prim_path=CUBE_PATH,
            requested_object_dimensions_m=(
                object_length_m,
                object_width_m,
                object_height_m,
            ),
        )
        log(f"runtime_object_geometry: {json.dumps(object_geometry, sort_keys=True)}")
        set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])
        q_full_current = set_arm_q(world, robot, current_q, settle_steps=args.settle_steps)

        p_usd_base_cur, R_usd_base_cur = get_world_pose(stage, UsdGeom, Usd, BASE_LINK_PATH)
        p_usd_ee_cur, R_usd_ee_cur = get_world_pose(stage, UsdGeom, Usd, EE_PATH)
        p_usd_cam_cur, R_usd_cam_cur = get_world_pose(stage, UsdGeom, Usd, camera_path)
        T_usd_base_cur = make_transform(p_usd_base_cur, R_usd_base_cur)
        T_usd_ee_cur = make_transform(p_usd_ee_cur, R_usd_ee_cur)
        T_usd_cam_cur = make_transform(p_usd_cam_cur, R_usd_cam_cur)
        T_ee_cam = invert_transform(T_usd_ee_cur) @ T_usd_cam_cur
        T_cam_ee = invert_transform(T_ee_cam)
        T_usd_cam_roundtrip = T_usd_ee_cur @ T_ee_cam
        current_roundtrip_pos_res = transform_position_residual_m(T_usd_cam_roundtrip, T_usd_cam_cur)
        current_roundtrip_rot_res = transform_rotation_residual_deg(T_usd_cam_roundtrip, T_usd_cam_cur)

        lula_config = load_supported_lula_kinematics_solver_config("UR10")
        lula_solver = LulaKinematicsSolver(**lula_config)
        ik_solver = ArticulationKinematicsSolver(robot, lula_solver, EE_FRAME_NAME)
        p_lula_cur, R_lula_cur, fk_source = compute_fk_current_state(
            ik_solver, q_full_current, current_q
        )
        T_lula_ee_cur = make_transform(p_lula_cur, R_lula_cur)
        T_lula_from_usd = T_lula_ee_cur @ invert_transform(T_usd_ee_cur)

        def usd_ee_to_lula_base_identity_rot_transpose(T_usd_ee: np.ndarray) -> np.ndarray:
            T_base_ee = invert_transform(T_usd_base_cur) @ T_usd_ee
            return make_transform(T_base_ee[:3, 3], T_base_ee[:3, :3].T)

        T_lula_ee_cur_base_map = usd_ee_to_lula_base_identity_rot_transpose(T_usd_ee_cur)
        base_map_current_pos_res = transform_position_residual_m(T_lula_ee_cur_base_map, T_lula_ee_cur)
        base_map_current_rot_res = transform_rotation_residual_deg(T_lula_ee_cur_base_map, T_lula_ee_cur)

        object_origin_usd, R_usd_object_est, top_center_usd = build_estimated_object_frame_usd(
            p_usd_cam_cur,
            R_usd_cam_cur,
            centroid_cv,
            normal_cv,
            x_axis_cv,
            y_axis_cv,
            object_half_height_m,
        )
        cube_pose_meta = meta["current_cube_pose"]
        true_top_center_usd = np.array(
            [
                float(cube_pose_meta["x"]),
                float(cube_pose_meta["y"]),
                float(cube_pose_meta["z"]) + object_half_height_m,
            ],
            dtype=np.float64,
        )
        top_center_est_error_m = float(np.linalg.norm(top_center_usd - true_top_center_usd))
        T_usd_object_est = make_transform(object_origin_usd, R_usd_object_est)
        top_points_cv = np.vstack([centroid_cv.reshape(1, 3), corners_cv])
        T_usd_cam_cur_for_rgbd = make_transform(p_usd_cam_cur, R_usd_cam_cur)
        top_points_usd = np.vstack(
            [
                p_usd_cam_cur
                + selected_camera_delta_to_world(T_usd_cam_cur_for_rgbd, p_cv)
                for p_cv in top_points_cv
            ]
        )

        log(f"[geometry] centroid_cur_cv_m: {np.array2string(centroid_cv, precision=6)}")
        log(f"[geometry] normal_toward_camera_cv: {np.array2string(normal_cv, precision=6)}")
        log(f"[geometry] object_origin_est_usd_m: {np.array2string(object_origin_usd, precision=6)}")
        log(f"[geometry] top_center_est_usd_m: {np.array2string(top_center_usd, precision=6)}")
        log(f"[geometry] true_top_center_usd_m: {np.array2string(true_top_center_usd, precision=6)}")
        log(f"[geometry] top_center_est_error_m: {top_center_est_error_m:.6f}")
        true_top_selected_cur = selected_camera_point_from_world(T_usd_cam_cur, true_top_center_usd)
        est_top_selected_cur = selected_camera_point_from_world(T_usd_cam_cur, top_center_usd)
        true_u, true_v, true_z = project_selected_camera_point(true_top_selected_cur)
        est_u, est_v, est_z = project_selected_camera_point(est_top_selected_cur)
        log(f"[geometry] selected_camera_convention: {SELECTED_CAMERA_CONVENTION}")
        log(f"[geometry] true_top_selected_cur_m: {np.array2string(true_top_selected_cur, precision=6)} proj=({true_u:.2f},{true_v:.2f}) z={true_z:.6f}")
        log(f"[geometry] est_top_selected_cur_m: {np.array2string(est_top_selected_cur, precision=6)} proj=({est_u:.2f},{est_v:.2f}) z={est_z:.6f}")
        log(f"[geometry] current_feature_center_px: ({current_features.get('cx')},{current_features.get('cy')})")
        log("\n[current EE/camera transform roundtrip]")
        log("T_EE_camera = inverse(T_world_EE_current) @ T_world_camera_current")
        log(f"T_EE_camera_translation_m: [{fmt_vec(T_ee_cam[:3, 3])}]")
        log(f"T_EE_camera_quat_wxyz: [{fmt_vec(matrix_to_quat_wxyz(T_ee_cam[:3, :3]))}]")
        log(f"T_EE_camera_rotation_rowmajor: [{fmt_mat(T_ee_cam[:3, :3])}]")
        log(f"T_camera_EE_translation_m: [{fmt_vec(T_cam_ee[:3, 3])}]")
        log(f"current_camera_roundtrip_residual: {current_roundtrip_pos_res:.9f} m / {current_roundtrip_rot_res:.6f} deg")
        log("\n[global USD->Lula base mapping]")
        log("target_mapping: base_identity_rot_transpose")
        log(f"usd_base_link_position_m: [{fmt_vec(p_usd_base_cur)}]")
        log(f"current_ee_base_map_residual: {base_map_current_pos_res:.9f} m / {base_map_current_rot_res:.6f} deg")
        log(f"[ik] current_fk_source: {fk_source}")
        log(f"[ik] robot_full_q_len: {len(q_full_current)}")

        def evaluate_candidate(
            row: dict,
            T_usd_cam_des: np.ndarray,
            top_center_dist: float,
            hard_reject_prediction: bool = True,
            ee_from_camera_convention: str = "A_cam_times_inv_T_EE_camera",
            lula_target_mode: str = "base_identity_rot_transpose",
        ) -> dict:
            tag = str(row["tag"])
            try:
                if ee_from_camera_convention == "A_cam_times_inv_T_EE_camera":
                    T_usd_ee_des = T_usd_cam_des @ invert_transform(T_ee_cam)
                elif ee_from_camera_convention == "B_cam_times_T_EE_camera":
                    T_usd_ee_des = T_usd_cam_des @ T_ee_cam
                else:
                    raise RuntimeError(f"unknown_ee_from_camera_convention:{ee_from_camera_convention}")
                if lula_target_mode != "base_identity_rot_transpose":
                    raise RuntimeError(f"unknown_lula_target_mode:{lula_target_mode}")
                T_lula_ee_des = usd_ee_to_lula_base_identity_rot_transpose(T_usd_ee_des)
                q_lula_des = matrix_to_quat_wxyz(T_lula_ee_des[:3, :3])
                row["ee_from_camera_convention"] = ee_from_camera_convention
                row["lula_target_mode"] = lula_target_mode
                row["desired_camera_position_usd_m"] = fmt_vec(T_usd_cam_des[:3, 3])
                row["current_camera_position_usd_m"] = fmt_vec(p_usd_cam_cur)
                row["desired_ee_position_usd_m"] = fmt_vec(T_usd_ee_des[:3, 3])
                row["target_lula_ee_position_m"] = fmt_vec(T_lula_ee_des[:3, 3])
                row["target_lula_ee_quat_wxyz"] = fmt_vec(q_lula_des)
                row["T_EE_camera_translation_m"] = fmt_vec(T_ee_cam[:3, 3])
                row["T_EE_camera_quat_wxyz"] = fmt_vec(matrix_to_quat_wxyz(T_ee_cam[:3, :3]))
                row["T_EE_camera_rotation_rowmajor"] = fmt_mat(T_ee_cam[:3, :3])
                row["T_EE_camera_semantics"] = "T_EE_camera = inverse(T_world_EE_current) @ T_world_camera_current"

                predicted = project_usd_points_into_camera(top_points_usd, T_usd_cam_des)
                row.update({f"pred_{k}": v for k, v in predicted.items()})
                row["expected_top_center_distance_m"] = EXPECTED_TOP_CENTER_DISTANCE_M
                row["candidate_top_center_distance_m"] = top_center_dist

                pred_depth = safe_float(predicted.get("center_depth_m"), -1.0)
                if not math.isfinite(pred_depth) or pred_depth <= 1e-9:
                    raise RuntimeError("rejected_predicted_object_behind_camera")
                if hard_reject_prediction:
                    if pred_depth < args.min_predicted_depth_m:
                        raise RuntimeError("rejected_predicted_depth_too_small")
                    if safe_float(predicted.get("margin_px"), -math.inf) < args.min_predicted_margin_px:
                        raise RuntimeError("rejected_predicted_boundary_violation")
                    if not (0.0 <= safe_float(predicted.get("center_u"), -1.0) < image_w):
                        raise RuntimeError("rejected_predicted_center_u_outside")
                    if not (0.0 <= safe_float(predicted.get("center_v"), -1.0) < image_h):
                        raise RuntimeError("rejected_predicted_center_v_outside")

                action, success = ik_solver.compute_inverse_kinematics(
                    target_position=T_lula_ee_des[:3, 3],
                    target_orientation=q_lula_des,
                )
                q_action = np.asarray(action.joint_positions, dtype=np.float64).reshape(-1)
                q_candidate = q_action[:6]
                delta_q = q_candidate - current_q
                row["ik_success"] = bool(success)
                row["action_joint_positions_len"] = int(q_action.size)
                row["delta_q_norm_rad"] = float(np.linalg.norm(delta_q))
                row["delta_q_max_abs_rad"] = float(np.max(np.abs(delta_q)))
                row["q_candidate_arm_rad"] = " ".join(f"{v:.9f}" for v in q_candidate)
                if not bool(success):
                    raise RuntimeError("ik_failure")
                if row["delta_q_norm_rad"] > args.max_delta_q_norm_rad:
                    raise RuntimeError("rejected_delta_q_norm")
                if row["delta_q_max_abs_rad"] > args.max_delta_q_max_abs_rad:
                    raise RuntimeError("rejected_delta_q_max_abs")

                set_arm_q(world, robot, q_candidate, settle_steps=args.settle_steps)
                set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])
                for _ in range(5):
                    world.step(render=True)
                q_full_after_candidate = get_full_q(robot)
                q_arm_after_candidate = np.asarray(q_full_after_candidate[:6], dtype=np.float64)
                q_after_minus_candidate = q_arm_after_candidate - q_candidate
                row["actual_q_arm_after_rad"] = fmt_vec(q_arm_after_candidate)
                row["actual_q_minus_commanded_arm_rad"] = fmt_vec(q_after_minus_candidate)
                row["actual_q_command_position_residual_norm_rad"] = float(
                    np.linalg.norm(q_after_minus_candidate)
                )
                row["actual_q_command_position_residual_max_abs_rad"] = float(
                    np.max(np.abs(q_after_minus_candidate))
                )

                p_usd_cam_actual, R_usd_cam_actual = get_world_pose(stage, UsdGeom, Usd, camera_path)
                p_usd_ee_actual, R_usd_ee_actual = get_world_pose(stage, UsdGeom, Usd, EE_PATH)
                T_usd_ee_actual = make_transform(p_usd_ee_actual, R_usd_ee_actual)
                T_usd_cam_actual = make_transform(p_usd_cam_actual, R_usd_cam_actual)
                actual_top_selected_cv = selected_camera_point_from_world(T_usd_cam_actual, top_center_usd)
                actual_top_u, actual_top_v, actual_top_z = project_selected_camera_point(actual_top_selected_cv)
                T_usd_cam_reconstructed = T_usd_ee_actual @ T_ee_cam
                p_lula_fk_actual, R_lula_fk_actual, fk_actual_source = compute_fk_current_state(
                    ik_solver,
                    q_full_after_candidate,
                    q_candidate,
                )
                T_lula_fk_actual = make_transform(p_lula_fk_actual, R_lula_fk_actual)
                T_lula_base_map_actual_ee = usd_ee_to_lula_base_identity_rot_transpose(T_usd_ee_actual)
                row["actual_ee_position_usd_m"] = fmt_vec(p_usd_ee_actual)
                row["actual_camera_position_usd_m"] = fmt_vec(p_usd_cam_actual)
                row["reconstructed_camera_position_usd_m"] = fmt_vec(T_usd_cam_reconstructed[:3, 3])
                row["actual_lula_fk_source"] = fk_actual_source
                row["actual_lula_fk_ee_position_m"] = fmt_vec(T_lula_fk_actual[:3, 3])
                row["actual_lula_base_map_ee_position_m"] = fmt_vec(T_lula_base_map_actual_ee[:3, 3])
                row["actual_lula_fk_target_position_residual_m"] = transform_position_residual_m(
                    T_lula_fk_actual,
                    T_lula_ee_des,
                )
                row["actual_lula_fk_target_rotation_residual_deg"] = transform_rotation_residual_deg(
                    T_lula_fk_actual,
                    T_lula_ee_des,
                )
                row["actual_lula_fk_vs_base_map_position_residual_m"] = transform_position_residual_m(
                    T_lula_fk_actual,
                    T_lula_base_map_actual_ee,
                )
                row["actual_lula_fk_vs_base_map_rotation_residual_deg"] = transform_rotation_residual_deg(
                    T_lula_fk_actual,
                    T_lula_base_map_actual_ee,
                )
                row["actual_ee_target_position_residual_m"] = float(
                    np.linalg.norm(p_usd_ee_actual - T_usd_ee_des[:3, 3])
                )
                row["actual_ee_target_rotation_residual_deg"] = rotation_error_deg(
                    R_usd_ee_actual,
                    T_usd_ee_des[:3, :3],
                )
                row["actual_selected_camera_convention"] = SELECTED_CAMERA_CONVENTION
                row["actual_top_selected_cv_x_m"] = float(actual_top_selected_cv[0])
                row["actual_top_selected_cv_y_m"] = float(actual_top_selected_cv[1])
                row["actual_top_selected_cv_z_m"] = float(actual_top_selected_cv[2])
                row["actual_top_selected_projected_u_px"] = actual_top_u
                row["actual_top_selected_projected_v_px"] = actual_top_v
                row["actual_top_selected_depth_m"] = actual_top_z
                row["actual_camera_top_center_distance_m"] = float(
                    np.linalg.norm(top_center_usd - p_usd_cam_actual)
                )
                row["actual_camera_target_position_residual_m"] = float(
                    np.linalg.norm(p_usd_cam_actual - T_usd_cam_des[:3, 3])
                )
                row["actual_camera_target_rotation_residual_deg"] = rotation_error_deg(
                    R_usd_cam_actual,
                    T_usd_cam_des[:3, :3],
                )
                row["reconstructed_camera_actual_position_residual_m"] = transform_position_residual_m(
                    T_usd_cam_reconstructed,
                    T_usd_cam_actual,
                )
                row["reconstructed_camera_actual_rotation_residual_deg"] = transform_rotation_residual_deg(
                    T_usd_cam_reconstructed,
                    T_usd_cam_actual,
                )
                row["actual_pose_ok"] = (
                    row["actual_camera_target_position_residual_m"]
                    <= MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M
                    and row["actual_camera_target_rotation_residual_deg"]
                    <= MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG
                )

                candidate_dir = output_dir / tag
                candidate_dir.mkdir(parents=True, exist_ok=True)
                rgb_path, depth_path = capture_rgbd(rep, camera_path, candidate_dir, tag)
                extractor_dir = candidate_dir / f"{tag}_extractor_outputs"
                features = run_feature_extraction(rgb_path, depth_path, extractor_dir)

                feature_err = optional_legacy_goal_feature_diagnostics(
                    features,
                    goal_features,
                )
                margin_px = bbox_margin_from_features(features, image_w, image_h)
                area_px = safe_float(features.get("area"))
                cx = safe_float(features.get("cx"))
                cy = safe_float(features.get("cy"))

                row["actual_cx_px"] = cx
                row["actual_cy_px"] = cy
                row["area_px"] = area_px
                row["bbox_x_px"] = safe_float(features.get("bbox_x"))
                row["bbox_y_px"] = safe_float(features.get("bbox_y"))
                row["bbox_w_px"] = safe_float(features.get("bbox_w"))
                row["bbox_h_px"] = safe_float(features.get("bbox_h"))
                row["bbox_margin_px"] = margin_px
                row.update(feature_err)
                if feature_err.get("legacy_goal_feature_diagnostic_available"):
                    row["center_err_to_goal_px"] = feature_err["center_err_px"]
                row["features_csv"] = str(features["features_csv"])
                row["rgb_path"] = str(rgb_path)
                row["depth_path"] = str(depth_path)
                row["mask_path"] = str(features["mask_path"])
                row["debug_image"] = str(features["debug_image"])

                try:
                    quad = extract_quad_from_mask(Path(features["mask_path"]))
                    depth_actual = np.load(str(depth_path))
                    depth_actual = np.squeeze(depth_actual).astype(np.float64)
                    depths = sample_depth_at_uv(depth_actual, quad)
                    L = build_corner_L(quad, depths)
                    sv = np.linalg.svd(L, compute_uv=False)
                    row["corners_extractable"] = True
                    row["depth_valid_at_corners"] = bool(np.all(np.isfinite(depths)))
                    row["corner_depths_m"] = " ".join(f"{float(z):.6f}" for z in depths)
                    row["L_rank"] = int(np.linalg.matrix_rank(L, tol=1e-8))
                    row["L_cond"] = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else math.inf
                    add_generated_goal_metrics(
                        row,
                        quad=quad,
                        generated_goal=generated_goal,
                        object_dimensions_m=(
                            object_length_m,
                            object_width_m,
                            object_height_m,
                        ),
                    )
                except Exception as exc:
                    row["corners_extractable"] = False
                    row["depth_valid_at_corners"] = False
                    row["L_rank"] = 0
                    row["L_cond"] = math.inf
                    row["corner_error"] = f"{type(exc).__name__}: {exc}"

                row["status"] = "ok"
                row["handoff_ok"] = handoff_ok(row)
                finalize_generated_goal_handoff(row)
            except Exception as exc:
                row["status"] = "rejected"
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["selection_score"] = candidate_score(row)
                row.setdefault("handoff_ok", False)
            finally:
                rows.append(row)
                try:
                    set_arm_q(world, robot, current_q, settle_steps=max(3, args.settle_steps // 3))
                    set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])
                except Exception:
                    pass
            return row

        candidate_index = 0
        for variant_name, t_obj_cam in TRANSLATION_VARIANTS:
            for yaw_deg in yaw_variants_deg_used:
                R_sym = rotz(yaw_deg)
                T_obj_cam_calib = make_transform(R_sym @ t_obj_cam, R_sym @ R_OBJ_CAM_CALIB)
                T_usd_cam_full = T_usd_object_est @ T_obj_cam_calib
                for position_alpha in POSITION_ALPHAS:
                    p_usd_cam_target = (
                        p_usd_cam_cur
                        + float(position_alpha) * (T_usd_cam_full[:3, 3] - p_usd_cam_cur)
                    )
                    for orientation_mode, rotation_alpha in ORIENTATION_MODES:
                        candidate_index += 1
                        if orientation_mode == "calibrated_full":
                            R_usd_cam_target = T_usd_cam_full[:3, :3]
                        elif orientation_mode == "keep_current_camera_R":
                            R_usd_cam_target = R_usd_cam_cur
                        elif orientation_mode == "partial_slerp_R":
                            R_usd_cam_target = slerp_rotation(
                                R_usd_cam_cur,
                                T_usd_cam_full[:3, :3],
                                float(rotation_alpha),
                            )
                        else:
                            raise RuntimeError(f"Unknown orientation mode: {orientation_mode}")

                        tag = (
                            f"cand_{candidate_index:03d}_{variant_name}_yaw{int(yaw_deg):03d}"
                            f"_pa{int(round(position_alpha * 100)):03d}"
                            f"_{orientation_mode}"
                            f"_ra{int(round(rotation_alpha * 100)):03d}"
                        )
                        row = {
                            "candidate_index": candidate_index,
                            "tag": tag,
                            "translation_variant": variant_name,
                            "yaw_variant_deg": yaw_deg,
                            "position_alpha": float(position_alpha),
                            "orientation_mode": orientation_mode,
                            "rotation_alpha": float(rotation_alpha),
                            "status": "started",
                        }
                        try:
                            T_usd_cam_des = make_transform(p_usd_cam_target, R_usd_cam_target)
                            T_usd_ee_des = T_usd_cam_des @ invert_transform(T_ee_cam)
                            T_lula_ee_des = usd_ee_to_lula_base_identity_rot_transpose(T_usd_ee_des)
                            q_lula_des = matrix_to_quat_wxyz(T_lula_ee_des[:3, :3])
                            row["lula_target_mode"] = "base_identity_rot_transpose"
                            row["target_lula_ee_position_m"] = fmt_vec(T_lula_ee_des[:3, 3])
                            row["target_lula_ee_quat_wxyz"] = fmt_vec(q_lula_des)

                            predicted = project_usd_points_into_camera(top_points_usd, T_usd_cam_des)
                            row.update({f"pred_{k}": v for k, v in predicted.items()})
                            top_center_dist = float(
                                np.linalg.norm(
                                    invert_transform(T_usd_object_est)[:3, :3]
                                    @ (p_usd_cam_target - top_center_usd)
                                )
                            )
                            row["expected_top_center_distance_m"] = EXPECTED_TOP_CENTER_DISTANCE_M
                            row["candidate_top_center_distance_m"] = top_center_dist

                            if safe_float(predicted.get("center_depth_m"), -1.0) < args.min_predicted_depth_m:
                                raise RuntimeError("rejected_predicted_depth_too_small")
                            if safe_float(predicted.get("margin_px"), -math.inf) < args.min_predicted_margin_px:
                                raise RuntimeError("rejected_predicted_boundary_violation")
                            if not (0.0 <= safe_float(predicted.get("center_u"), -1.0) < image_w):
                                raise RuntimeError("rejected_predicted_center_u_outside")
                            if not (0.0 <= safe_float(predicted.get("center_v"), -1.0) < image_h):
                                raise RuntimeError("rejected_predicted_center_v_outside")

                            action, success = ik_solver.compute_inverse_kinematics(
                                target_position=T_lula_ee_des[:3, 3],
                                target_orientation=q_lula_des,
                            )
                            q_action = np.asarray(action.joint_positions, dtype=np.float64).reshape(-1)
                            q_candidate = q_action[:6]
                            delta_q = q_candidate - current_q
                            row["ik_success"] = bool(success)
                            row["delta_q_norm_rad"] = float(np.linalg.norm(delta_q))
                            row["delta_q_max_abs_rad"] = float(np.max(np.abs(delta_q)))
                            row["q_candidate_arm_rad"] = " ".join(f"{v:.9f}" for v in q_candidate)
                            if not bool(success):
                                raise RuntimeError("ik_failure")
                            if row["delta_q_norm_rad"] > args.max_delta_q_norm_rad:
                                raise RuntimeError("rejected_delta_q_norm")
                            if row["delta_q_max_abs_rad"] > args.max_delta_q_max_abs_rad:
                                raise RuntimeError("rejected_delta_q_max_abs")

                            set_arm_q(world, robot, q_candidate, settle_steps=args.settle_steps)
                            set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])
                            for _ in range(5):
                                world.step(render=True)

                            candidate_dir = output_dir / tag
                            candidate_dir.mkdir(parents=True, exist_ok=True)
                            rgb_path, depth_path = capture_rgbd(rep, camera_path, candidate_dir, tag)
                            extractor_dir = candidate_dir / f"{tag}_extractor_outputs"
                            features = run_feature_extraction(rgb_path, depth_path, extractor_dir)

                            feature_err = optional_legacy_goal_feature_diagnostics(
                                features,
                                goal_features,
                            )
                            margin_px = bbox_margin_from_features(features, image_w, image_h)
                            area_px = safe_float(features.get("area"))
                            cx = safe_float(features.get("cx"))
                            cy = safe_float(features.get("cy"))

                            row["actual_cx_px"] = cx
                            row["actual_cy_px"] = cy
                            row["area_px"] = area_px
                            row["bbox_x_px"] = safe_float(features.get("bbox_x"))
                            row["bbox_y_px"] = safe_float(features.get("bbox_y"))
                            row["bbox_w_px"] = safe_float(features.get("bbox_w"))
                            row["bbox_h_px"] = safe_float(features.get("bbox_h"))
                            row["bbox_margin_px"] = margin_px
                            row.update(feature_err)
                            if feature_err.get("legacy_goal_feature_diagnostic_available"):
                                row["center_err_to_goal_px"] = feature_err["center_err_px"]
                            row["features_csv"] = str(features["features_csv"])
                            row["rgb_path"] = str(rgb_path)
                            row["depth_path"] = str(depth_path)
                            row["mask_path"] = str(features["mask_path"])
                            row["debug_image"] = str(features["debug_image"])

                            try:
                                quad = extract_quad_from_mask(Path(features["mask_path"]))
                                depth_actual = np.load(str(depth_path))
                                depth_actual = np.squeeze(depth_actual).astype(np.float64)
                                depths = sample_depth_at_uv(depth_actual, quad)
                                L = build_corner_L(quad, depths)
                                sv = np.linalg.svd(L, compute_uv=False)
                                row["corners_extractable"] = True
                                row["depth_valid_at_corners"] = bool(np.all(np.isfinite(depths)))
                                row["corner_depths_m"] = " ".join(f"{float(z):.6f}" for z in depths)
                                row["L_rank"] = int(np.linalg.matrix_rank(L, tol=1e-8))
                                row["L_cond"] = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else math.inf
                                add_generated_goal_metrics(
                                    row,
                                    quad=quad,
                                    generated_goal=generated_goal,
                                    object_dimensions_m=(
                                        object_length_m,
                                        object_width_m,
                                        object_height_m,
                                    ),
                                )
                            except Exception as exc:
                                row["corners_extractable"] = False
                                row["depth_valid_at_corners"] = False
                                row["L_rank"] = 0
                                row["L_cond"] = math.inf
                                row["corner_error"] = f"{type(exc).__name__}: {exc}"

                            row["status"] = "ok"
                            row["handoff_ok"] = handoff_ok(row)
                            finalize_generated_goal_handoff(row)

                        except Exception as exc:
                            row["status"] = "rejected"
                            row["error"] = f"{type(exc).__name__}: {exc}"
                            row["selection_score"] = candidate_score(row)
                            row.setdefault("handoff_ok", False)
                        finally:
                            rows.append(row)
                            try:
                                set_arm_q(world, robot, current_q, settle_steps=max(3, args.settle_steps // 3))
                                set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])
                            except Exception:
                                pass

                        log(
                            f"[candidate {candidate_index:03d}] {variant_name} yaw={yaw_deg:.0f} "
                            f"pa={position_alpha:.2f} mode={orientation_mode} ra={rotation_alpha:.2f} "
                            f"status={row['status']} ik={row.get('ik_success')} "
                            f"cx={safe_float(row.get('actual_cx_px')):.1f} "
                            f"cy={safe_float(row.get('actual_cy_px')):.1f} "
                            f"area={safe_float(row.get('area_px')):.1f} "
                            f"margin={safe_float(row.get('bbox_margin_px')):.1f} "
                            f"L_rank={row.get('L_rank')} L_cond={safe_float(row.get('L_cond')):.1f} "
                            f"dq={safe_float(row.get('delta_q_norm_rad')):.3f}/"
                            f"{safe_float(row.get('delta_q_max_abs_rad')):.3f} "
                            f"handoff={row.get('handoff_ok')} score={safe_float(row.get('selection_score')):.4f} "
                            f"err={row.get('error', '')}"
                        )

        log("\n[generated_geometry_grasp_goal candidates]")
        T_usd_physical_top = build_metadata_physical_top_frame_usd(
            meta["current_cube_pose"],
            top_center_usd,
        )
        T_top_cam_goal = np.asarray(
            generated_goal["generated_goal_top_T_camera_optical"],
            dtype=np.float64,
        )
        for yaw_deg in yaw_variants_deg_used:
            R_top_symmetry = rotz(float(yaw_deg))
            T_top_cam_variant = make_transform(
                R_top_symmetry @ T_top_cam_goal[:3, 3],
                R_top_symmetry @ T_top_cam_goal[:3, :3],
            )
            p_usd_cam_full = (
                T_usd_physical_top[:3, 3]
                + T_usd_physical_top[:3, :3] @ T_top_cam_variant[:3, 3]
            )
            # selected_camera_point_from_world uses
            # p_cv = F @ R_usd_cam @ (p_world - p_camera). Therefore the raw
            # USD camera rotation that realizes camera_T_top is solved from
            # F @ R_usd_cam @ R_world_top = R_camera_top.
            R_usd_cam_full = orthonormalize_rotation(
                SELECTED_CAMERA_FLIP
                @ T_top_cam_variant[:3, :3].T
                @ T_usd_physical_top[:3, :3].T
            )
            for position_alpha in POSITION_ALPHAS:
                p_usd_cam_target = (
                    p_usd_cam_cur
                    + float(position_alpha) * (p_usd_cam_full - p_usd_cam_cur)
                )
                for orientation_mode, rotation_alpha in ORIENTATION_MODES:
                    candidate_index += 1
                    if orientation_mode == "calibrated_full":
                        goal_orientation_mode = "generated_goal_full"
                        R_usd_cam_target = R_usd_cam_full
                    elif orientation_mode == "keep_current_camera_R":
                        goal_orientation_mode = orientation_mode
                        R_usd_cam_target = R_usd_cam_cur
                    elif orientation_mode == "partial_slerp_R":
                        goal_orientation_mode = "partial_slerp_to_generated_goal_R"
                        R_usd_cam_target = slerp_rotation(
                            R_usd_cam_cur,
                            R_usd_cam_full,
                            float(rotation_alpha),
                        )
                    else:
                        raise RuntimeError(f"Unknown orientation mode: {orientation_mode}")
                    tag = (
                        f"cand_{candidate_index:03d}_generated_grasp_goal_"
                        f"yaw{int(yaw_deg):03d}_pa{int(round(position_alpha * 100)):03d}_"
                        f"{goal_orientation_mode}_ra{int(round(rotation_alpha * 100)):03d}"
                    )
                    row = {
                        "candidate_index": candidate_index,
                        "tag": tag,
                        "translation_variant": "generated_geometry_grasp_goal",
                        "yaw_variant_deg": float(yaw_deg),
                        "position_alpha": float(position_alpha),
                        "orientation_mode": goal_orientation_mode,
                        "rotation_alpha": float(rotation_alpha),
                        "candidate_generation_goal_source": ANALYTICAL_GOAL_SOURCE,
                        "status": "started",
                    }
                    T_usd_cam_des = make_transform(
                        p_usd_cam_target,
                        R_usd_cam_target,
                    )
                    top_center_dist = float(
                        np.linalg.norm(p_usd_cam_target - top_center_usd)
                    )
                    row = evaluate_candidate(
                        row,
                        T_usd_cam_des,
                        top_center_dist,
                        hard_reject_prediction=False,
                    )
                    log(
                        f"[candidate {candidate_index:03d}] generated_grasp_goal "
                        f"yaw={yaw_deg:.0f} pa={position_alpha:.2f} "
                        f"mode={goal_orientation_mode} ra={rotation_alpha:.2f} "
                        f"status={row['status']} ik={row.get('ik_success')} "
                        f"actual=({safe_float(row.get('actual_cx_px')):.1f},"
                        f"{safe_float(row.get('actual_cy_px')):.1f}) "
                        f"goal_center_err={safe_float(row.get('generated_goal_centroid_error_px')):.1f} "
                        f"goal_rmse={safe_float(row.get('generated_goal_corner_rmse_norm')):.4f} "
                        f"basin={row.get('generated_goal_inside_analytical_basin')} "
                        f"handoff={row.get('handoff_ok')} "
                        f"score={safe_float(row.get('selection_score')):.4f} "
                        f"err={row.get('error', '')}"
                    )

        log("\n[approach_keep_current_camera_R candidates]")
        view_dir = top_center_usd - p_usd_cam_cur
        current_top_center_distance = float(np.linalg.norm(view_dir))
        if current_top_center_distance <= 1e-9:
            raise RuntimeError("Current camera and estimated top center are coincident.")
        view_dir = view_dir / current_top_center_distance

        for target_distance_m in APPROACH_TARGET_DISTANCES_M:
            candidate_index += 1
            p_usd_cam_target = top_center_usd - float(target_distance_m) * view_dir
            T_usd_cam_des = make_transform(p_usd_cam_target, R_usd_cam_cur)
            tag = (
                f"cand_{candidate_index:03d}_approach_keep_current_camera_R_"
                f"d{int(round(target_distance_m * 1000)):03d}"
            )
            row = {
                "candidate_index": candidate_index,
                "tag": tag,
                "translation_variant": "approach_line_of_sight",
                "yaw_variant_deg": "",
                "position_alpha": "",
                "orientation_mode": "approach_keep_current_camera_R",
                "rotation_alpha": 0.0,
                "target_distance_m": float(target_distance_m),
                "current_top_center_distance_m": current_top_center_distance,
                "status": "started",
            }
            row = evaluate_candidate(
                row,
                T_usd_cam_des,
                float(target_distance_m),
                hard_reject_prediction=False,
            )
            log(
                f"[candidate {candidate_index:03d}] approach_keep_current_camera_R "
                f"target_d={target_distance_m:.3f} "
                f"status={row['status']} ik={row.get('ik_success')} "
                f"target_mode={row.get('lula_target_mode')} "
                f"pred=({safe_float(row.get('pred_center_u')):.1f},"
                f"{safe_float(row.get('pred_center_v')):.1f}) "
                f"actual=({safe_float(row.get('actual_cx_px')):.1f},"
                f"{safe_float(row.get('actual_cy_px')):.1f}) "
                f"actual_area={safe_float(row.get('area_px')):.1f} "
                f"actual_margin={safe_float(row.get('bbox_margin_px')):.1f} "
                f"actual_cam_d={safe_float(row.get('actual_camera_top_center_distance_m')):.3f} "
                f"cam_target_res={safe_float(row.get('actual_camera_target_position_residual_m')):.3f}m/"
                f"{safe_float(row.get('actual_camera_target_rotation_residual_deg')):.2f}deg "
                f"ee_target_res={safe_float(row.get('actual_ee_target_position_residual_m')):.3f}m/"
                f"{safe_float(row.get('actual_ee_target_rotation_residual_deg')):.2f}deg "
                f"lula_fk_target_res={safe_float(row.get('actual_lula_fk_target_position_residual_m')):.3f}m/"
                f"{safe_float(row.get('actual_lula_fk_target_rotation_residual_deg')):.2f}deg "
                f"base_map_fk_res={safe_float(row.get('actual_lula_fk_vs_base_map_position_residual_m')):.6f}m/"
                f"{safe_float(row.get('actual_lula_fk_vs_base_map_rotation_residual_deg')):.4f}deg "
                f"q_apply_res={safe_float(row.get('actual_q_command_position_residual_norm_rad')):.6f}/"
                f"{safe_float(row.get('actual_q_command_position_residual_max_abs_rad')):.6f} "
                f"L_rank={row.get('L_rank')} L_cond={safe_float(row.get('L_cond')):.1f} "
                f"handoff={row.get('handoff_ok')} score={safe_float(row.get('selection_score')):.4f} "
                f"err={row.get('error', '')}"
            )


        log("\n[centered_top_depth_camera_frame candidates]")
        log(f"selected_camera_convention: {SELECTED_CAMERA_CONVENTION}")

        # New family: choose a camera rotation, then solve for camera position such that
        # the estimated top center has selected camera coordinates [0, 0, z_des].
        # The verified task/TCP orientation is evaluated alongside the retained
        # calibrated and current-view orientation families.
        centered_orientation_specs: list[tuple[str, float | str, np.ndarray]] = []
        centered_orientation_specs.append(("keep_current_camera_R", "", R_usd_cam_cur))
        for yaw_deg in yaw_variants_deg_used:
            R_usd_top_symmetry = R_usd_object_est @ rotz(yaw_deg)
            R_usd_cam_verified = orthonormalize_rotation(
                R_usd_top_symmetry
                @ verified_top_T_camera_optical[:3, :3]
                @ S_CV_TO_ISAAC
            )
            centered_orientation_specs.append(
                (
                    f"verified_task_tcp_yaw{int(yaw_deg):03d}",
                    yaw_deg,
                    R_usd_cam_verified,
                )
            )
        for variant_name, t_obj_cam in TRANSLATION_VARIANTS:
            if variant_name != "B_centered":
                continue
            for yaw_deg in yaw_variants_deg_used:
                R_sym = rotz(yaw_deg)
                T_obj_cam_calib = make_transform(R_sym @ t_obj_cam, R_sym @ R_OBJ_CAM_CALIB)
                T_usd_cam_full = T_usd_object_est @ T_obj_cam_calib
                R_full = T_usd_cam_full[:3, :3]
                centered_orientation_specs.append((f"calibrated_full_yaw{int(yaw_deg):03d}", yaw_deg, R_full))
                for alpha_R in [0.25, 0.50, 0.75]:
                    centered_orientation_specs.append(
                        (
                            f"partial_slerp_to_calib_yaw{int(yaw_deg):03d}_ra{int(round(alpha_R * 100)):03d}",
                            yaw_deg,
                            slerp_rotation(R_usd_cam_cur, R_full, alpha_R),
                        )
                    )

        for orientation_label, yaw_label, R_usd_cam_target in centered_orientation_specs:
            for z_des in CENTERED_TOP_DEPTHS_M:
                candidate_index += 1
                desired_top_selected = np.array([0.0, 0.0, float(z_des)], dtype=np.float64)
                T_tmp_rotation = make_transform(np.zeros(3, dtype=np.float64), R_usd_cam_target)
                world_delta_cam_to_top = selected_camera_delta_to_world(T_tmp_rotation, desired_top_selected)
                p_usd_cam_target = top_center_usd - world_delta_cam_to_top
                T_usd_cam_des = make_transform(p_usd_cam_target, R_usd_cam_target)
                tag = (
                    f"cand_{candidate_index:03d}_centered_top_depth_"
                    f"z{int(round(z_des * 1000)):03d}_{orientation_label}"
                )
                row = {
                    "candidate_index": candidate_index,
                    "tag": tag,
                    "translation_variant": "centered_top_depth_camera_frame",
                    "yaw_variant_deg": yaw_label,
                    "position_alpha": "",
                    "orientation_mode": orientation_label,
                    "rotation_alpha": "",
                    "target_selected_top_x_m": 0.0,
                    "target_selected_top_y_m": 0.0,
                    "target_selected_top_z_m": float(z_des),
                    "selected_camera_convention": SELECTED_CAMERA_CONVENTION,
                    "status": "started",
                }
                row = evaluate_candidate(
                    row,
                    T_usd_cam_des,
                    float(z_des),
                    hard_reject_prediction=False,
                )
                actual_top_x = safe_float(row.get("actual_top_selected_cv_x_m"))
                actual_top_y = safe_float(row.get("actual_top_selected_cv_y_m"))
                actual_top_z = safe_float(row.get("actual_top_selected_cv_z_m"))
                actual_proj_u = safe_float(row.get("actual_top_selected_projected_u_px"))
                actual_proj_v = safe_float(row.get("actual_top_selected_projected_v_px"))
                log(
                    f"[candidate {candidate_index:03d}] centered_top_depth_camera_frame "
                    f"z_des={z_des:.3f} mode={orientation_label} "
                    f"status={row['status']} ik={row.get('ik_success')} "
                    f"top_cv=({actual_top_x:.3f},{actual_top_y:.3f},{actual_top_z:.3f}) "
                    f"proj=({actual_proj_u:.1f},{actual_proj_v:.1f}) "
                    f"actual=({safe_float(row.get('actual_cx_px')):.1f},"
                    f"{safe_float(row.get('actual_cy_px')):.1f}) "
                    f"area={safe_float(row.get('area_px')):.1f} "
                    f"margin={safe_float(row.get('bbox_margin_px')):.1f} "
                    f"dq={safe_float(row.get('delta_q_norm_rad')):.3f}/"
                    f"{safe_float(row.get('delta_q_max_abs_rad')):.3f} "
                    f"cam_target_res={safe_float(row.get('actual_camera_target_position_residual_m')):.3f}m/"
                    f"{safe_float(row.get('actual_camera_target_rotation_residual_deg')):.2f}deg "
                    f"L_rank={row.get('L_rank')} L_cond={safe_float(row.get('L_cond')):.1f} "
                    f"handoff={row.get('handoff_ok')} score={safe_float(row.get('selection_score')):.4f} "
                    f"err={row.get('error', '')}"
                )

        for row in rows:
            row["goal_dependency_mode"] = GOAL_DEPENDENCY_MODE
            row["analytical_goal_source"] = generated_goal[
                "analytical_goal_source"
            ]
            row["generated_goal_centroid_uv"] = np.asarray(
                generated_goal["generated_goal_centroid_uv"], dtype=float
            ).tolist()
            row["generated_goal_dimensions"] = dict(
                generated_goal["generated_goal_dimensions"]
            )
            row["generated_goal_symmetry"] = generated_goal[
                "generated_goal_symmetry"
            ]
            row.update(object_geometry)
            row["object_top_symmetry"] = object_top_symmetry[
                "object_top_symmetry"
            ]
            row["object_top_aspect_ratio"] = object_top_symmetry[
                "object_top_aspect_ratio"
            ]
            row["yaw_variants_deg_used"] = " ".join(
                f"{float(value):.1f}" for value in yaw_variants_deg_used
            )
            row["object_dimensions_m"] = " ".join(
                f"{value:.6f}"
                for value in (object_length_m, object_width_m, object_height_m)
            )
            row["verified_task_orientation_source"] = str(
                VERIFIED_TASK_GOAL_JSON
            )
        handoff_rows = [r for r in rows if r.get("status") == "ok" and bool(r.get("handoff_ok"))]
        basin_handoff_rows = [
            row
            for row in handoff_rows
            if row.get("generated_goal_inside_analytical_basin") is True
        ]
        fallback_ok_rows = [r for r in rows if r.get("status") == "ok"]
        best_fallback_row = min(fallback_ok_rows, key=candidate_score) if fallback_ok_rows else None
        if basin_handoff_rows:
            selected_row = min(basin_handoff_rows, key=candidate_score)
            selection_reason = (
                "safe_visible_generated_goal_basin_candidate_minimum_"
                "corner_centroid_error_then_joint_condition"
            )
        elif handoff_rows:
            selected_row = min(handoff_rows, key=candidate_score)
            selection_reason = (
                "no_generated_goal_basin_candidate_fallback_to_best_safe_visible_"
                "candidate"
            )
        else:
            selected_row = None
            selection_reason = "no_safe_visible_handoff_candidate"

        if selected_row is not None:
            selected_row["selected"] = True
            selected_row["selected_candidate_inside_analytical_basin"] = bool(
                selected_row.get("generated_goal_inside_analytical_basin")
            )
            selected_row["selection_reason"] = selection_reason
            selected_dir = output_dir / "selected"
            selected_dir.mkdir(parents=True, exist_ok=True)
            if selected_row.get("rgb_path"):
                copy_if_exists(Path(selected_row["rgb_path"]), output_dir / "selected_rgb.png")
            if selected_row.get("mask_path"):
                copy_if_exists(Path(selected_row["mask_path"]), output_dir / "selected_mask.png")
            if selected_row.get("debug_image"):
                copy_if_exists(Path(selected_row["debug_image"]), selected_dir / "selected_debug.png")
            if selected_row.get("rgb_path") and selected_row.get("mask_path"):
                feature_for_overlay = {
                    "mask_path": selected_row["mask_path"],
                    "cx": selected_row.get("actual_cx_px"),
                    "cy": selected_row.get("actual_cy_px"),
                    "area": selected_row.get("area_px"),
                }
                draw_selected_overlay(
                    Path(selected_row["rgb_path"]),
                    feature_for_overlay,
                    output_dir / "selected_overlay.png",
                )
            with (output_dir / "selected_candidate_metrics.json").open("w", encoding="utf-8") as f:
                json.dump(selected_row, f, indent=2)

        write_csv(output_dir / "candidate_metrics.csv", rows)

        log("\n=== Selected Candidate ===")
        if selected_row is None:
            log("no valid candidate")
            if best_fallback_row is not None:
                log("\n=== Best Non-Handoff Candidate For Diagnosis ===")
                log(json.dumps(best_fallback_row, indent=2))
        else:
            log(json.dumps(selected_row, indent=2))

        log("\n=== Handoff Report ===")
        if selected_row is not None:
            log(f"handoff_ok: {bool(selected_row.get('handoff_ok'))}")
            log(
                "selected_candidate_inside_analytical_basin: "
                f"{selected_row.get('selected_candidate_inside_analytical_basin')}"
            )
            log(f"selection_reason: {selected_row.get('selection_reason')}")
            log(
                "generated_goal_centroid_error_px: "
                f"{safe_float(selected_row.get('generated_goal_centroid_error_px')):.3f}"
            )
            log(
                "generated_goal_corner_rmse_norm: "
                f"{safe_float(selected_row.get('generated_goal_corner_rmse_norm')):.6f}"
            )
            if selected_row.get("legacy_goal_feature_diagnostic_available"):
                log(
                    "optional legacy center_err_to_goal_px: "
                    f"{safe_float(selected_row.get('center_err_to_goal_px')):.3f}"
                )
            log(f"area_px: {safe_float(selected_row.get('area_px')):.3f}")
            log(f"bbox_margin_px: {safe_float(selected_row.get('bbox_margin_px')):.3f}")
            log(f"L_rank: {selected_row.get('L_rank')}")
            log(f"L_cond: {safe_float(selected_row.get('L_cond')):.3f}")
        log(f"candidate_metrics_csv: {output_dir / 'candidate_metrics.csv'}")
        log(f"selected_metrics_json: {output_dir / 'selected_candidate_metrics.json'}")
        log(f"selected_rgb: {output_dir / 'selected_rgb.png'}")
        log(f"selected_mask: {output_dir / 'selected_mask.png'}")
        log(f"selected_overlay: {output_dir / 'selected_overlay.png'}")

    finally:
        log("[restore/finally] restoring sample_0001 current_joints")
        try:
            # Only valid after Isaac imports succeed.
            set_arm_q(world, robot, current_q, settle_steps=10)  # type: ignore[name-defined]
            set_cube_pose(stage, UsdGeom, Gf, CUBE_PATH, meta["current_cube_pose"])  # type: ignore[name-defined]
        except Exception:
            pass
        log("[diagnostic] closing SimulationApp")
        simulation_app.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
