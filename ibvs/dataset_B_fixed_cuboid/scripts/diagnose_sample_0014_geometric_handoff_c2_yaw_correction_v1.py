#!/usr/bin/env python3
"""Apply and validate one bounded C2-yaw H1 for Dataset B sample_0014.

The frozen geometric initializer is executed unchanged in a separate Isaac
process. This diagnostic then replays its selected handoff, measures the true
RGB-D state H0, recomputes and gates the approved +15-degree camera-optical
candidate, applies it once, measures the true RGB-D state H1, restores the
original joints, and stops before IBVS.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
DATASET_A_SCRIPTS = THESIS_WS / "ibvs/dataset_A_v2/scripts"
for import_dir in (THIS_DIR, DATASET_A_SCRIPTS):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

import run_geometric_open_loop_initializer_sample_0001 as initializer  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.moment_visual_features import (  # noqa: E402
    compute_moment_visual_features,
    wrap_orientation_error_deg,
)


SAMPLE_ID = "sample_0014"
SAMPLE_DIR = (
    THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4" / SAMPLE_ID
)
PRIOR_FAILED_H1_OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "sample_0014_geometric_handoff_c2_yaw_h1_plus15_validation_v1"
)
OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "sample_0014_geometric_handoff_c2_yaw_corrected_h1_validation_v3"
)
GEOMETRIC_OUTPUT_DIR = OUTPUT_DIR / "geometric_initializer"
SAVED_DIAGNOSTIC_JSON = PRIOR_FAILED_H1_OUTPUT_DIR / "handoff_diagnostic.json"
TRANSFORM_AUDIT_JSON = (
    PRIOR_FAILED_H1_OUTPUT_DIR / "transform_application_sanity_audit.json"
)

TARGET_ABS_C2_ERROR_DEG = 30.0
MAX_EXTRA_OPTICAL_ROTATION_DEG = 20.0
H1_REQUESTED_OPTICAL_ROTATION_DEG = 15.0

# These additional limits apply only to H0 -> H1. The frozen initializer's
# original current-state locality limits are also enforced independently.
EXTRA_MAX_DELTA_Q_NORM_RAD = 0.75
EXTRA_MAX_DELTA_Q_MAX_ABS_RAD = 0.35
INITIALIZER_MAX_DELTA_Q_NORM_RAD = 2.0
INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD = 1.2

PREDICTED_MIN_DEPTH_M = 0.16
TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M = 1e-9
TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG = 1e-6
OPTICAL_AXIS_NUMERICAL_TOLERANCE = 1e-6
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
INTRINSICS = {
    "fx": initializer.FX,
    "fy": initializer.FY,
    "cx": initializer.CX0,
    "cy": initializer.CY0,
}


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def safe_float(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", default=SAMPLE_ID)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--transform-audit-only",
        action="store_true",
        help="Audit saved H0/H1 transforms offline without starting Isaac.",
    )
    parser.add_argument(
        "--saved-diagnostic-json",
        type=Path,
        default=SAVED_DIAGNOSTIC_JSON,
    )
    parser.add_argument(
        "--audit-output-json",
        type=Path,
        default=TRANSFORM_AUDIT_JSON,
    )
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("This bounded diagnostic supports only sample_0014")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.saved_diagnostic_json = (
        args.saved_diagnostic_json.expanduser().resolve()
    )
    args.audit_output_json = args.audit_output_json.expanduser().resolve()
    args.geometric_output_dir = args.output_dir / "geometric_initializer"
    args.reuse_existing_geometric = False
    args.max_joint_step_rad = 0.008
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    if metadata.get("sample_id") not in (None, SAMPLE_ID):
        raise ValueError(
            f"Metadata sample mismatch: {metadata.get('sample_id')}"
        )
    dimensions = np.asarray(metadata["object_dimensions_m"], dtype=float)
    if not np.allclose(dimensions, [0.12, 0.05, 0.04], atol=1e-9):
        raise ValueError(f"Unexpected Dataset B dimensions: {dimensions}")
    if args.transform_audit_only:
        if not args.saved_diagnostic_json.is_file():
            raise FileNotFoundError(args.saved_diagnostic_json)
        args.audit_output_json.parent.mkdir(parents=True, exist_ok=True)
    elif args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite diagnostic output: {args.output_dir}"
        )
    return args


def rotation_about_z_deg(angle_deg: float) -> np.ndarray:
    angle = math.radians(float(angle_deg))
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def saved_usd_pose_to_world_frame(saved_pose: Any) -> np.ndarray:
    """Convert the project's saved USD rotation convention to world_T_frame.

    The saved matrices contain world position but a world-to-frame rotation,
    as required by the validated projection p_frame = R @ (p_world - p_world_frame).
    A standard homogeneous world_T_frame therefore uses R.T.
    """
    saved = np.asarray(saved_pose, dtype=float).reshape(4, 4)
    result = np.eye(4, dtype=float)
    result[:3, :3] = initializer.orthonormalize_rotation(saved[:3, :3]).T
    result[:3, 3] = saved[:3, 3]
    return result


def saved_camera_prim_pose_to_world_camera_optical(
    saved_pose: Any,
) -> np.ndarray:
    """Convert saved USD camera prim pose to standard OpenCV optical pose."""
    saved = np.asarray(saved_pose, dtype=float).reshape(4, 4)
    world_to_optical = (
        initializer.SELECTED_CAMERA_FLIP
        @ initializer.orthonormalize_rotation(saved[:3, :3])
    )
    result = np.eye(4, dtype=float)
    result[:3, :3] = world_to_optical.T
    result[:3, 3] = saved[:3, 3]
    return result


def world_frame_to_saved_usd_pose(world_T_frame: Any) -> np.ndarray:
    """Encode a standard world_T_frame in the saved USD pose convention."""
    standard = np.asarray(world_T_frame, dtype=float).reshape(4, 4)
    result = np.eye(4, dtype=float)
    result[:3, :3] = initializer.orthonormalize_rotation(
        standard[:3, :3]
    ).T
    result[:3, 3] = standard[:3, 3]
    return result


def world_frame_to_raw_usd_api_pose(
    world_T_frame: Any,
    interpretation: str,
) -> np.ndarray:
    standard = np.asarray(world_T_frame, dtype=float).reshape(4, 4)
    result = np.eye(4, dtype=float)
    if interpretation == "raw_R_is_frame_to_world":
        result[:3, :3] = standard[:3, :3]
    elif interpretation == "raw_R_is_world_to_frame":
        result[:3, :3] = standard[:3, :3].T
    else:
        raise ValueError(f"Unknown USD rotation interpretation: {interpretation}")
    result[:3, 3] = standard[:3, 3]
    return result


def world_camera_optical_to_saved_camera_prim_pose(
    world_T_camera_optical: Any,
) -> np.ndarray:
    """Encode standard OpenCV optical pose as the saved USD camera prim pose."""
    optical = np.asarray(world_T_camera_optical, dtype=float).reshape(4, 4)
    world_to_optical = initializer.orthonormalize_rotation(
        optical[:3, :3]
    ).T
    result = np.eye(4, dtype=float)
    result[:3, :3] = initializer.SELECTED_CAMERA_FLIP @ world_to_optical
    result[:3, 3] = optical[:3, 3]
    return result


def world_camera_optical_to_raw_camera_api_pose(
    world_T_camera_optical: Any,
    interpretation: str,
) -> np.ndarray:
    optical = np.asarray(world_T_camera_optical, dtype=float).reshape(4, 4)
    world_T_camera_prim = optical.copy()
    world_T_camera_prim[:3, :3] = (
        optical[:3, :3] @ initializer.SELECTED_CAMERA_FLIP
    )
    return world_frame_to_raw_usd_api_pose(
        world_T_camera_prim, interpretation
    )


def rotation_axis_angle(rotation: np.ndarray) -> tuple[np.ndarray, float]:
    R = initializer.orthonormalize_rotation(
        np.asarray(rotation, dtype=float).reshape(3, 3)
    )
    cosine = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(math.acos(cosine))
    if angle <= 1e-10:
        return np.array([0.0, 0.0, 1.0], dtype=float), 0.0
    if abs(math.pi - angle) <= 1e-7:
        diagonal = np.maximum((np.diag(R) + 1.0) * 0.5, 0.0)
        axis = np.sqrt(diagonal)
        axis[0] = math.copysign(axis[0], R[2, 1] - R[1, 2])
        axis[1] = math.copysign(axis[1], R[0, 2] - R[2, 0])
        axis[2] = math.copysign(axis[2], R[1, 0] - R[0, 1])
    else:
        axis = np.array(
            [
                R[2, 1] - R[1, 2],
                R[0, 2] - R[2, 0],
                R[1, 0] - R[0, 1],
            ],
            dtype=float,
        ) / (2.0 * math.sin(angle))
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12 or not np.all(np.isfinite(axis)):
        axis = np.array([0.0, 0.0, 1.0], dtype=float)
    else:
        axis /= norm
    return axis, float(math.degrees(angle))


def pose_summary(transform: np.ndarray) -> dict[str, Any]:
    T = np.asarray(transform, dtype=float).reshape(4, 4)
    axis, angle = rotation_axis_angle(T[:3, :3])
    return {
        "matrix": T,
        "position_m": T[:3, 3],
        "quaternion_wxyz": initializer.matrix_to_quat_wxyz(T[:3, :3]),
        "world_rotation_axis_angle": {
            "axis": axis,
            "angle_deg": angle,
        },
    }


def pose_comparison_in_h0_camera(
    source: np.ndarray,
    target: np.ndarray,
    h0_camera: np.ndarray,
) -> dict[str, Any]:
    source_T = np.asarray(source, dtype=float).reshape(4, 4)
    target_T = np.asarray(target, dtype=float).reshape(4, 4)
    h0_T = np.asarray(h0_camera, dtype=float).reshape(4, 4)
    delta_world_rotation = target_T[:3, :3] @ source_T[:3, :3].T
    axis_world, angle_deg = rotation_axis_angle(delta_world_rotation)
    axis_h0 = h0_T[:3, :3].T @ axis_world
    translation_world = target_T[:3, 3] - source_T[:3, 3]
    return {
        "translation_residual_m": float(np.linalg.norm(translation_world)),
        "translation_delta_world_m": translation_world,
        "translation_delta_h0_camera_m": (
            h0_T[:3, :3].T @ translation_world
        ),
        "rotation_residual_deg": angle_deg,
        "relative_rotation_axis_world": axis_world,
        "relative_rotation_axis_h0_camera": axis_h0,
        "source_inverse_times_target": (
            initializer.invert_transform(source_T) @ target_T
        ),
    }


def angle_between_deg(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    a = np.asarray(vector_a, dtype=float).reshape(3)
    b = np.asarray(vector_b, dtype=float).reshape(3)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def selected_optical_axis_world(camera_rotation_usd: np.ndarray) -> np.ndarray:
    """Return selected/OpenCV +Z expressed in USD world coordinates."""
    axis = (
        np.asarray(camera_rotation_usd, dtype=float).reshape(3, 3).T
        @ initializer.SELECTED_CAMERA_FLIP
        @ np.array([0.0, 0.0, 1.0], dtype=float)
    )
    return axis / np.linalg.norm(axis)


def camera_tilt_from_down_deg(camera_rotation_usd: np.ndarray) -> float:
    return angle_between_deg(
        selected_optical_axis_world(camera_rotation_usd),
        np.array([0.0, 0.0, -1.0], dtype=float),
    )


def read_pose(
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    prim_path: str,
) -> np.ndarray:
    position, rotation = initializer.get_world_pose(
        stage, UsdGeom, Usd, prim_path
    )
    return initializer.make_transform(position, rotation)


def read_raw_usd_pose_for_convention_audit(
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    prim_path: str,
) -> dict[str, Any]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Prim not found: {prim_path}")
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    position = np.asarray(matrix.ExtractTranslation(), dtype=float)
    raw_rotation = np.asarray(matrix.ExtractRotationMatrix(), dtype=float)
    raw_rotation_so3 = initializer.orthonormalize_rotation(raw_rotation)
    raw_quaternion_api = None
    raw_quaternion_api_status = "unavailable"
    try:
        quaternion = matrix.ExtractRotationQuat()
        imaginary = quaternion.GetImaginary()
        raw_quaternion_api = np.array(
            [
                float(quaternion.GetReal()),
                float(imaginary[0]),
                float(imaginary[1]),
                float(imaginary[2]),
            ],
            dtype=float,
        )
        raw_quaternion_api_status = "ExtractRotationQuat"
    except Exception as exc:
        raw_quaternion_api_status = f"unavailable:{type(exc).__name__}:{exc}"
    return {
        "prim_path": prim_path,
        "raw_position_world_m": position,
        "raw_rotation_matrix_exact_api": raw_rotation,
        "raw_rotation_matrix_projected_to_so3": raw_rotation_so3,
        "raw_quaternion_wxyz_exact_api": raw_quaternion_api,
        "raw_quaternion_api_status": raw_quaternion_api_status,
        "quaternion_wxyz_from_raw_R_as_frame_to_world": (
            initializer.matrix_to_quat_wxyz(raw_rotation_so3)
        ),
        "quaternion_wxyz_from_raw_R_as_world_to_frame": (
            initializer.matrix_to_quat_wxyz(raw_rotation_so3.T)
        ),
    }


def standard_pose_from_raw_usd(
    raw_pose: dict[str, Any],
    interpretation: str,
) -> np.ndarray:
    raw_rotation = np.asarray(
        raw_pose["raw_rotation_matrix_projected_to_so3"], dtype=float
    )
    if interpretation == "raw_R_is_frame_to_world":
        world_rotation = raw_rotation
    elif interpretation == "raw_R_is_world_to_frame":
        world_rotation = raw_rotation.T
    else:
        raise ValueError(f"Unknown USD rotation interpretation: {interpretation}")
    return initializer.make_transform(
        np.asarray(raw_pose["raw_position_world_m"], dtype=float),
        world_rotation,
    )


def standard_optical_pose_from_raw_camera(
    raw_pose: dict[str, Any],
    interpretation: str,
) -> np.ndarray:
    world_T_camera_prim = standard_pose_from_raw_usd(
        raw_pose, interpretation
    )
    world_T_camera_optical = world_T_camera_prim.copy()
    world_T_camera_optical[:3, :3] = (
        world_T_camera_prim[:3, :3] @ initializer.SELECTED_CAMERA_FLIP
    )
    return world_T_camera_optical


def resolve_live_h0_camera_convention(
    *,
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    camera_path: str,
    ee_path: str,
    tcp_T_camera_optical: np.ndarray,
) -> dict[str, Any]:
    raw_camera = read_raw_usd_pose_for_convention_audit(
        stage, UsdGeom, Usd, camera_path
    )
    raw_ee = read_raw_usd_pose_for_convention_audit(
        stage, UsdGeom, Usd, ee_path
    )
    interpretations = (
        "raw_R_is_world_to_frame",
        "raw_R_is_frame_to_world",
    )
    alternatives: list[dict[str, Any]] = []
    for ee_interpretation in interpretations:
        world_T_ee = standard_pose_from_raw_usd(
            raw_ee, ee_interpretation
        )
        camera_from_ee = world_T_ee @ tcp_T_camera_optical
        for camera_interpretation in interpretations:
            world_T_camera_optical = standard_optical_pose_from_raw_camera(
                raw_camera, camera_interpretation
            )
            comparison = pose_comparison_in_h0_camera(
                world_T_camera_optical,
                camera_from_ee,
                world_T_camera_optical,
            )
            alternatives.append(
                {
                    "camera_interpretation": camera_interpretation,
                    "ee_interpretation": ee_interpretation,
                    "world_T_camera_optical": world_T_camera_optical,
                    "world_T_ee": world_T_ee,
                    "world_T_camera_from_ee_and_mount": camera_from_ee,
                    "mount_comparison": comparison,
                    "selection_cost": float(
                        comparison["translation_residual_m"]
                        + math.radians(
                            comparison["rotation_residual_deg"]
                        )
                    ),
                }
            )
    selected = min(alternatives, key=lambda item: item["selection_cost"])
    final_comparison = selected["mount_comparison"]
    final_pass = bool(
        final_comparison["translation_residual_m"]
        <= TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M
        and final_comparison["rotation_residual_deg"]
        <= TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG
    )
    selected_ee_interpretation = selected["ee_interpretation"]
    selected_ee = standard_pose_from_raw_usd(
        raw_ee, selected_ee_interpretation
    )
    expected_camera = selected_ee @ tcp_T_camera_optical
    camera_only_alternatives = {}
    for camera_interpretation in interpretations:
        camera_pose = standard_optical_pose_from_raw_camera(
            raw_camera, camera_interpretation
        )
        camera_only_alternatives[camera_interpretation] = (
            pose_comparison_in_h0_camera(
                camera_pose,
                expected_camera,
                camera_pose,
            )
        )
    return {
        "raw_camera_prim_pose": raw_camera,
        "raw_ee_prim_pose": raw_ee,
        "api_convention_resolution_method": (
            "Explicitly test R_raw and R_raw.T for both prims against "
            "world_T_EE @ authoritative tcp_T_camera_optical; select the "
            "minimum residual only if the unchanged numerical tolerance passes"
        ),
        "alternatives": alternatives,
        "camera_rotation_alternatives_with_selected_EE": (
            camera_only_alternatives
        ),
        "selected_camera_interpretation": selected[
            "camera_interpretation"
        ],
        "selected_ee_interpretation": selected_ee_interpretation,
        "selected_standard_world_T_camera_optical": selected[
            "world_T_camera_optical"
        ],
        "selected_standard_world_T_ee": selected["world_T_ee"],
        "camera_reconstructed_from_selected_ee_and_mount": selected[
            "world_T_camera_from_ee_and_mount"
        ],
        "final_mount_consistency": final_comparison,
        "position_tolerance_m": TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M,
        "rotation_tolerance_deg": (
            TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG
        ),
        "final_mount_consistency_pass": final_pass,
    }


def depth_statistics(depth: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    values = np.asarray(depth, dtype=float)
    valid = (
        (mask > 0)
        & np.isfinite(values)
        & (values > initializer.CORNER_MIN_DEPTH)
        & (values < initializer.CORNER_MAX_DEPTH)
    )
    samples = values[valid]
    foreground_count = int(np.count_nonzero(mask > 0))
    return {
        "valid_count": int(samples.size),
        "mask_foreground_count": foreground_count,
        "valid_fraction": float(
            samples.size / max(foreground_count, 1)
        ),
        "minimum_m": float(np.min(samples)) if samples.size else math.nan,
        "maximum_m": float(np.max(samples)) if samples.size else math.nan,
        "mean_m": float(np.mean(samples)) if samples.size else math.nan,
        "median_m": float(np.median(samples)) if samples.size else math.nan,
        "standard_deviation_m": (
            float(np.std(samples)) if samples.size else math.nan
        ),
    }


def pose_record(
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    robot: Any,
    camera_path: str,
    ee_path: str,
) -> dict[str, Any]:
    camera = read_pose(stage, UsdGeom, Usd, camera_path)
    ee = read_pose(stage, UsdGeom, Usd, ee_path)
    q_full = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)
    optical_axis = selected_optical_axis_world(camera[:3, :3])
    return {
        "camera_T_world_convention_matrix": camera,
        "camera_position_usd_m": camera[:3, 3],
        "camera_rotation_usd": camera[:3, :3],
        "camera_selected_optical_axis_world": optical_axis,
        "camera_optical_axis_tilt_from_world_down_deg": (
            camera_tilt_from_down_deg(camera[:3, :3])
        ),
        "ee_pose_usd": ee,
        "ee_position_usd_m": ee[:3, 3],
        "ee_rotation_usd": ee[:3, :3],
        "arm_joints_rad": q_full[:6],
        "full_articulation_joints": q_full,
    }


def copy_debug_artifact(output_dir: Path, label: str) -> None:
    source = (
        output_dir
        / f"{label}_extractor_outputs"
        / "top_surface_debug.png"
    )
    destination = output_dir / f"{label}_top_surface_debug.png"
    if source.is_file():
        shutil.copy2(source, destination)


def measure_state(
    *,
    label: str,
    output_dir: Path,
    goal_legacy_features: dict[str, Any],
    desired_moments: dict[str, Any],
    goal_quad: np.ndarray,
    geometry: Any,
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    robot: Any,
    camera_path: str,
    ee_path: str,
    desired_camera_pose: np.ndarray | None = None,
) -> dict[str, Any]:
    learned = geometry.learned
    v8 = geometry.v8
    captured = v8.capture_features_with_moments(
        label, output_dir, goal_legacy_features
    )
    mask_path = Path(captured["mask_path"])
    rgb_path = output_dir / f"{label}_rgb.png"
    depth_path = output_dir / f"{label}_depth.npy"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    mask = (mask > 0).astype(np.uint8) * 255
    depth = np.squeeze(np.load(depth_path)).astype(np.float64)
    moments = compute_moment_visual_features(mask, INTRINSICS)
    if not bool(moments["mask_valid"]):
        raise RuntimeError(
            f"Invalid finalized mask at {label}: {moments['mask_validity']}"
        )
    current_angle = float(moments["principal_angle_deg"])
    goal_angle = float(desired_moments["principal_angle_deg"])
    c2_error = wrap_orientation_error_deg(
        current_angle, goal_angle, "rectangle_c2"
    )

    current_quad = learned.extract_quad_from_mask_ibvs(mask)
    aligned_goal, corner_rmse, alignment = (
        learned.align_goal_quad_to_current_ibvs(
            current_quad,
            goal_quad,
            return_diagnostics=True,
        )
    )
    corner_depths, corner_depth_diagnostics = (
        learned.sample_depth_at_uv_ibvs(
            depth, current_quad, mask=mask
        )
    )
    interaction, error = learned.build_corner_L_and_error_ibvs(
        current_quad, aligned_goal, corner_depths
    )
    singular_values = np.linalg.svd(interaction, compute_uv=False)
    interaction_rank = int(np.linalg.matrix_rank(interaction, tol=1e-8))
    interaction_condition = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > 1e-12
        else math.inf
    )
    ordered_corner_errors_px = current_quad - aligned_goal
    ordered_corner_rmse_px = float(
        np.sqrt(np.mean(np.sum(ordered_corner_errors_px ** 2, axis=1)))
    )
    goal_centroid = np.asarray(
        desired_moments["centroid_px"], dtype=float
    ).reshape(2)
    measured_centroid = np.asarray(moments["centroid_px"], dtype=float).reshape(2)
    generated_goal_centroid_error_uv = measured_centroid - goal_centroid
    top_plane_normal_camera = np.array(
        [
            safe_float(captured.get("plane_normal_x")),
            safe_float(captured.get("plane_normal_y")),
            safe_float(captured.get("plane_normal_z")),
        ],
        dtype=float,
    )
    pose = pose_record(
        stage, UsdGeom, Usd, robot, camera_path, ee_path
    )
    actual_pose_ok = True
    target_residuals: dict[str, Any] = {
        "camera_target_position_residual_m": None,
        "camera_target_rotation_residual_deg": None,
    }
    if desired_camera_pose is not None:
        actual_camera = np.asarray(
            pose["camera_T_world_convention_matrix"], dtype=float
        )
        position_residual = initializer.transform_position_residual_m(
            actual_camera, desired_camera_pose
        )
        rotation_residual = initializer.transform_rotation_residual_deg(
            actual_camera, desired_camera_pose
        )
        actual_pose_ok = bool(
            position_residual
            <= initializer.MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M
            and rotation_residual
            <= initializer.MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG
        )
        target_residuals = {
            "camera_target_position_residual_m": position_residual,
            "camera_target_rotation_residual_deg": rotation_residual,
        }

    margin = float(v8.bbox_margin_px(captured))
    handoff_row = {
        "actual_cx_px": float(captured["cx"]),
        "actual_cy_px": float(captured["cy"]),
        "area_px": float(captured["area"]),
        "bbox_margin_px": margin,
        "corners_extractable": True,
        "depth_valid_at_corners": bool(
            np.all(np.isfinite(corner_depths))
        ),
        "L_rank": interaction_rank,
        "L_cond": interaction_condition,
        "actual_pose_ok": actual_pose_ok,
    }
    state = {
        "label": label,
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "mask_path": str(mask_path),
        "debug_image_path": str(
            output_dir
            / f"{label}_extractor_outputs"
            / "top_surface_debug.png"
        ),
        "centroid_px": [float(captured["cx"]), float(captured["cy"])],
        "moment_centroid_px": moments["centroid_px"],
        "area_px": float(captured["area"]),
        "moment_area_px": float(moments["area_px"]),
        "area_normalized": float(moments["area_normalized"]),
        "inverse_sqrt_normalized_area": float(
            moments["inverse_sqrt_area"]
        ),
        "raw_extractor_theta_deg": safe_float(captured.get("theta")),
        "raw_principal_theta_deg": current_angle,
        "desired_goal_principal_theta_deg": goal_angle,
        "signed_c2_goal_relative_orientation_error_deg": c2_error,
        "absolute_c2_goal_relative_orientation_error_deg": abs(c2_error),
        "anisotropy": float(moments["anisotropy"]),
        "visibility_margin_px": margin,
        "bbox_xywh": [
            safe_float(captured.get("bbox_x")),
            safe_float(captured.get("bbox_y")),
            safe_float(captured.get("bbox_w")),
            safe_float(captured.get("bbox_h")),
        ],
        "depth_statistics": depth_statistics(depth, mask),
        "corner_depths_m": corner_depths,
        "corner_depth_diagnostics": corner_depth_diagnostics,
        "current_ordered_corners_uv": current_quad,
        "aligned_goal_ordered_corners_uv": aligned_goal,
        "ordered_corner_rmse_norm": float(corner_rmse),
        "ordered_corner_rmse_px": ordered_corner_rmse_px,
        "ordered_corner_errors_px": ordered_corner_errors_px,
        "ordered_corner_error_norm": float(np.linalg.norm(error)),
        "corner_alignment": alignment,
        "generated_goal_centroid_px": goal_centroid,
        "generated_goal_centroid_error_uv_px": (
            generated_goal_centroid_error_uv
        ),
        "generated_goal_centroid_error_px": float(
            np.linalg.norm(generated_goal_centroid_error_uv)
        ),
        "top_plane_normal_camera": top_plane_normal_camera,
        "top_plane_d": safe_float(captured.get("plane_d")),
        "top_plane_inliers": safe_float(captured.get("plane_inliers")),
        "top_plane_total_points": safe_float(captured.get("total_points")),
        "top_plane_ransac_distance_threshold": safe_float(
            captured.get("ransac_distance_threshold")
        ),
        "interaction_matrix_rank": interaction_rank,
        "interaction_matrix_condition": interaction_condition,
        "interaction_matrix_singular_values": singular_values,
        "pose": pose,
        "safety_gates": {
            "mask_valid": bool(moments["mask_valid"]),
            "corners_extractable": True,
            "corner_depths_valid": bool(
                np.all(np.isfinite(corner_depths))
            ),
            "interaction_rank_6": interaction_rank == 6,
            "interaction_condition_below_100": (
                interaction_condition < initializer.HANDOFF_MAX_L_COND
            ),
            "visibility_margin_above_10_px": (
                margin > initializer.HANDOFF_MIN_BBOX_MARGIN_PX
            ),
            "area_in_handoff_range": (
                initializer.HANDOFF_MIN_AREA_PX
                <= float(captured["area"])
                <= initializer.HANDOFF_MAX_AREA_PX
            ),
            "actual_pose_ok": actual_pose_ok,
            "frozen_initializer_handoff_ok": initializer.handoff_ok(
                handoff_row
            ),
        },
        **target_residuals,
    }
    copy_debug_artifact(output_dir, label)
    return state


def reconstruct_h0_top_points_world(
    h0: dict[str, Any],
) -> np.ndarray:
    depth = np.squeeze(np.load(h0["depth_path"])).astype(np.float64)
    mask = cv2.imread(h0["mask_path"], cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(h0["mask_path"])
    points_selected = initializer.backproject_masked_points(
        depth,
        mask,
        min_depth=initializer.CORNER_MIN_DEPTH,
        max_depth=initializer.CORNER_MAX_DEPTH,
        max_points=30000,
    )
    camera = np.asarray(
        h0["pose"]["camera_T_world_convention_matrix"], dtype=float
    )
    position = camera[:3, 3]
    return np.vstack(
        [
            position
            + initializer.selected_camera_delta_to_world(camera, point)
            for point in points_selected
        ]
    )


def predicted_mask_and_metrics(
    points_world: np.ndarray,
    camera_pose: np.ndarray,
    desired_goal_angle_deg: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    selected_points = np.vstack(
        [
            initializer.selected_camera_point_from_world(camera_pose, point)
            for point in points_world
        ]
    )
    depths = selected_points[:, 2]
    positive = np.isfinite(depths) & (depths > 1e-6)
    projected = np.full((len(points_world), 2), np.nan, dtype=float)
    projected[positive, 0] = (
        initializer.FX
        * selected_points[positive, 0]
        / depths[positive]
        + initializer.CX0
    )
    projected[positive, 1] = (
        initializer.FY
        * selected_points[positive, 1]
        / depths[positive]
        + initializer.CY0
    )
    finite_uv = projected[np.all(np.isfinite(projected), axis=1)]
    if finite_uv.shape[0] < 3:
        raise RuntimeError("Too few projected H0 top points")
    hull = cv2.convexHull(finite_uv.astype(np.float32)).reshape(-1, 2)
    minimum = np.min(hull, axis=0)
    maximum = np.max(hull, axis=0)
    margin = float(
        min(
            minimum[0],
            minimum[1],
            IMAGE_WIDTH - 1.0 - maximum[0],
            IMAGE_HEIGHT - 1.0 - maximum[1],
        )
    )
    mask = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
    moments = compute_moment_visual_features(mask, INTRINSICS)
    if not bool(moments["mask_valid"]):
        raise RuntimeError(
            f"Invalid predicted mask: {moments['mask_validity']}"
        )
    theta = float(moments["principal_angle_deg"])
    c2_error = wrap_orientation_error_deg(
        theta, desired_goal_angle_deg, "rectangle_c2"
    )
    predicted_rank: int | None = None
    predicted_condition = math.nan
    predicted_corner_depths: list[float] | None = None
    predicted_condition_status = "not_available"
    try:
        rectangle = cv2.minAreaRect(hull.reshape(-1, 1, 2))
        predicted_quad = initializer.order_points_clockwise(
            cv2.boxPoints(rectangle).astype(np.float64)
        )
        plane_center = np.mean(selected_points[positive], axis=0)
        centered_plane = selected_points[positive] - plane_center
        _values, vectors = np.linalg.eigh(
            centered_plane.T @ centered_plane
            / max(centered_plane.shape[0] - 1, 1)
        )
        plane_normal = vectors[:, 0]
        plane_offset = -float(np.dot(plane_normal, plane_center))
        rays = np.column_stack(
            [
                (predicted_quad[:, 0] - initializer.CX0) / initializer.FX,
                (predicted_quad[:, 1] - initializer.CY0) / initializer.FY,
                np.ones(4, dtype=float),
            ]
        )
        denominators = rays @ plane_normal
        if np.any(np.abs(denominators) <= 1e-12):
            raise RuntimeError("Predicted corner ray is parallel to top plane")
        corner_depths = -plane_offset / denominators
        if not np.all(
            np.isfinite(corner_depths)
            & (corner_depths > initializer.CORNER_MIN_DEPTH)
            & (corner_depths < initializer.CORNER_MAX_DEPTH)
        ):
            raise RuntimeError(
                f"Invalid predicted corner depths: {corner_depths}"
            )
        interaction = initializer.build_corner_L(
            predicted_quad, corner_depths
        )
        singular_values = np.linalg.svd(interaction, compute_uv=False)
        predicted_rank = int(np.linalg.matrix_rank(interaction, tol=1e-8))
        predicted_condition = (
            float(singular_values[0] / singular_values[-1])
            if singular_values[-1] > 1e-12
            else math.inf
        )
        predicted_corner_depths = corner_depths.tolist()
        predicted_condition_status = "available_planar_reprojection"
    except Exception as exc:
        predicted_condition_status = (
            f"not_available:{type(exc).__name__}:{exc}"
        )
    return mask, {
        "positive_depth_count": int(np.count_nonzero(positive)),
        "total_point_count": int(len(points_world)),
        "minimum_depth_m": float(np.min(depths[positive])),
        "maximum_depth_m": float(np.max(depths[positive])),
        "median_depth_m": float(np.median(depths[positive])),
        "centroid_px": moments["centroid_px"],
        "area_px": float(moments["area_px"]),
        "area_normalized": float(moments["area_normalized"]),
        "inverse_sqrt_normalized_area": float(
            moments["inverse_sqrt_area"]
        ),
        "raw_principal_theta_deg": theta,
        "desired_goal_principal_theta_deg": desired_goal_angle_deg,
        "signed_c2_goal_relative_orientation_error_deg": c2_error,
        "absolute_c2_goal_relative_orientation_error_deg": abs(c2_error),
        "visibility_margin_px": margin,
        "projected_hull_uv": hull,
        "interaction_matrix_rank": predicted_rank,
        "interaction_matrix_condition": predicted_condition,
        "predicted_corner_depths_m": predicted_corner_depths,
        "interaction_matrix_diagnostic_status": (
            predicted_condition_status
        ),
    }


def make_optical_rotation_target(
    h0_world_T_camera_optical: np.ndarray,
    signed_optical_rotation_deg: float,
) -> np.ndarray:
    """Post-rotate standard world_T_camera_optical about local optical +Z."""
    h0_optical = np.asarray(
        h0_world_T_camera_optical, dtype=float
    ).reshape(4, 4)
    desired = h0_optical.copy()
    desired[:3, :3] = (
        h0_optical[:3, :3]
        @ rotation_about_z_deg(signed_optical_rotation_deg)
    )
    desired[:3, 3] = h0_optical[:3, 3]
    return desired


def ik_candidate(
    *,
    requested_rotation_deg: float,
    h0: dict[str, Any],
    h0_camera_optical_pose: np.ndarray,
    target_camera_optical_pose: np.ndarray,
    authoritative_tcp_T_camera_optical: np.ndarray,
    live_camera_api_interpretation: str,
    live_ee_api_interpretation: str,
    predicted: dict[str, Any],
    world_T_base: np.ndarray,
    ik_solver: Any,
    q_current: np.ndarray,
    q_h0_actual: np.ndarray,
) -> dict[str, Any]:
    target_camera_optical = np.asarray(
        target_camera_optical_pose, dtype=float
    ).reshape(4, 4)
    mount = np.asarray(
        authoritative_tcp_T_camera_optical, dtype=float
    ).reshape(4, 4)
    desired_ee = target_camera_optical @ initializer.invert_transform(mount)
    reconstructed_camera = desired_ee @ mount
    base_to_ee = initializer.invert_transform(world_T_base) @ desired_ee
    desired_lula = initializer.make_transform(
        base_to_ee[:3, 3], base_to_ee[:3, :3]
    )
    intended_motion = pose_comparison_in_h0_camera(
        h0_camera_optical_pose,
        target_camera_optical,
        h0_camera_optical_pose,
    )
    mount_roundtrip = pose_comparison_in_h0_camera(
        target_camera_optical,
        reconstructed_camera,
        h0_camera_optical_pose,
    )
    expected_axis = np.array(
        [0.0, 0.0, math.copysign(1.0, requested_rotation_deg)],
        dtype=float,
    )
    desired_quaternion = initializer.matrix_to_quat_wxyz(
        desired_lula[:3, :3]
    )
    action, success = ik_solver.compute_inverse_kinematics(
        target_position=desired_lula[:3, 3],
        target_orientation=desired_quaternion,
    )
    q_action = np.asarray(action.joint_positions, dtype=float).reshape(-1)
    q_candidate = q_action[:6]
    delta_current = q_candidate - q_current
    delta_h0 = q_candidate - q_h0_actual
    finite_q = bool(np.all(np.isfinite(q_candidate)))
    gates = {
        "desired_camera_center_preserved_numerically": (
            intended_motion["translation_residual_m"]
            <= TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M
        ),
        "authoritative_mount_roundtrip_translation_numerical": (
            mount_roundtrip["translation_residual_m"]
            <= TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M
        ),
        "authoritative_mount_roundtrip_rotation_numerical": (
            mount_roundtrip["rotation_residual_deg"]
            <= TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG
        ),
        "intended_relative_rotation_is_15_deg": (
            abs(
                intended_motion["rotation_residual_deg"]
                - abs(requested_rotation_deg)
            )
            <= TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG
        ),
        "intended_relative_rotation_axis_is_optical_z": bool(
            np.allclose(
                intended_motion["relative_rotation_axis_h0_camera"],
                expected_axis,
                atol=OPTICAL_AXIS_NUMERICAL_TOLERANCE,
            )
        ),
        "requested_rotation_within_20_deg": (
            abs(requested_rotation_deg)
            <= MAX_EXTRA_OPTICAL_ROTATION_DEG + 1e-9
        ),
        "predicted_all_points_positive_depth": (
            predicted["positive_depth_count"]
            == predicted["total_point_count"]
        ),
        "predicted_minimum_depth_at_least_0p16_m": (
            predicted["minimum_depth_m"] >= PREDICTED_MIN_DEPTH_M
        ),
        "predicted_margin_above_10_px": (
            predicted["visibility_margin_px"]
            > initializer.HANDOFF_MIN_BBOX_MARGIN_PX
        ),
        "predicted_center_inside_safe_border": bool(
            initializer.HANDOFF_MIN_CENTER_BORDER_PX
            < predicted["centroid_px"][0]
            < IMAGE_WIDTH - initializer.HANDOFF_MIN_CENTER_BORDER_PX
            and initializer.HANDOFF_MIN_CENTER_BORDER_PX
            < predicted["centroid_px"][1]
            < IMAGE_HEIGHT - initializer.HANDOFF_MIN_CENTER_BORDER_PX
        ),
        "predicted_area_in_handoff_range": (
            initializer.HANDOFF_MIN_AREA_PX
            <= predicted["area_px"]
            <= initializer.HANDOFF_MAX_AREA_PX
        ),
        "ik_success": bool(success),
        "finite_joint_target": finite_q,
        "initializer_delta_q_norm_within_limit": (
            finite_q
            and float(np.linalg.norm(delta_current))
            <= INITIALIZER_MAX_DELTA_Q_NORM_RAD
        ),
        "initializer_delta_q_max_abs_within_limit": (
            finite_q
            and float(np.max(np.abs(delta_current)))
            <= INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "extra_delta_q_norm_within_limit": (
            finite_q
            and float(np.linalg.norm(delta_h0))
            <= EXTRA_MAX_DELTA_Q_NORM_RAD
        ),
        "extra_delta_q_max_abs_within_limit": (
            finite_q
            and float(np.max(np.abs(delta_h0)))
            <= EXTRA_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "predicted_absolute_c2_error_reduced": (
            predicted[
                "absolute_c2_goal_relative_orientation_error_deg"
            ]
            < h0["absolute_c2_goal_relative_orientation_error_deg"]
        ),
    }
    all_gates_pass = bool(all(gates.values()))
    centroid_shift = float(
        np.linalg.norm(
            np.asarray(predicted["centroid_px"], dtype=float)
            - np.asarray(h0["moment_centroid_px"], dtype=float)
        )
    )
    relative_area_change = float(
        predicted["area_px"] / h0["moment_area_px"] - 1.0
    )
    target_deviation = abs(
        predicted["absolute_c2_goal_relative_orientation_error_deg"]
        - TARGET_ABS_C2_ERROR_DEG
    )
    preservation_penalty = (
        0.002 * centroid_shift
        + 0.2 * abs(relative_area_change)
        + 0.001
        * max(
            0.0,
            h0["visibility_margin_px"]
            - predicted["visibility_margin_px"],
        )
    )
    return {
        "requested_selected_optical_rotation_deg": requested_rotation_deg,
        "target_camera_pose_usd": (
            world_camera_optical_to_raw_camera_api_pose(
                target_camera_optical,
                live_camera_api_interpretation,
            )
        ),
        "target_camera_projection_convention_pose": (
            world_camera_optical_to_saved_camera_prim_pose(
                target_camera_optical
            )
        ),
        "target_ee_pose_usd": world_frame_to_raw_usd_api_pose(
            desired_ee,
            live_ee_api_interpretation,
        ),
        "live_camera_api_interpretation": live_camera_api_interpretation,
        "live_ee_api_interpretation": live_ee_api_interpretation,
        "h0_world_T_camera_optical": h0_camera_optical_pose,
        "target_world_T_camera_optical": target_camera_optical,
        "target_world_T_ee": desired_ee,
        "camera_reconstructed_from_target_ee": reconstructed_camera,
        "authoritative_tcp_T_camera_optical": mount,
        "intended_camera_motion": intended_motion,
        "target_ee_camera_roundtrip": mount_roundtrip,
        "target_lula_ee_pose": desired_lula,
        "q_candidate_arm_rad": q_candidate,
        "delta_q_from_original_current_rad": delta_current,
        "delta_q_from_h0_rad": delta_h0,
        "delta_q_from_h0_norm_rad": float(np.linalg.norm(delta_h0)),
        "delta_q_from_h0_max_abs_rad": float(
            np.max(np.abs(delta_h0))
        ),
        "predicted": predicted,
        "predicted_centroid_shift_px": centroid_shift,
        "predicted_relative_area_change": relative_area_change,
        "target_abs_c2_error_deviation_deg": target_deviation,
        "preservation_penalty": preservation_penalty,
        "selection_score": target_deviation + preservation_penalty,
        "gates": gates,
        "all_pre_application_gates_pass": all_gates_pass,
        "joint_limit_gate_source": (
            "Lula IK success plus frozen initializer current-state locality "
            "and additional H0-to-H1 locality limits"
        ),
    }


def candidate_csv_record(candidate: dict[str, Any]) -> dict[str, Any]:
    predicted = candidate["predicted"]
    record = {
        "requested_selected_optical_rotation_deg": candidate[
            "requested_selected_optical_rotation_deg"
        ],
        "predicted_raw_principal_theta_deg": predicted[
            "raw_principal_theta_deg"
        ],
        "desired_goal_principal_theta_deg": predicted[
            "desired_goal_principal_theta_deg"
        ],
        "predicted_signed_c2_error_deg": predicted[
            "signed_c2_goal_relative_orientation_error_deg"
        ],
        "predicted_absolute_c2_error_deg": predicted[
            "absolute_c2_goal_relative_orientation_error_deg"
        ],
        "predicted_centroid_u_px": predicted["centroid_px"][0],
        "predicted_centroid_v_px": predicted["centroid_px"][1],
        "predicted_area_px": predicted["area_px"],
        "predicted_margin_px": predicted["visibility_margin_px"],
        "predicted_minimum_depth_m": predicted["minimum_depth_m"],
        "predicted_interaction_matrix_rank": predicted[
            "interaction_matrix_rank"
        ],
        "predicted_interaction_matrix_condition": predicted[
            "interaction_matrix_condition"
        ],
        "predicted_interaction_matrix_diagnostic_status": predicted[
            "interaction_matrix_diagnostic_status"
        ],
        "delta_q_from_h0_norm_rad": candidate["delta_q_from_h0_norm_rad"],
        "delta_q_from_h0_max_abs_rad": candidate[
            "delta_q_from_h0_max_abs_rad"
        ],
        "extra_delta_q_norm_threshold_rad": EXTRA_MAX_DELTA_Q_NORM_RAD,
        "extra_delta_q_max_abs_threshold_rad": (
            EXTRA_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "target_abs_c2_error_deviation_deg": candidate[
            "target_abs_c2_error_deviation_deg"
        ],
        "preservation_penalty": candidate["preservation_penalty"],
        "selection_score": candidate["selection_score"],
        "all_pre_application_gates_pass": candidate[
            "all_pre_application_gates_pass"
        ],
        "failed_gates": ";".join(
            key for key, passed in candidate["gates"].items() if not passed
        ),
    }
    record.update(
        {
            f"gate_{key}": bool(passed)
            for key, passed in candidate["gates"].items()
        }
    )
    return record


def handoff_csv_record(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": state["label"],
        "centroid_u_px": state["centroid_px"][0],
        "centroid_v_px": state["centroid_px"][1],
        "area_px": state["area_px"],
        "area_normalized": state["area_normalized"],
        "inverse_sqrt_normalized_area": state[
            "inverse_sqrt_normalized_area"
        ],
        "raw_extractor_theta_deg": state["raw_extractor_theta_deg"],
        "raw_principal_theta_deg": state["raw_principal_theta_deg"],
        "desired_goal_principal_theta_deg": state[
            "desired_goal_principal_theta_deg"
        ],
        "signed_c2_goal_relative_orientation_error_deg": state[
            "signed_c2_goal_relative_orientation_error_deg"
        ],
        "absolute_c2_goal_relative_orientation_error_deg": state[
            "absolute_c2_goal_relative_orientation_error_deg"
        ],
        "visibility_margin_px": state["visibility_margin_px"],
        "median_depth_m": state["depth_statistics"]["median_m"],
        "minimum_depth_m": state["depth_statistics"]["minimum_m"],
        "maximum_depth_m": state["depth_statistics"]["maximum_m"],
        "ordered_corner_rmse_norm": state["ordered_corner_rmse_norm"],
        "ordered_corner_rmse_px": state["ordered_corner_rmse_px"],
        "generated_goal_centroid_error_px": state[
            "generated_goal_centroid_error_px"
        ],
        "top_plane_normal_x": state["top_plane_normal_camera"][0],
        "top_plane_normal_y": state["top_plane_normal_camera"][1],
        "top_plane_normal_z": state["top_plane_normal_camera"][2],
        "interaction_matrix_rank": state["interaction_matrix_rank"],
        "interaction_matrix_condition": state[
            "interaction_matrix_condition"
        ],
        "camera_position_x_m": state["pose"]["camera_position_usd_m"][0],
        "camera_position_y_m": state["pose"]["camera_position_usd_m"][1],
        "camera_position_z_m": state["pose"]["camera_position_usd_m"][2],
        "camera_tilt_from_down_deg": state["pose"][
            "camera_optical_axis_tilt_from_world_down_deg"
        ],
        "frozen_initializer_handoff_ok": state["safety_gates"][
            "frozen_initializer_handoff_ok"
        ],
    }


def state_delta(h0: dict[str, Any], h1: dict[str, Any]) -> dict[str, Any]:
    centroid_shift = np.asarray(h1["centroid_px"], dtype=float) - np.asarray(
        h0["centroid_px"], dtype=float
    )
    camera_shift = np.asarray(
        h1["pose"]["camera_position_usd_m"], dtype=float
    ) - np.asarray(h0["pose"]["camera_position_usd_m"], dtype=float)
    ee_shift = np.asarray(
        h1["pose"]["ee_position_usd_m"], dtype=float
    ) - np.asarray(h0["pose"]["ee_position_usd_m"], dtype=float)
    optical_change = angle_between_deg(
        h0["pose"]["camera_selected_optical_axis_world"],
        h1["pose"]["camera_selected_optical_axis_world"],
    )
    h0_camera = np.asarray(
        h0["pose"]["camera_T_world_convention_matrix"], dtype=float
    )
    h1_camera = np.asarray(
        h1["pose"]["camera_T_world_convention_matrix"], dtype=float
    )
    h0_ee = np.asarray(h0["pose"]["ee_pose_usd"], dtype=float)
    h1_ee = np.asarray(h1["pose"]["ee_pose_usd"], dtype=float)
    joint_delta = (
        np.asarray(h1["pose"]["arm_joints_rad"], dtype=float)
        - np.asarray(h0["pose"]["arm_joints_rad"], dtype=float)
    )
    return {
        "centroid_shift_uv_px": centroid_shift,
        "centroid_shift_norm_px": float(np.linalg.norm(centroid_shift)),
        "area_change_px": float(h1["area_px"] - h0["area_px"]),
        "relative_area_change": float(
            h1["area_px"] / h0["area_px"] - 1.0
        ),
        "relative_area_change_percent": float(
            100.0 * (h1["area_px"] / h0["area_px"] - 1.0)
        ),
        "rho_change": float(
            h1["inverse_sqrt_normalized_area"]
            - h0["inverse_sqrt_normalized_area"]
        ),
        "median_depth_change_m": float(
            h1["depth_statistics"]["median_m"]
            - h0["depth_statistics"]["median_m"]
        ),
        "visibility_margin_change_px": float(
            h1["visibility_margin_px"] - h0["visibility_margin_px"]
        ),
        "raw_principal_theta_change_deg": float(
            h1["raw_principal_theta_deg"]
            - h0["raw_principal_theta_deg"]
        ),
        "signed_c2_error_change_deg": float(
            h1["signed_c2_goal_relative_orientation_error_deg"]
            - h0["signed_c2_goal_relative_orientation_error_deg"]
        ),
        "absolute_c2_error_reduction_deg": float(
            h0["absolute_c2_goal_relative_orientation_error_deg"]
            - h1["absolute_c2_goal_relative_orientation_error_deg"]
        ),
        "condition_number_change": float(
            h1["interaction_matrix_condition"]
            - h0["interaction_matrix_condition"]
        ),
        "interaction_rank_change": int(
            h1["interaction_matrix_rank"] - h0["interaction_matrix_rank"]
        ),
        "camera_position_delta_usd_m": camera_shift,
        "camera_position_delta_norm_m": float(np.linalg.norm(camera_shift)),
        "camera_rotation_delta_deg": (
            initializer.transform_rotation_residual_deg(h1_camera, h0_camera)
        ),
        "h0_camera_to_h1_camera_transform": (
            initializer.invert_transform(h0_camera) @ h1_camera
        ),
        "ee_position_delta_usd_m": ee_shift,
        "ee_position_delta_norm_m": float(np.linalg.norm(ee_shift)),
        "ee_rotation_delta_deg": (
            initializer.transform_rotation_residual_deg(h1_ee, h0_ee)
        ),
        "h0_ee_to_h1_ee_transform": (
            initializer.invert_transform(h0_ee) @ h1_ee
        ),
        "camera_optical_axis_change_deg": optical_change,
        "camera_tilt_change_deg": float(
            h1["pose"]["camera_optical_axis_tilt_from_world_down_deg"]
            - h0["pose"]["camera_optical_axis_tilt_from_world_down_deg"]
        ),
        "arm_joint_delta_rad": joint_delta,
        "arm_joint_delta_norm_rad": float(np.linalg.norm(joint_delta)),
        "arm_joint_delta_max_abs_rad": float(
            np.max(np.abs(joint_delta))
        ),
    }


def predicted_vs_actual_h1(
    predicted: dict[str, Any], actual: dict[str, Any]
) -> dict[str, Any]:
    predicted_centroid = np.asarray(predicted["centroid_px"], dtype=float)
    actual_centroid = np.asarray(actual["moment_centroid_px"], dtype=float)
    centroid_error = actual_centroid - predicted_centroid
    predicted_condition = safe_float(
        predicted.get("interaction_matrix_condition")
    )
    actual_condition = safe_float(actual["interaction_matrix_condition"])
    return {
        "predicted": predicted,
        "actual": {
            "raw_principal_theta_deg": actual["raw_principal_theta_deg"],
            "desired_goal_principal_theta_deg": actual[
                "desired_goal_principal_theta_deg"
            ],
            "signed_c2_goal_relative_orientation_error_deg": actual[
                "signed_c2_goal_relative_orientation_error_deg"
            ],
            "absolute_c2_goal_relative_orientation_error_deg": actual[
                "absolute_c2_goal_relative_orientation_error_deg"
            ],
            "centroid_px": actual["moment_centroid_px"],
            "area_px": actual["moment_area_px"],
            "visibility_margin_px": actual["visibility_margin_px"],
            "interaction_matrix_rank": actual["interaction_matrix_rank"],
            "interaction_matrix_condition": actual_condition,
        },
        "raw_theta_c2_wrapped_error_deg": wrap_orientation_error_deg(
            actual["raw_principal_theta_deg"],
            predicted["raw_principal_theta_deg"],
            "rectangle_c2",
        ),
        "signed_goal_relative_c2_error_difference_deg": float(
            actual["signed_c2_goal_relative_orientation_error_deg"]
            - predicted["signed_c2_goal_relative_orientation_error_deg"]
        ),
        "absolute_goal_relative_c2_error_difference_deg": float(
            actual["absolute_c2_goal_relative_orientation_error_deg"]
            - predicted["absolute_c2_goal_relative_orientation_error_deg"]
        ),
        "centroid_error_uv_px": centroid_error,
        "centroid_error_norm_px": float(np.linalg.norm(centroid_error)),
        "area_error_px": float(actual["moment_area_px"] - predicted["area_px"]),
        "relative_area_error": float(
            actual["moment_area_px"] / predicted["area_px"] - 1.0
        ),
        "margin_error_px": float(
            actual["visibility_margin_px"]
            - predicted["visibility_margin_px"]
        ),
        "condition_number_error": (
            float(actual_condition - predicted_condition)
            if math.isfinite(actual_condition)
            and math.isfinite(predicted_condition)
            else math.nan
        ),
        "rank_difference": (
            int(actual["interaction_matrix_rank"])
            - int(predicted["interaction_matrix_rank"])
            if predicted.get("interaction_matrix_rank") is not None
            else None
        ),
    }


def post_application_validation_gates(
    *,
    candidate: dict[str, Any],
    h0: dict[str, Any],
    h1: dict[str, Any],
    q_current: np.ndarray,
    h1_settle: dict[str, Any],
) -> dict[str, Any]:
    q_h0 = np.asarray(h0["pose"]["arm_joints_rad"], dtype=float)
    q_h1 = np.asarray(h1["pose"]["arm_joints_rad"], dtype=float)
    delta_h0 = q_h1 - q_h0
    delta_current = q_h1 - np.asarray(q_current, dtype=float).reshape(6)
    settle_error = safe_float(h1_settle.get("q_error_norm"), math.inf)
    gates = {
        "pre_application_all_gates_passed": bool(
            candidate["all_pre_application_gates_pass"]
        ),
        "settle_q_error_norm_at_most_0p02_rad": settle_error <= 0.02,
        "actual_initializer_delta_q_norm_within_limit": (
            float(np.linalg.norm(delta_current))
            <= INITIALIZER_MAX_DELTA_Q_NORM_RAD
        ),
        "actual_initializer_delta_q_max_abs_within_limit": (
            float(np.max(np.abs(delta_current)))
            <= INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "actual_extra_delta_q_norm_within_limit": (
            float(np.linalg.norm(delta_h0)) <= EXTRA_MAX_DELTA_Q_NORM_RAD
        ),
        "actual_extra_delta_q_max_abs_within_limit": (
            float(np.max(np.abs(delta_h0)))
            <= EXTRA_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "actual_absolute_c2_error_reduced": (
            h1["absolute_c2_goal_relative_orientation_error_deg"]
            < h0["absolute_c2_goal_relative_orientation_error_deg"]
        ),
    }
    gates.update(
        {
            f"actual_h1_{name}": bool(passed)
            for name, passed in h1["safety_gates"].items()
        }
    )
    return {
        "gates": gates,
        "all_post_application_gates_pass": bool(all(gates.values())),
        "failed_gates": [
            name for name, passed in gates.items() if not passed
        ],
        "settle_q_error_norm_rad": settle_error,
        "actual_delta_q_from_h0_norm_rad": float(
            np.linalg.norm(delta_h0)
        ),
        "actual_delta_q_from_h0_max_abs_rad": float(
            np.max(np.abs(delta_h0))
        ),
        "actual_delta_q_from_original_current_norm_rad": float(
            np.linalg.norm(delta_current)
        ),
        "actual_delta_q_from_original_current_max_abs_rad": float(
            np.max(np.abs(delta_current))
        ),
        "thresholds": {
            "settle_q_error_norm_max_rad": 0.02,
            "extra_delta_q_norm_max_rad": EXTRA_MAX_DELTA_Q_NORM_RAD,
            "extra_delta_q_max_abs_rad": EXTRA_MAX_DELTA_Q_MAX_ABS_RAD,
            "initializer_delta_q_norm_max_rad": (
                INITIALIZER_MAX_DELTA_Q_NORM_RAD
            ),
            "initializer_delta_q_max_abs_rad": (
                INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD
            ),
        },
    }


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def print_state(label: str, state: dict[str, Any]) -> None:
    print(f"{label}:")
    print(f"  centroid = {state['centroid_px']}")
    print(f"  area = {state['area_px']:.1f}")
    print(f"  raw principal theta = {state['raw_principal_theta_deg']:.3f} deg")
    print(
        "  goal principal theta = "
        f"{state['desired_goal_principal_theta_deg']:.3f} deg"
    )
    print(
        "  signed C2 goal-relative error = "
        f"{state['signed_c2_goal_relative_orientation_error_deg']:.3f} deg"
    )
    print(
        "  absolute C2 error = "
        f"{state['absolute_c2_goal_relative_orientation_error_deg']:.3f} deg"
    )
    print(f"  cond = {state['interaction_matrix_condition']:.3f}")
    print(f"  rank = {state['interaction_matrix_rank']}")
    print(f"  visibility margin = {state['visibility_margin_px']:.1f} px")
    print(
        "  depth min/median/max = "
        f"{state['depth_statistics']['minimum_m']:.6f}/"
        f"{state['depth_statistics']['median_m']:.6f}/"
        f"{state['depth_statistics']['maximum_m']:.6f} m"
    )
    print(f"  top-plane normal = {state['top_plane_normal_camera']}")
    print(
        "  ordered-corner RMSE = "
        f"{state['ordered_corner_rmse_px']:.3f} px / "
        f"{state['ordered_corner_rmse_norm']:.6f} normalized"
    )
    print(
        "  generated-goal centroid error = "
        f"{state['generated_goal_centroid_error_px']:.3f} px"
    )


def run_saved_transform_audit(args: argparse.Namespace) -> dict[str, Any]:
    saved = json.loads(args.saved_diagnostic_json.read_text(encoding="utf-8"))
    metadata = json.loads(
        (args.sample_dir / "metadata.json").read_text(encoding="utf-8")
    )
    orientation_payload = json.loads(
        shadow.ORIENTATION_JSON.read_text(encoding="utf-8")
    )
    mount_metadata = np.asarray(
        metadata["tcp_T_camera_optical"], dtype=float
    ).reshape(4, 4)
    mount_verified = np.asarray(
        orientation_payload["fixed_tcp_T_camera_optical"], dtype=float
    ).reshape(4, 4)
    mount_residual = pose_comparison_in_h0_camera(
        mount_verified, mount_metadata, np.eye(4, dtype=float)
    )
    if (
        mount_residual["translation_residual_m"] > 1e-9
        or mount_residual["rotation_residual_deg"] > 1e-7
    ):
        raise RuntimeError(
            "Dataset metadata camera mount differs from verified fixed mount"
        )

    h0_record = saved["original_h0"]["pose"]
    h1_record = saved["actual_h1"]["pose"]
    candidate = saved["h1_pre_application_candidate"]

    # A: actual H0 optical pose, independently reconstructed from camera prim
    # and from the actual EE/TCP plus the authoritative fixed camera mount.
    A = saved_camera_prim_pose_to_world_camera_optical(
        h0_record["camera_T_world_convention_matrix"]
    )
    h0_ee = saved_usd_pose_to_world_frame(h0_record["ee_pose_usd"])
    A_from_h0_ee = h0_ee @ mount_verified

    # B: same optical centre, +15 degrees about the authoritative local
    # OpenCV optical +Z axis. With standard parent_T_child transforms this is
    # a post-multiplication by Rz(+15).
    B = A.copy()
    B[:3, :3] = A[:3, :3] @ rotation_about_z_deg(
        H1_REQUESTED_OPTICAL_ROTATION_DEG
    )

    # C and D: authoritative camera->TCP composition and its exact forward
    # reconstruction. B and D should be identity-equivalent numerically.
    C = B @ initializer.invert_transform(mount_verified)
    D = C @ mount_verified

    # E: saved actual H1 optical camera pose, again cross-checked through the
    # measured actual EE and fixed mount.
    E = saved_camera_prim_pose_to_world_camera_optical(
        h1_record["camera_T_world_convention_matrix"]
    )
    actual_h1_ee = saved_usd_pose_to_world_frame(h1_record["ee_pose_usd"])
    E_from_actual_h1_ee = actual_h1_ee @ mount_verified

    # The prior live diagnostic formed these targets using the saved USD
    # world-to-frame rotations as if they were standard homogeneous rotations.
    # Convert the saved targets to authoritative standard frame semantics here
    # so that chain-stage residuals are directly comparable.
    saved_target_camera_optical = (
        saved_camera_prim_pose_to_world_camera_optical(
            candidate["target_camera_pose_usd"]
        )
    )
    saved_target_ee = saved_usd_pose_to_world_frame(
        candidate["target_ee_pose_usd"]
    )
    camera_from_saved_target_ee = saved_target_ee @ mount_verified

    saved_lula_target = np.asarray(
        candidate["target_lula_ee_pose"], dtype=float
    ).reshape(4, 4)
    inferred_world_T_base = np.eye(4, dtype=float)
    inferred_world_T_base[:3, 3] = (
        saved_target_ee[:3, 3] - saved_lula_target[:3, 3]
    )
    ee_reconstructed_from_saved_lula = (
        inferred_world_T_base @ saved_lula_target
    )

    q_target = np.asarray(candidate["q_candidate_arm_rad"], dtype=float)
    q_actual = np.asarray(h1_record["arm_joints_rad"], dtype=float)
    q_error = q_actual - q_target

    comparisons = {
        "A_actual_H0_camera_vs_A_reconstructed_from_H0_EE": (
            pose_comparison_in_h0_camera(A, A_from_h0_ee, A)
        ),
        "A_actual_H0_camera_to_B_intended_H1_camera": (
            pose_comparison_in_h0_camera(A, B, A)
        ),
        "B_intended_H1_camera_vs_D_forward_reconstructed_camera": (
            pose_comparison_in_h0_camera(B, D, A)
        ),
        "A_actual_H0_camera_to_E_actual_H1_camera": (
            pose_comparison_in_h0_camera(A, E, A)
        ),
        "B_intended_H1_camera_vs_E_actual_H1_camera": (
            pose_comparison_in_h0_camera(B, E, A)
        ),
        "E_actual_H1_camera_vs_E_reconstructed_from_actual_H1_EE": (
            pose_comparison_in_h0_camera(E, E_from_actual_h1_ee, A)
        ),
        "B_intended_vs_saved_target_camera_after_convention_conversion": (
            pose_comparison_in_h0_camera(B, saved_target_camera_optical, A)
        ),
        "A_actual_H0_vs_saved_target_camera_after_convention_conversion": (
            pose_comparison_in_h0_camera(A, saved_target_camera_optical, A)
        ),
        "saved_target_camera_vs_camera_reconstructed_from_saved_target_EE": (
            pose_comparison_in_h0_camera(
                saved_target_camera_optical,
                camera_from_saved_target_ee,
                A,
            )
        ),
        "B_intended_vs_camera_reconstructed_from_saved_target_EE": (
            pose_comparison_in_h0_camera(B, camera_from_saved_target_ee, A)
        ),
        "saved_target_EE_vs_actual_H1_EE": (
            pose_comparison_in_h0_camera(
                saved_target_ee, actual_h1_ee, A
            )
        ),
        "saved_target_EE_vs_EE_reconstructed_from_saved_Lula_target": (
            pose_comparison_in_h0_camera(
                saved_target_ee,
                ee_reconstructed_from_saved_lula,
                A,
            )
        ),
        "C_authoritative_desired_EE_vs_saved_target_EE": (
            pose_comparison_in_h0_camera(C, saved_target_ee, A)
        ),
        "C_authoritative_desired_EE_vs_actual_H1_EE": (
            pose_comparison_in_h0_camera(C, actual_h1_ee, A)
        ),
    }

    near_identity_position_m = 1e-8
    near_identity_rotation_deg = 1e-5

    def comparison_is_identity(name: str) -> bool:
        item = comparisons[name]
        return bool(
            item["translation_residual_m"] <= near_identity_position_m
            and item["rotation_residual_deg"]
            <= near_identity_rotation_deg
        )

    chain_checks = {
        "authoritative_mount_matches_metadata": True,
        "H0_camera_prim_matches_H0_EE_times_fixed_mount": (
            comparison_is_identity(
                "A_actual_H0_camera_vs_A_reconstructed_from_H0_EE"
            )
        ),
        "intended_B_preserves_H0_camera_center": bool(
            comparisons["A_actual_H0_camera_to_B_intended_H1_camera"][
                "translation_residual_m"
            ]
            <= near_identity_position_m
        ),
        "intended_B_is_plus15_about_H0_optical_z": bool(
            abs(
                comparisons[
                    "A_actual_H0_camera_to_B_intended_H1_camera"
                ]["rotation_residual_deg"]
                - H1_REQUESTED_OPTICAL_ROTATION_DEG
            )
            <= 1e-8
            and np.allclose(
                comparisons[
                    "A_actual_H0_camera_to_B_intended_H1_camera"
                ]["relative_rotation_axis_h0_camera"],
                [0.0, 0.0, 1.0],
                atol=1e-8,
            )
        ),
        "B_to_C_to_D_fixed_mount_roundtrip_is_identity": (
            comparison_is_identity(
                "B_intended_H1_camera_vs_D_forward_reconstructed_camera"
            )
        ),
        "actual_H1_camera_prim_matches_actual_H1_EE_times_fixed_mount": (
            comparison_is_identity(
                "E_actual_H1_camera_vs_E_reconstructed_from_actual_H1_EE"
            )
        ),
        "saved_Lula_target_reconstructs_saved_target_EE": (
            comparison_is_identity(
                "saved_target_EE_vs_EE_reconstructed_from_saved_Lula_target"
            )
        ),
        "articulation_reached_saved_target_EE": bool(
            comparisons["saved_target_EE_vs_actual_H1_EE"][
                "translation_residual_m"
            ]
            <= 1e-3
            and comparisons["saved_target_EE_vs_actual_H1_EE"][
                "rotation_residual_deg"
            ]
            <= 0.1
        ),
        "articulation_reached_saved_target_joints": bool(
            np.linalg.norm(q_error) <= 0.02
        ),
        "actual_H1_matches_intended_B": comparison_is_identity(
            "B_intended_H1_camera_vs_E_actual_H1_camera"
        ),
    }

    audit = {
        "sample_id": SAMPLE_ID,
        "mode": "saved_transform_application_sanity_audit_no_motion",
        "isaac_started": False,
        "robot_motion_commanded": False,
        "ibvs_executed": False,
        "source_diagnostic_json": str(args.saved_diagnostic_json),
        "transform_conventions": {
            "standard_transform": (
                "parent_T_child maps child-frame column coordinates into "
                "parent-frame coordinates"
            ),
            "saved_usd_pose_rotation": (
                "world-to-frame rotation with world-frame translation; "
                "transpose rotation before homogeneous composition"
            ),
            "camera_optical": "OpenCV +x right, +y down, +z forward",
            "intended_H1_rotation": (
                "world_T_camera_H1 = world_T_camera_H0 @ Rz(+15deg) "
                "at unchanged camera centre"
            ),
            "fixed_mount_semantics": (
                "tcp_T_camera_optical; world_T_camera_optical = "
                "world_T_tcp @ tcp_T_camera_optical"
            ),
        },
        "authoritative_fixed_tcp_T_camera_optical": pose_summary(
            mount_verified
        ),
        "mount_metadata_vs_verified": mount_residual,
        "poses": {
            "A_actual_H0_camera_optical": pose_summary(A),
            "A_reconstructed_from_actual_H0_EE": pose_summary(A_from_h0_ee),
            "B_intended_H1_camera_optical": pose_summary(B),
            "C_authoritative_desired_H1_EE": pose_summary(C),
            "D_camera_reconstructed_from_C_desired_EE": pose_summary(D),
            "E_actual_H1_camera_optical": pose_summary(E),
            "actual_H0_EE": pose_summary(h0_ee),
            "actual_H1_EE": pose_summary(actual_h1_ee),
            "E_reconstructed_from_actual_H1_EE": pose_summary(
                E_from_actual_h1_ee
            ),
            "saved_prior_target_camera_optical_after_conversion": (
                pose_summary(saved_target_camera_optical)
            ),
            "saved_prior_desired_H1_EE_after_conversion": pose_summary(
                saved_target_ee
            ),
            "camera_reconstructed_from_saved_prior_desired_EE": (
                pose_summary(camera_from_saved_target_ee)
            ),
            "saved_prior_Lula_target": pose_summary(saved_lula_target),
            "EE_reconstructed_from_saved_prior_Lula_target": pose_summary(
                ee_reconstructed_from_saved_lula
            ),
            "inferred_world_T_base_for_saved_Lula_target": pose_summary(
                inferred_world_T_base
            ),
        },
        "comparisons": comparisons,
        "joint_application": {
            "target_q_arm_rad": q_target,
            "actual_q_arm_rad": q_actual,
            "q_error_rad": q_error,
            "q_error_norm_rad": float(np.linalg.norm(q_error)),
            "q_error_max_abs_rad": float(np.max(np.abs(q_error))),
        },
        "identity_tolerances": {
            "position_m": near_identity_position_m,
            "rotation_deg": near_identity_rotation_deg,
        },
        "chain_checks": chain_checks,
        "diagnosis": {
            "camera_target_construction_or_convention_issue": bool(
                not comparison_is_identity(
                    "B_intended_vs_saved_target_camera_after_convention_conversion"
                )
            ),
            "authoritative_fixed_mount_composition_issue": bool(
                not chain_checks[
                    "B_to_C_to_D_fixed_mount_roundtrip_is_identity"
                ]
            ),
            "prior_mixed_convention_camera_to_EE_composition_issue": bool(
                not comparison_is_identity(
                    "saved_target_camera_vs_camera_reconstructed_from_saved_target_EE"
                )
            ),
            "saved_Lula_base_mapping_issue_for_saved_target": bool(
                not chain_checks[
                    "saved_Lula_target_reconstructs_saved_target_EE"
                ]
            ),
            "articulation_application_issue": bool(
                not chain_checks["articulation_reached_saved_target_EE"]
                or not chain_checks[
                    "articulation_reached_saved_target_joints"
                ]
            ),
            "camera_axis_or_fixed_mount_measurement_issue": bool(
                not chain_checks[
                    "H0_camera_prim_matches_H0_EE_times_fixed_mount"
                ]
                or not chain_checks[
                    "actual_H1_camera_prim_matches_actual_H1_EE_times_fixed_mount"
                ]
            ),
            "camera_axis_measurement_and_fixed_mount_are_self_consistent": bool(
                chain_checks[
                    "H0_camera_prim_matches_H0_EE_times_fixed_mount"
                ]
                and chain_checks[
                    "actual_H1_camera_prim_matches_actual_H1_EE_times_fixed_mount"
                ]
            ),
            "likely_root_cause": (
                "The prior target builder reverses the requested local optical "
                "yaw when its saved USD camera rotation is converted to the "
                "authoritative optical frame, and then composes saved USD "
                "world-to-frame rotation records as standard homogeneous "
                "world_T_frame transforms. The authoritative optical-frame "
                "B->C->D fixed-mount chain is internally exact, while Lula and "
                "the articulation accurately reached the different EE target "
                "produced by that mixed-convention path."
            ),
        },
    }
    args.audit_output_json.write_text(
        json.dumps(to_jsonable(audit), indent=2, allow_nan=True),
        encoding="utf-8",
    )
    print(json.dumps(to_jsonable(audit), indent=2, allow_nan=True))
    print(f"[audit] saved: {args.audit_output_json}")
    return audit


def run_live_diagnostic(
    args: argparse.Namespace,
    selected_json: Path,
) -> dict[str, Any]:
    # Importing this established runner creates the one SimulationApp used by
    # the live diagnostic. The frozen initializer subprocess has already ended.
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned = geometry.learned
    replay = geometry.replay
    v8 = geometry.v8
    base = geometry.base
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    selected_payload = json.loads(selected_json.read_text())
    q_geometric = shadow.parse_q_candidate(selected_payload)
    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])
    authoritative_mount = np.asarray(
        metadata["tcp_T_camera_optical"], dtype=float
    ).reshape(4, 4)
    verified_orientation_payload = json.loads(
        shadow.ORIENTATION_JSON.read_text(encoding="utf-8")
    )
    verified_mount = np.asarray(
        verified_orientation_payload["fixed_tcp_T_camera_optical"],
        dtype=float,
    ).reshape(4, 4)
    if not np.allclose(authoritative_mount, verified_mount, atol=1e-9):
        raise RuntimeError(
            "Sample metadata tcp_T_camera_optical differs from verified mount"
        )

    geometry.SAMPLE_ID = SAMPLE_ID
    geometry.SAMPLE_DIR = args.sample_dir
    geometry.OUTPUT_DIR = args.output_dir
    geometry.DEFAULT_OUTPUT_DIR = args.output_dir
    geometry.GEOMETRIC_SELECTED_JSON = selected_json
    learned.SAMPLE_ID = SAMPLE_ID
    learned.SAMPLE_DIR = args.sample_dir
    learned.DATASET_SAMPLE_DIR = args.sample_dir
    learned.OUTPUT_DIR = args.output_dir
    learned.configure_analytical_corner_object_dimensions(dimensions)
    replay.SAMPLE_ID = SAMPLE_ID
    replay.SAMPLE_DIR = args.sample_dir
    replay.OUTPUT_DIR = args.output_dir
    v8.SAMPLE_DIR = args.sample_dir
    v8.OUTPUT_DIR = args.output_dir
    v8.num.ARTIFACT_MODE = "full"
    base.METADATA_PATH = args.sample_dir / "metadata.json"
    base.SCENE_USD = Path(metadata["scene_path"]).expanduser().resolve()
    base.ROBOT_PATH = str(metadata.get("robot_path", "/World/ur10"))
    base.CAMERA_PATH = str(
        metadata.get("camera_path", "/World/ur10/ee_link/EIH_Camera")
    )
    base.CUBE_PATH = str(metadata.get("cube_path", "/World/object_cube"))
    learned.CAMERA_PRIM_PATH = base.CAMERA_PATH

    (
        goal_legacy_features,
        goal_quad,
        _goal_corner_norm,
        goal_mask_path,
        goal_record,
    ) = geometry.build_geometry_adaptive_goal_reference(
        sample_id=SAMPLE_ID,
        output_dir=args.output_dir,
        required_margin_px=10,
        authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
        orientation_json=shadow.ORIENTATION_JSON,
        metadata=metadata,
    )
    desired_moments = compute_moment_visual_features(
        goal_mask_path, INTRINSICS
    )
    desired_angle = float(desired_moments["principal_angle_deg"])

    print("[diagnostic] opening Sample 14 scene")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(
        base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10")
    )
    world.reset()
    from pxr import Gf, Usd, UsdGeom

    stage = world.stage
    object_geometry = geometry.configure_runtime_object_geometry(
        stage=stage,
        world=world,
        Usd=Usd,
        UsdGeom=UsdGeom,
        Gf=Gf,
        prim_path=base.CUBE_PATH,
        requested_object_dimensions_m=dimensions,
    )
    try:
        robot.initialize()
    except Exception:
        pass
    base.setup_default_lighting(stage)
    base.set_cube_pose_usd(stage, metadata["current_cube_pose"])
    for _ in range(40):
        world.step(render=True)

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

    lula_config = load_supported_lula_kinematics_solver_config("UR10")
    lula_solver = LulaKinematicsSolver(**lula_config)
    ik_solver = ArticulationKinematicsSolver(
        robot, lula_solver, initializer.EE_FRAME_NAME
    )

    summary: dict[str, Any] = {
        "sample_id": SAMPLE_ID,
        "pipeline": "geometric_handoff_c2_yaw_corrected_h1_validation_v3",
        "ibvs_executed": False,
        "candidate_motion_commanded": False,
        "commanded_candidate_count_maximum": 1,
        "target_absolute_c2_error_deg": TARGET_ABS_C2_ERROR_DEG,
        "h1_requested_optical_rotation_deg": (
            H1_REQUESTED_OPTICAL_ROTATION_DEG
        ),
        "maximum_extra_optical_rotation_deg": (
            MAX_EXTRA_OPTICAL_ROTATION_DEG
        ),
        "unchanged_locality_thresholds": {
            "extra_delta_q_norm_max_rad": EXTRA_MAX_DELTA_Q_NORM_RAD,
            "extra_delta_q_max_abs_rad": EXTRA_MAX_DELTA_Q_MAX_ABS_RAD,
            "initializer_delta_q_norm_max_rad": (
                INITIALIZER_MAX_DELTA_Q_NORM_RAD
            ),
            "initializer_delta_q_max_abs_rad": (
                INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD
            ),
        },
        "selected_candidate_metrics_json": str(selected_json),
        "selected_geometric_candidate": selected_payload,
        "runtime_object_geometry": object_geometry,
        "authoritative_tcp_T_camera_optical": authoritative_mount,
        "camera_target_convention": (
            "standard world_T_camera_optical, local optical-Z post-rotation, "
            "world_T_EE = world_T_camera_optical @ "
            "inverse(tcp_T_camera_optical)"
        ),
        "generated_goal": goal_record,
        "desired_goal_principal_theta_deg": desired_angle,
        "restoration": {"attempted": False, "succeeded": False},
    }
    failure: BaseException | None = None
    try:
        print("[diagnostic] settling original Sample 14 current state")
        current_settle = replay.settle_to_joint_pose(
            world,
            robot,
            q_current,
            "c2_yaw_diagnostic_current_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        pre_init = measure_state(
            label="pre_init",
            output_dir=args.output_dir,
            goal_legacy_features=goal_legacy_features,
            desired_moments=desired_moments,
            goal_quad=goal_quad,
            geometry=geometry,
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            robot=robot,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
        )

        print("[diagnostic] applying frozen geometric handoff H0")
        h0_settle = replay.settle_to_joint_pose(
            world,
            robot,
            q_geometric,
            "c2_yaw_diagnostic_original_h0",
            n_fallback_apply=1800,
            n_settle=220,
        )
        h0 = measure_state(
            label="original_h0",
            output_dir=args.output_dir,
            goal_legacy_features=goal_legacy_features,
            desired_moments=desired_moments,
            goal_quad=goal_quad,
            geometry=geometry,
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            robot=robot,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
        )
        if not h0["safety_gates"]["frozen_initializer_handoff_ok"]:
            raise RuntimeError(
                "H0 recapture failed the frozen initializer handoff gates"
            )

        live_h0_convention_audit = resolve_live_h0_camera_convention(
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
            tcp_T_camera_optical=authoritative_mount,
        )
        summary["live_h0_camera_convention_audit"] = (
            live_h0_convention_audit
        )
        h0_camera_optical = np.asarray(
            live_h0_convention_audit[
                "selected_standard_world_T_camera_optical"
            ],
            dtype=float,
        )
        h0_ee_world = np.asarray(
            live_h0_convention_audit["selected_standard_world_T_ee"],
            dtype=float,
        )
        h0_mount_check = live_h0_convention_audit[
            "final_mount_consistency"
        ]
        raw_camera_comparison = live_h0_convention_audit[
            "camera_rotation_alternatives_with_selected_EE"
        ]["raw_R_is_frame_to_world"]
        transposed_camera_comparison = live_h0_convention_audit[
            "camera_rotation_alternatives_with_selected_EE"
        ]["raw_R_is_world_to_frame"]
        print("\nLIVE H0 camera convention audit:")
        print(
            "  raw API convention = camera: "
            f"{live_h0_convention_audit['selected_camera_interpretation']}, "
            "EE: "
            f"{live_h0_convention_audit['selected_ee_interpretation']}"
        )
        print(
            "  raw-vs-EE mount residual = "
            f"{raw_camera_comparison['translation_residual_m']:.9e} m / "
            f"{raw_camera_comparison['rotation_residual_deg']:.9e} deg"
        )
        print(
            "  transposed-vs-EE mount residual = "
            f"{transposed_camera_comparison['translation_residual_m']:.9e} m / "
            f"{transposed_camera_comparison['rotation_residual_deg']:.9e} deg"
        )
        print(
            "  selected standard world_T_camera_optical =\n"
            f"{h0_camera_optical}"
        )
        print(
            "  final mount consistency residual = "
            f"{h0_mount_check['translation_residual_m']:.9e} m / "
            f"{h0_mount_check['rotation_residual_deg']:.9e} deg"
        )
        if not live_h0_convention_audit["final_mount_consistency_pass"]:
            raise RuntimeError(
                "Actual H0 camera optical pose disagrees with H0 EE and "
                "authoritative fixed mount under all explicit R_raw/R_raw.T "
                "interpretations"
            )
        base_raw = read_raw_usd_pose_for_convention_audit(
            stage, UsdGeom, Usd, initializer.BASE_LINK_PATH
        )
        world_T_base = standard_pose_from_raw_usd(
            base_raw,
            live_h0_convention_audit["selected_ee_interpretation"],
        )
        summary["live_base_pose_for_lula_mapping"] = {
            "raw": base_raw,
            "selected_standard_world_T_base": world_T_base,
            "interpretation": live_h0_convention_audit[
                "selected_ee_interpretation"
            ],
        }
        top_points_world = reconstruct_h0_top_points_world(h0)

        direction_predictions: list[dict[str, Any]] = []
        for signed_rotation in (
            -H1_REQUESTED_OPTICAL_ROTATION_DEG,
            H1_REQUESTED_OPTICAL_ROTATION_DEG,
        ):
            direction_camera_optical = make_optical_rotation_target(
                h0_camera_optical, signed_rotation
            )
            direction_camera_saved = (
                world_camera_optical_to_saved_camera_prim_pose(
                    direction_camera_optical
                )
            )
            direction_mask, direction_metrics = predicted_mask_and_metrics(
                top_points_world,
                direction_camera_saved,
                desired_angle,
            )
            direction_path = args.output_dir / (
                "predicted_direction_"
                f"{'plus' if signed_rotation > 0 else 'minus'}15_mask.png"
            )
            if not cv2.imwrite(str(direction_path), direction_mask):
                raise RuntimeError(
                    f"Failed to write direction mask: {direction_path}"
                )
            direction_metrics["predicted_mask_path"] = str(direction_path)
            direction_predictions.append(
                {
                    "signed_optical_rotation_deg": signed_rotation,
                    "target_world_T_camera_optical": (
                        direction_camera_optical
                    ),
                    "target_camera_pose_usd": direction_camera_saved,
                    "predicted": direction_metrics,
                }
            )

        selected_direction = min(
            direction_predictions,
            key=lambda item: item["predicted"][
                "absolute_c2_goal_relative_orientation_error_deg"
            ],
        )
        requested_rotation = float(
            selected_direction["signed_optical_rotation_deg"]
        )
        target_camera_optical = np.asarray(
            selected_direction["target_world_T_camera_optical"],
            dtype=float,
        )
        predicted = selected_direction["predicted"]
        if not (
            predicted["absolute_c2_goal_relative_orientation_error_deg"]
            < h0["absolute_c2_goal_relative_orientation_error_deg"]
        ):
            raise RuntimeError(
                "Neither authoritative optical-Z direction reduces H0 C2 error"
            )

        candidate = ik_candidate(
            requested_rotation_deg=requested_rotation,
            h0=h0,
            h0_camera_optical_pose=h0_camera_optical,
            target_camera_optical_pose=target_camera_optical,
            authoritative_tcp_T_camera_optical=authoritative_mount,
            live_camera_api_interpretation=(
                live_h0_convention_audit[
                    "selected_camera_interpretation"
                ]
            ),
            live_ee_api_interpretation=(
                live_h0_convention_audit["selected_ee_interpretation"]
            ),
            predicted=predicted,
            world_T_base=world_T_base,
            ik_solver=ik_solver,
            q_current=q_current,
            q_h0_actual=np.asarray(
                h0["pose"]["arm_joints_rad"], dtype=float
            ),
        )
        write_csv(
            args.output_dir / "h1_pre_application_candidate.csv",
            [candidate_csv_record(candidate)],
        )
        print(
            "[diagnostic] corrected H1 direction selected: "
            f"{requested_rotation:+.1f} deg about authoritative optical Z"
        )
        print("[diagnostic] corrected H1 pre-application gates")
        for gate_name, gate_passed in candidate["gates"].items():
            print(f"  pre gate {gate_name}: {gate_passed}")
        print(
            "  all pre-application gates pass: "
            f"{candidate['all_pre_application_gates_pass']}"
        )
        if not candidate["all_pre_application_gates_pass"]:
            failed_gates = [
                name
                for name, passed in candidate["gates"].items()
                if not passed
            ]
            raise RuntimeError(
                "Corrected H1 failed recomputed pre-application gates: "
                f"{failed_gates}"
            )

        print("[diagnostic] applying approved corrected H1 once")
        h1_settle = replay.settle_to_joint_pose(
            world,
            robot,
            np.asarray(candidate["q_candidate_arm_rad"], dtype=float),
            "c2_yaw_diagnostic_actual_corrected_h1",
            n_fallback_apply=1800,
            n_settle=220,
        )
        summary["candidate_motion_commanded"] = True
        h1 = measure_state(
            label="actual_corrected_h1",
            output_dir=args.output_dir,
            goal_legacy_features=goal_legacy_features,
            desired_moments=desired_moments,
            goal_quad=goal_quad,
            geometry=geometry,
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            robot=robot,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
            desired_camera_pose=np.asarray(
                candidate["target_camera_pose_usd"], dtype=float
            ),
        )
        h0_to_h1 = state_delta(h0, h1)
        prediction_comparison = predicted_vs_actual_h1(predicted, h1)
        live_h1_convention_audit = resolve_live_h0_camera_convention(
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
            tcp_T_camera_optical=authoritative_mount,
        )
        actual_h1_camera_optical = np.asarray(
            live_h1_convention_audit[
                "selected_standard_world_T_camera_optical"
            ],
            dtype=float,
        )
        intended_camera_delta = pose_comparison_in_h0_camera(
            h0_camera_optical,
            target_camera_optical,
            h0_camera_optical,
        )
        actual_camera_delta = pose_comparison_in_h0_camera(
            h0_camera_optical,
            actual_h1_camera_optical,
            h0_camera_optical,
        )
        target_camera_residual = pose_comparison_in_h0_camera(
            target_camera_optical,
            actual_h1_camera_optical,
            h0_camera_optical,
        )
        post_validation = post_application_validation_gates(
            candidate=candidate,
            h0=h0,
            h1=h1,
            q_current=q_current,
            h1_settle=h1_settle,
        )
        critical_acceptance = {
            "actual_camera_center_approximately_fixed": bool(
                target_camera_residual["translation_residual_m"]
                <= initializer.MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M
            ),
            "actual_camera_rotation_matches_intended_optical_z_motion": bool(
                target_camera_residual["rotation_residual_deg"]
                <= initializer.MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG
            ),
            "actual_absolute_c2_error_decreased": bool(
                h1["absolute_c2_goal_relative_orientation_error_deg"]
                < h0["absolute_c2_goal_relative_orientation_error_deg"]
            ),
            "actual_visibility_remains_valid": bool(
                h1["safety_gates"]["frozen_initializer_handoff_ok"]
            ),
            "actual_H1_live_mount_consistency_pass": bool(
                live_h1_convention_audit["final_mount_consistency_pass"]
            ),
            "live_camera_API_convention_remained_consistent": bool(
                live_h1_convention_audit[
                    "selected_camera_interpretation"
                ]
                == live_h0_convention_audit[
                    "selected_camera_interpretation"
                ]
                and live_h1_convention_audit[
                    "selected_ee_interpretation"
                ]
                == live_h0_convention_audit[
                    "selected_ee_interpretation"
                ]
            ),
        }
        post_validation["critical_acceptance_checks"] = critical_acceptance
        post_validation["all_critical_acceptance_checks_pass"] = bool(
            all(critical_acceptance.values())
        )

        summary.update(
            {
                "settle": {
                    "current_reference": current_settle,
                    "original_h0": h0_settle,
                    "actual_corrected_h1": h1_settle,
                },
                "pre_init": pre_init,
                "original_h0": h0,
                "h0_world_T_camera_optical": h0_camera_optical,
                "h0_camera_fixed_mount_roundtrip": h0_mount_check,
                "optical_direction_predictions": direction_predictions,
                "selected_signed_optical_rotation_deg": requested_rotation,
                "h1_pre_application_candidate": candidate,
                "actual_h1": h1,
                "actual_h1_world_T_camera_optical": (
                    actual_h1_camera_optical
                ),
                "live_h1_camera_convention_audit": (
                    live_h1_convention_audit
                ),
                "h0_to_actual_h1_delta": h0_to_h1,
                "intended_camera_delta": intended_camera_delta,
                "actual_camera_delta": actual_camera_delta,
                "target_camera_vs_actual_camera": target_camera_residual,
                "predicted_h1_vs_actual_h1": prediction_comparison,
                "post_application_validation": post_validation,
                "candidate_motion_commanded": True,
                "completed": True,
                "stop_reason": (
                    "actual_corrected_h1_validated_stopped_before_ibvs"
                ),
            }
        )
        write_csv(
            args.output_dir / "handoff_metrics.csv",
            [
                handoff_csv_record(pre_init),
                handoff_csv_record(h0),
                handoff_csv_record(h1),
            ],
        )

        print("\n=== Sample 14 corrected optical-frame H1 validation ===")
        print_state("original handoff H0", h0)
        print(f"  H0 world_T_camera_optical =\n{h0_camera_optical}")
        print("corrected predicted H1:")
        print(f"  centroid = {predicted['centroid_px']}")
        print(f"  area = {predicted['area_px']:.1f}")
        print(
            "  raw/desired theta = "
            f"{predicted['raw_principal_theta_deg']:.3f}/"
            f"{predicted['desired_goal_principal_theta_deg']:.3f} deg"
        )
        print(
            "  signed/absolute C2 error = "
            f"{predicted['signed_c2_goal_relative_orientation_error_deg']:.3f}/"
            f"{predicted['absolute_c2_goal_relative_orientation_error_deg']:.3f} deg"
        )
        print(
            "  margin/rank/condition = "
            f"{predicted['visibility_margin_px']:.1f}/"
            f"{predicted['interaction_matrix_rank']}/"
            f"{predicted['interaction_matrix_condition']:.3f}"
        )
        print(
            "  predicted C2 improvement = "
            f"{h0['absolute_c2_goal_relative_orientation_error_deg'] - predicted['absolute_c2_goal_relative_orientation_error_deg']:.3f} deg"
        )
        print(
            "  intended camera delta = "
            f"{intended_camera_delta['translation_residual_m']:.9f} m / "
            f"{intended_camera_delta['rotation_residual_deg']:.3f} deg, "
            "axis_H0="
            f"{intended_camera_delta['relative_rotation_axis_h0_camera']}"
        )
        print(f"  target world_T_camera_optical =\n{target_camera_optical}")
        print_state("actual corrected handoff H1", h1)
        print(f"  actual world_T_camera_optical =\n{actual_h1_camera_optical}")
        print(
            "  actual authoritative camera delta = "
            f"{actual_camera_delta['translation_residual_m']:.6f} m / "
            f"{actual_camera_delta['rotation_residual_deg']:.3f} deg, "
            f"axis_H0={actual_camera_delta['relative_rotation_axis_h0_camera']}"
        )
        print(
            "  actual C2 improvement = "
            f"{h0['absolute_c2_goal_relative_orientation_error_deg'] - h1['absolute_c2_goal_relative_orientation_error_deg']:.3f} deg"
        )
        print("delta H0 -> actual H1:")
        print(
            "  centroid shift = "
            f"{h0_to_h1['centroid_shift_uv_px']} px, "
            f"norm={h0_to_h1['centroid_shift_norm_px']:.3f} px"
        )
        print(
            "  relative area change = "
            f"{h0_to_h1['relative_area_change_percent']:.3f}%"
        )
        print(
            "  camera pose delta = "
            f"{h0_to_h1['camera_position_delta_norm_m']:.6f} m / "
            f"{h0_to_h1['camera_rotation_delta_deg']:.3f} deg"
        )
        print(
            "  EE pose delta = "
            f"{h0_to_h1['ee_position_delta_norm_m']:.6f} m / "
            f"{h0_to_h1['ee_rotation_delta_deg']:.3f} deg"
        )
        print(
            "  joint delta = "
            f"{h0_to_h1['arm_joint_delta_norm_rad']:.6f}/"
            f"{h0_to_h1['arm_joint_delta_max_abs_rad']:.6f} rad"
        )
        print("predicted H1 -> actual H1 errors:")
        print(
            "  camera translation/rotation residual = "
            f"{target_camera_residual['translation_residual_m']:.6f} m / "
            f"{target_camera_residual['rotation_residual_deg']:.3f} deg"
        )
        print(
            "  theta C2 error = "
            f"{prediction_comparison['raw_theta_c2_wrapped_error_deg']:.3f} deg"
        )
        print(
            "  centroid error = "
            f"{prediction_comparison['centroid_error_norm_px']:.3f} px"
        )
        print(
            "  area/margin/condition errors = "
            f"{prediction_comparison['area_error_px']:.1f} px, "
            f"{prediction_comparison['margin_error_px']:.1f} px, "
            f"{prediction_comparison['condition_number_error']:.3f}"
        )
        print(
            "all post-application gates pass: "
            f"{post_validation['all_post_application_gates_pass']}"
        )
        for gate_name, gate_passed in post_validation["gates"].items():
            print(f"  post gate {gate_name}: {gate_passed}")
        print(f"failed post gates: {post_validation['failed_gates']}")
        for check_name, check_passed in critical_acceptance.items():
            print(f"  critical acceptance {check_name}: {check_passed}")
        print(
            "all critical acceptance checks pass: "
            f"{post_validation['all_critical_acceptance_checks_pass']}"
        )
        print("IBVS executed: False")
    except BaseException as exc:
        failure = exc
        summary.update(
            {
                "completed": False,
                "stop_reason": "diagnostic_exception",
                "failure": {
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
    finally:
        print("[diagnostic] restoring original Sample 14 joints")
        summary["restoration"]["attempted"] = True
        try:
            restore = replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                "c2_yaw_diagnostic_restore_current_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            summary["restoration"].update(
                {"succeeded": True, "diagnostics": restore}
            )
        except Exception as restore_error:
            summary["restoration"].update(
                {
                    "succeeded": False,
                    "exception_type": type(restore_error).__name__,
                    "exception_message": str(restore_error),
                    "traceback": traceback.format_exc(),
                }
            )
        summary_path = args.output_dir / "handoff_diagnostic.json"
        summary_path.write_text(
            json.dumps(to_jsonable(summary), indent=2, allow_nan=True),
            encoding="utf-8",
        )
        print(f"[diagnostic] summary: {summary_path}")

    if failure is not None:
        raise failure
    return summary


def main() -> int:
    args = parse_args()
    if args.transform_audit_only:
        run_saved_transform_audit(args)
        return 0
    print("[diagnostic] running frozen geometric initializer unchanged")
    selected_json = shadow.run_geometric_initializer(args)
    run_live_diagnostic(args, selected_json)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()
