#!/usr/bin/env python3
"""Offline numerical interaction matrices for four moment visual features.

Conventions
-----------
Camera coordinates follow OpenCV: +x image-right, +y image-down, +z forward.
``T_world_camera`` maps camera coordinates into world coordinates. Positive
camera perturbations [vx, vy, vz, wz] are body-frame camera motions. A positive
wz rotates +x toward +y (clockwise in the displayed image); because the camera
moves, a stationary planar object appears to rotate in the opposite direction.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .moment_visual_features import (
    compute_moment_visual_features,
    wrap_orientation_error_deg,
)


ACTIVE_DOF_NAMES = ("vx", "vy", "vz", "wz")
FEATURE_NAMES = (
    "x_centroid_normalized",
    "y_centroid_normalized",
    "inverse_sqrt_normalized_area",
    "orientation_error_rad",
)


def make_camera_pose(
    translation_world_m: Sequence[float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
) -> np.ndarray:
    """Return T_world_camera for translation and optical-axis yaw."""
    translation = np.asarray(translation_world_m, dtype=float).reshape(3)
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def apply_camera_body_increment(
    T_world_camera: np.ndarray,
    increment_vx_vy_vz_wz: Sequence[float],
) -> np.ndarray:
    """Apply a finite body-frame camera translation and optical-axis rotation."""
    pose = np.asarray(T_world_camera, dtype=float).reshape(4, 4)
    increment = np.asarray(increment_vx_vy_vz_wz, dtype=float).reshape(4)
    result = pose.copy()
    result[:3, 3] = pose[:3, 3] + pose[:3, :3] @ increment[:3]
    c = math.cos(float(increment[3]))
    s = math.sin(float(increment[3]))
    rotation_z = np.array(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float
    )
    result[:3, :3] = pose[:3, :3] @ rotation_z
    return result


def planar_points_3d(
    points_xy_m: np.ndarray,
    *,
    depth_m: float,
    center_xy_m: Sequence[float] = (0.0, 0.0),
    in_plane_angle_deg: float = 0.0,
) -> np.ndarray:
    """Lift cyclic planar polygon vertices into the world plane z=depth_m."""
    points = np.asarray(points_xy_m, dtype=float).reshape(-1, 2)
    if points.shape[0] < 3:
        raise ValueError("At least three planar vertices are required")
    if not math.isfinite(float(depth_m)) or float(depth_m) <= 0.0:
        raise ValueError("depth_m must be positive and finite")
    angle = math.radians(float(in_plane_angle_deg))
    c = math.cos(angle)
    s = math.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    transformed = points @ rotation.T + np.asarray(center_xy_m, dtype=float).reshape(2)
    return np.column_stack(
        [transformed, np.full(transformed.shape[0], float(depth_m))]
    )


def project_points(
    points_world: np.ndarray,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points and return pixel coordinates and camera XYZ."""
    points = np.asarray(points_world, dtype=float).reshape(-1, 3)
    pose = np.asarray(T_world_camera, dtype=float).reshape(4, 4)
    rotation_world_camera = pose[:3, :3]
    camera_center_world = pose[:3, 3]
    points_camera = (points - camera_center_world) @ rotation_world_camera
    if np.any(points_camera[:, 2] <= 0.0) or not np.all(np.isfinite(points_camera)):
        raise ValueError("Projected shape has non-positive or non-finite depth")
    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])
    uv = np.column_stack(
        [
            fx * points_camera[:, 0] / points_camera[:, 2] + cx,
            fy * points_camera[:, 1] / points_camera[:, 2] + cy,
        ]
    )
    return uv, points_camera


def rasterize_projected_polygon(
    projected_uv: np.ndarray,
    *,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Rasterize a cyclic convex or concave projected polygon."""
    uv = np.asarray(projected_uv, dtype=float).reshape(-1, 2)
    if not np.all(np.isfinite(uv)):
        raise ValueError("Projected polygon contains non-finite coordinates")
    if (
        np.min(uv[:, 0]) < 1.0
        or np.max(uv[:, 0]) > image_width - 2.0
        or np.min(uv[:, 1]) < 1.0
        or np.max(uv[:, 1]) > image_height - 2.0
    ):
        raise ValueError("Projected polygon leaves the rasterized image")
    mask = np.zeros((int(image_height), int(image_width)), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 255)
    return mask


def orientation_reliability_from_anisotropy(
    anisotropy: float,
    *,
    mode: str,
    threshold: float = 0.05,
) -> float:
    """Map anisotropy to an orientation reliability in [0, 1]."""
    value = float(anisotropy)
    if not math.isfinite(value):
        return 0.0
    mode_key = str(mode).strip().lower()
    if mode_key == "disabled":
        return 0.0
    if mode_key == "enabled":
        return 1.0
    if mode_key != "anisotropy":
        raise ValueError(f"Unsupported orientation mode: {mode!r}")
    threshold = float(threshold)
    if not 0.0 <= threshold < 1.0:
        raise ValueError("Anisotropy threshold must lie in [0, 1)")
    return float(np.clip((value - threshold) / (1.0 - threshold), 0.0, 1.0))


def evaluate_planar_moment_features(
    points_world: np.ndarray,
    *,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
    image_width: int,
    image_height: int,
    orientation_reference_deg: float,
    symmetry: str,
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    raster_scale: int = 2,
) -> dict[str, Any]:
    """Project, rasterize, and evaluate the active four-feature vector."""
    if int(raster_scale) <= 0:
        raise ValueError("raster_scale must be positive")
    scale = int(raster_scale)
    scaled_intrinsics = {
        "fx": float(intrinsics["fx"]) * scale,
        "fy": float(intrinsics["fy"]) * scale,
        "cx": float(intrinsics["cx"]) * scale,
        "cy": float(intrinsics["cy"]) * scale,
    }
    projected_uv, points_camera = project_points(
        points_world, T_world_camera, scaled_intrinsics
    )
    mask = rasterize_projected_polygon(
        projected_uv,
        image_width=int(image_width) * scale,
        image_height=int(image_height) * scale,
    )
    moment = compute_moment_visual_features(mask, scaled_intrinsics)
    if not moment["mask_valid"]:
        raise RuntimeError(f"Invalid projected mask: {moment['mask_validity']}")
    reliability = orientation_reliability_from_anisotropy(
        moment["anisotropy"],
        mode=orientation_mode,
        threshold=orientation_anisotropy_threshold,
    )
    orientation_error_deg = wrap_orientation_error_deg(
        moment["principal_angle_deg"],
        float(orientation_reference_deg),
        symmetry,
    )
    raw_vector = np.array(
        [
            moment["centroid_normalized"][0],
            moment["centroid_normalized"][1],
            moment["inverse_sqrt_area"],
            math.radians(orientation_error_deg),
        ],
        dtype=float,
    )
    active_vector = raw_vector.copy()
    active_vector[3] *= reliability
    return {
        "feature_vector": raw_vector,
        "active_feature_vector": active_vector,
        "orientation_reliability": reliability,
        "orientation_error_deg": float(orientation_error_deg),
        "moment_features": moment,
        "projected_uv_scaled": projected_uv,
        "projected_uv": projected_uv / scale,
        "points_camera": points_camera,
        "mask": mask,
        "raster_scale": scale,
    }


def _matrix_diagnostics(matrix: np.ndarray) -> dict[str, Any]:
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-9))
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > 1e-12
        else math.inf
    )
    return {
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "condition_number": condition_number,
    }


def _central_difference_matrix(
    points_world: np.ndarray,
    *,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
    image_width: int,
    image_height: int,
    orientation_reference_deg: float,
    symmetry: str,
    orientation_mode: str,
    orientation_anisotropy_threshold: float,
    translation_step_m: float,
    rotation_step_rad: float,
    raster_scale: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    steps = np.array(
        [translation_step_m, translation_step_m, translation_step_m, rotation_step_rad],
        dtype=float,
    )
    matrix = np.zeros((4, 4), dtype=float)
    columns = []
    for column_index, step in enumerate(steps):
        increment = np.zeros(4, dtype=float)
        increment[column_index] = step
        plus_pose = apply_camera_body_increment(T_world_camera, increment)
        minus_pose = apply_camera_body_increment(T_world_camera, -increment)
        plus = evaluate_planar_moment_features(
            points_world,
            T_world_camera=plus_pose,
            intrinsics=intrinsics,
            image_width=image_width,
            image_height=image_height,
            orientation_reference_deg=orientation_reference_deg,
            symmetry=symmetry,
            orientation_mode=orientation_mode,
            orientation_anisotropy_threshold=orientation_anisotropy_threshold,
            raster_scale=raster_scale,
        )
        minus = evaluate_planar_moment_features(
            points_world,
            T_world_camera=minus_pose,
            intrinsics=intrinsics,
            image_width=image_width,
            image_height=image_height,
            orientation_reference_deg=orientation_reference_deg,
            symmetry=symmetry,
            orientation_mode=orientation_mode,
            orientation_anisotropy_threshold=orientation_anisotropy_threshold,
            raster_scale=raster_scale,
        )
        numerator = plus["active_feature_vector"] - minus["active_feature_vector"]
        matrix[:, column_index] = numerator / (2.0 * step)
        columns.append(
            {
                "dof": ACTIVE_DOF_NAMES[column_index],
                "step": float(step),
                "plus_features": plus["active_feature_vector"].tolist(),
                "minus_features": minus["active_feature_vector"].tolist(),
                "central_numerator": numerator.tolist(),
                "column": matrix[:, column_index].tolist(),
            }
        )
    return matrix, columns


def estimate_numerical_moment_interaction_matrix(
    points_world: np.ndarray,
    *,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
    image_width: int,
    image_height: int,
    orientation_reference_deg: float,
    symmetry: str,
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    translation_step_m: float = 0.0015,
    rotation_step_rad: float = 0.003,
    consistency_scales: Sequence[float] = (0.5, 1.0, 2.0),
    raster_scale: int = 2,
) -> dict[str, Any]:
    """Estimate ds/d[vx,vy,vz,wz] with central finite differences."""
    translation_step_m = float(translation_step_m)
    rotation_step_rad = float(rotation_step_rad)
    if translation_step_m <= 0.0 or rotation_step_rad <= 0.0:
        raise ValueError("Finite-difference steps must be positive")
    scales = tuple(float(scale) for scale in consistency_scales)
    if not scales or any(scale <= 0.0 or not math.isfinite(scale) for scale in scales):
        raise ValueError("Consistency scales must be positive and finite")

    baseline = evaluate_planar_moment_features(
        points_world,
        T_world_camera=T_world_camera,
        intrinsics=intrinsics,
        image_width=image_width,
        image_height=image_height,
        orientation_reference_deg=orientation_reference_deg,
        symmetry=symmetry,
        orientation_mode=orientation_mode,
        orientation_anisotropy_threshold=orientation_anisotropy_threshold,
        raster_scale=raster_scale,
    )
    matrices = {}
    column_records = {}
    for scale in scales:
        matrix, columns = _central_difference_matrix(
            points_world,
            T_world_camera=T_world_camera,
            intrinsics=intrinsics,
            image_width=image_width,
            image_height=image_height,
            orientation_reference_deg=orientation_reference_deg,
            symmetry=symmetry,
            orientation_mode=orientation_mode,
            orientation_anisotropy_threshold=orientation_anisotropy_threshold,
            translation_step_m=translation_step_m * scale,
            rotation_step_rad=rotation_step_rad * scale,
            raster_scale=raster_scale,
        )
        matrices[scale] = matrix
        column_records[scale] = columns
    nominal_scale = min(scales, key=lambda value: abs(value - 1.0))
    nominal = matrices[nominal_scale]
    relative_errors = {}
    for scale, matrix in matrices.items():
        per_column = []
        for column in range(4):
            denominator = max(float(np.linalg.norm(nominal[:, column])), 1e-12)
            per_column.append(
                float(np.linalg.norm(matrix[:, column] - nominal[:, column]) / denominator)
            )
        relative_errors[scale] = per_column
    non_nominal_errors = [
        error
        for scale, errors in relative_errors.items()
        if scale != nominal_scale
        for error in errors
    ]
    return {
        "interaction_matrix": nominal,
        "feature_names": list(FEATURE_NAMES),
        "dof_names": list(ACTIVE_DOF_NAMES),
        "translation_step_m": translation_step_m,
        "rotation_step_rad": rotation_step_rad,
        "consistency_scales": list(scales),
        "matrices_by_scale": {
            str(scale): matrix.tolist() for scale, matrix in matrices.items()
        },
        "columns_by_scale": {
            str(scale): columns for scale, columns in column_records.items()
        },
        "relative_column_errors_by_scale": {
            str(scale): errors for scale, errors in relative_errors.items()
        },
        "max_non_nominal_relative_column_error": (
            max(non_nominal_errors) if non_nominal_errors else 0.0
        ),
        "baseline_features": baseline["active_feature_vector"].tolist(),
        "baseline_raw_features": baseline["feature_vector"].tolist(),
        "orientation_reliability": baseline["orientation_reliability"],
        **_matrix_diagnostics(nominal),
    }


__all__ = [
    "ACTIVE_DOF_NAMES",
    "FEATURE_NAMES",
    "apply_camera_body_increment",
    "estimate_numerical_moment_interaction_matrix",
    "evaluate_planar_moment_features",
    "make_camera_pose",
    "orientation_reliability_from_anisotropy",
    "planar_points_3d",
    "project_points",
    "rasterize_projected_polygon",
]
