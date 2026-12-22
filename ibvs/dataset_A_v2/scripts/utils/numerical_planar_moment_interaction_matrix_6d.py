#!/usr/bin/env python3
"""Six-column numerical reference for planar RGB-D moment features."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .moment_visual_features import wrap_orientation_error_deg
from .numerical_moment_interaction_matrix import (
    project_points,
    rasterize_projected_polygon,
)
from .planar_moment_visual_features_6d import (
    FEATURE_NAMES_6D,
    compute_planar_moment_features_6d,
    depth_from_inverse_depth_plane,
)


ACTIVE_DOF_NAMES_6D = ("vx", "vy", "vz", "wx", "wy", "wz")


def apply_camera_body_increment_6d(
    T_world_camera: np.ndarray,
    increment: Sequence[float],
) -> np.ndarray:
    """Apply body translation and rotation-vector increment."""
    pose = np.asarray(T_world_camera, dtype=float).reshape(4, 4)
    delta = np.asarray(increment, dtype=float).reshape(6)
    result = pose.copy()
    result[:3, 3] = pose[:3, 3] + pose[:3, :3] @ delta[:3]
    rotation, _ = cv2.Rodrigues(delta[3:].reshape(3, 1))
    result[:3, :3] = pose[:3, :3] @ rotation
    return result


def inverse_depth_plane_from_camera_points(
    points_camera: np.ndarray,
) -> tuple[float, float, float]:
    points = np.asarray(points_camera, dtype=float).reshape(-1, 3)
    centered = points - np.mean(points, axis=0)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    offset = -float(normal @ np.mean(points, axis=0))
    if abs(offset) <= 1e-12:
        raise ValueError("Plane intersects the camera origin")
    coefficients = -normal / offset
    if coefficients[2] <= 0.0:
        coefficients *= -1.0
    return tuple(float(value) for value in coefficients)


def evaluate_planar_features_6d(
    points_world: np.ndarray,
    *,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
    image_width: int,
    image_height: int,
    orientation_reference_deg: float,
    symmetry: str = "c2",
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    raster_scale: int = 2,
    plane_fit_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    scale = int(raster_scale)
    if scale <= 0:
        raise ValueError("raster_scale must be positive")
    scaled_intrinsics = {
        key: float(intrinsics[key]) * scale
        for key in ("fx", "fy", "cx", "cy")
    }
    projected, points_camera = project_points(
        points_world, T_world_camera, scaled_intrinsics
    )
    mask = rasterize_projected_polygon(
        projected,
        image_width=int(image_width) * scale,
        image_height=int(image_height) * scale,
    )
    coefficients = inverse_depth_plane_from_camera_points(points_camera)
    depth = depth_from_inverse_depth_plane(
        mask, scaled_intrinsics, coefficients
    )
    features = compute_planar_moment_features_6d(
        mask,
        depth,
        scaled_intrinsics,
        symmetry=symmetry,
        orientation_mode=orientation_mode,
        orientation_anisotropy_threshold=(
            orientation_anisotropy_threshold
        ),
        plane_fit_options=plane_fit_options,
    )
    raw = np.asarray(features["feature_vector"], dtype=float)
    orientation_error_deg = wrap_orientation_error_deg(
        math.degrees(raw[3]), orientation_reference_deg, symmetry
    )
    active = raw.copy()
    active[3] = (
        features["orientation_reliability"]
        * math.radians(orientation_error_deg)
    )
    return {
        **features,
        "feature_vector_raw": raw,
        "active_feature_vector": active,
        "orientation_error_deg": orientation_error_deg,
        "projected_uv": projected / scale,
        "points_camera": points_camera,
        "mask": mask,
        "depth": depth,
        "exact_inverse_depth_plane": coefficients,
    }


def _matrix_diagnostics(
    matrix: np.ndarray,
    active_mask: np.ndarray,
) -> dict[str, Any]:
    active = matrix[active_mask]
    singular = np.linalg.svd(active, compute_uv=False)
    rank = int(np.sum(singular > 1e-9))
    condition = (
        float(singular[0] / singular[-1])
        if singular.size and singular[-1] > 1e-9
        else math.inf
    )
    return {
        "active_rank": rank,
        "active_singular_values": singular.tolist(),
        "active_condition_number": condition,
    }


def estimate_numerical_planar_interaction_matrix_6d(
    points_world: np.ndarray,
    *,
    T_world_camera: np.ndarray,
    intrinsics: Mapping[str, float],
    image_width: int,
    image_height: int,
    orientation_reference_deg: float,
    symmetry: str = "c2",
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    translation_step_m: float = 0.0015,
    rotation_step_rad: float = 0.003,
    consistency_scales: Sequence[float] = (0.5, 1.0, 2.0),
    raster_scale: int = 2,
) -> dict[str, Any]:
    """Estimate ``ds/d[vx,vy,vz,wx,wy,wz]`` by central differences."""
    scales = tuple(float(value) for value in consistency_scales)
    if (
        translation_step_m <= 0.0
        or rotation_step_rad <= 0.0
        or not scales
        or any(value <= 0.0 for value in scales)
    ):
        raise ValueError("Finite-difference steps/scales must be positive")
    baseline = evaluate_planar_features_6d(
        points_world,
        T_world_camera=T_world_camera,
        intrinsics=intrinsics,
        image_width=image_width,
        image_height=image_height,
        orientation_reference_deg=orientation_reference_deg,
        symmetry=symmetry,
        orientation_mode=orientation_mode,
        orientation_anisotropy_threshold=(
            orientation_anisotropy_threshold
        ),
        raster_scale=raster_scale,
    )
    active_mask = np.asarray(
        baseline["feature_validity_mask"], dtype=bool
    )
    matrices: dict[float, np.ndarray] = {}
    columns_by_scale: dict[str, Any] = {}
    for scale in scales:
        steps = np.array(
            [
                translation_step_m * scale,
                translation_step_m * scale,
                translation_step_m * scale,
                rotation_step_rad * scale,
                rotation_step_rad * scale,
                rotation_step_rad * scale,
            ],
            dtype=float,
        )
        matrix = np.zeros((6, 6), dtype=float)
        columns = []
        for index, step in enumerate(steps):
            increment = np.zeros(6, dtype=float)
            increment[index] = step
            plus = evaluate_planar_features_6d(
                points_world,
                T_world_camera=apply_camera_body_increment_6d(
                    T_world_camera, increment
                ),
                intrinsics=intrinsics,
                image_width=image_width,
                image_height=image_height,
                orientation_reference_deg=orientation_reference_deg,
                symmetry=symmetry,
                orientation_mode=orientation_mode,
                orientation_anisotropy_threshold=(
                    orientation_anisotropy_threshold
                ),
                raster_scale=raster_scale,
            )
            minus = evaluate_planar_features_6d(
                points_world,
                T_world_camera=apply_camera_body_increment_6d(
                    T_world_camera, -increment
                ),
                intrinsics=intrinsics,
                image_width=image_width,
                image_height=image_height,
                orientation_reference_deg=orientation_reference_deg,
                symmetry=symmetry,
                orientation_mode=orientation_mode,
                orientation_anisotropy_threshold=(
                    orientation_anisotropy_threshold
                ),
                raster_scale=raster_scale,
            )
            numerator = (
                plus["active_feature_vector"]
                - minus["active_feature_vector"]
            )
            matrix[:, index] = numerator / (2.0 * step)
            columns.append(
                {
                    "dof": ACTIVE_DOF_NAMES_6D[index],
                    "step": float(step),
                    "plus_features": plus[
                        "active_feature_vector"
                    ].tolist(),
                    "minus_features": minus[
                        "active_feature_vector"
                    ].tolist(),
                    "column": matrix[:, index].tolist(),
                }
            )
        matrices[scale] = matrix
        columns_by_scale[str(scale)] = columns
    nominal_scale = min(scales, key=lambda value: abs(value - 1.0))
    nominal = matrices[nominal_scale]
    relative_errors: dict[str, list[float]] = {}
    sign_consistency: dict[str, list[bool]] = {}
    for scale, matrix in matrices.items():
        errors = []
        signs = []
        for column in range(6):
            reference = nominal[:, column]
            denominator = max(float(np.linalg.norm(reference)), 1e-12)
            errors.append(
                float(
                    np.linalg.norm(matrix[:, column] - reference)
                    / denominator
                )
            )
            observable = np.abs(reference) > 1e-8
            signs.append(
                bool(
                    np.all(
                        np.sign(matrix[observable, column])
                        == np.sign(reference[observable])
                    )
                )
            )
        relative_errors[str(scale)] = errors
        sign_consistency[str(scale)] = signs
    return {
        "interaction_matrix": nominal,
        "feature_names": list(FEATURE_NAMES_6D),
        "dof_names": list(ACTIVE_DOF_NAMES_6D),
        "active_feature_mask": active_mask,
        "feature_confidence_weights": baseline[
            "feature_confidence_weights"
        ],
        "translation_step_m": float(translation_step_m),
        "rotation_step_rad": float(rotation_step_rad),
        "consistency_scales": list(scales),
        "matrices_by_scale": {
            str(scale): matrix.tolist()
            for scale, matrix in matrices.items()
        },
        "columns_by_scale": columns_by_scale,
        "relative_column_errors_by_scale": relative_errors,
        "column_sign_consistency_by_scale": sign_consistency,
        "baseline": baseline,
        **_matrix_diagnostics(nominal, active_mask),
    }


__all__ = [
    "ACTIVE_DOF_NAMES_6D",
    "apply_camera_body_increment_6d",
    "estimate_numerical_planar_interaction_matrix_6d",
    "evaluate_planar_features_6d",
    "inverse_depth_plane_from_camera_points",
]
