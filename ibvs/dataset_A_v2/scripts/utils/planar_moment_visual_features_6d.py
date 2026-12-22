#!/usr/bin/env python3
"""Offline planar RGB-D moment features for six-DOF diagnostics."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .moment_visual_features import compute_moment_visual_features
from .numerical_moment_interaction_matrix import (
    orientation_reliability_from_anisotropy,
)


FEATURE_NAMES_6D = (
    "x_centroid_normalized",
    "y_centroid_normalized",
    "inverse_sqrt_normalized_area",
    "principal_orientation_rad",
    "inverse_depth_A_per_m",
    "inverse_depth_B_per_m",
)


def _intrinsics(intrinsics: Mapping[str, float]) -> dict[str, float]:
    parsed = {
        key: float(intrinsics[key])
        for key in ("fx", "fy", "cx", "cy")
    }
    if (
        not all(math.isfinite(value) for value in parsed.values())
        or parsed["fx"] <= 0.0
        or parsed["fy"] <= 0.0
    ):
        raise ValueError("Invalid camera intrinsics")
    return parsed


def plane_normal_and_tilt(
    coefficients: Sequence[float],
) -> tuple[np.ndarray, float]:
    vector = np.asarray(coefficients, dtype=float).reshape(3)
    norm = float(np.linalg.norm(vector))
    if not np.all(np.isfinite(vector)) or norm <= 1e-12:
        return np.full(3, math.nan), math.nan
    normal = vector / norm
    tilt = math.degrees(
        math.acos(np.clip(abs(float(normal[2])), 0.0, 1.0))
    )
    return normal, float(tilt)


def _invalid_plane_fit(
    *,
    valid_count: int,
    mask_count: int,
    reasons: list[str],
) -> dict[str, Any]:
    return {
        "inverse_depth_plane": {
            "A": math.nan,
            "B": math.nan,
            "C": math.nan,
        },
        "valid_point_count": int(valid_count),
        "mask_point_count": int(mask_count),
        "valid_fraction": float(valid_count / max(mask_count, 1)),
        "inlier_count": 0,
        "inlier_ratio": 0.0,
        "residual_rms_inverse_m": math.nan,
        "design_condition_number": math.inf,
        "plane_normal_camera": [math.nan, math.nan, math.nan],
        "geometric_tilt_deg": math.nan,
        "plane_features_valid": False,
        "plane_confidence_weight": 0.0,
        "rejection_reasons": reasons,
    }


def fit_inverse_depth_plane_robust(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: Mapping[str, float],
    *,
    minimum_valid_points: int = 100,
    minimum_valid_fraction: float = 0.50,
    minimum_inlier_ratio: float = 0.75,
    maximum_residual_rms_inverse_m: float = 0.15,
    maximum_design_condition: float = 1.0e4,
    minimum_depth_m: float = 0.05,
    maximum_depth_m: float = 5.0,
    mad_scale: float = 3.5,
    maximum_robust_iterations: int = 3,
) -> dict[str, Any]:
    """Fit ``1/Z=A*x+B*y+C`` to segmented registered depth."""
    camera = _intrinsics(intrinsics)
    depth = np.squeeze(np.asarray(depth_m, dtype=float))
    binary = np.asarray(mask) > 0
    if depth.shape != binary.shape or depth.ndim != 2:
        raise ValueError(
            f"Depth/mask shape mismatch: {depth.shape} vs {binary.shape}"
        )
    mask_count = int(np.count_nonzero(binary))
    valid = (
        binary
        & np.isfinite(depth)
        & (depth > float(minimum_depth_m))
        & (depth < float(maximum_depth_m))
    )
    valid_count = int(np.count_nonzero(valid))
    early_reasons: list[str] = []
    if valid_count < int(minimum_valid_points):
        early_reasons.append("insufficient_valid_depth_points")
    valid_fraction = float(valid_count / max(mask_count, 1))
    if valid_fraction < float(minimum_valid_fraction):
        early_reasons.append("insufficient_valid_depth_fraction")
    if early_reasons:
        return _invalid_plane_fit(
            valid_count=valid_count,
            mask_count=mask_count,
            reasons=early_reasons,
        )

    rows, columns = np.nonzero(valid)
    z = depth[valid]
    x = (columns.astype(float) - camera["cx"]) / camera["fx"]
    y = (rows.astype(float) - camera["cy"]) / camera["fy"]
    design = np.column_stack([x, y, np.ones_like(x)])
    inverse_depth = 1.0 / z
    condition = float(np.linalg.cond(design))
    inliers = np.ones(valid_count, dtype=bool)
    coefficients = np.linalg.lstsq(
        design, inverse_depth, rcond=None
    )[0]
    for _ in range(int(maximum_robust_iterations)):
        residual = inverse_depth - design @ coefficients
        center = float(np.median(residual[inliers]))
        mad = float(
            np.median(np.abs(residual[inliers] - center))
        )
        robust_sigma = 1.4826 * mad
        threshold = max(float(mad_scale) * robust_sigma, 1e-4)
        candidate = np.abs(residual - center) <= threshold
        if np.count_nonzero(candidate) < int(minimum_valid_points):
            break
        if np.array_equal(candidate, inliers):
            break
        inliers = candidate
        coefficients = np.linalg.lstsq(
            design[inliers], inverse_depth[inliers], rcond=None
        )[0]
    residual = inverse_depth - design @ coefficients
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = float(inlier_count / valid_count)
    rms = float(np.sqrt(np.mean(residual[inliers] ** 2)))
    A, B, C = (float(value) for value in coefficients)
    normal, tilt = plane_normal_and_tilt((A, B, C))

    reasons: list[str] = []
    if not np.all(np.isfinite(coefficients)) or C <= 0.0:
        reasons.append("invalid_or_nonpositive_inverse_depth_plane")
    if inlier_ratio < float(minimum_inlier_ratio):
        reasons.append("plane_inlier_ratio_below_threshold")
    if not math.isfinite(rms) or rms > float(
        maximum_residual_rms_inverse_m
    ):
        reasons.append("plane_residual_above_threshold")
    if not math.isfinite(condition) or condition > float(
        maximum_design_condition
    ):
        reasons.append("plane_design_condition_above_threshold")

    residual_quality = max(
        0.0,
        1.0 - rms / float(maximum_residual_rms_inverse_m),
    )
    support_quality = min(
        1.0,
        valid_fraction / max(float(minimum_valid_fraction), 1e-12),
    )
    inlier_quality = min(
        1.0,
        inlier_ratio / max(float(minimum_inlier_ratio), 1e-12),
    )
    condition_quality = min(
        1.0,
        float(maximum_design_condition) / max(condition, 1.0),
    )
    confidence = (
        support_quality
        * inlier_quality
        * residual_quality
        * condition_quality
    )
    plane_valid = not reasons
    if not plane_valid:
        confidence = 0.0
    return {
        "inverse_depth_plane": {"A": A, "B": B, "C": C},
        "valid_point_count": valid_count,
        "mask_point_count": mask_count,
        "valid_fraction": valid_fraction,
        "inlier_count": inlier_count,
        "inlier_ratio": inlier_ratio,
        "residual_rms_inverse_m": rms,
        "design_condition_number": condition,
        "median_depth_m": float(np.median(z)),
        "plane_normal_camera": normal.tolist(),
        "geometric_tilt_deg": tilt,
        "plane_features_valid": plane_valid,
        "plane_confidence_weight": float(
            np.clip(confidence, 0.0, 1.0)
        ),
        "rejection_reasons": reasons,
        "thresholds": {
            "minimum_valid_points": int(minimum_valid_points),
            "minimum_valid_fraction": float(minimum_valid_fraction),
            "minimum_inlier_ratio": float(minimum_inlier_ratio),
            "maximum_residual_rms_inverse_m": float(
                maximum_residual_rms_inverse_m
            ),
            "maximum_design_condition": float(
                maximum_design_condition
            ),
        },
    }


def compute_planar_moment_features_6d(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Mapping[str, float],
    *,
    symmetry: str = "c2",
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    plane_fit_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the established four moments plus robust plane slopes."""
    moments = compute_moment_visual_features(mask, intrinsics)
    plane = fit_inverse_depth_plane_robust(
        depth_m,
        mask,
        intrinsics,
        **dict(plane_fit_options or {}),
    )
    orientation_weight = orientation_reliability_from_anisotropy(
        moments["anisotropy"] if moments["mask_valid"] else math.nan,
        mode=orientation_mode,
        threshold=orientation_anisotropy_threshold,
    )
    plane_valid = bool(plane["plane_features_valid"])
    coefficients = plane["inverse_depth_plane"]
    A = float(coefficients["A"]) if plane_valid else 0.0
    B = float(coefficients["B"]) if plane_valid else 0.0
    if moments["mask_valid"]:
        feature_vector = np.array(
            [
                *moments["centroid_normalized"],
                moments["inverse_sqrt_area"],
                math.radians(moments["principal_angle_deg"]),
                A,
                B,
            ],
            dtype=float,
        )
    else:
        feature_vector = np.zeros(6, dtype=float)
    active_mask = np.array(
        [
            bool(moments["mask_valid"]),
            bool(moments["mask_valid"]),
            bool(moments["mask_valid"]),
            bool(moments["mask_valid"] and orientation_weight > 0.0),
            plane_valid,
            plane_valid,
        ],
        dtype=bool,
    )
    confidence_weights = np.array(
        [
            1.0,
            1.0,
            1.0,
            orientation_weight,
            plane["plane_confidence_weight"],
            plane["plane_confidence_weight"],
        ],
        dtype=float,
    )
    suppressed = []
    if not moments["mask_valid"]:
        suppressed.extend(FEATURE_NAMES_6D[:4])
    elif orientation_weight <= 0.0:
        suppressed.append(FEATURE_NAMES_6D[3])
    if not plane_valid:
        suppressed.extend(FEATURE_NAMES_6D[4:])
    return {
        "feature_vector": feature_vector,
        "feature_names": list(FEATURE_NAMES_6D),
        "feature_validity_mask": active_mask,
        "feature_confidence_weights": confidence_weights,
        "suppressed_features": suppressed,
        "symmetry": symmetry,
        "orientation_reliability": orientation_weight,
        "moment_features": moments,
        "plane_fit": plane,
    }


def inverse_depth_plane_from_top_T_camera(
    top_T_camera: np.ndarray,
) -> dict[str, Any]:
    """Derive desired A/B/C from a camera-to-top rigid transform."""
    transform = np.asarray(top_T_camera, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(transform)):
        raise ValueError("top_T_camera must be finite")
    normal = transform[2, :3]
    offset = float(transform[2, 3])
    if abs(offset) <= 1e-12:
        raise ValueError("Desired camera lies on the top plane")
    coefficients = -normal / offset
    if float(coefficients[2]) <= 0.0:
        raise ValueError("Desired top plane has nonpositive optical depth")
    normal_unit, tilt = plane_normal_and_tilt(coefficients)
    return {
        "A": float(coefficients[0]),
        "B": float(coefficients[1]),
        "C": float(coefficients[2]),
        "plane_normal_camera": normal_unit.tolist(),
        "geometric_tilt_deg": tilt,
        "source": "top_T_camera_optical_visual",
    }


def depth_from_inverse_depth_plane(
    mask: np.ndarray,
    intrinsics: Mapping[str, float],
    coefficients: Sequence[float] | Mapping[str, float],
    *,
    background_value: float = math.nan,
) -> np.ndarray:
    """Render registered depth for a binary mask and inverse-depth plane."""
    camera = _intrinsics(intrinsics)
    if isinstance(coefficients, Mapping):
        A, B, C = (
            float(coefficients[key]) for key in ("A", "B", "C")
        )
    else:
        A, B, C = (
            float(value)
            for value in np.asarray(coefficients).reshape(3)
        )
    binary = np.asarray(mask) > 0
    rows, columns = np.indices(binary.shape)
    x = (columns.astype(float) - camera["cx"]) / camera["fx"]
    y = (rows.astype(float) - camera["cy"]) / camera["fy"]
    inverse_depth = A * x + B * y + C
    if np.any(inverse_depth[binary] <= 0.0):
        raise ValueError("Plane produces nonpositive masked depth")
    depth = np.full(binary.shape, float(background_value), dtype=float)
    depth[binary] = 1.0 / inverse_depth[binary]
    return depth


__all__ = [
    "FEATURE_NAMES_6D",
    "compute_planar_moment_features_6d",
    "depth_from_inverse_depth_plane",
    "fit_inverse_depth_plane_robust",
    "inverse_depth_plane_from_top_T_camera",
    "plane_normal_and_tilt",
]
