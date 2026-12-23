#!/usr/bin/env python3
"""Pure offline moment-based visual features for binary image masks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np


RAW_MOMENT_KEYS = (
    "m00",
    "m10",
    "m01",
    "m20",
    "m11",
    "m02",
    "m30",
    "m21",
    "m12",
    "m03",
)
CENTRAL_MOMENT_KEYS = (
    "mu20",
    "mu11",
    "mu02",
    "mu30",
    "mu21",
    "mu12",
    "mu03",
)
NORMALIZED_CENTRAL_MOMENT_KEYS = (
    "nu20",
    "nu11",
    "nu02",
    "nu30",
    "nu21",
    "nu12",
    "nu03",
)


def _parse_intrinsics(intrinsics: Mapping[str, float]) -> dict[str, float]:
    parsed = {
        key: float(intrinsics[key])
        for key in ("fx", "fy", "cx", "cy")
    }
    if not all(math.isfinite(value) for value in parsed.values()):
        raise ValueError("Camera intrinsics must be finite")
    if parsed["fx"] <= 0.0 or parsed["fy"] <= 0.0:
        raise ValueError("Camera focal lengths must be positive")
    return parsed


def load_binary_mask(mask: str | Path | np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a path or validate an array and return a uint8 mask in {0, 1}."""
    source = "array"
    if isinstance(mask, (str, Path)):
        source = str(Path(mask).expanduser().resolve())
        image = cv2.imread(source, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read mask: {source}")
        array = image
    else:
        array = np.asarray(mask)

    original_shape = tuple(int(value) for value in array.shape)
    original_dtype = str(array.dtype)
    finite_input = bool(np.all(np.isfinite(array))) if array.size else True
    two_dimensional = array.ndim == 2
    if two_dimensional:
        binary = (np.isfinite(array) & (array > 0)).astype(np.uint8)
    else:
        binary = np.zeros((0, 0), dtype=np.uint8)
    return binary, {
        "mask_source": source,
        "original_shape": list(original_shape),
        "original_dtype": original_dtype,
        "finite_input": finite_input,
        "two_dimensional": two_dimensional,
    }


def wrap_orientation_error_deg(
    current_angle_deg: float,
    reference_angle_deg: float,
    symmetry: str,
) -> float:
    """Return the smallest signed orientation error under C2 or D4 symmetry.

    C2 treats axes separated by 180 degrees as equivalent and returns an error
    in [-90, 90). D4 additionally treats 90-degree rotations as equivalent and
    returns an error in [-45, 45).
    """
    periods = {"c2": 180.0, "rectangle_c2": 180.0, "d4": 90.0, "square_d4": 90.0}
    key = str(symmetry).strip().lower()
    if key not in periods:
        raise ValueError(f"Unsupported symmetry: {symmetry!r}")
    current = float(current_angle_deg)
    reference = float(reference_angle_deg)
    if not math.isfinite(current) or not math.isfinite(reference):
        return math.nan
    period = periods[key]
    return float((current - reference + 0.5 * period) % period - 0.5 * period)


def _empty_feature_record(diagnostics: dict[str, Any]) -> dict[str, Any]:
    nan2 = [math.nan, math.nan]
    nan22 = [[math.nan, math.nan], [math.nan, math.nan]]
    return {
        "raw_moments": {key: math.nan for key in RAW_MOMENT_KEYS},
        "central_moments": {key: math.nan for key in CENTRAL_MOMENT_KEYS},
        "normalized_central_moments": {
            key: math.nan for key in NORMALIZED_CENTRAL_MOMENT_KEYS
        },
        "centroid_px": nan2.copy(),
        "centroid_normalized": nan2.copy(),
        "area_px": math.nan,
        "area_normalized": math.nan,
        "inverse_sqrt_area": math.nan,
        "second_moment_covariance_px2": nan22,
        "second_moment_covariance_normalized": nan22,
        "lambda_major": math.nan,
        "lambda_minor": math.nan,
        "major_eigenvector": nan2.copy(),
        "minor_eigenvector": nan2.copy(),
        "principal_angle_deg": math.nan,
        "anisotropy": math.nan,
        "mask_valid": False,
        "mask_validity": diagnostics,
    }


def compute_moment_visual_features(
    mask: str | Path | np.ndarray,
    intrinsics: Mapping[str, float],
    *,
    epsilon: float = 1e-12,
    min_foreground_pixels: int = 5,
    orientation_anisotropy_threshold: float = 1e-3,
) -> dict[str, Any]:
    """Compute centroid, area, covariance, orientation, and mask diagnostics.

    Pixel area is the foreground-pixel count m00. Normalized area approximates
    the integral in normalized image coordinates: a_n = m00 / (fx * fy).
    The inverse-area feature is a_n**(-1/2). Covariance and eigenvalues without
    a suffix are in pixel units; normalized covariance is also returned.
    """
    camera = _parse_intrinsics(intrinsics)
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be positive and finite")
    if int(min_foreground_pixels) <= 0:
        raise ValueError("min_foreground_pixels must be positive")

    binary, source_diagnostics = load_binary_mask(mask)
    foreground_count = int(np.count_nonzero(binary))
    image_height = int(binary.shape[0]) if binary.ndim == 2 else 0
    image_width = int(binary.shape[1]) if binary.ndim == 2 else 0
    reasons: list[str] = []
    if not source_diagnostics["two_dimensional"]:
        reasons.append("mask_not_two_dimensional")
    if not source_diagnostics["finite_input"]:
        reasons.append("mask_contains_nonfinite_values")
    if image_height <= 0 or image_width <= 0:
        reasons.append("mask_has_empty_shape")
    if foreground_count < int(min_foreground_pixels):
        reasons.append("too_few_foreground_pixels")

    diagnostics: dict[str, Any] = {
        **source_diagnostics,
        "image_width_px": image_width,
        "image_height_px": image_height,
        "foreground_pixel_count": foreground_count,
        "foreground_fraction": (
            float(foreground_count / binary.size) if binary.size else 0.0
        ),
        "minimum_foreground_pixels": int(min_foreground_pixels),
        "validity_reasons": reasons,
    }
    if reasons:
        diagnostics.update(
            {
                "connected_component_count": 0,
                "largest_component_fraction": math.nan,
                "touches_image_border": False,
                "bbox_xywh": None,
                "orientation_reliable": False,
            }
        )
        return _empty_feature_record(diagnostics)

    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    component_areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    largest_component = float(np.max(component_areas)) if component_areas.size else 0.0
    ys, xs = np.nonzero(binary)
    x0 = int(np.min(xs))
    x1 = int(np.max(xs))
    y0 = int(np.min(ys))
    y1 = int(np.max(ys))
    touches_border = bool(
        x0 == 0 or y0 == 0 or x1 == image_width - 1 or y1 == image_height - 1
    )

    moments = cv2.moments(binary, binaryImage=True)
    area_px = float(moments["m00"])
    centroid_px = np.array(
        [moments["m10"] / area_px, moments["m01"] / area_px], dtype=float
    )
    centroid_normalized = np.array(
        [
            (centroid_px[0] - camera["cx"]) / camera["fx"],
            (centroid_px[1] - camera["cy"]) / camera["fy"],
        ],
        dtype=float,
    )
    covariance_px = np.array(
        [
            [moments["mu20"] / area_px, moments["mu11"] / area_px],
            [moments["mu11"] / area_px, moments["mu02"] / area_px],
        ],
        dtype=float,
    )
    covariance_px = 0.5 * (covariance_px + covariance_px.T)
    scale = np.diag([1.0 / camera["fx"], 1.0 / camera["fy"]])
    covariance_normalized = scale @ covariance_px @ scale

    eigenvalues, eigenvectors = np.linalg.eigh(covariance_px)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    major = eigenvectors[:, 0].copy()
    if major[0] < 0.0 or (abs(float(major[0])) <= epsilon and major[1] < 0.0):
        major *= -1.0
    minor = np.array([-major[1], major[0]], dtype=float)
    lambda_major = float(eigenvalues[0])
    lambda_minor = float(eigenvalues[1])
    anisotropy = float(
        (lambda_major - lambda_minor)
        / (lambda_major + lambda_minor + epsilon)
    )
    principal_angle_deg = wrap_orientation_error_deg(
        math.degrees(math.atan2(float(major[1]), float(major[0]))),
        0.0,
        "c2",
    )
    area_normalized = float(area_px / (camera["fx"] * camera["fy"]))
    inverse_sqrt_area = float(1.0 / math.sqrt(max(area_normalized, epsilon)))

    diagnostics.update(
        {
            "connected_component_count": int(component_count - 1),
            "largest_component_fraction": float(largest_component / foreground_count),
            "touches_image_border": touches_border,
            "bbox_xywh": [x0, y0, x1 - x0 + 1, y1 - y0 + 1],
            "orientation_reliable": bool(
                anisotropy >= float(orientation_anisotropy_threshold)
            ),
        }
    )
    return {
        "raw_moments": {
            key: float(moments[key]) for key in RAW_MOMENT_KEYS
        },
        "central_moments": {
            key: float(moments[key]) for key in CENTRAL_MOMENT_KEYS
        },
        "normalized_central_moments": {
            key: float(moments[key]) for key in NORMALIZED_CENTRAL_MOMENT_KEYS
        },
        "centroid_px": centroid_px.tolist(),
        "centroid_normalized": centroid_normalized.tolist(),
        "area_px": area_px,
        "area_normalized": area_normalized,
        "inverse_sqrt_area": inverse_sqrt_area,
        "second_moment_covariance_px2": covariance_px.tolist(),
        "second_moment_covariance_normalized": covariance_normalized.tolist(),
        "lambda_major": lambda_major,
        "lambda_minor": lambda_minor,
        "major_eigenvector": major.tolist(),
        "minor_eigenvector": minor.tolist(),
        "principal_angle_deg": principal_angle_deg,
        "anisotropy": anisotropy,
        "mask_valid": True,
        "mask_validity": diagnostics,
    }


__all__ = [
    "compute_moment_visual_features",
    "load_binary_mask",
    "wrap_orientation_error_deg",
]
