"""Common metrics computed only from an actual settled observation."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .constants import DATASET_B_COMMON_THRESHOLDS
from .symmetry import task_orientation_error


def _finite(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def evaluate_common_metrics(
    *,
    dataset: str,
    actual_centroid_px: Optional[Sequence[float]],
    desired_centroid_px: Optional[Sequence[float]],
    actual_area_px2: Optional[float],
    desired_area_px2: Optional[float],
    actual_orientation_deg: Optional[float],
    desired_orientation_deg: Optional[float],
    symmetry_class: Optional[str],
    visibility_margin_px: Optional[float] = None,
    depth_values_m: Optional[Sequence[float]] = None,
    segmentation_valid: Optional[bool] = None,
    safe_state: Optional[bool] = None,
    corner_rmse_px: Optional[float] = None,
    corner_rank: Optional[int] = None,
    corner_condition: Optional[float] = None,
    moment_error_norm: Optional[float] = None,
    weighted_feature_error: Optional[float] = None,
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "centroid_error_px": None,
        "centroid_error_x_px": None,
        "centroid_error_y_px": None,
        "area_relative_error": None,
        "area_absolute_percent": None,
        "corner_rmse_px": _finite(corner_rmse_px),
        "corner_rank": corner_rank,
        "corner_condition": _finite(corner_condition),
        "moment_error_norm": _finite(moment_error_norm),
        "weighted_feature_error": _finite(weighted_feature_error),
        "visibility_margin_px": _finite(visibility_margin_px),
        "depth_min": None,
        "depth_median": None,
        "depth_max": None,
        "segmentation_valid": segmentation_valid,
        "safe_state": safe_state,
    }
    if actual_centroid_px is not None and desired_centroid_px is not None:
        try:
            dx = float(actual_centroid_px[0]) - float(desired_centroid_px[0])
            dy = float(actual_centroid_px[1]) - float(desired_centroid_px[1])
            if math.isfinite(dx) and math.isfinite(dy):
                metrics.update(
                    centroid_error_x_px=dx,
                    centroid_error_y_px=dy,
                    centroid_error_px=math.hypot(dx, dy),
                )
        except (IndexError, TypeError, ValueError):
            pass
    actual_area = _finite(actual_area_px2)
    desired_area = _finite(desired_area_px2)
    if actual_area is not None and desired_area is not None and desired_area > 0:
        relative = (actual_area - desired_area) / desired_area
        metrics["area_relative_error"] = relative
        metrics["area_absolute_percent"] = abs(relative) * 100.0
        metrics["rho_actual"] = math.sqrt(max(actual_area, 0.0))
        metrics["rho_desired"] = math.sqrt(desired_area)
        metrics["rho_error"] = metrics["rho_actual"] - metrics["rho_desired"]
    else:
        metrics.update(rho_actual=None, rho_desired=None, rho_error=None)
    metrics.update(task_orientation_error(actual_orientation_deg, desired_orientation_deg, symmetry_class))
    if depth_values_m is not None:
        depth = np.asarray(depth_values_m, dtype=float).reshape(-1)
        depth = depth[np.isfinite(depth) & (depth > 0)]
        if depth.size:
            metrics.update(
                depth_min=float(np.min(depth)),
                depth_median=float(np.median(depth)),
                depth_max=float(np.max(depth)),
            )
    required_numeric = (
        metrics["centroid_error_px"], metrics["area_absolute_percent"],
        metrics["orientation_error_task_deg"],
    )
    metrics["numerical_valid"] = all(value is not None and math.isfinite(value) for value in required_numeric)
    failures = []
    if segmentation_valid is not True:
        failures.append("SEGMENTATION_INVALID_OR_UNAVAILABLE")
    if safe_state is not True:
        failures.append("SAFE_STATE_FALSE_OR_UNAVAILABLE")
    if not metrics["numerical_valid"]:
        failures.append("REQUIRED_TASK_METRIC_UNAVAILABLE")
    if dataset == "Dataset_B":
        thresholds = DATASET_B_COMMON_THRESHOLDS
        if metrics["centroid_error_px"] is not None and metrics["centroid_error_px"] > thresholds["centroid_error_px_max"]:
            failures.append("CENTROID_THRESHOLD_EXCEEDED")
        if metrics["area_absolute_percent"] is not None and metrics["area_absolute_percent"] > thresholds["area_absolute_percent_max"]:
            failures.append("AREA_THRESHOLD_EXCEEDED")
        if metrics["orientation_error_task_deg"] is not None and metrics["orientation_error_task_deg"] > thresholds["orientation_error_task_deg_max"]:
            failures.append("ORIENTATION_THRESHOLD_EXCEEDED")
        metrics["common_task_success"] = not failures
        metrics["common_task_success_status"] = "AUTHORITATIVE_FROZEN_V13_THRESHOLDS"
    elif dataset == "Dataset_A":
        metrics["common_task_success"] = None
        metrics["common_task_success_status"] = "PROVISIONAL_THRESHOLDS_UNAPPROVED"
        failures.append("DATASET_A_COMMON_THRESHOLDS_NOT_METHODOLOGICALLY_APPROVED")
    else:
        raise ValueError(f"unsupported dataset: {dataset}")
    metrics["common_task_failure_reasons"] = failures
    return metrics
