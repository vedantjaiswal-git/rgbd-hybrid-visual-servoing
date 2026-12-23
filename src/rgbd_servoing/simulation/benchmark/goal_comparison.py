"""Diagnostic-only comparison of the analytical cube goal to recorded goals."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (
    dimension_aware_quad_alignment,
)
from rgbd_servoing.simulation.cube.utils.moment_visual_features import (
    compute_moment_visual_features,
)

from .analytical_goal import generate_dataset_a_cube_goal
from .constants import DATASET_A_INTRINSICS, DATASET_ROOTS, OUTPUT_ROOT
from .symmetry import task_orientation_error


def _recorded_mask(sample_dir: Path) -> Path:
    candidates = (
        sample_dir / "goal_extractor_outputs/top_surface_mask.png",
        sample_dir / "goal_mask.png",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"no recorded goal mask in {sample_dir}")


def _quad_from_mask(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("recorded goal mask has no contour")
    contour = max(contours, key=cv2.contourArea)
    return cv2.boxPoints(cv2.minAreaRect(contour)).astype(float)


def compare_sample(sample_id: str, analytical_goal: Dict[str, Any]) -> Dict[str, Any]:
    sample_dir = DATASET_ROOTS["Dataset_A"] / sample_id
    mask_path = _recorded_mask(sample_dir)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    recorded = compute_moment_visual_features(mask, DATASET_A_INTRINSICS)
    recorded_quad = _quad_from_mask(mask)
    analytical_quad = np.asarray(analytical_goal["desired_top_face_corners"], dtype=float)
    alignment = dimension_aware_quad_alignment(
        recorded_quad,
        analytical_quad,
        length_m=0.10,
        width_m=0.10,
        fx=DATASET_A_INTRINSICS["fx"],
        fy=DATASET_A_INTRINSICS["fy"],
    )
    analytical_centroid = np.asarray(analytical_goal["desired_centroid_px"], dtype=float)
    recorded_centroid = np.asarray(recorded["centroid_px"], dtype=float)
    recorded_area = float(recorded["area_px"])
    analytical_area = float(analytical_goal["desired_area_px2"])
    orientation = task_orientation_error(
        recorded["principal_angle_deg"],
        analytical_goal["desired_orientation_task_deg"],
        "D4",
    )
    depth_path = sample_dir / "goal_depth.npy"
    recorded_depth_median = None
    if depth_path.is_file():
        depth = np.squeeze(np.load(depth_path)).astype(float)
        valid = np.isfinite(depth) & (depth > 0) & (mask > 0)
        if np.any(valid):
            recorded_depth_median = float(np.median(depth[valid]))
    analytical_depth = float(analytical_goal["desired_camera_standoff_m"])
    return {
        "sample_id": sample_id,
        "analytical_goal_sha256": analytical_goal["goal_sha256"],
        "recorded_goal_source": "HISTORICAL_RECORDED_GOAL",
        "recorded_mask": str(mask_path),
        "centroid_difference_px": float(np.linalg.norm(recorded_centroid - analytical_centroid)),
        "centroid_difference_u_px": float(recorded_centroid[0] - analytical_centroid[0]),
        "centroid_difference_v_px": float(recorded_centroid[1] - analytical_centroid[1]),
        "recorded_area_px2": recorded_area,
        "analytical_area_px2": analytical_area,
        "signed_area_difference_percent_of_analytical": 100.0 * (recorded_area - analytical_area) / analytical_area,
        "absolute_area_difference_percent": 100.0 * abs(recorded_area - analytical_area) / analytical_area,
        "symmetry_aware_orientation_difference_deg": orientation["orientation_error_task_deg"],
        "recorded_orientation_reliable": recorded["mask_validity"]["orientation_reliable"],
        "d4_corner_rmse_px_min_area_rectangle": alignment["corner_rmse_px"],
        "corner_comparison_method": "recorded mask minimum-area rectangle aligned to exact analytical corners under D4",
        "recorded_depth_median_m": recorded_depth_median,
        "analytical_camera_standoff_m": analytical_depth,
        "recorded_minus_analytical_depth_m": (
            recorded_depth_median - analytical_depth if recorded_depth_median is not None else None
        ),
        "diagnostic_only_not_goal_input": True,
    }


def _stats(rows: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
    values = [float(row[field]) for row in rows if row.get(field) is not None and math.isfinite(float(row[field]))]
    return {
        "available_n": len(values),
        "mean": statistics.fmean(values) if values else None,
        "median": statistics.median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def run_comparison() -> Dict[str, Any]:
    analytical = generate_dataset_a_cube_goal()
    rows = [compare_sample(f"sample_{index:04d}", analytical) for index in range(1, 51)]
    summary_fields = (
        "centroid_difference_px", "absolute_area_difference_percent",
        "symmetry_aware_orientation_difference_deg",
        "d4_corner_rmse_px_min_area_rectangle", "recorded_minus_analytical_depth_m",
    )
    return {
        "comparison_schema_version": "dataset-a-analytical-vs-recorded-1.0.0",
        "role": "DIAGNOSTIC_ONLY_HISTORICAL_RECORDED_GOAL_NEVER_INPUT",
        "analytical_goal": analytical,
        "summary": {field: _stats(rows, field) for field in summary_fields},
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "goal_audit")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    report = run_comparison()
    if not args.validate_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "dataset_a_analytical_vs_recorded_goal.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        rows = report["rows"]
        with (args.output_dir / "dataset_a_analytical_vs_recorded_goal.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
