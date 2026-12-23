"""Frozen analytical runtime-geometry goals for the paired Phase-1 benchmark.

The projection/height solver is imported from the existing implementation used
by Dataset B. Per-sample recorded goal RGB, depth, features, masks, and joints
are deliberately absent from this module's API.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from typing import Any, Dict, Mapping, Sequence

import cv2
import numpy as np

from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (
    SQUARE_DIMENSION_TOLERANCE_M,
    grasp_coupled_top_T_tcp_orientation,
    solve_visual_goal,
)
from rgbd_servoing.simulation.cube.utils.moment_visual_features import (
    compute_moment_visual_features,
)

from .constants import DATASET_A_INTRINSICS, DATASET_A_OBJECT_DIMENSIONS_M


GOAL_ENGINE_VERSION = "phase1-analytical-runtime-goal-1.0.0"
DATASET_A_GOAL_SOURCE = "ANALYTICAL_RUNTIME_GEOMETRY_D4"
DATASET_B_GOAL_SOURCE = "ANALYTICAL_RUNTIME_GEOMETRY_C2"
HISTORICAL_DATASET_A_GOAL_SOURCE = "HISTORICAL_RECORDED_GOAL"

# Frozen task configuration, transcribed from the validated task/mount record.
# It is scientific apparatus configuration, not a per-sample recorded goal.
FROZEN_SQUARE_BASELINE_TOP_R_TCP = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], dtype=float
)
FROZEN_TCP_T_CAMERA_OPTICAL = np.array(
    [
        [5.82917970200599e-16, 3.1256772798744207e-16, 1.0, 0.10000000000000009],
        [-2.9997809453948755e-16, -1.0000000000000004, 4.165324909306718e-16, 0.07199999999999995],
        [1.0000000000000004, -4.357399039135323e-16, -3.8492420587446443e-16, 0.0010000000000000044],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=float,
)

SOLVER_CONFIGURATION = {
    "minimum_tcp_height_m": 0.250,
    "maximum_tcp_height_m": 0.600,
    "required_margin_px": 10.0,
    "minimum_corner_depth_m": 0.18,
    "maximum_bbox_area_ratio": 0.80,
    "height_step_m": 0.005,
    "binary_refinement": True,
    "refinement_tolerance_m": 0.0001,
}


def _finite_positive(values: Sequence[float], name: str) -> list[float]:
    parsed = [float(value) for value in values]
    if len(parsed) != 3 or not all(math.isfinite(value) and value > 0 for value in parsed):
        raise ValueError(f"{name} must contain three finite positive values")
    return parsed


def _polygon_area(corners: np.ndarray) -> float:
    x, y = corners[:, 0], corners[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _canonical_edge_angle_deg(corners: np.ndarray) -> float:
    edge = corners[1] - corners[0]
    raw = math.degrees(math.atan2(float(edge[1]), float(edge[0])))
    return float(raw % 90.0)


def _goal_mask(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 255)
    return mask


def _reduced_moments(moment: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "centroid_px": moment["centroid_px"],
        "centroid_normalized": moment["centroid_normalized"],
        "area_px_rasterized": moment["area_px"],
        "area_normalized": moment["area_normalized"],
        "inverse_sqrt_area": moment["inverse_sqrt_area"],
        "second_moment_covariance_px2": moment["second_moment_covariance_px2"],
        "second_moment_covariance_normalized": moment["second_moment_covariance_normalized"],
        "principal_angle_deg": moment["principal_angle_deg"],
        "anisotropy": moment["anisotropy"],
        "orientation_reliable": moment["mask_validity"]["orientation_reliable"],
        "mask_valid": moment["mask_valid"],
    }


def generate_analytical_goal(
    *,
    dataset: str,
    object_dimensions_m: Sequence[float],
    camera_intrinsics: Mapping[str, float],
    tcp_T_camera_optical: Sequence[Sequence[float]] = FROZEN_TCP_T_CAMERA_OPTICAL,
    square_baseline_top_R_tcp: Sequence[Sequence[float]] = FROZEN_SQUARE_BASELINE_TOP_R_TCP,
    solver_configuration: Mapping[str, Any] = SOLVER_CONFIGURATION,
) -> Dict[str, Any]:
    """Generate a goal solely from apparatus, runtime geometry, and task semantics."""
    length_m, width_m, height_m = _finite_positive(object_dimensions_m, "object_dimensions_m")
    intrinsics = {key: float(camera_intrinsics[key]) for key in ("fx", "fy", "cx", "cy")}
    image_width = int(camera_intrinsics["width"])
    image_height = int(camera_intrinsics["height"])
    mount = np.asarray(tcp_T_camera_optical, dtype=float).reshape(4, 4)
    baseline = np.asarray(square_baseline_top_R_tcp, dtype=float).reshape(3, 3)
    orientation, semantics = grasp_coupled_top_T_tcp_orientation(
        width_m=width_m,
        length_m=length_m,
        square_baseline_top_T_tcp_orientation=baseline,
        tcp_T_camera_optical=mount,
        square_tolerance_m=SQUARE_DIMENSION_TOLERANCE_M,
    )
    square = semantics["object_top_symmetry"] == "square_d4"
    expected_dataset = "Dataset_A" if square else "Dataset_B"
    if dataset != expected_dataset:
        raise ValueError(
            f"{dataset} dimensions imply {semantics['object_top_symmetry']}; expected {expected_dataset}"
        )
    cfg = dict(solver_configuration)
    result = solve_visual_goal(
        width_m=width_m,
        length_m=length_m,
        top_T_tcp_orientation=orientation,
        tcp_T_camera_optical=mount,
        intrinsics=intrinsics,
        image_width=image_width,
        image_height=image_height,
        min_tcp_height_m=float(cfg["minimum_tcp_height_m"]),
        max_tcp_height_m=float(cfg["maximum_tcp_height_m"]),
        required_margin_px=float(cfg["required_margin_px"]),
        minimum_corner_depth_m=float(cfg["minimum_corner_depth_m"]),
        maximum_bbox_area_ratio=float(cfg["maximum_bbox_area_ratio"]),
        height_step_m=float(cfg["height_step_m"]),
        binary_refinement=bool(cfg["binary_refinement"]),
        refinement_tolerance_m=float(cfg["refinement_tolerance_m"]),
    )
    if not result.get("success"):
        raise RuntimeError(f"analytical goal solve failed: {result.get('failure_reason')}")
    corners = np.asarray(result["desired_ordered_corners_uv"], dtype=float).reshape(4, 2)
    continuous_area = _polygon_area(corners)
    mask = _goal_mask(corners, image_width, image_height)
    moments = _reduced_moments(compute_moment_visual_features(mask, intrinsics))
    canonical_angle = _canonical_edge_angle_deg(corners)
    top_T_camera = np.asarray(result["top_T_camera_optical_visual"], dtype=float)
    source = DATASET_A_GOAL_SOURCE if square else DATASET_B_GOAL_SOURCE
    orientation_record = {
        "orientation_symmetry_class": "D4" if square else "C2",
        "orientation_period_deg": 90.0 if square else 180.0,
        "desired_orientation_task_deg": canonical_angle,
        "desired_orientation_unique": not square,
        "equivalent_orientation_representatives_deg": (
            [float((canonical_angle + 90.0 * k) % 360.0) for k in range(4)]
            if square else [canonical_angle, float((canonical_angle + 180.0) % 360.0)]
        ),
        "physical_rotation_equivalence": "C4" if square else "C2",
        "corner_correspondence_group": "D4" if square else "C2_WITH_WINDING_EQUIVALENCE",
        "observability_note": (
            "square in-plane axis identity is not unique; the angle is a canonical representative modulo 90 degrees"
            if square else "long/short axes identify orientation modulo 180 degrees"
        ),
    }
    record = {
        "goal_engine_version": GOAL_ENGINE_VERSION,
        "goal_source": source,
        "goal_generation_method": "shared_geometry_adaptive_projection_minimum_valid_standoff",
        "goal_dependency_mode": "runtime_geometry_calibration_and_task_only",
        "historical_recorded_goal_used": False,
        "dataset": dataset,
        "object_dimensions_m": [length_m, width_m, height_m],
        "object_top_geometry": "square" if square else "rectangle",
        "camera_intrinsics": {**intrinsics, "width": image_width, "height": image_height},
        "camera_calibration_reference": "frozen_phase1_intrinsics_and_tcp_T_camera_optical",
        "tcp_T_camera_optical": mount.tolist(),
        "goal_top_R_tcp": orientation.tolist(),
        "goal_semantics": semantics,
        **orientation_record,
        "desired_centroid_px": np.mean(corners, axis=0).tolist(),
        "desired_area_px2": continuous_area,
        "desired_scale_representation": {
            "rho_sqrt_area_px": math.sqrt(continuous_area),
            "inverse_sqrt_normalized_area": moments["inverse_sqrt_area"],
        },
        "desired_top_face_corners": corners.tolist(),
        "desired_corner_ordering": "physical -x/-y,+x/-y,+x/+y,-x/+y; D4-aligned at evaluation for square",
        "desired_moment_features": moments,
        "desired_tcp_height_m": float(result["selected_tcp_height_m"]),
        "desired_camera_standoff_m": float(top_T_camera[2, 3]),
        "minimum_corner_depth_m": float(result["minimum_corner_depth_m"]),
        "minimum_visibility_margin_px": float(result["minimum_image_margin_px"]),
        "solver_configuration": cfg,
        "solver_diagnostics": {
            "coarse_selected_tcp_height_m": result["coarse_selected_tcp_height_m"],
            "binary_refinement_used": result["binary_refinement_used"],
            "projected_width_px": result["projected_width_px"],
            "projected_height_px": result["projected_height_px"],
            "projected_bbox_area_ratio": result["projected_bbox_area_ratio"],
            "positive_depth_corner_count": result["positive_depth_corner_count"],
            "rigid_transform_valid": result["rigid_transform_valid"],
        },
        "forbidden_inputs": [
            "metadata.goal_joints", "metadata.goal_features", "goal_rgb.png",
            "goal_depth.npy", "goal_mask.png", "goal_extractor_outputs",
        ],
    }
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"))
    record["goal_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return record


def generate_dataset_a_cube_goal(
    *,
    object_dimensions_m: Sequence[float] = DATASET_A_OBJECT_DIMENSIONS_M,
    camera_intrinsics: Mapping[str, float] = DATASET_A_INTRINSICS,
) -> Dict[str, Any]:
    return generate_analytical_goal(
        dataset="Dataset_A",
        object_dimensions_m=object_dimensions_m,
        camera_intrinsics=camera_intrinsics,
    )


def assert_no_recorded_goal_leakage(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    """Regression helper: arbitrary recorded fields cannot affect the goal."""
    dimensions = metadata.get("object_dimensions_m", DATASET_A_OBJECT_DIMENSIONS_M)
    calibration = metadata.get("camera_intrinsics", DATASET_A_INTRINSICS)
    baseline = generate_dataset_a_cube_goal(
        object_dimensions_m=dimensions, camera_intrinsics=calibration
    )
    mutated = deepcopy(dict(metadata))
    mutated.update(
        goal_joints=[999.0] * 6,
        goal_features={"cx": -1e9, "cy": 1e9, "area": 3.0},
        goal_rgb_path="/does/not/exist.png",
        goal_depth_path="/does/not/exist.npy",
    )
    comparison = generate_dataset_a_cube_goal(
        object_dimensions_m=mutated.get("object_dimensions_m", DATASET_A_OBJECT_DIMENSIONS_M),
        camera_intrinsics=mutated.get("camera_intrinsics", DATASET_A_INTRINSICS),
    )
    if baseline != comparison:
        raise AssertionError("recorded Dataset-A goal fields changed analytical output")
    return baseline
