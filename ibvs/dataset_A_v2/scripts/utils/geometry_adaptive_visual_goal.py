#!/usr/bin/env python3
"""Geometry-adaptive analytical corner-goal solver for visual servoing."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


SQUARE_DIMENSION_TOLERANCE_M = 1e-4


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    result = np.eye(4, dtype=float)
    result[:3, :3] = rotation.T
    result[:3, 3] = -rotation.T @ translation
    return result


def rigid_errors(transform: np.ndarray) -> dict[str, float]:
    rotation = transform[:3, :3]
    return {
        "bottom_row_max_abs": float(
            np.max(np.abs(transform[3] - np.array([0.0, 0.0, 0.0, 1.0])))
        ),
        "orthonormal_max_abs": float(
            np.max(np.abs(rotation.T @ rotation - np.eye(3)))
        ),
        "determinant_abs_error": abs(float(np.linalg.det(rotation)) - 1.0),
    }


def physical_top_corners(width_m: float, length_m: float) -> np.ndarray:
    """Return corners in fixed physical order: -x/-y, +x/-y, +x/+y, -x/+y."""
    return np.array(
        [
            [-width_m / 2.0, -length_m / 2.0, 0.0],
            [width_m / 2.0, -length_m / 2.0, 0.0],
            [width_m / 2.0, length_m / 2.0, 0.0],
            [-width_m / 2.0, length_m / 2.0, 0.0],
        ],
        dtype=float,
    )


def dimension_aware_quad_alignment(
    current_corners_uv: np.ndarray,
    goal_corners_uv: np.ndarray,
    *,
    length_m: float,
    width_m: float,
    fx: float,
    fy: float,
    square_tolerance_m: float = SQUARE_DIMENSION_TOLERANCE_M,
) -> dict[str, Any]:
    """Align physical top corners under square D4 or rectangular C2 symmetry."""
    current = np.asarray(current_corners_uv, dtype=float).reshape(4, 2)
    goal = np.asarray(goal_corners_uv, dtype=float).reshape(4, 2)
    values = (length_m, width_m, fx, fy, square_tolerance_m)
    if not all(math.isfinite(float(value)) and float(value) > 0.0 for value in values):
        raise ValueError("dimensions, focal lengths, and tolerance must be positive")

    square = abs(float(length_m) - float(width_m)) <= float(square_tolerance_m)
    considered = []
    rejected = []
    for reversed_winding in (False, True):
        base = goal[::-1].copy() if reversed_winding else goal.copy()
        for shift in range(4):
            name = f"{'reversed_' if reversed_winding else ''}shift_{shift}"
            if square or shift % 2 == 0:
                considered.append(
                    {
                        "name": name,
                        "points": np.roll(base, -shift, axis=0),
                        "preserves_axes": True,
                    }
                )
            else:
                rejected.append(name)

    best = None
    for spec in considered:
        delta_px = current - spec["points"]
        delta_norm = np.column_stack(
            [delta_px[:, 0] / float(fx), delta_px[:, 1] / float(fy)]
        )
        rmse_px = float(np.sqrt(np.mean(np.sum(delta_px * delta_px, axis=1))))
        rmse_norm = float(
            np.sqrt(np.mean(np.sum(delta_norm * delta_norm, axis=1)))
        )
        candidate = (rmse_norm, rmse_px, spec)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        raise RuntimeError("No valid goal-corner correspondences")

    aligned = np.asarray(best[2]["points"], dtype=float)

    def long_axis_angle_deg(points: np.ndarray) -> float:
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        vector = edges[int(np.argmax(lengths))]
        return math.degrees(math.atan2(float(vector[1]), float(vector[0])))

    current_long_angle = long_axis_angle_deg(current)
    goal_long_angle = long_axis_angle_deg(aligned)
    long_axis_error = abs(
        ((current_long_angle - goal_long_angle + 90.0) % 180.0) - 90.0
    )
    return {
        "object_top_symmetry": "square_d4" if square else "rectangle_c2",
        "considered_permutations": [spec["name"] for spec in considered],
        "selected_permutation": best[2]["name"],
        "selected_permutation_preserves_axes": True,
        "rejected_axis_swapping_permutations": rejected,
        "aligned_goal_corners_uv": aligned.tolist(),
        "per_corner_pixel_errors": np.linalg.norm(current - aligned, axis=1).tolist(),
        "corner_rmse_px": float(best[1]),
        "corner_rmse_norm": float(best[0]),
        "long_axis_error_deg": float(long_axis_error),
    }


def generated_goal_candidate_metrics(
    *,
    current_corners_uv: np.ndarray,
    current_centroid_uv: Sequence[float],
    current_area_px: float,
    goal_corners_uv: np.ndarray,
    length_m: float,
    width_m: float,
    fx: float,
    fy: float,
) -> dict[str, Any]:
    """Return initial-state-only image error to a generated analytical goal."""
    alignment = dimension_aware_quad_alignment(
        current_corners_uv,
        goal_corners_uv,
        length_m=length_m,
        width_m=width_m,
        fx=fx,
        fy=fy,
    )
    current_centroid = np.asarray(current_centroid_uv, dtype=float).reshape(2)
    goal = np.asarray(goal_corners_uv, dtype=float).reshape(4, 2)
    goal_centroid = np.mean(goal, axis=0)
    goal_x = goal[:, 0]
    goal_y = goal[:, 1]
    goal_area = 0.5 * abs(
        float(np.dot(goal_x, np.roll(goal_y, -1)))
        - float(np.dot(goal_y, np.roll(goal_x, -1)))
    )
    area = float(current_area_px)
    if not math.isfinite(area) or area <= 0.0 or goal_area <= 0.0:
        area_ratio = math.nan
    else:
        area_ratio = area / goal_area
    return {
        "generated_goal_centroid_error_px": float(
            np.linalg.norm(current_centroid - goal_centroid)
        ),
        "generated_goal_corner_rmse_norm": alignment["corner_rmse_norm"],
        "generated_goal_corner_rmse_px": alignment["corner_rmse_px"],
        "generated_goal_area_ratio": float(area_ratio),
        "generated_goal_long_axis_error_deg": alignment["long_axis_error_deg"],
        "generated_goal_selected_permutation": alignment["selected_permutation"],
        "generated_goal_selected_permutation_preserves_axes": alignment[
            "selected_permutation_preserves_axes"
        ],
        "generated_goal_considered_permutations": alignment[
            "considered_permutations"
        ],
        "generated_goal_rejected_axis_swapping_permutations": alignment[
            "rejected_axis_swapping_permutations"
        ],
        "generated_goal_aligned_corners_uv": alignment["aligned_goal_corners_uv"],
        "generated_goal_per_corner_pixel_errors": alignment[
            "per_corner_pixel_errors"
        ],
    }


def generated_goal_handoff_selection_components(row: Mapping[str, Any]) -> dict[str, float]:
    """Score safe candidates toward the generated analytical controller basin."""
    status_ok = row.get("status") == "ok"
    handoff_safe = row.get("handoff_ok") is True
    inside_basin = row.get("generated_goal_inside_analytical_basin") is True

    def finite_or(value: Any, fallback: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return fallback
        return parsed if math.isfinite(parsed) else fallback

    hard_gate = 0.0 if status_ok and handoff_safe else 1000.0
    basin = 0.0 if inside_basin else 100.0
    corner = 10.0 * finite_or(
        row.get("generated_goal_corner_rmse_norm"), 10.0
    )
    centroid = finite_or(
        row.get("generated_goal_centroid_error_px"), 2000.0
    ) / math.hypot(1280.0, 720.0)
    joint = 0.02 * finite_or(row.get("delta_q_norm_rad"), 10.0)
    condition = min(finite_or(row.get("L_cond"), 1000.0), 1000.0) / 10000.0
    return {
        "hard_safety_visibility_gate_penalty": hard_gate,
        "generated_goal_basin_penalty": basin,
        "generated_goal_corner_penalty": corner,
        "generated_goal_centroid_penalty": centroid,
        "joint_displacement_secondary_penalty": joint,
        "interaction_condition_secondary_penalty": condition,
        "selection_score": hard_gate + basin + corner + centroid + joint + condition,
    }


def _parse_intrinsics(intrinsics: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
    if isinstance(intrinsics, Mapping):
        parsed = {name: float(intrinsics[name]) for name in ("fx", "fy", "cx", "cy")}
    else:
        values = list(intrinsics)
        if len(values) != 4:
            raise ValueError("intrinsics sequence must be [fx, fy, cx, cy]")
        parsed = dict(zip(("fx", "fy", "cx", "cy"), map(float, values)))
    if not all(math.isfinite(value) for value in parsed.values()):
        raise ValueError("intrinsics must be finite")
    if parsed["fx"] <= 0.0 or parsed["fy"] <= 0.0:
        raise ValueError("focal lengths must be positive")
    return parsed


def _orientation_matrix(orientation: np.ndarray) -> np.ndarray:
    array = np.asarray(orientation, dtype=float)
    if array.shape == (4, 4):
        if np.linalg.norm(array[:3, 3]) > 1e-12:
            raise ValueError("top_T_tcp_orientation 4x4 input must have zero translation")
        array = array[:3, :3]
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise ValueError("top_T_tcp_orientation must be a finite 3x3 or zero-translation 4x4")
    probe = make_transform(array, np.zeros(3))
    if max(rigid_errors(probe).values()) > 1e-9:
        raise ValueError("top_T_tcp_orientation is not a rigid rotation")
    return array.copy()


def _image_direction_for_top_axis(
    top_axis: np.ndarray,
    top_R_tcp: np.ndarray,
    tcp_T_camera_optical: np.ndarray,
) -> np.ndarray:
    top_R_camera = top_R_tcp @ tcp_T_camera_optical[:3, :3]
    camera_axis = top_R_camera.T @ np.asarray(top_axis, dtype=float)
    image_direction = camera_axis[:2]
    norm = float(np.linalg.norm(image_direction))
    if norm <= 1e-12:
        raise ValueError("top axis has no finite image-plane direction")
    return image_direction / norm


def grasp_coupled_top_T_tcp_orientation(
    *,
    width_m: float,
    length_m: float,
    square_baseline_top_T_tcp_orientation: np.ndarray,
    tcp_T_camera_optical: np.ndarray,
    square_tolerance_m: float = SQUARE_DIMENSION_TOLERANCE_M,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a task orientation without changing the visibility-height solver.

    The fixed mount maps +Z_TCP to image horizontal and +Y_TCP to image
    vertical. For a rectangular two-finger grasp, +Z_TCP is therefore the jaw
    closing direction and is aligned with the physical short axis. +Y_TCP is
    the finger-length direction and is aligned with the physical long axis.
    """
    width_m = float(width_m)
    length_m = float(length_m)
    square_tolerance_m = float(square_tolerance_m)
    if not all(math.isfinite(value) and value > 0.0 for value in (width_m, length_m)):
        raise ValueError("width_m and length_m must be positive and finite")
    if not math.isfinite(square_tolerance_m) or square_tolerance_m <= 0.0:
        raise ValueError("square_tolerance_m must be positive and finite")
    baseline = _orientation_matrix(square_baseline_top_T_tcp_orientation)
    mount = np.asarray(tcp_T_camera_optical, dtype=float)
    if mount.shape != (4, 4) or max(rigid_errors(mount).values()) > 1e-9:
        raise ValueError("tcp_T_camera_optical must be a rigid 4x4 transform")

    square = abs(length_m - width_m) <= square_tolerance_m
    top_x = np.array([1.0, 0.0, 0.0])
    top_y = np.array([0.0, 1.0, 0.0])
    top_z = np.array([0.0, 0.0, 1.0])
    if square:
        orientation = baseline
        long_axis = top_y
        short_axis = top_x
        long_axis_name = "not_unique_square_d4_reference_+Y_top"
        short_axis_name = "not_unique_square_d4_reference_+X_top"
        orientation_source = "verified_cube_top_T_tcp_orientation_d4_preserved"
        goal_definition = (
            "square_d4: preserve verified cube orientation; in-plane long/short "
            "axes are physically equivalent"
        )
    else:
        if length_m > width_m:
            long_axis = top_y
            short_axis = top_x
            long_axis_name = "+Y_top_length"
            short_axis_name = "+X_top_width"
        else:
            long_axis = top_x
            short_axis = top_y
            long_axis_name = "+X_top_width"
            short_axis_name = "+Y_top_length"

        tcp_approach_axis_top = -top_z
        tcp_closing_axis_top = short_axis
        tcp_finger_length_axis_top = np.cross(
            tcp_closing_axis_top,
            tcp_approach_axis_top,
        )
        orientation = np.column_stack(
            [
                tcp_approach_axis_top,
                tcp_finger_length_axis_top,
                tcp_closing_axis_top,
            ]
        )
        orientation = _orientation_matrix(orientation)
        orientation_source = (
            "rectangular_grasp_coupled_tcp_axes_from_dimensions_and_fixed_mount"
        )
        goal_definition = (
            "rectangle_c2: +X_TCP approaches along -Z_top; +Z_TCP jaw closure "
            "aligns with object short axis; +Y_TCP finger length aligns with "
            "object long axis"
        )

    long_image = _image_direction_for_top_axis(
        long_axis,
        orientation,
        mount,
    )
    short_image = _image_direction_for_top_axis(
        short_axis,
        orientation,
        mount,
    )
    diagnostics = {
        "grasp_goal_definition": goal_definition,
        "gripper_closing_axis": "+Z_TCP",
        "gripper_finger_length_axis": "+Y_TCP",
        "desired_object_long_axis": long_axis_name,
        "desired_object_short_axis": short_axis_name,
        "desired_long_axis_image_direction": long_image.tolist(),
        "desired_short_axis_image_direction": short_image.tolist(),
        "desired_goal_long_edge_vertical": (
            None
            if square
            else bool(abs(long_image[1]) > abs(long_image[0]))
        ),
        "goal_orientation_source": orientation_source,
        "object_top_symmetry": "square_d4" if square else "rectangle_c2",
        "square_dimension_tolerance_m": square_tolerance_m,
        "selected_top_T_tcp_orientation": orientation.tolist(),
    }
    return orientation, diagnostics


def _validate_inputs(
    width_m: float,
    length_m: float,
    tcp_T_camera_optical: np.ndarray,
    intrinsics: dict[str, float],
    image_width: int,
    image_height: int,
    min_tcp_height_m: float,
    max_tcp_height_m: float,
    required_margin_px: float,
    minimum_corner_depth_m: float,
    maximum_bbox_area_ratio: float,
    height_step_m: float,
    refinement_tolerance_m: float,
) -> None:
    scalar_values = (
        width_m,
        length_m,
        min_tcp_height_m,
        max_tcp_height_m,
        required_margin_px,
        minimum_corner_depth_m,
        maximum_bbox_area_ratio,
        height_step_m,
        refinement_tolerance_m,
        *intrinsics.values(),
    )
    if not all(math.isfinite(float(value)) for value in scalar_values):
        raise ValueError("all scalar inputs must be finite")
    if width_m <= 0.0 or length_m <= 0.0:
        raise ValueError("width_m and length_m must be positive")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if min_tcp_height_m < 0.0 or max_tcp_height_m < min_tcp_height_m:
        raise ValueError("invalid TCP-height bounds")
    if height_step_m <= 0.0 or refinement_tolerance_m <= 0.0:
        raise ValueError("search steps must be positive")
    if required_margin_px < 0.0:
        raise ValueError("required_margin_px must be nonnegative")
    if minimum_corner_depth_m <= 0.0:
        raise ValueError("minimum_corner_depth_m must be positive")
    if not 0.0 < maximum_bbox_area_ratio <= 1.0:
        raise ValueError("maximum_bbox_area_ratio must lie in (0, 1]")
    if 2.0 * required_margin_px >= min(image_width, image_height):
        raise ValueError("required margin leaves no usable image region")
    mount = np.asarray(tcp_T_camera_optical, dtype=float)
    if mount.shape != (4, 4) or not np.all(np.isfinite(mount)):
        raise ValueError("tcp_T_camera_optical must be a finite 4x4")
    if max(rigid_errors(mount).values()) > 1e-9:
        raise ValueError("tcp_T_camera_optical is not rigid")


def _projection_at_height(
    height_m: float,
    width_m: float,
    length_m: float,
    orientation: np.ndarray,
    tcp_T_camera_optical: np.ndarray,
    intrinsics: dict[str, float],
    image_width: int,
    image_height: int,
    required_margin_px: float,
    minimum_corner_depth_m: float,
    maximum_bbox_area_ratio: float,
) -> dict[str, Any]:
    top_T_tcp = make_transform(orientation, np.array([0.0, 0.0, height_m]))
    top_T_camera = top_T_tcp @ tcp_T_camera_optical
    camera_T_top = invert_transform(top_T_camera)
    corners_top = physical_top_corners(width_m, length_m)
    homogeneous = np.column_stack([corners_top, np.ones(4)])
    corners_camera = (camera_T_top @ homogeneous.T).T[:, :3]
    finite = bool(
        np.all(np.isfinite(corners_camera))
        and np.all(np.isfinite(top_T_tcp))
        and np.all(np.isfinite(top_T_camera))
    )
    positive_count = int(np.sum(corners_camera[:, 2] > 0.0)) if finite else 0
    if finite and positive_count == 4:
        projected = np.column_stack(
            [
                intrinsics["fx"] * corners_camera[:, 0] / corners_camera[:, 2]
                + intrinsics["cx"],
                intrinsics["fy"] * corners_camera[:, 1] / corners_camera[:, 2]
                + intrinsics["cy"],
            ]
        )
        finite = bool(np.all(np.isfinite(projected)))
    else:
        projected = np.full((4, 2), math.nan)
    if finite and positive_count == 4:
        margins = np.column_stack(
            [
                projected[:, 0],
                image_width - 1.0 - projected[:, 0],
                projected[:, 1],
                image_height - 1.0 - projected[:, 1],
            ]
        )
        minimum_margin = float(np.min(margins))
        projected_width = float(np.ptp(projected[:, 0]))
        projected_height = float(np.ptp(projected[:, 1]))
        area_ratio = projected_width * projected_height / (image_width * image_height)
        centroid = np.mean(projected, axis=0)
    else:
        minimum_margin = -math.inf
        projected_width = projected_height = area_ratio = math.inf
        centroid = np.full(2, math.nan)
    minimum_depth = (
        float(np.min(corners_camera[:, 2])) if finite else math.nan
    )
    rigid_valid = bool(
        max(rigid_errors(top_T_tcp).values()) <= 1e-9
        and max(rigid_errors(top_T_camera).values()) <= 1e-9
    )
    checks = {
        "finite_projection": finite,
        "all_positive_depth": positive_count == 4,
        "minimum_depth": bool(
            finite and minimum_depth >= minimum_corner_depth_m - 1e-12
        ),
        "minimum_margin": bool(
            finite and minimum_margin >= required_margin_px - 1e-9
        ),
        "maximum_area_ratio": bool(
            finite and area_ratio <= maximum_bbox_area_ratio + 1e-12
        ),
        "rigid_transforms": rigid_valid,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return {
        "height_m": float(height_m),
        "valid": not reasons,
        "failed_checks": reasons,
        "checks": checks,
        "positive_depth_corner_count": positive_count,
        "minimum_corner_depth_m": minimum_depth,
        "minimum_image_margin_px": minimum_margin,
        "projected_width_px": projected_width,
        "projected_height_px": projected_height,
        "projected_bbox_area_ratio": area_ratio,
        "desired_corners_uv": projected,
        "desired_corner_vector_uv": projected.reshape(-1),
        "desired_centroid_uv": centroid,
        "top_T_tcp_visual": top_T_tcp,
        "top_T_camera_optical_visual": top_T_camera,
        "corners_camera_xyz": corners_camera,
        "rigid_transform_valid": rigid_valid,
    }


def _analytical_lower_bound(
    width_m: float,
    length_m: float,
    orientation: np.ndarray,
    tcp_T_camera_optical: np.ndarray,
    intrinsics: dict[str, float],
    image_width: int,
    image_height: int,
    required_margin_px: float,
    minimum_corner_depth_m: float,
) -> dict[str, float]:
    corners = physical_top_corners(width_m, length_m)

    def camera_points(height: float) -> np.ndarray:
        top_T_tcp = make_transform(orientation, np.array([0.0, 0.0, height]))
        camera_T_top = invert_transform(top_T_tcp @ tcp_T_camera_optical)
        homogeneous = np.column_stack([corners, np.ones(4)])
        return (camera_T_top @ homogeneous.T).T[:, :3]

    points_at_zero = camera_points(0.0)
    points_at_one = camera_points(1.0)
    depth_slope = float(
        np.mean(points_at_one[:, 2]) - np.mean(points_at_zero[:, 2])
    )
    depth_intercept = float(np.mean(points_at_zero[:, 2]))
    x_span = float(np.ptp(points_at_zero[:, 0]))
    y_span = float(np.ptp(points_at_zero[:, 1]))
    usable_width = image_width - 2.0 * required_margin_px
    usable_height = image_height - 2.0 * required_margin_px
    depth_from_width = intrinsics["fx"] * x_span / usable_width
    depth_from_height = intrinsics["fy"] * y_span / usable_height
    required_center_depth = max(
        depth_from_width, depth_from_height, minimum_corner_depth_m
    )
    if depth_slope <= 1e-12:
        estimated_height = math.inf
    else:
        estimated_height = (required_center_depth - depth_intercept) / depth_slope
    return {
        "camera_x_span_m": x_span,
        "camera_y_span_m": y_span,
        "usable_image_width_px": usable_width,
        "usable_image_height_px": usable_height,
        "required_depth_from_width_m": depth_from_width,
        "required_depth_from_height_m": depth_from_height,
        "required_center_depth_m": required_center_depth,
        "center_depth_slope_per_tcp_height": depth_slope,
        "center_depth_intercept_m": depth_intercept,
        "estimated_tcp_height_m": float(estimated_height),
    }


def _trace_row(phase: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "phase": phase,
        "height_m": result["height_m"],
        "valid": result["valid"],
        "failed_checks": ";".join(result["failed_checks"]),
        "positive_depth_corner_count": result["positive_depth_corner_count"],
        "minimum_corner_depth_m": result["minimum_corner_depth_m"],
        "minimum_image_margin_px": result["minimum_image_margin_px"],
        "projected_width_px": result["projected_width_px"],
        "projected_height_px": result["projected_height_px"],
        "projected_bbox_area_ratio": result["projected_bbox_area_ratio"],
        "desired_centroid_u_px": result["desired_centroid_uv"][0],
        "desired_centroid_v_px": result["desired_centroid_uv"][1],
    }


def solve_visual_goal(
    width_m: float,
    length_m: float,
    top_T_tcp_orientation: np.ndarray,
    tcp_T_camera_optical: np.ndarray,
    intrinsics: Mapping[str, float] | Sequence[float],
    image_width: int,
    image_height: int,
    min_tcp_height_m: float = 0.250,
    max_tcp_height_m: float = 0.600,
    required_margin_px: float = 20.0,
    minimum_corner_depth_m: float = 0.18,
    maximum_bbox_area_ratio: float = 0.80,
    height_step_m: float = 0.005,
    *,
    binary_refinement: bool = True,
    refinement_tolerance_m: float = 0.0001,
    max_refinement_iterations: int = 32,
) -> dict[str, Any]:
    """Return the minimum centered TCP height satisfying exact projection gates."""
    parsed_intrinsics = _parse_intrinsics(intrinsics)
    orientation = _orientation_matrix(top_T_tcp_orientation)
    mount = np.asarray(tcp_T_camera_optical, dtype=float)
    _validate_inputs(
        width_m,
        length_m,
        mount,
        parsed_intrinsics,
        int(image_width),
        int(image_height),
        min_tcp_height_m,
        max_tcp_height_m,
        required_margin_px,
        minimum_corner_depth_m,
        maximum_bbox_area_ratio,
        height_step_m,
        refinement_tolerance_m,
    )
    if not isinstance(max_refinement_iterations, int) or max_refinement_iterations <= 0:
        raise ValueError("max_refinement_iterations must be a positive integer")

    lower_bound = _analytical_lower_bound(
        width_m,
        length_m,
        orientation,
        mount,
        parsed_intrinsics,
        int(image_width),
        int(image_height),
        required_margin_px,
        minimum_corner_depth_m,
    )
    trace = []

    def evaluate(height: float, phase: str) -> dict[str, Any]:
        result = _projection_at_height(
            height,
            width_m,
            length_m,
            orientation,
            mount,
            parsed_intrinsics,
            int(image_width),
            int(image_height),
            required_margin_px,
            minimum_corner_depth_m,
            maximum_bbox_area_ratio,
        )
        trace.append(_trace_row(phase, result))
        return result

    minimum_result = evaluate(min_tcp_height_m, "minimum_height_probe")
    selected = minimum_result if minimum_result["valid"] else None
    lower_invalid_height = min_tcp_height_m if not minimum_result["valid"] else None

    if selected is None:
        estimated = lower_bound["estimated_tcp_height_m"]
        if not math.isfinite(estimated):
            start_height = max_tcp_height_m + height_step_m
        else:
            start_height = max(min_tcp_height_m, estimated)
            grid_steps = math.ceil(
                max(0.0, start_height - min_tcp_height_m) / height_step_m - 1e-12
            )
            start_height = min_tcp_height_m + grid_steps * height_step_m
        height = start_height
        while height <= max_tcp_height_m + 1e-12:
            height = min(height, max_tcp_height_m)
            result = evaluate(height, "coarse_search")
            if result["valid"]:
                selected = result
                break
            lower_invalid_height = height
            if math.isclose(height, max_tcp_height_m, abs_tol=1e-12):
                break
            height += height_step_m

    if selected is None:
        final_reasons = trace[-1]["failed_checks"].split(";") if trace else []
        if "finite_projection" in final_reasons:
            failure_reason = "nonfinite_projection"
        elif "rigid_transforms" in final_reasons:
            failure_reason = "invalid_transform"
        elif "minimum_depth" in final_reasons:
            failure_reason = "depth_constraint_unsatisfied"
        elif "minimum_margin" in final_reasons:
            failure_reason = "margin_constraint_unsatisfied"
        elif "maximum_area_ratio" in final_reasons:
            failure_reason = "area_constraint_unsatisfied"
        else:
            failure_reason = "no_valid_height_within_bounds"
        return {
            "success": False,
            "failure_reason": failure_reason,
            "failure_detail": "no_valid_height_within_bounds",
            "selected_tcp_height_m": None,
            "top_T_tcp_visual": None,
            "top_T_camera_optical_visual": None,
            "desired_ordered_corners_uv": None,
            "desired_corner_vector_uv": None,
            "desired_centroid_uv": None,
            "projected_width_px": None,
            "projected_height_px": None,
            "projected_bbox_area_ratio": None,
            "minimum_corner_depth_m": None,
            "minimum_image_margin_px": None,
            "analytical_lower_bound": lower_bound,
            "search_trace": trace,
        }

    coarse_selected_height = selected["height_m"]
    if (
        binary_refinement
        and lower_invalid_height is not None
        and selected["height_m"] - lower_invalid_height > refinement_tolerance_m
    ):
        low = lower_invalid_height
        high = selected["height_m"]
        for _ in range(max_refinement_iterations):
            if high - low <= refinement_tolerance_m:
                break
            midpoint = 0.5 * (low + high)
            result = evaluate(midpoint, "binary_refinement")
            if result["valid"]:
                selected = result
                high = midpoint
            else:
                low = midpoint

    return {
        "success": True,
        "failure_reason": "",
        "failure_detail": "",
        "selected_tcp_height_m": selected["height_m"],
        "coarse_selected_tcp_height_m": coarse_selected_height,
        "binary_refinement_used": bool(
            binary_refinement
            and selected["height_m"] < coarse_selected_height - 1e-12
        ),
        "top_T_tcp_visual": selected["top_T_tcp_visual"],
        "top_T_camera_optical_visual": selected["top_T_camera_optical_visual"],
        "desired_ordered_corners_uv": selected["desired_corners_uv"],
        "desired_corner_vector_uv": selected["desired_corner_vector_uv"],
        "desired_centroid_uv": selected["desired_centroid_uv"],
        "projected_width_px": selected["projected_width_px"],
        "projected_height_px": selected["projected_height_px"],
        "projected_bbox_area_ratio": selected["projected_bbox_area_ratio"],
        "minimum_corner_depth_m": selected["minimum_corner_depth_m"],
        "minimum_image_margin_px": selected["minimum_image_margin_px"],
        "positive_depth_corner_count": selected["positive_depth_corner_count"],
        "rigid_transform_valid": selected["rigid_transform_valid"],
        "analytical_lower_bound": lower_bound,
        "search_trace": trace,
    }


__all__ = [
    "dimension_aware_quad_alignment",
    "generated_goal_candidate_metrics",
    "generated_goal_handoff_selection_components",
    "grasp_coupled_top_T_tcp_orientation",
    "physical_top_corners",
    "solve_visual_goal",
]
