#!/usr/bin/env python3
"""Offline moment-IBVS validation on ten stored Dataset B RGB-D observations."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


THESIS_WS = Path(__file__).resolve().parents[4]
SCRIPTS_DIR = THESIS_WS / "src/rgbd_servoing/simulation/cube"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from rgbd_servoing.simulation.cube.utils.analytical_moment_interaction_matrix import (  # noqa: E402
    build_analytical_moment_interaction_matrix,
)
from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (  # noqa: E402
    grasp_coupled_top_T_tcp_orientation,
    solve_visual_goal,
)
from rgbd_servoing.simulation.cube.utils.moment_ibvs_controller import compute_moment_ibvs_command  # noqa: E402
from rgbd_servoing.simulation.cube.utils.moment_visual_features import (  # noqa: E402
    compute_moment_visual_features,
    wrap_orientation_error_deg,
)
from rgbd_servoing.simulation.cube.utils.numerical_moment_interaction_matrix import (  # noqa: E402
    estimate_numerical_moment_interaction_matrix,
)


DATASET_ROOT = THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4"
OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "moment_ibvs_dataset_B_observation_validation"
)
SUMMARY_CSV = OUTPUT_DIR / "dataset_B_moment_ibvs_observation_validation.csv"
ORIENTATION_JSON = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "task_coupled_visual_pregrasp_goal_evaluation"
    / "preferred_task_and_visual_goal.json"
)
SAMPLE_NUMBERS = (1, 13, 25, 37, 50, 14, 16, 27, 41, 47)
GOAL_MARGIN_PX = 10.0
ORIENTATION_ANISOTROPY_THRESHOLD = 0.15
MOMENT_GAIN = 0.06
MOMENT_DAMPING = 0.01
NUMERICAL_TRANSLATION_STEP_M = 0.01
NUMERICAL_ROTATION_STEP_RAD = math.radians(2.0)


CSV_FIELDS = (
    "sample_id",
    "valid",
    "failure_reason",
    "mask_valid",
    "mask_touches_image_border",
    "bbox_margin_px",
    "centroid_error_u_px",
    "centroid_error_v_px",
    "centroid_error_norm_px",
    "centroid_error_x_normalized",
    "centroid_error_y_normalized",
    "inverse_sqrt_area_error",
    "wrapped_orientation_error_deg",
    "weighted_orientation_error_rad",
    "anisotropy",
    "orientation_weight",
    "depth_estimate_m",
    "depth_valid_pixel_count",
    "depth_valid_fraction",
    "inverse_depth_plane_A",
    "inverse_depth_plane_B",
    "inverse_depth_plane_C",
    "plane_residual_rmse_inverse_m",
    "plane_inlier_fraction",
    "depth_model_used",
    "active_feature_count",
    "rank",
    "condition",
    "singular_values",
    "analytical_velocity",
    "analytical_vx",
    "analytical_vy",
    "analytical_vz",
    "analytical_wz",
    "numerical_reference_available",
    "numerical_reference_failure",
    "numerical_rank",
    "numerical_condition",
    "numerical_singular_values",
    "numerical_velocity",
    "numerical_vx",
    "numerical_vy",
    "numerical_vz",
    "numerical_wz",
    "velocity_cosine_similarity",
    "predicted_feature_energy_derivative",
    "locally_error_reducing",
    "command_finite",
    "depth_safe",
    "interaction_safe",
    "visibility_safe",
    "safety_ok",
    "goal_centroid_u_px",
    "goal_centroid_v_px",
    "goal_inverse_sqrt_area",
    "goal_principal_angle_deg",
    "selected_goal_tcp_height_m",
)


def json_compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=True)


def parse_intrinsics(metadata: dict[str, Any]) -> dict[str, float]:
    raw = metadata["camera_intrinsics"]
    intrinsics = {
        name: float(raw[name]) for name in ("fx", "fy", "cx", "cy")
    }
    intrinsics["width"] = int(raw.get("width", metadata["image_resolution"][0]))
    intrinsics["height"] = int(raw.get("height", metadata["image_resolution"][1]))
    if not all(math.isfinite(intrinsics[name]) for name in ("fx", "fy", "cx", "cy")):
        raise ValueError("Non-finite camera intrinsics")
    return intrinsics


def load_mask(sample_dir: Path) -> np.ndarray:
    candidates = (
        sample_dir / "current_extractor_outputs/top_surface_mask.png",
        sample_dir / "current_mask.png",
    )
    for path in candidates:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            return (mask > 0).astype(np.uint8) * 255
    raise FileNotFoundError(f"No stored top-surface mask in {sample_dir}")


def bbox_margin(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0:
        return math.nan
    height, width = mask.shape
    return float(
        min(
            int(np.min(xs)),
            width - 1 - int(np.max(xs)),
            int(np.min(ys)),
            height - 1 - int(np.max(ys)),
        )
    )


def fit_inverse_depth_plane(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: dict[str, float],
) -> dict[str, Any]:
    depth = np.squeeze(np.asarray(depth, dtype=float))
    if depth.shape != mask.shape:
        raise ValueError(f"Depth/mask shape mismatch: {depth.shape} vs {mask.shape}")
    valid = (mask > 0) & np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    count = int(np.count_nonzero(valid))
    mask_count = int(np.count_nonzero(mask))
    if count < 20:
        raise RuntimeError(f"Too few valid masked depth pixels: {count}")
    v, u = np.nonzero(valid)
    z = depth[valid]
    x = (u.astype(float) - intrinsics["cx"]) / intrinsics["fx"]
    y = (v.astype(float) - intrinsics["cy"]) / intrinsics["fy"]
    design = np.column_stack([x, y, np.ones_like(x)])
    inverse_depth = 1.0 / z

    coefficients, *_ = np.linalg.lstsq(design, inverse_depth, rcond=None)
    residual = inverse_depth - design @ coefficients
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    robust_sigma = 1.4826 * mad
    threshold = max(3.0 * robust_sigma, 1e-4)
    inliers = np.abs(residual - median) <= threshold
    if int(np.count_nonzero(inliers)) >= 20:
        coefficients, *_ = np.linalg.lstsq(
            design[inliers], inverse_depth[inliers], rcond=None
        )
    else:
        inliers = np.ones_like(residual, dtype=bool)
    final_residual = inverse_depth - design @ coefficients
    A, B, C = (float(value) for value in coefficients)
    return {
        "median_depth_m": float(np.median(z)),
        "valid_pixel_count": count,
        "valid_fraction": float(count / max(mask_count, 1)),
        "inverse_depth_plane": (A, B, C),
        "plane_residual_rmse_inverse_m": float(
            np.sqrt(np.mean(final_residual[inliers] ** 2))
        ),
        "plane_inlier_fraction": float(np.mean(inliers)),
    }


def goal_features_from_metadata(
    metadata: dict[str, Any],
    intrinsics: dict[str, float],
    orientation_payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    length_m, width_m, _height_m = (
        float(value) for value in metadata["object_dimensions_m"]
    )
    mount = np.asarray(
        metadata.get(
            "tcp_T_camera_optical",
            orientation_payload["fixed_tcp_T_camera_optical"],
        ),
        dtype=float,
    )
    baseline_orientation = np.asarray(
        orientation_payload["final_top_T_tcp"], dtype=float
    )[:3, :3]
    orientation, orientation_diagnostics = (
        grasp_coupled_top_T_tcp_orientation(
            width_m=width_m,
            length_m=length_m,
            square_baseline_top_T_tcp_orientation=baseline_orientation,
            tcp_T_camera_optical=mount,
        )
    )
    goal = solve_visual_goal(
        width_m=width_m,
        length_m=length_m,
        top_T_tcp_orientation=orientation,
        tcp_T_camera_optical=mount,
        intrinsics=intrinsics,
        image_width=intrinsics["width"],
        image_height=intrinsics["height"],
        min_tcp_height_m=0.250,
        max_tcp_height_m=0.600,
        required_margin_px=GOAL_MARGIN_PX,
        minimum_corner_depth_m=0.18,
        maximum_bbox_area_ratio=0.80,
        height_step_m=0.005,
        binary_refinement=True,
        refinement_tolerance_m=0.0001,
    )
    if not bool(goal.get("success")):
        raise RuntimeError(
            f"Geometry-adaptive goal failed: {goal.get('failure_reason')}"
        )
    corners = np.asarray(goal["desired_ordered_corners_uv"], dtype=float).reshape(4, 2)
    mask = np.zeros(
        (intrinsics["height"], intrinsics["width"]), dtype=np.uint8
    )
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 255)
    features = compute_moment_visual_features(mask, intrinsics)
    if not features["mask_valid"]:
        raise RuntimeError("Generated goal mask is invalid")
    return features, {**goal, **orientation_diagnostics}, mask


def active_feature_vectors(
    current: dict[str, Any],
    desired: dict[str, Any],
    orientation_weight: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    orientation_error_deg = wrap_orientation_error_deg(
        current["principal_angle_deg"],
        desired["principal_angle_deg"],
        "c2",
    )
    current_vector = np.array(
        [
            *current["centroid_normalized"],
            current["inverse_sqrt_area"],
            orientation_weight * math.radians(orientation_error_deg),
        ],
        dtype=float,
    )
    desired_vector = np.array(
        [
            *desired["centroid_normalized"],
            desired["inverse_sqrt_area"],
            0.0,
        ],
        dtype=float,
    )
    return current_vector, desired_vector, float(orientation_error_deg)


def reconstruct_observed_contour_3d(
    mask: np.ndarray,
    intrinsics: dict[str, float],
    inverse_depth_plane: tuple[float, float, float],
) -> np.ndarray:
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise RuntimeError("No contour in observed mask")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if contour.shape[0] > 256:
        indices = np.linspace(
            0, contour.shape[0] - 1, 256, dtype=int
        )
        contour = contour[indices]
    x = (contour[:, 0].astype(float) - intrinsics["cx"]) / intrinsics["fx"]
    y = (contour[:, 1].astype(float) - intrinsics["cy"]) / intrinsics["fy"]
    A, B, C = inverse_depth_plane
    inverse_depth = A * x + B * y + C
    if np.any(inverse_depth <= 0.0) or not np.all(np.isfinite(inverse_depth)):
        raise RuntimeError("Fitted plane gives invalid contour depth")
    z = 1.0 / inverse_depth
    return np.column_stack([x * z, y * z, z])


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return math.nan
    return float(np.dot(left, right) / denominator)


def validate_sample(
    sample_number: int,
    orientation_payload: dict[str, Any],
) -> dict[str, Any]:
    sample_id = f"sample_{sample_number:04d}"
    sample_dir = DATASET_ROOT / sample_id
    row = {field: "" for field in CSV_FIELDS}
    row.update({"sample_id": sample_id, "valid": False})
    try:
        metadata = json.loads((sample_dir / "metadata.json").read_text())
        intrinsics = parse_intrinsics(metadata)
        mask = load_mask(sample_dir)
        depth = np.load(sample_dir / "current_depth.npy")
        current = compute_moment_visual_features(mask, intrinsics)
        if not current["mask_valid"]:
            raise RuntimeError(
                f"Invalid current mask: {current['mask_validity']}"
            )
        desired, goal, _goal_mask = goal_features_from_metadata(
            metadata, intrinsics, orientation_payload
        )
        depth_fit = fit_inverse_depth_plane(depth, mask, intrinsics)
        analytical = build_analytical_moment_interaction_matrix(
            current,
            inverse_depth_plane=depth_fit["inverse_depth_plane"],
            symmetry="c2",
            orientation_mode="anisotropy",
            orientation_anisotropy_threshold=ORIENTATION_ANISOTROPY_THRESHOLD,
        )
        L_analytical = np.asarray(
            analytical["interaction_matrix"], dtype=float
        )
        orientation_weight = float(analytical["orientation_reliability"])
        current_vector, desired_vector, orientation_error_deg = (
            active_feature_vectors(current, desired, orientation_weight)
        )
        orientation_active = bool(analytical["active_feature_mask"][3])
        command = compute_moment_ibvs_command(
            current_vector,
            desired_vector,
            L_analytical,
            symmetry="c2",
            orientation_enabled=orientation_active,
            orientation_reliability=1.0,
            gain=MOMENT_GAIN,
            damping=MOMENT_DAMPING,
        )
        analytical_velocity = np.asarray(
            command["camera_velocity_vx_vy_vz_wz"], dtype=float
        )
        feature_error = np.asarray(command["feature_error"], dtype=float)
        energy_derivative = float(
            feature_error @ (L_analytical @ analytical_velocity)
        )

        numerical_available = False
        numerical_failure = ""
        numerical_velocity = np.full(4, math.nan)
        numerical_rank = math.nan
        numerical_condition = math.nan
        numerical_singular_values: list[float] = []
        velocity_cosine = math.nan
        try:
            contour_points = reconstruct_observed_contour_3d(
                mask,
                intrinsics,
                depth_fit["inverse_depth_plane"],
            )
            numerical = estimate_numerical_moment_interaction_matrix(
                contour_points,
                T_world_camera=np.eye(4),
                intrinsics=intrinsics,
                image_width=intrinsics["width"],
                image_height=intrinsics["height"],
                orientation_reference_deg=desired["principal_angle_deg"],
                symmetry="c2",
                orientation_mode="anisotropy",
                orientation_anisotropy_threshold=(
                    ORIENTATION_ANISOTROPY_THRESHOLD
                ),
                translation_step_m=NUMERICAL_TRANSLATION_STEP_M,
                rotation_step_rad=NUMERICAL_ROTATION_STEP_RAD,
                consistency_scales=(1.0,),
                raster_scale=1,
            )
            L_numerical = np.asarray(
                numerical["interaction_matrix"], dtype=float
            )
            numerical_command = compute_moment_ibvs_command(
                current_vector,
                desired_vector,
                L_numerical,
                symmetry="c2",
                orientation_enabled=orientation_active,
                orientation_reliability=1.0,
                gain=MOMENT_GAIN,
                damping=MOMENT_DAMPING,
            )
            numerical_velocity = np.asarray(
                numerical_command["camera_velocity_vx_vy_vz_wz"], dtype=float
            )
            active_mask = np.asarray(
                analytical["active_feature_mask"], dtype=bool
            )
            singular = np.linalg.svd(
                L_numerical[active_mask], compute_uv=False
            )
            numerical_rank = int(np.sum(singular > 1e-9))
            numerical_condition = (
                float(singular[0] / singular[-1])
                if singular[-1] > 1e-9
                else math.inf
            )
            numerical_singular_values = singular.tolist()
            velocity_cosine = cosine_similarity(
                analytical_velocity, numerical_velocity
            )
            numerical_available = True
        except Exception as exc:
            numerical_failure = f"{type(exc).__name__}: {exc}"

        centroid_delta_px = np.asarray(current["centroid_px"]) - np.asarray(
            desired["centroid_px"]
        )
        centroid_delta_norm = np.asarray(
            current["centroid_normalized"]
        ) - np.asarray(desired["centroid_normalized"])
        margin = bbox_margin(mask)
        command_finite = bool(np.all(np.isfinite(analytical_velocity)))
        depth_safe = bool(
            math.isfinite(depth_fit["median_depth_m"])
            and depth_fit["median_depth_m"] > 0.05
            and depth_fit["valid_fraction"] >= 0.90
        )
        interaction_safe = bool(
            analytical["rank"] == int(np.sum(analytical["active_feature_mask"]))
            and math.isfinite(float(analytical["condition_number"]))
            and float(analytical["condition_number"]) < 100.0
        )
        visibility_safe = bool(margin >= 0.0)
        local_reduction = bool(
            math.isfinite(energy_derivative) and energy_derivative < 0.0
        )
        safety_ok = bool(
            command_finite
            and depth_safe
            and interaction_safe
            and visibility_safe
            and local_reduction
        )
        row.update(
            {
                "valid": True,
                "failure_reason": "",
                "mask_valid": True,
                "mask_touches_image_border": current["mask_validity"][
                    "touches_image_border"
                ],
                "bbox_margin_px": margin,
                "centroid_error_u_px": float(centroid_delta_px[0]),
                "centroid_error_v_px": float(centroid_delta_px[1]),
                "centroid_error_norm_px": float(
                    np.linalg.norm(centroid_delta_px)
                ),
                "centroid_error_x_normalized": float(
                    centroid_delta_norm[0]
                ),
                "centroid_error_y_normalized": float(
                    centroid_delta_norm[1]
                ),
                "inverse_sqrt_area_error": float(
                    current["inverse_sqrt_area"]
                    - desired["inverse_sqrt_area"]
                ),
                "wrapped_orientation_error_deg": orientation_error_deg,
                "weighted_orientation_error_rad": float(current_vector[3]),
                "anisotropy": current["anisotropy"],
                "orientation_weight": orientation_weight,
                "depth_estimate_m": depth_fit["median_depth_m"],
                "depth_valid_pixel_count": depth_fit["valid_pixel_count"],
                "depth_valid_fraction": depth_fit["valid_fraction"],
                "inverse_depth_plane_A": depth_fit["inverse_depth_plane"][0],
                "inverse_depth_plane_B": depth_fit["inverse_depth_plane"][1],
                "inverse_depth_plane_C": depth_fit["inverse_depth_plane"][2],
                "plane_residual_rmse_inverse_m": depth_fit[
                    "plane_residual_rmse_inverse_m"
                ],
                "plane_inlier_fraction": depth_fit["plane_inlier_fraction"],
                "depth_model_used": "fitted_inverse_depth_plane",
                "active_feature_count": int(
                    np.sum(analytical["active_feature_mask"])
                ),
                "rank": analytical["rank"],
                "condition": analytical["condition_number"],
                "singular_values": json_compact(
                    analytical["singular_values"]
                ),
                "analytical_velocity": json_compact(
                    analytical_velocity.tolist()
                ),
                "analytical_vx": analytical_velocity[0],
                "analytical_vy": analytical_velocity[1],
                "analytical_vz": analytical_velocity[2],
                "analytical_wz": analytical_velocity[3],
                "numerical_reference_available": numerical_available,
                "numerical_reference_failure": numerical_failure,
                "numerical_rank": numerical_rank,
                "numerical_condition": numerical_condition,
                "numerical_singular_values": json_compact(
                    numerical_singular_values
                ),
                "numerical_velocity": json_compact(
                    numerical_velocity.tolist()
                ),
                "numerical_vx": numerical_velocity[0],
                "numerical_vy": numerical_velocity[1],
                "numerical_vz": numerical_velocity[2],
                "numerical_wz": numerical_velocity[3],
                "velocity_cosine_similarity": velocity_cosine,
                "predicted_feature_energy_derivative": energy_derivative,
                "locally_error_reducing": local_reduction,
                "command_finite": command_finite,
                "depth_safe": depth_safe,
                "interaction_safe": interaction_safe,
                "visibility_safe": visibility_safe,
                "safety_ok": safety_ok,
                "goal_centroid_u_px": desired["centroid_px"][0],
                "goal_centroid_v_px": desired["centroid_px"][1],
                "goal_inverse_sqrt_area": desired["inverse_sqrt_area"],
                "goal_principal_angle_deg": desired["principal_angle_deg"],
                "selected_goal_tcp_height_m": goal[
                    "selected_tcp_height_m"
                ],
            }
        )
    except Exception as exc:
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
    return row


def main() -> int:
    orientation_payload = json.loads(ORIENTATION_JSON.read_text())
    rows = [
        validate_sample(sample_number, orientation_payload)
        for sample_number in SAMPLE_NUMBERS
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(
        "sample_id valid safety rank condition center_px orientation_deg "
        "velocity_cosine energy_derivative"
    )
    for row in rows:
        if not row["valid"]:
            print(
                f"{row['sample_id']} False False - - - - - - "
                f"{row['failure_reason']}"
            )
            continue
        print(
            f"{row['sample_id']} {row['valid']} {row['safety_ok']} "
            f"{row['rank']} {float(row['condition']):.3f} "
            f"{float(row['centroid_error_norm_px']):.3f} "
            f"{float(row['wrapped_orientation_error_deg']):.3f} "
            f"{float(row['velocity_cosine_similarity']):.6f} "
            f"{float(row['predicted_feature_energy_derivative']):.9f}"
        )
    print(f"valid_count={sum(bool(row['valid']) for row in rows)}")
    print(f"safety_ok_count={sum(bool(row.get('safety_ok')) for row in rows)}")
    print(
        "local_error_reducing_count="
        f"{sum(bool(row.get('locally_error_reducing')) for row in rows)}"
    )
    print(
        "numerical_reference_count="
        f"{sum(bool(row.get('numerical_reference_available')) for row in rows)}"
    )
    print(f"summary_csv={SUMMARY_CSV}")
    return 0 if all(bool(row["valid"]) for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
