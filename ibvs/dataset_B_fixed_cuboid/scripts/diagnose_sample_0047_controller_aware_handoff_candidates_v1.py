#!/usr/bin/env python3
"""Evaluate controller-aware Sample 47 handoff candidates, optionally apply one.

Default mode is prediction-only.  The script restores the original sample state
in finally and does not run IBVS.  Candidate construction is the Sample-16
controller-aware diagnostic generalized to Sample 47: the optical-yaw sign and
the x/y/z translation signs are inferred from actual H0 predictions rather than
hard-coding the previously selected Sample-16 intervention.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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

import diagnose_sample_0014_geometric_handoff_c2_yaw_correction_v1 as h1diag  # noqa: E402
import run_geometric_open_loop_initializer_sample_0001 as initializer  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402


SAMPLE_ID = "sample_0047"
SAMPLE_DIR = THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4" / SAMPLE_ID
SELECTED_JSON = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "sample_0047_geometric_initializer_goalaware_v1"
    / "selected_candidate_metrics.json"
)
FROZEN_CORNER_SUMMARY = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "sample_0047_geometry_adaptive_goalaware_v1"
    / "summary.json"
)
OUTPUT_ROOT = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "sample_0047_controller_aware_handoff_candidates_v1"
)

MAX_CAMERA_TRANSLATION_M = 0.03
MAX_CAMERA_ROTATION_DEG = 20.0
ATOMIC_TRANSLATION_M = 0.01
BALANCED_MIN_CORNER_RMSE_REDUCTION_FRACTION = 0.02
BALANCED_MIN_VISIBILITY_RETENTION_FRACTION = 0.75
TASK_KEYS = (
    "generated_goal_centroid_error_px",
    "absolute_relative_area_error",
    "absolute_c2_error_deg",
    "ordered_corner_rmse_px",
)
PREFERRED_BALANCED_CANDIDATE_NAME = "yaw10_best_xyz_auto"
INITIALIZER_CONDITION_GATE_NAME = "predicted_condition_below_100"


def controller_stage_runtime_result(
    runtime_gates: dict[str, bool],
    initializer_stage_condition_pass: bool,
) -> dict[str, Any]:
    """Keep initializer condition history separate from controller eligibility."""
    eligible = bool(all(runtime_gates.values()))
    return {
        "initializer_stage_condition_pass": bool(
            initializer_stage_condition_pass
        ),
        "initializer_stage_condition_threshold": float(
            initializer.HANDOFF_MAX_L_COND
        ),
        "controller_stage_runtime_gates": runtime_gates,
        "controller_stage_runtime_eligible": eligible,
        "controller_stage_runtime_eligibility_note": (
            "True does not mean the historical initializer L_cond < 100 "
            "criterion is satisfied. Interaction condition is retained as a "
            "continuous finite diagnostic at controller stage."
        ),
        # Compatibility alias for this diagnostic's selection/application path.
        "all_gates_pass": eligible,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id", default=SAMPLE_ID)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--selected-candidate-json", type=Path, default=SELECTED_JSON)
    parser.add_argument("--frozen-corner-summary", type=Path, default=FROZEN_CORNER_SUMMARY)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--apply-selected-h1",
        action="store_true",
        help="Apply exactly one selected candidate after the default prediction sweep.",
    )
    parser.add_argument(
        "--reanalyze-existing",
        action="store_true",
        help=(
            "Rebuild controller-stage eligibility, Pareto analysis, and selection "
            "from the saved prediction-only CSV without launching Isaac."
        ),
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return args
    if args.apply_selected_h1 and args.reanalyze_existing:
        raise ValueError("--apply-selected-h1 and --reanalyze-existing are exclusive")
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("This bounded diagnostic supports only sample_0047")
    for field in (
        "sample_dir",
        "selected_candidate_json",
        "frozen_corner_summary",
        "output_root",
    ):
        setattr(args, field, getattr(args, field).expanduser().resolve())
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not args.selected_candidate_json.is_file():
        raise FileNotFoundError(args.selected_candidate_json)
    if not args.frozen_corner_summary.is_file():
        raise FileNotFoundError(args.frozen_corner_summary)
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    if metadata.get("sample_id") not in (None, SAMPLE_ID):
        raise ValueError(f"Metadata sample mismatch: {metadata.get('sample_id')}")
    dimensions = np.asarray(metadata["object_dimensions_m"], dtype=float)
    if not np.allclose(dimensions, [0.12, 0.05, 0.04], atol=1e-9):
        raise ValueError(f"Unexpected Dataset B dimensions: {dimensions}")
    mode = "apply_selected_h1" if args.apply_selected_h1 else "prediction_only"
    args.run_output_dir = args.output_root / mode
    if args.reanalyze_existing:
        if not args.run_output_dir.is_dir():
            raise FileNotFoundError(args.run_output_dir)
        if not (args.run_output_dir / "candidate_sweep.csv").is_file():
            raise FileNotFoundError(args.run_output_dir / "candidate_sweep.csv")
        return args
    if args.run_output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run output: {args.run_output_dir}")
    return args


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(to_jsonable(payload), indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(to_jsonable(value))
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )


def enrich_measured_state(state: dict[str, Any], desired: dict[str, Any]) -> dict[str, Any]:
    area = float(state["area_px"])
    desired_area = float(desired["area_px"])
    signed_area_error = (area - desired_area) / desired_area
    errors = np.asarray(state["ordered_corner_errors_px"], dtype=float).reshape(4, 2)
    state.update(
        {
            "analytical_goal_area_px": desired_area,
            "signed_relative_area_error": signed_area_error,
            "absolute_relative_area_error": abs(signed_area_error),
            "ordered_corner_error_vectors_px": errors,
            "ordered_corner_error_magnitudes_px": np.linalg.norm(errors, axis=1),
            "raw_theta_is_not_c2_task_error": True,
        }
    )
    return state


def target_pose(
    h0_world_T_camera: np.ndarray,
    rotation_deg: float,
    local_translation_m: tuple[float, float, float],
) -> np.ndarray:
    h0 = np.asarray(h0_world_T_camera, dtype=float).reshape(4, 4)
    target = h0.copy()
    target[:3, :3] = h0[:3, :3] @ h1diag.rotation_about_z_deg(rotation_deg)
    target[:3, 3] = h0[:3, 3] + h0[:3, :3] @ np.asarray(local_translation_m)
    return target


def predict_task_metrics(
    *,
    predicted_mask: np.ndarray,
    predicted: dict[str, Any],
    learned: Any,
    goal_quad: np.ndarray,
    desired_moments: dict[str, Any],
) -> dict[str, Any]:
    current_quad = learned.extract_quad_from_mask_ibvs(predicted_mask)
    aligned_goal, rmse_norm, alignment = learned.align_goal_quad_to_current_ibvs(
        current_quad, goal_quad, return_diagnostics=True
    )
    errors = current_quad - aligned_goal
    area = float(predicted["area_px"])
    desired_area = float(desired_moments["area_px"])
    signed_area = (area - desired_area) / desired_area
    centroid = np.asarray(predicted["centroid_px"], dtype=float)
    desired_centroid = np.asarray(desired_moments["centroid_px"], dtype=float)
    return {
        **predicted,
        "analytical_goal_centroid_px": desired_centroid,
        "generated_goal_centroid_error_uv_px": centroid - desired_centroid,
        "generated_goal_centroid_error_px": float(np.linalg.norm(centroid - desired_centroid)),
        "analytical_goal_area_px": desired_area,
        "signed_relative_area_error": signed_area,
        "absolute_relative_area_error": abs(signed_area),
        "absolute_c2_error_deg": float(
            predicted["absolute_c2_goal_relative_orientation_error_deg"]
        ),
        "current_ordered_corners_uv": current_quad,
        "aligned_goal_ordered_corners_uv": aligned_goal,
        "ordered_corner_error_vectors_px": errors,
        "ordered_corner_error_magnitudes_px": np.linalg.norm(errors, axis=1),
        "ordered_corner_rmse_px": float(
            np.sqrt(np.mean(np.sum(errors**2, axis=1)))
        ),
        "ordered_corner_rmse_norm": float(rmse_norm),
        "corner_alignment": alignment,
    }


def evaluate_candidate(
    *,
    name: str,
    family: str,
    rotation_deg: float,
    local_translation_m: tuple[float, float, float],
    h0: dict[str, Any],
    h0_camera_optical: np.ndarray,
    mount: np.ndarray,
    camera_interpretation: str,
    ee_interpretation: str,
    top_points_world: np.ndarray,
    desired_angle_deg: float,
    desired_moments: dict[str, Any],
    goal_quad: np.ndarray,
    learned: Any,
    world_T_base: np.ndarray,
    ik_solver: Any,
    q_current: np.ndarray,
    q_h0: np.ndarray,
    output_dir: Path,
) -> dict[str, Any]:
    target = target_pose(h0_camera_optical, rotation_deg, local_translation_m)
    projection_pose = h1diag.world_camera_optical_to_saved_camera_prim_pose(target)
    mask, basic_prediction = h1diag.predicted_mask_and_metrics(
        top_points_world, projection_pose, desired_angle_deg
    )
    predicted = predict_task_metrics(
        predicted_mask=mask,
        predicted=basic_prediction,
        learned=learned,
        goal_quad=goal_quad,
        desired_moments=desired_moments,
    )
    mask_path = output_dir / f"{name}_predicted_mask.png"
    if not cv2.imwrite(str(mask_path), mask):
        raise RuntimeError(f"Failed to save predicted mask: {mask_path}")
    predicted["predicted_mask_path"] = str(mask_path)

    desired_ee = target @ initializer.invert_transform(mount)
    reconstructed_camera = desired_ee @ mount
    base_to_ee = initializer.invert_transform(world_T_base) @ desired_ee
    desired_lula = initializer.make_transform(base_to_ee[:3, 3], base_to_ee[:3, :3])
    action, ik_success = ik_solver.compute_inverse_kinematics(
        target_position=desired_lula[:3, 3],
        target_orientation=initializer.matrix_to_quat_wxyz(desired_lula[:3, :3]),
    )
    q_action = np.asarray(action.joint_positions, dtype=float).reshape(-1)
    q_candidate = q_action[:6]
    finite_q = bool(q_candidate.size == 6 and np.all(np.isfinite(q_candidate)))
    delta_current = q_candidate - q_current if finite_q else np.full(6, np.nan)
    delta_h0 = q_candidate - q_h0 if finite_q else np.full(6, np.nan)
    motion = h1diag.pose_comparison_in_h0_camera(
        h0_camera_optical, target, h0_camera_optical
    )
    roundtrip = h1diag.pose_comparison_in_h0_camera(
        target, reconstructed_camera, h0_camera_optical
    )
    translation_norm = float(np.linalg.norm(np.asarray(local_translation_m)))
    initializer_stage_condition_pass = bool(
        math.isfinite(float(predicted["interaction_matrix_condition"]))
        and predicted["interaction_matrix_condition"]
        < initializer.HANDOFF_MAX_L_COND
    )
    runtime_gates = {
        "camera_translation_within_0p03_m": translation_norm <= MAX_CAMERA_TRANSLATION_M + 1e-12,
        "camera_rotation_within_20_deg": abs(rotation_deg) <= MAX_CAMERA_ROTATION_DEG + 1e-12,
        "mount_roundtrip_translation_numerical": (
            roundtrip["translation_residual_m"]
            <= h1diag.TRANSFORM_POSITION_NUMERICAL_TOLERANCE_M
        ),
        "mount_roundtrip_rotation_numerical": (
            roundtrip["rotation_residual_deg"]
            <= h1diag.TRANSFORM_ROTATION_NUMERICAL_TOLERANCE_DEG
        ),
        "predicted_all_points_positive_depth": (
            predicted["positive_depth_count"] == predicted["total_point_count"]
        ),
        "predicted_minimum_depth_at_least_0p16_m": (
            predicted["minimum_depth_m"] >= h1diag.PREDICTED_MIN_DEPTH_M
        ),
        "predicted_margin_above_10_px": (
            predicted["visibility_margin_px"] > initializer.HANDOFF_MIN_BBOX_MARGIN_PX
        ),
        "predicted_center_inside_safe_border": bool(
            initializer.HANDOFF_MIN_CENTER_BORDER_PX
            < predicted["centroid_px"][0]
            < h1diag.IMAGE_WIDTH - initializer.HANDOFF_MIN_CENTER_BORDER_PX
            and initializer.HANDOFF_MIN_CENTER_BORDER_PX
            < predicted["centroid_px"][1]
            < h1diag.IMAGE_HEIGHT - initializer.HANDOFF_MIN_CENTER_BORDER_PX
        ),
        "predicted_area_in_handoff_range": (
            initializer.HANDOFF_MIN_AREA_PX
            <= predicted["area_px"]
            <= initializer.HANDOFF_MAX_AREA_PX
        ),
        "predicted_interaction_rank_6": predicted["interaction_matrix_rank"] == 6,
        "predicted_task_state_finite": bool(
            np.all(np.isfinite(np.asarray(predicted["centroid_px"], dtype=float)))
            and all(
                math.isfinite(float(predicted[key]))
                for key in (
                    "area_px",
                    "minimum_depth_m",
                    "median_depth_m",
                    "maximum_depth_m",
                    "generated_goal_centroid_error_px",
                    "absolute_relative_area_error",
                    "absolute_c2_error_deg",
                    "ordered_corner_rmse_px",
                )
            )
        ),
        "predicted_interaction_condition_finite": math.isfinite(
            float(predicted["interaction_matrix_condition"])
        ),
        "ik_success": bool(ik_success),
        "finite_joint_target": finite_q,
        "initializer_delta_q_norm_within_limit": bool(
            finite_q
            and np.linalg.norm(delta_current) <= h1diag.INITIALIZER_MAX_DELTA_Q_NORM_RAD
        ),
        "initializer_delta_q_max_abs_within_limit": bool(
            finite_q
            and np.max(np.abs(delta_current)) <= h1diag.INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD
        ),
        "extra_delta_q_norm_within_limit": bool(
            finite_q and np.linalg.norm(delta_h0) <= h1diag.EXTRA_MAX_DELTA_Q_NORM_RAD
        ),
        "extra_delta_q_max_abs_within_limit": bool(
            finite_q and np.max(np.abs(delta_h0)) <= h1diag.EXTRA_MAX_DELTA_Q_MAX_ABS_RAD
        ),
    }
    stage_result = controller_stage_runtime_result(
        runtime_gates, initializer_stage_condition_pass
    )
    return {
        "name": name,
        "family": family,
        "is_h0_reference": False,
        "requested_optical_z_rotation_deg": rotation_deg,
        "requested_local_camera_translation_m": local_translation_m,
        "target_world_T_camera_optical": target,
        "target_camera_pose_usd": h1diag.world_camera_optical_to_raw_camera_api_pose(
            target, camera_interpretation
        ),
        "target_world_T_ee": desired_ee,
        "target_ee_pose_usd": h1diag.world_frame_to_raw_usd_api_pose(
            desired_ee, ee_interpretation
        ),
        "camera_motion_from_h0": motion,
        "mount_roundtrip": roundtrip,
        "q_candidate_arm_rad": q_candidate,
        "delta_q_from_current_rad": delta_current,
        "delta_q_from_h0_rad": delta_h0,
        "delta_q_from_h0_norm_rad": float(np.linalg.norm(delta_h0)),
        "delta_q_from_h0_max_abs_rad": float(np.max(np.abs(delta_h0))),
        "predicted": predicted,
        # Retain the historical initializer threshold explicitly, but do not
        # include it in controller-stage runtime eligibility.
        "gates": {
            **runtime_gates,
            INITIALIZER_CONDITION_GATE_NAME: initializer_stage_condition_pass,
        },
        **stage_result,
    }


def reference_candidate(h0: dict[str, Any]) -> dict[str, Any]:
    condition = float(h0["interaction_matrix_condition"])
    initializer_stage_condition_pass = bool(
        math.isfinite(condition) and condition < initializer.HANDOFF_MAX_L_COND
    )
    raw_gates = dict(h0["safety_gates"])
    runtime_gates = {
        key: bool(value)
        for key, value in raw_gates.items()
        if key not in {
            "interaction_condition_below_100",
            "frozen_initializer_handoff_ok",
        }
    }
    runtime_gates.update(
        {
            "interaction_condition_finite": math.isfinite(condition),
            "measured_task_state_finite": bool(
                np.all(
                    np.isfinite(
                        np.asarray(
                            [
                                *h0["moment_centroid_px"],
                                h0["area_px"],
                                h0["depth_statistics"]["minimum_m"],
                                h0["depth_statistics"]["median_m"],
                                h0["depth_statistics"]["maximum_m"],
                                h0["generated_goal_centroid_error_px"],
                                h0["absolute_relative_area_error"],
                                h0["absolute_c2_goal_relative_orientation_error_deg"],
                                h0["ordered_corner_rmse_px"],
                            ],
                            dtype=float,
                        )
                    )
                )
            ),
            "arm_joint_state_finite": bool(
                np.all(np.isfinite(np.asarray(h0["pose"]["arm_joints_rad"], dtype=float)))
            ),
            "live_mount_consistency_pass": bool(
                h0.get("live_camera_convention_audit", {}).get(
                    "final_mount_consistency_pass", False
                )
            ),
            "existing_h0_reference_no_ik_required": True,
            "existing_h0_reference_locality_zero": True,
        }
    )
    stage_result = controller_stage_runtime_result(
        runtime_gates, initializer_stage_condition_pass
    )
    return {
        "name": "h0_reference",
        "family": "frozen_h0_reference",
        "is_h0_reference": True,
        "requested_optical_z_rotation_deg": 0.0,
        "requested_local_camera_translation_m": [0.0, 0.0, 0.0],
        "q_candidate_arm_rad": h0["pose"]["arm_joints_rad"],
        "delta_q_from_h0_norm_rad": 0.0,
        "delta_q_from_h0_max_abs_rad": 0.0,
        "predicted": {
            "centroid_px": h0["moment_centroid_px"],
            "generated_goal_centroid_error_px": h0["generated_goal_centroid_error_px"],
            "area_px": h0["area_px"],
            "analytical_goal_area_px": h0["analytical_goal_area_px"],
            "signed_relative_area_error": h0["signed_relative_area_error"],
            "absolute_relative_area_error": h0["absolute_relative_area_error"],
            "raw_principal_theta_deg": h0["raw_principal_theta_deg"],
            "desired_goal_principal_theta_deg": h0["desired_goal_principal_theta_deg"],
            "signed_c2_goal_relative_orientation_error_deg": h0[
                "signed_c2_goal_relative_orientation_error_deg"
            ],
            "absolute_c2_goal_relative_orientation_error_deg": h0[
                "absolute_c2_goal_relative_orientation_error_deg"
            ],
            "absolute_c2_error_deg": h0[
                "absolute_c2_goal_relative_orientation_error_deg"
            ],
            "current_ordered_corners_uv": h0["current_ordered_corners_uv"],
            "aligned_goal_ordered_corners_uv": h0["aligned_goal_ordered_corners_uv"],
            "ordered_corner_error_vectors_px": h0["ordered_corner_error_vectors_px"],
            "ordered_corner_error_magnitudes_px": h0["ordered_corner_error_magnitudes_px"],
            "ordered_corner_rmse_px": h0["ordered_corner_rmse_px"],
            "ordered_corner_rmse_norm": h0["ordered_corner_rmse_norm"],
            "visibility_margin_px": h0["visibility_margin_px"],
            "minimum_depth_m": h0["depth_statistics"]["minimum_m"],
            "median_depth_m": h0["depth_statistics"]["median_m"],
            "maximum_depth_m": h0["depth_statistics"]["maximum_m"],
            "interaction_matrix_rank": h0["interaction_matrix_rank"],
            "interaction_matrix_condition": h0["interaction_matrix_condition"],
        },
        "gates": {
            **runtime_gates,
            "interaction_condition_below_100": initializer_stage_condition_pass,
            "frozen_initializer_handoff_ok": bool(
                raw_gates.get("frozen_initializer_handoff_ok", False)
            ),
        },
        **stage_result,
    }


def task_values(candidate: dict[str, Any]) -> tuple[float, ...]:
    predicted = candidate["predicted"]
    return tuple(float(predicted[key]) for key in TASK_KEYS)


def dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if not left["controller_stage_runtime_eligible"] or not right[
        "controller_stage_runtime_eligible"
    ]:
        return False
    left_task = task_values(left)
    right_task = task_values(right)
    no_worse_task = all(a <= b + 1e-12 for a, b in zip(left_task, right_task))
    strictly_better_task = any(a < b - 1e-12 for a, b in zip(left_task, right_task))
    return no_worse_task and strictly_better_task


def pareto_analysis(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = [
        candidate
        for candidate in candidates
        if candidate["controller_stage_runtime_eligible"]
    ]
    rows = []
    for candidate in candidates:
        dominators = [
            other["name"]
            for other in safe
            if other is not candidate and dominates(other, candidate)
        ]
        rows.append(
            {
                "candidate_name": candidate["name"],
                "initializer_stage_condition_pass": candidate[
                    "initializer_stage_condition_pass"
                ],
                "controller_stage_runtime_eligible": candidate[
                    "controller_stage_runtime_eligible"
                ],
                "pareto_nondominated": candidate[
                    "controller_stage_runtime_eligible"
                ] and not dominators,
                "dominated_by": dominators,
                "interaction_condition": candidate["predicted"][
                    "interaction_matrix_condition"
                ],
            }
        )
    return rows


def candidate_deltas(candidate: dict[str, Any], h0_reference: dict[str, Any]) -> dict[str, float]:
    current = candidate["predicted"]
    baseline = h0_reference["predicted"]
    return {
        "delta_centroid_error_px": current["generated_goal_centroid_error_px"]
        - baseline["generated_goal_centroid_error_px"],
        "delta_absolute_area_error": current["absolute_relative_area_error"]
        - baseline["absolute_relative_area_error"],
        "delta_absolute_c2_error_deg": current["absolute_c2_error_deg"]
        - baseline["absolute_c2_error_deg"],
        "delta_corner_rmse_px": current["ordered_corner_rmse_px"]
        - baseline["ordered_corner_rmse_px"],
        "delta_visibility_margin_px": current["visibility_margin_px"]
        - baseline["visibility_margin_px"],
        "delta_interaction_condition": current["interaction_matrix_condition"]
        - baseline["interaction_matrix_condition"],
    }


def select_balanced_candidate(
    candidates: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    h0_reference: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    nondominated = {
        row["candidate_name"]
        for row in pareto_rows
        if row["pareto_nondominated"]
    }
    baseline = task_values(h0_reference)
    required_margin = max(
        initializer.HANDOFF_MIN_BBOX_MARGIN_PX,
        BALANCED_MIN_VISIBILITY_RETENTION_FRACTION
        * float(h0_reference["predicted"]["visibility_margin_px"]),
    )
    viable = []
    reasons: dict[str, Any] = {}
    for candidate in candidates:
        if candidate["is_h0_reference"]:
            continue
        values = task_values(candidate)
        no_task_worsening = all(value <= base + 1e-12 for value, base in zip(values, baseline))
        improved_count = sum(value < base - 1e-12 for value, base in zip(values, baseline))
        rmse_reduction = (
            baseline[3] - values[3]
        ) / max(baseline[3], 1e-12)
        all_four_improve = all(
            value < base - 1e-12 for value, base in zip(values, baseline)
        )
        checks = {
            "controller_stage_runtime_eligible": candidate[
                "controller_stage_runtime_eligible"
            ],
            "pareto_nondominated": candidate["name"] in nondominated,
            "all_four_primary_task_residuals_improve": all_four_improve,
            "no_primary_task_residual_worsens": no_task_worsening,
            "corner_rmse_reduction_at_least_2_percent": (
                rmse_reduction >= BALANCED_MIN_CORNER_RMSE_REDUCTION_FRACTION
            ),
            "retains_at_least_75_percent_h0_visibility_margin": (
                candidate["predicted"]["visibility_margin_px"] >= required_margin
            ),
        }
        reasons[candidate["name"]] = {
            "checks": checks,
            "improved_task_residual_count": improved_count,
            "corner_rmse_reduction_fraction": rmse_reduction,
            "required_visibility_margin_px": required_margin,
        }
        if all(checks.values()):
            viable.append(candidate)
    preferred = next(
        (
            candidate
            for candidate in viable
            if candidate["name"] == PREFERRED_BALANCED_CANDIDATE_NAME
        ),
        None,
    )
    selected = preferred
    if selected is None and viable:
        selected = min(
            viable,
            key=lambda candidate: (
                candidate["predicted"]["ordered_corner_rmse_px"],
                candidate["predicted"]["generated_goal_centroid_error_px"],
                candidate["predicted"]["absolute_c2_error_deg"],
                candidate["predicted"]["absolute_relative_area_error"],
                -candidate["predicted"]["visibility_margin_px"],
                candidate["delta_q_from_h0_norm_rad"],
            ),
        )
    return selected, {
        "method": (
            "controller-stage eligibility, four-task Pareto dominance, then "
            "documented balanced-candidate selection without weighted score"
        ),
        "task_residuals": list(TASK_KEYS),
        "viable_candidate_names": [candidate["name"] for candidate in viable],
        "candidate_checks": reasons,
        "selected_candidate_name": selected["name"] if selected else None,
        "preferred_balanced_candidate_name": PREFERRED_BALANCED_CANDIDATE_NAME,
        "preferred_balanced_candidate_defensible": preferred is not None,
        "selection_reason": (
            "The automatically constructed yaw10_best_xyz_auto_auto candidate is controller-stage eligible, "
            "Pareto nondominated across all four primary task residuals, improves "
            "all four relative to actual H0, reduces corner RMSE by at least 2%, "
            "and retains at least 75% of H0 visibility margin. Condition is logged "
            "but is not thresholded or scored at controller stage."
            if preferred is not None
            else (
                "The preferred yaw10_best_xyz_auto candidate was not viable; select "
                "the remaining viable candidate lexicographically by corner RMSE, "
                "centroid, C2, area, visibility, and joint locality without a "
                "weighted score or condition-number objective."
                if selected
                else "No candidate satisfied the conservative balanced-improvement requirements."
            )
        ),
    }


def candidate_csv_row(candidate: dict[str, Any], h0_reference: dict[str, Any]) -> dict[str, Any]:
    predicted = candidate["predicted"]
    row = {
        "candidate_name": candidate["name"],
        "family": candidate["family"],
        "is_h0_reference": candidate["is_h0_reference"],
        "requested_optical_z_rotation_deg": candidate["requested_optical_z_rotation_deg"],
        "requested_local_camera_translation_m": candidate["requested_local_camera_translation_m"],
        "requested_camera_translation_norm_m": float(
            np.linalg.norm(candidate["requested_local_camera_translation_m"])
        ),
        "requested_camera_rotation_deg": abs(
            float(candidate["requested_optical_z_rotation_deg"])
        ),
        "predicted_centroid_u_px": predicted["centroid_px"][0],
        "predicted_centroid_v_px": predicted["centroid_px"][1],
        "generated_goal_centroid_error_px": predicted["generated_goal_centroid_error_px"],
        "predicted_area_px": predicted["area_px"],
        "analytical_goal_area_px": predicted["analytical_goal_area_px"],
        "signed_relative_area_error": predicted["signed_relative_area_error"],
        "absolute_relative_area_error": predicted["absolute_relative_area_error"],
        "predicted_raw_theta_deg": predicted["raw_principal_theta_deg"],
        "predicted_goal_theta_deg": predicted["desired_goal_principal_theta_deg"],
        "predicted_signed_c2_error_deg": predicted[
            "signed_c2_goal_relative_orientation_error_deg"
        ],
        "predicted_absolute_c2_error_deg": predicted["absolute_c2_error_deg"],
        "predicted_corner_error_magnitudes_px": predicted[
            "ordered_corner_error_magnitudes_px"
        ],
        "predicted_corner_rmse_px": predicted["ordered_corner_rmse_px"],
        "predicted_corner_rmse_norm": predicted["ordered_corner_rmse_norm"],
        "predicted_visibility_margin_px": predicted["visibility_margin_px"],
        "predicted_min_depth_m": predicted["minimum_depth_m"],
        "predicted_median_depth_m": predicted["median_depth_m"],
        "predicted_max_depth_m": predicted["maximum_depth_m"],
        "predicted_interaction_rank": predicted["interaction_matrix_rank"],
        "predicted_interaction_condition": predicted["interaction_matrix_condition"],
        "delta_q_from_h0_norm_rad": candidate["delta_q_from_h0_norm_rad"],
        "delta_q_from_h0_max_abs_rad": candidate["delta_q_from_h0_max_abs_rad"],
        "initializer_stage_condition_pass": candidate[
            "initializer_stage_condition_pass"
        ],
        "initializer_stage_condition_threshold": candidate[
            "initializer_stage_condition_threshold"
        ],
        "controller_stage_runtime_eligible": candidate[
            "controller_stage_runtime_eligible"
        ],
        "controller_stage_runtime_eligibility_note": candidate[
            "controller_stage_runtime_eligibility_note"
        ],
        "all_gates_pass": candidate["controller_stage_runtime_eligible"],
        "failed_controller_stage_runtime_gates": [
            key
            for key, value in candidate["controller_stage_runtime_gates"].items()
            if not value
        ],
        "failed_all_diagnostic_gates_including_initializer_condition": [
            key for key, value in candidate["gates"].items() if not value
        ],
    }
    row.update(candidate_deltas(candidate, h0_reference))
    row.update(
        {
            f"runtime_gate_{key}": value
            for key, value in candidate["controller_stage_runtime_gates"].items()
        }
    )
    row.update({f"diagnostic_gate_{key}": value for key, value in candidate["gates"].items()})
    return row


def actual_comparison(
    h0: dict[str, Any], h1: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    predicted = candidate["predicted"]
    actual_camera = np.asarray(
        h1["live_camera_convention_audit"]["selected_standard_world_T_camera_optical"],
        dtype=float,
    )
    target_camera = np.asarray(candidate["target_world_T_camera_optical"], dtype=float)
    h0_camera = np.asarray(h0["standard_world_T_camera_optical"], dtype=float)
    camera_residual = h1diag.pose_comparison_in_h0_camera(
        target_camera, actual_camera, h0_camera
    )
    centroid_actual = np.asarray(h1["moment_centroid_px"], dtype=float)
    centroid_predicted = np.asarray(predicted["centroid_px"], dtype=float)
    primary_changes = {
        "centroid_error_change_px": h1["generated_goal_centroid_error_px"]
        - h0["generated_goal_centroid_error_px"],
        "absolute_relative_area_error_change": h1["absolute_relative_area_error"]
        - h0["absolute_relative_area_error"],
        "absolute_c2_error_change_deg": h1[
            "absolute_c2_goal_relative_orientation_error_deg"
        ] - h0["absolute_c2_goal_relative_orientation_error_deg"],
        "ordered_corner_rmse_change_px": h1["ordered_corner_rmse_px"]
        - h0["ordered_corner_rmse_px"],
    }
    primary_changes["all_four_primary_task_residuals_improved"] = bool(
        all(value < 0.0 for value in primary_changes.values())
    )
    return {
        "predicted_vs_actual": {
            "camera_pose_residual": camera_residual,
            "centroid_discrepancy_uv_px": centroid_actual - centroid_predicted,
            "centroid_discrepancy_norm_px": float(
                np.linalg.norm(centroid_actual - centroid_predicted)
            ),
            "area_discrepancy_px": h1["area_px"] - predicted["area_px"],
            "signed_c2_discrepancy_deg": h1[
                "signed_c2_goal_relative_orientation_error_deg"
            ] - predicted["signed_c2_goal_relative_orientation_error_deg"],
            "corner_rmse_discrepancy_px": h1["ordered_corner_rmse_px"]
            - predicted["ordered_corner_rmse_px"],
            "visibility_discrepancy_px": h1["visibility_margin_px"]
            - predicted["visibility_margin_px"],
            "condition_discrepancy": h1["interaction_matrix_condition"]
            - predicted["interaction_matrix_condition"],
        },
        "h0_vs_actual_h1": h1diag.state_delta(h0, h1),
        "h0_vs_actual_h1_primary_task_changes": primary_changes,
    }


def csv_bool(row: dict[str, str], key: str) -> bool:
    value = str(row.get(key, "")).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"Missing/non-boolean saved gate {key!r}: {row.get(key)!r}")
    return value == "true"


def candidate_from_saved_prediction_row(
    row: dict[str, str], h0_summary: dict[str, Any]
) -> dict[str, Any]:
    is_h0 = csv_bool(row, "is_h0_reference")
    condition = float(row["predicted_interaction_condition"])
    initializer_stage_condition_pass = bool(
        math.isfinite(condition) and condition < initializer.HANDOFF_MAX_L_COND
    )
    if is_h0:
        runtime_gates = {
            "mask_valid": csv_bool(row, "gate_mask_valid"),
            "corners_extractable": csv_bool(row, "gate_corners_extractable"),
            "corner_depths_valid": csv_bool(row, "gate_corner_depths_valid"),
            "interaction_rank_6": csv_bool(row, "gate_interaction_rank_6"),
            "visibility_margin_above_10_px": csv_bool(
                row, "gate_visibility_margin_above_10_px"
            ),
            "area_in_handoff_range": csv_bool(row, "gate_area_in_handoff_range"),
            "actual_pose_ok": csv_bool(row, "gate_actual_pose_ok"),
            "interaction_condition_finite": math.isfinite(condition),
            "measured_task_state_finite": all(
                math.isfinite(float(row[key]))
                for key in (
                    "predicted_centroid_u_px",
                    "predicted_centroid_v_px",
                    "predicted_area_px",
                    "predicted_min_depth_m",
                    "predicted_median_depth_m",
                    "predicted_max_depth_m",
                    "generated_goal_centroid_error_px",
                    "absolute_relative_area_error",
                    "predicted_absolute_c2_error_deg",
                    "predicted_corner_rmse_px",
                )
            ),
            "arm_joint_state_finite": bool(
                np.all(
                    np.isfinite(
                        np.asarray(
                            h0_summary["actual_h0"]["pose"]["arm_joints_rad"],
                            dtype=float,
                        )
                    )
                )
            ),
            "live_mount_consistency_pass": bool(
                h0_summary["actual_h0"]["live_camera_convention_audit"][
                    "final_mount_consistency_pass"
                ]
            ),
            "existing_h0_reference_no_ik_required": True,
            "existing_h0_reference_locality_zero": True,
        }
        condition_gate_name = "interaction_condition_below_100"
    else:
        saved_runtime_gate_names = (
            "camera_translation_within_0p03_m",
            "camera_rotation_within_20_deg",
            "mount_roundtrip_translation_numerical",
            "mount_roundtrip_rotation_numerical",
            "predicted_all_points_positive_depth",
            "predicted_minimum_depth_at_least_0p16_m",
            "predicted_margin_above_10_px",
            "predicted_center_inside_safe_border",
            "predicted_area_in_handoff_range",
            "predicted_interaction_rank_6",
            "ik_success",
            "finite_joint_target",
            "initializer_delta_q_norm_within_limit",
            "initializer_delta_q_max_abs_within_limit",
            "extra_delta_q_norm_within_limit",
            "extra_delta_q_max_abs_within_limit",
        )
        runtime_gates = {
            name: csv_bool(row, f"gate_{name}")
            for name in saved_runtime_gate_names
        }
        runtime_gates["predicted_interaction_condition_finite"] = math.isfinite(
            condition
        )
        runtime_gates["predicted_task_state_finite"] = all(
            math.isfinite(float(row[key]))
            for key in (
                "predicted_centroid_u_px",
                "predicted_centroid_v_px",
                "predicted_area_px",
                "predicted_min_depth_m",
                "predicted_median_depth_m",
                "predicted_max_depth_m",
                "generated_goal_centroid_error_px",
                "absolute_relative_area_error",
                "predicted_absolute_c2_error_deg",
                "predicted_corner_rmse_px",
            )
        )
        condition_gate_name = INITIALIZER_CONDITION_GATE_NAME

    stage_result = controller_stage_runtime_result(
        runtime_gates, initializer_stage_condition_pass
    )
    predicted = {
        "centroid_px": [
            float(row["predicted_centroid_u_px"]),
            float(row["predicted_centroid_v_px"]),
        ],
        "generated_goal_centroid_error_px": float(
            row["generated_goal_centroid_error_px"]
        ),
        "area_px": float(row["predicted_area_px"]),
        "analytical_goal_area_px": float(row["analytical_goal_area_px"]),
        "signed_relative_area_error": float(row["signed_relative_area_error"]),
        "absolute_relative_area_error": float(row["absolute_relative_area_error"]),
        "raw_principal_theta_deg": float(row["predicted_raw_theta_deg"]),
        "desired_goal_principal_theta_deg": float(row["predicted_goal_theta_deg"]),
        "signed_c2_goal_relative_orientation_error_deg": float(
            row["predicted_signed_c2_error_deg"]
        ),
        "absolute_c2_error_deg": float(row["predicted_absolute_c2_error_deg"]),
        "ordered_corner_error_magnitudes_px": json.loads(
            row["predicted_corner_error_magnitudes_px"]
        ),
        "ordered_corner_rmse_px": float(row["predicted_corner_rmse_px"]),
        "ordered_corner_rmse_norm": float(row["predicted_corner_rmse_norm"]),
        "visibility_margin_px": float(row["predicted_visibility_margin_px"]),
        "minimum_depth_m": float(row["predicted_min_depth_m"]),
        "median_depth_m": float(row["predicted_median_depth_m"]),
        "maximum_depth_m": float(row["predicted_max_depth_m"]),
        "interaction_matrix_rank": int(float(row["predicted_interaction_rank"])),
        "interaction_matrix_condition": condition,
    }
    return {
        "name": row["candidate_name"],
        "family": row["family"],
        "is_h0_reference": is_h0,
        "requested_optical_z_rotation_deg": float(
            row["requested_optical_z_rotation_deg"]
        ),
        "requested_local_camera_translation_m": json.loads(
            row["requested_local_camera_translation_m"]
        ),
        "delta_q_from_h0_norm_rad": float(row["delta_q_from_h0_norm_rad"]),
        "delta_q_from_h0_max_abs_rad": float(
            row["delta_q_from_h0_max_abs_rad"]
        ),
        "predicted": predicted,
        "gates": {**runtime_gates, condition_gate_name: initializer_stage_condition_pass},
        **stage_result,
    }


def reanalyze_existing_predictions(args: argparse.Namespace) -> dict[str, Any]:
    source_csv = args.run_output_dir / "candidate_sweep.csv"
    source_summary_path = args.run_output_dir / "handoff_candidate_diagnostic.json"
    with source_summary_path.open(encoding="utf-8") as handle:
        source_summary = json.load(handle)
    with source_csv.open(newline="", encoding="utf-8") as handle:
        saved_rows = list(csv.DictReader(handle))
    candidates = [
        candidate_from_saved_prediction_row(row, source_summary) for row in saved_rows
    ]
    h0_reference = next(candidate for candidate in candidates if candidate["is_h0_reference"])
    pareto_rows = pareto_analysis(candidates)
    selected, selection = select_balanced_candidate(
        candidates, pareto_rows, h0_reference
    )
    pareto_by_name = {row["candidate_name"]: row for row in pareto_rows}
    output_rows = []
    for candidate in candidates:
        row = candidate_csv_row(candidate, h0_reference)
        row.update(pareto_by_name[candidate["name"]])
        row["improves_all_four_primary_task_residuals"] = bool(
            all(
                current < baseline - 1e-12
                for current, baseline in zip(
                    task_values(candidate), task_values(h0_reference)
                )
            )
        )
        row["selected_h1"] = bool(selected is candidate)
        output_rows.append(row)

    eligible = [
        candidate
        for candidate in candidates
        if candidate["controller_stage_runtime_eligible"]
    ]
    nondominated = [
        row for row in pareto_rows if row["pareto_nondominated"]
    ]
    all_four = [
        row["candidate_name"]
        for row in output_rows
        if row["improves_all_four_primary_task_residuals"]
        and row["controller_stage_runtime_eligible"]
    ]
    condition_changes = {
        row["candidate_name"]: float(row["interaction_condition"])
        - float(h0_reference["predicted"]["interaction_matrix_condition"])
        for row in nondominated
    }
    report = {
        "mode": "offline_reanalysis_of_saved_prediction_only_data",
        "source_candidate_sweep": str(source_csv),
        "candidate_count": len(candidates),
        "controller_stage_runtime_eligible_count": len(eligible),
        "controller_stage_runtime_eligible_candidates": [
            candidate["name"] for candidate in eligible
        ],
        "pareto_definition": (
            "Nondominance over centroid error, absolute goal-relative area error, "
            "absolute rectangle-C2 orientation error, and ordered-corner RMSE, "
            "among controller-stage runtime-eligible candidates only."
        ),
        "pareto_nondominated_candidates": [
            row["candidate_name"] for row in nondominated
        ],
        "nondominated_condition_change_from_actual_h0": condition_changes,
        "candidates_improving_all_four_primary_task_residuals": all_four,
        "yaw10_best_xyz_auto_nondominated": any(
            row["candidate_name"] == PREFERRED_BALANCED_CANDIDATE_NAME
            for row in nondominated
        ),
        "selection": selection,
        "selected_h1": selected,
        "claim_discipline": (
            "This is a controller-stage causal counterfactual from an actual "
            "recaptured state. Controller-stage runtime eligibility does not mean "
            "the historical initializer L_cond < 100 criterion is satisfied, and "
            "it is not evidence that condition > 100 is generally safe."
        ),
    }
    output_csv = args.run_output_dir / "controller_stage_candidate_reanalysis.csv"
    output_json = args.run_output_dir / "controller_stage_candidate_reanalysis.json"
    write_csv(output_csv, output_rows)
    write_json(output_json, report)

    print("Sample 47 saved-candidate controller-stage reanalysis")
    print("Controller-stage eligible:")
    for candidate in eligible:
        print(
            f"  {candidate['name']}: init_cond_pass="
            f"{candidate['initializer_stage_condition_pass']} "
            f"cond={candidate['predicted']['interaction_matrix_condition']:.3f}"
        )
    print("Pareto nondominated:")
    for row in nondominated:
        print(
            f"  {row['candidate_name']}: condition={row['interaction_condition']:.3f} "
            f"delta_from_H0={condition_changes[row['candidate_name']]:+.3f}"
        )
    print("Improve all four:", ", ".join(all_four) or "none")
    print("yaw10_best_xyz_auto nondominated:", report["yaw10_best_xyz_auto_nondominated"])
    print("Selected H1:", selected["name"] if selected else "none")
    if selected is not None:
        print(
            "  initializer_stage_condition_pass=",
            selected["initializer_stage_condition_pass"],
        )
        print(
            "  controller_stage_runtime_eligible=",
            selected["controller_stage_runtime_eligible"],
        )
    print(report["claim_discipline"])
    print("Saved:", output_csv)
    print("Saved:", output_json)
    return report


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned, replay, v8, base = geometry.learned, geometry.replay, geometry.v8, geometry.base
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    selected_payload = json.loads(args.selected_candidate_json.read_text())
    if selected_payload.get("handoff_ok") is not True:
        raise RuntimeError("Frozen Sample 47 selected candidate is not handoff_ok")
    q_h0_target = shadow.parse_q_candidate(selected_payload)
    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])
    mount = np.asarray(metadata["tcp_T_camera_optical"], dtype=float).reshape(4, 4)
    verified_orientation = json.loads(shadow.ORIENTATION_JSON.read_text())
    verified_mount = np.asarray(
        verified_orientation["fixed_tcp_T_camera_optical"], dtype=float
    ).reshape(4, 4)
    if not np.allclose(mount, verified_mount, atol=1e-9):
        raise RuntimeError("Sample mount differs from authoritative fixed mount")

    output_dir = args.run_output_dir
    output_dir.mkdir(parents=True)
    geometry.SAMPLE_ID = SAMPLE_ID
    geometry.SAMPLE_DIR = args.sample_dir
    geometry.OUTPUT_DIR = output_dir
    geometry.DEFAULT_OUTPUT_DIR = output_dir
    geometry.GEOMETRIC_SELECTED_JSON = args.selected_candidate_json
    learned.SAMPLE_ID = SAMPLE_ID
    learned.SAMPLE_DIR = args.sample_dir
    learned.DATASET_SAMPLE_DIR = args.sample_dir
    learned.OUTPUT_DIR = output_dir
    learned.configure_analytical_corner_object_dimensions(dimensions)
    replay.SAMPLE_ID = SAMPLE_ID
    replay.SAMPLE_DIR = args.sample_dir
    replay.OUTPUT_DIR = output_dir
    v8.SAMPLE_DIR = args.sample_dir
    v8.OUTPUT_DIR = output_dir
    v8.num.ARTIFACT_MODE = "full"
    base.METADATA_PATH = args.sample_dir / "metadata.json"
    base.SCENE_USD = Path(metadata["scene_path"]).expanduser().resolve()
    base.ROBOT_PATH = str(metadata.get("robot_path", "/World/ur10"))
    base.CAMERA_PATH = str(metadata.get("camera_path", "/World/ur10/ee_link/EIH_Camera"))
    base.CUBE_PATH = str(metadata.get("cube_path", "/World/object_cube"))
    learned.CAMERA_PRIM_PATH = base.CAMERA_PATH

    goal_legacy, goal_quad, _goal_norm, goal_mask, goal_record = (
        geometry.build_geometry_adaptive_goal_reference(
            sample_id=SAMPLE_ID,
            output_dir=output_dir,
            required_margin_px=10,
            authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
            orientation_json=shadow.ORIENTATION_JSON,
            metadata=metadata,
        )
    )
    desired_moments = compute_moment_visual_features(goal_mask, h1diag.INTRINSICS)
    desired = {
        "centroid_px": np.asarray(desired_moments["centroid_px"], dtype=float),
        "area_px": float(desired_moments["area_px"]),
        "principal_angle_deg": float(desired_moments["principal_angle_deg"]),
    }
    frozen_summary = json.loads(args.frozen_corner_summary.read_text())
    frozen_s_star = np.asarray(frozen_summary["exact_s_star"], dtype=float).reshape(4, 2)
    generated_s_star = np.asarray(goal_quad, dtype=float).reshape(4, 2)
    same_goal = bool(np.allclose(frozen_s_star, generated_s_star, atol=1e-9))
    if not same_goal:
        raise RuntimeError("Generated goal differs from frozen Sample 47 corner goal")

    print("[diagnostic] opening Sample 47 scene")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10"))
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
    lula = LulaKinematicsSolver(**load_supported_lula_kinematics_solver_config("UR10"))
    ik_solver = ArticulationKinematicsSolver(robot, lula, initializer.EE_FRAME_NAME)

    summary: dict[str, Any] = {
        "sample_id": SAMPLE_ID,
        "pipeline": "controller_aware_handoff_candidates_v1",
        "prediction_only_default": True,
        "apply_selected_h1_requested": args.apply_selected_h1,
        "ibvs_executed": False,
        "h1_commanded": False,
        "selected_candidate_tag": selected_payload.get("tag"),
        "selected_candidate_json": str(args.selected_candidate_json),
        "same_generated_goal_as_frozen_corner_runner": same_goal,
        "exact_s_star": generated_s_star,
        "generated_goal": goal_record,
        "runtime_object_geometry": object_geometry,
        "restoration": {"attempted": False, "succeeded": False},
    }
    failure: BaseException | None = None
    try:
        print("[diagnostic] restoring original Sample 47 reference")
        current_settle = replay.settle_to_joint_pose(
            world, robot, q_current, "sample47_current_reference", n_fallback_apply=1600, n_settle=180
        )
        pre_init = h1diag.measure_state(
            label="pre_init",
            output_dir=output_dir,
            goal_legacy_features=goal_legacy,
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
        print("[diagnostic] applying exact frozen Sample 47 geometric H0")
        h0_settle = replay.settle_to_joint_pose(
            world, robot, q_h0_target, "sample47_frozen_h0", n_fallback_apply=1800, n_settle=220
        )
        h0 = h1diag.measure_state(
            label="actual_h0",
            output_dir=output_dir,
            goal_legacy_features=goal_legacy,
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
        enrich_measured_state(h0, desired)
        audit = h1diag.resolve_live_h0_camera_convention(
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            camera_path=base.CAMERA_PATH,
            ee_path=initializer.EE_PATH,
            tcp_T_camera_optical=mount,
        )
        if not audit["final_mount_consistency_pass"]:
            raise RuntimeError("Live H0 camera/EE mount consistency failed")
        h0_camera = np.asarray(audit["selected_standard_world_T_camera_optical"], dtype=float)
        h0["standard_world_T_camera_optical"] = h0_camera
        h0["live_camera_convention_audit"] = audit
        h0["selected_candidate_tag"] = selected_payload.get("tag")
        h0["selected_candidate_q_arm_rad"] = q_h0_target
        h0["same_generated_goal_as_frozen_corner_runner"] = same_goal
        h0["exact_analytical_s_star_uv"] = generated_s_star
        base_raw = h1diag.read_raw_usd_pose_for_convention_audit(
            stage, UsdGeom, Usd, initializer.BASE_LINK_PATH
        )
        world_T_base = h1diag.standard_pose_from_raw_usd(
            base_raw, audit["selected_ee_interpretation"]
        )
        top_points_world = h1diag.reconstruct_h0_top_points_world(h0)
        q_h0_actual = np.asarray(h0["pose"]["arm_joints_rad"], dtype=float)

        common = {
            "h0": h0,
            "h0_camera_optical": h0_camera,
            "mount": mount,
            "camera_interpretation": audit["selected_camera_interpretation"],
            "ee_interpretation": audit["selected_ee_interpretation"],
            "top_points_world": top_points_world,
            "desired_angle_deg": desired["principal_angle_deg"],
            "desired_moments": desired_moments,
            "goal_quad": goal_quad,
            "learned": learned,
            "world_T_base": world_T_base,
            "ik_solver": ik_solver,
            "q_current": q_current,
            "q_h0": q_h0_actual,
            "output_dir": output_dir,
        }
        candidates = [reference_candidate(h0)]

        sign_probes = []
        for rotation in (-5.0, 5.0):
            sign_probes.append(
                evaluate_candidate(
                    name=f"yaw_sign_probe_{'plus' if rotation > 0 else 'minus'}5",
                    family="optical_z_sign_probe",
                    rotation_deg=rotation,
                    local_translation_m=(0.0, 0.0, 0.0),
                    **common,
                )
            )
        candidates.extend(sign_probes)
        reducing_sign = min(
            sign_probes,
            key=lambda item: item["predicted"]["absolute_c2_error_deg"],
        )["requested_optical_z_rotation_deg"] / 5.0
        for magnitude in (10.0, 15.0, 20.0):
            rotation = reducing_sign * magnitude
            candidates.append(
                evaluate_candidate(
                    name=f"yaw_reducing_{magnitude:g}deg",
                    family="optical_z_yaw_reduction",
                    rotation_deg=rotation,
                    local_translation_m=(0.0, 0.0, 0.0),
                    **common,
                )
            )

        atomic: dict[str, list[dict[str, Any]]] = {"x": [], "y": [], "z": []}
        for axis_index, axis_name in enumerate(("x", "y", "z")):
            for sign in (-1.0, 1.0):
                translation = [0.0, 0.0, 0.0]
                translation[axis_index] = sign * ATOMIC_TRANSLATION_M
                candidate = evaluate_candidate(
                    name=f"translate_{axis_name}_{'plus' if sign > 0 else 'minus'}10mm",
                    family=f"local_camera_translation_{axis_name}",
                    rotation_deg=0.0,
                    local_translation_m=tuple(translation),
                    **common,
                )
                candidates.append(candidate)
                atomic[axis_name].append(candidate)

        # Choose translation directions from the actual Sample 47 H0 prediction
        # rather than carrying over Sample 16's hard-coded [-x,-y,-z] choice.
        # x/y primarily affect image centering; z primarily affects scale.
        best_x = min(
            atomic["x"],
            key=lambda item: item["predicted"]["generated_goal_centroid_error_px"],
        )
        best_y = min(
            atomic["y"],
            key=lambda item: item["predicted"]["generated_goal_centroid_error_px"],
        )
        best_z = min(
            atomic["z"],
            key=lambda item: (
                item["predicted"]["absolute_relative_area_error"],
                item["predicted"]["ordered_corner_rmse_px"],
            ),
        )
        tx = float(best_x["requested_local_camera_translation_m"][0])
        ty = float(best_y["requested_local_camera_translation_m"][1])
        tz = float(best_z["requested_local_camera_translation_m"][2])
        combined_specs = (
            ("yaw10_best_x", reducing_sign * 10.0, (tx, 0.0, 0.0)),
            ("yaw10_best_y", reducing_sign * 10.0, (0.0, ty, 0.0)),
            ("yaw10_best_z", reducing_sign * 10.0, (0.0, 0.0, tz)),
            ("yaw10_best_xy", reducing_sign * 10.0, (tx, ty, 0.0)),
            (
                PREFERRED_BALANCED_CANDIDATE_NAME,
                reducing_sign * 10.0,
                (tx, ty, tz),
            ),
        )
        for name, rotation, translation in combined_specs:
            candidates.append(
                evaluate_candidate(
                    name=name,
                    family="bounded_yaw_translation_combination",
                    rotation_deg=rotation,
                    local_translation_m=translation,
                    **common,
                )
            )

        h0_reference = candidates[0]
        pareto_rows = pareto_analysis(candidates)
        selected, selection = select_balanced_candidate(candidates, pareto_rows, h0_reference)
        candidate_rows = [candidate_csv_row(candidate, h0_reference) for candidate in candidates]
        pareto_by_name = {row["candidate_name"]: row for row in pareto_rows}
        for row in candidate_rows:
            row.update(pareto_by_name[row["candidate_name"]])
            row["selected_h1"] = bool(selected and row["candidate_name"] == selected["name"])

        write_json(output_dir / "h0_actual_handoff_metrics.json", h0)
        write_csv(output_dir / "candidate_sweep.csv", candidate_rows)
        write_csv(output_dir / "candidate_pareto_analysis.csv", candidate_rows)
        summary.update(
            {
                "settle": {"current_reference": current_settle, "h0": h0_settle},
                "pre_init": pre_init,
                "actual_h0": h0,
                "candidate_count": len(candidates),
                "initializer_stage_condition_pass_count": sum(
                    candidate["initializer_stage_condition_pass"]
                    for candidate in candidates
                ),
                "controller_stage_runtime_eligible_candidate_count": sum(
                    candidate["controller_stage_runtime_eligible"]
                    for candidate in candidates
                ),
                "gate_valid_candidate_count": sum(
                    candidate["controller_stage_runtime_eligible"]
                    for candidate in candidates
                ),
                "pareto_nondominated_candidate_count": sum(row["pareto_nondominated"] for row in pareto_rows),
                "c2_reducing_optical_z_sign": reducing_sign,
                "candidate_sweep": candidates,
                "pareto_analysis": pareto_rows,
                "selection": selection,
                "selected_h1": selected,
            }
        )

        if args.apply_selected_h1:
            if selected is None:
                raise RuntimeError("No defensible balanced H1 candidate exists; refusing application")
            recomputed = evaluate_candidate(
                name=selected["name"] + "_recomputed",
                family=selected["family"],
                rotation_deg=float(selected["requested_optical_z_rotation_deg"]),
                local_translation_m=tuple(selected["requested_local_camera_translation_m"]),
                **common,
            )
            print(
                "[diagnostic] recomputed selected H1 gate stages: "
                f"initializer_stage_condition_pass="
                f"{recomputed['initializer_stage_condition_pass']} "
                f"controller_stage_runtime_eligible="
                f"{recomputed['controller_stage_runtime_eligible']} "
                f"condition={recomputed['predicted']['interaction_matrix_condition']:.6f}"
            )
            if not recomputed["controller_stage_runtime_eligible"]:
                failed = [
                    key
                    for key, value in recomputed[
                        "controller_stage_runtime_gates"
                    ].items()
                    if not value
                ]
                raise RuntimeError(
                    "Selected H1 failed controller-stage runtime gates on "
                    f"recomputation: {failed}"
                )
            if not np.allclose(
                recomputed["q_candidate_arm_rad"], selected["q_candidate_arm_rad"], atol=1e-8
            ):
                raise RuntimeError("Selected H1 changed during same-state recomputation")
            print(f"[diagnostic] applying one selected H1: {selected['name']}")
            h1_settle = replay.settle_to_joint_pose(
                world,
                robot,
                np.asarray(recomputed["q_candidate_arm_rad"], dtype=float),
                "sample47_controller_aware_h1",
                n_fallback_apply=1800,
                n_settle=220,
            )
            summary["h1_commanded"] = True
            actual_h1 = h1diag.measure_state(
                label="actual_h1",
                output_dir=output_dir,
                goal_legacy_features=goal_legacy,
                desired_moments=desired_moments,
                goal_quad=goal_quad,
                geometry=geometry,
                stage=stage,
                UsdGeom=UsdGeom,
                Usd=Usd,
                robot=robot,
                camera_path=base.CAMERA_PATH,
                ee_path=initializer.EE_PATH,
                desired_camera_pose=np.asarray(recomputed["target_camera_pose_usd"], dtype=float),
            )
            enrich_measured_state(actual_h1, desired)
            actual_h1_audit = h1diag.resolve_live_h0_camera_convention(
                stage=stage,
                UsdGeom=UsdGeom,
                Usd=Usd,
                camera_path=base.CAMERA_PATH,
                ee_path=initializer.EE_PATH,
                tcp_T_camera_optical=mount,
            )
            actual_h1["live_camera_convention_audit"] = actual_h1_audit
            actual_q = np.asarray(actual_h1["pose"]["arm_joints_rad"], dtype=float)
            actual_condition = float(actual_h1["interaction_matrix_condition"])
            actual_initializer_stage_condition_pass = bool(
                math.isfinite(actual_condition)
                and actual_condition < initializer.HANDOFF_MAX_L_COND
            )
            actual_runtime_gates = {
                key: bool(value)
                for key, value in actual_h1["safety_gates"].items()
                if key not in {
                    "interaction_condition_below_100",
                    "frozen_initializer_handoff_ok",
                }
            }
            actual_runtime_gates.update(
                {
                    "actual_interaction_condition_finite": math.isfinite(
                        actual_condition
                    ),
                    "actual_arm_joint_state_finite": bool(
                        np.all(np.isfinite(actual_q))
                    ),
                    "actual_task_state_finite": bool(
                        np.all(
                            np.isfinite(
                                np.asarray(
                                    [
                                        *actual_h1["moment_centroid_px"],
                                        actual_h1["area_px"],
                                        actual_h1["depth_statistics"]["minimum_m"],
                                        actual_h1["depth_statistics"]["median_m"],
                                        actual_h1["depth_statistics"]["maximum_m"],
                                        actual_h1["generated_goal_centroid_error_px"],
                                        actual_h1["absolute_relative_area_error"],
                                        actual_h1[
                                            "absolute_c2_goal_relative_orientation_error_deg"
                                        ],
                                        actual_h1["ordered_corner_rmse_px"],
                                    ],
                                    dtype=float,
                                )
                            )
                        )
                    ),
                    "actual_live_mount_consistency_pass": actual_h1_audit[
                        "final_mount_consistency_pass"
                    ],
                }
            )
            post_gates = {
                "pre_application_controller_stage_runtime_eligible": recomputed[
                    "controller_stage_runtime_eligible"
                ],
                "settle_q_error_norm_at_most_0p02_rad": (
                    float(h1_settle["q_error_norm"]) <= 0.02
                ),
                "actual_extra_delta_q_norm_within_limit": (
                    np.linalg.norm(actual_q - q_h0_actual) <= h1diag.EXTRA_MAX_DELTA_Q_NORM_RAD
                ),
                "actual_extra_delta_q_max_abs_within_limit": (
                    np.max(np.abs(actual_q - q_h0_actual)) <= h1diag.EXTRA_MAX_DELTA_Q_MAX_ABS_RAD
                ),
                **actual_runtime_gates,
            }
            actual_h1["post_application_gates"] = post_gates
            comparison = actual_comparison(h0, actual_h1, recomputed)
            validation = {
                "selected_candidate": recomputed,
                "actual_h1": actual_h1,
                "predicted_actual_comparison": comparison,
                "pre_application_initializer_stage_condition_pass": recomputed[
                    "initializer_stage_condition_pass"
                ],
                "pre_application_controller_stage_runtime_eligible": recomputed[
                    "controller_stage_runtime_eligible"
                ],
                "actual_h1_initializer_stage_condition_pass": (
                    actual_initializer_stage_condition_pass
                ),
                "actual_h1_interaction_condition": actual_condition,
                "actual_h1_controller_stage_runtime_gates": actual_runtime_gates,
                "actual_h1_controller_stage_runtime_eligible": bool(
                    all(actual_runtime_gates.values())
                ),
                "condition_claim_discipline": (
                    "Controller-stage runtime eligibility does not mean the "
                    "historical initializer L_cond < 100 criterion is satisfied "
                    "and is not evidence that condition > 100 is generally safe."
                ),
                "all_post_application_gates_pass": bool(all(post_gates.values())),
            }
            summary["actual_h1_validation"] = validation
            summary["settle"]["actual_h1"] = h1_settle
            write_json(output_dir / "actual_h1_validation.json", validation)
            write_csv(
                output_dir / "h0_vs_h1_handoff_metrics.csv",
                [
                    {"state": "actual_h0", **candidate_csv_row(h0_reference, h0_reference)},
                    {"state": "actual_h1", **candidate_csv_row(reference_candidate(actual_h1), h0_reference)},
                ],
            )

        summary["completed"] = True
        summary["stop_reason"] = (
            "actual_h1_validated" if summary["h1_commanded"] else "prediction_only_complete"
        )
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
        print("[diagnostic] restoring original Sample 47 joints")
        summary["restoration"]["attempted"] = True
        try:
            restore = replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                "sample47_controller_aware_restore_current",
                n_fallback_apply=1200,
                n_settle=120,
            )
            summary["restoration"].update({"succeeded": True, "diagnostics": restore})
        except Exception as restore_error:
            summary["restoration"].update(
                {
                    "succeeded": False,
                    "exception_type": type(restore_error).__name__,
                    "exception_message": str(restore_error),
                    "traceback": traceback.format_exc(),
                }
            )
        write_json(output_dir / "handoff_candidate_diagnostic.json", summary)

    if "actual_h0" in summary:
        h0 = summary["actual_h0"]
        print("\nACTUAL H0:")
        print(
            f"  centroid_err={h0['generated_goal_centroid_error_px']:.3f}px "
            f"area_err={100.0*h0['signed_relative_area_error']:+.3f}% "
            f"|C2|={h0['absolute_c2_goal_relative_orientation_error_deg']:.3f}deg "
            f"corner_rmse={h0['ordered_corner_rmse_px']:.3f}px "
            f"margin={h0['visibility_margin_px']:.3f}px "
            f"rank/cond={h0['interaction_matrix_rank']}/{h0['interaction_matrix_condition']:.3f}"
        )
    if "candidate_count" in summary:
        print("CANDIDATES:")
        print(
            f"  evaluated={summary['candidate_count']} "
            f"initializer_cond_pass="
            f"{summary['initializer_stage_condition_pass_count']} "
            f"controller_runtime_eligible="
            f"{summary['controller_stage_runtime_eligible_candidate_count']} "
            f"nondominated={summary['pareto_nondominated_candidate_count']}"
        )
        selected = summary.get("selected_h1")
        print("SELECTED H1:")
        if selected is None:
            print("  none; prediction-only analysis must stop without forcing H1")
        else:
            predicted = selected["predicted"]
            print(
                f"  {selected['name']} rotation={selected['requested_optical_z_rotation_deg']:+.1f}deg "
                f"translation={selected['requested_local_camera_translation_m']}"
            )
            print(
                f"  centroid_err={predicted['generated_goal_centroid_error_px']:.3f}px "
                f"area_err={100.0*predicted['signed_relative_area_error']:+.3f}% "
                f"|C2|={predicted['absolute_c2_error_deg']:.3f}deg "
                f"corner_rmse={predicted['ordered_corner_rmse_px']:.3f}px "
                f"margin={predicted['visibility_margin_px']:.3f}px"
            )
            print(
                f"  dq_norm/max={selected['delta_q_from_h0_norm_rad']:.6f}/"
                f"{selected['delta_q_from_h0_max_abs_rad']:.6f} rad"
            )
            print(
                "  initializer_stage_condition_pass="
                f"{selected['initializer_stage_condition_pass']} "
                "controller_stage_runtime_eligible="
                f"{selected['controller_stage_runtime_eligible']} "
                f"condition={predicted['interaction_matrix_condition']:.3f}"
            )
            print(
                "  controller_stage_runtime_eligible=True does not mean the "
                "historical initializer condition<100 criterion is satisfied."
            )
            print("  reason:", summary["selection"]["selection_reason"])
    validation = summary.get("actual_h1_validation")
    if validation:
        actual_h1 = validation["actual_h1"]
        predicted = validation["selected_candidate"]["predicted"]
        comparison = validation["predicted_actual_comparison"]
        changes = comparison["h0_vs_actual_h1_primary_task_changes"]
        print("\nACTUAL H1:")
        print(
            f"  centroid={actual_h1['moment_centroid_px']} "
            f"centroid_err={actual_h1['generated_goal_centroid_error_px']:.3f}px "
            f"area={actual_h1['area_px']:.1f}px "
            f"area_err={100.0*actual_h1['signed_relative_area_error']:+.3f}% "
            f"|C2|={actual_h1['absolute_c2_goal_relative_orientation_error_deg']:.3f}deg"
        )
        print(
            f"  corner_rmse={actual_h1['ordered_corner_rmse_px']:.3f}px "
            f"margin={actual_h1['visibility_margin_px']:.3f}px "
            f"rank/cond={actual_h1['interaction_matrix_rank']}/"
            f"{actual_h1['interaction_matrix_condition']:.3f} "
            f"depth={actual_h1['depth_statistics']}"
        )
        print(
            "  stage gates: initializer_stage_condition_pass="
            f"{validation['actual_h1_initializer_stage_condition_pass']} "
            "controller_stage_runtime_eligible="
            f"{validation['actual_h1_controller_stage_runtime_eligible']}"
        )
        print("PREDICTED VS ACTUAL H1:")
        print(
            f"  centroid prediction={predicted['centroid_px']} "
            f"actual={actual_h1['moment_centroid_px']} "
            f"discrepancy={comparison['predicted_vs_actual']['centroid_discrepancy_norm_px']:.3f}px"
        )
        print(
            f"  area discrepancy={comparison['predicted_vs_actual']['area_discrepancy_px']:+.1f}px "
            f"C2 discrepancy={comparison['predicted_vs_actual']['signed_c2_discrepancy_deg']:+.3f}deg "
            f"RMSE discrepancy={comparison['predicted_vs_actual']['corner_rmse_discrepancy_px']:+.3f}px "
            f"margin discrepancy={comparison['predicted_vs_actual']['visibility_discrepancy_px']:+.3f}px "
            f"condition discrepancy={comparison['predicted_vs_actual']['condition_discrepancy']:+.3f}"
        )
        print("ACTUAL H0 -> H1 PRIMARY TASK CHANGES:")
        print(
            f"  centroid={changes['centroid_error_change_px']:+.3f}px "
            f"abs_area={100.0*changes['absolute_relative_area_error_change']:+.3f}% "
            f"|C2|={changes['absolute_c2_error_change_deg']:+.3f}deg "
            f"corner_rmse={changes['ordered_corner_rmse_change_px']:+.3f}px "
            f"all_four_improved={changes['all_four_primary_task_residuals_improved']}"
        )
    print("H1 commanded:", summary["h1_commanded"])
    print("IBVS executed: False")
    print("output:", output_dir)
    if failure is not None:
        raise failure
    return summary


def self_test() -> None:
    def fake(name: str, values: tuple[float, float, float, float], margin: float, cond: float, safe: bool = True) -> dict[str, Any]:
        return {
            "name": name,
            "family": "test",
            "is_h0_reference": name == "h0",
            "initializer_stage_condition_pass": cond < initializer.HANDOFF_MAX_L_COND,
            "controller_stage_runtime_eligible": safe,
            "all_gates_pass": safe,
            "predicted": {
                **dict(zip(TASK_KEYS, values)),
                "visibility_margin_px": margin,
                "interaction_matrix_condition": cond,
            },
            "delta_q_from_h0_norm_rad": 0.1,
        }
    h0 = fake("h0", (200.0, 0.20, 60.0, 280.0), 200.0, 90.0)
    balanced = fake("balanced", (170.0, 0.15, 45.0, 230.0), 180.0, 80.0)
    yaw_only = fake("yaw_only", (210.0, 0.22, 20.0, 260.0), 190.0, 82.0)
    unsafe = fake("unsafe", (100.0, 0.05, 10.0, 150.0), 5.0, 70.0, safe=False)
    candidates = [h0, balanced, yaw_only, unsafe]
    pareto = pareto_analysis(candidates)
    selected, report = select_balanced_candidate(candidates, pareto, h0)
    assert selected is balanced
    assert report["selected_candidate_name"] == "balanced"
    assert not next(row for row in pareto if row["candidate_name"] == "unsafe")["pareto_nondominated"]
    above_initializer_condition = fake(
        "above_initializer_condition",
        (160.0, 0.14, 40.0, 220.0),
        180.0,
        120.0,
    )
    assert above_initializer_condition["initializer_stage_condition_pass"] is False
    assert above_initializer_condition["controller_stage_runtime_eligible"] is True
    print("Sample 47 controller-aware Pareto/selection self-test: PASS")


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.reanalyze_existing:
        reanalyze_existing_predictions(args)
        return 0
    run_live(args)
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
