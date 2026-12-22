#!/usr/bin/env python3
"""Bounded 30-update scale-trajectory diagnostic for 4-DOF moment IBVS.

Dataset B sample_0001 only. Raw pixel area is diagnostic; the controlled scale
feature remains inverse-square-root normalized area, rho.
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

import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_geometric_selected_then_analytical_moment_ibvs_4d_five_step_v1 as five_step  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1 as one_step  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.moment_ibvs_controller import compute_moment_ibvs_command  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402


SAMPLE_ID = "sample_0001"
MAX_CONTROLLER_UPDATES = 30
MAX_OBSERVATIONS = MAX_CONTROLLER_UPDATES + 1
DEFAULT_SAMPLE_DIR = shadow.DEFAULT_SAMPLE_DIR
DEFAULT_GEOMETRIC_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_open_loop_initializer_dataset_B_sample_0001_moment_30_step_v1"
)
DEFAULT_OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_selected_then_analytical_moment_ibvs_4d_30_step_diagnostic_v1_sample_0001"
)
GOAL_MARGIN_PX = shadow.GOAL_MARGIN_PX
MOMENT_GAIN = shadow.MOMENT_GAIN
MOMENT_DAMPING = shadow.MOMENT_DAMPING
ITER_SETTLE_STEPS = one_step.ITER_SETTLE_STEPS
ROBOT_JACOBIAN_MAX_CONDITION = five_step.ROBOT_JACOBIAN_MAX_CONDITION
MIN_CLIPPING_RATIO = five_step.MIN_CLIPPING_RATIO
STRONG_COMMAND_REVERSAL_COSINE = (
    five_step.STRONG_COMMAND_REVERSAL_COSINE
)
IMMEDIATE_DIVERGENCE_FACTOR = five_step.IMMEDIATE_DIVERGENCE_FACTOR
SCALE_STRONG_INCREASE_RELATIVE = 0.10
SCALE_STRONG_INCREASE_ABSOLUTE = 0.05
FEATURE_ZERO_CROSSING_LIMIT = 2
FEATURE_SIGN_DEADBANDS = np.array(
    [0.002, 0.002, 0.05, math.radians(1.0)], dtype=float
)
FEATURE_NAMES = (
    "centroid_x_normalized",
    "centroid_y_normalized",
    "inverse_sqrt_area",
    "weighted_orientation_rad",
)


CSV_FIELDS = (
    "observation_index",
    "state_label",
    "controller_updates_completed",
    "capture_valid",
    "capture_failure",
    "current_features",
    "desired_features",
    "feature_error",
    "raw_area_px",
    "desired_raw_area_px",
    "normalized_area",
    "desired_normalized_area",
    "rho",
    "rho_desired",
    "signed_scale_error",
    "absolute_scale_error",
    "relative_raw_area_error",
    "centroid_error_x_normalized",
    "centroid_error_y_normalized",
    "centroid_error_u_px",
    "centroid_error_v_px",
    "centroid_error_norm_px",
    "wrapped_c2_yaw_error_deg",
    "weighted_feature_error_norm",
    "camera_vx",
    "camera_vy",
    "camera_vz",
    "camera_wz",
    "camera_command_norm",
    "raw_dq",
    "limited_dq",
    "robot_jacobian_rank",
    "robot_jacobian_condition",
    "robot_jacobian_singular_values",
    "clipping_occurred",
    "clipping_ratio",
    "predicted_achieved_twist",
    "twist_residual",
    "twist_residual_norm",
    "plane_normal_x",
    "plane_normal_y",
    "plane_normal_z",
    "plane_tilt_deg",
    "plane_residual_rmse_inverse_m",
    "depth_estimate_m",
    "depth_valid_fraction",
    "mask_valid",
    "bbox_margin_px",
    "safety_result",
    "update_applied_from_observation",
    "requested_q_after_update",
    "achieved_q_after_update",
    "weighted_error_increased",
    "weighted_error_increase_streak",
    "raw_area_moved_toward_desired",
    "absolute_scale_error_decreased",
    "signed_scale_error_crossed_zero",
    "scale_zero_crossing_count",
    "vz_changed_sign",
    "predicted_scale_feature_change",
    "observed_scale_feature_change",
    "observed_raw_area_change_px",
    "predicted_observed_scale_sign_agreement",
    "scale_error_increased_strongly",
    "scale_strong_increase_streak",
    "feature_zero_crossings",
    "oscillating_feature",
    "command_cosine_to_previous",
    "strong_command_sign_oscillation",
    "stagnation_window",
    "stagnation_improvement",
    "stagnation_threshold",
    "stop_reason",
)


def compact(value: Any) -> str:
    return json.dumps(
        shadow.to_jsonable(value),
        separators=(",", ":"),
        allow_nan=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", default=SAMPLE_ID)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument(
        "--geometric-output-dir",
        type=Path,
        default=DEFAULT_GEOMETRIC_OUTPUT,
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reuse-existing-geometric",
        action="store_true",
        help="Reuse an existing successful selected_candidate_metrics.json.",
    )
    parser.add_argument("--max-joint-step-rad", type=float, default=0.008)
    parser.add_argument(
        "--stagnation-window",
        type=int,
        default=5,
        help="Number of updates over which weighted-error progress is tested.",
    )
    parser.add_argument(
        "--stagnation-relative-improvement",
        type=float,
        default=0.01,
        help="Minimum relative weighted-error reduction over the window.",
    )
    parser.add_argument(
        "--stagnation-absolute-improvement",
        type=float,
        default=1e-4,
        help="Minimum absolute weighted-error reduction over the window.",
    )
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("30-step v1 intentionally supports only sample_0001")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.geometric_output_dir = args.geometric_output_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not math.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.0:
        raise ValueError("--max-joint-step-rad must be positive and finite")
    if args.stagnation_window < 2:
        raise ValueError("--stagnation-window must be at least 2")
    for name in (
        "stagnation_relative_improvement",
        "stagnation_absolute_improvement",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    return args


def empty_row(index: int, label: str, update_count: int) -> dict[str, Any]:
    row = {field: "" for field in CSV_FIELDS}
    row.update(
        {
            "observation_index": int(index),
            "state_label": label,
            "controller_updates_completed": int(update_count),
            "capture_valid": False,
            "update_applied_from_observation": False,
        }
    )
    return row


def plane_tilt_deg(normal: np.ndarray) -> float:
    vector = np.asarray(normal, dtype=float).reshape(3)
    cosine = abs(float(vector[2])) / max(float(np.linalg.norm(vector)), 1e-12)
    return float(math.degrees(math.acos(np.clip(cosine, -1.0, 1.0))))


def populate_observation_row(
    row: dict[str, Any],
    state: dict[str, Any],
    desired_moments: dict[str, Any],
) -> None:
    error = np.asarray(state["feature_error"], dtype=float)
    centroid_px = np.asarray(state["centroid_error_px"], dtype=float)
    normal = np.asarray(state["plane_normal_camera"], dtype=float)
    area = float(state["moments"]["area_px"])
    desired_area = float(desired_moments["area_px"])
    rho = float(state["moments"]["inverse_sqrt_area"])
    rho_desired = float(desired_moments["inverse_sqrt_area"])
    row.update(
        {
            "capture_valid": True,
            "capture_failure": "",
            "current_features": compact(state["current_feature_vector"]),
            "desired_features": compact(state["desired_feature_vector"]),
            "feature_error": compact(error),
            "raw_area_px": area,
            "desired_raw_area_px": desired_area,
            "normalized_area": state["moments"]["area_normalized"],
            "desired_normalized_area": desired_moments["area_normalized"],
            "rho": rho,
            "rho_desired": rho_desired,
            "signed_scale_error": rho - rho_desired,
            "absolute_scale_error": abs(rho - rho_desired),
            "relative_raw_area_error": (
                (area - desired_area) / desired_area
            ),
            "centroid_error_x_normalized": error[0],
            "centroid_error_y_normalized": error[1],
            "centroid_error_u_px": centroid_px[0],
            "centroid_error_v_px": centroid_px[1],
            "centroid_error_norm_px": state["centroid_error_norm_px"],
            "wrapped_c2_yaw_error_deg": state[
                "wrapped_orientation_error_deg"
            ],
            "weighted_feature_error_norm": state["weighted_error_norm"],
            "plane_normal_x": normal[0],
            "plane_normal_y": normal[1],
            "plane_normal_z": normal[2],
            "plane_tilt_deg": plane_tilt_deg(normal),
            "plane_residual_rmse_inverse_m": state["depth_fit"][
                "plane_residual_rmse_inverse_m"
            ],
            "depth_estimate_m": state["depth_fit"]["median_depth_m"],
            "depth_valid_fraction": state["depth_fit"]["valid_fraction"],
            "mask_valid": state["moments"]["mask_valid"],
            "bbox_margin_px": state["bbox_margin_px"],
            "safety_result": state["safety"]["safety_ok"],
        }
    )


def feature_signs(error: np.ndarray) -> np.ndarray:
    values = np.asarray(error, dtype=float).reshape(4)
    signs = np.zeros(4, dtype=int)
    signs[values > FEATURE_SIGN_DEADBANDS] = 1
    signs[values < -FEATURE_SIGN_DEADBANDS] = -1
    return signs


def sign_agreement(predicted: float, observed: float) -> bool | None:
    if abs(predicted) <= 1e-12 or abs(observed) <= 1e-12:
        return None
    return bool(np.sign(predicted) == np.sign(observed))


def diagnostic_success(
    *,
    update_count: int,
    initial_error: float,
    best_error: float,
    best_restored: bool,
    original_restored: bool,
    final_safe: bool,
    stop_reason: str,
) -> tuple[bool, str]:
    if not original_restored:
        return False, "failure_original_current_restoration"
    if not best_restored:
        return False, "failure_best_state_restoration"
    if update_count <= 0:
        return False, "failure_no_controller_update"
    if not final_safe:
        return False, "failure_final_observation_unsafe"
    if not best_error < initial_error:
        return False, "failure_no_observed_improvement"
    successful_stop_reasons = {
        "maximum_30_updates_reached",
        "weighted_error_stagnation",
    }
    if stop_reason not in successful_stop_reasons:
        return False, f"failure_controller_stop_{stop_reason}"
    return True, "bounded_diagnostic_completed_with_safe_improvement"


def summary_questions(
    rows: list[dict[str, Any]],
    states: list[dict[str, Any]],
    best_index: int | None,
    scale_zero_crossing_iterations: list[int],
    vz_sign_change_iterations: list[int],
) -> dict[str, Any]:
    valid_rows = [row for row in rows if row["capture_valid"] is True]
    transition_rows = [
        row
        for row in rows
        if row["update_applied_from_observation"] is True
        and row["observed_scale_feature_change"] != ""
    ]
    area_reduction_rows = [
        row
        for row in transition_rows
        if row["observed_raw_area_change_px"] != ""
        and float(row["observed_raw_area_change_px"]) < 0.0
    ]
    # rho increases when area decreases. Whether that is progress is judged
    # only by absolute rho error, never by the area direction itself.
    area_reduction_progress = [
        bool(row["absolute_scale_error_decreased"])
        for row in area_reduction_rows
    ]
    scale_monotonic = (
        None
        if not transition_rows
        else bool(
            all(
                bool(row["absolute_scale_error_decreased"])
                for row in transition_rows
            )
        )
    )
    final_index = (
        int(valid_rows[-1]["observation_index"]) if valid_rows else None
    )

    if states:
        initial_abs = np.abs(np.asarray(states[0]["feature_error"], dtype=float))
        final_abs = np.abs(np.asarray(states[-1]["feature_error"], dtype=float))
        active_mask = np.asarray(
            states[-1]["interaction"]["active_feature_mask"], dtype=bool
        ).reshape(4)
        residual_ratios = final_abs / np.maximum(
            initial_abs, FEATURE_SIGN_DEADBANDS
        )
        active_indices = np.flatnonzero(active_mask)
        converged_flags = np.logical_or(
            final_abs <= FEATURE_SIGN_DEADBANDS,
            residual_ratios <= 0.20,
        )
        if active_indices.size:
            limiting_index = int(
                active_indices[np.argmax(residual_ratios[active_indices])]
            )
            limiting_feature = FEATURE_NAMES[limiting_index]
            all_active_converged = bool(
                np.all(converged_flags[active_indices])
            )
        else:
            limiting_feature = "not_available"
            all_active_converged = False
    else:
        residual_ratios = np.full(4, math.nan)
        active_mask = np.zeros(4, dtype=bool)
        limiting_feature = "not_available"
        all_active_converged = False

    return {
        "area_reduction_moving_toward_desired_scale": (
            None
            if not area_reduction_progress
            else bool(all(area_reduction_progress))
        ),
        "area_reduction_update_count": len(area_reduction_rows),
        "area_reduction_progress_flags": area_reduction_progress,
        "scale_error_decreased_monotonically": scale_monotonic,
        "controller_overshot_desired_scale": bool(
            scale_zero_crossing_iterations
        ),
        "scale_error_zero_crossing_iterations": (
            scale_zero_crossing_iterations
        ),
        "vz_reduced_toward_zero": (
            None
            if len(transition_rows) < 2
            else bool(
                abs(float(transition_rows[-1]["camera_vz"]))
                < abs(float(transition_rows[0]["camera_vz"]))
            )
        ),
        "vz_reversed_after_scale_crossing": bool(
            scale_zero_crossing_iterations
            and any(
                iteration >= scale_zero_crossing_iterations[0]
                for iteration in vz_sign_change_iterations
            )
        ),
        "vz_sign_change_iterations": vz_sign_change_iterations,
        "best_state_was_final_state": bool(
            best_index is not None and best_index == final_index
        ),
        "all_active_feature_errors_converged": all_active_converged,
        "active_feature_mask": active_mask.tolist(),
        "limiting_feature": limiting_feature,
        "final_to_initial_absolute_error_ratios": residual_ratios.tolist(),
    }


def run_live_diagnostic(
    args: argparse.Namespace,
    selected_json: Path,
) -> tuple[dict[str, Any], int]:
    # Importing this established runner starts its Isaac SimulationApp.
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned = geometry.learned
    replay = geometry.replay
    v8 = geometry.v8
    base = geometry.base
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    selected_payload = json.loads(selected_json.read_text())
    q_geometric = shadow.parse_q_candidate(selected_payload)
    q_current_original = np.asarray(
        metadata["current_joints"], dtype=float
    ).reshape(6)
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    geometry.SAMPLE_ID = SAMPLE_ID
    geometry.SAMPLE_DIR = args.sample_dir
    geometry.OUTPUT_DIR = args.output_dir
    geometry.DEFAULT_OUTPUT_DIR = args.output_dir
    geometry.GEOMETRIC_SELECTED_JSON = selected_json
    learned.SAMPLE_ID = SAMPLE_ID
    learned.SAMPLE_DIR = args.sample_dir
    learned.DATASET_SAMPLE_DIR = args.sample_dir
    learned.OUTPUT_DIR = args.output_dir
    learned.configure_analytical_corner_object_dimensions(dimensions)
    replay.SAMPLE_ID = SAMPLE_ID
    replay.SAMPLE_DIR = args.sample_dir
    replay.OUTPUT_DIR = args.output_dir
    v8.SAMPLE_DIR = args.sample_dir
    v8.OUTPUT_DIR = args.output_dir
    v8.num.ARTIFACT_MODE = "full"
    base.METADATA_PATH = args.sample_dir / "metadata.json"
    base.SCENE_USD = Path(metadata["scene_path"]).expanduser().resolve()
    base.ROBOT_PATH = str(metadata.get("robot_path", "/World/ur10"))
    base.CAMERA_PATH = str(
        metadata.get("camera_path", "/World/ur10/ee_link/EIH_Camera")
    )
    base.CUBE_PATH = str(metadata.get("cube_path", "/World/object_cube"))
    learned.CAMERA_PRIM_PATH = base.CAMERA_PATH

    (
        goal_legacy_features,
        goal_quad,
        _goal_corner_norm,
        goal_mask_path,
        goal_record,
    ) = geometry.build_geometry_adaptive_goal_reference(
        sample_id=SAMPLE_ID,
        output_dir=args.output_dir,
        required_margin_px=GOAL_MARGIN_PX,
        authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
        orientation_json=shadow.ORIENTATION_JSON,
        metadata=metadata,
    )
    intrinsics = metadata["camera_intrinsics"]
    desired_moments = compute_moment_visual_features(
        goal_mask_path, intrinsics
    )

    print("[30-step] opening scene")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(
        base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10")
    )
    world.reset()
    from pxr import Gf, Usd, UsdGeom

    object_geometry = geometry.configure_runtime_object_geometry(
        stage=world.stage,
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
    base.setup_default_lighting(world.stage)
    base.set_cube_pose_usd(world.stage, metadata["current_cube_pose"])
    for _ in range(40):
        world.step(render=True)

    rows: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    update_count = 0
    stop_reason = "maximum_30_updates_reached"
    weighted_increase_streak = 0
    scale_strong_increase_streak = 0
    feature_crossing_counts = np.zeros(4, dtype=int)
    scale_zero_crossing_iterations: list[int] = []
    vz_sign_change_iterations: list[int] = []
    previous_command: np.ndarray | None = None
    previous_feature_signs: np.ndarray | None = None
    best_q: np.ndarray | None = None
    best_index: int | None = None
    best_error = math.inf
    best_restored = False
    original_restored = False
    best_restoration: dict[str, Any] | None = None
    original_restoration: dict[str, Any] | None = None
    run_exception: BaseException | None = None
    summary: dict[str, Any] = {
        "pipeline": (
            "geometric_initializer_plus_bounded_30_update_"
            "analytical_moment_ibvs_4d_scale_diagnostic_v1"
        ),
        "sample_id": SAMPLE_ID,
        "maximum_controller_updates": MAX_CONTROLLER_UPDATES,
        "maximum_observations": MAX_OBSERVATIONS,
        "controller_updates_applied": 0,
        "success": False,
    }

    try:
        replay.settle_to_joint_pose(
            world,
            robot,
            q_current_original,
            "moment_30_step_current_pose_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        replay.settle_to_joint_pose(
            world,
            robot,
            q_geometric,
            "moment_30_step_geometric_handoff",
            n_fallback_apply=1800,
            n_settle=220,
        )
        current_q = learned.get_actual_q6(robot).copy()

        for observation_index in range(MAX_OBSERVATIONS):
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError("30-update bound was violated")
            label = f"moment_30_step_iter_{observation_index:03d}"
            row = empty_row(observation_index, label, update_count)
            rows.append(row)
            try:
                features = v8.capture_features_with_moments(
                    label,
                    args.output_dir,
                    goal_legacy_features,
                )
                state = one_step.compute_observation_state(
                    label=label,
                    features=features,
                    output_dir=args.output_dir,
                    desired_moments=desired_moments,
                    intrinsics=intrinsics,
                )
                five_step.save_iteration_artifacts(
                    output_dir=args.output_dir,
                    label=label,
                    iteration=observation_index,
                    state=state,
                    desired_moments=desired_moments,
                )
                populate_observation_row(row, state, desired_moments)
                state["actual_q"] = learned.get_actual_q6(robot).copy()
                state["observation_index"] = observation_index
                states.append(state)
            except Exception as capture_exc:
                row["capture_failure"] = (
                    f"{type(capture_exc).__name__}: {capture_exc}"
                )
                row["safety_result"] = False
                stop_reason = "invalid_or_failed_rgbd_extraction"
                row["stop_reason"] = stop_reason
                break

            if state["safety"]["safety_ok"] and (
                state["weighted_error_norm"] < best_error
            ):
                best_error = float(state["weighted_error_norm"])
                best_q = state["actual_q"].copy()
                best_index = int(observation_index)

            current_signs = feature_signs(state["feature_error"])
            if previous_feature_signs is None:
                previous_feature_signs = current_signs.copy()

            if observation_index > 0:
                command_row = rows[observation_index - 1]
                before = states[-2]
                previous_error = float(before["weighted_error_norm"])
                current_error = float(state["weighted_error_norm"])
                weighted_increased = bool(current_error > previous_error)
                weighted_increase_streak = (
                    weighted_increase_streak + 1
                    if weighted_increased
                    else 0
                )
                before_scale_abs = abs(
                    float(before["inverse_sqrt_area_error"])
                )
                after_scale_abs = abs(
                    float(state["inverse_sqrt_area_error"])
                )
                scale_strong_threshold = (
                    before_scale_abs * (1.0 + SCALE_STRONG_INCREASE_RELATIVE)
                    + SCALE_STRONG_INCREASE_ABSOLUTE
                )
                scale_strong_increased = bool(
                    after_scale_abs > scale_strong_threshold
                )
                scale_strong_increase_streak = (
                    scale_strong_increase_streak + 1
                    if scale_strong_increased
                    else 0
                )
                crossed = bool(
                    np.sign(before["inverse_sqrt_area_error"])
                    != np.sign(state["inverse_sqrt_area_error"])
                    and abs(before["inverse_sqrt_area_error"]) > 1e-12
                    and abs(state["inverse_sqrt_area_error"]) > 1e-12
                )
                if crossed:
                    scale_zero_crossing_iterations.append(observation_index)
                crossings_this_update = (
                    (previous_feature_signs != 0)
                    & (current_signs != 0)
                    & (previous_feature_signs != current_signs)
                )
                feature_crossing_counts += crossings_this_update.astype(int)
                previous_feature_signs = current_signs.copy()
                oscillating_indices = np.flatnonzero(
                    feature_crossing_counts >= FEATURE_ZERO_CROSSING_LIMIT
                )
                oscillating_feature = (
                    FEATURE_NAMES[int(oscillating_indices[0])]
                    if oscillating_indices.size
                    else ""
                )
                observed_scale_change = float(
                    state["moments"]["inverse_sqrt_area"]
                    - before["moments"]["inverse_sqrt_area"]
                )
                observed_raw_area_change = float(
                    state["moments"]["area_px"]
                    - before["moments"]["area_px"]
                )
                predicted_scale_change = float(
                    command_row["predicted_scale_feature_change"]
                )
                area_toward = bool(
                    abs(
                        state["moments"]["area_px"]
                        - desired_moments["area_px"]
                    )
                    < abs(
                        before["moments"]["area_px"]
                        - desired_moments["area_px"]
                    )
                )
                scale_decreased = bool(
                    after_scale_abs < before_scale_abs
                )
                command_row.update(
                    {
                        "weighted_error_increased": weighted_increased,
                        "weighted_error_increase_streak": (
                            weighted_increase_streak
                        ),
                        "raw_area_moved_toward_desired": area_toward,
                        "absolute_scale_error_decreased": scale_decreased,
                        "signed_scale_error_crossed_zero": crossed,
                        "scale_zero_crossing_count": len(
                            scale_zero_crossing_iterations
                        ),
                        "observed_scale_feature_change": (
                            observed_scale_change
                        ),
                        "observed_raw_area_change_px": (
                            observed_raw_area_change
                        ),
                        "predicted_observed_scale_sign_agreement": (
                            sign_agreement(
                                predicted_scale_change,
                                observed_scale_change,
                            )
                        ),
                        "scale_error_increased_strongly": (
                            scale_strong_increased
                        ),
                        "scale_strong_increase_streak": (
                            scale_strong_increase_streak
                        ),
                        "feature_zero_crossings": compact(
                            dict(
                                zip(
                                    FEATURE_NAMES,
                                    feature_crossing_counts.tolist(),
                                )
                            )
                        ),
                        "oscillating_feature": oscillating_feature,
                    }
                )
                if not state["safety"]["safety_ok"]:
                    stop_reason = "state_safety_failure"
                elif weighted_increase_streak >= 2:
                    stop_reason = (
                        "two_consecutive_weighted_error_increases"
                    )
                elif scale_strong_increase_streak >= 2:
                    stop_reason = (
                        "two_consecutive_strong_scale_error_increases"
                    )
                elif oscillating_feature:
                    stop_reason = (
                        f"repeated_target_crossing_{oscillating_feature}"
                    )
                elif (
                    current_error
                    > IMMEDIATE_DIVERGENCE_FACTOR
                    * states[0]["weighted_error_norm"]
                ):
                    stop_reason = "immediate_clear_divergence"
                else:
                    individual = one_step.individual_error_diagnostics(
                        before, state
                    )
                    if individual["any_severe_worsening"]:
                        stop_reason = (
                            "severe_individual_feature_worsening"
                        )

                if len(states) > args.stagnation_window:
                    old_error = float(
                        states[-1 - args.stagnation_window][
                            "weighted_error_norm"
                        ]
                    )
                    improvement = old_error - current_error
                    threshold = max(
                        args.stagnation_absolute_improvement,
                        args.stagnation_relative_improvement * old_error,
                    )
                    command_row["stagnation_window"] = (
                        args.stagnation_window
                    )
                    command_row["stagnation_improvement"] = improvement
                    command_row["stagnation_threshold"] = threshold
                    if (
                        improvement < threshold
                        and stop_reason == "maximum_30_updates_reached"
                    ):
                        stop_reason = "weighted_error_stagnation"

                if stop_reason != "maximum_30_updates_reached":
                    row["stop_reason"] = stop_reason
                    break

            if not state["safety"]["safety_ok"]:
                stop_reason = "state_safety_failure"
                row["stop_reason"] = stop_reason
                break
            if update_count >= MAX_CONTROLLER_UPDATES:
                stop_reason = "maximum_30_updates_reached"
                row["stop_reason"] = stop_reason
                break

            control = compute_moment_ibvs_command(
                state["current_feature_vector"],
                state["desired_feature_vector"],
                state["interaction_matrix"],
                symmetry="c2",
                orientation_enabled=bool(
                    state["interaction"]["active_feature_mask"][3]
                ),
                orientation_reliability=1.0,
                gain=MOMENT_GAIN,
                damping=MOMENT_DAMPING,
                embed_six_dof=True,
            )
            camera_command = np.asarray(
                control["camera_velocity_vx_vy_vz_wz"], dtype=float
            )
            camera_twist = np.asarray(
                control["camera_twist_vx_vy_vz_wx_wy_wz"], dtype=float
            )
            camera_rotation_world = learned.camera_rotation_world_ibvs()
            jacobian = learned.get_ur10_ee_jacobian_ibvs(robot)
            jacobian_singular = np.linalg.svd(jacobian, compute_uv=False)
            jacobian_rank = int(np.sum(jacobian_singular > 1e-9))
            jacobian_condition = (
                float(jacobian_singular[0] / jacobian_singular[-1])
                if jacobian_singular[-1] > 1e-9
                else math.inf
            )
            mapping = shadow.command_mapping_diagnostics(
                learned,
                v8,
                robot,
                camera_twist,
                args.max_joint_step_rad,
                jacobian=jacobian,
                camera_rotation_world=camera_rotation_world,
            )
            raw_max = float(mapping["raw_dq_max_abs_rad"])
            limited_max = float(mapping["scaled_dq_max_abs_rad"])
            clipping_ratio = (
                float(limited_max / raw_max) if raw_max > 1e-12 else 1.0
            )
            command_cosine = (
                shadow.cosine_similarity(previous_command, camera_command)
                if previous_command is not None
                else math.nan
            )
            strong_command_oscillation = bool(
                math.isfinite(command_cosine)
                and command_cosine < STRONG_COMMAND_REVERSAL_COSINE
            )
            vz_sign_changed = bool(
                previous_command is not None
                and abs(previous_command[2]) > 1e-12
                and abs(camera_command[2]) > 1e-12
                and np.sign(previous_command[2]) != np.sign(camera_command[2])
            )
            if vz_sign_changed:
                vz_sign_change_iterations.append(observation_index)
            predicted_scale_change = float(
                state["interaction_matrix"][2] @ camera_command
            )
            row.update(
                {
                    "camera_vx": camera_command[0],
                    "camera_vy": camera_command[1],
                    "camera_vz": camera_command[2],
                    "camera_wz": camera_command[3],
                    "camera_command_norm": float(
                        np.linalg.norm(camera_command)
                    ),
                    "raw_dq": compact(mapping["dq_raw"]),
                    "limited_dq": compact(mapping["dq_scaled_proposed"]),
                    "robot_jacobian_rank": jacobian_rank,
                    "robot_jacobian_condition": jacobian_condition,
                    "robot_jacobian_singular_values": compact(
                        jacobian_singular
                    ),
                    "clipping_occurred": mapping[
                        "clipping_would_occur"
                    ],
                    "clipping_ratio": clipping_ratio,
                    "predicted_achieved_twist": compact(
                        mapping["predicted_achieved_world_twist"]
                    ),
                    "twist_residual": compact(
                        mapping["commanded_vs_predicted_twist_residual"]
                    ),
                    "twist_residual_norm": mapping[
                        "commanded_vs_predicted_twist_residual_norm"
                    ],
                    "vz_changed_sign": vz_sign_changed,
                    "predicted_scale_feature_change": (
                        predicted_scale_change
                    ),
                    "command_cosine_to_previous": command_cosine,
                    "strong_command_sign_oscillation": (
                        strong_command_oscillation
                    ),
                }
            )
            pre_update_stop = five_step.classify_stop(
                state=state,
                jacobian_rank=jacobian_rank,
                jacobian_condition=jacobian_condition,
                clipping_ratio=clipping_ratio,
                command_cosine=command_cosine,
            )
            if pre_update_stop is not None:
                stop_reason = pre_update_stop
                row["stop_reason"] = stop_reason
                break

            requested_q_after = current_q + np.asarray(
                mapping["dq_scaled_proposed"], dtype=float
            )
            row["requested_q_after_update"] = compact(requested_q_after)
            row["update_applied_from_observation"] = True
            update_count += 1
            summary["controller_updates_applied"] = update_count
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError("Attempted more than 30 controller updates")
            replay.settle_to_joint_pose(
                world,
                robot,
                requested_q_after,
                f"moment_30_step_update_{update_count:03d}_applied",
                n_fallback_apply=900,
                n_settle=ITER_SETTLE_STEPS,
                fallback_only_if_needed=True,
            )
            current_q = learned.get_actual_q6(robot).copy()
            row["achieved_q_after_update"] = compact(current_q)
            previous_command = camera_command.copy()

        if best_q is None and stop_reason == "maximum_30_updates_reached":
            stop_reason = "no_safe_observed_state"
    except BaseException as exc:
        run_exception = exc
        stop_reason = "unhandled_exception"
        summary["failure"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        if best_q is not None:
            try:
                best_restoration = replay.settle_to_joint_pose(
                    world,
                    robot,
                    best_q,
                    "moment_30_step_best_state_restored",
                    n_fallback_apply=1000,
                    n_settle=120,
                )
                best_restored = True
            except Exception:
                summary["best_restoration_failure"] = {
                    "traceback": traceback.format_exc()
                }
        try:
            original_restoration = replay.settle_to_joint_pose(
                world,
                robot,
                q_current_original,
                "moment_30_step_restore_original_current_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            original_restored = True
        except Exception as restore_exc:
            summary["original_restoration_failure"] = {
                "type": type(restore_exc).__name__,
                "message": str(restore_exc),
                "traceback": traceback.format_exc(),
            }

        initial_state = states[0] if states else None
        final_state = states[-1] if states else None
        best_state = states[best_index] if best_index is not None else None
        initial_error = (
            float(initial_state["weighted_error_norm"])
            if initial_state is not None
            else math.nan
        )
        final_error = (
            float(final_state["weighted_error_norm"])
            if final_state is not None
            else math.nan
        )
        finite_best_error = (
            float(best_error) if math.isfinite(best_error) else math.nan
        )
        success, classification = diagnostic_success(
            update_count=update_count,
            initial_error=initial_error,
            best_error=finite_best_error,
            best_restored=best_restored,
            original_restored=original_restored,
            final_safe=bool(
                final_state is not None
                and final_state["safety"]["safety_ok"]
            ),
            stop_reason=stop_reason,
        )
        questions = summary_questions(
            rows,
            states,
            best_index,
            scale_zero_crossing_iterations,
            vz_sign_change_iterations,
        )
        summary.update(
            {
                "controller_updates_applied": int(update_count),
                "observation_count": len(states),
                "stop_reason": stop_reason,
                "best_iteration_index": best_index,
                "initial_metrics": (
                    {
                        "feature_error": initial_state["feature_error"],
                        "weighted_error_norm": initial_error,
                        "raw_area_px": initial_state["moments"]["area_px"],
                        "normalized_area": initial_state["moments"][
                            "area_normalized"
                        ],
                        "rho": initial_state["moments"][
                            "inverse_sqrt_area"
                        ],
                        "centroid_error_norm_px": initial_state[
                            "centroid_error_norm_px"
                        ],
                        "wrapped_yaw_error_deg": initial_state[
                            "wrapped_orientation_error_deg"
                        ],
                    }
                    if initial_state is not None
                    else None
                ),
                "final_metrics": (
                    {
                        "feature_error": final_state["feature_error"],
                        "weighted_error_norm": final_error,
                        "raw_area_px": final_state["moments"]["area_px"],
                        "normalized_area": final_state["moments"][
                            "area_normalized"
                        ],
                        "rho": final_state["moments"][
                            "inverse_sqrt_area"
                        ],
                        "centroid_error_norm_px": final_state[
                            "centroid_error_norm_px"
                        ],
                        "wrapped_yaw_error_deg": final_state[
                            "wrapped_orientation_error_deg"
                        ],
                    }
                    if final_state is not None
                    else None
                ),
                "best_metrics": (
                    {
                        "feature_error": best_state["feature_error"],
                        "weighted_error_norm": finite_best_error,
                        "raw_area_px": best_state["moments"]["area_px"],
                        "normalized_area": best_state["moments"][
                            "area_normalized"
                        ],
                        "rho": best_state["moments"][
                            "inverse_sqrt_area"
                        ],
                        "centroid_error_norm_px": best_state[
                            "centroid_error_norm_px"
                        ],
                        "wrapped_yaw_error_deg": best_state[
                            "wrapped_orientation_error_deg"
                        ],
                    }
                    if best_state is not None
                    else None
                ),
                "desired_metrics": {
                    "raw_area_px": desired_moments["area_px"],
                    "normalized_area": desired_moments["area_normalized"],
                    "rho_desired": desired_moments["inverse_sqrt_area"],
                    "centroid_px": desired_moments["centroid_px"],
                    "principal_angle_deg": desired_moments[
                        "principal_angle_deg"
                    ],
                },
                "scale_error_zero_crossing_iteration": (
                    scale_zero_crossing_iterations[0]
                    if scale_zero_crossing_iterations
                    else None
                ),
                "vz_sign_change_iteration": (
                    vz_sign_change_iterations[0]
                    if vz_sign_change_iterations
                    else None
                ),
                "diagnostic_questions": questions,
                "best_state_restoration_succeeded": best_restored,
                "best_state_restoration": best_restoration,
                "original_current_restoration_succeeded": (
                    original_restored
                ),
                "original_current_restoration": original_restoration,
                "success": success,
                "success_classification": classification,
                "selected_candidate_json": str(selected_json),
                "selected_candidate": selected_payload,
                "runtime_object_geometry": object_geometry,
                "goal_record": goal_record,
                "goal_quad_uv": goal_quad,
                "q_current_original": q_current_original,
                "q_geometric": q_geometric,
                "moment_gain": MOMENT_GAIN,
                "moment_damping": MOMENT_DAMPING,
                "max_joint_step_rad": float(args.max_joint_step_rad),
                "stopping_configuration": {
                    "maximum_controller_updates": MAX_CONTROLLER_UPDATES,
                    "maximum_observations": MAX_OBSERVATIONS,
                    "weighted_error_consecutive_increase_limit": 2,
                    "scale_strong_increase_consecutive_limit": 2,
                    "scale_strong_increase_relative": (
                        SCALE_STRONG_INCREASE_RELATIVE
                    ),
                    "scale_strong_increase_absolute": (
                        SCALE_STRONG_INCREASE_ABSOLUTE
                    ),
                    "feature_zero_crossing_limit": (
                        FEATURE_ZERO_CROSSING_LIMIT
                    ),
                    "feature_sign_deadbands": dict(
                        zip(FEATURE_NAMES, FEATURE_SIGN_DEADBANDS.tolist())
                    ),
                    "stagnation_window": args.stagnation_window,
                    "stagnation_relative_improvement": (
                        args.stagnation_relative_improvement
                    ),
                    "stagnation_absolute_improvement": (
                        args.stagnation_absolute_improvement
                    ),
                    "robot_jacobian_max_condition": (
                        ROBOT_JACOBIAN_MAX_CONDITION
                    ),
                    "minimum_clipping_ratio": MIN_CLIPPING_RATIO,
                    "strong_command_reversal_cosine": (
                        STRONG_COMMAND_REVERSAL_COSINE
                    ),
                },
                "iteration_csv": str(
                    args.output_dir / "30_step_iteration_log.csv"
                ),
                "summary_json": str(
                    args.output_dir / "30_step_summary.json"
                ),
            }
        )
        with (args.output_dir / "30_step_iteration_log.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (args.output_dir / "30_step_summary.json").write_text(
            json.dumps(
                shadow.to_jsonable(summary),
                indent=2,
                allow_nan=True,
            )
        )
        print("[30-step] updates applied:", update_count)
        print("[30-step] observations:", len(states))
        print("[30-step] stop reason:", stop_reason)
        print("[30-step] best iteration:", best_index)
        print("[30-step] diagnostic questions:")
        for key, value in questions.items():
            print(f"  {key}: {value}")
        print("[30-step] best restoration:", best_restored)
        print("[30-step] original restoration:", original_restored)
        print("[30-step] classification:", classification)

    if run_exception is not None:
        raise run_exception
    return summary, 0 if summary["success"] else 2


def main() -> int:
    args = parse_args()
    selected_json = shadow.run_geometric_initializer(args)
    try:
        _summary, return_code = run_live_diagnostic(args, selected_json)
        return return_code
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
