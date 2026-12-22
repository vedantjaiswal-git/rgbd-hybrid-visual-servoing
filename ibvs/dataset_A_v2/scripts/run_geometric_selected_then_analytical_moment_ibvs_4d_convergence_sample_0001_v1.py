#!/usr/bin/env python3
"""Single-sample convergence validation for analytical 4-DOF moment IBVS.

Dataset B sample_0001 only. This preserves the established geometric handoff,
moment controller, robot mapping, safety gates, and restoration path.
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

import run_geometric_selected_then_analytical_moment_ibvs_4d_30_step_diagnostic_v1 as diagnostic30  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_five_step_v1 as five_step  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1 as one_step  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.moment_ibvs_controller import compute_moment_ibvs_command  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402


SAMPLE_ID = "sample_0001"
MAX_CONTROLLER_UPDATES = 120
MAX_OBSERVATIONS = MAX_CONTROLLER_UPDATES + 1
HARD_LIMIT_STOP_REASON = (
    f"maximum_{MAX_CONTROLLER_UPDATES}_updates_reached"
)
REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS = 5

# Provisional convergence envelope for this single-sample validation.
CENTROID_X_ABS_THRESHOLD_NORMALIZED = 0.005
CENTROID_Y_ABS_THRESHOLD_NORMALIZED = 0.005
RHO_ABS_THRESHOLD = 0.025
WRAPPED_C2_YAW_ABS_THRESHOLD_DEG = 1.0
WEIGHTED_ERROR_NORM_THRESHOLD = 0.030

DEFAULT_SAMPLE_DIR = shadow.DEFAULT_SAMPLE_DIR
DEFAULT_GEOMETRIC_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_open_loop_initializer_dataset_B_sample_0001_moment_convergence_v1"
)
DEFAULT_OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1"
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

WEIGHTED_ERROR_INCREASE_LIMIT = 2
FEATURE_ZERO_CROSSING_LIMIT = 3
FEATURE_SIGN_DEADBANDS = diagnostic30.FEATURE_SIGN_DEADBANDS.copy()
FEATURE_NAMES = diagnostic30.FEATURE_NAMES
STAGNATION_WINDOW_DEFAULT = 15
STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT = 0.005
STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT = 2e-4
STAGNATION_ERROR_RANGE_MAX = 4e-4
STAGNATION_COMMAND_RELATIVE_RANGE_MAX = 0.05
STAGNATION_COMMAND_ABSOLUTE_RANGE_MAX = 2e-5
QUANTIZATION_MAX_UNIQUE_SIGNATURES = 3
QUANTIZATION_MIN_PASSING_CRITERIA = 4


EXTRA_CSV_FIELDS = (
    "signed_centroid_x_error_normalized",
    "absolute_centroid_x_error_normalized",
    "signed_centroid_y_error_normalized",
    "absolute_centroid_y_error_normalized",
    "signed_rho_error",
    "absolute_rho_error",
    "signed_weighted_orientation_error_rad",
    "absolute_weighted_orientation_error_rad",
    "current_principal_angle_deg",
    "desired_principal_angle_deg",
    "absolute_wrapped_c2_yaw_error_deg",
    "relative_raw_area_error_percent",
    "centroid_x_converged",
    "centroid_y_converged",
    "rho_converged",
    "yaw_converged",
    "weighted_error_converged",
    "active_criteria_passed",
    "active_criteria_count",
    "all_active_convergence_criteria_passed",
    "consecutive_convergence_count",
    "feature_crossing_counts",
    "stagnation_type",
    "stagnation_weighted_improvement",
    "stagnation_weighted_error_range",
    "stagnation_command_norm_range",
    "stagnation_unique_segmentation_signatures",
)
CSV_FIELDS = diagnostic30.CSV_FIELDS + EXTRA_CSV_FIELDS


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
        default=STAGNATION_WINDOW_DEFAULT,
    )
    parser.add_argument(
        "--stagnation-relative-improvement",
        type=float,
        default=STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT,
    )
    parser.add_argument(
        "--stagnation-absolute-improvement",
        type=float,
        default=STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT,
    )
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("Convergence v1 intentionally supports only sample_0001")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.geometric_output_dir = args.geometric_output_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not math.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0:
        raise ValueError("--max-joint-step-rad must be positive and finite")
    if args.stagnation_window < 10:
        raise ValueError("--stagnation-window must be at least 10")
    for name in (
        "stagnation_relative_improvement",
        "stagnation_absolute_improvement",
    ):
        value = float(getattr(args, name))
        if not math.isfinite(value) or value <= 0:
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


def convergence_diagnostics(
    state: dict[str, Any],
) -> dict[str, Any]:
    error = np.asarray(state["feature_error"], dtype=float).reshape(4)
    active_mask = np.asarray(
        state["interaction"]["active_feature_mask"], dtype=bool
    ).reshape(4)
    yaw_error_deg = float(state["wrapped_orientation_error_deg"])
    flags = {
        "centroid_x": bool(
            abs(error[0]) <= CENTROID_X_ABS_THRESHOLD_NORMALIZED
        ),
        "centroid_y": bool(
            abs(error[1]) <= CENTROID_Y_ABS_THRESHOLD_NORMALIZED
        ),
        "rho": bool(abs(error[2]) <= RHO_ABS_THRESHOLD),
        "yaw": bool(
            (not active_mask[3])
            or abs(yaw_error_deg) <= WRAPPED_C2_YAW_ABS_THRESHOLD_DEG
        ),
        "weighted_error": bool(
            float(state["weighted_error_norm"])
            <= WEIGHTED_ERROR_NORM_THRESHOLD
        ),
    }
    feature_flags = np.array(
        [flags["centroid_x"], flags["centroid_y"], flags["rho"], flags["yaw"]],
        dtype=bool,
    )
    active_feature_passes = feature_flags[active_mask]
    all_pass = bool(
        flags["weighted_error"]
        and active_feature_passes.size > 0
        and np.all(active_feature_passes)
    )
    return {
        "flags": flags,
        "active_mask": active_mask.tolist(),
        "active_criteria_passed": int(np.sum(active_feature_passes))
        + int(flags["weighted_error"]),
        "active_criteria_count": int(active_feature_passes.size) + 1,
        "all_pass": all_pass,
    }


def populate_convergence_row(
    row: dict[str, Any],
    state: dict[str, Any],
    desired_moments: dict[str, Any],
    convergence: dict[str, Any],
    consecutive_count: int,
) -> None:
    diagnostic30.populate_observation_row(row, state, desired_moments)
    error = np.asarray(state["feature_error"], dtype=float).reshape(4)
    current_angle = float(state["moments"]["principal_angle_deg"])
    desired_angle = float(desired_moments["principal_angle_deg"])
    yaw_error = float(state["wrapped_orientation_error_deg"])
    relative_area_percent = 100.0 * float(row["relative_raw_area_error"])
    flags = convergence["flags"]
    row.update(
        {
            "signed_centroid_x_error_normalized": error[0],
            "absolute_centroid_x_error_normalized": abs(error[0]),
            "signed_centroid_y_error_normalized": error[1],
            "absolute_centroid_y_error_normalized": abs(error[1]),
            "signed_rho_error": error[2],
            "absolute_rho_error": abs(error[2]),
            "signed_weighted_orientation_error_rad": error[3],
            "absolute_weighted_orientation_error_rad": abs(error[3]),
            "current_principal_angle_deg": current_angle,
            "desired_principal_angle_deg": desired_angle,
            "absolute_wrapped_c2_yaw_error_deg": abs(yaw_error),
            "relative_raw_area_error_percent": relative_area_percent,
            "centroid_x_converged": flags["centroid_x"],
            "centroid_y_converged": flags["centroid_y"],
            "rho_converged": flags["rho"],
            "yaw_converged": flags["yaw"],
            "weighted_error_converged": flags["weighted_error"],
            "active_criteria_passed": convergence[
                "active_criteria_passed"
            ],
            "active_criteria_count": convergence["active_criteria_count"],
            "all_active_convergence_criteria_passed": convergence[
                "all_pass"
            ],
            "consecutive_convergence_count": int(consecutive_count),
        }
    )


def feature_signs_outside_convergence(
    state: dict[str, Any],
) -> np.ndarray:
    error = np.asarray(state["feature_error"], dtype=float).reshape(4)
    yaw_rad = math.radians(float(state["wrapped_orientation_error_deg"]))
    values = error.copy()
    values[3] = yaw_rad
    thresholds = np.array(
        [
            CENTROID_X_ABS_THRESHOLD_NORMALIZED,
            CENTROID_Y_ABS_THRESHOLD_NORMALIZED,
            RHO_ABS_THRESHOLD,
            math.radians(WRAPPED_C2_YAW_ABS_THRESHOLD_DEG),
        ],
        dtype=float,
    )
    signs = np.zeros(4, dtype=int)
    signs[values > thresholds] = 1
    signs[values < -thresholds] = -1
    return signs


def segmentation_signature(state: dict[str, Any]) -> tuple[Any, ...]:
    centroid = np.asarray(state["moments"]["centroid_px"], dtype=float)
    return (
        round(float(centroid[0]), 2),
        round(float(centroid[1]), 2),
        round(float(state["moments"]["area_px"]), 1),
        round(float(state["moments"]["principal_angle_deg"]), 2),
    )


def classify_stagnation(
    *,
    states: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    window: int,
    minimum_relative_improvement: float,
    minimum_absolute_improvement: float,
) -> dict[str, Any]:
    result = {
        "stop": False,
        "type": "",
        "weighted_improvement": math.nan,
        "weighted_error_range": math.nan,
        "command_norm_range": math.nan,
        "unique_segmentation_signatures": 0,
    }
    if len(states) < window + 1:
        return result
    state_window = states[-(window + 1) :]
    weighted = np.asarray(
        [state["weighted_error_norm"] for state in state_window], dtype=float
    )
    command_values = [
        float(row["camera_command_norm"])
        for row in rows[-(window + 1) :]
        if row["camera_command_norm"] != ""
    ]
    if len(command_values) < window:
        return result
    command_norms = np.asarray(command_values[-window:], dtype=float)
    improvement = float(weighted[0] - weighted[-1])
    required = max(
        float(minimum_absolute_improvement),
        float(minimum_relative_improvement) * float(weighted[0]),
    )
    error_range = float(np.ptp(weighted))
    command_range = float(np.ptp(command_norms))
    command_scale = max(float(np.mean(np.abs(command_norms))), 1e-12)
    command_stable = bool(
        command_range
        <= max(
            STAGNATION_COMMAND_ABSOLUTE_RANGE_MAX,
            STAGNATION_COMMAND_RELATIVE_RANGE_MAX * command_scale,
        )
    )
    signatures = {
        segmentation_signature(state) for state in state_window
    }
    passing_counts = [
        int(state["convergence"]["active_criteria_passed"])
        for state in state_window
    ]
    no_progress = bool(improvement < required)
    error_stable = bool(error_range <= STAGNATION_ERROR_RANGE_MAX)
    quantized_near_target = bool(
        no_progress
        and len(signatures) <= QUANTIZATION_MAX_UNIQUE_SIGNATURES
        and max(passing_counts) >= QUANTIZATION_MIN_PASSING_CRITERIA
    )
    true_controller_stagnation = bool(
        no_progress and error_stable and command_stable
    )
    stagnation_type = ""
    if quantized_near_target:
        stagnation_type = "segmentation_quantization_near_target"
    elif true_controller_stagnation:
        stagnation_type = "true_controller_stagnation"
    result.update(
        {
            "stop": bool(stagnation_type),
            "type": stagnation_type,
            "weighted_improvement": improvement,
            "weighted_error_range": error_range,
            "command_norm_range": command_range,
            "unique_segmentation_signatures": len(signatures),
            "required_weighted_improvement": required,
            "command_stable": command_stable,
            "error_stable": error_stable,
            "quantized_near_target": quantized_near_target,
        }
    )
    return result


def limiting_feature_summary(
    initial_state: dict[str, Any] | None,
    final_state: dict[str, Any] | None,
) -> dict[str, Any]:
    if initial_state is None or final_state is None:
        return {
            "limiting_feature": "not_available",
            "active_feature_mask": None,
            "final_to_initial_absolute_error_ratios": None,
        }
    initial = np.abs(np.asarray(initial_state["feature_error"], dtype=float))
    final = np.abs(np.asarray(final_state["feature_error"], dtype=float))
    active = np.asarray(
        final_state["interaction"]["active_feature_mask"], dtype=bool
    )
    ratios = final / np.maximum(initial, FEATURE_SIGN_DEADBANDS)
    active_indices = np.flatnonzero(active)
    if not active_indices.size:
        limiting = "not_available"
    else:
        limiting_index = int(
            active_indices[np.argmax(ratios[active_indices])]
        )
        limiting = FEATURE_NAMES[limiting_index]
    return {
        "limiting_feature": limiting,
        "active_feature_mask": active.tolist(),
        "final_to_initial_absolute_error_ratios": ratios.tolist(),
    }


def termination_category(stop_reason: str) -> str:
    if stop_reason == "converged_five_consecutive_observations":
        return "convergence"
    if stop_reason in {
        "true_controller_stagnation",
        "segmentation_quantization_near_target",
    }:
        return "stagnation"
    if stop_reason == HARD_LIMIT_STOP_REASON:
        return "hard_limit"
    return "safety_or_diagnostic_stop"


def run_live_convergence(
    args: argparse.Namespace,
    selected_json: Path,
    live_runtime_context: dict[str, Any] | None = None,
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
    dimensions = tuple(float(v) for v in metadata["object_dimensions_m"])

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

    if live_runtime_context is None:
        print("[convergence] opening scene")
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
    else:
        if not bool(live_runtime_context.get("a6_terminal_state_preserved")):
            raise RuntimeError("continuous handoff lacks a preserved A6 terminal state")
        world = live_runtime_context["world"]
        robot = live_runtime_context["robot"]
        object_geometry = live_runtime_context["object_geometry"]
        print("[convergence] reusing A6 World/robot in continuous live session")

    rows: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    update_count = 0
    consecutive_converged = 0
    maximum_consecutive_converged = 0
    convergence_iteration: int | None = None
    stop_reason = HARD_LIMIT_STOP_REASON
    weighted_increase_streak = 0
    feature_crossing_counts = np.zeros(4, dtype=int)
    oscillating_features: list[str] = []
    previous_feature_signs: np.ndarray | None = None
    previous_command: np.ndarray | None = None
    command_norm_history: list[float] = []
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
            "geometric_initializer_plus_analytical_moment_ibvs_4d_"
            "convergence_sample_0001_v1"
        ),
        "sample_id": SAMPLE_ID,
        "maximum_controller_updates": MAX_CONTROLLER_UPDATES,
        "maximum_observations": MAX_OBSERVATIONS,
        "success": False,
        "handoff_mode": (
            "continuous_same_live_session"
            if live_runtime_context is not None
            else "historical_reset_replay"
        ),
        "no_endpoint_replay": live_runtime_context is not None,
    }

    try:
        if live_runtime_context is None:
            replay.settle_to_joint_pose(
                world,
                robot,
                q_current_original,
                "moment_convergence_current_pose_reference",
                n_fallback_apply=1600,
                n_settle=180,
            )
            replay.settle_to_joint_pose(
                world,
                robot,
                q_geometric,
                "moment_convergence_geometric_handoff",
                n_fallback_apply=1800,
                n_settle=220,
            )
        else:
            continuous_q = learned.get_actual_q6(robot).copy()
            continuous_error = float(np.max(np.abs(continuous_q - q_geometric)))
            if continuous_error > 1e-3:
                raise RuntimeError(
                    "continuous A6-to-local joint-state continuity exceeds 1e-3 rad"
                )
            summary["continuous_handoff_joint_validation"] = {
                "actual_q_rad": continuous_q,
                "a6_terminal_q_rad": q_geometric,
                "max_abs_difference_rad": continuous_error,
                "command_or_replay_applied": False,
            }
        current_q = learned.get_actual_q6(robot).copy()

        for observation_index in range(MAX_OBSERVATIONS):
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError(
                    f"{MAX_CONTROLLER_UPDATES}-update bound was violated"
                )
            label = f"moment_convergence_iter_{observation_index:03d}"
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
                state["actual_q"] = learned.get_actual_q6(robot).copy()
                state["observation_index"] = observation_index
                state["convergence"] = convergence_diagnostics(state)
                if state["convergence"]["all_pass"]:
                    consecutive_converged += 1
                else:
                    consecutive_converged = 0
                maximum_consecutive_converged = max(
                    maximum_consecutive_converged,
                    consecutive_converged,
                )
                populate_convergence_row(
                    row,
                    state,
                    desired_moments,
                    state["convergence"],
                    consecutive_converged,
                )
                states.append(state)
            except Exception as capture_exc:
                row["capture_failure"] = (
                    f"{type(capture_exc).__name__}: {capture_exc}"
                )
                row["safety_result"] = False
                stop_reason = "invalid_or_failed_rgbd_extraction"
                row["stop_reason"] = stop_reason
                break

            initial_observation_gate = getattr(
                args, "initial_observation_gate", None
            )
            if observation_index == 0 and initial_observation_gate is not None:
                gate_result = initial_observation_gate(state, row)
                summary["initial_observation_gate"] = gate_result
                if not bool(gate_result.get("admitted", False)):
                    stop_reason = "phase2_local_entry_rejected"
                    row["stop_reason"] = stop_reason
                    break

            if state["safety"]["safety_ok"] and (
                state["weighted_error_norm"] < best_error
            ):
                best_error = float(state["weighted_error_norm"])
                best_q = state["actual_q"].copy()
                best_index = int(observation_index)

            current_signs = feature_signs_outside_convergence(state)
            if previous_feature_signs is not None:
                crossings = (
                    (previous_feature_signs != 0)
                    & (current_signs != 0)
                    & (previous_feature_signs != current_signs)
                )
                feature_crossing_counts += crossings.astype(int)
                previous_feature_signs = np.where(
                    current_signs != 0,
                    current_signs,
                    previous_feature_signs,
                )
            else:
                previous_feature_signs = current_signs.copy()
            oscillating_indices = np.flatnonzero(
                feature_crossing_counts >= FEATURE_ZERO_CROSSING_LIMIT
            )
            oscillating_features = [
                FEATURE_NAMES[int(i)] for i in oscillating_indices
            ]
            row["feature_crossing_counts"] = diagnostic30.compact(
                dict(zip(FEATURE_NAMES, feature_crossing_counts.tolist()))
            )
            row["oscillating_feature"] = (
                oscillating_features[0] if oscillating_features else ""
            )

            if observation_index > 0:
                before_error = float(states[-2]["weighted_error_norm"])
                after_error = float(state["weighted_error_norm"])
                weighted_increased = bool(after_error > before_error)
                weighted_increase_streak = (
                    weighted_increase_streak + 1
                    if weighted_increased
                    else 0
                )
                command_row = rows[observation_index - 1]
                command_row["weighted_error_increased"] = weighted_increased
                command_row["weighted_error_increase_streak"] = (
                    weighted_increase_streak
                )
                individual = one_step.individual_error_diagnostics(
                    states[-2], state
                )
                if not state["safety"]["safety_ok"]:
                    stop_reason = "state_safety_failure"
                elif weighted_increase_streak >= WEIGHTED_ERROR_INCREASE_LIMIT:
                    stop_reason = (
                        "two_consecutive_weighted_error_increases"
                    )
                elif (
                    after_error
                    > IMMEDIATE_DIVERGENCE_FACTOR
                    * states[0]["weighted_error_norm"]
                ):
                    stop_reason = "immediate_clear_divergence"
                elif individual["any_severe_worsening"]:
                    stop_reason = "severe_individual_feature_worsening"
                elif oscillating_features:
                    stop_reason = (
                        "repeated_feature_oscillation_"
                        + oscillating_features[0]
                    )
                if stop_reason != HARD_LIMIT_STOP_REASON:
                    row["stop_reason"] = stop_reason
                    break

            if not state["safety"]["safety_ok"]:
                stop_reason = "state_safety_failure"
                row["stop_reason"] = stop_reason
                break

            if (
                consecutive_converged
                >= REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS
            ):
                convergence_iteration = observation_index
                stop_reason = "converged_five_consecutive_observations"
                row["stop_reason"] = stop_reason
                break

            stagnation = classify_stagnation(
                states=states,
                rows=rows,
                window=args.stagnation_window,
                minimum_relative_improvement=(
                    args.stagnation_relative_improvement
                ),
                minimum_absolute_improvement=(
                    args.stagnation_absolute_improvement
                ),
            )
            row["stagnation_type"] = stagnation["type"]
            row["stagnation_weighted_improvement"] = stagnation[
                "weighted_improvement"
            ]
            row["stagnation_weighted_error_range"] = stagnation[
                "weighted_error_range"
            ]
            row["stagnation_command_norm_range"] = stagnation[
                "command_norm_range"
            ]
            row["stagnation_unique_segmentation_signatures"] = stagnation[
                "unique_segmentation_signatures"
            ]
            if stagnation["stop"]:
                stop_reason = str(stagnation["type"])
                row["stop_reason"] = stop_reason
                break

            if update_count >= MAX_CONTROLLER_UPDATES:
                stop_reason = HARD_LIMIT_STOP_REASON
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
            singular = np.linalg.svd(jacobian, compute_uv=False)
            jacobian_rank = int(np.sum(singular > 1e-9))
            jacobian_condition = (
                float(singular[0] / singular[-1])
                if singular[-1] > 1e-9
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
            command_norm = float(np.linalg.norm(camera_command))
            command_norm_history.append(command_norm)
            row.update(
                {
                    "camera_vx": camera_command[0],
                    "camera_vy": camera_command[1],
                    "camera_vz": camera_command[2],
                    "camera_wz": camera_command[3],
                    "camera_command_norm": command_norm,
                    "raw_dq": diagnostic30.compact(mapping["dq_raw"]),
                    "limited_dq": diagnostic30.compact(
                        mapping["dq_scaled_proposed"]
                    ),
                    "robot_jacobian_rank": jacobian_rank,
                    "robot_jacobian_condition": jacobian_condition,
                    "robot_jacobian_singular_values": diagnostic30.compact(
                        singular
                    ),
                    "clipping_occurred": mapping[
                        "clipping_would_occur"
                    ],
                    "clipping_ratio": clipping_ratio,
                    "predicted_achieved_twist": diagnostic30.compact(
                        mapping["predicted_achieved_world_twist"]
                    ),
                    "twist_residual": diagnostic30.compact(
                        mapping["commanded_vs_predicted_twist_residual"]
                    ),
                    "twist_residual_norm": mapping[
                        "commanded_vs_predicted_twist_residual_norm"
                    ],
                    "command_cosine_to_previous": command_cosine,
                    "strong_command_sign_oscillation": bool(
                        math.isfinite(command_cosine)
                        and command_cosine
                        < STRONG_COMMAND_REVERSAL_COSINE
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

            requested_q = current_q + np.asarray(
                mapping["dq_scaled_proposed"], dtype=float
            )
            row["requested_q_after_update"] = diagnostic30.compact(
                requested_q
            )
            row["update_applied_from_observation"] = True
            update_count += 1
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError(
                    "Attempted more than "
                    f"{MAX_CONTROLLER_UPDATES} updates"
                )
            replay.settle_to_joint_pose(
                world,
                robot,
                requested_q,
                f"moment_convergence_update_{update_count:03d}_applied",
                n_fallback_apply=900,
                n_settle=ITER_SETTLE_STEPS,
                fallback_only_if_needed=True,
            )
            current_q = learned.get_actual_q6(robot).copy()
            row["achieved_q_after_update"] = diagnostic30.compact(current_q)
            previous_command = camera_command.copy()

        if best_q is None and stop_reason == HARD_LIMIT_STOP_REASON:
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
                    "moment_convergence_best_state_restored",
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
                "moment_convergence_restore_original_current_finally",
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
        final_convergence = (
            final_state["convergence"] if final_state is not None else None
        )
        crossed_target_features = [
            FEATURE_NAMES[index]
            for index, count in enumerate(feature_crossing_counts)
            if count > 0
        ]
        limiting = limiting_feature_summary(initial_state, final_state)
        command_norm_approached_zero = (
            None
            if not command_norm_history
            else bool(
                command_norm_history[-1]
                <= max(1e-4, 0.10 * command_norm_history[0])
            )
        )
        converged = bool(
            stop_reason == "converged_five_consecutive_observations"
            and convergence_iteration is not None
        )
        success = bool(
            converged
            and best_restored
            and original_restored
            and final_state is not None
            and final_state["safety"]["safety_ok"]
        )

        def metrics(state: dict[str, Any] | None) -> dict[str, Any] | None:
            if state is None:
                return None
            error = np.asarray(state["feature_error"], dtype=float)
            return {
                "observation_index": state["observation_index"],
                "current_feature_vector": state["current_feature_vector"],
                "desired_feature_vector": state["desired_feature_vector"],
                "signed_feature_error": error,
                "absolute_feature_error": np.abs(error),
                "centroid_error_normalized_xy": error[:2],
                "centroid_error_px_xy": state["centroid_error_px"],
                "centroid_error_norm_px": state["centroid_error_norm_px"],
                "raw_area_px": state["moments"]["area_px"],
                "desired_raw_area_px": desired_moments["area_px"],
                "relative_raw_area_error_percent": 100.0
                * (
                    float(state["moments"]["area_px"])
                    - float(desired_moments["area_px"])
                )
                / float(desired_moments["area_px"]),
                "rho": state["moments"]["inverse_sqrt_area"],
                "rho_desired": desired_moments["inverse_sqrt_area"],
                "signed_rho_error": state["inverse_sqrt_area_error"],
                "wrapped_c2_yaw_error_deg": state[
                    "wrapped_orientation_error_deg"
                ],
                "weighted_error_norm": state["weighted_error_norm"],
                "convergence": state["convergence"],
                "safety": state["safety"],
            }

        final_metrics = metrics(final_state)
        summary.update(
            {
                "controller_updates_applied": update_count,
                "observation_count": len(states),
                "stop_reason": stop_reason,
                "termination_category": termination_category(stop_reason),
                "converged_accurately": converged,
                "convergence_iteration": convergence_iteration,
                "required_consecutive_passing_observations": (
                    REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS
                ),
                "final_consecutive_passing_observations": (
                    consecutive_converged
                ),
                "maximum_consecutive_passing_observations": (
                    maximum_consecutive_converged
                ),
                "provisional_convergence_thresholds": {
                    "centroid_x_abs_normalized": (
                        CENTROID_X_ABS_THRESHOLD_NORMALIZED
                    ),
                    "centroid_y_abs_normalized": (
                        CENTROID_Y_ABS_THRESHOLD_NORMALIZED
                    ),
                    "rho_abs": RHO_ABS_THRESHOLD,
                    "wrapped_c2_yaw_abs_deg": (
                        WRAPPED_C2_YAW_ABS_THRESHOLD_DEG
                    ),
                    "weighted_error_norm": (
                        WEIGHTED_ERROR_NORM_THRESHOLD
                    ),
                    "centroid_x_equivalent_px_at_fx": (
                        CENTROID_X_ABS_THRESHOLD_NORMALIZED
                        * float(intrinsics["fx"])
                    ),
                    "centroid_y_equivalent_px_at_fy": (
                        CENTROID_Y_ABS_THRESHOLD_NORMALIZED
                        * float(intrinsics["fy"])
                    ),
                },
                "initial_metrics": metrics(initial_state),
                "best_metrics": metrics(best_state),
                "final_metrics": final_metrics,
                "best_iteration_index": best_index,
                "limiting_feature": limiting["limiting_feature"],
                "active_feature_mask": limiting["active_feature_mask"],
                "final_to_initial_absolute_error_ratios": limiting[
                    "final_to_initial_absolute_error_ratios"
                ],
                "oscillation_detected": bool(oscillating_features),
                "oscillating_features": oscillating_features,
                "feature_overshoot_detected": bool(
                    crossed_target_features
                ),
                "features_crossed_target": crossed_target_features,
                "feature_zero_crossing_counts": dict(
                    zip(FEATURE_NAMES, feature_crossing_counts.tolist())
                ),
                "command_norm_initial": (
                    command_norm_history[0]
                    if command_norm_history
                    else None
                ),
                "command_norm_final_computed": (
                    command_norm_history[-1]
                    if command_norm_history
                    else None
                ),
                "command_norm_approached_zero": (
                    command_norm_approached_zero
                ),
                "answers": {
                    "did_sample_0001_converge_accurately": converged,
                    "convergence_iteration": convergence_iteration,
                    "final_errors_interpretable": final_metrics,
                    "did_any_feature_oscillate_or_overshoot": bool(
                        oscillating_features or crossed_target_features
                    ),
                    "oscillating_features": oscillating_features,
                    "features_crossed_target": crossed_target_features,
                    "did_command_norm_approach_zero": (
                        command_norm_approached_zero
                    ),
                    "termination_category": termination_category(
                        stop_reason
                    ),
                },
                "best_state_restoration_succeeded": best_restored,
                "best_state_restoration": best_restoration,
                "original_current_restoration_succeeded": original_restored,
                "original_current_restoration": original_restoration,
                "success": success,
                "success_classification": (
                    "converged_with_required_consecutive_observations"
                    if success
                    else f"not_converged_{stop_reason}"
                ),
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
                    "robot_jacobian_max_condition": (
                        ROBOT_JACOBIAN_MAX_CONDITION
                    ),
                    "minimum_clipping_ratio": MIN_CLIPPING_RATIO,
                    "strong_command_reversal_cosine": (
                        STRONG_COMMAND_REVERSAL_COSINE
                    ),
                    "weighted_error_increase_limit": (
                        WEIGHTED_ERROR_INCREASE_LIMIT
                    ),
                    "feature_zero_crossing_limit": (
                        FEATURE_ZERO_CROSSING_LIMIT
                    ),
                    "stagnation_window": args.stagnation_window,
                    "stagnation_relative_improvement": (
                        args.stagnation_relative_improvement
                    ),
                    "stagnation_absolute_improvement": (
                        args.stagnation_absolute_improvement
                    ),
                },
                "iteration_csv": str(
                    args.output_dir / "convergence_iteration_log.csv"
                ),
                "summary_json": str(
                    args.output_dir / "convergence_summary.json"
                ),
                "final_convergence_flags": final_convergence,
            }
        )
        with (args.output_dir / "convergence_iteration_log.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (args.output_dir / "convergence_summary.json").write_text(
            json.dumps(
                shadow.to_jsonable(summary),
                indent=2,
                allow_nan=True,
            )
        )
        print("[convergence] updates:", update_count)
        print("[convergence] observations:", len(states))
        print("[convergence] stop reason:", stop_reason)
        print("[convergence] converged:", converged)
        print("[convergence] convergence iteration:", convergence_iteration)
        print("[convergence] limiting feature:", limiting["limiting_feature"])
        print("[convergence] best restoration:", best_restored)
        print("[convergence] original restoration:", original_restored)

    if run_exception is not None:
        raise run_exception
    return summary, 0 if summary["success"] else 2


def main() -> int:
    args = parse_args()
    selected_json = shadow.run_geometric_initializer(args)
    try:
        _summary, return_code = run_live_convergence(args, selected_json)
        return return_code
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
