#!/usr/bin/env python3
"""Tightly bounded five-update analytical moment-IBVS run.

Dataset B sample_0001 only. At most five controller targets are applied.
Every target is followed by a fresh RGB-D observation, and all exits restore
the best observed state before finally restoring the original current joints.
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

import run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1 as one_step  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.moment_ibvs_controller import compute_moment_ibvs_command  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402


SAMPLE_ID = "sample_0001"
MAX_CONTROLLER_UPDATES = 5
DEFAULT_SAMPLE_DIR = shadow.DEFAULT_SAMPLE_DIR
DEFAULT_GEOMETRIC_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_open_loop_initializer_dataset_B_sample_0001_moment_five_step_v1"
)
DEFAULT_OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_selected_then_analytical_moment_ibvs_4d_five_step_v1_sample_0001"
)
GOAL_MARGIN_PX = shadow.GOAL_MARGIN_PX
MOMENT_GAIN = shadow.MOMENT_GAIN
MOMENT_DAMPING = shadow.MOMENT_DAMPING
ITER_SETTLE_STEPS = one_step.ITER_SETTLE_STEPS
ROBOT_JACOBIAN_MAX_CONDITION = 200.0
MIN_CLIPPING_RATIO = 0.25
STRONG_COMMAND_REVERSAL_COSINE = -0.80
IMMEDIATE_DIVERGENCE_FACTOR = 1.50


CSV_FIELDS = (
    "iteration",
    "state_label",
    "controller_updates_completed",
    "capture_valid",
    "capture_failure",
    "current_features",
    "desired_features",
    "feature_error",
    "centroid_error_u_px",
    "centroid_error_v_px",
    "centroid_error_norm_px",
    "inverse_sqrt_area_error",
    "wrapped_yaw_error_deg",
    "weighted_error_norm",
    "interaction_matrix",
    "interaction_rank",
    "interaction_condition",
    "interaction_singular_values",
    "camera_command_vx_vy_vz_wz",
    "camera_twist_vx_vy_vz_wx_wy_wz",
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
    "plane_normal_camera",
    "plane_residual_rmse_inverse_m",
    "depth_estimate_m",
    "depth_valid_fraction",
    "mask_valid",
    "bbox_margin_px",
    "safety_result",
    "update_applied_from_state",
    "requested_q_after_update",
    "achieved_q_after_update",
    "update_reduced_total_error",
    "individual_feature_improvement",
    "severe_individual_worsening",
    "command_cosine_to_previous",
    "strong_command_oscillation",
    "error_increase_streak_after_update",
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
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("Five-step v1 intentionally supports only sample_0001")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.geometric_output_dir = args.geometric_output_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not math.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.0:
        raise ValueError("--max-joint-step-rad must be positive and finite")
    return args


def empty_csv_row(iteration: int, state_label: str, update_count: int) -> dict[str, Any]:
    row = {field: "" for field in CSV_FIELDS}
    row.update(
        {
            "iteration": int(iteration),
            "state_label": state_label,
            "controller_updates_completed": int(update_count),
            "capture_valid": False,
            "update_applied_from_state": False,
        }
    )
    return row


def populate_state_row(
    row: dict[str, Any],
    state: dict[str, Any],
) -> None:
    centroid = np.asarray(state["centroid_error_px"], dtype=float)
    row.update(
        {
            "capture_valid": True,
            "capture_failure": "",
            "current_features": compact(state["current_feature_vector"]),
            "desired_features": compact(state["desired_feature_vector"]),
            "feature_error": compact(state["feature_error"]),
            "centroid_error_u_px": float(centroid[0]),
            "centroid_error_v_px": float(centroid[1]),
            "centroid_error_norm_px": state["centroid_error_norm_px"],
            "inverse_sqrt_area_error": state["inverse_sqrt_area_error"],
            "wrapped_yaw_error_deg": state["wrapped_orientation_error_deg"],
            "weighted_error_norm": state["weighted_error_norm"],
            "interaction_matrix": compact(state["interaction_matrix"]),
            "interaction_rank": state["interaction"]["rank"],
            "interaction_condition": state["interaction"]["condition_number"],
            "interaction_singular_values": compact(
                state["interaction"]["singular_values"]
            ),
            "plane_normal_camera": compact(state["plane_normal_camera"]),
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


def save_iteration_artifacts(
    *,
    output_dir: Path,
    label: str,
    iteration: int,
    state: dict[str, Any],
    desired_moments: dict[str, Any],
) -> dict[str, Path]:
    prefix = f"iteration_{iteration:03d}"
    paths = one_step.copy_capture_artifacts(
        output_dir,
        label,
        state["mask_path"],
        prefix,
    )
    overlay = output_dir / f"{prefix}_overlay.png"
    shadow.draw_shadow_overlay(
        paths["rgb"],
        overlay,
        state["moments"],
        desired_moments,
        state["mask"],
    )
    return {**paths, "overlay": overlay}


def classify_stop(
    *,
    state: dict[str, Any],
    jacobian_rank: int,
    jacobian_condition: float,
    clipping_ratio: float,
    command_cosine: float,
) -> str | None:
    if not state["moments"]["mask_valid"]:
        return "invalid_mask"
    if not state["safety"]["safety_ok"]:
        return "state_safety_failure"
    if jacobian_rank < 6:
        return "robot_jacobian_rank_loss"
    if (
        not math.isfinite(jacobian_condition)
        or jacobian_condition > ROBOT_JACOBIAN_MAX_CONDITION
    ):
        return "robot_jacobian_condition_unacceptable"
    if not math.isfinite(clipping_ratio) or clipping_ratio < MIN_CLIPPING_RATIO:
        return "excessive_joint_clipping"
    if (
        math.isfinite(command_cosine)
        and command_cosine < STRONG_COMMAND_REVERSAL_COSINE
    ):
        return "strong_command_sign_oscillation"
    return None


def success_classification(
    *,
    update_count: int,
    initial_error: float,
    best_error: float,
    final_state_safe: bool,
    best_restoration_succeeded: bool,
    current_restoration_succeeded: bool,
    stop_reason: str,
) -> tuple[bool, str]:
    if not current_restoration_succeeded:
        return False, "failure_original_current_restoration"
    if not best_restoration_succeeded:
        return False, "failure_best_state_restoration"
    if update_count <= 0:
        return False, f"failure_no_controller_update_{stop_reason}"
    if not final_state_safe:
        return False, f"failure_final_observation_unsafe_{stop_reason}"
    if not best_error < initial_error:
        return False, f"failure_no_weighted_error_improvement_{stop_reason}"
    if stop_reason in {
        "invalid_mask",
        "invalid_or_failed_rgbd_extraction",
        "state_safety_failure",
        "severe_individual_feature_worsening",
        "immediate_clear_divergence",
        "two_consecutive_weighted_error_increases",
        "strong_command_sign_oscillation",
        "excessive_joint_clipping",
        "robot_jacobian_rank_loss",
        "robot_jacobian_condition_unacceptable",
        "no_safe_observed_state",
        "unhandled_exception",
    }:
        return False, f"bounded_run_stopped_safely_{stop_reason}"
    return True, f"successful_bounded_run_{stop_reason}"


def run_live_five_step(
    args: argparse.Namespace,
    selected_json: Path,
) -> tuple[dict[str, Any], int]:
    # Importing the established runner starts its Isaac SimulationApp.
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

    print("[five-step] opening scene")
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
    observed_states: list[dict[str, Any]] = []
    update_count = 0
    stop_reason = "maximum_five_updates_reached"
    increase_streak = 0
    previous_command: np.ndarray | None = None
    best_q: np.ndarray | None = None
    best_state_index: int | None = None
    best_error = math.inf
    best_restoration_succeeded = False
    current_restoration_succeeded = False
    best_restoration: dict[str, Any] | None = None
    original_restoration: dict[str, Any] | None = None
    run_exception: BaseException | None = None
    summary: dict[str, Any] = {
        "pipeline": (
            "geometric_initializer_plus_bounded_five_update_"
            "analytical_moment_ibvs_4d_v1"
        ),
        "sample_id": SAMPLE_ID,
        "maximum_controller_updates": MAX_CONTROLLER_UPDATES,
        "controller_updates_applied": 0,
        "stop_reason": "",
        "success": False,
    }

    try:
        replay.settle_to_joint_pose(
            world,
            robot,
            q_current_original,
            "moment_five_step_current_pose_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        replay.settle_to_joint_pose(
            world,
            robot,
            q_geometric,
            "moment_five_step_geometric_handoff",
            n_fallback_apply=1800,
            n_settle=220,
        )

        current_q = learned.get_actual_q6(robot).copy()
        for state_index in range(MAX_CONTROLLER_UPDATES + 1):
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError("Controller update bound was violated")
            label = f"moment_five_step_iter_{state_index:03d}"
            row = empty_csv_row(state_index, label, update_count)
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
                save_iteration_artifacts(
                    output_dir=args.output_dir,
                    label=label,
                    iteration=state_index,
                    state=state,
                    desired_moments=desired_moments,
                )
                populate_state_row(row, state)
                state["actual_q"] = learned.get_actual_q6(robot).copy()
                state["state_index"] = state_index
                observed_states.append(state)
            except Exception as capture_exc:
                row["capture_failure"] = (
                    f"{type(capture_exc).__name__}: {capture_exc}"
                )
                row["safety_result"] = False
                stop_reason = "invalid_or_failed_rgbd_extraction"
                break

            if state["safety"]["safety_ok"] and (
                state["weighted_error_norm"] < best_error
            ):
                best_error = float(state["weighted_error_norm"])
                best_q = state["actual_q"].copy()
                best_state_index = int(state_index)

            if state_index > 0:
                command_row = rows[state_index - 1]
                before_state = observed_states[-2]
                individual = one_step.individual_error_diagnostics(
                    before_state, state
                )
                reduced = bool(
                    state["weighted_error_norm"]
                    < before_state["weighted_error_norm"]
                )
                if reduced:
                    increase_streak = 0
                else:
                    increase_streak += 1
                command_row["update_reduced_total_error"] = reduced
                command_row["individual_feature_improvement"] = compact(
                    individual
                )
                command_row["severe_individual_worsening"] = individual[
                    "any_severe_worsening"
                ]
                command_row["error_increase_streak_after_update"] = (
                    increase_streak
                )
                if individual["any_severe_worsening"]:
                    stop_reason = "severe_individual_feature_worsening"
                    row["stop_reason"] = stop_reason
                    break
                if (
                    state["weighted_error_norm"]
                    > IMMEDIATE_DIVERGENCE_FACTOR
                    * observed_states[0]["weighted_error_norm"]
                ):
                    stop_reason = "immediate_clear_divergence"
                    row["stop_reason"] = stop_reason
                    break
                if increase_streak >= 2:
                    stop_reason = (
                        "two_consecutive_weighted_error_increases"
                    )
                    row["stop_reason"] = stop_reason
                    break

            if not state["safety"]["safety_ok"]:
                stop_reason = "state_safety_failure"
                row["stop_reason"] = stop_reason
                break

            # The state after the fifth update is evaluated but never commands
            # a sixth update.
            if update_count >= MAX_CONTROLLER_UPDATES:
                stop_reason = "maximum_five_updates_reached"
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
            strong_oscillation = bool(
                math.isfinite(command_cosine)
                and command_cosine < STRONG_COMMAND_REVERSAL_COSINE
            )
            row.update(
                {
                    "camera_command_vx_vy_vz_wz": compact(camera_command),
                    "camera_twist_vx_vy_vz_wx_wy_wz": compact(camera_twist),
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
                    "command_cosine_to_previous": command_cosine,
                    "strong_command_oscillation": strong_oscillation,
                }
            )
            pre_update_stop = classify_stop(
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
            row["update_applied_from_state"] = True
            update_count += 1
            summary["controller_updates_applied"] = update_count
            if update_count > MAX_CONTROLLER_UPDATES:
                raise RuntimeError("Attempted more than five controller updates")
            replay.settle_to_joint_pose(
                world,
                robot,
                requested_q_after,
                f"moment_five_step_update_{update_count:03d}_applied",
                n_fallback_apply=900,
                n_settle=ITER_SETTLE_STEPS,
                fallback_only_if_needed=True,
            )
            current_q = learned.get_actual_q6(robot).copy()
            row["achieved_q_after_update"] = compact(current_q)
            previous_command = camera_command.copy()

            # The next loop pass performs the mandatory post-update capture.
            # Its error is attached back to this command row after capture.
            if update_count >= MAX_CONTROLLER_UPDATES:
                continue

        if best_q is None:
            stop_reason = (
                stop_reason
                if stop_reason != "maximum_five_updates_reached"
                else "no_safe_observed_state"
            )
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
                    "moment_five_step_best_state_restored",
                    n_fallback_apply=1000,
                    n_settle=120,
                )
                best_restoration_succeeded = True
            except Exception:
                best_restoration_succeeded = False
                summary["best_restoration_failure"] = {
                    "traceback": traceback.format_exc()
                }
        try:
            original_restoration = replay.settle_to_joint_pose(
                world,
                robot,
                q_current_original,
                "moment_five_step_restore_original_current_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            current_restoration_succeeded = True
        except Exception as restore_exc:
            current_restoration_succeeded = False
            summary["original_restoration_failure"] = {
                "type": type(restore_exc).__name__,
                "message": str(restore_exc),
                "traceback": traceback.format_exc(),
            }

        if len(observed_states) > 0:
            initial_state = observed_states[0]
            final_state = observed_states[-1]
            final_safe = bool(final_state["safety"]["safety_ok"])
            initial_error = float(initial_state["weighted_error_norm"])
            final_error = float(final_state["weighted_error_norm"])
        else:
            initial_state = final_state = None
            final_safe = False
            initial_error = final_error = math.nan
        finite_best_error = (
            float(best_error) if math.isfinite(best_error) else math.nan
        )
        success, classification = success_classification(
            update_count=update_count,
            initial_error=initial_error,
            best_error=finite_best_error,
            final_state_safe=final_safe,
            best_restoration_succeeded=best_restoration_succeeded,
            current_restoration_succeeded=current_restoration_succeeded,
            stop_reason=stop_reason,
        )
        summary.update(
            {
                "controller_updates_applied": int(update_count),
                "stop_reason": stop_reason,
                "best_iteration_index": best_state_index,
                "initial_feature_error": (
                    initial_state["feature_error"]
                    if initial_state is not None
                    else None
                ),
                "final_feature_error": (
                    final_state["feature_error"]
                    if final_state is not None
                    else None
                ),
                "best_feature_error": (
                    observed_states[best_state_index]["feature_error"]
                    if best_state_index is not None
                    else None
                ),
                "initial_weighted_error_norm": initial_error,
                "final_weighted_error_norm": final_error,
                "best_weighted_error_norm": finite_best_error,
                "per_update_reduced_total_error": [
                    row["update_reduced_total_error"]
                    for row in rows
                    if row["update_applied_from_state"] is True
                ],
                "best_state_restoration_succeeded": (
                    best_restoration_succeeded
                ),
                "best_state_restoration": best_restoration,
                "original_current_restoration_succeeded": (
                    current_restoration_succeeded
                ),
                "original_current_restoration": original_restoration,
                "success": success,
                "success_classification": classification,
                "selected_candidate_json": str(selected_json),
                "selected_candidate": selected_payload,
                "runtime_object_geometry": object_geometry,
                "goal_record": goal_record,
                "goal_quad_uv": goal_quad,
                "desired_moment_features": desired_moments,
                "q_current_original": q_current_original,
                "q_geometric": q_geometric,
                "moment_gain": MOMENT_GAIN,
                "moment_damping": MOMENT_DAMPING,
                "max_joint_step_rad": float(args.max_joint_step_rad),
                "early_stop_thresholds": {
                    "weighted_error_consecutive_increases": 2,
                    "immediate_divergence_factor": (
                        IMMEDIATE_DIVERGENCE_FACTOR
                    ),
                    "strong_command_reversal_cosine": (
                        STRONG_COMMAND_REVERSAL_COSINE
                    ),
                    "minimum_clipping_ratio": MIN_CLIPPING_RATIO,
                    "maximum_robot_jacobian_condition": (
                        ROBOT_JACOBIAN_MAX_CONDITION
                    ),
                },
                "iteration_csv": str(
                    args.output_dir / "five_step_iteration_log.csv"
                ),
                "summary_json": str(
                    args.output_dir / "five_step_summary.json"
                ),
            }
        )
        with (args.output_dir / "five_step_iteration_log.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        (args.output_dir / "five_step_summary.json").write_text(
            json.dumps(
                shadow.to_jsonable(summary),
                indent=2,
                allow_nan=True,
            )
        )
        print("[five-step] updates applied:", update_count)
        print("[five-step] stop reason:", stop_reason)
        print("[five-step] best iteration:", best_state_index)
        print("[five-step] best restoration:", best_restoration_succeeded)
        print("[five-step] original restoration:", current_restoration_succeeded)
        print("[five-step] classification:", classification)

    if run_exception is not None:
        raise run_exception
    return summary, 0 if summary["success"] else 2


def main() -> int:
    args = parse_args()
    selected_json = shadow.run_geometric_initializer(args)
    try:
        _summary, return_code = run_live_five_step(args, selected_json)
        return return_code
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
