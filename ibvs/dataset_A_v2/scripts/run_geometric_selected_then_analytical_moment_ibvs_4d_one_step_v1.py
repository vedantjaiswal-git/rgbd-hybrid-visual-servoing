#!/usr/bin/env python3
"""Apply exactly one reduced 4-DOF analytical moment-IBVS update.

Dataset B sample_0001 only. The existing geometric initializer provides the
handoff. One limited joint increment is applied, evaluated, and followed by
restoration of the original current joints.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
from utils.analytical_moment_interaction_matrix import (  # noqa: E402
    build_analytical_moment_interaction_matrix,
)
from utils.moment_ibvs_controller import (  # noqa: E402
    compute_moment_ibvs_command,
    moment_feature_error,
)
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402
from validate_moment_ibvs_on_dataset_B_observations import (  # noqa: E402
    ORIENTATION_ANISOTROPY_THRESHOLD,
    active_feature_vectors,
    fit_inverse_depth_plane,
)


SAMPLE_ID = "sample_0001"
DEFAULT_SAMPLE_DIR = shadow.DEFAULT_SAMPLE_DIR
DEFAULT_GEOMETRIC_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_open_loop_initializer_dataset_B_sample_0001_moment_one_step_v1"
)
DEFAULT_OUTPUT_DIR = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1_sample_0001"
)
GOAL_MARGIN_PX = shadow.GOAL_MARGIN_PX
MOMENT_GAIN = shadow.MOMENT_GAIN
MOMENT_DAMPING = shadow.MOMENT_DAMPING
ITER_SETTLE_STEPS = 30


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
    parser.add_argument(
        "--max-joint-step-rad",
        type=float,
        default=0.008,
    )
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("One-step v1 intentionally supports only sample_0001")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.geometric_output_dir = args.geometric_output_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not math.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.0:
        raise ValueError("--max-joint-step-rad must be positive and finite")
    return args


def plane_normal_from_inverse_depth(
    inverse_depth_plane: tuple[float, float, float],
) -> np.ndarray:
    normal = np.asarray(inverse_depth_plane, dtype=float).reshape(3)
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12 or not math.isfinite(norm):
        raise ValueError("Invalid inverse-depth plane normal")
    return normal / norm


def copy_capture_artifacts(
    output_dir: Path,
    label: str,
    mask_path: Path,
    prefix: str,
) -> dict[str, Path]:
    sources = {
        "rgb": output_dir / f"{label}_rgb.png",
        "depth": output_dir / f"{label}_depth.npy",
        "mask": mask_path,
    }
    destinations = {
        "rgb": output_dir / f"{prefix}_rgb.png",
        "depth": output_dir / f"{prefix}_depth.npy",
        "mask": output_dir / f"{prefix}_mask.png",
    }
    for key, source in sources.items():
        if not source.exists():
            raise FileNotFoundError(source)
        shutil.copy2(source, destinations[key])
    return destinations


def compute_observation_state(
    *,
    label: str,
    features: dict[str, Any],
    output_dir: Path,
    desired_moments: dict[str, Any],
    intrinsics: dict[str, Any],
) -> dict[str, Any]:
    mask_path = Path(features["mask_path"])
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(mask_path)
    mask = (mask > 0).astype(np.uint8) * 255
    depth_path = output_dir / f"{label}_depth.npy"
    depth = np.squeeze(np.load(depth_path)).astype(float)
    moments = compute_moment_visual_features(mask, intrinsics)
    depth_fit = fit_inverse_depth_plane(depth, mask, intrinsics)
    interaction = build_analytical_moment_interaction_matrix(
        moments,
        inverse_depth_plane=depth_fit["inverse_depth_plane"],
        symmetry="c2",
        orientation_mode="anisotropy",
        orientation_anisotropy_threshold=ORIENTATION_ANISOTROPY_THRESHOLD,
    )
    orientation_weight = float(interaction["orientation_reliability"])
    current_vector, desired_vector, orientation_error_deg = (
        active_feature_vectors(
            moments,
            desired_moments,
            orientation_weight,
        )
    )
    feature_error = moment_feature_error(
        current_vector,
        desired_vector,
        symmetry="c2",
        orientation_enabled=bool(interaction["active_feature_mask"][3]),
    )
    margin = shadow.bbox_margin(mask)
    active_count = int(np.sum(interaction["active_feature_mask"]))
    safety = {
        "mask_valid": bool(moments["mask_valid"]),
        "visibility_margin_nonnegative": bool(margin >= 0.0),
        "depth_valid_fraction_at_least_0_90": bool(
            depth_fit["valid_fraction"] >= 0.90
        ),
        "positive_depth": bool(depth_fit["median_depth_m"] > 0.05),
        "interaction_rank_full_for_active_features": bool(
            interaction["rank"] == active_count
        ),
        "interaction_condition_below_100": bool(
            math.isfinite(float(interaction["condition_number"]))
            and float(interaction["condition_number"]) < 100.0
        ),
    }
    safety["safety_ok"] = bool(all(safety.values()))
    return {
        "label": label,
        "features": features,
        "mask_path": mask_path,
        "mask": mask,
        "depth_path": depth_path,
        "moments": moments,
        "depth_fit": depth_fit,
        "plane_normal_camera": plane_normal_from_inverse_depth(
            depth_fit["inverse_depth_plane"]
        ),
        "interaction": interaction,
        "interaction_matrix": np.asarray(
            interaction["interaction_matrix"], dtype=float
        ),
        "current_feature_vector": current_vector,
        "desired_feature_vector": desired_vector,
        "feature_error": feature_error,
        "weighted_error_norm": float(np.linalg.norm(feature_error)),
        "centroid_error_px": (
            np.asarray(moments["centroid_px"], dtype=float)
            - np.asarray(desired_moments["centroid_px"], dtype=float)
        ),
        "centroid_error_norm_px": float(
            np.linalg.norm(
                np.asarray(moments["centroid_px"], dtype=float)
                - np.asarray(desired_moments["centroid_px"], dtype=float)
            )
        ),
        "inverse_sqrt_area_error": float(
            moments["inverse_sqrt_area"]
            - desired_moments["inverse_sqrt_area"]
        ),
        "wrapped_orientation_error_deg": float(orientation_error_deg),
        "bbox_margin_px": margin,
        "safety": safety,
    }


def individual_error_diagnostics(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    before_error = np.asarray(before["feature_error"], dtype=float)
    after_error = np.asarray(after["feature_error"], dtype=float)
    names = (
        "centroid_x_normalized",
        "centroid_y_normalized",
        "inverse_sqrt_area",
        "weighted_orientation_rad",
    )
    severe_additive_tolerances = np.array(
        [0.02, 0.02, 0.50, math.radians(5.0)],
        dtype=float,
    )
    result: dict[str, Any] = {}
    severe_flags = []
    for index, name in enumerate(names):
        before_abs = abs(float(before_error[index]))
        after_abs = abs(float(after_error[index]))
        improved = bool(after_abs < before_abs)
        severe_limit = before_abs + max(
            0.5 * before_abs,
            float(severe_additive_tolerances[index]),
        )
        severe_worsening = bool(after_abs > severe_limit)
        severe_flags.append(severe_worsening)
        result[name] = {
            "before_abs": before_abs,
            "after_abs": after_abs,
            "change_after_minus_before": after_abs - before_abs,
            "improved": improved,
            "severe_worsening_limit": severe_limit,
            "severe_worsening": severe_worsening,
        }
    result["any_severe_worsening"] = bool(any(severe_flags))
    return result


def run_live_one_step(
    args: argparse.Namespace,
    selected_json: Path,
) -> tuple[dict[str, Any], int]:
    # Importing the geometry-adaptive runner starts the Isaac SimulationApp.
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned = geometry.learned
    replay = geometry.replay
    v8 = geometry.v8
    base = geometry.base
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    selected_payload = json.loads(selected_json.read_text())
    q_geometric = shadow.parse_q_candidate(selected_payload)
    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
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

    print("[one-step] opening scene")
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

    summary: dict[str, Any] = {
        "pipeline": (
            "geometric_initializer_plus_one_commanded_"
            "analytical_moment_ibvs_4d_update_v1"
        ),
        "sample_id": SAMPLE_ID,
        "controller_update_count": 0,
        "restoration_attempted": False,
        "restoration_succeeded": False,
        "success": False,
    }
    run_exception: BaseException | None = None
    try:
        replay.settle_to_joint_pose(
            world,
            robot,
            q_current,
            "moment_one_step_current_pose_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        replay.settle_to_joint_pose(
            world,
            robot,
            q_geometric,
            "moment_one_step_geometric_handoff",
            n_fallback_apply=1800,
            n_settle=220,
        )

        before_features = v8.capture_features_with_moments(
            "moment_one_step_before",
            args.output_dir,
            goal_legacy_features,
        )
        before = compute_observation_state(
            label="moment_one_step_before",
            features=before_features,
            output_dir=args.output_dir,
            desired_moments=desired_moments,
            intrinsics=intrinsics,
        )
        before_paths = copy_capture_artifacts(
            args.output_dir,
            "moment_one_step_before",
            before["mask_path"],
            "before",
        )
        shadow.draw_shadow_overlay(
            before_paths["rgb"],
            args.output_dir / "before_overlay.png",
            before["moments"],
            desired_moments,
            before["mask"],
        )

        moment_control = compute_moment_ibvs_command(
            before["current_feature_vector"],
            before["desired_feature_vector"],
            before["interaction_matrix"],
            symmetry="c2",
            orientation_enabled=bool(
                before["interaction"]["active_feature_mask"][3]
            ),
            orientation_reliability=1.0,
            gain=MOMENT_GAIN,
            damping=MOMENT_DAMPING,
            embed_six_dof=True,
        )
        camera_twist = np.asarray(
            moment_control["camera_twist_vx_vy_vz_wx_wy_wz"],
            dtype=float,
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
        requested_q_before = learned.get_actual_q6(robot).copy()
        requested_q_after = requested_q_before + np.asarray(
            mapping["dq_scaled_proposed"], dtype=float
        )

        # The sole controller update in this runner.
        summary["controller_update_count"] = 1
        update_settle = replay.settle_to_joint_pose(
            world,
            robot,
            requested_q_after,
            "moment_one_step_update_applied",
            n_fallback_apply=900,
            n_settle=ITER_SETTLE_STEPS,
            fallback_only_if_needed=True,
        )
        achieved_q_after = learned.get_actual_q6(robot).copy()

        after_features = v8.capture_features_with_moments(
            "moment_one_step_after",
            args.output_dir,
            goal_legacy_features,
        )
        after = compute_observation_state(
            label="moment_one_step_after",
            features=after_features,
            output_dir=args.output_dir,
            desired_moments=desired_moments,
            intrinsics=intrinsics,
        )
        after_paths = copy_capture_artifacts(
            args.output_dir,
            "moment_one_step_after",
            after["mask_path"],
            "after",
        )
        shadow.draw_shadow_overlay(
            after_paths["rgb"],
            args.output_dir / "after_overlay.png",
            after["moments"],
            desired_moments,
            after["mask"],
        )

        individual = individual_error_diagnostics(before, after)
        weighted_error_change = float(
            after["weighted_error_norm"] - before["weighted_error_norm"]
        )
        weighted_error_improved = bool(weighted_error_change < 0.0)
        pre_restore_success = bool(
            weighted_error_improved
            and before["safety"]["safety_ok"]
            and after["safety"]["safety_ok"]
            and not individual["any_severe_worsening"]
            and summary["controller_update_count"] == 1
        )

        np.savez(
            args.output_dir / "one_step_matrices_and_commands.npz",
            interaction_matrix_before=before["interaction_matrix"],
            interaction_matrix_after=after["interaction_matrix"],
            camera_twist=camera_twist,
            dq_raw=np.asarray(mapping["dq_raw"], dtype=float),
            dq_limited=np.asarray(
                mapping["dq_scaled_proposed"], dtype=float
            ),
            robot_jacobian=jacobian,
            requested_q_before=requested_q_before,
            requested_q_after=requested_q_after,
            achieved_q_after=achieved_q_after,
        )
        summary.update(
            {
                "selected_candidate_json": str(selected_json),
                "selected_candidate": selected_payload,
                "runtime_object_geometry": object_geometry,
                "goal_record": goal_record,
                "goal_quad_uv": goal_quad,
                "desired_moment_features": desired_moments,
                "q_current_original": q_current,
                "q_geometric": q_geometric,
                "requested_q_before_update": requested_q_before,
                "requested_q_after_update": requested_q_after,
                "achieved_q_after_update": achieved_q_after,
                "requested_vs_achieved_q_residual": (
                    achieved_q_after - requested_q_after
                ),
                "requested_vs_achieved_q_residual_norm": float(
                    np.linalg.norm(achieved_q_after - requested_q_after)
                ),
                "settle_after_update": update_settle,
                "moment_gain": MOMENT_GAIN,
                "moment_damping": MOMENT_DAMPING,
                "max_joint_step_rad": float(args.max_joint_step_rad),
                "interaction_matrix_before": before["interaction_matrix"],
                "camera_twist": camera_twist,
                "joint_mapping": mapping,
                "robot_jacobian_rank": jacobian_rank,
                "robot_jacobian_condition": jacobian_condition,
                "robot_jacobian_singular_values": jacobian_singular,
                "before": {
                    "feature_vector": before["current_feature_vector"],
                    "desired_feature_vector": before[
                        "desired_feature_vector"
                    ],
                    "feature_error": before["feature_error"],
                    "weighted_error_norm": before["weighted_error_norm"],
                    "centroid_error_px": before["centroid_error_px"],
                    "centroid_error_norm_px": before[
                        "centroid_error_norm_px"
                    ],
                    "inverse_sqrt_area_error": before[
                        "inverse_sqrt_area_error"
                    ],
                    "wrapped_orientation_error_deg": before[
                        "wrapped_orientation_error_deg"
                    ],
                    "plane_normal_camera": before["plane_normal_camera"],
                    "plane_residual_rmse_inverse_m": before["depth_fit"][
                        "plane_residual_rmse_inverse_m"
                    ],
                    "depth_fit": before["depth_fit"],
                    "mask_validity": before["moments"]["mask_validity"],
                    "bbox_margin_px": before["bbox_margin_px"],
                    "interaction_rank": before["interaction"]["rank"],
                    "interaction_condition": before["interaction"][
                        "condition_number"
                    ],
                    "interaction_singular_values": before["interaction"][
                        "singular_values"
                    ],
                    "safety": before["safety"],
                },
                "after": {
                    "feature_vector": after["current_feature_vector"],
                    "desired_feature_vector": after[
                        "desired_feature_vector"
                    ],
                    "feature_error": after["feature_error"],
                    "weighted_error_norm": after["weighted_error_norm"],
                    "centroid_error_px": after["centroid_error_px"],
                    "centroid_error_norm_px": after[
                        "centroid_error_norm_px"
                    ],
                    "inverse_sqrt_area_error": after[
                        "inverse_sqrt_area_error"
                    ],
                    "wrapped_orientation_error_deg": after[
                        "wrapped_orientation_error_deg"
                    ],
                    "plane_normal_camera": after["plane_normal_camera"],
                    "plane_residual_rmse_inverse_m": after["depth_fit"][
                        "plane_residual_rmse_inverse_m"
                    ],
                    "depth_fit": after["depth_fit"],
                    "mask_validity": after["moments"]["mask_validity"],
                    "bbox_margin_px": after["bbox_margin_px"],
                    "interaction_rank": after["interaction"]["rank"],
                    "interaction_condition": after["interaction"][
                        "condition_number"
                    ],
                    "interaction_singular_values": after["interaction"][
                        "singular_values"
                    ],
                    "safety": after["safety"],
                },
                "changes": {
                    "feature_error_after_minus_before": (
                        after["feature_error"] - before["feature_error"]
                    ),
                    "centroid_error_norm_px_after_minus_before": float(
                        after["centroid_error_norm_px"]
                        - before["centroid_error_norm_px"]
                    ),
                    "inverse_sqrt_area_error_abs_after_minus_before": float(
                        abs(after["inverse_sqrt_area_error"])
                        - abs(before["inverse_sqrt_area_error"])
                    ),
                    "wrapped_yaw_error_abs_deg_after_minus_before": float(
                        abs(after["wrapped_orientation_error_deg"])
                        - abs(before["wrapped_orientation_error_deg"])
                    ),
                    "weighted_error_norm_after_minus_before": (
                        weighted_error_change
                    ),
                    "individual_features": individual,
                    "total_weighted_error_improved": weighted_error_improved,
                },
                "pre_restore_success": pre_restore_success,
                "outputs": {
                    "before_rgb": str(before_paths["rgb"]),
                    "before_depth": str(before_paths["depth"]),
                    "before_mask": str(before_paths["mask"]),
                    "before_overlay": str(
                        args.output_dir / "before_overlay.png"
                    ),
                    "after_rgb": str(after_paths["rgb"]),
                    "after_depth": str(after_paths["depth"]),
                    "after_mask": str(after_paths["mask"]),
                    "after_overlay": str(
                        args.output_dir / "after_overlay.png"
                    ),
                    "matrices_and_commands": str(
                        args.output_dir
                        / "one_step_matrices_and_commands.npz"
                    ),
                    "summary": str(
                        args.output_dir / "one_step_summary.json"
                    ),
                },
            }
        )
    except BaseException as exc:
        run_exception = exc
        summary["failure"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        summary["restoration_attempted"] = True
        try:
            restoration = replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                "moment_one_step_restore_current_joints_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            summary["restoration_succeeded"] = True
            summary["restoration"] = restoration
            summary["restored_q_actual"] = learned.get_actual_q6(robot)
        except Exception as restore_exc:
            summary["restoration_succeeded"] = False
            summary["restoration_failure"] = {
                "type": type(restore_exc).__name__,
                "message": str(restore_exc),
                "traceback": traceback.format_exc(),
            }
        summary["success"] = bool(
            summary.get("pre_restore_success", False)
            and summary["restoration_succeeded"]
            and summary["controller_update_count"] == 1
        )
        summary_path = args.output_dir / "one_step_summary.json"
        summary_path.write_text(
            json.dumps(
                shadow.to_jsonable(summary),
                indent=2,
                allow_nan=True,
            )
        )
        print("[one-step] controller update count:", summary["controller_update_count"])
        print("[one-step] restoration succeeded:", summary["restoration_succeeded"])
        print("[one-step] success:", summary["success"])
        print("[one-step] summary:", summary_path)

    if run_exception is not None:
        raise run_exception
    return summary, 0 if summary["success"] else 2


def main() -> int:
    args = parse_args()
    selected_json = shadow.run_geometric_initializer(args)
    try:
        _summary, return_code = run_live_one_step(args, selected_json)
        return return_code
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
