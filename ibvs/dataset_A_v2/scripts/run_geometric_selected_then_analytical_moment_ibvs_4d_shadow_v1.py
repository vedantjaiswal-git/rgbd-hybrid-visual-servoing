#!/usr/bin/env python3
"""One-state Dataset B shadow evaluation for reduced 4-DOF moment IBVS.

The existing geometric initializer is executed in a separate Isaac process.
This process then applies only its selected handoff pose, captures one RGB-D
observation, computes moment and corner commands, and never applies either
proposed controller update.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
DATASET_B_SCRIPTS = (
    THESIS_WS / "ibvs/dataset_B_fixed_cuboid/scripts"
)
for import_dir in (THIS_DIR, DATASET_B_SCRIPTS):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from utils.analytical_moment_interaction_matrix import (  # noqa: E402
    build_analytical_moment_interaction_matrix,
)
from utils.moment_ibvs_controller import compute_moment_ibvs_command  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402
from utils.numerical_moment_interaction_matrix import (  # noqa: E402
    estimate_numerical_moment_interaction_matrix,
)
from validate_moment_ibvs_on_dataset_B_observations import (  # noqa: E402
    ORIENTATION_ANISOTROPY_THRESHOLD,
    active_feature_vectors,
    cosine_similarity,
    fit_inverse_depth_plane,
    reconstruct_observed_contour_3d,
)


SAMPLE_ID = "sample_0001"
DEFAULT_SAMPLE_DIR = (
    THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4/sample_0001"
)
DEFAULT_GEOMETRIC_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_open_loop_initializer_dataset_B_sample_0001_moment_shadow_v1"
)
DEFAULT_SHADOW_OUTPUT = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1_sample_0001"
)
INITIALIZER_SCRIPT = (
    THIS_DIR / "run_geometric_open_loop_initializer_sample_0001.py"
)
ORIENTATION_JSON = (
    THESIS_WS
    / "ibvs/dataset_A_v2/outputs"
    / "task_coupled_visual_pregrasp_goal_evaluation"
    / "preferred_task_and_visual_goal.json"
)
GOAL_MARGIN_PX = 10
MOMENT_GAIN = 0.06
MOMENT_DAMPING = 0.01
NUMERICAL_TRANSLATION_STEP_M = 0.01
NUMERICAL_ROTATION_STEP_RAD = math.radians(2.0)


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", default=SAMPLE_ID)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument(
        "--geometric-output-dir",
        type=Path,
        default=DEFAULT_GEOMETRIC_OUTPUT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SHADOW_OUTPUT,
    )
    parser.add_argument(
        "--reuse-existing-geometric",
        action="store_true",
        help="Reuse an existing successful selected_candidate_metrics.json.",
    )
    parser.add_argument("--max-joint-step-rad", type=float, default=0.008)
    args = parser.parse_args()
    if str(args.sample_id).strip() != SAMPLE_ID:
        raise ValueError("Shadow v1 intentionally supports only sample_0001")
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.geometric_output_dir = args.geometric_output_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not math.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.0:
        raise ValueError("--max-joint-step-rad must be positive and finite")
    return args


def run_geometric_initializer(args: argparse.Namespace) -> Path:
    selected_json = args.geometric_output_dir / "selected_candidate_metrics.json"
    if args.reuse_existing_geometric:
        if not selected_json.exists():
            raise FileNotFoundError(
                "--reuse-existing-geometric requested but candidate is absent: "
                f"{selected_json}"
            )
        payload = json.loads(selected_json.read_text())
        if not bool(payload.get("handoff_ok", False)):
            raise RuntimeError(f"Existing geometric candidate is not valid: {selected_json}")
        print(f"[shadow] reusing geometric candidate: {selected_json}")
        return selected_json

    if args.geometric_output_dir.exists():
        raise FileExistsError(
            "Refusing to overwrite geometric initializer output. Use a new "
            f"--geometric-output-dir or --reuse-existing-geometric: "
            f"{args.geometric_output_dir}"
        )
    command = [
        sys.executable,
        str(INITIALIZER_SCRIPT),
        "--sample-dir",
        str(args.sample_dir),
        "--output-dir",
        str(args.geometric_output_dir),
    ]
    print("[shadow] launching geometric initializer:")
    print(" ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Geometric initializer failed with return code {result.returncode}"
        )
    if not selected_json.exists():
        raise FileNotFoundError(
            f"Geometric initializer did not produce {selected_json}"
        )
    payload = json.loads(selected_json.read_text())
    if not bool(payload.get("handoff_ok", False)):
        raise RuntimeError("Geometric initializer produced no valid handoff")
    return selected_json


def parse_q_candidate(payload: dict[str, Any]) -> np.ndarray:
    raw = payload["q_candidate_arm_rad"]
    if isinstance(raw, str):
        values = [float(value) for value in raw.replace(",", " ").split()]
    else:
        values = [float(value) for value in raw]
    q = np.asarray(values, dtype=float).reshape(-1)
    if q.size != 6 or not np.all(np.isfinite(q)):
        raise ValueError(f"Invalid selected q candidate: {raw}")
    return q


def bbox_margin(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask > 0)
    if xs.size == 0:
        return math.nan
    height, width = mask.shape
    return float(
        min(
            np.min(xs),
            width - 1 - np.max(xs),
            np.min(ys),
            height - 1 - np.max(ys),
        )
    )


def command_mapping_diagnostics(
    learned: Any,
    v8: Any,
    robot: Any,
    camera_twist_cv: np.ndarray,
    max_joint_step_rad: float,
    *,
    jacobian: np.ndarray,
    camera_rotation_world: np.ndarray,
) -> dict[str, Any]:
    twist = np.asarray(camera_twist_cv, dtype=float).reshape(6)
    axis_map = np.diag([-1.0, 1.0, -1.0])
    mapped_camera = np.concatenate(
        [axis_map @ twist[:3], axis_map @ twist[3:]]
    )
    world_twist = np.concatenate(
        [
            camera_rotation_world @ mapped_camera[:3],
            camera_rotation_world @ mapped_camera[3:],
        ]
    )
    dq_raw = learned.damped_pinv_ibvs(jacobian, damping=1e-4) @ world_twist
    old_limit = float(learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD)
    learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD = float(max_joint_step_rad)
    try:
        existing_dq, existing_world_twist = (
            learned.compute_dq_from_camera_twist_ibvs(robot, twist)
        )
    finally:
        learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD = old_limit
    dq_scaled = np.asarray(existing_dq, dtype=float)
    existing_world_twist = np.asarray(existing_world_twist, dtype=float)
    if not np.allclose(existing_world_twist, world_twist, atol=1e-10):
        raise RuntimeError(
            "Existing corner-controller twist mapping disagrees with shadow "
            "diagnostic reconstruction"
        )
    if not np.allclose(
        dq_scaled,
        v8.scale_joint_step(dq_raw, max_joint_step_rad),
        atol=1e-10,
    ):
        raise RuntimeError(
            "Existing corner-controller joint step disagrees with shadow "
            "diagnostic reconstruction"
        )
    achieved_world_twist = jacobian @ dq_scaled
    residual = achieved_world_twist - world_twist
    raw_max = float(np.max(np.abs(dq_raw)))
    scaled_max = float(np.max(np.abs(dq_scaled)))
    return {
        "camera_twist_cv": twist,
        "opencv_to_isaac_axis_map": axis_map,
        "camera_twist_isaac": mapped_camera,
        "camera_rotation_world": camera_rotation_world,
        "commanded_world_twist": world_twist,
        "robot_jacobian": jacobian,
        "dq_raw": dq_raw,
        "dq_scaled_proposed": dq_scaled,
        "joint_mapping_source": (
            "existing_corrected_corner_ibvs_compute_dq_from_camera_twist_ibvs"
        ),
        "joint_step_limit_rad": float(max_joint_step_rad),
        "clipping_would_occur": bool(raw_max > max_joint_step_rad + 1e-12),
        "raw_dq_max_abs_rad": raw_max,
        "scaled_dq_max_abs_rad": scaled_max,
        "predicted_achieved_world_twist": achieved_world_twist,
        "commanded_vs_predicted_twist_residual": residual,
        "commanded_vs_predicted_twist_residual_norm": float(
            np.linalg.norm(residual)
        ),
        "proposed_update_applied": False,
    }


def draw_shadow_overlay(
    rgb_path: Path,
    output_path: Path,
    current: dict[str, Any],
    desired: dict[str, Any],
    mask: np.ndarray,
) -> None:
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(rgb_path)
    tint = np.zeros_like(image)
    tint[:, :, 1] = 255
    alpha = (mask > 0).astype(np.float32)[..., None] * 0.25
    output = (image * (1.0 - alpha) + tint * alpha).astype(np.uint8)

    def draw_axis(
        centroid: list[float],
        angle_deg: float,
        color: tuple[int, int, int],
        label: str,
    ) -> None:
        center = np.asarray(centroid, dtype=float)
        angle = math.radians(float(angle_deg))
        direction = np.array([math.cos(angle), math.sin(angle)])
        p0 = tuple(np.round(center - 65.0 * direction).astype(int))
        p1 = tuple(np.round(center + 65.0 * direction).astype(int))
        c = tuple(np.round(center).astype(int))
        cv2.line(output, p0, p1, color, 3, cv2.LINE_AA)
        cv2.circle(output, c, 7, color, -1, cv2.LINE_AA)
        cv2.putText(
            output,
            label,
            (c[0] + 10, c[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    draw_axis(
        current["centroid_px"],
        current["principal_angle_deg"],
        (0, 255, 255),
        "current",
    )
    draw_axis(
        desired["centroid_px"],
        desired["principal_angle_deg"],
        (255, 0, 255),
        "goal",
    )
    if not cv2.imwrite(str(output_path), output):
        raise RuntimeError(f"Failed to write overlay: {output_path}")


def run_live_shadow(
    args: argparse.Namespace,
    selected_json: Path,
) -> dict[str, Any]:
    # Importing the established runner starts its Isaac SimulationApp.
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned = geometry.learned
    replay = geometry.replay
    v8 = geometry.v8
    base = geometry.base
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    selected_payload = json.loads(selected_json.read_text())
    q_geometric = parse_q_candidate(selected_payload)
    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])

    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite shadow output: {args.output_dir}")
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
    metadata_path = args.sample_dir / "metadata.json"
    base.METADATA_PATH = metadata_path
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
        goal_corner_norm,
        goal_mask_path,
        goal_record,
    ) = geometry.build_geometry_adaptive_goal_reference(
        sample_id=SAMPLE_ID,
        output_dir=args.output_dir,
        required_margin_px=GOAL_MARGIN_PX,
        authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
        orientation_json=ORIENTATION_JSON,
        metadata=metadata,
    )
    intrinsics = metadata["camera_intrinsics"]
    desired_moments = compute_moment_visual_features(
        goal_mask_path, intrinsics
    )

    print("[shadow] opening scene")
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

    restored = False
    try:
        replay.settle_to_joint_pose(
            world,
            robot,
            q_current,
            "shadow_current_pose_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        replay.settle_to_joint_pose(
            world,
            robot,
            q_geometric,
            "shadow_geometric_handoff",
            n_fallback_apply=1800,
            n_settle=220,
        )
        captured = v8.capture_features_with_moments(
            "shadow_geometric_start",
            args.output_dir,
            goal_legacy_features,
        )
        mask_path = Path(captured["mask_path"])
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)
        mask = (mask > 0).astype(np.uint8) * 255
        depth_path = args.output_dir / "shadow_geometric_start_depth.npy"
        rgb_path = args.output_dir / "shadow_geometric_start_rgb.png"
        depth = np.squeeze(np.load(depth_path)).astype(float)
        current_moments = compute_moment_visual_features(mask, intrinsics)
        depth_fit = fit_inverse_depth_plane(depth, mask, intrinsics)

        analytical = build_analytical_moment_interaction_matrix(
            current_moments,
            inverse_depth_plane=depth_fit["inverse_depth_plane"],
            symmetry="c2",
            orientation_mode="anisotropy",
            orientation_anisotropy_threshold=(
                ORIENTATION_ANISOTROPY_THRESHOLD
            ),
        )
        orientation_weight = float(analytical["orientation_reliability"])
        current_vector, desired_vector, orientation_error_deg = (
            active_feature_vectors(
                current_moments,
                desired_moments,
                orientation_weight,
            )
        )
        L_moment = np.asarray(analytical["interaction_matrix"], dtype=float)
        moment_control = compute_moment_ibvs_command(
            current_vector,
            desired_vector,
            L_moment,
            symmetry="c2",
            orientation_enabled=bool(analytical["active_feature_mask"][3]),
            orientation_reliability=1.0,
            gain=MOMENT_GAIN,
            damping=MOMENT_DAMPING,
            embed_six_dof=True,
        )
        moment_twist = np.asarray(
            moment_control["camera_twist_vx_vy_vz_wx_wy_wz"], dtype=float
        )

        current_quad = learned.extract_quad_from_mask_ibvs(mask)
        aligned_goal_quad, corner_rmse, alignment = (
            learned.align_goal_quad_to_current_ibvs(
                current_quad,
                goal_quad,
                return_diagnostics=True,
            )
        )
        corner_depths, corner_depth_diagnostics = (
            learned.sample_depth_at_uv_ibvs(
                depth, current_quad, mask=mask
            )
        )
        L_corner, e_corner = learned.build_corner_L_and_error_ibvs(
            current_quad, aligned_goal_quad, corner_depths
        )
        corner_twist = (
            -learned.ANALYTICAL_CORNER_LAMBDA
            * np.linalg.pinv(L_corner)
            @ e_corner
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
        moment_mapping = command_mapping_diagnostics(
            learned,
            v8,
            robot,
            moment_twist,
            args.max_joint_step_rad,
            jacobian=jacobian,
            camera_rotation_world=camera_rotation_world,
        )
        corner_mapping = command_mapping_diagnostics(
            learned,
            v8,
            robot,
            corner_twist,
            args.max_joint_step_rad,
            jacobian=jacobian,
            camera_rotation_world=camera_rotation_world,
        )

        numerical_available = False
        numerical_failure = ""
        numerical_velocity = np.full(4, math.nan)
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
                image_width=int(intrinsics["width"]),
                image_height=int(intrinsics["height"]),
                orientation_reference_deg=desired_moments[
                    "principal_angle_deg"
                ],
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
            numerical_control = compute_moment_ibvs_command(
                current_vector,
                desired_vector,
                np.asarray(numerical["interaction_matrix"], dtype=float),
                symmetry="c2",
                orientation_enabled=bool(
                    analytical["active_feature_mask"][3]
                ),
                orientation_reliability=1.0,
                gain=MOMENT_GAIN,
                damping=MOMENT_DAMPING,
            )
            numerical_velocity = np.asarray(
                numerical_control["camera_velocity_vx_vy_vz_wz"],
                dtype=float,
            )
            velocity_cosine = cosine_similarity(
                np.asarray(
                    moment_control["camera_velocity_vx_vy_vz_wz"],
                    dtype=float,
                ),
                numerical_velocity,
            )
            numerical_available = True
        except Exception as exc:
            numerical_failure = f"{type(exc).__name__}: {exc}"

        moment_translation = moment_twist[:3]
        corner_translation = corner_twist[:3]
        translation_cosine = cosine_similarity(
            moment_translation, corner_translation
        )
        yaw_sign_agreement = (
            None
            if abs(moment_twist[5]) <= 1e-12
            or abs(corner_twist[5]) <= 1e-12
            else bool(np.sign(moment_twist[5]) == np.sign(corner_twist[5]))
        )
        margin = bbox_margin(mask)
        active_count = int(np.sum(analytical["active_feature_mask"]))
        energy_derivative = float(
            np.asarray(moment_control["feature_error"])
            @ (
                L_moment
                @ np.asarray(
                    moment_control["camera_velocity_vx_vy_vz_wz"],
                    dtype=float,
                )
            )
        )
        safety = {
            "mask_valid": bool(current_moments["mask_valid"]),
            "visibility_margin_nonnegative": bool(margin >= 0.0),
            "depth_valid_fraction_at_least_0_90": bool(
                depth_fit["valid_fraction"] >= 0.90
            ),
            "positive_depth": bool(depth_fit["median_depth_m"] > 0.05),
            "moment_rank_full_for_active_features": bool(
                analytical["rank"] == active_count
            ),
            "moment_condition_below_100": bool(
                math.isfinite(float(analytical["condition_number"]))
                and float(analytical["condition_number"]) < 100.0
            ),
            "finite_moment_command": bool(np.all(np.isfinite(moment_twist))),
            "predicted_feature_energy_reducing": bool(
                math.isfinite(energy_derivative)
                and energy_derivative < 0.0
            ),
            "proposed_update_applied": False,
        }
        safety["safety_gate_result"] = bool(
            all(
                value
                for key, value in safety.items()
                if key != "proposed_update_applied"
            )
        )

        actual_q = learned.get_actual_q6(robot)
        proposed_q = actual_q + np.asarray(
            moment_mapping["dq_scaled_proposed"], dtype=float
        )
        overlay_path = args.output_dir / "moment_shadow_overlay.png"
        draw_shadow_overlay(
            rgb_path,
            overlay_path,
            current_moments,
            desired_moments,
            mask,
        )
        np.savez(
            args.output_dir / "moment_shadow_matrices.npz",
            moment_interaction_matrix=L_moment,
            corner_interaction_matrix=L_corner,
            robot_jacobian=jacobian,
            camera_rotation_world=camera_rotation_world,
        )
        summary = {
            "pipeline": (
                "geometric_initializer_plus_single_state_"
                "analytical_moment_ibvs_4d_shadow_v1"
            ),
            "sample_id": SAMPLE_ID,
            "shadow_calculation_count": 1,
            "proposed_update_applied": False,
            "selected_candidate_json": str(selected_json),
            "selected_candidate": selected_payload,
            "q_current": q_current,
            "q_geometric": q_geometric,
            "q_actual_at_shadow_state": actual_q,
            "proposed_q_if_applied": proposed_q,
            "runtime_object_geometry": object_geometry,
            "goal_record": goal_record,
            "goal_quad_uv": goal_quad,
            "current_quad_uv": current_quad,
            "aligned_goal_quad_uv": aligned_goal_quad,
            "corner_alignment": alignment,
            "corner_rmse_norm": corner_rmse,
            "corner_depths_m": corner_depths,
            "corner_depth_diagnostics": corner_depth_diagnostics,
            "current_moment_features": current_moments,
            "desired_moment_features": desired_moments,
            "moment_active_current_features": current_vector,
            "moment_active_desired_features": desired_vector,
            "moment_wrapped_orientation_error_deg": orientation_error_deg,
            "depth_fit": depth_fit,
            "moment_interaction": analytical,
            "moment_control": moment_control,
            "corner_control": {
                "interaction_matrix": L_corner,
                "feature_error": e_corner,
                "camera_twist_vx_vy_vz_wx_wy_wz": corner_twist,
                "rank": int(np.linalg.matrix_rank(L_corner, tol=1e-9)),
                "singular_values": np.linalg.svd(
                    L_corner, compute_uv=False
                ),
            },
            "moment_joint_mapping": moment_mapping,
            "corner_joint_mapping": corner_mapping,
            "robot_jacobian_rank": jacobian_rank,
            "robot_jacobian_condition": jacobian_condition,
            "robot_jacobian_singular_values": jacobian_singular,
            "analytical_numerical_comparison": {
                "numerical_reference_available": numerical_available,
                "numerical_reference_failure": numerical_failure,
                "numerical_velocity_vx_vy_vz_wz": numerical_velocity,
                "velocity_cosine_similarity": velocity_cosine,
            },
            "same_state_controller_comparison": {
                "translation_direction_cosine": translation_cosine,
                "yaw_sign_agreement": yaw_sign_agreement,
                "moment_yaw_wz": moment_twist[5],
                "corner_yaw_wz": corner_twist[5],
            },
            "predicted_feature_energy_derivative": energy_derivative,
            "current_bbox_margin_px": margin,
            "safety": safety,
            "outputs": {
                "rgb": str(rgb_path),
                "depth": str(depth_path),
                "mask": str(mask_path),
                "overlay": str(overlay_path),
                "matrices_npz": str(
                    args.output_dir / "moment_shadow_matrices.npz"
                ),
                "summary_json": str(
                    args.output_dir / "moment_shadow_summary.json"
                ),
            },
        }
        summary_path = args.output_dir / "moment_shadow_summary.json"
        summary_path.write_text(
            json.dumps(
                to_jsonable(summary),
                indent=2,
                allow_nan=True,
            )
        )
        print("[shadow] moment camera twist:", moment_twist)
        print("[shadow] corner camera twist:", corner_twist)
        print("[shadow] translation direction cosine:", translation_cosine)
        print("[shadow] yaw sign agreement:", yaw_sign_agreement)
        print(
            "[shadow] robot Jacobian rank/condition:",
            jacobian_rank,
            jacobian_condition,
        )
        print("[shadow] proposed dq:", moment_mapping["dq_scaled_proposed"])
        print(
            "[shadow] clipping would occur:",
            moment_mapping["clipping_would_occur"],
        )
        print("[shadow] safety gate:", safety["safety_gate_result"])
        print("[shadow] proposed update applied: False")
        print("[shadow] summary:", summary_path)
        return summary
    finally:
        print("[shadow] restoring current joints")
        try:
            replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                "shadow_restore_current_joints_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            restored = True
        except Exception:
            traceback.print_exc()
        print(f"[shadow] restored={restored}")


def main() -> int:
    args = parse_args()
    selected_json = run_geometric_initializer(args)
    geometry_module = None
    try:
        summary = run_live_shadow(args, selected_json)
        return 0 if bool(summary["safety"]["safety_gate_result"]) else 2
    finally:
        geometry_module = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1"
        )
        if geometry_module is not None:
            geometry_module.base.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
