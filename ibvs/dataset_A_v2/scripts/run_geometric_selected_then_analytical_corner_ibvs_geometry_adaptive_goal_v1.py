#!/usr/bin/env python3
"""
Run the verified geometric handoff with a geometry-adaptive analytical goal.

This runner reuses the corrected depth-robust analytical corner IBVS
implementation and accepts a Dataset A-v2 sample at runtime.

A sample-specific selected geometric candidate must already exist. No
cross-sample fallback joint configuration is permitted.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_learned_alpha075_then_analytical_corner_ibvs_sample_0001 as learned  # noqa: E402
from utils.geometry_adaptive_visual_goal import (  # noqa: E402
    grasp_coupled_top_T_tcp_orientation,
    solve_visual_goal,
)
from utils.runtime_object_geometry import (  # noqa: E402
    configure_runtime_object_geometry,
)


replay = learned.replay
v8 = learned.v8
base = learned.base

SAMPLE_ID = "sample_0001"
SAMPLE_DIR = learned.SAMPLE_DIR
OUT_ROOT = learned.OUT_ROOT
ROBOT_PATH = learned.ROBOT_PATH

OUTPUT_DIR = OUT_ROOT / "geometric_selected_then_analytical_corner_ibvs_sample_0001"
DEFAULT_OUTPUT_DIR = OUTPUT_DIR
GEOMETRIC_SELECTED_JSON = (
    OUT_ROOT
    / "geometric_open_loop_initializer_sample_0001"
    / "selected_candidate_metrics.json"
)

AUTHORITATIVE_TRANSFORMS_JSONL = (
    OUT_ROOT
    / "geometric_goal_pose_analysis_authoritative_v2_samples_0001_0050"
    / "goal_pose_transforms_authoritative_v2.jsonl"
)
VERIFIED_TCP_ORIENTATION_JSON = (
    OUT_ROOT
    / "task_coupled_visual_pregrasp_goal_evaluation"
    / "preferred_task_and_visual_goal.json"
)
EXACT_BASELINE_OUTPUT_REFERENCE = (
    OUT_ROOT
    / "batch_summaries"
    / "samples_0031_0050_step0008_settle030_condfallback"
)
GEOMETRY_ADAPTIVE_OUTPUT_ROOT = (
    OUT_ROOT / "geometry_adaptive_goal_exact_45of50_baseline"
)
CAMERA_INTRINSICS = {
    "fx": 606.32611084,
    "fy": 606.06768799,
    "cx": 636.87774658,
    "cy": 366.11541748,
}
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
GOAL_SOURCE = "geometry_adaptive_analytical_projection"
GOAL_DEPENDENCY_MODE = "initial_state_only"
SUCCESS_METRIC = "analytical_corner_rmse_norm"
GRASP_GOAL_DIAGNOSTIC_FIELDS = (
    "grasp_goal_definition",
    "gripper_closing_axis",
    "gripper_finger_length_axis",
    "desired_object_long_axis",
    "desired_object_short_axis",
    "desired_long_axis_image_direction",
    "desired_short_axis_image_direction",
    "desired_goal_long_edge_vertical",
    "goal_orientation_source",
)
LEGACY_FIELD_RENAMES = {
    "center_err_px": "legacy_center_err_px",
    "log_area_err": "legacy_log_area_err",
    "corner_rmse_norm": "legacy_corner_rmse_norm",
    "theta_moment_error_deg": "legacy_theta_moment_error_deg",
}


KNOWN_LEARNED_ALPHA075_RESULT = {
    "pipeline": "learned_alpha075_plus_analytical_corner_ibvs",
    "start_legacy_center_err_px": 204.69,
    "start_area_px": 46189.0,
    "start_legacy_corner_rmse_norm": 0.36374,
    "start_L_cond": 75.0,
    "final_legacy_center_err_px": 13.00,
    "final_area_px": 101156.5,
    "final_legacy_corner_rmse_norm": 0.02480,
    "final_L_rank": 6,
    "final_L_cond": 11.9,
}

KNOWN_DIRECT_ANALYTICAL_RESULT = {
    "pipeline": "direct_analytical_corner_ibvs_from_current",
    "start_legacy_center_err_px": 547.25,
    "start_area_px": 14978.5,
    "start_legacy_corner_rmse_norm": 0.93276,
    "start_L_cond": 32.6,
    "final_legacy_center_err_px": 29.35,
    "final_area_px": 89813.0,
    "final_legacy_corner_rmse_norm": 0.02942,
    "final_L_rank": 6,
    "final_L_cond": 14.4,
    "iteration": 107,
}

BASELINE_GEOMETRIC_RESULT = {
    "pipeline": "geometric_rgbd_initializer_plus_analytical_corner_ibvs_baseline_rmse0025",
    "stop_rmse": 0.025,
    "final_legacy_corner_rmse_norm": 0.02197,
    "final_legacy_center_err_px": 11.66,
    "final_area_px": 98261.0,
    "final_L_cond": 39.7,
}


def safe_float(x, default=math.nan) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    return v if math.isfinite(v) else float(default)


def object_dimensions_from_metadata(
    metadata: dict,
) -> tuple[float, float, float] | None:
    """Return length, width, height when initial-state metadata provides them."""
    raw = metadata.get("object_dimensions_m")
    if raw is None:
        return None
    if isinstance(raw, dict):
        values = (
            raw.get("length", raw.get("x")),
            raw.get("width", raw.get("y")),
            raw.get("height", raw.get("z")),
        )
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        values = tuple(raw)
    else:
        raise ValueError("object_dimensions_m must be [length,width,height] or a mapping")
    dimensions = tuple(float(value) for value in values)
    if not all(math.isfinite(value) and value > 0.0 for value in dimensions):
        raise ValueError(f"Invalid object_dimensions_m: {raw}")
    return dimensions


def initial_state_metadata_view(metadata: dict) -> dict:
    """Validate runtime state while treating all recorded-goal fields as optional."""
    current_q = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    current_pose = metadata["current_cube_pose"]
    for key in ("x", "y", "z", "rot_z_deg"):
        if not math.isfinite(float(current_pose[key])):
            raise ValueError(f"Non-finite current_cube_pose.{key}")
    goal_q = None
    if metadata.get("goal_joints") is not None:
        goal_q = np.asarray(metadata["goal_joints"], dtype=float).reshape(6)
    return {
        "current_joints": current_q,
        "current_cube_pose": current_pose,
        "object_dimensions_m": object_dimensions_from_metadata(metadata),
        "goal_joints": goal_q,
    }


def run_initial_state_metadata_self_test() -> None:
    minimal = {
        "scene_path": "/tmp/scene.usd",
        "camera_path": "/World/robot/camera",
        "current_joints": [0.0] * 6,
        "current_cube_pose": {"x": 0.8, "y": 0.0, "z": 0.74, "rot_z_deg": 25.0},
        "object_dimensions_m": [0.12, 0.05, 0.04],
    }
    view = initial_state_metadata_view(minimal)
    assert view["current_joints"].shape == (6,)
    assert view["object_dimensions_m"] == (0.12, 0.05, 0.04)
    assert view["goal_joints"] is None


def make_output_dir(output_suffix: str | None) -> Path:
    if output_suffix is None or str(output_suffix).strip() == "":
        return DEFAULT_OUTPUT_DIR
    suffix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(output_suffix).strip())
    return OUT_ROOT / f"{DEFAULT_OUTPUT_DIR.name}_{suffix}"


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def parse_q_candidate(value) -> np.ndarray:
    if value is None:
        raise ValueError("missing q candidate")
    if isinstance(value, str):
        vals = [float(x) for x in value.replace(",", " ").split()]
    else:
        vals = [float(x) for x in value]
    q = np.asarray(vals, dtype=np.float64).reshape(-1)
    if q.size != 6:
        raise ValueError(f"Expected q length 6, got {q.size}: {value}")
    return q


def load_geometric_candidate() -> tuple[np.ndarray, dict]:
    if not GEOMETRIC_SELECTED_JSON.exists():
        raise FileNotFoundError(
            f"No selected geometric candidate found for {SAMPLE_ID}: "
            f"{GEOMETRIC_SELECTED_JSON}. Run the geometric initializer first."
        )

    with GEOMETRIC_SELECTED_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not bool(data.get("handoff_ok", False)):
        raise RuntimeError(
            "Selected geometric candidate exists but handoff_ok is false: "
            f"{GEOMETRIC_SELECTED_JSON}"
        )

    q = parse_q_candidate(data.get("q_candidate_arm_rad"))
    data["candidate_source"] = "selected_candidate_metrics.json"
    return q, data


def copy_dataset_refs() -> None:
    for src_name, dst_name in [
        ("current_rgb.png", "dataset_current_rgb.png"),
        ("goal_rgb.png", "dataset_goal_rgb.png"),
    ]:
        src = SAMPLE_DIR / src_name
        dst = OUTPUT_DIR / dst_name
        if src.exists():
            shutil.copy2(src, dst)


def load_authoritative_sample(path: Path, sample_id: str) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Malformed authoritative JSONL line {line_number}: {exc}"
                ) from exc
            if payload.get("sample_id") == sample_id and payload.get("status") == "ok":
                return payload
    raise RuntimeError(f"No authoritative transform row for {sample_id}: {path}")


def recover_object_dimensions(payload: dict) -> tuple[float, float]:
    raw = np.asarray(
        payload["raw_world_poses"]["object"]["usd_gf_local_to_world_matrix_raw"],
        dtype=float,
    )
    scale = np.linalg.norm(raw[:3, :3], axis=1)
    width_m = float(min(scale[0], scale[1]))
    length_m = float(max(scale[0], scale[1]))
    if not np.all(np.isfinite([width_m, length_m])) or min(width_m, length_m) <= 0.0:
        raise RuntimeError(f"Invalid authoritative object dimensions: {scale}")
    return width_m, length_m


def build_geometry_adaptive_goal_reference(
    *,
    sample_id: str,
    output_dir: Path,
    required_margin_px: int,
    authoritative_jsonl: Path,
    orientation_json: Path,
    metadata: dict,
) -> tuple[dict, np.ndarray, np.ndarray, Path, dict]:
    with orientation_json.open("r", encoding="utf-8") as stream:
        orientation_payload = json.load(stream)
    metadata_dimensions = object_dimensions_from_metadata(metadata)
    if metadata_dimensions is None:
        authoritative = load_authoritative_sample(authoritative_jsonl, sample_id)
        width_m, length_m = recover_object_dimensions(authoritative)
        tcp_T_camera_optical = np.asarray(
            authoritative["transforms"]["tcp_T_camera_optical"], dtype=float,
        )
        object_dimension_source = "authoritative_v2_dataset_a_fallback"
        camera_mount_source = "authoritative_v2_dataset_a_fallback"
    else:
        length_m, width_m, _height_m = metadata_dimensions
        tcp_T_camera_optical = np.asarray(
            metadata.get(
                "tcp_T_camera_optical",
                orientation_payload["fixed_tcp_T_camera_optical"],
            ),
            dtype=float,
        )
        object_dimension_source = "initial_state_metadata"
        camera_mount_source = (
            "initial_state_metadata"
            if "tcp_T_camera_optical" in metadata
            else "verified_fixed_task_configuration"
        )
    verified_top_T_tcp = np.asarray(
        orientation_payload["final_top_T_tcp"], dtype=float,
    )
    verified_tcp_orientation = verified_top_T_tcp[:3, :3]
    goal_tcp_orientation, grasp_goal_diagnostics = (
        grasp_coupled_top_T_tcp_orientation(
            width_m=width_m,
            length_m=length_m,
            square_baseline_top_T_tcp_orientation=verified_tcp_orientation,
            tcp_T_camera_optical=tcp_T_camera_optical,
        )
    )

    result = solve_visual_goal(
        width_m=width_m,
        length_m=length_m,
        top_T_tcp_orientation=goal_tcp_orientation,
        tcp_T_camera_optical=tcp_T_camera_optical,
        intrinsics=CAMERA_INTRINSICS,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        min_tcp_height_m=0.250,
        max_tcp_height_m=0.600,
        required_margin_px=float(required_margin_px),
        minimum_corner_depth_m=0.18,
        maximum_bbox_area_ratio=0.80,
        height_step_m=0.005,
        binary_refinement=True,
        refinement_tolerance_m=0.0001,
    )
    if not bool(result.get("success")):
        raise RuntimeError(
            "Geometry-adaptive visual-goal solver failed: "
            f"{result.get('failure_reason')} / {result.get('failure_detail')}"
        )

    exact_corners = np.asarray(
        result["desired_ordered_corners_uv"], dtype=float,
    ).reshape(4, 2)
    reference_root = output_dir / "analytical_goal_reference"
    extractor_dir = reference_root / "goal_extractor_outputs"
    extractor_dir.mkdir(parents=True, exist_ok=False)
    goal_mask_path = extractor_dir / "top_surface_mask.png"
    mask = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
    polygon = np.round(exact_corners).astype(np.int32)
    cv2.fillConvexPoly(mask, polygon, 255)
    if not cv2.imwrite(str(goal_mask_path), mask):
        raise RuntimeError(f"Failed to write analytical goal mask: {goal_mask_path}")

    goal_features = v8.compute_moment_features_from_mask(goal_mask_path)
    goal_features.update(
        {
            "cx": float(np.mean(exact_corners[:, 0])),
            "cy": float(np.mean(exact_corners[:, 1])),
            "area": float(cv2.contourArea(polygon.reshape(-1, 1, 2))),
            "mask_path": str(goal_mask_path),
        }
    )
    goal_corner_norm = learned.normalize_corners(exact_corners, goal_features)

    # The validated controller reads its raw goal quad from this module global.
    # Redirect only that goal-mask lookup; controller mathematics stays untouched.
    learned.DATASET_SAMPLE_DIR = reference_root
    v8.DATASET_GOAL_MASK = goal_mask_path
    baseline_extract_quad = learned.extract_quad_from_mask_ibvs

    def extract_quad_with_exact_analytical_goal(source):
        if isinstance(source, (str, Path)):
            source_path = Path(source).expanduser().resolve()
            if source_path == goal_mask_path.resolve():
                return exact_corners.astype(np.float32).copy()
        return baseline_extract_quad(source)

    learned.extract_quad_from_mask_ibvs = extract_quad_with_exact_analytical_goal

    goal_record = {
        "goal_source": GOAL_SOURCE,
        "goal_margin_px": int(required_margin_px),
        "object_width_m": width_m,
        "object_length_m": length_m,
        "object_dimension_source": object_dimension_source,
        "camera_mount_source": camera_mount_source,
        "verified_top_T_tcp_orientation": verified_tcp_orientation,
        "goal_top_T_tcp_orientation": goal_tcp_orientation,
        "authoritative_tcp_T_camera_optical": tcp_T_camera_optical,
        "selected_visual_goal_height": result["selected_tcp_height_m"],
        "exact_s_star": exact_corners.reshape(-1),
        "desired_ordered_corners_uv": exact_corners,
        "goal_mask_path": str(goal_mask_path),
        **grasp_goal_diagnostics,
        "solver_result": result,
    }
    return goal_features, exact_corners, goal_corner_norm, goal_mask_path, goal_record


def load_depth_for_label(label: str) -> np.ndarray:
    depth_path = OUTPUT_DIR / f"{label}_depth.npy"
    if not depth_path.exists():
        raise FileNotFoundError(depth_path)
    return np.squeeze(np.load(str(depth_path))).astype(np.float64)


def compute_ibvs_corner_metrics(label: str, features: dict, goal_quad_raw: np.ndarray) -> dict:
    mask_path = Path(features["mask_path"])
    depth = load_depth_for_label(label)
    mask = learned.read_mask_u8_ibvs(mask_path)
    current_quad = learned.extract_quad_from_mask_ibvs(mask)
    goal_quad, rmse, alignment_diagnostics = (
        learned.align_goal_quad_to_current_ibvs(
            current_quad,
            goal_quad_raw,
            return_diagnostics=True,
        )
    )
    depths, depth_diagnostics = learned.sample_depth_at_uv_ibvs(
        depth,
        current_quad,
        mask=mask,
    )
    L, e = learned.build_corner_L_and_error_ibvs(
        current_quad,
        goal_quad,
        depths,
    )
    sv = np.linalg.svd(L, compute_uv=False)
    return {
        "analytical_corner_rmse_norm": float(rmse),
        "L_rank": int(np.linalg.matrix_rank(L, tol=1e-8)),
        "L_cond": float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf"),
        "corner_depths_m": [float(x) for x in depths],
        "corner_depth_diagnostics": depth_diagnostics,
        "analytical_error_norm": float(np.linalg.norm(e)),
        "current_quad_uv": current_quad.tolist(),
        "goal_quad_uv": goal_quad.tolist(),
        "object_top_symmetry": alignment_diagnostics["object_top_symmetry"],
        "considered_permutations": alignment_diagnostics[
            "considered_permutations"
        ],
        "selected_permutation": alignment_diagnostics[
            "selected_permutation"
        ],
        "selected_permutation_preserves_axes": alignment_diagnostics[
            "selected_permutation_preserves_axes"
        ],
        "rejected_axis_swapping_permutations": alignment_diagnostics[
            "rejected_axis_swapping_permutations"
        ],
    }


def feature_summary(features: dict) -> dict:
    return {
        "cx": safe_float(features.get("cx")),
        "cy": safe_float(features.get("cy")),
        "area": safe_float(features.get("area")),
        "bbox_margin_px": safe_float(v8.bbox_margin_px(features)),
        "legacy_center_err_px": safe_float(v8.center_error_px(features)),
        "legacy_log_area_err": safe_float(v8.log_area_error(features)),
        "mask_path": str(features.get("mask_path", "")),
    }


def copy_geometric_start_artifacts() -> None:
    copies = [
        ("geometric_start_pose_rgb.png", "geometric_start_rgb.png"),
        ("geometric_start_pose_depth.npy", "geometric_start_depth.npy"),
        (
            "geometric_start_pose_extractor_outputs/top_surface_mask.png",
            "geometric_start_mask.png",
        ),
    ]
    for src_rel, dst_rel in copies:
        src = OUTPUT_DIR / src_rel
        dst = OUTPUT_DIR / dst_rel
        if src.exists():
            shutil.copy2(src, dst)


def draw_start_overlay(rgb_path: Path, mask_path: Path, out_path: Path, text: str) -> None:
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or mask is None:
        return
    out = rgb.copy()
    tint = np.zeros_like(out)
    tint[:, :, 1] = 255
    alpha = (mask > 0).astype(np.float32)[:, :, None] * 0.35
    out = (out * (1.0 - alpha) + tint * alpha).astype(np.uint8)
    cv2.putText(out, text, (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.imwrite(str(out_path), out)


def rename_legacy_output_fields(value):
    if isinstance(value, dict):
        return {
            LEGACY_FIELD_RENAMES.get(str(key), str(key)): rename_legacy_output_fields(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rename_legacy_output_fields(item) for item in value]
    if isinstance(value, tuple):
        return tuple(rename_legacy_output_fields(item) for item in value)
    return value


def rename_legacy_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=LEGACY_FIELD_RENAMES).copy()


def corner_bbox_margin_px(corners_uv: np.ndarray) -> float:
    corners = np.asarray(corners_uv, dtype=float).reshape(4, 2)
    return float(
        min(
            np.min(corners[:, 0]),
            IMAGE_WIDTH - 1.0 - np.max(corners[:, 0]),
            np.min(corners[:, 1]),
            IMAGE_HEIGHT - 1.0 - np.max(corners[:, 1]),
        )
    )


def analytical_goal_comparison_fields(
    current_corners_uv: np.ndarray,
    aligned_goal_corners_uv: np.ndarray,
    exact_s_star_uv: np.ndarray,
) -> dict:
    current = np.asarray(current_corners_uv, dtype=float).reshape(4, 2)
    aligned_goal = np.asarray(aligned_goal_corners_uv, dtype=float).reshape(4, 2)
    exact_s_star = np.asarray(exact_s_star_uv, dtype=float).reshape(4, 2)
    exact_indices = [
        int(np.argmin(np.linalg.norm(exact_s_star - goal_corner, axis=1)))
        for goal_corner in aligned_goal
    ]
    if len(set(exact_indices)) != 4:
        raise RuntimeError("Analytical symmetry alignment is not a corner permutation")
    symmetry_aligned_current = np.empty_like(current)
    for current_index, exact_index in enumerate(exact_indices):
        symmetry_aligned_current[exact_index] = current[current_index]
    errors = symmetry_aligned_current - exact_s_star
    per_corner_norm = np.linalg.norm(errors, axis=1)
    current_centroid = np.mean(symmetry_aligned_current, axis=0)
    goal_centroid = np.mean(exact_s_star, axis=0)
    alignment_diagnostics = (
        learned.get_last_corner_alignment_diagnostics_ibvs()
    )
    return {
        "exact_s_star_uv": json.dumps(exact_s_star.tolist()),
        "symmetry_aligned_current_corners_uv": json.dumps(
            symmetry_aligned_current.tolist()
        ),
        "symmetry_aligned_goal_corners_uv": json.dumps(exact_s_star.tolist()),
        "active_goal_corner_order_uv": json.dumps(aligned_goal.tolist()),
        "active_goal_to_exact_s_star_indices": json.dumps(exact_indices),
        "analytical_corner_pixel_errors_uv": json.dumps(errors.tolist()),
        "analytical_corner_pixel_error_norms_px": json.dumps(per_corner_norm.tolist()),
        "analytical_corner_rmse_px": float(
            np.sqrt(np.mean(np.sum(errors ** 2, axis=1)))
        ),
        "analytical_corner_rmse_norm": float(
            learned.corner_rmse_norm_uv_ibvs(current, aligned_goal)
        ),
        "analytical_goal_centroid_uv": json.dumps(goal_centroid.tolist()),
        "analytical_current_centroid_uv": json.dumps(current_centroid.tolist()),
        "analytical_centroid_error_px": float(
            np.linalg.norm(current_centroid - goal_centroid)
        ),
        "analytical_goal_bbox_margin_px": corner_bbox_margin_px(exact_s_star),
        "analytical_current_bbox_margin_px": corner_bbox_margin_px(
            symmetry_aligned_current
        ),
        "object_top_symmetry": alignment_diagnostics.get(
            "object_top_symmetry", ""
        ),
        "considered_permutations": json.dumps(
            alignment_diagnostics.get("considered_permutations", [])
        ),
        "selected_permutation": alignment_diagnostics.get(
            "selected_permutation", ""
        ),
        "selected_permutation_preserves_axes": alignment_diagnostics.get(
            "selected_permutation_preserves_axes", False
        ),
        "rejected_axis_swapping_permutations": json.dumps(
            alignment_diagnostics.get(
                "rejected_axis_swapping_permutations", []
            )
        ),
    }


class AnalyticalGoalDiagnosticsCollector:
    """Reporting-only collector called by the unchanged analytical controller."""

    def __init__(self, exact_s_star_uv: np.ndarray):
        self.exact_s_star_uv = np.asarray(exact_s_star_uv, dtype=float).reshape(4, 2)

    def populate_iteration(
        self,
        *,
        row,
        current_quad,
        active_goal_quad,
        **_kwargs,
    ) -> None:
        diagnostics = analytical_goal_comparison_fields(
            current_quad,
            active_goal_quad,
            self.exact_s_star_uv,
        )
        row["legacy_center_err_px"] = row.get("center_err_px")
        row.update(diagnostics)
        # Preserve the existing center-safety stop structure and threshold, but
        # evaluate it against the active analytical goal rather than historical
        # dataset-goal coordinates.
        row["center_err_px"] = diagnostics["analytical_centroid_error_px"]

    def summary(self) -> None:
        return None


def add_comparison_fields_from_mask(
    row: dict,
    exact_s_star_uv: np.ndarray,
) -> dict:
    result = dict(row)
    mask_path_value = result.get("mask_path")
    if not mask_path_value:
        return result
    mask_path = Path(str(mask_path_value))
    if not mask_path.exists():
        return result
    mask = learned.read_mask_u8_ibvs(mask_path)
    current = learned.extract_quad_from_mask_ibvs(mask)
    aligned_goal, _ = learned.align_goal_quad_to_current_ibvs(
        current,
        exact_s_star_uv,
    )
    result.update(
        analytical_goal_comparison_fields(current, aligned_goal, exact_s_star_uv)
    )
    return result


def analytical_comparison_record(row: dict) -> dict:
    keys = (
        "stage",
        "iter",
        "exact_s_star_uv",
        "symmetry_aligned_current_corners_uv",
        "symmetry_aligned_goal_corners_uv",
        "active_goal_corner_order_uv",
        "active_goal_to_exact_s_star_indices",
        "analytical_corner_pixel_errors_uv",
        "analytical_corner_pixel_error_norms_px",
        "analytical_corner_rmse_px",
        "analytical_corner_rmse_norm",
        "analytical_goal_centroid_uv",
        "analytical_current_centroid_uv",
        "analytical_centroid_error_px",
        "analytical_goal_bbox_margin_px",
        "analytical_current_bbox_margin_px",
        "analytical_L_rank",
        "analytical_L_cond",
    )
    encoded_json_fields = {
        "exact_s_star_uv",
        "symmetry_aligned_current_corners_uv",
        "symmetry_aligned_goal_corners_uv",
        "active_goal_corner_order_uv",
        "active_goal_to_exact_s_star_indices",
        "analytical_corner_pixel_errors_uv",
        "analytical_corner_pixel_error_norms_px",
        "analytical_goal_centroid_uv",
        "analytical_current_centroid_uv",
    }
    result = {}
    for key in keys:
        value = row.get(key)
        if key in encoded_json_fields and isinstance(value, str) and value:
            value = json.loads(value)
        result[key] = value
    return result


def summarize_analytical_df(df: pd.DataFrame) -> tuple[dict, dict, str, bool]:
    if df.empty:
        return {}, {}, "empty_log", False

    start = df.iloc[0].to_dict()
    final = df.iloc[-1].to_dict()

    reason = "max_or_returned"
    success = False
    final_rmse = safe_float(final.get("analytical_corner_rmse_norm"))
    if final_rmse < learned.ANALYTICAL_CORNER_STOP_RMSE:
        reason = "target_rmse_reached"
        success = True

    return start, final, reason, success


def analytical_run_diagnostics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "initial_rmse": math.nan,
            "best_rmse": math.nan,
            "best_iter": None,
            "final_restored_rmse": math.nan,
            "bad_step_count_estimate": 0,
        }

    rmse_col = "analytical_corner_rmse_norm" if "analytical_corner_rmse_norm" in df.columns else None
    if rmse_col is None:
        return {
            "initial_rmse": math.nan,
            "best_rmse": math.nan,
            "best_iter": None,
            "final_restored_rmse": math.nan,
            "bad_step_count_estimate": 0,
        }

    rmse = pd.to_numeric(df[rmse_col], errors="coerce")
    finite = rmse[np.isfinite(rmse)]
    if finite.empty:
        return {
            "initial_rmse": math.nan,
            "best_rmse": math.nan,
            "best_iter": None,
            "final_restored_rmse": math.nan,
            "bad_step_count_estimate": 0,
        }

    best_index = finite.idxmin()
    best_row = df.loc[best_index]
    iter_value = best_row.get("iter", best_index)
    final_restored = df.iloc[-1]

    improvements = pd.to_numeric(
        df.get("corner_rmse_improvement_from_prev", pd.Series(dtype=float)),
        errors="coerce",
    )
    bad_steps = int((improvements < learned.ANALYTICAL_CORNER_MIN_IMPROVEMENT).sum())

    return {
        "initial_rmse": safe_float(finite.iloc[0]),
        "best_rmse": safe_float(finite.loc[best_index]),
        "best_iter": int(iter_value) if np.isfinite(safe_float(iter_value)) else None,
        "final_restored_rmse": safe_float(final_restored.get(rmse_col)),
        "bad_step_count_estimate": bad_steps,
    }


def print_known_comparison(geometric_start: dict, geometric_final: dict, success: bool) -> None:
    rows = [
        KNOWN_DIRECT_ANALYTICAL_RESULT,
        KNOWN_LEARNED_ALPHA075_RESULT,
        {
            "pipeline": "geometric_rgbd_initializer_plus_analytical_corner_ibvs",
            "start_legacy_center_err_px": safe_float(geometric_start.get("center_err_px")),
            "start_area_px": safe_float(geometric_start.get("area")),
            "start_legacy_corner_rmse_norm": safe_float(
                geometric_start.get("analytical_corner_rmse_norm", geometric_start.get("corner_rmse_norm"))
            ),
            "start_L_cond": safe_float(geometric_start.get("analytical_L_cond", geometric_start.get("L_cond"))),
            "final_legacy_center_err_px": safe_float(geometric_final.get("center_err_px")),
            "final_area_px": safe_float(geometric_final.get("area")),
            "final_legacy_corner_rmse_norm": safe_float(
                geometric_final.get("analytical_corner_rmse_norm", geometric_final.get("corner_rmse_norm"))
            ),
            "final_L_rank": int(safe_float(geometric_final.get("analytical_L_rank", geometric_final.get("L_rank")), 0)),
            "final_L_cond": safe_float(geometric_final.get("analytical_L_cond", geometric_final.get("L_cond"))),
            "success": bool(success),
        },
    ]
    print("\n=== Compact comparison summary ===")
    for row in rows:
        print(
            f"{row['pipeline']}: "
            f"legacy start center={safe_float(row.get('start_legacy_center_err_px')):.2f}, "
            f"start area={safe_float(row.get('start_area_px')):.1f}, "
            f"legacy start corner={safe_float(row.get('start_legacy_corner_rmse_norm')):.5f}, "
            f"legacy final center={safe_float(row.get('final_legacy_center_err_px')):.2f}, "
            f"final area={safe_float(row.get('final_area_px')):.1f}, "
            f"legacy final corner={safe_float(row.get('final_legacy_corner_rmse_norm')):.5f}, "
            f"final L={row.get('final_L_rank', '')}/{safe_float(row.get('final_L_cond')):.1f}"
        )


def main() -> int:
    global SAMPLE_ID
    global SAMPLE_DIR
    global OUTPUT_DIR
    global DEFAULT_OUTPUT_DIR
    global GEOMETRIC_SELECTED_JSON
    global ROBOT_PATH

    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--selected-candidate-json", required=True)
    parser.add_argument("--output-dir", default="")
    parser.add_argument(
        "--goal-margin-px",
        type=int,
        choices=(5, 10, 15, 20),
        default=20,
    )
    parser.add_argument(
        "--authoritative-transforms-jsonl",
        type=Path,
        default=AUTHORITATIVE_TRANSFORMS_JSONL,
    )
    parser.add_argument(
        "--verified-tcp-orientation-json",
        type=Path,
        default=VERIFIED_TCP_ORIENTATION_JSON,
    )
    parser.add_argument(
        "--stop-rmse",
        type=float,
        default=learned.ANALYTICAL_CORNER_STOP_RMSE,
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=learned.ANALYTICAL_CORNER_MAX_ITERS,
    )
    parser.add_argument(
        "--max-joint-step-rad",
        type=float,
        default=learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD,
        help="Maximum absolute analytical IBVS joint update per iteration.",
    )
    parser.add_argument(
        "--iter-settle-steps",
        type=int,
        default=learned.ANALYTICAL_CORNER_ITER_SETTLE_STEPS,
        help="Simulation settle steps after each analytical IBVS update.",
    )
    parser.add_argument("--output-suffix", default="")
    parser.add_argument(
        "--artifact-mode",
        choices=("full", "overlay-only", "milestone"),
        default="full",
        help=(
            "full preserves every iteration; overlay-only preserves every "
            "overlay with minimal extraction; milestone preserves complete "
            "artifacts for iteration 0, every Nth iteration, rolling best, "
            "failures and final restored pose"
        ),
    )
    parser.add_argument(
        "--artifact-every",
        type=int,
        default=10,
        help="Milestone interval; default preserves iterations 0,10,20,...",
    )
    args = parser.parse_args()

    SAMPLE_ID = str(args.sample_id).strip()
    SAMPLE_DIR = Path(args.sample_dir).expanduser().resolve()
    GEOMETRIC_SELECTED_JSON = (
        Path(args.selected_candidate_json).expanduser().resolve()
    )
    authoritative_jsonl = args.authoritative_transforms_jsonl.expanduser().resolve()
    orientation_json = args.verified_tcp_orientation_json.expanduser().resolve()

    if not SAMPLE_DIR.exists():
        raise FileNotFoundError(SAMPLE_DIR)
    if not orientation_json.exists():
        raise FileNotFoundError(orientation_json)

    metadata_path = SAMPLE_DIR / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open("r", encoding="utf-8") as f:
        runtime_metadata = json.load(f)
    run_initial_state_metadata_self_test()
    initial_state = initial_state_metadata_view(runtime_metadata)
    if (
        initial_state["object_dimensions_m"] is None
        and not authoritative_jsonl.exists()
    ):
        raise FileNotFoundError(
            "object_dimensions_m is absent and Dataset A fallback is unavailable: "
            f"{authoritative_jsonl}"
        )

    metadata_sample_id = str(runtime_metadata.get("sample_id", "")).strip()
    if metadata_sample_id and metadata_sample_id != SAMPLE_ID:
        raise RuntimeError(
            f"Sample ID mismatch: --sample-id={SAMPLE_ID}, "
            f"metadata sample_id={metadata_sample_id}"
        )

    if args.output_dir:
        DEFAULT_OUTPUT_DIR = Path(args.output_dir).expanduser().resolve()
    else:
        DEFAULT_OUTPUT_DIR = (
            GEOMETRY_ADAPTIVE_OUTPUT_ROOT
            / f"{SAMPLE_ID}_margin_{int(args.goal_margin_px):03d}"
        )

    OUTPUT_DIR = make_output_dir(args.output_suffix)

    # --------------------------------------------------------------
    # Override every sample-specific module global before any data
    # loading, feature loading, capture, or controller execution.
    # --------------------------------------------------------------
    learned.SAMPLE_ID = SAMPLE_ID
    learned.SAMPLE_DIR = SAMPLE_DIR
    learned.DATASET_SAMPLE_DIR = SAMPLE_DIR
    learned.OUTPUT_DIR = OUTPUT_DIR
    alignment_dimensions = (
        initial_state["object_dimensions_m"]
        if initial_state["object_dimensions_m"] is not None
        else (0.10, 0.10, 0.10)
    )
    alignment_symmetry = (
        learned.configure_analytical_corner_object_dimensions(
            alignment_dimensions
        )
    )

    replay.SAMPLE_ID = SAMPLE_ID
    replay.SAMPLE_DIR = SAMPLE_DIR
    replay.OUTPUT_DIR = OUTPUT_DIR

    v8.SAMPLE_DIR = SAMPLE_DIR
    v8.OUTPUT_DIR = OUTPUT_DIR

    # v8.capture_features_with_moments() delegates to v8.num.
    # The analytical overlays are written separately by the finalized
    # analytical controller and remain enabled in both modes.
    if args.artifact_every <= 0:
        raise ValueError("--artifact-every must be greater than zero")
    if args.iter_settle_steps <= 0:
        raise ValueError("--iter-settle-steps must be greater than zero")

    # Both overlay-only and milestone start from minimal extraction.
    # Milestone iterations are upgraded to complete artifacts after their
    # metrics are known.
    v8.num.ARTIFACT_MODE = (
        "full"
        if args.artifact_mode == "full"
        else "minimal"
    )

    learned.ANALYTICAL_ARTIFACT_MODE = args.artifact_mode
    learned.ANALYTICAL_ARTIFACT_EVERY = int(args.artifact_every)

    base.METADATA_PATH = metadata_path
    base.SCENE_USD = Path(runtime_metadata["scene_path"]).expanduser().resolve()

    ROBOT_PATH = str(
        runtime_metadata.get(
            "robot_path",
            getattr(base, "ROBOT_PATH", "/World/ur10"),
        )
    )

    base.ROBOT_PATH = ROBOT_PATH
    base.CAMERA_PATH = str(
        runtime_metadata.get(
            "camera_path",
            getattr(base, "CAMERA_PATH", "/World/ur10/ee_link/EIH_Camera"),
        )
    )
    base.CUBE_PATH = str(
        runtime_metadata.get(
            "cube_path",
            getattr(base, "CUBE_PATH", "/World/object_cube"),
        )
    )

    learned.ANALYTICAL_CORNER_STOP_RMSE = float(args.stop_rmse)
    learned.ANALYTICAL_CORNER_MAX_ITERS = int(args.max_iters)
    learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD = float(args.max_joint_step_rad)
    learned.ANALYTICAL_CORNER_ITER_SETTLE_STEPS = int(
        args.iter_settle_steps
    )

    np.set_printoptions(precision=6, suppress=True)
    print("\n=== Geometric selected handoff + analytical corner RGB-D IBVS ===")
    print(f"Sample ID: {SAMPLE_ID}")
    print(f"Sample directory: {SAMPLE_DIR}")
    print(f"Selected candidate: {GEOMETRIC_SELECTED_JSON}")
    print(f"Metadata: {base.METADATA_PATH}")
    print(f"Scene: {base.SCENE_USD}")
    print(f"Robot path: {ROBOT_PATH}")
    print(f"Camera path: {base.CAMERA_PATH}")
    print(f"Cube path: {base.CUBE_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Artifact mode: {args.artifact_mode}")
    print(f"Artifact interval: {args.artifact_every}")
    print(f"Extractor artifact mode: {v8.num.ARTIFACT_MODE}")
    print("object_top_symmetry:", alignment_symmetry["object_top_symmetry"])
    print(
        "object_top_aspect_ratio:",
        alignment_symmetry["object_top_aspect_ratio"],
    )
    print("\n=== Effective analytical controller overrides ===")
    print("ANALYTICAL_CORNER_STOP_RMSE:", learned.ANALYTICAL_CORNER_STOP_RMSE)
    print("ANALYTICAL_CORNER_MAX_ITERS:", learned.ANALYTICAL_CORNER_MAX_ITERS)
    print("ANALYTICAL_CORNER_LAMBDA:", learned.ANALYTICAL_CORNER_LAMBDA)
    print("ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD:", learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD)
    print(
        "ANALYTICAL_CORNER_ITER_SETTLE_STEPS:",
        learned.ANALYTICAL_CORNER_ITER_SETTLE_STEPS,
    )
    print("ANALYTICAL_CORNER_MAX_BAD_STEPS:", learned.ANALYTICAL_CORNER_MAX_BAD_STEPS)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing geometry-adaptive run: {OUTPUT_DIR}"
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    copy_dataset_refs()

    metadata = runtime_metadata
    q_current = initial_state["current_joints"]
    q_goal = initial_state["goal_joints"]
    q_geo, candidate = load_geometric_candidate()

    print("\n=== Geometric candidate ===")
    print("source:", candidate.get("candidate_source"))
    print("tag:", candidate.get("tag"))
    print("handoff_ok:", candidate.get("handoff_ok"))
    print("q_geo:", q_geo)
    print("goal_dependency_mode:", GOAL_DEPENDENCY_MODE)
    print(
        "recorded goal joints:",
        "available" if q_goal is not None else "not_available",
    )
    print(
        "selected metrics: "
        f"cx={candidate.get('actual_cx_px')}, cy={candidate.get('actual_cy_px')}, "
        f"area={candidate.get('area_px')}, margin={candidate.get('bbox_margin_px')}, "
        f"L={candidate.get('L_rank')}/{candidate.get('L_cond')}"
    )

    (
        goal_moment_features,
        goal_quad_raw,
        goal_corner_norm,
        goal_mask_path,
        analytical_goal_reference,
    ) = build_geometry_adaptive_goal_reference(
        sample_id=SAMPLE_ID,
        output_dir=OUTPUT_DIR,
        required_margin_px=int(args.goal_margin_px),
        authoritative_jsonl=authoritative_jsonl,
        orientation_json=orientation_json,
        metadata=metadata,
    )
    print("\n=== Geometry-adaptive analytical goal ===")
    print("goal_source:", GOAL_SOURCE)
    print("goal_margin_px:", args.goal_margin_px)
    print(
        "selected_visual_goal_height:",
        analytical_goal_reference["selected_visual_goal_height"],
    )
    print("exact_s_star:", analytical_goal_reference["exact_s_star"])
    for field in GRASP_GOAL_DIAGNOSTIC_FIELDS:
        print(f"{field}:", analytical_goal_reference[field])
    exact_s_star_uv = np.asarray(
        analytical_goal_reference["desired_ordered_corners_uv"], dtype=float,
    ).reshape(4, 2)

    print("\nOpening Isaac scene...")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(base.SingleArticulation(prim_path=ROBOT_PATH, name="ur10"))
    world.reset()

    from pxr import Gf, Usd, UsdGeom

    stage = world.stage
    object_geometry = configure_runtime_object_geometry(
        stage=stage,
        world=world,
        Usd=Usd,
        UsdGeom=UsdGeom,
        Gf=Gf,
        prim_path=base.CUBE_PATH,
        requested_object_dimensions_m=alignment_dimensions,
    )
    print("runtime_object_geometry:", json.dumps(object_geometry, sort_keys=True))

    try:
        robot.initialize()
    except Exception:
        pass

    base.setup_default_lighting(stage)
    base.set_cube_pose_usd(stage, metadata["current_cube_pose"])
    for _ in range(40):
        world.step(render=True)

    restored = False
    try:
        print("\n=== Stage 0: current pose reference ===")
        current_settle = replay.settle_to_joint_pose(
            world,
            robot,
            q_current,
            "current_pose_reference",
            n_fallback_apply=1600,
            n_settle=180,
        )
        f_current = v8.capture_features_with_moments(
            "current_pose_reference",
            OUTPUT_DIR,
            goal_moment_features,
        )
        current_row = learned.make_v8_log_row(
            iter_idx=0,
            features=f_current,
            q_cmd=q_current,
            q_actual=learned.get_actual_q6(robot),
            goal_corner_norm=goal_corner_norm,
            stage="current_reference",
        )

        print("\n=== Stage 1: apply geometric selected handoff ===")
        geometric_settle = replay.settle_to_joint_pose(
            world,
            robot,
            q_geo,
            "geometric_start_pose",
            n_fallback_apply=1800,
            n_settle=220,
        )
        f_geo = v8.capture_features_with_moments(
            "geometric_start_pose",
            OUTPUT_DIR,
            goal_moment_features,
        )
        geo_row = learned.make_v8_log_row(
            iter_idx=0,
            features=f_geo,
            q_cmd=q_geo,
            q_actual=learned.get_actual_q6(robot),
            goal_corner_norm=goal_corner_norm,
            stage="geometric_start",
        )
        geo_row = learned.add_edge_axis_metric_to_row(geo_row)
        geo_corner = compute_ibvs_corner_metrics("geometric_start_pose", f_geo, goal_quad_raw)
        geo_row.update(
            {
                "analytical_corner_rmse_norm": geo_corner["analytical_corner_rmse_norm"],
                "analytical_L_rank": geo_corner["L_rank"],
                "analytical_L_cond": geo_corner["L_cond"],
                "corner_depths_m": geo_corner["corner_depths_m"],
            }
        )
        copy_geometric_start_artifacts()
        draw_start_overlay(
            OUTPUT_DIR / "geometric_start_rgb.png",
            OUTPUT_DIR / "geometric_start_mask.png",
            OUTPUT_DIR / "geometric_start_overlay.png",
            f"geo start legacy center={geo_row['center_err_px']:.1f} area={geo_row['area']:.0f}",
        )

        print(
            "geometric_start: "
            f"cx={geo_row['cx']:.1f}, cy={geo_row['cy']:.1f}, "
            f"area={geo_row['area']:.1f}, margin={geo_row['bbox_margin_px']:.1f}, "
            f"corner={geo_row['analytical_corner_rmse_norm']:.5f}, "
            f"L={geo_row['analytical_L_rank']}/{geo_row['analytical_L_cond']:.1f}, "
            f"depths={geo_row['corner_depths_m']}"
        )

        print("\n=== Stage 2: analytical corner RGB-D IBVS from geometric handoff ===")
        learned.set_analytical_corner_diagnostics_collector(
            AnalyticalGoalDiagnosticsCollector(exact_s_star_uv)
        )
        try:
            q_final, analytical_df = learned.run_analytical_corner_ibvs_from_alpha(
                world=world,
                robot=robot,
                q_alpha=q_geo,
                goal_moment_features=goal_moment_features,
                goal_corner_norm=goal_corner_norm,
            )
        finally:
            learned.set_analytical_corner_diagnostics_collector(None)

        analytical_records = []
        for _, analytical_row in analytical_df.iterrows():
            record = analytical_row.to_dict()
            exact_s_star_cell = record.get("exact_s_star_uv")
            if not isinstance(exact_s_star_cell, str) or not exact_s_star_cell:
                record = add_comparison_fields_from_mask(record, exact_s_star_uv)
            legacy_center = record.pop("legacy_center_err_px", None)
            if legacy_center is not None and math.isfinite(safe_float(legacy_center)):
                record["center_err_px"] = legacy_center
            analytical_records.append(record)
        analytical_df = rename_legacy_dataframe_columns(
            pd.DataFrame(analytical_records)
        )

        analytical_csv = OUTPUT_DIR / "stage2_analytical_corner_ibvs_log.csv"
        analytical_df.to_csv(analytical_csv, index=False)

        start_row, best_final_row, convergence_reason, success = summarize_analytical_df(analytical_df)
        run_diag = analytical_run_diagnostics(analytical_df)

        f_final = v8.capture_features_with_moments(
            "final_after_geometric_analytical_corner_ibvs",
            OUTPUT_DIR,
            goal_moment_features,
        )
        final_row = learned.make_v8_log_row(
            iter_idx=999,
            features=f_final,
            q_cmd=q_final,
            q_actual=learned.get_actual_q6(robot),
            goal_corner_norm=goal_corner_norm,
            stage="final_after_geometric_analytical_corner_ibvs",
        )
        final_row = learned.add_edge_axis_metric_to_row(final_row)
        final_corner = compute_ibvs_corner_metrics(
            "final_after_geometric_analytical_corner_ibvs",
            f_final,
            goal_quad_raw,
        )
        final_row.update(
            {
                "analytical_corner_rmse_norm": final_corner["analytical_corner_rmse_norm"],
                "analytical_L_rank": final_corner["L_rank"],
                "analytical_L_cond": final_corner["L_cond"],
                "corner_depths_m": final_corner["corner_depths_m"],
            }
        )

        current_report_row = rename_legacy_output_fields(
            add_comparison_fields_from_mask(current_row, exact_s_star_uv)
        )
        geometric_report_row = rename_legacy_output_fields(
            add_comparison_fields_from_mask(geo_row, exact_s_star_uv)
        )
        final_report_row = rename_legacy_output_fields(
            add_comparison_fields_from_mask(final_row, exact_s_star_uv)
        )

        milestone_rows = [current_report_row, geometric_report_row, final_report_row]
        milestone_csv = OUTPUT_DIR / "milestone_metrics.csv"
        pd.DataFrame(milestone_rows).to_csv(milestone_csv, index=False)

        # The controller appends the best-restored recapture as iter=999.
        # Exclude that row when reporting the actual best online iteration.
        iter_numeric = pd.to_numeric(
            analytical_df["iter"],
            errors="coerce",
        )
        rmse_numeric = pd.to_numeric(
            analytical_df["analytical_corner_rmse_norm"],
            errors="coerce",
        )

        online_mask = (
            iter_numeric.notna()
            & (iter_numeric >= 0)
            & (iter_numeric < 999)
            & rmse_numeric.notna()
        )
        online_df = analytical_df.loc[online_mask].copy()

        if online_df.empty:
            raise RuntimeError(
                "No valid online analytical-IBVS rows were recorded"
            )

        online_rmse = pd.to_numeric(
            online_df["analytical_corner_rmse_norm"],
            errors="coerce",
        )
        online_best_index = online_rmse.idxmin()
        online_best_row = analytical_df.loc[online_best_index]
        online_best_rmse = float(
            online_best_row["analytical_corner_rmse_norm"]
        )
        online_best_iter = int(online_best_row["iter"])
        best_online_safety_ok = bool(
            safe_float(online_best_row.get("analytical_current_bbox_margin_px"), -math.inf)
            >= 0.0
            and int(safe_float(online_best_row.get("analytical_L_rank"), 0)) == 6
            and safe_float(online_best_row.get("analytical_depth_min"), math.nan) > 0.0
        )
        success = bool(success and best_online_safety_ok)

        analytical_goal_comparison = {
            "goal_dependency_mode": GOAL_DEPENDENCY_MODE,
            "runtime_object_geometry": object_geometry,
            **{
                field: analytical_goal_reference[field]
                for field in GRASP_GOAL_DIAGNOSTIC_FIELDS
            },
            "success_metric": SUCCESS_METRIC,
            "stop_rmse": float(learned.ANALYTICAL_CORNER_STOP_RMSE),
            "best_online_visibility_depth_safety_ok": best_online_safety_ok,
            "best_online": analytical_comparison_record(online_best_row.to_dict()),
            "best_restored": analytical_comparison_record(best_final_row),
            "final_recapture": analytical_comparison_record(final_report_row),
        }
        analytical_comparison_path = (
            OUTPUT_DIR / "analytical_goal_feature_comparison.json"
        )
        with analytical_comparison_path.open("w", encoding="utf-8") as stream:
            json.dump(
                to_jsonable(analytical_goal_comparison),
                stream,
                indent=2,
                allow_nan=True,
            )

        summary = {
            "sample_id": SAMPLE_ID,
            "pipeline_label": (
                "verified_geometric_handoff_plus_analytical_corner_ibvs_"
                "geometry_adaptive_goal_v1"
            ),
            "verified_baseline_runner": str(
                THIS_DIR / "run_geometric_selected_then_analytical_corner_ibvs.py"
            ),
            "verified_baseline_git_commit": "3d74ca81195bfea9370ddfe91e5023a1d9dc9f88",
            "verified_baseline_output_reference": str(EXACT_BASELINE_OUTPUT_REFERENCE),
            "goal_source": GOAL_SOURCE,
            "goal_dependency_mode": GOAL_DEPENDENCY_MODE,
            "runtime_object_geometry": object_geometry,
            **{
                field: analytical_goal_reference[field]
                for field in GRASP_GOAL_DIAGNOSTIC_FIELDS
            },
            "success_metric": SUCCESS_METRIC,
            "goal_margin_px": int(args.goal_margin_px),
            "selected_visual_goal_height": analytical_goal_reference[
                "selected_visual_goal_height"
            ],
            "exact_s_star": analytical_goal_reference["exact_s_star"],
            "q_current": q_current.tolist(),
            "q_goal": q_goal.tolist() if q_goal is not None else None,
            "q_goal_status": "available" if q_goal is not None else "not_available",
            "geometric_candidate": rename_legacy_output_fields(candidate),
            "q_geometric": q_geo.tolist(),
            "analytical_goal_reference": {
                "goal_mask_path": str(goal_mask_path),
                "goal_features": {
                    "cx": safe_float(goal_moment_features.get("cx")),
                    "cy": safe_float(goal_moment_features.get("cy")),
                    "area": safe_float(goal_moment_features.get("area")),
                },
                "goal_corner_norm": goal_corner_norm.tolist(),
                "goal_corner_points": goal_quad_raw.tolist(),
                "solver": analytical_goal_reference,
            },
            "settle": {
                "current": current_settle,
                "geometric_start": geometric_settle,
            },
            "current_reference": current_report_row,
            "geometric_start": geometric_report_row,
            "effective_controller": {
                "stop_rmse": float(learned.ANALYTICAL_CORNER_STOP_RMSE),
                "max_iters": int(learned.ANALYTICAL_CORNER_MAX_ITERS),
                "lambda": float(learned.ANALYTICAL_CORNER_LAMBDA),
                "max_joint_step_rad": float(learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD),
                "iter_settle_steps": int(
                    learned.ANALYTICAL_CORNER_ITER_SETTLE_STEPS
                ),
                "max_bad_steps": int(learned.ANALYTICAL_CORNER_MAX_BAD_STEPS),
            },
            "analytical_timing": learned.summarize_analytical_timing(
                analytical_df
            ),
            "ibvs": {
                "success_metric": SUCCESS_METRIC,
                "initial_corner_rmse": safe_float(start_row.get("analytical_corner_rmse_norm")),
                "best_corner_rmse": online_best_rmse,
                "best_rmse_iter": online_best_iter,
                "final_best_corner_rmse": safe_float(
                    best_final_row.get("analytical_corner_rmse_norm")
                ),
                "final_restored_corner_rmse": safe_float(final_report_row.get("analytical_corner_rmse_norm")),
                "initial_legacy_center_error_px": safe_float(start_row.get("legacy_center_err_px")),
                "final_legacy_center_error_px": safe_float(final_report_row.get("legacy_center_err_px")),
                "initial_legacy_log_area_error": safe_float(start_row.get("legacy_log_area_err")),
                "final_legacy_log_area_error": safe_float(final_report_row.get("legacy_log_area_err")),
                "iteration_count": int(max(len(analytical_df) - 1, 0)),
                "convergence_reason": convergence_reason,
                "bad_step_count_estimate": run_diag["bad_step_count_estimate"],
                "best_online_visibility_depth_safety_ok": best_online_safety_ok,
                "success": bool(success),
                "final_q": q_final.tolist(),
                "final_metrics": final_report_row,
                "best_restored_row_from_controller": best_final_row,
            },
            "known_comparison_reference_only": {
                "direct_analytical": KNOWN_DIRECT_ANALYTICAL_RESULT,
                "learned_alpha075": KNOWN_LEARNED_ALPHA075_RESULT,
                "geometric_baseline_rmse0025": BASELINE_GEOMETRIC_RESULT,
            },
            "outputs": {
                "output_dir": str(OUTPUT_DIR),
                "geometric_start_rgb": str(OUTPUT_DIR / "geometric_start_rgb.png"),
                "geometric_start_depth": str(OUTPUT_DIR / "geometric_start_depth.npy"),
                "geometric_start_mask": str(OUTPUT_DIR / "geometric_start_mask.png"),
                "geometric_start_overlay": str(OUTPUT_DIR / "geometric_start_overlay.png"),
                "analytical_log_csv": str(analytical_csv),
                "milestone_metrics_csv": str(milestone_csv),
                "summary_json": str(OUTPUT_DIR / "summary.json"),
                "analytical_goal_feature_comparison": str(
                    analytical_comparison_path
                ),
            },
        }

        summary_path = OUTPUT_DIR / "summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(to_jsonable(summary), f, indent=2, allow_nan=True)

        print("\n=== Geometric + analytical final metrics ===")
        print(
            f"effective_stop_rmse={learned.ANALYTICAL_CORNER_STOP_RMSE:.5f}, "
            f"effective_max_iters={learned.ANALYTICAL_CORNER_MAX_ITERS}, "
            f"initial_rmse={run_diag['initial_rmse']:.5f}, "
            f"best_rmse={online_best_rmse:.5f}, "
            f"final_restored_rmse={final_row['analytical_corner_rmse_norm']:.5f}, "
            f"best_iter={online_best_iter}, "
            f"legacy final center={final_row['center_err_px']:.2f}, "
            f"final area={final_row['area']:.1f}, "
            f"final L={final_row['analytical_L_rank']}/{final_row['analytical_L_cond']:.1f}, "
            f"reason={convergence_reason}, "
            f"bad_step_count_estimate={run_diag['bad_step_count_estimate']}, "
            f"success={success}"
        )
        print(
            "baseline geometric rmse0025: "
            f"legacy final corner={BASELINE_GEOMETRIC_RESULT['final_legacy_corner_rmse_norm']:.5f}, "
            f"legacy center={BASELINE_GEOMETRIC_RESULT['final_legacy_center_err_px']:.2f}, "
            f"area={BASELINE_GEOMETRIC_RESULT['final_area_px']:.1f}, "
            f"L_cond={BASELINE_GEOMETRIC_RESULT['final_L_cond']:.1f}"
        )
        print_known_comparison(geo_row, final_row, success)

        print("\nSaved:")
        print(summary_path)
        print(analytical_csv)
        print(milestone_csv)
        print(analytical_comparison_path)

    finally:
        print("\n[restore] restoring current_joints")
        try:
            replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                "restore_current_joints_finally",
                n_fallback_apply=1200,
                n_settle=120,
            )
            restored = True
        except Exception:
            traceback.print_exc()
        print(f"[restore] restored={restored}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        base.simulation_app.close()
