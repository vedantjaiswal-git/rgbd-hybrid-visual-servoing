#!/usr/bin/env python3
"""
Run geometric RGB-D selected handoff followed by analytical corner RGB-D IBVS.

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


KNOWN_LEARNED_ALPHA075_RESULT = {
    "pipeline": "learned_alpha075_plus_analytical_corner_ibvs",
    "start_center_err_px": 204.69,
    "start_area_px": 46189.0,
    "start_corner_rmse_norm": 0.36374,
    "start_L_cond": 75.0,
    "final_center_err_px": 13.00,
    "final_area_px": 101156.5,
    "final_corner_rmse_norm": 0.02480,
    "final_L_rank": 6,
    "final_L_cond": 11.9,
}

KNOWN_DIRECT_ANALYTICAL_RESULT = {
    "pipeline": "direct_analytical_corner_ibvs_from_current",
    "start_center_err_px": 547.25,
    "start_area_px": 14978.5,
    "start_corner_rmse_norm": 0.93276,
    "start_L_cond": 32.6,
    "final_center_err_px": 29.35,
    "final_area_px": 89813.0,
    "final_corner_rmse_norm": 0.02942,
    "final_L_rank": 6,
    "final_L_cond": 14.4,
    "iteration": 107,
}

BASELINE_GEOMETRIC_RESULT = {
    "pipeline": "geometric_rgbd_initializer_plus_analytical_corner_ibvs_baseline_rmse0025",
    "stop_rmse": 0.025,
    "final_corner_rmse_norm": 0.02197,
    "final_center_err_px": 11.66,
    "final_area_px": 98261.0,
    "final_L_cond": 39.7,
}


def safe_float(x, default=math.nan) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    return v if math.isfinite(v) else float(default)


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


def load_goal_corner_reference() -> tuple[dict, np.ndarray, np.ndarray, Path]:
    goal_mask_path = SAMPLE_DIR / "goal_extractor_outputs/top_surface_mask.png"
    goal_features_csv = SAMPLE_DIR / "goal_extractor_outputs/top_surface_features.csv"
    if not goal_mask_path.exists():
        raise FileNotFoundError(goal_mask_path)
    if not goal_features_csv.exists():
        raise FileNotFoundError(goal_features_csv)

    goal_df = pd.read_csv(goal_features_csv)
    if len(goal_df) != 1:
        raise RuntimeError(f"Expected one row in {goal_features_csv}, got {len(goal_df)}")

    goal_features = goal_df.iloc[0].to_dict()
    goal_features["mask_path"] = str(goal_mask_path)
    goal_quad = learned.corners_from_mask(goal_mask_path)
    goal_corner_norm = learned.normalize_corners(goal_quad, goal_features)
    return goal_features, goal_quad, goal_corner_norm, goal_mask_path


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
    goal_quad, rmse = learned.align_goal_quad_to_current_ibvs(current_quad, goal_quad_raw)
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
        "corner_rmse_norm": float(rmse),
        "L_rank": int(np.linalg.matrix_rank(L, tol=1e-8)),
        "L_cond": float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf"),
        "corner_depths_m": [float(x) for x in depths],
        "corner_depth_diagnostics": depth_diagnostics,
        "analytical_error_norm": float(np.linalg.norm(e)),
        "current_quad_uv": current_quad.tolist(),
        "goal_quad_uv": goal_quad.tolist(),
    }


def feature_summary(features: dict) -> dict:
    return {
        "cx": safe_float(features.get("cx")),
        "cy": safe_float(features.get("cy")),
        "area": safe_float(features.get("area")),
        "bbox_margin_px": safe_float(v8.bbox_margin_px(features)),
        "center_err_px": safe_float(v8.center_error_px(features)),
        "log_area_err": safe_float(v8.log_area_error(features)),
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


def summarize_analytical_df(df: pd.DataFrame) -> tuple[dict, dict, str, bool]:
    if df.empty:
        return {}, {}, "empty_log", False

    start = df.iloc[0].to_dict()
    final = df.iloc[-1].to_dict()

    reason = "max_or_returned"
    success = False
    final_rmse = safe_float(final.get("analytical_corner_rmse_norm", final.get("corner_rmse_norm")))
    final_center = safe_float(final.get("center_err_px"))
    final_area = safe_float(final.get("area"))
    if final_rmse <= learned.ANALYTICAL_CORNER_STOP_RMSE:
        reason = "target_rmse_reached"
        success = True
    elif final_center <= 35.0 and final_rmse <= 0.035 and final_area > 60000.0:
        reason = "good_final_visual_convergence"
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

    rmse_col = None
    for candidate in ["analytical_corner_rmse_norm", "corner_rmse_norm"]:
        if candidate in df.columns:
            rmse_col = candidate
            break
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
            "start_center_err_px": safe_float(geometric_start.get("center_err_px")),
            "start_area_px": safe_float(geometric_start.get("area")),
            "start_corner_rmse_norm": safe_float(
                geometric_start.get("analytical_corner_rmse_norm", geometric_start.get("corner_rmse_norm"))
            ),
            "start_L_cond": safe_float(geometric_start.get("analytical_L_cond", geometric_start.get("L_cond"))),
            "final_center_err_px": safe_float(geometric_final.get("center_err_px")),
            "final_area_px": safe_float(geometric_final.get("area")),
            "final_corner_rmse_norm": safe_float(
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
            f"start center={safe_float(row.get('start_center_err_px')):.2f}, "
            f"start area={safe_float(row.get('start_area_px')):.1f}, "
            f"start corner={safe_float(row.get('start_corner_rmse_norm')):.5f}, "
            f"final center={safe_float(row.get('final_center_err_px')):.2f}, "
            f"final area={safe_float(row.get('final_area_px')):.1f}, "
            f"final corner={safe_float(row.get('final_corner_rmse_norm')):.5f}, "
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

    if not SAMPLE_DIR.exists():
        raise FileNotFoundError(SAMPLE_DIR)

    metadata_path = SAMPLE_DIR / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with metadata_path.open("r", encoding="utf-8") as f:
        runtime_metadata = json.load(f)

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
            OUT_ROOT
            / f"geometric_selected_then_analytical_corner_ibvs_{SAMPLE_ID}"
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

    replay.SAMPLE_ID = SAMPLE_ID
    replay.SAMPLE_DIR = SAMPLE_DIR
    replay.OUTPUT_DIR = OUTPUT_DIR

    v8.SAMPLE_DIR = SAMPLE_DIR
    v8.DATASET_GOAL_MASK = (
        SAMPLE_DIR
        / "goal_extractor_outputs"
        / "top_surface_mask.png"
    )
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
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copy_dataset_refs()

    metadata = runtime_metadata
    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    q_goal = np.asarray(metadata["goal_joints"], dtype=float).reshape(6)
    q_geo, candidate = load_geometric_candidate()

    print("\n=== Geometric candidate ===")
    print("source:", candidate.get("candidate_source"))
    print("tag:", candidate.get("tag"))
    print("handoff_ok:", candidate.get("handoff_ok"))
    print("q_geo:", q_geo)
    print(
        "selected metrics: "
        f"cx={candidate.get('actual_cx_px')}, cy={candidate.get('actual_cy_px')}, "
        f"area={candidate.get('area_px')}, margin={candidate.get('bbox_margin_px')}, "
        f"L={candidate.get('L_rank')}/{candidate.get('L_cond')}"
    )

    goal_moment_features = v8.load_goal_moment_reference()
    goal_features, goal_quad_raw, goal_corner_norm, goal_mask_path = load_goal_corner_reference()

    print("\nOpening Isaac scene...")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(base.SingleArticulation(prim_path=ROBOT_PATH, name="ur10"))
    world.reset()

    try:
        robot.initialize()
    except Exception:
        pass

    stage = world.stage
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
                "analytical_corner_rmse_norm": geo_corner["corner_rmse_norm"],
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
            f"geo start center={geo_row['center_err_px']:.1f} area={geo_row['area']:.0f}",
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
        q_final, analytical_df = learned.run_analytical_corner_ibvs_from_alpha(
            world=world,
            robot=robot,
            q_alpha=q_geo,
            goal_moment_features=goal_moment_features,
            goal_corner_norm=goal_corner_norm,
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
                "analytical_corner_rmse_norm": final_corner["corner_rmse_norm"],
                "analytical_L_rank": final_corner["L_rank"],
                "analytical_L_cond": final_corner["L_cond"],
                "corner_depths_m": final_corner["corner_depths_m"],
            }
        )

        milestone_rows = [current_row, geo_row, final_row]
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

        summary = {
            "sample_id": SAMPLE_ID,
            "pipeline_label": "geometric_rgbd_initializer_plus_analytical_corner_ibvs",
            "q_current": q_current.tolist(),
            "q_goal": q_goal.tolist(),
            "geometric_candidate": candidate,
            "q_geometric": q_geo.tolist(),
            "dataset_goal_reference": {
                "goal_mask_path": str(goal_mask_path),
                "goal_features": {
                    "cx": safe_float(goal_features.get("cx")),
                    "cy": safe_float(goal_features.get("cy")),
                    "area": safe_float(goal_features.get("area")),
                },
                "goal_corner_norm": goal_corner_norm.tolist(),
                "goal_corner_points": goal_quad_raw.tolist(),
            },
            "settle": {
                "current": current_settle,
                "geometric_start": geometric_settle,
            },
            "current_reference": current_row,
            "geometric_start": geo_row,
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
                "initial_corner_rmse": safe_float(start_row.get("analytical_corner_rmse_norm")),
                "best_corner_rmse": online_best_rmse,
                "best_rmse_iter": online_best_iter,
                "final_best_corner_rmse": safe_float(
                    best_final_row.get("analytical_corner_rmse_norm", best_final_row.get("corner_rmse_norm"))
                ),
                "final_restored_corner_rmse": safe_float(final_row.get("analytical_corner_rmse_norm")),
                "initial_center_error": safe_float(start_row.get("center_err_px")),
                "final_center_error": safe_float(final_row.get("center_err_px")),
                "initial_area_error_log": safe_float(start_row.get("log_area_err")),
                "final_area_error_log": safe_float(final_row.get("log_area_err")),
                "iteration_count": int(max(len(analytical_df) - 1, 0)),
                "convergence_reason": convergence_reason,
                "bad_step_count_estimate": run_diag["bad_step_count_estimate"],
                "success": bool(success),
                "final_q": q_final.tolist(),
                "final_metrics": final_row,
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
            },
        }
        failure_diagnostics = (
            learned.get_analytical_corner_failure_diagnostics()
        )
        if failure_diagnostics is not None:
            summary["failure_diagnostics"] = failure_diagnostics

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
            f"final center={final_row['center_err_px']:.2f}, "
            f"final area={final_row['area']:.1f}, "
            f"final L={final_row['analytical_L_rank']}/{final_row['analytical_L_cond']:.1f}, "
            f"reason={convergence_reason}, "
            f"bad_step_count_estimate={run_diag['bad_step_count_estimate']}, "
            f"success={success}"
        )
        print(
            "baseline geometric rmse0025: "
            f"final corner={BASELINE_GEOMETRIC_RESULT['final_corner_rmse_norm']:.5f}, "
            f"center={BASELINE_GEOMETRIC_RESULT['final_center_err_px']:.2f}, "
            f"area={BASELINE_GEOMETRIC_RESULT['final_area_px']:.1f}, "
            f"L_cond={BASELINE_GEOMETRIC_RESULT['final_L_cond']:.1f}"
        )
        print_known_comparison(geo_row, final_row, success)

        print("\nSaved:")
        print(summary_path)
        print(analytical_csv)
        print(milestone_csv)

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
