import json
import traceback
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import run_learned_coarse_goal_pose_sample_0001 as replay
import run_decoupled_centroid_area_ibvs_sample_0001_v8_late_plane_normal_control as v8

base = replay.base

SAMPLE_ID = "sample_0001"
SAMPLE_DIR = replay.SAMPLE_DIR
OUT_ROOT = replay.OUT_ROOT
MODEL_PATH = replay.MODEL_PATH

OUTPUT_DIR = OUT_ROOT / "learned_alpha075_then_analytical_corner_ibvs_scale_axis_fixed_fine150_sample_0001"

ROBOT_PATH = v8.ROBOT_PATH

ALPHA = 0.75

V8_MAX_ITERS = 80
CORNER_REFINE_MAX_ITERS = 4
FINAL_POLISH_MAX_ITERS = 10

# q5 continuous-servo style refinement
# "goal_corners" compares normalized current corners to saved dataset goal corners.
# "axis_aligned_edges" tries to make the projected top-surface edges horizontal/vertical.
Q5_SERVO_OBJECTIVE = "goal_corners"
Q5_SERVO_STEP_RAD = 0.005
Q5_SERVO_INITIAL_TEST_STEP_RAD = 0.005
Q5_SERVO_MAX_STEPS = 18
Q5_SERVO_MAX_TRAVEL_RAD = 0.090
Q5_SERVO_MIN_IMPROVEMENT = 0.00035
Q5_SERVO_CENTER_WORSEN_ALLOW_PX = 25.0
Q5_SERVO_MIN_AREA_RATIO_FROM_START = 0.70

# Pipeline B: balanced scale-aware v8 selection.
# After center enters a good basin, scale is allowed to improve,
# but center and corner/skew quality remain protected.
V8_CENTER_GOOD_FOR_SCALE_SELECT_PX = 10.0
V8_CENTER_ALLOWED_DURING_SCALE_SELECT_PX = 30.0
V8_MAX_CORNER_RMSE_FOR_SCALE_SELECT = 0.092
V8_MIN_MARGIN_FOR_SCALE_SELECT = 0.0

# Final balanced recovery after q5 servo.
BALANCED_RECOVERY_MAX_STEPS = 15
BALANCED_RECOVERY_MAX_STEP_RAD = 0.006
BALANCED_RECOVERY_CENTER_HARD_LIMIT_PX = 18.0
BALANCED_RECOVERY_CORNER_HARD_LIMIT = 0.070
BALANCED_RECOVERY_CORNER_WORSEN_ALLOW = 0.008
BALANCED_RECOVERY_AREA_DROP_ALLOW_PX = 1800.0
BALANCED_RECOVERY_MIN_AREA_GAIN_ACCEPT_PX = 500.0
BALANCED_RECOVERY_MIN_SCORE_IMPROVEMENT = 0.20

# Center-priority recovery after scale-aware v8 + q5.
# Main goal: recover center while preserving the scale and corner quality gained earlier.
CENTER_PRIORITY_RECOVERY_MAX_STEPS = 18
CENTER_PRIORITY_RECOVERY_MAX_STEP_RAD = 0.006
CENTER_PRIORITY_RECOVERY_TARGET_CENTER_PX = 14.0
CENTER_PRIORITY_RECOVERY_HARD_CENTER_LIMIT_PX = 28.0
CENTER_PRIORITY_RECOVERY_MIN_AREA_PX = 60000.0
CENTER_PRIORITY_RECOVERY_MAX_AREA_DROP_PER_STEP_PX = 2500.0
CENTER_PRIORITY_RECOVERY_MAX_CORNER_RMSE = 0.060
CENTER_PRIORITY_RECOVERY_MAX_CORNER_WORSEN_FROM_START = 0.012
CENTER_PRIORITY_RECOVERY_MIN_CENTER_IMPROVEMENT_PX = 0.75

# Fast deterministic recovery based on observed successful candidates.
# From previous logs:
#   wrist_j4_+0.0035 strongly improved cx/center
#   wrist_j3_+0.0035 improved cy/center
FAST_CENTER_RECOVERY_MAX_STEPS = 12
FAST_CENTER_RECOVERY_Q4_STEP = 0.0035
FAST_CENTER_RECOVERY_Q3_STEP = 0.0035
FAST_CENTER_RECOVERY_TARGET_CENTER_PX = 14.0
FAST_CENTER_RECOVERY_MIN_AREA_PX = 60000.0
FAST_CENTER_RECOVERY_MAX_CORNER_RMSE = 0.060
FAST_CENTER_RECOVERY_MAX_CORNER_WORSEN_FROM_START = 0.012
FAST_CENTER_RECOVERY_MIN_CENTER_GAIN_PX = 0.50

# Best-pose selection
BEST_MIN_MARGIN_PX = 25.0
BEST_MAX_CENTER_ERR_PX = 20.0

# Corner refinement q5 search
Q5_CANDIDATE_DELTAS = [-0.010, 0.0, 0.010]

# Safety
MIN_MARGIN_FOR_CORNER_REFINE = 20.0
MIN_MARGIN_FOR_FINAL_POLISH = 20.0

# Scoring weights
W_CENTER = 1.0
W_LOG_AREA = 12.0
W_ETA = 350.0
W_AXIS = 60.0
W_MARGIN_RISK = 8.0
W_CORNER = 900.0


def get_actual_q6(robot):
    q = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)
    return q[:6].copy()


def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return float(default)


def copy_dataset_refs():
    for src_name, dst_name in [
        ("current_rgb.png", "dataset_current_rgb.png"),
        ("goal_rgb.png", "dataset_goal_rgb.png"),
    ]:
        src = SAMPLE_DIR / src_name
        dst = OUTPUT_DIR / dst_name
        if src.exists():
            shutil.copy2(src, dst)


def corners_from_mask(mask_path):
    mask_path = Path(mask_path)

    img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(mask_path)

    _, th = cv2.threshold(img, 1, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError(f"No contour found in mask: {mask_path}")

    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)

    if area < 50:
        raise RuntimeError(f"Contour too small in mask: {mask_path}, area={area}")

    peri = cv2.arcLength(cnt, True)

    pts = None
    for eps_factor in [0.015, 0.02, 0.025, 0.03, 0.04, 0.05]:
        approx = cv2.approxPolyDP(cnt, eps_factor * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2).astype(float)
            break

    if pts is None:
        rect = cv2.minAreaRect(cnt)
        pts = cv2.boxPoints(rect).astype(float)

    # Clockwise order around centroid.
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]

    return pts


def normalize_corners(pts, features):
    cx = safe_float(features["cx"])
    cy = safe_float(features["cy"])
    area = max(safe_float(features["area"]), 1.0)
    scale = math.sqrt(area)

    pts = np.asarray(pts, dtype=float).reshape(4, 2)
    norm = (pts - np.array([cx, cy], dtype=float)) / scale
    return norm


def best_corner_rmse(curr_norm, goal_norm):
    curr_norm = np.asarray(curr_norm, dtype=float).reshape(4, 2)
    goal_norm = np.asarray(goal_norm, dtype=float).reshape(4, 2)

    best = None

    for reverse in [False, True]:
        arr = curr_norm[::-1].copy() if reverse else curr_norm.copy()

        for shift in range(4):
            perm = np.roll(arr, -shift, axis=0)
            diff = perm - goal_norm
            rmse = float(np.sqrt(np.mean(diff ** 2)))

            if best is None or rmse < best["corner_rmse_norm"]:
                best = {
                    "corner_rmse_norm": rmse,
                    "ordered_current_norm": perm,
                    "reverse": bool(reverse),
                    "shift": int(shift),
                }

    return best


def extract_corner_metrics(features, goal_corner_norm):
    pts = corners_from_mask(features["mask_path"])
    norm = normalize_corners(pts, features)
    match = best_corner_rmse(norm, goal_corner_norm)

    return {
        "corner_points": pts,
        "corner_norm_raw": norm,
        "corner_rmse_norm": float(match["corner_rmse_norm"]),
        "corner_order_reverse": bool(match["reverse"]),
        "corner_order_shift": int(match["shift"]),
        "corner_norm_ordered": match["ordered_current_norm"],
    }


def base_metrics(features):
    return {
        "cx": safe_float(features["cx"]),
        "cy": safe_float(features["cy"]),
        "area": safe_float(features["area"]),
        "theta": safe_float(features["theta"]),
        "center_err_px": safe_float(v8.center_error_px(features)),
        "log_area_err": safe_float(v8.log_area_error(features)),
        "eta_error_norm": safe_float(features["eta_error_norm"]),
        "axis_ratio": safe_float(features["axis_ratio"]),
        "bbox_margin_px": safe_float(v8.bbox_margin_px(features)),
        "theta_moment_deg": safe_float(features["theta_moment_deg"]),
        "theta_moment_error_deg": safe_float(features["theta_moment_error_deg"]),
        "mask_path": str(features["mask_path"]),
    }


def visual_score(m, corner_rmse=None):
    margin = safe_float(m.get("bbox_margin_px", 0.0))
    margin_risk = max(0.0, 30.0 - margin)

    score = (
        W_CENTER * abs(safe_float(m["center_err_px"]))
        + W_LOG_AREA * abs(safe_float(m["log_area_err"]))
        + W_ETA * abs(safe_float(m["eta_error_norm"]))
        + W_AXIS * abs(safe_float(m["axis_ratio"]) - 1.0)
        + W_MARGIN_RISK * margin_risk
    )

    if corner_rmse is not None:
        score += W_CORNER * float(corner_rmse)

    return float(score)


def make_v8_log_row(iter_idx, features, q_cmd, q_actual, goal_corner_norm=None, stage="v8"):
    m = base_metrics(features)

    corner_data = None
    if goal_corner_norm is not None:
        try:
            corner_data = extract_corner_metrics(features, goal_corner_norm)
            m["corner_rmse_norm"] = float(corner_data["corner_rmse_norm"])
        except Exception as exc:
            m["corner_rmse_norm"] = float("nan")
            m["corner_error"] = str(exc)

    row = {
        "stage": stage,
        "iter": int(iter_idx),
        **m,
        "q_cmd0": float(q_cmd[0]),
        "q_cmd1": float(q_cmd[1]),
        "q_cmd2": float(q_cmd[2]),
        "q_cmd3": float(q_cmd[3]),
        "q_cmd4": float(q_cmd[4]),
        "q_cmd5": float(q_cmd[5]),
        "q_actual0": float(q_actual[0]),
        "q_actual1": float(q_actual[1]),
        "q_actual2": float(q_actual[2]),
        "q_actual3": float(q_actual[3]),
        "q_actual4": float(q_actual[4]),
        "q_actual5": float(q_actual[5]),
    }

    row["score_no_corner"] = visual_score(row)
    if "corner_rmse_norm" in row and np.isfinite(row["corner_rmse_norm"]):
        row["score_with_corner"] = visual_score(row, row["corner_rmse_norm"])
    else:
        row["score_with_corner"] = float("nan")

    return row


def select_best_v8_row(df):
    """
    Balanced Pipeline B selector.

    It does not choose best-center only and does not choose max-area blindly.
    Once center becomes good enough, it allows more scale, but rejects views
    with bad corner/skew quality.
    """
    d = df.copy()

    center_good = d[d["center_err_px"] <= V8_CENTER_GOOD_FOR_SCALE_SELECT_PX].copy()

    if len(center_good) == 0:
        print("Balanced selector: center never reached good threshold; falling back to best-center row.")
        return d.sort_values("center_err_px", ascending=True).iloc[0].to_dict()

    first_good_iter = int(center_good["iter"].min())

    # If edge-axis error is not available in v8 rows, set to zero.
    # q5/corner stage still measures it later.
    if "edge_axis_alignment_error_deg" not in d.columns:
        d["edge_axis_alignment_error_deg"] = 0.0

    candidates = d[
        (d["iter"] >= first_good_iter)
        & (d["center_err_px"] <= V8_CENTER_ALLOWED_DURING_SCALE_SELECT_PX)
        & (d["corner_rmse_norm"].notna())
        & (d["corner_rmse_norm"] <= V8_MAX_CORNER_RMSE_FOR_SCALE_SELECT)
    ].copy()

    # Prefer avoiding boundary-touching if there are any non-boundary candidates.
    margin_candidates = candidates[candidates["bbox_margin_px"] >= V8_MIN_MARGIN_FOR_SCALE_SELECT].copy()
    if len(margin_candidates) > 0:
        candidates = margin_candidates

    if len(candidates) == 0:
        print("Balanced selector: no balanced candidates found; falling back to best-center after center-good.")
        candidates = d[d["iter"] >= first_good_iter].copy()

    candidates["abs_log_area_err"] = candidates["log_area_err"].abs()

    # Balanced but scale-aware tradeoff.
    #
    # Important:
    # - corner_rmse is protected by the hard threshold above
    # - center is allowed to worsen up to 30 px
    # - after center entered the basin, area must matter more strongly
    #
    # This prevents the selector from always choosing iter 24/25 just because
    # it has the absolute best center.
    candidates["balanced_v8_select_score"] = (
        45.0 * candidates["abs_log_area_err"]
        + 0.25 * candidates["center_err_px"]
        + 450.0 * candidates["corner_rmse_norm"]
        + 2.0 * candidates["edge_axis_alignment_error_deg"].abs()
        + 80.0 * candidates["eta_error_norm"]
        + 30.0 * (candidates["axis_ratio"] - 1.0).abs()
    )

    chosen = candidates.sort_values(
        ["balanced_v8_select_score", "abs_log_area_err", "corner_rmse_norm", "center_err_px"],
        ascending=[True, True, True, True],
    ).iloc[0].to_dict()

    print("\n=== Balanced Pipeline B v8 selector ===")
    print(f"first center-good iter: {first_good_iter}")
    print(f"chosen iter: {int(chosen['iter'])}")
    print(
        f"chosen: cx={chosen['cx']:.1f}, cy={chosen['cy']:.1f}, "
        f"area={chosen['area']:.1f}, center={chosen['center_err_px']:.2f}, "
        f"logA={chosen['log_area_err']:+.3f}, corner={chosen['corner_rmse_norm']:.5f}, "
        f"edge_axis={chosen.get('edge_axis_alignment_error_deg', float('nan')):.3f}, "
        f"margin={chosen['bbox_margin_px']:.1f}, "
        f"score={chosen['balanced_v8_select_score']:.3f}"
    )

    return chosen


def compute_v8_step(robot, world, features):
    c_err = v8.center_error_px(features)
    eta_err = float(features["eta_error_norm"])
    axis_ratio = float(features["axis_ratio"])

    q_wrist, ex_px, ey_px = v8.compute_wrist_centering_step(features)

    shape_wrist_scale = 1.0
    if eta_err > v8.SHAPE_HARD_BLOCK_ERROR_NORM or axis_ratio > v8.AXIS_RATIO_HARD_BLOCK:
        shape_wrist_scale = 0.25
    elif eta_err > v8.SHAPE_BLOCK_STRONG_ERROR_NORM or axis_ratio > v8.AXIS_RATIO_BLOCK_STRONG:
        shape_wrist_scale = 0.50
    elif eta_err > v8.SHAPE_WARN_ERROR_NORM:
        shape_wrist_scale = 0.75

    q_wrist = q_wrist * shape_wrist_scale

    (
        q_area,
        q_area_raw,
        predicted_twist,
        geom,
        distance_m,
        area_log_err_for_cmd,
        approach_mode,
        approach_limit,
    ) = v8.compute_area_approach_step(
        robot=robot,
        world=world,
        features=features,
        center_err=c_err,
        shape_error={
            "eta_error_norm": eta_err,
            "axis_ratio": axis_ratio,
        },
    )

    try:
        q_shape, q_shape_raw, shape_actual_twist, normal_info = v8.compute_plane_normal_shape_step(
            robot=robot,
            world=world,
            features=features,
            goal_plane_normal_camera=v8.load_goal_plane_normal_reference(),
        )
    except Exception:
        q_shape = np.zeros(6, dtype=float)
        normal_info = {
            "normal_angle_error_deg": float("nan"),
            "plane_shape_active": False,
        }

    q_raw = q_wrist + q_area + q_shape
    q_step = v8.scale_joint_step(q_raw, v8.MAX_TOTAL_JOINT_STEP_RAD)

    info = {
        "center_err_px": float(c_err),
        "ex_px": float(ex_px),
        "ey_px": float(ey_px),
        "shape_wrist_scale": float(shape_wrist_scale),
        "approach_mode": approach_mode,
        "approach_distance_m": float(distance_m),
        "approach_limit_m": float(approach_limit),
        "normal_angle_error_deg": safe_float(normal_info.get("normal_angle_error_deg", np.nan)),
        "plane_shape_active": bool(normal_info.get("plane_shape_active", False)),
        "max_abs_step": float(np.max(np.abs(q_step))),
    }

    return q_step, info


def run_v8_from_alpha(world, robot, q_alpha, goal_moment_features, goal_corner_norm):
    rows = []
    q_cmd = q_alpha.copy()

    print("\n=== Stage 2: v8 refinement from learned alpha pose ===")

    for it in range(V8_MAX_ITERS + 1):
        label = f"v8_iter_{it:03d}"
        features = v8.capture_features_with_moments(label, OUTPUT_DIR, goal_moment_features)
        q_actual = get_actual_q6(robot)

        row = make_v8_log_row(
            iter_idx=it,
            features=features,
            q_cmd=q_cmd,
            q_actual=q_actual,
            goal_corner_norm=goal_corner_norm,
            stage="v8",
        )

        rows.append(row)

        print(
            f"v8 iter {it:03d}: "
            f"cx={row['cx']:.1f}, cy={row['cy']:.1f}, area={row['area']:.1f}, "
            f"center={row['center_err_px']:.2f}, logA={row['log_area_err']:+.3f}, "
            f"eta={row['eta_error_norm']:.5f}, axis={row['axis_ratio']:.3f}, "
            f"margin={row['bbox_margin_px']:.1f}, "
            f"corner={row.get('corner_rmse_norm', float('nan')):.5f}"
        )

        seg_valid, seg_reason = v8.is_segmentation_valid(features)
        if not seg_valid:
            print(f"Stopping v8: segmentation invalid: {seg_reason}")
            break

        if it >= V8_MAX_ITERS:
            break

        q_step, step_info = compute_v8_step(robot, world, features)

        q_cmd = q_cmd + q_step
        v8.apply_q(world, robot, q_cmd, n_steps=v8.N_STEPS_COMMAND)

    return pd.DataFrame(rows)



def edge_axis_alignment_error_deg_from_pts(pts):
    """
    Measures how close the quadrilateral edges are to horizontal/vertical image axes.
    0 deg means every edge is axis-aligned.
    This is only a diagnostic/optional objective; the thesis-aligned objective is goal-corner RMSE.
    """
    pts = np.asarray(pts, dtype=float).reshape(4, 2)

    errs = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])

        ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0

        # Distance to closest axis direction: 0, 90, or 180.
        err = min(abs(ang - 0.0), abs(ang - 90.0), abs(ang - 180.0))
        errs.append(err)

    return float(np.mean(errs))


def add_edge_axis_metric_to_row(row):
    try:
        pts = corners_from_mask(row["mask_path"])
        row["edge_axis_alignment_error_deg"] = edge_axis_alignment_error_deg_from_pts(pts)
    except Exception as exc:
        row["edge_axis_alignment_error_deg"] = float("nan")
        row["edge_axis_error_message"] = str(exc)

    return row


def q5_servo_objective_value(row):
    if Q5_SERVO_OBJECTIVE == "axis_aligned_edges":
        return safe_float(row.get("edge_axis_alignment_error_deg", np.nan))

    # Default thesis-aligned objective.
    return safe_float(row.get("corner_rmse_norm", np.nan))


def q5_servo_row_is_valid(row, start_center_err, start_area):
    obj = q5_servo_objective_value(row)

    if not np.isfinite(obj):
        return False, "objective not finite"

    if not np.isfinite(row.get("corner_rmse_norm", np.nan)):
        return False, "corner rmse not finite"

    if safe_float(row.get("area", 0.0)) < Q5_SERVO_MIN_AREA_RATIO_FROM_START * float(start_area):
        return False, "area dropped too much"

    if safe_float(row.get("center_err_px", 1e9)) > float(start_center_err) + Q5_SERVO_CENTER_WORSEN_ALLOW_PX:
        return False, "center worsened too much"

    # Important: do NOT reject just because bottom bbox margin is zero.
    # Dataset goal views can be near bottom boundary.
    return True, ""


def capture_q5_servo_row(label, iter_idx, q_cmd, robot, goal_moment_features, goal_corner_norm, stage):
    f = v8.capture_features_with_moments(
        label,
        OUTPUT_DIR,
        goal_moment_features,
    )

    q_actual = get_actual_q6(robot)

    row = make_v8_log_row(
        iter_idx=iter_idx,
        features=f,
        q_cmd=q_cmd,
        q_actual=q_actual,
        goal_corner_norm=goal_corner_norm,
        stage=stage,
    )

    row = add_edge_axis_metric_to_row(row)
    row["q5_servo_objective"] = Q5_SERVO_OBJECTIVE
    row["objective_error"] = q5_servo_objective_value(row)

    return row


def run_q5_corner_refinement(world, robot, q_start, goal_moment_features, goal_corner_norm):
    """
    Fast q5 one-direction visual servo.

    This replaces the slow brute-force q5 search.
    It behaves like constant small q5 motion with live visual feedback:
      1. test q5 +small and -small once
      2. choose the direction that improves the visual objective
      3. keep stepping q5 in that direction
      4. stop when objective stops improving
      5. restore best observed q5 pose
    """
    print("\n=== Stage 4: q5 continuous-servo corner/theta refinement ===")
    print(f"Q5_SERVO_OBJECTIVE = {Q5_SERVO_OBJECTIVE}")
    print(f"Q5_SERVO_STEP_RAD = {Q5_SERVO_STEP_RAD}")
    print(f"Q5_SERVO_MAX_STEPS = {Q5_SERVO_MAX_STEPS}")

    rows = []

    q_current = np.asarray(q_start, dtype=float).reshape(6).copy()

    replay.settle_to_joint_pose(
        world,
        robot,
        q_current,
        "q5_servo_start_pose",
        n_fallback_apply=1000,
        n_settle=120,
    )

    start_row = capture_q5_servo_row(
        label="q5_servo_start_pose",
        iter_idx=0,
        q_cmd=q_current,
        robot=robot,
        goal_moment_features=goal_moment_features,
        goal_corner_norm=goal_corner_norm,
        stage="q5_servo_start",
    )

    start_center_err = float(start_row["center_err_px"])
    start_area = float(start_row["area"])

    start_valid, start_reason = q5_servo_row_is_valid(start_row, start_center_err, start_area)
    start_row["valid_for_q5_servo"] = bool(start_valid)
    start_row["valid_reason"] = start_reason
    rows.append(start_row)

    print(
        f"q5 servo start: "
        f"cx={start_row['cx']:.1f}, cy={start_row['cy']:.1f}, area={start_row['area']:.1f}, "
        f"center={start_row['center_err_px']:.2f}, margin={start_row['bbox_margin_px']:.1f}, "
        f"theta={start_row['theta']:.2f}, edge_axis={start_row['edge_axis_alignment_error_deg']:.3f}, "
        f"corner={start_row['corner_rmse_norm']:.5f}, objective={start_row['objective_error']:.5f}"
    )

    if not start_valid:
        print(f"Start row invalid for q5 servo: {start_reason}")
        return q_current.copy(), pd.DataFrame(rows)

    best_row = dict(start_row)
    best_q = q_current.copy()
    best_obj = float(start_row["objective_error"])

    # ----------------------------------------------------------------------
    # Step 1: test only two directions once.
    # ----------------------------------------------------------------------
    direction_candidates = []

    for direction in [-1.0, 1.0]:
        q_test = q_current.copy()
        q_test[5] += direction * Q5_SERVO_INITIAL_TEST_STEP_RAD

        label = f"q5_servo_direction_test_{'plus' if direction > 0 else 'minus'}"

        replay.settle_to_joint_pose(
            world,
            robot,
            q_test,
            label,
            n_fallback_apply=700,
            n_settle=80,
        )

        row = capture_q5_servo_row(
            label=label,
            iter_idx=0,
            q_cmd=q_test,
            robot=robot,
            goal_moment_features=goal_moment_features,
            goal_corner_norm=goal_corner_norm,
            stage="q5_direction_test",
        )

        valid, reason = q5_servo_row_is_valid(row, start_center_err, start_area)
        row["q5_direction"] = float(direction)
        row["q5_delta_from_start"] = float(q_test[5] - q_current[5])
        row["valid_for_q5_servo"] = bool(valid)
        row["valid_reason"] = reason
        rows.append(row)

        print(
            f"direction test {direction:+.0f}: "
            f"objective={row['objective_error']:.5f}, "
            f"corner={row['corner_rmse_norm']:.5f}, "
            f"edge_axis={row['edge_axis_alignment_error_deg']:.3f}, "
            f"center={row['center_err_px']:.2f}, "
            f"valid={valid}, reason={reason}"
        )

        if valid:
            direction_candidates.append(row)

    # Return to start before choosing direction.
    replay.settle_to_joint_pose(
        world,
        robot,
        q_current,
        "q5_servo_return_to_start_after_direction_test",
        n_fallback_apply=600,
        n_settle=80,
    )

    if len(direction_candidates) == 0:
        print("No valid q5 direction candidate. Stopping q5 servo.")
        return q_current.copy(), pd.DataFrame(rows)

    direction_candidates = sorted(direction_candidates, key=lambda r: float(r["objective_error"]))
    best_direction_row = direction_candidates[0]
    direction = float(best_direction_row["q5_direction"])

    if float(best_direction_row["objective_error"]) >= best_obj - Q5_SERVO_MIN_IMPROVEMENT:
        print("Neither q5 direction improved enough. Stopping q5 servo.")
        return q_current.copy(), pd.DataFrame(rows)

    print(f"Selected q5 direction: {direction:+.0f}")

    # ----------------------------------------------------------------------
    # Step 2: continuously step in selected direction.
    # ----------------------------------------------------------------------
    q_servo_start = q_current.copy()

    for step_idx in range(1, Q5_SERVO_MAX_STEPS + 1):
        q_next = q_current.copy()
        q_next[5] += direction * Q5_SERVO_STEP_RAD

        total_travel = abs(float(q_next[5] - q_servo_start[5]))

        if total_travel > Q5_SERVO_MAX_TRAVEL_RAD:
            print(f"Stopping q5 servo: max q5 travel reached ({total_travel:.4f} rad).")
            break

        label = f"q5_servo_step_{step_idx:03d}"

        replay.settle_to_joint_pose(
            world,
            robot,
            q_next,
            label,
            n_fallback_apply=650,
            n_settle=70,
        )

        row = capture_q5_servo_row(
            label=label,
            iter_idx=step_idx,
            q_cmd=q_next,
            robot=robot,
            goal_moment_features=goal_moment_features,
            goal_corner_norm=goal_corner_norm,
            stage="q5_servo_step",
        )

        valid, reason = q5_servo_row_is_valid(row, start_center_err, start_area)
        row["q5_direction"] = float(direction)
        row["q5_delta_from_start"] = float(q_next[5] - q_servo_start[5])
        row["valid_for_q5_servo"] = bool(valid)
        row["valid_reason"] = reason
        rows.append(row)

        obj = float(row["objective_error"])

        print(
            f"q5 servo step {step_idx:03d}: "
            f"q5_delta={row['q5_delta_from_start']:+.4f}, "
            f"objective={obj:.5f}, "
            f"corner={row['corner_rmse_norm']:.5f}, "
            f"edge_axis={row['edge_axis_alignment_error_deg']:.3f}, "
            f"center={row['center_err_px']:.2f}, "
            f"area={row['area']:.1f}, "
            f"margin={row['bbox_margin_px']:.1f}, "
            f"valid={valid}"
        )

        if not valid:
            print(f"Stopping q5 servo: invalid row: {reason}")
            break

        if obj < best_obj - Q5_SERVO_MIN_IMPROVEMENT:
            best_obj = obj
            best_row = dict(row)
            best_q = np.array(
                [
                    row["q_actual0"],
                    row["q_actual1"],
                    row["q_actual2"],
                    row["q_actual3"],
                    row["q_actual4"],
                    row["q_actual5"],
                ],
                dtype=float,
            )
            q_current = q_next.copy()
        else:
            print("Stopping q5 servo: objective stopped improving.")
            break

    # ----------------------------------------------------------------------
    # Restore best observed q5 pose.
    # ----------------------------------------------------------------------
    print("\nRestoring best q5-servo pose:")
    print(
        f"best objective={best_obj:.5f}, "
        f"corner={best_row['corner_rmse_norm']:.5f}, "
        f"edge_axis={best_row['edge_axis_alignment_error_deg']:.3f}, "
        f"center={best_row['center_err_px']:.2f}, "
        f"area={best_row['area']:.1f}, "
        f"margin={best_row['bbox_margin_px']:.1f}"
    )
    print("best q:", best_q)

    replay.settle_to_joint_pose(
        world,
        robot,
        best_q,
        "q5_servo_best_restored",
        n_fallback_apply=1000,
        n_settle=120,
    )

    restored_row = capture_q5_servo_row(
        label="q5_servo_best_restored",
        iter_idx=999,
        q_cmd=best_q,
        robot=robot,
        goal_moment_features=goal_moment_features,
        goal_corner_norm=goal_corner_norm,
        stage="q5_servo_best_restored",
    )

    restored_row = add_edge_axis_metric_to_row(restored_row)
    restored_valid, restored_reason = q5_servo_row_is_valid(restored_row, start_center_err, start_area)
    restored_row["valid_for_q5_servo"] = bool(restored_valid)
    restored_row["valid_reason"] = restored_reason
    rows.append(restored_row)

    return best_q.copy(), pd.DataFrame(rows)

def fast_recovery_score(row):
    center = safe_float(row.get("center_err_px", 1e9))
    log_area = abs(safe_float(row.get("log_area_err", 1e9)))
    corner = safe_float(row.get("corner_rmse_norm", 1e9))
    eta = safe_float(row.get("eta_error_norm", 1e9))
    axis = abs(safe_float(row.get("axis_ratio", 1.0)) - 1.0)
    edge = safe_float(row.get("edge_axis_alignment_error_deg", 0.0))

    if not np.isfinite(edge):
        edge = 0.0

    return float(
        5.0 * center
        + 6.0 * log_area
        + 520.0 * corner
        + 100.0 * eta
        + 30.0 * axis
        + 0.7 * edge
    )


def fast_candidate_valid(candidate_row, current_row, start_row):
    center = float(candidate_row["center_err_px"])
    current_center = float(current_row["center_err_px"])
    center_gain = current_center - center

    area = float(candidate_row["area"])
    corner = float(candidate_row["corner_rmse_norm"])
    start_corner = float(start_row["corner_rmse_norm"])

    if not np.isfinite(corner):
        return False, "corner rmse invalid"

    if area < FAST_CENTER_RECOVERY_MIN_AREA_PX:
        return False, f"area below floor: {area:.1f}"

    if corner > FAST_CENTER_RECOVERY_MAX_CORNER_RMSE:
        return False, f"corner too high: {corner:.5f}"

    if corner > start_corner + FAST_CENTER_RECOVERY_MAX_CORNER_WORSEN_FROM_START:
        return False, f"corner worsened too much from start: {corner:.5f}"

    if center_gain < FAST_CENTER_RECOVERY_MIN_CENTER_GAIN_PX:
        return False, f"center gain too small: {center_gain:.2f}"

    return True, "center improved under area/corner constraints"


def choose_fast_recovery_candidates(current_row):
    """
    Deterministic candidates from previous diagnostic result.

    q4 + step mainly improved cx/center.
    q3 + step mainly improved cy/center.

    Test only these two each iteration, instead of exhaustive candidate rollout.
    """
    candidates = []

    q4 = np.zeros(6, dtype=float)
    q4[4] = FAST_CENTER_RECOVERY_Q4_STEP
    candidates.append(("fast_q4_plus", q4))

    q3 = np.zeros(6, dtype=float)
    q3[3] = FAST_CENTER_RECOVERY_Q3_STEP
    candidates.append(("fast_q3_plus", q3))

    # A small combined option can reduce number of iterations if both are helpful.
    q34 = np.zeros(6, dtype=float)
    q34[3] = FAST_CENTER_RECOVERY_Q3_STEP * 0.65
    q34[4] = FAST_CENTER_RECOVERY_Q4_STEP * 0.65
    candidates.append(("fast_q3q4_plus_blend", q34))

    return candidates


def run_short_v8_polish(world, robot, q_start, goal_moment_features, goal_corner_norm):
    """
    Stage 5: fast deterministic center recovery.

    This replaces the slow exhaustive candidate stage with a small deterministic
    q4/q3 sequence discovered from the previous candidate log.

    Goal:
      - recover center below about 14 px
      - keep area above 60k
      - keep corner RMSE below about 0.06
    """
    print("\n=== Stage 5: fast deterministic q4/q3 center recovery ===")

    rows = []
    q_current = np.asarray(q_start, dtype=float).reshape(6).copy()

    replay.settle_to_joint_pose(
        world,
        robot,
        q_current,
        "fast_center_recovery_start_pose",
        n_fallback_apply=1000,
        n_settle=140,
    )

    start_features = v8.capture_features_with_moments(
        "fast_center_recovery_start_pose",
        OUTPUT_DIR,
        goal_moment_features,
    )

    start_row = make_v8_log_row(
        iter_idx=0,
        features=start_features,
        q_cmd=q_current,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="fast_center_recovery_start",
    )
    start_row = add_edge_axis_metric_to_row(start_row)
    start_row["fast_recovery_score"] = fast_recovery_score(start_row)
    rows.append(start_row)

    best_q = q_current.copy()
    best_row = dict(start_row)
    best_score = float(start_row["fast_recovery_score"])

    print(
        f"fast recovery start: cx={start_row['cx']:.1f}, cy={start_row['cy']:.1f}, "
        f"area={start_row['area']:.1f}, center={start_row['center_err_px']:.2f}, "
        f"corner={start_row['corner_rmse_norm']:.5f}, "
        f"score={best_score:.3f}"
    )

    for it in range(FAST_CENTER_RECOVERY_MAX_STEPS):
        current_features = v8.capture_features_with_moments(
            f"fast_center_recovery_iter_{it:03d}_current",
            OUTPUT_DIR,
            goal_moment_features,
        )

        current_row = make_v8_log_row(
            iter_idx=it,
            features=current_features,
            q_cmd=q_current,
            q_actual=get_actual_q6(robot),
            goal_corner_norm=goal_corner_norm,
            stage="fast_center_recovery_current",
        )
        current_row = add_edge_axis_metric_to_row(current_row)
        current_row["fast_recovery_score"] = fast_recovery_score(current_row)
        rows.append(current_row)

        print(
            f"\nfast iter {it:03d} current: "
            f"cx={current_row['cx']:.1f}, cy={current_row['cy']:.1f}, "
            f"area={current_row['area']:.1f}, center={current_row['center_err_px']:.2f}, "
            f"corner={current_row['corner_rmse_norm']:.5f}, "
            f"score={current_row['fast_recovery_score']:.3f}"
        )

        if float(current_row["center_err_px"]) <= FAST_CENTER_RECOVERY_TARGET_CENTER_PX:
            print("Stopping fast recovery: target center reached.")
            best_q = q_current.copy()
            best_row = dict(current_row)
            break

        candidates = choose_fast_recovery_candidates(current_row)

        best_candidate = None

        for cand_idx, (label, q_step) in enumerate(candidates):
            q_candidate = q_current + q_step

            replay.settle_to_joint_pose(
                world,
                robot,
                q_candidate,
                f"fast_center_recovery_iter_{it:03d}_{cand_idx:02d}_{label}",
                n_fallback_apply=700,
                n_settle=80,
            )

            candidate_features = v8.capture_features_with_moments(
                f"fast_center_recovery_iter_{it:03d}_{cand_idx:02d}_{label}",
                OUTPUT_DIR,
                goal_moment_features,
            )

            candidate_row = make_v8_log_row(
                iter_idx=it,
                features=candidate_features,
                q_cmd=q_candidate,
                q_actual=get_actual_q6(robot),
                goal_corner_norm=goal_corner_norm,
                stage=f"fast_center_candidate_{label}",
            )
            candidate_row = add_edge_axis_metric_to_row(candidate_row)
            candidate_row["candidate_label"] = label
            candidate_row["fast_recovery_score"] = fast_recovery_score(candidate_row)
            candidate_row["area_gain_px"] = float(candidate_row["area"] - current_row["area"])
            candidate_row["center_change_px"] = float(candidate_row["center_err_px"] - current_row["center_err_px"])
            candidate_row["corner_change"] = float(candidate_row["corner_rmse_norm"] - current_row["corner_rmse_norm"])
            candidate_row["step_norm"] = float(np.linalg.norm(q_step))
            candidate_row["step_max_abs"] = float(np.max(np.abs(q_step)))

            valid, reason = fast_candidate_valid(
                candidate_row,
                current_row,
                start_row=start_row,
            )

            candidate_row["accepted"] = False
            candidate_row["accept_reason"] = reason
            rows.append(candidate_row)

            print(
                f"  candidate {label}: "
                f"center={candidate_row['center_err_px']:.2f} "
                f"({candidate_row['center_change_px']:+.2f}), "
                f"area={candidate_row['area']:.1f} "
                f"({candidate_row['area_gain_px']:+.1f}), "
                f"corner={candidate_row['corner_rmse_norm']:.5f} "
                f"({candidate_row['corner_change']:+.5f}), "
                f"valid={valid}, reason={reason}"
            )

            # Restore current before next candidate.
            replay.settle_to_joint_pose(
                world,
                robot,
                q_current,
                f"fast_center_recovery_iter_{it:03d}_restore_after_{cand_idx:02d}",
                n_fallback_apply=400,
                n_settle=50,
            )

            if not valid:
                continue

            if best_candidate is None:
                best_candidate = dict(candidate_row)
            else:
                # Choose best valid candidate by center first, score second, area third.
                cur_tuple = (
                    float(candidate_row["center_err_px"]),
                    float(candidate_row["fast_recovery_score"]),
                    -float(candidate_row["area"]),
                )
                best_tuple = (
                    float(best_candidate["center_err_px"]),
                    float(best_candidate["fast_recovery_score"]),
                    -float(best_candidate["area"]),
                )
                if cur_tuple < best_tuple:
                    best_candidate = dict(candidate_row)

        if best_candidate is None:
            print("Stopping fast recovery: no valid deterministic candidate.")
            break

        q_current = np.array(
            [
                best_candidate["q_actual0"],
                best_candidate["q_actual1"],
                best_candidate["q_actual2"],
                best_candidate["q_actual3"],
                best_candidate["q_actual4"],
                best_candidate["q_actual5"],
            ],
            dtype=float,
        )

        print(
            f"ACCEPT fast candidate: {best_candidate['candidate_label']} "
            f"center={best_candidate['center_err_px']:.2f}, "
            f"area={best_candidate['area']:.1f}, "
            f"corner={best_candidate['corner_rmse_norm']:.5f}"
        )

        replay.settle_to_joint_pose(
            world,
            robot,
            q_current,
            f"fast_center_recovery_iter_{it:03d}_accepted",
            n_fallback_apply=700,
            n_settle=80,
        )

        if float(best_candidate["fast_recovery_score"]) < best_score:
            best_score = float(best_candidate["fast_recovery_score"])
            best_q = q_current.copy()
            best_row = dict(best_candidate)

    print("\nRestoring best fast center-recovery pose:")
    print(best_q)
    replay.settle_to_joint_pose(
        world,
        robot,
        best_q,
        "fast_center_recovery_best_restored",
        n_fallback_apply=1000,
        n_settle=140,
    )

    restored_features = v8.capture_features_with_moments(
        "fast_center_recovery_best_restored",
        OUTPUT_DIR,
        goal_moment_features,
    )

    restored_row = make_v8_log_row(
        iter_idx=999,
        features=restored_features,
        q_cmd=best_q,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="fast_center_recovery_best_restored",
    )
    restored_row = add_edge_axis_metric_to_row(restored_row)
    restored_row["fast_recovery_score"] = fast_recovery_score(restored_row)
    rows.append(restored_row)

    return best_q.copy(), pd.DataFrame(rows)




# Aliases used by analytical corner IBVS helper code.
# The original scripts use several naming conventions, so keep these explicit.
DATASET_SAMPLE_DIR = Path.home() / "thesis_ws/dataset/dataset_A_clean_cuboid_v2/sample_0001"
CAMERA_PRIM_PATH = "/World/ur10/ee_link/EIH_Camera"
CAMERA_FX = 606.32611084
CAMERA_FY = 606.06768799
CAMERA_CX = 636.87774658
CAMERA_CY = 366.11541748

# Analytical RGB-D corner IBVS after learned alpha pose.
ANALYTICAL_CORNER_MAX_ITERS = 150
ANALYTICAL_CORNER_LAMBDA = 0.06
ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD = 0.004
ANALYTICAL_CORNER_ITER_SETTLE_STEPS = 120
ANALYTICAL_CORNER_MIN_DEPTH = 0.05
ANALYTICAL_CORNER_MAX_DEPTH = 5.0
ANALYTICAL_CORNER_DEPTH_WINDOW = 8

# Robust corner-depth association.
# Exact fitted quad vertices lie on the segmentation boundary, where a one-pixel
# change can sample table/background depth. Keep the image feature at the true
# corner, but move only the depth-sampling location inward toward the quad
# center and use the median of valid masked pixels in a local patch.
ANALYTICAL_CORNER_DEPTH_INWARD_FRACTION = 0.15
ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX = 4
ANALYTICAL_CORNER_DEPTH_MIN_VALID_PIXELS = 5
ANALYTICAL_CORNER_DEPTH_OUTLIER_THRESHOLD_M = 0.10

ANALYTICAL_CORNER_STOP_RMSE = 0.025
ANALYTICAL_CORNER_MIN_IMPROVEMENT = 0.0005
ANALYTICAL_CORNER_MAX_CENTER_ERR_PX = 300.0
ANALYTICAL_CORNER_MIN_AREA_PX = 18000.0
ANALYTICAL_CORNER_MAX_BAD_STEPS = 12

# Object dimensions are [length, width, height]. Dataset A's historical cube
# remains the fallback. A top is square only when its physical side lengths are
# equal within 0.1 mm; projected image aspect ratio is intentionally irrelevant.
ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M = (0.10, 0.10, 0.10)
ANALYTICAL_CORNER_SQUARE_DIMENSION_TOLERANCE_M = 1e-4
ANALYTICAL_CORNER_LAST_ALIGNMENT_DIAGNOSTICS = {}


# =============================================================================
# Analytical RGB-D corner IBVS helpers
# =============================================================================

def order_points_clockwise_ibvs(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    pts = np.roll(pts, -start, axis=0)
    return pts.astype(np.float32)


def configure_analytical_corner_object_dimensions(object_dimensions_m):
    global ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M
    dimensions = tuple(float(value) for value in object_dimensions_m)
    if len(dimensions) != 3 or not all(
        np.isfinite(value) and value > 0.0 for value in dimensions
    ):
        raise ValueError(
            "object_dimensions_m must contain positive finite "
            "[length, width, height]"
        )
    ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M = dimensions
    return object_top_symmetry_ibvs(dimensions)


def object_top_symmetry_ibvs(object_dimensions_m=None):
    dimensions = (
        ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M
        if object_dimensions_m is None
        else tuple(float(value) for value in object_dimensions_m)
    )
    if len(dimensions) != 3 or not all(
        np.isfinite(value) and value > 0.0 for value in dimensions
    ):
        raise ValueError(
            "object_dimensions_m must contain positive finite "
            "[length, width, height]"
        )
    length_m, width_m, _height_m = dimensions
    aspect_ratio = max(length_m, width_m) / min(length_m, width_m)
    square = abs(length_m - width_m) <= (
        ANALYTICAL_CORNER_SQUARE_DIMENSION_TOLERANCE_M
    )
    return {
        "object_top_symmetry": "square_d4" if square else "rectangle_c2",
        "object_top_aspect_ratio": float(aspect_ratio),
        "object_dimensions_m": [float(value) for value in dimensions],
        "square_dimension_tolerance_m": float(
            ANALYTICAL_CORNER_SQUARE_DIMENSION_TOLERANCE_M
        ),
    }


def corner_permutation_specs_ibvs(pts, object_dimensions_m=None):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    symmetry = object_top_symmetry_ibvs(object_dimensions_m)
    square = symmetry["object_top_symmetry"] == "square_d4"
    considered = []
    rejected = []
    for flip in [False, True]:
        p = pts[::-1].copy() if flip else pts.copy()
        for k in range(4):
            name = f"{'reversed_' if flip else ''}shift_{k}"
            preserves_axes = bool(square or k % 2 == 0)
            spec = {
                "name": name,
                "points": np.roll(p, -k, axis=0),
                "reversed_winding": bool(flip),
                "cyclic_shift": int(k),
                "preserves_axes": preserves_axes,
            }
            if preserves_axes:
                considered.append(spec)
            else:
                rejected.append(spec)
    return symmetry, considered, rejected


def all_cyclic_orders_ibvs(pts, object_dimensions_m=None):
    _symmetry, considered, _rejected = corner_permutation_specs_ibvs(
        pts,
        object_dimensions_m=object_dimensions_m,
    )
    return [spec["points"].copy() for spec in considered]


def normalize_uv_points_ibvs(pts_uv):
    pts_uv = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    x = (pts_uv[:, 0] - CAMERA_CX) / CAMERA_FX
    y = (pts_uv[:, 1] - CAMERA_CY) / CAMERA_FY
    return np.stack([x, y], axis=1)


def corner_rmse_norm_uv_ibvs(current_uv, goal_uv):
    c = normalize_uv_points_ibvs(current_uv)
    g = normalize_uv_points_ibvs(goal_uv)
    return float(np.sqrt(np.mean(np.sum((c - g) ** 2, axis=1))))


def align_goal_quad_to_current_ibvs(
    current_uv,
    goal_uv,
    object_dimensions_m=None,
    *,
    return_diagnostics=False,
):
    global ANALYTICAL_CORNER_LAST_ALIGNMENT_DIAGNOSTICS
    symmetry, considered, rejected = corner_permutation_specs_ibvs(
        goal_uv,
        object_dimensions_m=object_dimensions_m,
    )
    best = None
    for spec in considered:
        g = spec["points"]
        rmse = corner_rmse_norm_uv_ibvs(current_uv, g)
        if best is None or rmse < best[0]:
            best = (rmse, g.copy(), spec)
    if best is None:
        raise RuntimeError("No valid goal-corner permutations")
    diagnostics = {
        **symmetry,
        "considered_permutations": [spec["name"] for spec in considered],
        "selected_permutation": best[2]["name"],
        "selected_permutation_preserves_axes": bool(
            best[2]["preserves_axes"]
        ),
        "rejected_axis_swapping_permutations": [
            spec["name"] for spec in rejected
        ],
    }
    ANALYTICAL_CORNER_LAST_ALIGNMENT_DIAGNOSTICS = diagnostics
    result = (best[1].astype(np.float32), float(best[0]))
    if return_diagnostics:
        return result[0], result[1], dict(diagnostics)
    return result


def get_last_corner_alignment_diagnostics_ibvs():
    return dict(ANALYTICAL_CORNER_LAST_ALIGNMENT_DIAGNOSTICS)


def read_mask_u8_ibvs(path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Could not read mask: {path}")
    return (m > 0).astype(np.uint8) * 255


def extract_quad_from_mask_ibvs(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise RuntimeError("No contour found in mask")
    cnt = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    return order_points_clockwise_ibvs(box)


def sample_depth_at_uv_ibvs(
    depth,
    pts_uv,
    mask=None,
    *,
    inward_fraction=ANALYTICAL_CORNER_DEPTH_INWARD_FRACTION,
    radius_px=ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX,
    min_valid_pixels=ANALYTICAL_CORNER_DEPTH_MIN_VALID_PIXELS,
    outlier_threshold_m=ANALYTICAL_CORNER_DEPTH_OUTLIER_THRESHOLD_M,
):
    """Robustly associate one depth with each IBVS corner.

    The image-space corner coordinates are unchanged. Only the depth lookup is
    moved inward toward the quad centroid. A masked local median avoids reading
    a background/table pixel at the fitted rectangle boundary.

    Returns
    -------
    depths : np.ndarray, shape (4,)
        Final robust depths used in the interaction matrix.
    diagnostics : list[dict]
        Per-corner raw/final depth, sample location, valid-pixel count, and
        whether the cross-corner outlier guard replaced the sample.
    """
    depth_arr = np.asarray(depth, dtype=np.float64)
    if depth_arr.ndim != 2:
        raise ValueError(f"Expected 2-D depth image, got {depth_arr.shape}")

    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected four corners, got shape {pts.shape}")

    if mask is None:
        mask_arr = np.ones(depth_arr.shape, dtype=bool)
    else:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3:
            mask_arr = mask_arr[..., 0]
        if mask_arr.shape != depth_arr.shape:
            raise ValueError(
                f"Depth/mask shape mismatch: depth={depth_arr.shape}, "
                f"mask={mask_arr.shape}"
            )
        mask_arr = mask_arr > 0

    center = pts.mean(axis=0)
    h, w = depth_arr.shape
    raw_depths = []
    diagnostics = []

    for corner_index, corner in enumerate(pts):
        sample_uv = (
            (1.0 - float(inward_fraction)) * corner
            + float(inward_fraction) * center
        )
        ui = int(round(float(sample_uv[0])))
        vi = int(round(float(sample_uv[1])))

        x0 = max(0, ui - int(radius_px))
        x1 = min(w, ui + int(radius_px) + 1)
        y0 = max(0, vi - int(radius_px))
        y1 = min(h, vi + int(radius_px) + 1)

        depth_patch = depth_arr[y0:y1, x0:x1]
        mask_patch = mask_arr[y0:y1, x0:x1]

        valid_masked = (
            mask_patch
            & np.isfinite(depth_patch)
            & (depth_patch > ANALYTICAL_CORNER_MIN_DEPTH)
            & (depth_patch < ANALYTICAL_CORNER_MAX_DEPTH)
        )
        values = depth_patch[valid_masked]
        fallback_used = False

        # Secondary fallback: still use a local median, but without the mask,
        # only when the inward masked patch unexpectedly has too few pixels.
        if values.size < int(min_valid_pixels):
            valid_local = (
                np.isfinite(depth_patch)
                & (depth_patch > ANALYTICAL_CORNER_MIN_DEPTH)
                & (depth_patch < ANALYTICAL_CORNER_MAX_DEPTH)
            )
            fallback_values = depth_patch[valid_local]
            if fallback_values.size == 0:
                raise RuntimeError(
                    "No valid depth near inward corner sample: "
                    f"corner={corner.tolist()}, sample=({ui}, {vi}), "
                    f"patch=({x0}:{x1}, {y0}:{y1})"
                )
            values = fallback_values
            fallback_used = True

        raw_depth = float(np.median(values))
        raw_depths.append(raw_depth)
        diagnostics.append(
            {
                "corner_index": int(corner_index),
                "corner_u": float(corner[0]),
                "corner_v": float(corner[1]),
                "sample_u": int(ui),
                "sample_v": int(vi),
                "valid_pixel_count": int(values.size),
                "fallback_used": bool(fallback_used),
                "patch_depth_min_m": float(np.min(values)),
                "patch_depth_max_m": float(np.max(values)),
                "raw_depth_m": raw_depth,
            }
        )

    depths = np.asarray(raw_depths, dtype=np.float64)
    median_depth = float(np.median(depths))
    outlier_mask = np.abs(depths - median_depth) > float(outlier_threshold_m)

    if np.any(outlier_mask):
        depths = depths.copy()
        depths[outlier_mask] = median_depth

    for i, info in enumerate(diagnostics):
        info["quad_median_depth_m"] = median_depth
        info["depth_outlier_replaced"] = bool(outlier_mask[i])
        info["final_depth_m"] = float(depths[i])

    return depths, diagnostics


def point_interaction_matrix_ibvs(x, y, z):
    return np.array(
        [
            [-1.0 / z, 0.0, x / z, x * y, -(1.0 + x * x), y],
            [0.0, -1.0 / z, y / z, 1.0 + y * y, -x * y, -x],
        ],
        dtype=np.float64,
    )


def build_corner_L_and_error_ibvs(current_uv, goal_uv, depths):
    cur_xy = normalize_uv_points_ibvs(current_uv)
    goal_xy = normalize_uv_points_ibvs(goal_uv)
    Ls = []
    es = []
    for (x, y), (xd, yd), z in zip(cur_xy, goal_xy, depths):
        if not np.isfinite(z) or z <= ANALYTICAL_CORNER_MIN_DEPTH:
            raise RuntimeError(f"Invalid corner depth: {z}")
        Ls.append(point_interaction_matrix_ibvs(float(x), float(y), float(z)))
        es.append([float(x - xd), float(y - yd)])
    return np.vstack(Ls), np.asarray(es, dtype=np.float64).reshape(-1)


def camera_rotation_world_ibvs():
    """
    Return camera local-to-world rotation with scale removed.

    Previous version returned the camera prim's 3x3 local-to-world block
    directly. That block contains scale: column norms are about 0.25.
    For twist conversion, we need a proper unit rotation matrix.
    """
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    cam_prim = stage.GetPrimAtPath(CAMERA_PRIM_PATH)
    if not cam_prim.IsValid():
        raise RuntimeError(f"Invalid camera prim: {CAMERA_PRIM_PATH}")

    mat = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0.0)
    R_raw = np.array(
        [
            [mat[0][0], mat[0][1], mat[0][2]],
            [mat[1][0], mat[1][1], mat[1][2]],
            [mat[2][0], mat[2][1], mat[2][2]],
        ],
        dtype=np.float64,
    )

    # Remove inherited scale/shear by projecting onto nearest rotation.
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt

    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt

    print("[camera_rotation_world_ibvs] R_raw column norms:",
          float(np.linalg.norm(R_raw[:, 0])),
          float(np.linalg.norm(R_raw[:, 1])),
          float(np.linalg.norm(R_raw[:, 2])),
          flush=True)
    print("[camera_rotation_world_ibvs] R_fixed column norms:",
          float(np.linalg.norm(R[:, 0])),
          float(np.linalg.norm(R[:, 1])),
          float(np.linalg.norm(R[:, 2])),
          flush=True)
    print("[camera_rotation_world_ibvs] det(R_fixed):",
          float(np.linalg.det(R)),
          flush=True)

    return R


def get_ur10_ee_jacobian_ibvs(robot):
    """
    Robust Jacobian getter for Isaac SingleArticulation.

    The SingleArticulation object may not expose get_jacobians().
    In Isaac, the Jacobian is usually available through:
        robot._articulation_view.get_jacobians()

    Expected discovered shape in our UR10 scene:
        (1, 16, 6, 14)

    where:
        batch index = 0
        ee Jacobian row index = 6
        twist dimension = 6
        UR10 arm DOFs = first 6 columns
    """
    providers = [
        ("robot", robot),
        ("robot._articulation_view", getattr(robot, "_articulation_view", None)),
        ("robot.articulation_view", getattr(robot, "articulation_view", None)),
    ]

    jac = None
    source = None
    errors = []

    for name, obj in providers:
        if obj is None:
            continue

        for method_name in ["get_jacobians", "get_jacobian_matrix"]:
            if not hasattr(obj, method_name):
                continue

            try:
                jac = getattr(obj, method_name)()
                source = f"{name}.{method_name}"
                break
            except Exception as exc:
                errors.append(f"{name}.{method_name}: {repr(exc)}")

        if jac is not None:
            break

    if jac is None:
        raise RuntimeError(
            "Could not access articulation Jacobian. Tried robot and articulation_view. "
            f"Errors: {errors}"
        )

    arr = np.asarray(jac, dtype=np.float64)
    print(f"[analytical] Jacobian source = {source}", flush=True)
    print(f"[analytical] raw Jacobian shape = {arr.shape}", flush=True)

    # Most likely Isaac shape: (1, num_bodies, 6, num_dofs)
    if arr.ndim == 4:
        batch_idx = 0
        ee_body_idx = 6
        if arr.shape[1] <= ee_body_idx:
            ee_body_idx = arr.shape[1] - 1
        J = arr[batch_idx, ee_body_idx, :, 0:6]

    # Possible shape: (num_bodies, 6, num_dofs)
    elif arr.ndim == 3:
        if arr.shape[1] == 6:
            ee_body_idx = 6
            if arr.shape[0] <= ee_body_idx:
                ee_body_idx = arr.shape[0] - 1
            J = arr[ee_body_idx, :, 0:6]
        elif arr.shape[0] == 1 and arr.shape[1] == 6:
            J = arr[0, :, 0:6]
        else:
            raise RuntimeError(f"Unsupported 3D Jacobian shape: {arr.shape}")

    # Possible already-selected shape: (6, num_dofs)
    elif arr.ndim == 2:
        if arr.shape[0] == 6:
            J = arr[:, 0:6]
        elif arr.shape[1] == 6:
            J = arr[0:6, :].T
        else:
            raise RuntimeError(f"Unsupported 2D Jacobian shape: {arr.shape}")

    else:
        raise RuntimeError(f"Unsupported Jacobian ndim={arr.ndim}, shape={arr.shape}")

    J = np.asarray(J, dtype=np.float64)

    if J.shape != (6, 6):
        raise RuntimeError(f"Extracted UR10 EE Jacobian has wrong shape: {J.shape}")

    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf")
    print(f"[analytical] extracted UR10 EE Jacobian shape = {J.shape}", flush=True)
    print(f"[analytical] extracted UR10 EE Jacobian cond = {cond:.3f}", flush=True)

    return J


def damped_pinv_ibvs(J, damping=1e-4):
    """
    Damped pseudoinverse for safer joint updates.
    J: 6 x 6
    """
    J = np.asarray(J, dtype=np.float64)
    return J.T @ np.linalg.inv(J @ J.T + (damping ** 2) * np.eye(J.shape[0]))


def compute_dq_from_camera_twist_ibvs(robot, v_cam):
    """
    Convert desired camera-frame twist to a small UR10 joint step.
    """
    v_cam = np.asarray(v_cam, dtype=np.float64).reshape(6)

    # IBVS L is written in the standard computer-vision camera frame.
    # The Isaac/USD camera local basis differs. Axis probe after scale fix showed:
    #   vx, vz, wx, wz are anti-aligned
    #   vy, wy are aligned
    #
    # Correct by applying a 180-degree convention flip about camera Y:
    #   x -> -x, y -> y, z -> -z
    S_cv_to_isaac = np.diag([-1.0, 1.0, -1.0])

    v_cam_mapped = np.concatenate(
        [S_cv_to_isaac @ v_cam[:3], S_cv_to_isaac @ v_cam[3:]],
        axis=0,
    )

    R_wc = camera_rotation_world_ibvs()
    v_world = np.concatenate(
        [R_wc @ v_cam_mapped[:3], R_wc @ v_cam_mapped[3:]],
        axis=0,
    )

    print(f"[twist_map] v_cam_cv = {v_cam}", flush=True)
    print(f"[twist_map] v_cam_mapped = {v_cam_mapped}", flush=True)
    print(f"[twist_map] v_world = {v_world}", flush=True)

    J_ee_ur10 = get_ur10_ee_jacobian_ibvs(robot)

    dq_raw = damped_pinv_ibvs(J_ee_ur10, damping=1e-4) @ v_world
    dq = v8.scale_joint_step(dq_raw, ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD)

    print(f"[analytical] v_world = {v_world}", flush=True)
    print(f"[analytical] dq_raw = {dq_raw}", flush=True)
    print(f"[analytical] dq_scaled = {dq}", flush=True)

    return dq, v_world



# Artifact retention for the finalized analytical corner-IBVS loop.
#
# full:
#   Historical behaviour; preserve every iteration completely.
#
# overlay-only:
#   Preserve every iteration overlay and the minimal extractor files.
#
# milestone:
#   Preserve complete artifacts for iteration 0, every Nth iteration,
#   the rolling best online iteration, failures and final restored pose.
ANALYTICAL_ARTIFACT_MODE = "full"
ANALYTICAL_ARTIFACT_EVERY = 10
ANALYTICAL_CORNER_DIAGNOSTICS_COLLECTOR = None


def set_analytical_corner_diagnostics_collector(collector):
    """Install an optional reporting-only collector for analytical iterations."""
    global ANALYTICAL_CORNER_DIAGNOSTICS_COLLECTOR
    ANALYTICAL_CORNER_DIAGNOSTICS_COLLECTOR = collector


def get_analytical_corner_failure_diagnostics():
    collector = ANALYTICAL_CORNER_DIAGNOSTICS_COLLECTOR
    if collector is None:
        return None
    return collector.summary()


def analytical_corner_diagnostics_call(method_name, **kwargs):
    collector = ANALYTICAL_CORNER_DIAGNOSTICS_COLLECTOR
    if collector is None:
        return
    method = getattr(collector, method_name, None)
    if method is not None:
        method(**kwargs)


def summarize_analytical_timing(df):
    """Summarize wall-clock timings for numbered analytical iterations."""
    timing_columns = [
        "capture_seconds",
        "feature_control_seconds",
        "settle_seconds",
        "iteration_total_seconds",
    ]

    if df.empty or any(column not in df.columns for column in timing_columns):
        return {
            "timed_iteration_count": 0,
            "total_iteration_seconds": 0.0,
            "mean_iteration_seconds": None,
            "median_iteration_seconds": None,
            "mean_capture_seconds": None,
            "mean_control_seconds": None,
            "mean_settle_seconds": None,
            "fallback_used_count": 0,
            "fallback_skipped_count": 0,
            "fallback_usage_rate": float("nan"),
            "timed_fallback_decision_count": 0,
            "mean_pre_fallback_q_error_norm": float("nan"),
            "max_pre_fallback_q_error_norm": float("nan"),
            "mean_internal_settle_seconds": float("nan"),
        }

    iter_numeric = pd.to_numeric(df["iter"], errors="coerce")
    total_numeric = pd.to_numeric(
        df["iteration_total_seconds"],
        errors="coerce",
    )
    timed_mask = (
        iter_numeric.notna()
        & (iter_numeric >= 0)
        & (iter_numeric < 999)
        & total_numeric.notna()
    )
    timed_df = df.loc[timed_mask]

    if timed_df.empty:
        return {
            "timed_iteration_count": 0,
            "total_iteration_seconds": 0.0,
            "mean_iteration_seconds": None,
            "median_iteration_seconds": None,
            "mean_capture_seconds": None,
            "mean_control_seconds": None,
            "mean_settle_seconds": None,
            "fallback_used_count": 0,
            "fallback_skipped_count": 0,
            "fallback_usage_rate": float("nan"),
            "timed_fallback_decision_count": 0,
            "mean_pre_fallback_q_error_norm": float("nan"),
            "max_pre_fallback_q_error_norm": float("nan"),
            "mean_internal_settle_seconds": float("nan"),
        }

    def numeric(column):
        return pd.to_numeric(timed_df[column], errors="coerce")

    iteration_seconds = numeric("iteration_total_seconds")
    if "fallback_used" in timed_df.columns:
        fallback_numeric = pd.to_numeric(
            timed_df["fallback_used"],
            errors="coerce",
        )
    else:
        fallback_numeric = pd.Series(np.nan, index=timed_df.index)

    fallback_decision_mask = fallback_numeric.isin([0.0, 1.0])
    fallback_used_count = int(
        (fallback_numeric.loc[fallback_decision_mask] == 1.0).sum()
    )
    fallback_skipped_count = int(
        (fallback_numeric.loc[fallback_decision_mask] == 0.0).sum()
    )
    timed_fallback_decision_count = (
        fallback_used_count + fallback_skipped_count
    )
    fallback_usage_rate = (
        float(fallback_used_count / timed_fallback_decision_count)
        if timed_fallback_decision_count > 0
        else float("nan")
    )

    def finite_decision_values(column):
        if column not in timed_df.columns:
            return np.asarray([], dtype=float)
        values = pd.to_numeric(
            timed_df.loc[fallback_decision_mask, column],
            errors="coerce",
        ).to_numpy(dtype=float)
        return values[np.isfinite(values)]

    pre_fallback_errors = finite_decision_values(
        "pre_fallback_q_error_norm"
    )
    internal_settle_seconds = finite_decision_values(
        "settle_internal_total_seconds"
    )

    return {
        "timed_iteration_count": int(iteration_seconds.notna().sum()),
        "total_iteration_seconds": float(iteration_seconds.sum()),
        "mean_iteration_seconds": float(iteration_seconds.mean()),
        "median_iteration_seconds": float(iteration_seconds.median()),
        "mean_capture_seconds": float(numeric("capture_seconds").mean()),
        "mean_control_seconds": float(
            numeric("feature_control_seconds").mean()
        ),
        "mean_settle_seconds": float(numeric("settle_seconds").mean()),
        "fallback_used_count": fallback_used_count,
        "fallback_skipped_count": fallback_skipped_count,
        "fallback_usage_rate": fallback_usage_rate,
        "timed_fallback_decision_count": (
            timed_fallback_decision_count
        ),
        "mean_pre_fallback_q_error_norm": (
            float(np.mean(pre_fallback_errors))
            if pre_fallback_errors.size > 0
            else float("nan")
        ),
        "max_pre_fallback_q_error_norm": (
            float(np.max(pre_fallback_errors))
            if pre_fallback_errors.size > 0
            else float("nan")
        ),
        "mean_internal_settle_seconds": (
            float(np.mean(internal_settle_seconds))
            if internal_settle_seconds.size > 0
            else float("nan")
        ),
    }


def analytical_iteration_artifact_paths(output_dir, tag):
    output_dir = Path(output_dir)
    return {
        "rgb": output_dir / f"{tag}_rgb.png",
        "depth": output_dir / f"{tag}_depth.npy",
        "extractor": output_dir / f"{tag}_extractor_outputs",
        "overlay": output_dir / f"{tag}_overlay.png",
    }


def upgrade_analytical_iteration_to_full_artifacts(output_dir, tag):
    """Regenerate the complete extractor diagnostics from saved RGB-D."""
    paths = analytical_iteration_artifact_paths(output_dir, tag)

    if not paths["rgb"].exists() or not paths["depth"].exists():
        return False

    extractor_dir = paths["extractor"]
    extractor_dir.mkdir(parents=True, exist_ok=True)

    v8.num.base.extract_top_surface_features(
        rgb_path=paths["rgb"],
        depth_path=paths["depth"],
        output_dir=extractor_dir,
        artifact_mode="full",
    )
    return True


def remove_analytical_iteration_artifacts(output_dir, tag):
    """Remove ordinary-iteration artifacts after all control data is logged."""
    paths = analytical_iteration_artifact_paths(output_dir, tag)

    for key in ("rgb", "depth", "overlay"):
        path = paths[key]
        if path.exists():
            path.unlink()

    extractor_dir = paths["extractor"]
    if extractor_dir.exists():
        shutil.rmtree(extractor_dir)


def preserve_best_online_artifacts(output_dir, tag, iteration, rmse):
    """Keep one rolling full copy of the actual best online iteration."""
    output_dir = Path(output_dir)

    for previous in output_dir.glob(
        "analytical_corner_ibvs_best_online_iter_*"
    ):
        if previous.is_dir():
            shutil.rmtree(previous)

    best_dir = (
        output_dir
        / f"analytical_corner_ibvs_best_online_iter_{iteration:03d}"
    )
    best_dir.mkdir(parents=True, exist_ok=True)

    paths = analytical_iteration_artifact_paths(output_dir, tag)

    if paths["rgb"].exists():
        shutil.copy2(paths["rgb"], best_dir / paths["rgb"].name)

    if paths["depth"].exists():
        shutil.copy2(paths["depth"], best_dir / paths["depth"].name)

    if paths["overlay"].exists():
        shutil.copy2(paths["overlay"], best_dir / paths["overlay"].name)

    if paths["extractor"].exists():
        shutil.copytree(
            paths["extractor"],
            best_dir / paths["extractor"].name,
            dirs_exist_ok=True,
        )

    (best_dir / "best_online_metrics.json").write_text(
        json.dumps(
            {
                "iteration": int(iteration),
                "rmse": float(rmse),
                "source_tag": tag,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return best_dir


def capture_rgb_depth_mask_features_ibvs(tag, output_dir, goal_moment_features):
    capture_start_time = time.perf_counter()
    rgb_path, depth_path = v8.num.base.capture_rgbd(output_dir, tag)
    capture_end_time = time.perf_counter()

    features = v8.num.run_feature_extraction(
        rgb_path=rgb_path,
        depth_path=depth_path,
        capture_dir=output_dir,
        prefix=tag,
    )
    features["rgb_path"] = str(rgb_path)
    features["depth_path"] = str(depth_path)

    extractor_dir = output_dir / f"{tag}_extractor_outputs"
    mask_path = extractor_dir / "top_surface_mask.png"
    features_csv = extractor_dir / "top_surface_features.csv"

    if not features_csv.exists():
        raise FileNotFoundError(features_csv)

    df_full = pd.read_csv(features_csv)
    if len(df_full) != 1:
        raise RuntimeError(
            f"Expected one row in {features_csv}, got {len(df_full)}"
        )

    for key, value in df_full.iloc[0].to_dict().items():
        try:
            features[key] = float(value)
        except Exception:
            features[key] = value

    moment_features = v8.compute_moment_features_from_mask(mask_path)
    features.update(moment_features)
    features.update(
        v8.compute_shape_error(moment_features, goal_moment_features)
    )
    features["mask_path"] = str(mask_path)
    features["features_csv_path"] = str(features_csv)

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"Missing RGB after capture: {rgb_path}")

    depth = np.load(str(depth_path))
    mask = read_mask_u8_ibvs(mask_path)
    return (
        features,
        rgb,
        depth,
        mask,
        float(capture_end_time - capture_start_time),
        capture_end_time,
    )


def draw_corner_overlay_ibvs(rgb_bgr, current_uv, goal_uv, text):
    out = rgb_bgr.copy()

    def draw_quad(pts, color, prefix):
        pts_i = np.round(pts).astype(np.int32)
        for i in range(4):
            cv2.line(out, tuple(pts_i[i]), tuple(pts_i[(i + 1) % 4]), color, 2)
        for i, pnt in enumerate(pts_i):
            cv2.circle(out, tuple(pnt), 5, color, -1)
            cv2.putText(
                out,
                f"{prefix}{i}",
                tuple(pnt + np.array([6, -6])),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

    draw_quad(current_uv, (0, 255, 255), "c")
    draw_quad(goal_uv, (0, 0, 255), "g")
    cv2.putText(out, text, (25, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    return out


def run_analytical_corner_ibvs_from_alpha(world, robot, q_alpha, goal_moment_features, goal_corner_norm):
    print("\\n=== Stage 2: analytical RGB-D corner IBVS from learned alpha pose ===")

    rows = []

    print("[analytical] loading goal mask...", flush=True)
    goal_mask_path = DATASET_SAMPLE_DIR / "goal_extractor_outputs/top_surface_mask.png"
    print("[analytical] goal_mask_path =", goal_mask_path, flush=True)
    print("[analytical] goal_mask_exists =", goal_mask_path.exists(), flush=True)
    goal_mask = read_mask_u8_ibvs(goal_mask_path)
    print("[analytical] extracting goal quad...", flush=True)
    goal_quad_raw = extract_quad_from_mask_ibvs(goal_mask)
    print("[analytical] goal_quad_raw =", goal_quad_raw, flush=True)
    analytical_corner_diagnostics_call(
        "start_run",
        goal_mask=goal_mask,
        goal_quad_raw=goal_quad_raw,
        goal_moment_features=goal_moment_features,
    )

    q_current = np.asarray(q_alpha, dtype=float).reshape(6).copy()

    replay.settle_to_joint_pose(
        world,
        robot,
        q_current,
        "analytical_ibvs_start_alpha_pose",
        n_fallback_apply=1400,
        n_settle=180,
    )

    best_q = q_current.copy()
    best_rmse = None
    best_online_iter = None
    prev_rmse = None
    bad_steps = 0

    for it in range(ANALYTICAL_CORNER_MAX_ITERS):
        tag = f"analytical_corner_ibvs_iter_{it:03d}"
        iteration_start_time = time.perf_counter()
        try:
            print(f"[analytical] iter {it:03d}: capture start", flush=True)
            (
                features,
                rgb,
                depth,
                mask,
                capture_seconds,
                feature_control_start_time,
            ) = capture_rgb_depth_mask_features_ibvs(
                tag,
                OUTPUT_DIR,
                goal_moment_features,
            )
            print(f"[analytical] iter {it:03d}: capture done", flush=True)

            print(f"[analytical] iter {it:03d}: extract current quad", flush=True)
            current_quad = extract_quad_from_mask_ibvs(mask)
            print(f"[analytical] iter {it:03d}: current_quad = {current_quad}", flush=True)

            print(f"[analytical] iter {it:03d}: align goal quad", flush=True)
            goal_quad, rmse, alignment_diagnostics = (
                align_goal_quad_to_current_ibvs(
                    current_quad,
                    goal_quad_raw,
                    return_diagnostics=True,
                )
            )
            print(f"[analytical] iter {it:03d}: goal_quad = {goal_quad}", flush=True)
            print(f"[analytical] iter {it:03d}: rmse = {rmse}", flush=True)
            print(
                f"[analytical] iter {it:03d}: "
                f"object_top_symmetry="
                f"{alignment_diagnostics['object_top_symmetry']} "
                f"selected_permutation="
                f"{alignment_diagnostics['selected_permutation']} "
                f"preserves_axes="
                f"{alignment_diagnostics['selected_permutation_preserves_axes']}",
                flush=True,
            )

            print(f"[analytical] iter {it:03d}: sample robust depths", flush=True)
            depths, depth_diagnostics = sample_depth_at_uv_ibvs(
                depth,
                current_quad,
                mask=mask,
            )
            print(f"[analytical] iter {it:03d}: depths = {depths}", flush=True)
            for info in depth_diagnostics:
                print(
                    f"[analytical] iter {it:03d}: depth corner={info['corner_index']} "
                    f"corner_uv=({info['corner_u']:.1f},{info['corner_v']:.1f}) "
                    f"sample_uv=({info['sample_u']},{info['sample_v']}) "
                    f"valid={info['valid_pixel_count']} "
                    f"raw={info['raw_depth_m']:.6f} "
                    f"final={info['final_depth_m']:.6f} "
                    f"replaced={info['depth_outlier_replaced']} "
                    f"fallback={info['fallback_used']}",
                    flush=True,
                )

            print(f"[analytical] iter {it:03d}: build L/e", flush=True)
            L, e = build_corner_L_and_error_ibvs(current_quad, goal_quad, depths)
            sv = np.linalg.svd(L, compute_uv=False)
            cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-12 else float("inf")
            rank = int(np.linalg.matrix_rank(L, tol=1e-8))
            print(f"[analytical] iter {it:03d}: L rank={rank}, cond={cond}", flush=True)

            print(f"[analytical] iter {it:03d}: compute v_cam", flush=True)
            v_cam = -ANALYTICAL_CORNER_LAMBDA * np.linalg.pinv(L) @ e

            # TEST: keep original IBVS sign for lateral/rotational correction,
            # but flip only camera-z / scale component.
            # Reason: original sign improves center/RMSE but shrinks area;
            # full opposite sign increases area but worsens center/RMSE.

            print(f"[analytical] iter {it:03d}: v_cam = {v_cam}", flush=True)

            print(f"[analytical] iter {it:03d}: compute dq from robot Jacobian", flush=True)
            dq, v_world = compute_dq_from_camera_twist_ibvs(robot, v_cam)
            print(f"[analytical] iter {it:03d}: dq = {dq}", flush=True)

        except Exception as exc:
            analytical_corner_diagnostics_call(
                "record_exception",
                iteration=it,
                exception=exc,
            )
            # Preserve as much complete evidence as possible for failed
            # iterations. If RGB-D capture succeeded, regenerate all extractor
            # diagnostics before propagating the exception.
            if ANALYTICAL_ARTIFACT_MODE == "milestone":
                try:
                    upgrade_analytical_iteration_to_full_artifacts(
                        OUTPUT_DIR,
                        tag,
                    )
                except Exception:
                    traceback.print_exc()

            err_path = OUTPUT_DIR / f"analytical_corner_ibvs_iter_{it:03d}_exception.txt"
            err_path.write_text(traceback.format_exc())
            print(f"[analytical] EXCEPTION at iter {it:03d}: {exc}", flush=True)
            print(f"[analytical] wrote traceback to: {err_path}", flush=True)
            raise

        q_actual_for_row = get_actual_q6(robot)
        row = make_v8_log_row(
            iter_idx=it,
            features=features,
            q_cmd=q_current,
            q_actual=q_actual_for_row,
            goal_corner_norm=goal_corner_norm,
            stage="analytical_corner_ibvs",
        )
        row = add_edge_axis_metric_to_row(row)

        row["analytical_corner_rmse_norm"] = float(rmse)
        row["analytical_L_rank"] = int(rank)
        row["analytical_L_cond"] = float(cond)
        row["analytical_error_norm"] = float(np.linalg.norm(e))
        row["analytical_depth_min"] = float(np.nanmin(depths))
        row["analytical_depth_max"] = float(np.nanmax(depths))
        row["analytical_depth_mean"] = float(np.nanmean(depths))
        row["object_top_symmetry"] = alignment_diagnostics[
            "object_top_symmetry"
        ]
        row["object_top_aspect_ratio"] = alignment_diagnostics[
            "object_top_aspect_ratio"
        ]
        row["considered_permutations"] = json.dumps(
            alignment_diagnostics["considered_permutations"]
        )
        row["selected_permutation"] = alignment_diagnostics[
            "selected_permutation"
        ]
        row["selected_permutation_preserves_axes"] = alignment_diagnostics[
            "selected_permutation_preserves_axes"
        ]
        row["rejected_axis_swapping_permutations"] = json.dumps(
            alignment_diagnostics["rejected_axis_swapping_permutations"]
        )
        row["depth_sampling_mode"] = "inward_masked_patch_median"
        row["depth_inward_fraction"] = float(ANALYTICAL_CORNER_DEPTH_INWARD_FRACTION)
        row["depth_patch_radius_px"] = int(ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX)
        row["depth_outlier_replacement_count"] = int(
            sum(bool(info["depth_outlier_replaced"]) for info in depth_diagnostics)
        )
        for depth_index, info in enumerate(depth_diagnostics):
            row[f"corner_depth_raw_{depth_index}_m"] = float(info["raw_depth_m"])
            row[f"corner_depth_final_{depth_index}_m"] = float(info["final_depth_m"])
            row[f"corner_depth_sample_u_{depth_index}"] = int(info["sample_u"])
            row[f"corner_depth_sample_v_{depth_index}"] = int(info["sample_v"])
            row[f"corner_depth_valid_count_{depth_index}"] = int(info["valid_pixel_count"])
            row[f"corner_depth_outlier_replaced_{depth_index}"] = bool(
                info["depth_outlier_replaced"]
            )
            row[f"corner_depth_fallback_used_{depth_index}"] = bool(
                info["fallback_used"]
            )
        row["dq_norm"] = float(np.linalg.norm(dq))
        row["dq_max_abs"] = float(np.max(np.abs(dq)))
        row["capture_seconds"] = float(capture_seconds)
        row["feature_control_seconds"] = np.nan
        row["settle_seconds"] = 0.0
        row["iteration_total_seconds"] = np.nan
        row["pre_fallback_q_error_norm"] = np.nan
        row["fallback_used"] = np.nan
        row["fallback_skip_reason"] = ""
        row["settle_internal_total_seconds"] = 0.0

        for i, name in enumerate(["vx", "vy", "vz", "wx", "wy", "wz"]):
            row[f"v_cam_{name}"] = float(v_cam[i])
            row[f"v_world_{name}"] = float(v_world[i])
        for j in range(6):
            row[f"dq{j}"] = float(dq[j])

        if prev_rmse is None:
            improvement = np.nan
        else:
            improvement = float(prev_rmse - rmse)

        row["corner_rmse_improvement_from_prev"] = improvement
        analytical_corner_diagnostics_call(
            "populate_iteration",
            row=row,
            iteration=it,
            features=features,
            rgb=rgb,
            mask=mask,
            current_quad=current_quad,
            goal_quad_raw=goal_quad_raw,
            active_goal_quad=goal_quad,
            depths=depths,
            analytical_error=e,
            dq=dq,
            actual_q_before=q_actual_for_row,
            bad_step_count_before=bad_steps,
        )
        rows.append(row)

        overlay = draw_corner_overlay_ibvs(
            rgb,
            current_quad,
            goal_quad,
            f"iter={it} rmse={rmse:.4f} center={row['center_err_px']:.1f} area={row['area']:.0f}",
        )
        cv2.imwrite(str(OUTPUT_DIR / f"analytical_corner_ibvs_iter_{it:03d}_overlay.png"), overlay)

        print(
            f"iter {it:03d}: center={row['center_err_px']:.2f}, "
            f"area={row['area']:.1f}, rmse={rmse:.5f}, "
            f"L_rank={rank}, L_cond={cond:.1f}, dq_max={row['dq_max_abs']:.5f}"
        )

        is_new_best = best_rmse is None or rmse < best_rmse

        if is_new_best:
            best_rmse = float(rmse)
            best_online_iter = int(it)
            best_q = get_actual_q6(robot).copy()

        if ANALYTICAL_ARTIFACT_MODE == "milestone":
            is_numbered_milestone = (
                it == 0
                or (
                    ANALYTICAL_ARTIFACT_EVERY > 0
                    and it % ANALYTICAL_ARTIFACT_EVERY == 0
                )
            )

            # Preserve complete diagnostic artifacts only at fixed milestones.
            # New best iterations are tracked numerically through best_rmse,
            # best_online_iter and best_q, then restored and recaptured once
            # after the loop.
            if is_numbered_milestone:
                upgrade_analytical_iteration_to_full_artifacts(
                    OUTPUT_DIR,
                    tag,
                )
            else:
                remove_analytical_iteration_artifacts(
                    OUTPUT_DIR,
                    tag,
                )

            if is_new_best:
                print(
                    f"[analytical] tracked new best online iteration "
                    f"{it:03d}: rmse={rmse:.6f}; artifacts deferred "
                    f"to final restored capture",
                    flush=True,
                )

        row["feature_control_seconds"] = float(
            time.perf_counter() - feature_control_start_time
        )

        if rmse <= ANALYTICAL_CORNER_STOP_RMSE:
            analytical_corner_diagnostics_call(
                "record_stop",
                row=row,
                iteration=it,
                condition_name="target_rmse_reached",
                condition_detail=(
                    f"rmse={rmse:.9f} <= "
                    f"stop_rmse={ANALYTICAL_CORNER_STOP_RMSE:.9f}"
                ),
                bad_step_count=bad_steps,
            )
            row["iteration_total_seconds"] = float(
                time.perf_counter() - iteration_start_time
            )
            print("Stopping analytical corner IBVS: target RMSE reached.")
            break

        if row["center_err_px"] > ANALYTICAL_CORNER_MAX_CENTER_ERR_PX:
            analytical_corner_diagnostics_call(
                "record_stop",
                row=row,
                iteration=it,
                condition_name="center_error_limit_reached",
                condition_detail=(
                    f"center_err_px={row['center_err_px']:.9f} > "
                    f"max_center_err_px={ANALYTICAL_CORNER_MAX_CENTER_ERR_PX:.9f}"
                ),
                bad_step_count=bad_steps,
            )
            row["iteration_total_seconds"] = float(
                time.perf_counter() - iteration_start_time
            )
            print("Stopping analytical corner IBVS: center error too high.")
            break

        if row["area"] < ANALYTICAL_CORNER_MIN_AREA_PX:
            analytical_corner_diagnostics_call(
                "record_stop",
                row=row,
                iteration=it,
                condition_name="minimum_area_limit_reached",
                condition_detail=(
                    f"area={row['area']:.9f} < "
                    f"min_area_px={ANALYTICAL_CORNER_MIN_AREA_PX:.9f}"
                ),
                bad_step_count=bad_steps,
            )
            row["iteration_total_seconds"] = float(
                time.perf_counter() - iteration_start_time
            )
            print("Stopping analytical corner IBVS: area too low.")
            break

        if prev_rmse is not None:
            bad_step_count_before = bad_steps
            if improvement < ANALYTICAL_CORNER_MIN_IMPROVEMENT:
                bad_steps += 1
                bad_step_reason = (
                    f"improvement={improvement:.9f} < "
                    f"minimum={ANALYTICAL_CORNER_MIN_IMPROVEMENT:.9f}"
                )
            else:
                bad_steps = 0
                bad_step_reason = (
                    f"improvement={improvement:.9f} >= "
                    f"minimum={ANALYTICAL_CORNER_MIN_IMPROVEMENT:.9f}"
                )
            analytical_corner_diagnostics_call(
                "record_bad_step",
                row=row,
                count_before=bad_step_count_before,
                count_after=bad_steps,
                reason=bad_step_reason,
            )
            if bad_steps >= ANALYTICAL_CORNER_MAX_BAD_STEPS:
                analytical_corner_diagnostics_call(
                    "record_stop",
                    row=row,
                    iteration=it,
                    condition_name="bad_step_limit_reached",
                    condition_detail=(
                        f"bad_steps={bad_steps} >= "
                        f"max_bad_steps={ANALYTICAL_CORNER_MAX_BAD_STEPS}"
                    ),
                    bad_step_count=bad_steps,
                )
                row["iteration_total_seconds"] = float(
                    time.perf_counter() - iteration_start_time
                )
                print("Stopping analytical corner IBVS: plateau/worsening.")
                break

        prev_rmse = float(rmse)

        q_before_command = get_actual_q6(robot).copy()
        q_next = q_before_command + dq
        analytical_corner_diagnostics_call(
            "record_command_before",
            row=row,
            actual_q_before=q_before_command,
            commanded_q=q_next,
        )
        settle_start_time = time.perf_counter()
        iteration_settle_info = replay.settle_to_joint_pose(
            world,
            robot,
            q_next,
            f"analytical_corner_ibvs_iter_{it:03d}_applied",
            n_fallback_apply=900,
            n_settle=ANALYTICAL_CORNER_ITER_SETTLE_STEPS,
            fallback_only_if_needed=True,
        )
        row["settle_seconds"] = float(
            time.perf_counter() - settle_start_time
        )
        pre_fallback_q_error_norm = iteration_settle_info.get(
            "pre_fallback_q_error_norm"
        )
        row["pre_fallback_q_error_norm"] = (
            float(pre_fallback_q_error_norm)
            if pre_fallback_q_error_norm is not None
            and np.isfinite(pre_fallback_q_error_norm)
            else np.nan
        )
        fallback_used = iteration_settle_info.get("fallback_used")
        row["fallback_used"] = (
            bool(fallback_used)
            if fallback_used is not None
            else np.nan
        )
        row["fallback_skip_reason"] = str(
            iteration_settle_info.get("fallback_skip_reason", "")
        )
        settle_internal_total_seconds = iteration_settle_info.get(
            "total_settle_seconds"
        )
        row["settle_internal_total_seconds"] = (
            float(settle_internal_total_seconds)
            if settle_internal_total_seconds is not None
            and np.isfinite(settle_internal_total_seconds)
            else np.nan
        )
        print(
            f"[analytical] iter {it:03d} settle: "
            f"pre_q_err={iteration_settle_info['pre_fallback_q_error_norm']} "
            f"fallback_used={iteration_settle_info['fallback_used']} "
            f"reason={iteration_settle_info['fallback_skip_reason']} "
            f"total={iteration_settle_info['total_settle_seconds']:.3f}s",
            flush=True,
        )
        q_current = get_actual_q6(robot).copy()
        analytical_corner_diagnostics_call(
            "record_command_after",
            row=row,
            actual_q_after=q_current,
        )
        row["iteration_total_seconds"] = float(
            time.perf_counter() - iteration_start_time
        )
        if it == ANALYTICAL_CORNER_MAX_ITERS - 1:
            analytical_corner_diagnostics_call(
                "record_stop",
                row=row,
                iteration=it,
                condition_name="max_iters_reached",
                condition_detail=(
                    f"completed configured max_iters="
                    f"{ANALYTICAL_CORNER_MAX_ITERS}"
                ),
                bad_step_count=bad_steps,
            )

    print("\\nRestoring best analytical corner IBVS pose:")
    print(best_q)

    replay.settle_to_joint_pose(
        world,
        robot,
        best_q,
        "analytical_corner_ibvs_best_restored",
        n_fallback_apply=1200,
        n_settle=160,
    )

    previous_extractor_artifact_mode = v8.num.ARTIFACT_MODE
    if ANALYTICAL_ARTIFACT_MODE == "milestone":
        v8.num.ARTIFACT_MODE = "full"

    try:
        (
            final_features,
            final_rgb,
            final_depth,
            final_mask,
            _,
            _,
        ) = capture_rgb_depth_mask_features_ibvs(
            "analytical_corner_ibvs_best_restored",
            OUTPUT_DIR,
            goal_moment_features,
        )
    finally:
        v8.num.ARTIFACT_MODE = previous_extractor_artifact_mode

    final_quad = extract_quad_from_mask_ibvs(final_mask)
    final_goal_quad, final_rmse = align_goal_quad_to_current_ibvs(final_quad, goal_quad_raw)

    final_row = make_v8_log_row(
        iter_idx=999,
        features=final_features,
        q_cmd=best_q,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="analytical_corner_ibvs_best_restored",
    )
    final_row = add_edge_axis_metric_to_row(final_row)
    final_row["analytical_corner_rmse_norm"] = float(final_rmse)
    final_row["best_online_iter"] = (
        int(best_online_iter)
        if best_online_iter is not None
        else None
    )
    final_row["best_online_rmse"] = (
        float(best_rmse)
        if best_rmse is not None
        else None
    )
    rows.append(final_row)
    analytical_corner_diagnostics_call("finish_run", rows=rows)

    overlay = draw_corner_overlay_ibvs(
        final_rgb,
        final_quad,
        final_goal_quad,
        f"best rmse={final_rmse:.4f} center={final_row['center_err_px']:.1f} area={final_row['area']:.0f}",
    )
    cv2.imwrite(str(OUTPUT_DIR / "analytical_corner_ibvs_best_restored_overlay.png"), overlay)

    return best_q.copy(), pd.DataFrame(rows)


def main():
    np.set_printoptions(precision=6, suppress=True)

    print("\n=== Full staged hybrid test ===")
    print("Stages:")
    print("  1. learned alpha=0.75 coarse correction")
    print("  2. v8 IBVS refinement")
    print("  3. restore best actual visual pose")
    print("  4. q5 corner/theta refinement")
    print("  5. short safe v8 polishing")
    print(f"\nOutput: {OUTPUT_DIR}")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copy_dataset_refs()

    replay.OUTPUT_DIR = OUTPUT_DIR

    metadata = replay.load_metadata()

    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    q_goal = np.asarray(metadata["goal_joints"], dtype=float).reshape(6)

    training_row = replay.load_training_row()
    X = replay.prepare_model_input_from_training_row(training_row)

    model = joblib.load(MODEL_PATH)

    pred_delta_q = np.asarray(model.predict(X)[0], dtype=float).reshape(6)
    true_delta_q = q_goal - q_current
    pred_delta_error = pred_delta_q - true_delta_q

    q_alpha = q_current + ALPHA * pred_delta_q

    goal_moment_features = v8.load_goal_moment_reference()

    print("\nq_current:", q_current)
    print("q_goal:", q_goal)
    print("pred_delta_q:", pred_delta_q)
    print("pred_delta_error_norm:", float(np.linalg.norm(pred_delta_error)))
    print("q_alpha:", q_alpha)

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

    # -------------------------------------------------------------------------
    # Goal corner reference from saved dataset goal mask.
    # No oracle goal replay is used here.
    # -------------------------------------------------------------------------
    print("\n=== Stage 0: load saved dataset goal corners ===")

    goal_mask_path = SAMPLE_DIR / "goal_extractor_outputs/top_surface_mask.png"
    goal_features_csv = SAMPLE_DIR / "goal_extractor_outputs/top_surface_features.csv"

    if not goal_mask_path.exists():
        raise FileNotFoundError(goal_mask_path)
    if not goal_features_csv.exists():
        raise FileNotFoundError(goal_features_csv)

    goal_df = pd.read_csv(goal_features_csv)
    if len(goal_df) != 1:
        raise RuntimeError(f"Expected one row in {goal_features_csv}, got {len(goal_df)}")

    goal_features_saved_for_corners = goal_df.iloc[0].to_dict()
    goal_features_saved_for_corners["mask_path"] = str(goal_mask_path)

    goal_pts = corners_from_mask(goal_mask_path)
    goal_corner_norm = normalize_corners(goal_pts, goal_features_saved_for_corners)

    oracle_settle = None
    f_goal = goal_features_saved_for_corners

    print("Goal corner source:")
    print(goal_mask_path)
    print("Goal corner normalized coordinates:")
    print(goal_corner_norm)

    # -------------------------------------------------------------------------
    # Current pose reference.
    # -------------------------------------------------------------------------
    print("\n=== Stage 1a: current pose reference ===")
    replay.settle_to_joint_pose(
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

    current_row = make_v8_log_row(
        iter_idx=0,
        features=f_current,
        q_cmd=q_current,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="current_reference",
    )

    print(
        f"current: center={current_row['center_err_px']:.2f}, "
        f"area={current_row['area']:.1f}, margin={current_row['bbox_margin_px']:.1f}"
    )

    # -------------------------------------------------------------------------
    # Learned alpha pose.
    # -------------------------------------------------------------------------
    print("\n=== Stage 1b: learned alpha=0.75 pose ===")
    replay.settle_to_joint_pose(
        world,
        robot,
        q_alpha,
        "learned_alpha075_pose",
        n_fallback_apply=1800,
        n_settle=220,
    )

    f_alpha = v8.capture_features_with_moments(
        "learned_alpha075_pose",
        OUTPUT_DIR,
        goal_moment_features,
    )

    alpha_row = make_v8_log_row(
        iter_idx=0,
        features=f_alpha,
        q_cmd=q_alpha,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="alpha075_reference",
    )

    print(
        f"alpha: center={alpha_row['center_err_px']:.2f}, "
        f"area={alpha_row['area']:.1f}, margin={alpha_row['bbox_margin_px']:.1f}, "
        f"corner={alpha_row['corner_rmse_norm']:.5f}"
    )

    # -------------------------------------------------------------------------
    # v8 IBVS from alpha.
    # -------------------------------------------------------------------------
    # Analytical RGB-D corner IBVS from learned alpha.
    # -------------------------------------------------------------------------
    q_final, analytical_df = run_analytical_corner_ibvs_from_alpha(
        world=world,
        robot=robot,
        q_alpha=q_alpha,
        goal_moment_features=goal_moment_features,
        goal_corner_norm=goal_corner_norm,
    )

    f_final = v8.capture_features_with_moments(
        "final_after_analytical_corner_ibvs",
        OUTPUT_DIR,
        goal_moment_features,
    )

    final_row = make_v8_log_row(
        iter_idx=999,
        features=f_final,
        q_cmd=q_final,
        q_actual=get_actual_q6(robot),
        goal_corner_norm=goal_corner_norm,
        stage="final_after_analytical_corner_ibvs",
    )
    final_row = add_edge_axis_metric_to_row(final_row)

    milestones = [
        current_row,
        alpha_row,
        final_row,
    ]

    milestone_df = pd.DataFrame(milestones)

    analytical_csv = OUTPUT_DIR / "stage2_analytical_corner_ibvs_log.csv"
    corner_csv = OUTPUT_DIR / "stage4_q5_servo_log_NOT_USED.csv"
    polish_csv = OUTPUT_DIR / "stage5_fast_center_recovery_log_NOT_USED.csv"

    analytical_df.to_csv(analytical_csv, index=False)
    # q5/corner stage not used
    # fast recovery stage not used

    all_rows = pd.DataFrame(
        [
            current_row,
            alpha_row,
            best_replay_row,
            after_corner_row,
            final_row,
        ]
    )
    milestone_csv = OUTPUT_DIR / "milestone_metrics.csv"
    all_rows.to_csv(milestone_csv, index=False)

    summary = {
        "sample_id": SAMPLE_ID,
        "controller": "learned_alpha075_then_analytical_corner_ibvs",
        "alpha": ALPHA,
        "model_path": str(MODEL_PATH),
        "q_current": q_current.tolist(),
        "q_goal": q_goal.tolist(),
        "q_alpha": q_alpha.tolist(),
        "true_delta_q": true_delta_q.tolist(),
        "pred_delta_q": pred_delta_q.tolist(),
        "pred_delta_error_norm": float(np.linalg.norm(pred_delta_error)),
        "dataset_goal_reference": {
            "source": "saved dataset goal_extractor_outputs/top_surface_mask.png and top_surface_features.csv",
            "settle": oracle_settle,
            "features": {
                "cx": safe_float(f_goal.get("cx", f_goal.get("centroid_x", np.nan))),
                "cy": safe_float(f_goal.get("cy", f_goal.get("centroid_y", np.nan))),
                "area": safe_float(f_goal.get("area", f_goal.get("mask_area", np.nan))),
                "mask_path": str(goal_mask_path),
            },
            "goal_corner_norm": goal_corner_norm.tolist(),
            "goal_corner_points": goal_pts.tolist(),
        },
        "current_reference": current_row,
        "alpha075_reference": alpha_row,
        "best_v8_selected": {
            "best_iter": int(best_row["iter"]),
            "q_best_actual": q_best_actual.tolist(),
            "row": best_row,
        },
        "best_actual_replay": best_replay_row,
        "after_corner_refinement": after_corner_row,
        "final_after_fast_center_recovery": final_row,
        "analytical_timing": summarize_analytical_timing(analytical_df),
        "outputs": {
            "output_dir": str(OUTPUT_DIR),
            "stage2_analytical_corner_ibvs_log": str(analytical_csv),
            "stage4_q5_servo_log": "not_used",
            "stage5_fast_center_recovery_log": "not_used",
            "milestone_metrics": str(milestone_csv),
            "summary_json": str(OUTPUT_DIR / "summary.json"),
        },
    }

    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary saved ===")
    print(summary_path)
    print(analytical_csv)
    print('q5/corner stage not used')
    print('fast recovery stage not used')
    print(milestone_csv)

    print("\n=== Final milestone metrics ===")
    cols = [
        "stage",
        "cx",
        "cy",
        "area",
        "center_err_px",
        "log_area_err",
        "bbox_margin_px",
        "eta_error_norm",
        "axis_ratio",
        "theta",
        "theta_moment_deg",
        "corner_rmse_norm",
        "score_with_corner",
    ]
    print(all_rows[cols].to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    finally:
        base.simulation_app.close()
