import json
import math
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

# Reuse existing working Isaac/capture helpers.
import run_decoupled_centroid_area_ibvs_sample_0001_v8_late_plane_normal_control as v8

base = v8.base


# =============================================================================
# Paths
# =============================================================================
SAMPLE_ID = "sample_0001"

SAMPLE_DIR = base.THESIS_WS / "dataset/dataset_A_clean_cuboid_v2/sample_0001"
OUT_ROOT = base.THESIS_WS / "ibvs/dataset_A_v2/outputs"

MODEL_DIR = OUT_ROOT / "learned_goal_joint_delta_baseline"
MODEL_PATH = MODEL_DIR / "best_delta_q_model.joblib"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"
FEATURE_MEDIANS_PATH = MODEL_DIR / "feature_medians.json"
TRAINING_TABLE_PATH = MODEL_DIR / "training_table_raw.csv"

OUTPUT_DIR = OUT_ROOT / "learned_coarse_goal_pose_sample_0001"

ROBOT_PATH = v8.ROBOT_PATH


# =============================================================================
# Utility
# =============================================================================
def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


def load_metadata():
    with open(base.METADATA_PATH, "r") as f:
        return json.load(f)


def load_training_row():
    df = pd.read_csv(TRAINING_TABLE_PATH)
    row_df = df[df["sample_id"] == SAMPLE_ID]

    if len(row_df) != 1:
        raise RuntimeError(f"Expected exactly one row for {SAMPLE_ID}, got {len(row_df)}")

    return row_df.iloc[0].to_dict()


def prepare_model_input_from_training_row(row):
    with open(FEATURE_COLUMNS_PATH, "r") as f:
        feature_cols = json.load(f)

    medians = pd.read_json(FEATURE_MEDIANS_PATH, typ="series")

    X = pd.DataFrame([row])

    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan

    X = X[feature_cols].copy()
    X = X.fillna(medians)
    X = X.fillna(0.0)

    return X


def get_full_actual_q(robot):
    try:
        q = robot.get_joint_positions()
        if q is None:
            return None
        return np.asarray(q, dtype=float).reshape(-1)
    except Exception as exc:
        print(f"get_full_actual_q failed: {type(exc).__name__}: {exc}")
        return None


def get_actual_q(robot):
    q_full = get_full_actual_q(robot)
    if q_full is None:
        return None
    return q_full[:6].copy()


def make_full_q_target(robot, q_ur10_target):
    """
    Isaac articulation has 14 DOFs. UR10 joints are indices 0:6.
    Preserve the remaining DOFs and replace only UR10 joints.
    """
    q_ur10_target = np.asarray(q_ur10_target, dtype=float).reshape(6)

    q_full = get_full_actual_q(robot)

    if q_full is None:
        # Fallback: create 14-DOF vector if current state cannot be read.
        q_full = np.zeros(14, dtype=float)

    if q_full.shape[0] < 6:
        raise RuntimeError(f"Full articulation q has too few DOFs: shape={q_full.shape}")

    q_full_target = q_full.copy()
    q_full_target[:6] = q_ur10_target

    return q_full_target


def try_direct_setters(robot, q_target):
    """
    Set UR10 target joints inside the full 14-DOF Isaac articulation vector.
    """
    q_target = np.asarray(q_target, dtype=float).reshape(6)
    q_full_target = make_full_q_target(robot, q_target)

    attempts = []

    def record(name, ok, err=""):
        attempts.append({"name": name, "ok": bool(ok), "error": err})

    # Public SingleArticulation setters with full 14-DOF vector.
    try:
        robot.set_joint_positions(q_full_target)
        record("robot.set_joint_positions(q_full_14)", True)
    except Exception as exc:
        record("robot.set_joint_positions(q_full_14)", False, f"{type(exc).__name__}: {exc}")

    try:
        robot.set_joint_positions(positions=q_full_target)
        record("robot.set_joint_positions(positions=q_full_14)", True)
    except Exception as exc:
        record("robot.set_joint_positions(positions=q_full_14)", False, f"{type(exc).__name__}: {exc}")

    try:
        robot.set_joint_velocities(np.zeros_like(q_full_target))
        record("robot.set_joint_velocities(zeros_14)", True)
    except Exception as exc:
        record("robot.set_joint_velocities(zeros_14)", False, f"{type(exc).__name__}: {exc}")

    # Low-level articulation view setters.
    av = getattr(robot, "_articulation_view", None)

    if av is not None:
        q_full_batch = np.asarray([q_full_target], dtype=np.float32)
        zeros_full_batch = np.zeros_like(q_full_batch, dtype=np.float32)

        try:
            av.set_joint_positions(q_full_batch)
            record("_articulation_view.set_joint_positions([q_full_14])", True)
        except Exception as exc:
            record("_articulation_view.set_joint_positions([q_full_14])", False, f"{type(exc).__name__}: {exc}")

        try:
            av.set_joint_position_targets(q_full_batch)
            record("_articulation_view.set_joint_position_targets([q_full_14])", True)
        except Exception as exc:
            record("_articulation_view.set_joint_position_targets([q_full_14])", False, f"{type(exc).__name__}: {exc}")

        try:
            av.set_joint_velocities(zeros_full_batch)
            record("_articulation_view.set_joint_velocities([zeros_14])", True)
        except Exception as exc:
            record("_articulation_view.set_joint_velocities([zeros_14])", False, f"{type(exc).__name__}: {exc}")
    else:
        record("_articulation_view exists", False, "robot has no _articulation_view")

    return attempts


def settle_to_joint_pose(
    world,
    robot,
    q_target,
    pose_name,
    n_fallback_apply=1500,
    n_settle=250,
    fallback_only_if_needed: bool = False,
    fallback_skip_q_error_norm: float = 1e-4,
):
    """
    Move robot to a target UR10 6-joint configuration inside a 14-DOF articulation.
    Validation is only trustworthy if q_error_norm is small.
    """
    total_settle_start = time.perf_counter()
    q_target = np.asarray(q_target, dtype=float).reshape(6)
    fallback_skip_q_error_norm = float(fallback_skip_q_error_norm)
    if (
        not np.isfinite(fallback_skip_q_error_norm)
        or fallback_skip_q_error_norm <= 0.0
    ):
        raise ValueError(
            "fallback_skip_q_error_norm must be finite and strictly positive"
        )

    print(f"\n--- Settling pose: {pose_name} ---")
    print("target UR10 q:", q_target)

    try:
        robot.initialize()
    except Exception:
        pass

    initial_joint_read_start = time.perf_counter()
    q_full_before = get_full_actual_q(robot)
    initial_joint_read_seconds = (
        time.perf_counter() - initial_joint_read_start
    )
    print("full actual q before:", q_full_before)
    if q_full_before is not None:
        print("full DOF count:", len(q_full_before))

    direct_command_before_start = time.perf_counter()
    attempts_before = try_direct_setters(robot, q_target)
    direct_command_before_seconds = (
        time.perf_counter() - direct_command_before_start
    )

    initial_rendered_step_start = time.perf_counter()
    for _ in range(80):
        world.step(render=True)
    initial_rendered_step_seconds = (
        time.perf_counter() - initial_rendered_step_start
    )

    pre_fallback_actual_q = None
    pre_fallback_q_error = None
    pre_fallback_q_error_norm = None
    pre_fallback_joint_read_seconds = 0.0
    fallback_used = True
    fallback_skip_reason = "mode_disabled"

    if fallback_only_if_needed:
        pre_fallback_joint_read_start = time.perf_counter()
        pre_fallback_actual_q = get_actual_q(robot)
        pre_fallback_joint_read_seconds = (
            time.perf_counter() - pre_fallback_joint_read_start
        )

        if pre_fallback_actual_q is None:
            fallback_skip_reason = "pre_fallback_read_failed"
        else:
            pre_fallback_q_error = pre_fallback_actual_q - q_target
            if np.all(np.isfinite(pre_fallback_q_error)):
                pre_fallback_q_error_norm = float(
                    np.linalg.norm(pre_fallback_q_error)
                )
                if np.isfinite(pre_fallback_q_error_norm):
                    if (
                        pre_fallback_q_error_norm
                        < fallback_skip_q_error_norm
                    ):
                        fallback_used = False
                        fallback_skip_reason = (
                            "pre_fallback_error_within_threshold"
                        )
                    else:
                        fallback_skip_reason = (
                            "pre_fallback_error_above_threshold"
                        )
                else:
                    fallback_skip_reason = "pre_fallback_read_failed"
            else:
                fallback_skip_reason = "pre_fallback_read_failed"

    # Use old helper as extra fallback, but direct full setter should now work.
    fallback_command_and_step_seconds = 0.0
    direct_command_after_seconds = 0.0
    fallback_apply_ok = None
    fallback_apply_error = ""
    attempts_after = []

    if fallback_used:
        fallback_command_and_step_start = time.perf_counter()
        try:
            v8.apply_q(world, robot, q_target, n_steps=n_fallback_apply)
            fallback_apply_ok = True
        except Exception as exc:
            fallback_apply_ok = False
            fallback_apply_error = f"{type(exc).__name__}: {exc}"
            print(f"v8.apply_q failed: {fallback_apply_error}")
        fallback_command_and_step_seconds = (
            time.perf_counter() - fallback_command_and_step_start
        )

        direct_command_after_start = time.perf_counter()
        attempts_after = try_direct_setters(robot, q_target)
        direct_command_after_seconds = (
            time.perf_counter() - direct_command_after_start
        )

    final_settle_step_start = time.perf_counter()
    for _ in range(n_settle):
        world.step(render=True)
    final_settle_step_seconds = (
        time.perf_counter() - final_settle_step_start
    )

    final_joint_read_start = time.perf_counter()
    q_actual = get_actual_q(robot)
    q_full_after = get_full_actual_q(robot)
    final_joint_read_seconds = time.perf_counter() - final_joint_read_start

    if q_actual is None:
        q_error = None
        q_error_norm = None
        print("actual UR10 q: unavailable")
    else:
        q_error = q_actual - q_target
        q_error_norm = float(np.linalg.norm(q_error))

        print("actual UR10 q:", q_actual)
        print("UR10 q error:", q_error)
        print(f"UR10 q error norm: {q_error_norm:.8f}")

        if q_error_norm > 0.02:
            print(f"WARNING: {pose_name} did not reach target UR10 q. Captured image is not trustworthy.")

    print("full actual q after:", q_full_after)

    print("setter attempts before fallback:")
    for a in attempts_before:
        print(f"  {a['name']}: {a['ok']} {a['error']}")

    print(f"v8.apply_q fallback ok: {fallback_apply_ok} {fallback_apply_error}")

    print("setter attempts after fallback:")
    for a in attempts_after:
        print(f"  {a['name']}: {a['ok']} {a['error']}")

    total_settle_seconds = time.perf_counter() - total_settle_start

    def json_safe_vector(values):
        if values is None:
            return None
        return [
            float(value) if np.isfinite(value) else None
            for value in np.asarray(values, dtype=float).reshape(-1)
        ]

    return {
        "pose_name": pose_name,
        "target_q": q_target.tolist(),
        "actual_q": q_actual.tolist() if q_actual is not None else None,
        "q_error": q_error.tolist() if q_error is not None else None,
        "q_error_norm": q_error_norm,
        "full_actual_q_after": q_full_after.tolist() if q_full_after is not None else None,
        "fallback_apply_ok": (
            bool(fallback_apply_ok)
            if fallback_apply_ok is not None
            else None
        ),
        "fallback_apply_error": fallback_apply_error,
        "setter_attempts_before": attempts_before,
        "setter_attempts_after": attempts_after,
        "pre_fallback_actual_q": json_safe_vector(
            pre_fallback_actual_q
        ),
        "pre_fallback_q_error": json_safe_vector(
            pre_fallback_q_error
        ),
        "pre_fallback_q_error_norm": pre_fallback_q_error_norm,
        "fallback_only_if_needed": bool(fallback_only_if_needed),
        "fallback_skip_q_error_norm": fallback_skip_q_error_norm,
        "fallback_used": bool(fallback_used),
        "fallback_skip_reason": fallback_skip_reason,
        "initial_joint_read_seconds": float(initial_joint_read_seconds),
        "direct_command_before_seconds": float(
            direct_command_before_seconds
        ),
        "initial_rendered_step_seconds": float(
            initial_rendered_step_seconds
        ),
        "pre_fallback_joint_read_seconds": float(
            pre_fallback_joint_read_seconds
        ),
        "fallback_command_and_step_seconds": float(
            fallback_command_and_step_seconds
        ),
        "direct_command_after_seconds": float(
            direct_command_after_seconds
        ),
        "final_settle_step_seconds": float(final_settle_step_seconds),
        "final_joint_read_seconds": float(final_joint_read_seconds),
        "total_settle_seconds": float(total_settle_seconds),
    }



def capture_features(label):
    features = v8.num.capture_and_extract(label, OUTPUT_DIR)

    extractor_dir = OUTPUT_DIR / f"{label}_extractor_outputs"
    features_csv = extractor_dir / "top_surface_features.csv"

    if features_csv.exists():
        df_full = pd.read_csv(features_csv)
        if len(df_full) == 1:
            for key, value in df_full.iloc[0].to_dict().items():
                try:
                    features[key] = float(value)
                except Exception:
                    features[key] = value

    return features


def load_saved_goal_features():
    row = {}

    for p in [
        SAMPLE_DIR / "goal_features.csv",
        SAMPLE_DIR / "goal_extractor_outputs/top_surface_features.csv",
    ]:
        if p.exists():
            df = pd.read_csv(p)
            if len(df) == 1:
                row.update(df.iloc[0].to_dict())

    if "cx" not in row and "x" in row:
        row["cx"] = row["x"]
    if "cy" not in row and "y" in row:
        row["cy"] = row["y"]

    return row


def metric_summary(features, goal_features):
    cx = safe_float(features.get("cx", features.get("x", np.nan)))
    cy = safe_float(features.get("cy", features.get("y", np.nan)))
    area = safe_float(features.get("area", np.nan))

    gx = safe_float(goal_features.get("cx", goal_features.get("x", np.nan)))
    gy = safe_float(goal_features.get("cy", goal_features.get("y", np.nan)))
    ga = safe_float(goal_features.get("area", np.nan))

    center_err = float(np.linalg.norm([cx - gx, cy - gy]))
    area_ratio = float(area / max(ga, 1e-9))
    log_area_err = float(math.log(max(area, 1e-9) / max(ga, 1e-9)))

    return {
        "cx": cx,
        "cy": cy,
        "area": area,
        "goal_cx": gx,
        "goal_cy": gy,
        "goal_area": ga,
        "center_err_px": center_err,
        "area_ratio_to_goal": area_ratio,
        "log_area_err": log_area_err,
    }


def main():
    np.set_printoptions(precision=6, suppress=True)

    print("\n=== Learned coarse goal-pose validation — sample_0001 ===")
    print(f"Model:  {MODEL_PATH}")
    print(f"Output: {OUTPUT_DIR}")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(SAMPLE_DIR / "current_rgb.png", OUTPUT_DIR / "dataset_current_rgb.png")
    shutil.copy2(SAMPLE_DIR / "goal_rgb.png", OUTPUT_DIR / "dataset_goal_rgb.png")

    metadata = load_metadata()

    q_current = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    q_goal = np.asarray(metadata["goal_joints"], dtype=float).reshape(6)
    true_delta_q = q_goal - q_current

    training_row = load_training_row()
    X = prepare_model_input_from_training_row(training_row)

    model = joblib.load(MODEL_PATH)

    pred_delta_q = np.asarray(model.predict(X)[0], dtype=float).reshape(6)
    q_pred = q_current + pred_delta_q
    delta_error = pred_delta_q - true_delta_q

    print("\nq_current:", q_current)
    print("q_goal:", q_goal)
    print("true_delta_q:", true_delta_q)
    print("pred_delta_q:", pred_delta_q)
    print("delta_error:", delta_error)
    print(f"delta_q_error_norm: {np.linalg.norm(delta_error):.6f}")
    print("q_pred:", q_pred)

    goal_features = load_saved_goal_features()
    print("\nSaved dataset goal features:")
    print(goal_features)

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

    pose_settle_info = {}

    pose_settle_info["current_pose"] = settle_to_joint_pose(
        world, robot, q_current, "current_pose", n_fallback_apply=1000, n_settle=160
    )
    f_current = capture_features("current_pose")
    m_current = metric_summary(f_current, goal_features)

    pose_settle_info["predicted_learned_pose"] = settle_to_joint_pose(
        world, robot, q_pred, "predicted_learned_pose", n_fallback_apply=2500, n_settle=220
    )
    f_pred = capture_features("predicted_learned_pose")
    m_pred = metric_summary(f_pred, goal_features)

    pose_settle_info["oracle_goal_pose"] = settle_to_joint_pose(
        world, robot, q_goal, "oracle_goal_pose", n_fallback_apply=3000, n_settle=260
    )
    f_oracle = capture_features("oracle_goal_pose")
    m_oracle = metric_summary(f_oracle, goal_features)

    summary = {
        "sample_id": SAMPLE_ID,
        "controller": "learned_coarse_goal_pose_ridge_delta_q_replay_check",
        "model_path": str(MODEL_PATH),
        "q_current": q_current.tolist(),
        "q_goal": q_goal.tolist(),
        "true_delta_q": true_delta_q.tolist(),
        "pred_delta_q": pred_delta_q.tolist(),
        "delta_q_error": delta_error.tolist(),
        "delta_q_error_norm": float(np.linalg.norm(delta_error)),
        "q_pred": q_pred.tolist(),
        "pose_settle_info": pose_settle_info,
        "metrics": {
            "current_pose": m_current,
            "predicted_learned_pose": m_pred,
            "oracle_goal_pose": m_oracle,
        },
        "improvements_pred_vs_current": {
            "center_err_reduction_px": float(m_current["center_err_px"] - m_pred["center_err_px"]),
            "area_ratio_change": float(m_pred["area_ratio_to_goal"] - m_current["area_ratio_to_goal"]),
            "log_area_err_abs_reduction": float(abs(m_current["log_area_err"]) - abs(m_pred["log_area_err"])),
        },
        "oracle_replay_check": {
            "dataset_goal_rgb": str(OUTPUT_DIR / "dataset_goal_rgb.png"),
            "oracle_goal_rgb": str(OUTPUT_DIR / "oracle_goal_pose_rgb.png"),
            "oracle_q_error_norm": pose_settle_info["oracle_goal_pose"]["q_error_norm"],
            "oracle_center_err_px": m_oracle["center_err_px"],
            "oracle_area_ratio_to_goal": m_oracle["area_ratio_to_goal"],
        },
        "outputs": {
            "output_dir": str(OUTPUT_DIR),
            "dataset_current_rgb": str(OUTPUT_DIR / "dataset_current_rgb.png"),
            "dataset_goal_rgb": str(OUTPUT_DIR / "dataset_goal_rgb.png"),
            "current_rgb": str(OUTPUT_DIR / "current_pose_rgb.png"),
            "predicted_rgb": str(OUTPUT_DIR / "predicted_learned_pose_rgb.png"),
            "oracle_goal_rgb": str(OUTPUT_DIR / "oracle_goal_pose_rgb.png"),
        },
    }

    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))

    print("\nSaved:")
    print(summary_path)
    print(OUTPUT_DIR)
    print("\n=== Complete ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        base.simulation_app.close()
