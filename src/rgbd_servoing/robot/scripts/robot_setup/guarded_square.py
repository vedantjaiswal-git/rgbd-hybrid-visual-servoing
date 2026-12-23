#!/usr/bin/env python3

# Historical/internal commissioning wrapper, retained for check_guards regression
# coverage. Its SHADOW and EXECUTOR source dependencies are not bundled, so this
# is not an independently executable public robot entry point. Final positioning
# source is robot/scripts/hybrid/position.py; see docs/architecture.md.

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from rgbd_servoing.robot.hybrid.guards import load_jacobian_artifact

CAPTURE = ROOT / "scripts/capture_azure_kinect_rgbd.py"
PERCEPTION = ROOT / "src/rgbd_servoing/robot/adapters/perception/real_target_association.py"
COMPARE = ROOT / "src/rgbd_servoing/robot/scripts/diagnostics/compare_square_derivative.py"
SHADOW = ROOT / "src/rgbd_servoing/robot/scripts/shadow_control/run_d4_joint_velocity_shadow_current_snapshot.py"
EXECUTOR = ROOT / "src/rgbd_servoing/robot/scripts/robot_setup/first_ibvs_qdot_step.py"

GOAL = ROOT / "data/phase3_2026-10-01/real_80mm_d4_goal_candidate/goal_candidate.json"
EXTRINSIC = ROOT / "src/rgbd_servoing/robot/config/real_camera_extrinsic.json"


def run(cmd, input_text=None):
    print("\n$", " ".join(str(x) for x in cmd))
    subprocess.run(
        [str(x) for x in cmd],
        input=input_text,
        text=True,
        check=True,
    )


def recursive_find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = recursive_find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = recursive_find(v, key)
            if r is not None:
                return r
    return None


def observation(root, idx):
    obs = root / f"obs_{idx:02d}"
    capture = obs / "capture"
    perception = obs / "target_association"
    comparison = obs / "d4_row_comparison"
    shadow = obs / "joint_velocity_shadow"

    obs.mkdir(parents=True, exist_ok=True)

    run([
        "python3", CAPTURE,
        "--out", capture,
        "--warmup", "10",
    ])

    run([
        "python3", PERCEPTION,
        "--rgb", capture / "rgb.png",
        "--depth", capture / "depth.npy",
        "--out", perception,
    ])

    run([
        "python3", COMPARE,
        "--rgb", capture / "rgb.png",
        "--depth", capture / "depth.npy",
        "--top-surface-mask", perception / "top_surface_mask.png",
        "--perception-summary", perception / "summary.json",
        "--goal", GOAL,
        "--extrinsic", EXTRINSIC,
        "--output", comparison,
    ])

    run([
        "python3", SHADOW,
        "--live",
        "--comparison", comparison / "comparison_summary.json",
        "--output", shadow,
    ])

    p = json.load(open(perception / "summary.json"))
    c = json.load(open(comparison / "comparison_summary.json"))
    q = json.load(open(shadow / "frozen_d4_qdot.json"))
    # The qdot artifact references diagnostics; it does not embed J rank/cond.
    # Refuse missing/nonfinite/inconsistent evidence instead of skipping guards.
    jac = load_jacobian_artifact(shadow / "frozen_d4_qdot.json")

    err = recursive_find(c, "final_controller_error_vector")
    if err is None:
        raise RuntimeError("No D4 error vector found")

    err = np.asarray(err, dtype=float)

    row = {
        "observation": idx,
        "cx": recursive_find(p, "cx"),
        "cy": recursive_find(p, "cy"),
        "z10_m": recursive_find(p, "z10_m"),
        "z50_m": recursive_find(p, "z50_m"),
        "z90_m": recursive_find(p, "z90_m"),
        "bbox_x": recursive_find(p, "bbox_x"),
        "bbox_y": recursive_find(p, "bbox_y"),
        "bbox_w": recursive_find(p, "bbox_w"),
        "bbox_h": recursive_find(p, "bbox_h"),
        "xg_error": float(err[0]),
        "yg_error": float(err[1]),
        "rho_error": float(err[2]),
        "theta_error": float(err[3]),
        "raw_error_norm": float(np.linalg.norm(err)),
        "jacobian_rank": jac["rank"],
        "jacobian_condition": jac["condition_number"],
        "qdot_max_raw": max(abs(float(x)) for x in q["raw_qdot_rad_s"]),
    }

    return row, q


def check_guards(row, args):
    reasons = []

    if row["z50_m"] is None:
        reasons.append("missing z50")
    elif row["z50_m"] <= args.min_z50:
        reasons.append(
            f"z50 {row['z50_m']:.4f} m <= minimum {args.min_z50:.4f} m"
        )

    if row["z10_m"] is None:
        reasons.append("missing z10")
    elif row["z10_m"] <= args.min_z10:
        reasons.append(
            f"z10 {row['z10_m']:.4f} m <= minimum {args.min_z10:.4f} m"
        )

    if row["jacobian_rank"] is None or not np.isfinite(float(row["jacobian_rank"])):
        reasons.append("missing/nonfinite Jacobian rank")
    elif float(row["jacobian_rank"]) != 6:
        reasons.append(f"Jacobian rank {row['jacobian_rank']} != 6")

    if (
        row["jacobian_condition"] is None
        or not np.isfinite(float(row["jacobian_condition"]))
    ):
        reasons.append("missing/nonfinite Jacobian condition")
    elif float(row["jacobian_condition"]) > args.max_jacobian_condition:
        reasons.append(
            f"Jacobian condition {row['jacobian_condition']:.3f} "
            f"> {args.max_jacobian_condition:.3f}"
        )

    x = row["bbox_x"]
    y = row["bbox_y"]
    w = row["bbox_w"]
    h = row["bbox_h"]

    if None not in (x, y, w, h):
        left = x
        right = 1280 - (x + w)
        top = y
        bottom = 720 - (y + h)
        margin = min(left, right, top, bottom)

        if margin < args.min_image_margin:
            reasons.append(
                f"target bbox image margin {margin}px "
                f"< {args.min_image_margin}px"
            )

    return reasons


def save_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--steps", type=int, default=12)

    # Physical limits must be consciously supplied/approved.
    ap.add_argument("--min-z50", type=float, required=True)
    ap.add_argument("--min-z10", type=float, required=True)

    ap.add_argument("--min-image-margin", type=int, default=25)
    ap.add_argument("--max-jacobian-condition", type=float, default=15.0)

    ap.add_argument("--max-joint-speed", type=float, default=0.018)
    ap.add_argument("--duration", type=float, default=0.50)
    ap.add_argument("--acceleration", type=float, default=1.0)
    ap.add_argument("--publish-rate", type=float, default=50.0)
    ap.add_argument("--zero-stop-duration", type=float, default=0.50)
    ap.add_argument("--max-observed-delta", type=float, default=0.015)

    ap.add_argument(
        "--max-consecutive-norm-worsening",
        type=int,
        default=3,
    )

    ap.add_argument("--settle", type=float, default=0.75)
    ap.add_argument("--output", required=True)

    args = ap.parse_args()

    if not (1 <= args.steps <= 120):
        ap.error("--steps must be between 1 and 120")

    if args.min_z10 >= args.min_z50:
        ap.error("--min-z10 must be lower than --min-z50")

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    print("\n============================================================")
    print(" GUARDED REAL D4 CLOSED-LOOP CONVERGENCE RUN")
    print("============================================================")
    print("steps maximum:             ", args.steps)
    print("max |qdot|:                ", args.max_joint_speed, "rad/s")
    print("motion interval:           ", args.duration, "s")
    print("min median depth z50:      ", args.min_z50, "m")
    print("min near depth z10:        ", args.min_z10, "m")
    print("minimum image margin:      ", args.min_image_margin, "px")
    print("max Jacobian condition:    ", args.max_jacobian_condition)
    print("norm-worsening stop count: ", args.max_consecutive_norm_worsening)
    print("output:                    ", root)
    print()
    print("The run recomputes RGB-D, D4 control, and the live Jacobian")
    print("before EVERY physical motion.")
    print("============================================================")

    confirm = input(
        "\nType exactly GUARDED12 to authorize this bounded run: "
    ).strip()

    if confirm != "GUARDED12":
        print("Aborted. No motion commanded.")
        return

    rows = []
    worsening_count = 0
    previous_norm = None
    stop_reason = None

    for i in range(args.steps + 1):
        print("\n============================================================")
        print(f" OBSERVATION {i:02d}")
        print("============================================================")

        row, qdot = observation(root, i)
        rows.append(row)

        print(
            "\nSTATE:"
            f"\n  xg     {row['xg_error']:+.6f}"
            f"\n  yg     {row['yg_error']:+.6f}"
            f"\n  rho    {row['rho_error']:+.6f}"
            f"\n  theta  {row['theta_error']:+.6f}"
            f"\n  norm   {row['raw_error_norm']:.6f}"
            f"\n  z10    {row['z10_m']}"
            f"\n  z50    {row['z50_m']}"
            f"\n  bbox   x={row['bbox_x']} y={row['bbox_y']} "
            f"w={row['bbox_w']} h={row['bbox_h']}"
            f"\n  J rank {row['jacobian_rank']}"
            f"\n  J cond {row['jacobian_condition']}"
        )

        reasons = check_guards(row, args)

        if previous_norm is not None:
            if row["raw_error_norm"] > previous_norm:
                worsening_count += 1
            else:
                worsening_count = 0

        previous_norm = row["raw_error_norm"]

        if worsening_count >= args.max_consecutive_norm_worsening:
            reasons.append(
                f"raw error norm worsened for "
                f"{worsening_count} consecutive observations"
            )

        save_csv(root / "trajectory.csv", rows)

        if reasons:
            stop_reason = "; ".join(reasons)
            print("\nGUARD STOP:")
            for r in reasons:
                print(" -", r)
            break

        if i == args.steps:
            print("\nRequested maximum number of motions completed.")
            break

        motion_dir = root / f"motion_{i+1:02d}"
        motion_dir.mkdir(parents=True, exist_ok=True)

        print("\n------------------------------------------------------------")
        print(f" EXECUTING MOTION {i+1:02d}/{args.steps}")
        print("------------------------------------------------------------")

        run([
            EXECUTOR,
            "--qdot-json",
            root / f"obs_{i:02d}/joint_velocity_shadow/frozen_d4_qdot.json",
            "--max-joint-speed", str(args.max_joint_speed),
            "--duration", str(args.duration),
            "--acceleration", str(args.acceleration),
            "--publish-rate", str(args.publish_rate),
            "--zero-stop-duration", str(args.zero_stop_duration),
            "--max-observed-delta", str(args.max_observed_delta),
            "--execute",
            "--output", motion_dir / "executed_step.json",
        ], input_text="MOVE\n")

        movement = json.load(open(motion_dir / "executed_step.json"))

        if movement.get("abort_reason"):
            stop_reason = (
                "motion executor abort: "
                + movement["abort_reason"]
            )
            print("\nGUARD STOP:", stop_reason)
            break

        time.sleep(args.settle)

    summary = {
        "settings": vars(args),
        "observations_completed": len(rows),
        "motions_completed": max(0, len(rows) - 1),
        "stop_reason": stop_reason,
        "trajectory": rows,
    }

    with open(root / "guarded_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    save_csv(root / "trajectory.csv", rows)

    print("\n============================================================")
    print(" GUARDED RUN COMPLETE")
    print("============================================================")

    for r in rows:
        print(
            f"obs {r['observation']:02d} | "
            f"xg {r['xg_error']:+.5f} | "
            f"yg {r['yg_error']:+.5f} | "
            f"rho {r['rho_error']:+.5f} | "
            f"theta {r['theta_error']:+.5f} | "
            f"norm {r['raw_error_norm']:.5f} | "
            f"z50 {r['z50_m']}"
        )

    print()
    print("stop reason:", stop_reason)
    print("saved:", root / "guarded_summary.json")
    print("saved:", root / "trajectory.csv")
    print("Robot left stopped after final zero-speed sequence.")


if __name__ == "__main__":
    main()
