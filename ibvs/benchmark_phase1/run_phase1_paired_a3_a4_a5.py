#!/usr/bin/env python3
"""Phase-1 paired A3/A4/A5 coordinator."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ibvs.benchmark_phase1.constants import OUTPUT_ROOT, REPO_ROOT
from ibvs.benchmark_phase1.datasets import normalize_sample


GEOMETRY = (
    REPO_ROOT
    / "ibvs/dataset_A_v2/scripts/"
    "run_geometric_open_loop_initializer_sample_0001.py"
)

CORNER = (
    REPO_ROOT
    / "ibvs/dataset_A_v2/scripts/"
    "run_geometric_selected_then_analytical_corner_ibvs_"
    "geometry_adaptive_goal_v1.py"
)

A5_ADAPTER = (
    REPO_ROOT
    / "ibvs/benchmark_phase1/"
    "run_phase1_frozen_moment_ibvs_from_handoff.py"
)

MIN_FREE_BYTES = 25 * 1024**3

REPLAY_MAX_JOINT_RAD = 1e-4
REPLAY_MAX_CENTROID_PX = 2.0
REPLAY_MAX_AREA_REL = 0.01


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)

    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Refusing to overwrite {path}")
        return

    path.write_text(text, encoding="utf-8")


def architecture_root(
    dataset: str,
    architecture: str,
    sample: str,
    label: str,
):
    return (
        OUTPUT_ROOT
        / dataset
        / architecture
        / sample
        / label
    )


def tree_bytes(path: Path):
    if not path.exists():
        return 0

    return sum(
        p.stat().st_size
        for p in path.rglob("*")
        if p.is_file()
    )


def completion_path(dataset: str, sample: str, label: str):
    return (
        OUTPUT_ROOT
        / "paired_campaigns"
        / label
        / dataset
        / f"{sample}.complete.json"
    )


def save_a3_selected(
    dataset: str,
    sid: str,
    label: str,
    selected: dict[str, Any],
):
    a3 = architecture_root(dataset, "A3", sid, label)
    a3.mkdir(parents=True, exist_ok=False)

    artifacts = {}

    for key, filename in (
        ("rgb_path", "rgb.png"),
        ("depth_path", "depth.npy"),
        ("mask_path", "mask.png"),
        ("debug_image", "debug.png"),
    ):
        raw = selected.get(key)

        if not raw:
            continue

        src = Path(str(raw))

        if not src.is_file():
            continue

        dst = a3 / filename
        shutil.copy2(src, dst)

        selected[key] = str(dst)
        artifacts[key] = str(dst)

    selected["phase1_paired_selected_candidate"] = True

    selected_json = a3 / "selected_candidate_metrics.json"
    write_json(selected_json, selected)

    endpoint = {
        "architecture": "A3",
        "dataset": dataset,
        "sample_id": sid,
        "created_utc": now(),
        "selected_candidate": selected.get("tag"),
        "selected_target_joints": selected.get("q_candidate_arm_rad"),
        "historical_handoff_valid": selected.get("handoff_ok"),
        "basin_valid": selected.get(
            "generated_goal_inside_analytical_basin"
        ),
        "score": selected.get("selection_score"),
        "score_components": selected.get(
            "selection_score_components"
        ),
        "actual_state": {
            k: selected.get(k)
            for k in (
                "actual_q_arm_after_rad",
                "actual_ee_position_usd_m",
                "actual_camera_position_usd_m",
                "actual_cx_px",
                "actual_cy_px",
                "area_px",
                "bbox_margin_px",
                "L_rank",
                "L_cond",
                "corner_depths_m",
            )
        },
        "artifacts": artifacts,
        "already_task_operational": None,
        "visual_audit_status": None,
        "source_candidate_json": str(selected_json),
    }

    write_json(a3 / "a3_endpoint_manifest.json", endpoint)

    return selected_json, endpoint


def replay_verification(
    endpoint: dict[str, Any],
    a4_summary: dict[str, Any],
):
    original = endpoint["actual_state"]

    fresh = a4_summary.get("geometric_start") or {}
    settle = (
        (a4_summary.get("settle") or {})
        .get("geometric_start")
        or {}
    )

    q_target = settle.get("target_q")
    q_actual = settle.get("actual_q")

    joint_error = None

    if isinstance(q_target, list) and isinstance(q_actual, list):
        joint_error = max(
            abs(float(a) - float(b))
            for a, b in zip(q_target, q_actual)
        )

    cx0 = original.get("actual_cx_px")
    cy0 = original.get("actual_cy_px")

    cx1 = fresh.get("cx")
    cy1 = fresh.get("cy")

    centroid_error = None

    if None not in (cx0, cy0, cx1, cy1):
        centroid_error = (
            (float(cx1) - float(cx0)) ** 2
            + (float(cy1) - float(cy0)) ** 2
        ) ** 0.5

    area0 = original.get("area_px")
    area1 = fresh.get("area")

    area_relative_error = None

    if area0 not in (None, 0) and area1 is not None:
        area_relative_error = (
            float(area1) / float(area0) - 1.0
        )

    bbox_margin = fresh.get("bbox_margin_px")

    perception_valid = (
        cx1 is not None
        and cy1 is not None
        and area1 is not None
        and float(area1) > 0
    )

    full_visible = (
        bbox_margin is not None
        and float(bbox_margin) >= 0.0
    )

    checks = {
        "joint": (
            joint_error is not None
            and joint_error <= REPLAY_MAX_JOINT_RAD
        ),
        "centroid": (
            centroid_error is not None
            and centroid_error <= REPLAY_MAX_CENTROID_PX
        ),
        "area": (
            area_relative_error is not None
            and abs(area_relative_error)
            <= REPLAY_MAX_AREA_REL
        ),
        "valid_perception": perception_valid,
        "full_object_visible": full_visible,
    }

    passed = all(checks.values())

    return {
        "kind": "fresh_A4_start_verified_replay",
        "A5_start_verified": passed,
        "thresholds": {
            "max_abs_joint_error_rad": REPLAY_MAX_JOINT_RAD,
            "centroid_difference_px": REPLAY_MAX_CENTROID_PX,
            "absolute_area_relative_difference": REPLAY_MAX_AREA_REL,
            "bbox_margin_px": ">=0",
        },
        "max_abs_joint_difference": joint_error,
        "centroid_difference_px": centroid_error,
        "area_relative_difference": area_relative_error,
        "bbox_margin_px": bbox_margin,
        "valid_perception": perception_valid,
        "full_object_visible": full_visible,
        "checks": checks,
        "symmetry_orientation_difference_deg": None,
        "orientation_gate": (
            "not used for replay acceptance; Dataset A D4 square "
            "orientation can be representation-ambiguous"
        ),
        "A4_fresh_target_q": q_target,
        "A4_fresh_actual_q": q_actual,
        "A4_fresh_features": fresh,
    }


def run_full(args):
    dataset = args.dataset
    sid = normalize_sample(dataset, args.sample_id).sample_id
    label = args.run_label

    complete = completion_path(dataset, sid, label)

    if complete.exists():
        print(
            f"[paired] SKIP complete: "
            f"{dataset} {sid} {label}"
        )
        return 0

    if shutil.disk_usage(OUTPUT_ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError(
            "Free space below 25 GiB before sample start"
        )

    sample = normalize_sample(dataset, sid)

    a3 = architecture_root(dataset, "A3", sid, label)
    a4 = architecture_root(dataset, "A4", sid, label)
    a5 = architecture_root(dataset, "A5", sid, label)

    if any(p.exists() for p in (a3, a4, a5)):
        raise FileExistsError(
            "Partial outputs already exist without completion marker. "
            "Use a new run label."
        )

    print(f"[paired] {dataset} {sid}: A3")

    with tempfile.TemporaryDirectory(
        prefix="phase1_a3_candidate_sweep_"
    ) as temp:

        staging = Path(temp) / "geometry"

        subprocess.run(
            [
                sys.executable,
                str(GEOMETRY),
                "--sample-dir",
                str(Path(sample.metadata_path).parent),
                "--output-dir",
                str(staging),
            ],
            check=True,
        )

        selected = json.loads(
            (
                staging
                / "selected_candidate_metrics.json"
            ).read_text()
        )

        selected_json, endpoint = save_a3_selected(
            dataset,
            sid,
            label,
            selected,
        )

    print(f"[paired] {dataset} {sid}: A4")

    subprocess.run(
        [
            sys.executable,
            str(CORNER),
            "--sample-id",
            sid,
            "--sample-dir",
            str(Path(sample.metadata_path).parent),
            "--selected-candidate-json",
            str(selected_json),
            "--output-dir",
            str(a4),
            "--artifact-mode",
            "milestone",
            "--stop-rmse",
            "0.015",
            "--max-iters",
            "60",
            "--max-joint-step-rad",
            "0.015",
            "--iter-settle-steps",
            "8",
        ],
        check=True,
    )

    a4_summary = json.loads(
        (a4 / "summary.json").read_text()
    )

    replay = replay_verification(
        endpoint,
        a4_summary,
    )

    campaign_dir = (
        OUTPUT_ROOT
        / "paired_campaigns"
        / label
        / dataset
    )

    replay_file = campaign_dir / f"{sid}.replay.json"
    write_json(replay_file, replay)

    print(
        "[paired] replay:",
        json.dumps(
            {
                "pass": replay["A5_start_verified"],
                "joint": replay["max_abs_joint_difference"],
                "centroid_px": replay[
                    "centroid_difference_px"
                ],
                "area_rel": replay[
                    "area_relative_difference"
                ],
                "bbox_margin": replay["bbox_margin_px"],
            },
            indent=2,
        ),
    )

    if not replay["A5_start_verified"]:
        record = {
            "dataset": dataset,
            "sample_id": sid,
            "run_label": label,
            "A3": endpoint,
            "A4_summary": str(a4 / "summary.json"),
            "A5_status": "blocked_replay_invalid",
            "replay": replay,
            "completed": False,
        }

        write_json(
            campaign_dir / f"{sid}.json",
            record,
        )

        print(
            "[paired] A5 BLOCKED because replay "
            "equivalence failed"
        )

        return 3

    if shutil.disk_usage(OUTPUT_ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError(
            "Free space below 25 GiB before A5"
        )

    print(f"[paired] {dataset} {sid}: A5")

    subprocess.run(
        [
            sys.executable,
            str(A5_ADAPTER),
            "--dataset",
            dataset,
            "--sample-id",
            sid,
            "--handoff-json",
            str(selected_json),
            "--output-dir",
            str(a5),
        ],
        check=True,
    )

    shutil.copy2(
        replay_file,
        a5 / "replay_verification.json",
    )

    a5_summary = a5 / "convergence_summary.json"

    if not a5_summary.is_file():
        raise RuntimeError(
            f"A5 summary missing: {a5_summary}"
        )

    record = {
        "schema": "phase1-paired-a3-a4-a5-v1",
        "dataset": dataset,
        "sample_id": sid,
        "run_label": label,
        "completed_utc": now(),
        "A3": {
            "endpoint_manifest": str(
                a3 / "a3_endpoint_manifest.json"
            ),
            "selected_candidate": str(selected_json),
        },
        "A4": {
            "summary": str(a4 / "summary.json"),
            "frozen_stop_rmse": 0.015,
            "maximum_iterations": 60,
        },
        "replay": replay,
        "A5": {
            "summary": str(a5_summary),
            "source_A3_selected_candidate": str(
                selected_json
            ),
        },
        "bytes": {
            "A3": tree_bytes(a3),
            "A4": tree_bytes(a4),
            "A5": tree_bytes(a5),
        },
        "completed": True,
    }

    result_file = campaign_dir / f"{sid}.json"
    write_json(result_file, record)

    write_json(
        complete,
        {
            "dataset": dataset,
            "sample_id": sid,
            "run_label": label,
            "completed_utc": now(),
            "result": str(result_file),
        },
    )

    print(
        f"[paired] COMPLETE {dataset} {sid}\n"
        f"A3 bytes = {record['bytes']['A3']}\n"
        f"A4 bytes = {record['bytes']['A4']}\n"
        f"A5 bytes = {record['bytes']['A5']}"
    )

    return 0


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--dataset",
        choices=("Dataset_A", "Dataset_B"),
        required=True,
    )

    p.add_argument(
        "--sample-id",
        required=True,
    )

    p.add_argument(
        "--run-label",
        required=True,
    )

    p.add_argument(
        "--validate-only",
        action="store_true",
    )

    p.add_argument(
        "--run-full-paired",
        action="store_true",
    )

    args = p.parse_args()

    if args.validate_only:
        print(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "sample_id": args.sample_id,
                    "run_label": args.run_label,
                    "A3_source": str(GEOMETRY),
                    "A4_source": str(CORNER),
                    "A5_adapter": str(A5_ADAPTER),
                    "A4_stop_rmse": 0.015,
                    "A4_max_iters": 60,
                    "replay_thresholds": {
                        "joint_rad": REPLAY_MAX_JOINT_RAD,
                        "centroid_px": REPLAY_MAX_CENTROID_PX,
                        "area_relative": REPLAY_MAX_AREA_REL,
                        "bbox_margin": ">=0",
                    },
                },
                indent=2,
            )
        )
        return 0

    if not args.run_full_paired:
        p.error(
            "choose --validate-only or --run-full-paired"
        )

    return run_full(args)


if __name__ == "__main__":
    raise SystemExit(main())
