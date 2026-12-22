"""Non-overwriting admission artifacts for Phase-1 live architecture wrappers.

This layer changes only initial-state/goal admission. Frozen controller modules
are referenced by hash and are not imported during validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from pathlib import Path
from typing import Any, Dict, List

from .analytical_goal import generate_dataset_a_cube_goal
from .constants import OUTPUT_ROOT, REPO_ROOT
from .datasets import normalize_sample


CORNER_RUNNER = REPO_ROOT / "ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1.py"
MOMENT_RUNNER = REPO_ROOT / "ibvs/dataset_A_v2/scripts/run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1.py"
GEOMETRY_RUNNER = REPO_ROOT / "ibvs/dataset_A_v2/scripts/run_geometric_open_loop_initializer_sample_0001.py"
V13_RUNNER = REPO_ROOT / "ibvs/dataset_B_fixed_cuboid/scripts/run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor.py"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command(parts: List[Any]) -> str:
    return shlex.join([str(value) for value in parts])


def _raw_admission(sample: Any, architecture: str, root: Path) -> Dict[str, Any]:
    return {
        "admission_schema_version": "phase1-raw-start-1.0.0",
        "sample_id": sample.sample_id,
        "dataset": sample.dataset,
        "architecture_id": architecture,
        "status": "ok",
        "selected": True,
        "handoff_ok": True,
        "tag": "phase1_raw_start_no_geometric_initialization",
        "q_candidate_arm_rad": sample.initial_robot_state,
        "q_semantics": "exact dataset actual S0 arm6 state; not a geometric candidate",
        "geometric_initialization_executed": False,
        "actual_state_source": sample.metadata_path,
        "goal_source": sample.benchmark_goal_source,
        "historical_recorded_goal_used": False,
        "common_output_root": str(root),
    }


def build_architecture_plan(dataset: str, architecture: str, sample_id: str) -> Dict[str, Any]:
    if architecture not in {f"A{i}" for i in range(1, 9)}:
        raise ValueError(architecture)
    sample = normalize_sample(dataset, sample_id)
    root = OUTPUT_ROOT / dataset / architecture / sample_id
    admission = _raw_admission(sample, architecture, root)
    goal = generate_dataset_a_cube_goal() if dataset == "Dataset_A" else None
    common = {
        "dataset": dataset,
        "architecture_id": architecture,
        "sample_id": sample_id,
        "goal_source": sample.benchmark_goal_source,
        "historical_recorded_goal_used": False,
        "initial_state_source": sample.metadata_path,
        "initial_robot_state_arm6": sample.initial_robot_state,
        "output_root": str(root),
        "non_overwriting": True,
        "controller_law_changes": [],
        "threshold_changes": [],
        "live_process_launched_by_this_plan": False,
    }
    if architecture == "A1":
        command = _command([
            "python", CORNER_RUNNER, "--sample-id", sample_id,
            "--sample-dir", sample.dataset_root + "/" + sample_id,
            "--selected-candidate-json", root / "raw_start_admission.json",
            "--output-dir", root / "controller", "--goal-margin-px", "10",
        ])
        return {**common, "status": "READY_FOR_ONE_SAMPLE_COMMAND_REVIEW",
                "controller": str(CORNER_RUNNER), "controller_sha256": _hash(CORNER_RUNNER),
                "admission": admission, "live_command": command,
                "implementation_note": "existing analytical corner runner receives S0 as a no-motion admission; no geometric initializer is launched"}
    if architecture == "A2":
        status = (
            "BLOCKED_D4_MOMENT_SYMMETRY_ADAPTER_REQUIRED"
            if dataset == "Dataset_A" else "READY_FOR_ONE_SAMPLE_COMMAND_REVIEW"
        )
        command = _command([
            "python", MOMENT_RUNNER, "--sample-id", sample_id,
            "--sample-dir", sample.dataset_root + "/" + sample_id,
            "--geometric-output-dir", root, "--output-dir", root / "controller",
            "--reuse-existing-geometric",
        ]) if dataset == "Dataset_B" and sample_id == "sample_0001" else None
        return {**common, "status": status, "controller": str(MOMENT_RUNNER),
                "controller_sha256": _hash(MOMENT_RUNNER), "admission": admission,
                "live_command": command,
                "blocker": ("frozen moment orchestration hard-codes C2 in interaction, error, control, and convergence reporting; thread D4 as an adapter parameter before execution" if dataset == "Dataset_A" else None)}
    if architecture == "A3":
        command = _command(["python", GEOMETRY_RUNNER,
                            "--sample-dir", sample.dataset_root + "/" + sample_id,
                            "--output-dir", root / "controller"])
        return {**common, "status": "READY_FOR_ONE_SAMPLE_COMMAND_REVIEW" if dataset == "Dataset_A" else "HISTORICAL_REAGGREGATION",
                "controller": str(GEOMETRY_RUNNER), "controller_sha256": _hash(GEOMETRY_RUNNER),
                "live_command": command if dataset == "Dataset_A" else None}
    if architecture == "A4":
        return {**common, "status": "READY_AFTER_NEW_A3_ACTUAL_HANDOFF",
                "controller": str(CORNER_RUNNER), "controller_sha256": _hash(CORNER_RUNNER),
                "dependency": f"{dataset}/A3/{sample_id} actual selected handoff under the benchmark analytical goal"}
    if architecture == "A5":
        return {**common, "status": ("BLOCKED_D4_MOMENT_SYMMETRY_ADAPTER_REQUIRED" if dataset == "Dataset_A" else "HISTORICAL_REAGGREGATION"),
                "controller": str(MOMENT_RUNNER), "controller_sha256": _hash(MOMENT_RUNNER),
                "dependency": ("new A3-A actual handoff and D4 moment adapter" if dataset == "Dataset_A" else None)}
    if architecture == "A6":
        return {**common, "status": ("BLOCKED_DATASET_A_V13_COMPLETION_CRITERION_NOT_APPROVED" if dataset == "Dataset_A" else "HISTORICAL_REAGGREGATION"),
                "controller": str(V13_RUNNER), "controller_sha256": _hash(V13_RUNNER),
                "blocker": ("v13 selection and strict completion use the Dataset-B 10px/10%/5deg residual thresholds; no Dataset-A stopping criterion is approved" if dataset == "Dataset_A" else None)}
    controller = "corner" if architecture == "A7" else "moment"
    return {**common, "status": ("BLOCKED_ON_NEW_DATASET_A_A6_ACTUAL_ENDPOINT" if dataset == "Dataset_A" else "READY_FROM_ALL50_ENDPOINT_MANIFEST"),
            "controller": controller, "dependency": ("A6-A methodology and actual endpoint" if dataset == "Dataset_A" else "immutable Dataset-B all50 endpoint manifest")}


def write_plan(plan: Dict[str, Any]) -> Path:
    root = Path(plan["output_root"])
    if root.exists():
        raise FileExistsError(f"refusing to overwrite architecture admission: {root}")
    root.mkdir(parents=True)
    if plan.get("admission"):
        (root / "raw_start_admission.json").write_text(
            json.dumps(plan["admission"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    path = root / "architecture_plan.json"
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("Dataset_A", "Dataset_B"), required=True)
    parser.add_argument("--architecture", choices=tuple(f"A{i}" for i in range(1, 9)), required=True)
    parser.add_argument("--sample-id", default="sample_0001")
    parser.add_argument("--write-admission", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.write_admission == args.validate_only:
        parser.error("choose exactly one of --validate-only or --write-admission")
    plan = build_architecture_plan(args.dataset, args.architecture, args.sample_id)
    if args.write_admission:
        plan["plan_path"] = str(write_plan(plan))
    print(json.dumps(plan, indent=2, sort_keys=True)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
