"""Static Dataset-B dependency classification for Dataset-A v13 portability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from .constants import OUTPUT_ROOT


DEPENDENCIES: List[Dict[str, Any]] = [
    {"dependency": "v13 decision order, telemetry-only prediction consistency, raw-miss enrichment, cycle transition hooks", "classification": "GENERIC_V13_LOGIC", "portability": "reuse unchanged policy helper"},
    {"dependency": "sample root, metadata keys, scene/robot/camera/object paths and initial arm q", "classification": "DATASET_ADAPTER", "portability": "supply normalized Dataset-A metadata overlay"},
    {"dependency": "0.12x0.05x0.04 dimensions and runtime prim scaling", "classification": "OBJECT_GEOMETRY_ADAPTER", "portability": "supply runtime 0.10x0.10x0.10 cube dimensions"},
    {"dependency": "geometry-adaptive goal solver and centered visibility-height search", "classification": "GENERIC_V13_LOGIC", "portability": "reuse shared solver"},
    {"dependency": "long/short-axis grasp orientation", "classification": "OBJECT_GEOMETRY_ADAPTER", "portability": "shared grasp adapter selects square baseline semantics"},
    {"dependency": "C2 wrapping, C2 residual field names, yaw candidate family and corner correspondence", "classification": "SYMMETRY_ADAPTER", "portability": "thread D4 period and square correspondence through admission/evaluation"},
    {"dependency": "candidate projection, hard visibility/depth/rank gates and Pareto selection", "classification": "GENERIC_V13_LOGIC", "portability": "reuse after object/symmetry adapters"},
    {"dependency": "10 px / 10 percent / 5 degree active-residual satisfaction and strict completion", "classification": "SYMMETRY_ADAPTER", "portability": "BLOCKED: thresholds affect live selection/stopping and are not approved for Dataset A"},
    {"dependency": "raw-miss missing-residual names and hysteresis state", "classification": "SYMMETRY_ADAPTER", "portability": "rename/normalize orientation residual only after threshold methodology"},
    {"dependency": "cycle detection on action labels and action-family exclusion", "classification": "GENERIC_V13_LOGIC", "portability": "reuse action-label logic; candidate set supplied by geometry adapter"},
    {"dependency": "Dataset-B historical/actual corner and moment handoff support", "classification": "DATASET_ADAPTER", "portability": "must not transfer support evidence to Dataset A"},
    {"dependency": "output roots, sample labels, state artifacts, restoration and summary paths", "classification": "OUTPUT_IO_ADAPTER", "portability": "new non-overwriting Dataset-A Phase-1 root"},
    {"dependency": "settled actual-q capture and restoration", "classification": "GENERIC_V13_LOGIC", "portability": "reuse; mandatory for A6 endpoint provenance"},
    {"dependency": "A7/A8 replay manifest and fresh recapture", "classification": "OUTPUT_IO_ADAPTER", "portability": "build only after a valid A6-A endpoint exists"},
]


def portability_report() -> Dict[str, Any]:
    return {
        "report_version": "phase1-v13-portability-1.0.0",
        "dataset_a_wrapper_status": "BLOCKED_DATASET_A_V13_COMPLETION_CRITERION_NOT_APPROVED",
        "policy_fork_required": False,
        "controller_or_threshold_change_performed": False,
        "blocking_reason": (
            "The frozen Dataset-B 10px/10%/5deg values participate in active residual selection and strict stopping, not reporting alone. "
            "Applying them to Dataset A without methodology approval would change the scientific controller semantics."
        ),
        "dependencies": DEPENDENCIES,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "audit/v13_dataset_a_portability.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(); report = portability_report()
    if not args.validate_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["dataset_a_wrapper_status"], "dependencies": len(DEPENDENCIES)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
