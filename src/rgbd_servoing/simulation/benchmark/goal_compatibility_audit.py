"""Reclassify Dataset-A evidence under the analytical cube-goal benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from .constants import OUTPUT_ROOT, REPO_ROOT


def audit_dataset_a_cells() -> List[Dict[str, Any]]:
    return [
        {"architecture_id": "A1", "classification": "HISTORICAL_GOAL_INCOMPATIBLE", "benchmark_status": "FRESH_RERUN_REQUIRED", "historical_evidence": "20 direct corner runs load goal_extractor_outputs/top_surface_mask.png from each Dataset-A sample", "reason": "recorded goal mask is the controller target"},
        {"architecture_id": "A2", "classification": "MISSING_WRAPPER", "benchmark_status": "BLOCKED_D4_MOMENT_SYMMETRY_ADAPTER_REQUIRED", "historical_evidence": None, "reason": "no population raw-start moment result; existing orchestration hard-codes C2"},
        {"architecture_id": "A3", "classification": "HISTORICAL_GOAL_INCOMPATIBLE", "benchmark_status": "FRESH_RERUN_REQUIRED", "historical_evidence": "50 retained outputs predate analytical generated-goal candidate fields", "reason": "old calibrated one-shot target/selection used recorded-goal-derived geometry and legacy recorded-goal scoring"},
        {"architecture_id": "A4", "classification": "HISTORICAL_GOAL_INCOMPATIBLE", "benchmark_status": "FRESH_RERUN_REQUIRED", "historical_evidence": "50 runs use exact analytical square corner goal for local IBVS", "reason": "their one-shot handoff is inherited from incompatible historical A3, so the full architecture is not cleanly reusable"},
        {"architecture_id": "A5", "classification": "MISSING_WRAPPER", "benchmark_status": "BLOCKED_D4_MOMENT_SYMMETRY_ADAPTER_REQUIRED", "historical_evidence": "developmental sample only", "reason": "no population evidence and C2 is hard-coded in moment orchestration"},
        {"architecture_id": "A6", "classification": "BLOCKED", "benchmark_status": "BLOCKED_DATASET_A_V13_COMPLETION_CRITERION_NOT_APPROVED", "historical_evidence": None, "reason": "Dataset-B thresholds affect v13 selection/stopping and cannot be imposed on Dataset A without methodology approval"},
        {"architecture_id": "A7", "classification": "BLOCKED", "benchmark_status": "BLOCKED_ON_NEW_DATASET_A_A6_ACTUAL_ENDPOINT", "historical_evidence": None, "reason": "requires exact actual A6-A endpoint"},
        {"architecture_id": "A8", "classification": "BLOCKED", "benchmark_status": "BLOCKED_ON_A6_AND_D4_MOMENT_ADAPTER", "historical_evidence": None, "reason": "requires exact actual A6-A endpoint and D4 moment orchestration"},
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "audit/dataset_a_goal_compatibility.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(); rows = audit_dataset_a_cells()
    if not args.validate_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
