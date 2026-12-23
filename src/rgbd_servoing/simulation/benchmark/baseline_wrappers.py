"""First-pass A1/A2 raw-start wrapper contracts and offline validation.

This module intentionally does not import Isaac-dependent runners during offline
validation. Live delegation remains explicitly gated until a one-sample command
has been reviewed; no controller law or frozen threshold is copied here.
"""

from __future__ import annotations

# Historical first-pass contracts, not the final runnable A1/A2 adapters. Some
# referenced controller sources are unavailable in this compact release. Retain
# for research context; use direct_corner.py/direct_moment.py as the final source
# entry points, subject to their documented simulator/data prerequisites.

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from .constants import OUTPUT_ROOT, REPO_ROOT
from .datasets import normalize_sample


COMPONENTS = {
    ("Dataset_A", "A1"): {
        "controller": "src/rgbd_servoing/simulation/cube/run_direct_initial_ibvs_any_sample_clean.py",
        "adapter_status": "EXISTING_RAW_START_RUNNER_REQUIRES_COMMON_GOAL_OUTPUT_ADAPTER",
    },
    ("Dataset_B", "A1"): {
        "controller": "src/rgbd_servoing/simulation/cube/adaptive_corner_goal.py",
        "adapter_status": "RAW_START_LIVE_ADAPTER_REQUIRED_GEOMETRIC_HANDOFF_MUST_BE_BYPASSED",
    },
    ("Dataset_A", "A2"): {
        "controller": "src/rgbd_servoing/simulation/cube/moment_convergence.py",
        "adapter_status": "RAW_START_LIVE_ADAPTER_REQUIRED",
    },
    ("Dataset_B", "A2"): {
        "controller": "src/rgbd_servoing/simulation/cuboid/moment_campaign.py",
        "adapter_status": "RAW_START_MODE_REQUIRED_EXISTING_RUNNER_REQUIRES_GEOMETRIC_HANDOFF",
    },
}


def build_validation_plan(dataset: str, architecture: str, sample_id: str) -> Dict[str, Any]:
    if (dataset, architecture) not in COMPONENTS:
        raise ValueError("first-pass wrappers cover only A1/A2 on Dataset_A/Dataset_B")
    sample = normalize_sample(dataset, sample_id)
    component = COMPONENTS[(dataset, architecture)]
    controller = REPO_ROOT / component["controller"]
    if not controller.is_file():
        raise FileNotFoundError(controller)
    return {
        "validation_only": True,
        "dataset": dataset,
        "architecture_id": architecture,
        "sample_id": sample_id,
        "initial_state_source": sample.metadata_path,
        "initial_robot_state_arm6": sample.initial_robot_state,
        "initial_observation_rgb": sample.current_rgb,
        "initial_observation_depth": sample.current_depth,
        "geometric_initialization_allowed": False,
        "controller_component": str(controller),
        "controller_sha256": hashlib.sha256(controller.read_bytes()).hexdigest(),
        "controller_law_changes": [],
        "threshold_changes": [],
        "adapter_status": component["adapter_status"],
        "common_output": str(OUTPUT_ROOT / dataset / architecture / sample_id / "result.json"),
        "live_execution_ready": False,
        "live_gate_reason": "architecture-specific raw-start adapter must be reviewed before one-sample execution",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("Dataset_A", "Dataset_B"), required=True)
    parser.add_argument("--architecture", choices=("A1", "A2"), required=True)
    parser.add_argument("--sample-id", default="sample_0001")
    parser.add_argument("--validate-only", action="store_true", required=True)
    args = parser.parse_args()
    print(json.dumps(build_validation_plan(args.dataset, args.architecture, args.sample_id), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
