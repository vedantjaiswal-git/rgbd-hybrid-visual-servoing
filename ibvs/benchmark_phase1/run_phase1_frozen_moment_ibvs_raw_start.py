#!/usr/bin/env python3
"""Phase-1 A2: frozen Dataset-B reduced-moment IBVS directly from metadata S0.

The validation mode is offline.  The live path delegates to the frozen
``run_live_convergence`` stack and supplies S0 through a temporary compatibility
adapter, explicitly labelled as raw-start rather than a geometric candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ibvs.benchmark_phase1.constants import OUTPUT_ROOT
from ibvs.benchmark_phase1.datasets import normalize_sample

SCRIPTS = REPO / "ibvs/dataset_A_v2/scripts"
CORE = SCRIPTS / "utils/moment_ibvs_controller.py"
OBSERVATION = SCRIPTS / "run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1.py"
CONVERGENCE = SCRIPTS / "run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1.py"
FROZEN_RUNNER = REPO / "ibvs/dataset_B_fixed_cuboid/scripts/run_moment_ibvs_4d_all_50_frozen_150_v1.py"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_config() -> dict[str, Any]:
    return {
        "feature_order": ["xg", "yg", "rho", "theta"], "gain": 0.06,
        "damping": 0.01, "max_joint_step_rad": 0.008,
        "maximum_controller_updates": 300, "maximum_observations": 301,
        "convergence": {"centroid_abs_normalized": 0.005, "rho_abs": 0.025,
                        "yaw_abs_deg": 1.0, "weighted_error_norm": 0.03,
                        "consecutive_observations": 5},
        "safety": {"minimum_valid_depth_fraction": 0.9,
                   "minimum_depth_m": 0.05, "interaction_rank": "full",
                   "interaction_condition_max": 100.0,
                   "robot_jacobian_condition_max": 200.0},
        "frozen_runner_reference": str(FROZEN_RUNNER),
    }


def plan(args: argparse.Namespace) -> dict[str, Any]:
    sample = normalize_sample(args.dataset, args.sample_id)
    q = np.asarray(sample.initial_robot_state, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("metadata S0 must be six finite arm joints")
    output = OUTPUT_ROOT / args.dataset / "A2" / sample.sample_id / args.run_label
    return {
        "architecture": "A2_direct_raw_start_frozen_reduced_moment_ibvs",
        "dataset": args.dataset, "sample_id": sample.sample_id,
        "actual_initial_q": q.tolist(), "initial_state_source": sample.metadata_path,
        "goal_source": sample.benchmark_goal_source, "symmetry_class": sample.symmetry_class,
        "geometric_initialization_executed": False,
        "selected_geometric_candidate_created": False,
        "compatibility_adapter": "temporary_raw_start_S0_adapter_not_a_selected_geometric_candidate",
        "controller": {
            "command_source_path": str(CORE), "command_symbol": "compute_moment_ibvs_command", "command_sha256": sha256(CORE),
            "observation_source_path": str(OBSERVATION), "observation_symbol": "compute_observation_state", "observation_sha256": sha256(OBSERVATION),
            "convergence_source_path": str(CONVERGENCE), "convergence_symbol": "run_live_convergence", "convergence_sha256": sha256(CONVERGENCE),
            "frozen_dataset_b_configuration": frozen_config(),
        },
        "raw_start_gates_bypassed": ["excessive_joint_clipping_local_domain_stop"],
        "gate_bypass_scope": (
            "A2 raw-start only: finite clipping ratios below the historical "
            "handoff-domain threshold do not terminate the run; the frozen "
            "0.008 rad joint-step limiter remains fully active"
        ),
        "safety_and_validity_gates_retained": ["mask/segmentation and valid-depth checks", "interaction/Jacobian rank and condition checks", "negative predicted-energy and clipping checks", "joint-step limiting, stagnation/divergence checks, convergence persistence, best and original restoration"],
        "output_dir": str(output), "output_non_overwrite": not output.exists(),
        "provenance": "metadata_S0_plus_runtime_geometry_goal_only",
    }


def _install_d4_task_adapter(convergence: Any) -> list[tuple[Any, str, Any]]:
    """Parameterize only the orientation symmetry; the control law is untouched."""
    patched: list[tuple[Any, str, Any]] = []
    for module, name in ((convergence.one_step, "build_analytical_moment_interaction_matrix"),
                         (convergence.one_step, "moment_feature_error"),
                         (convergence, "compute_moment_ibvs_command")):
        original = getattr(module, name)
        def d4(*args: Any, __original: Any = original, **kwargs: Any) -> Any:
            kwargs["symmetry"] = "d4"
            return __original(*args, **kwargs)
        setattr(module, name, d4); patched.append((module, name, original))
    return patched


def _install_raw_start_clipping_adapter(convergence: Any) -> tuple[Any, Any]:
    """Bypass only the local-domain clipping stop for A2 raw-start evaluation.

    The actual frozen max-joint-step limiter remains unchanged. All other
    classify_stop outcomes are preserved exactly.
    """
    module = convergence.five_step
    original = module.classify_stop

    def raw_start_classify_stop(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        if result == "excessive_joint_clipping":
            clipping_ratio = kwargs.get("clipping_ratio")
            # A non-finite ratio remains a genuine numerical failure.
            try:
                finite = np.isfinite(float(clipping_ratio))
            except (TypeError, ValueError):
                finite = False
            if finite:
                return None
        return result

    module.classify_stop = raw_start_classify_stop
    return module, original


def run_live(args: argparse.Namespace, record: dict[str, Any]) -> int:
    if not record["output_non_overwrite"]:
        raise FileExistsError(f"Refusing to overwrite output: {record['output_dir']}")
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    convergence = importlib.import_module("run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1")
    cfg = frozen_config(); source_sample_dir = Path(record["initial_state_source"]).parent; output = Path(record["output_dir"])
    convergence.SAMPLE_ID = args.sample_id; convergence.MAX_CONTROLLER_UPDATES = cfg["maximum_controller_updates"]; convergence.MAX_OBSERVATIONS = cfg["maximum_observations"]
    convergence.HARD_LIMIT_STOP_REASON = "maximum_300_updates_reached"; convergence.MOMENT_GAIN = cfg["gain"]; convergence.MOMENT_DAMPING = cfg["damping"]
    raw_adapter = {"adapter_type": "phase1_raw_start_S0", "geometric_initialization_executed": False, "q_candidate_arm_rad": record["actual_initial_q"]}
    patched = _install_d4_task_adapter(convergence) if args.dataset == "Dataset_A" else []
    clipping_module, original_classify_stop = _install_raw_start_clipping_adapter(convergence)
    try:
        # Dataset A stores cube dimensions in the paired benchmark adapter, not
        # its historical metadata.  The temporary view preserves S0 and every
        # other metadata field while supplying only runtime geometry required by
        # the frozen Dataset-B stack; no repository metadata is edited.
        with tempfile.TemporaryDirectory(prefix="phase1_raw_start_") as temp_root:
            sample_dir = source_sample_dir
            if args.dataset == "Dataset_A":
                sample_dir = Path(temp_root) / args.sample_id
                sample_dir.mkdir()
                for child in source_sample_dir.iterdir():
                    if child.name != "metadata.json":
                        os.symlink(child, sample_dir / child.name, target_is_directory=child.is_dir())
                metadata = json.loads((source_sample_dir / "metadata.json").read_text())
                metadata["object_dimensions_m"] = normalize_sample(
                    args.dataset, args.sample_id
                ).object_dimensions_m
                metadata["camera_intrinsics"] = {
                    "fx": 606.32611084,
                    "fy": 606.06768799,
                    "cx": 636.87774658,
                    "cy": 366.11541748,
                    "width": 1280,
                    "height": 720,
                }
                (sample_dir / "metadata.json").write_text(json.dumps(metadata))
                record["dataset_a_runtime_metadata_overlay"] = (
                    "temporary object-dimensions + frozen camera-intrinsics overlay; "
                    "repository metadata unchanged"
                )
            with tempfile.NamedTemporaryFile("w", suffix="_raw_start_adapter.json", encoding="utf-8") as stream:
                json.dump(raw_adapter, stream); stream.flush()
                live_args = SimpleNamespace(sample_id=args.sample_id, sample_dir=sample_dir, output_dir=output,
                    max_joint_step_rad=cfg["max_joint_step_rad"], stagnation_window=convergence.STAGNATION_WINDOW_DEFAULT,
                    stagnation_relative_improvement=convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT,
                    stagnation_absolute_improvement=convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT)
                summary, code = convergence.run_live_convergence(live_args, Path(stream.name))
        record.update({
            "run_live_convergence_return_code": code,
            "summary_json": str(output / "convergence_summary.json"),
            "raw_start_gates_bypassed": ["excessive_joint_clipping_local_domain_stop"],
            "raw_start_max_controller_updates": cfg["maximum_controller_updates"],
            "raw_start_reporting_checkpoints": [150, 225, 300],
        })
        (output / "phase1_raw_start_provenance.json").write_text(json.dumps(record, indent=2))
        return int(code)
    finally:
        clipping_module.classify_stop = original_classify_stop
        for module, name, original in reversed(patched): setattr(module, name, original)
        geometry = sys.modules.get("run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1")
        if geometry is not None: geometry.base.simulation_app.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("Dataset_A", "Dataset_B"), required=True)
    p.add_argument("--sample-id", required=True); p.add_argument("--run-label", default="frozen_raw_start_v1")
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args(); record = plan(args)
    if args.validate_only: print(json.dumps(record, indent=2)); return 0
    return run_live(args, record)


if __name__ == "__main__":
    raise SystemExit(main())
