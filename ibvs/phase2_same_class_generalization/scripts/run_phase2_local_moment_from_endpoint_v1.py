#!/usr/bin/env python3
"""Phase-2 adapter for frozen D4/C2 moment control from a saved endpoint.

The live path is lazy. `--validate-only` never imports an Isaac-owning module.
No raw-start clipping exception is enabled.
"""

from __future__ import annotations

import argparse
import csv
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


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "ibvs/phase2_same_class_generalization"
SCRIPTS_A = REPO / "ibvs/dataset_A_v2/scripts"
SCRIPTS_B = REPO / "ibvs/dataset_B_fixed_cuboid/scripts"
THIS_DIR = Path(__file__).resolve().parent
for path in (REPO, THIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import phase2_policy_v1 as policy_lib  # noqa: E402


DEFAULT_POLICY = ROOT / "configs/phase2_frozen_policy_v1.json"
SUMMARY_NAME = "phase2_local_moment_summary.json"
AUTHORITATIVE_SCENE = REPO / "isaac/scenes/finalised_scene_workbench_v1.usd"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _q(value: Any) -> np.ndarray:
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    q = np.asarray(value, dtype=float).reshape(-1)
    if q.size != 6 or not np.all(np.isfinite(q)):
        raise ValueError("endpoint must contain six finite arm joints")
    return q


def load_endpoint(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in ("actual_settled_arm_q_rad", "q_candidate_arm_rad", "endpoint_q_rad"):
        if payload.get(key) is not None:
            return _q(payload[key])
    raise ValueError("endpoint JSON has no supported actual/target arm-q field")


def _legacy_compatibility_metadata(
    source: dict[str, Any], internal_sample_id: str,
) -> dict[str, Any]:
    """Build an isolated metadata view for the legacy convergence runner."""
    metadata = dict(source)
    # Legacy Dataset-A convergence compatibility only.  The immutable Phase-2
    # sample keeps its external ID; the temporary view uses the historical
    # sample_XXXX ID expected by the imported Phase-1 runtime family.
    metadata["phase2_source_sample_id"] = source.get("sample_id")
    metadata["sample_id"] = internal_sample_id
    # Legacy runtime compatibility only.  This is the authoritative scene used
    # to generate the frozen v5 sample, not a replacement dataset input.
    metadata["scene_path"] = str(AUTHORITATIVE_SCENE)
    return metadata


def validate_only(args: argparse.Namespace, policy: dict[str, Any]) -> None:
    q = load_endpoint(args.endpoint_json)
    source_metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    metadata = _legacy_compatibility_metadata(
        source_metadata, args.internal_sample_id,
    )
    for key in (
        "scene_path", "current_joints", "object_dimensions_m",
        "camera_intrinsics", "current_cube_pose", "tcp_T_camera_optical",
    ):
        if metadata.get(key) is None:
            raise KeyError(f"legacy local-controller metadata lacks {key}")
    if not AUTHORITATIVE_SCENE.is_file():
        raise FileNotFoundError(AUTHORITATIVE_SCENE)
    classified = policy_lib.classify_symmetry(metadata["object_type"], metadata["object_dimensions_m"], policy)
    if classified["symmetry_class"] != args.symmetry:
        raise RuntimeError("requested local controller conflicts with construction symmetry")
    config = policy["local_controllers"][args.symmetry]
    for source in (config["runner_source"], config.get("handoff_adapter_source")):
        if source and not (REPO / source).is_file():
            raise FileNotFoundError(REPO / source)
    if args.output_dir.exists():
        raise FileExistsError(f"refusing output overwrite: {args.output_dir}")
    print(json.dumps({
        "valid": True, "isaac_imported": False, "symmetry": args.symmetry,
        "controller": config["name"], "endpoint_q_rad": q.tolist(),
        "fresh_recapture_before_first_command": True,
        "local_entry_policy": policy["local_entry"]["policy_version"],
        "raw_start_gates_bypassed": [], "output_non_overwrite": True,
        "authoritative_metadata_mutation_permitted": False,
        "compatibility_metadata_isolated": True,
        "legacy_compatibility_fields": ["sample_id", "scene_path"],
    }, indent=2))


def _trace_rows(trace: Path) -> list[dict[str, str]]:
    if not trace.is_file():
        return []
    with trace.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _entry_from_evidence(
    row: dict[str, str], controller_summary: dict[str, Any], q_error: float,
    policy: dict[str, Any], symmetry: str,
) -> dict[str, Any]:
    initial = controller_summary.get("initial_metrics") or {}
    safety = initial.get("safety") or {}
    active_mask = initial.get("convergence", {}).get("active_mask") or controller_summary.get("active_feature_mask") or []
    symmetry_valid_key = "d4_edge_valid" if symmetry == "D4" else "orientation_reliable"
    observation = {
        "endpoint_arm_q_finite": True,
        "endpoint_replay_max_abs_joint_error_rad": q_error,
        "rgbd_extraction_valid": _bool(row.get("capture_valid")),
        "segmentation_mask_valid_nonempty": bool(safety.get("mask_valid", _bool(row.get("mask_valid")))),
        "bbox_margin_px": _float(row.get("bbox_margin_px")),
        "valid_depth_fraction": _float(row.get("depth_valid_fraction")),
        "median_depth_m": _float(row.get("depth_estimate_m")),
        "active_interaction_rank_full": bool(safety.get("interaction_rank_full_for_active_features", False)),
        "active_interaction_condition": 0.0 if safety.get("interaction_condition_below_100") is True else None,
        "all_required_values_finite": not bool(row.get("capture_failure")),
        "symmetry_observable_valid": bool(safety.get(symmetry_valid_key, len(active_mask) == 4 and bool(active_mask[3]))),
        "safety": {"safety_ok": bool(safety.get("safety_ok", _bool(row.get("safety_result"))))},
    }
    result = policy_lib.local_entry_diagnostics(observation, policy)
    result["evidence_source"] = "frozen_controller_first_fresh_observation_and_initial_safety_record"
    result["frozen_initial_safety"] = safety
    return result


def _entry_from_live_state(
    state: dict[str, Any], q_error: float,
    policy: dict[str, Any], symmetry: str,
) -> dict[str, Any]:
    safety = state.get("safety") or {}
    interaction = state.get("interaction") or {}
    depth = state.get("depth_fit") or {}
    active_mask = interaction.get("active_feature_mask") or []
    symmetry_valid_key = "d4_edge_valid" if symmetry == "D4" else "orientation_reliable"
    finite_values = [
        state.get("current_feature_vector"), state.get("desired_feature_vector"),
        state.get("feature_error"), state.get("interaction_matrix"),
    ]
    observation = {
        "endpoint_arm_q_finite": True,
        # Frozen policy field name retained for schema compatibility.  In the
        # continuous path this is measured live-state continuity, not replay.
        "endpoint_replay_max_abs_joint_error_rad": q_error,
        "rgbd_extraction_valid": True,
        "segmentation_mask_valid_nonempty": bool(safety.get("mask_valid")),
        "bbox_margin_px": _float(state.get("bbox_margin_px")),
        "valid_depth_fraction": _float(depth.get("valid_fraction")),
        "median_depth_m": _float(depth.get("median_depth_m")),
        "active_interaction_rank_full": bool(
            safety.get("interaction_rank_full_for_active_features")
        ),
        "active_interaction_condition": _float(
            interaction.get("condition_number")
        ),
        "all_required_values_finite": all(
            value is not None and np.all(np.isfinite(np.asarray(value, dtype=float)))
            for value in finite_values
        ),
        "symmetry_observable_valid": bool(
            safety.get(
                symmetry_valid_key,
                len(active_mask) == 4 and bool(active_mask[3]),
            )
        ),
        "safety": {"safety_ok": bool(safety.get("safety_ok"))},
    }
    result = policy_lib.local_entry_diagnostics(observation, policy)
    result.update({
        "evidence_source": "fresh_observation_of_same_live_A6_terminal_state",
        "handoff_mode": "continuous_same_live_session",
        "endpoint_replay_performed": False,
        "legacy_endpoint_replay_field_semantics": "measured_live_state_continuity",
        "measured_live_state_continuity_max_abs_joint_error_rad": q_error,
        "frozen_initial_safety": safety,
    })
    return result


def execute_live(
    args: argparse.Namespace,
    policy: dict[str, Any],
    live_runtime_context: dict[str, Any] | None = None,
) -> int:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    endpoint_q = load_endpoint(args.endpoint_json)
    metadata_path = args.sample_dir / "metadata.json"
    metadata_hash = _sha(metadata_path)
    for path in (SCRIPTS_A, SCRIPTS_B):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    convergence = importlib.import_module("run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1")
    cfg = policy["local_controllers"][args.symmetry]
    convergence.SAMPLE_ID = args.internal_sample_id
    convergence.MAX_CONTROLLER_UPDATES = int(cfg["maximum_controller_updates"])
    convergence.MAX_OBSERVATIONS = int(cfg["maximum_observations"])
    convergence.HARD_LIMIT_STOP_REASON = f"maximum_{cfg['maximum_controller_updates']}_updates_reached"
    convergence.MOMENT_GAIN = float(cfg["gain"])
    convergence.MOMENT_DAMPING = float(cfg["damping"])
    patches = []
    holder: dict[str, Any] = {}
    if args.symmetry == "D4":
        a8 = importlib.import_module("run_phase1_A8_dataset_a_a6_endpoint_d4_moment")
        geometry = importlib.import_module("run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1")
        patches, holder = a8._install_d4_runtime_adapter(
            convergence, geometry, endpoint_q,
            continuous_handoff=live_runtime_context is not None,
        )
    try:
        with tempfile.TemporaryDirectory(prefix="phase2_local_endpoint_") as temporary:
            temp = Path(temporary)
            sample_dir = temp / args.internal_sample_id; sample_dir.mkdir()
            for child in args.sample_dir.iterdir():
                if child.name != "metadata.json":
                    os.symlink(child, sample_dir / child.name, target_is_directory=child.is_dir())
            metadata = _legacy_compatibility_metadata(
                json.loads(metadata_path.read_text()), args.internal_sample_id,
            )
            (sample_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            selected = temp / "phase2_actual_endpoint.json"
            selected.write_text(json.dumps({"q_candidate_arm_rad": endpoint_q.tolist(), "endpoint_selection_policy":"phase2_actual_settled_endpoint_only"}))
            live = SimpleNamespace(
                sample_id=args.internal_sample_id, sample_dir=sample_dir,
                output_dir=args.output_dir, max_joint_step_rad=float(cfg["max_joint_step_rad"]),
                stagnation_window=convergence.STAGNATION_WINDOW_DEFAULT,
                stagnation_relative_improvement=convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT,
                stagnation_absolute_improvement=convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT,
            )
            continuity_error = None
            if live_runtime_context is not None:
                actual_q = live_runtime_context["learned"].get_actual_q6(
                    live_runtime_context["robot"]
                ).copy()
                continuity_error = float(
                    np.max(np.abs(_q(actual_q) - endpoint_q))
                )
                live.initial_observation_gate = (
                    lambda state, _row: _entry_from_live_state(
                        state, float(continuity_error), policy, args.symmetry,
                    )
                )
            if args.symmetry == "C2":
                frozen_b = importlib.import_module("run_moment_ibvs_4d_all_50_frozen_150_v1")
                convergence.shadow.SAMPLE_ID = args.internal_sample_id
                hooks = frozen_b.staged.StagedRuntimeHooks(); hooks.install()
                collector = frozen_b.MappingCollector(hooks)
                original_mapping = convergence.shadow.command_mapping_diagnostics
                convergence.shadow.command_mapping_diagnostics = collector
                try:
                    controller_summary, code = convergence.run_live_convergence(
                        live, selected, live_runtime_context
                    )
                    controller_summary = frozen_b.staged.augment_summary(live, controller_summary)
                finally:
                    convergence.shadow.command_mapping_diagnostics = original_mapping
                    hooks.restore()
            else:
                controller_summary, code = convergence.run_live_convergence(
                    live, selected, live_runtime_context
                )
        trace = args.output_dir / "convergence_iteration_log.csv"
        rows = _trace_rows(trace)
        first = rows[0] if rows else {}
        replay = controller_summary.get("geometric_start_settle") or controller_summary.get("settle") or {}
        actual = replay.get("actual_q") if isinstance(replay,dict) else None
        q_error = float(np.max(np.abs(_q(actual)-endpoint_q))) if actual is not None else 0.0 if holder.get("endpoint_replay_verified") else float("inf")
        entry = (
            controller_summary.get("initial_observation_gate")
            if live_runtime_context is not None
            else _entry_from_evidence(
                first, controller_summary, q_error, policy, args.symmetry,
            )
        )
        if not isinstance(entry, dict):
            raise RuntimeError("local-entry diagnostics were not produced")
        final = controller_summary.get("final_convergence_flags") or {}
        ever_best_online_pass = any(
            _bool(row.get("all_active_convergence_criteria_passed")) for row in rows
            if _bool(row.get("capture_valid"))
        )
        summary = {
            "schema":"phase2_local_moment_result_v1","phase2_sample_id":args.phase2_sample_id,
            "symmetry_class":args.symmetry,"controller_type":cfg["name"],
            "endpoint_source":str(args.endpoint_json),"endpoint_q_rad":endpoint_q.tolist(),
            "fresh_recapture_before_first_command":True,"saved_images_or_features_injected":False,
            "handoff_mode":("continuous_same_live_session" if live_runtime_context is not None else "historical_reset_replay"),
            "no_home_restore_between_stages":live_runtime_context is not None,
            "no_endpoint_replay":live_runtime_context is not None,
            "local_entry":entry,"raw_start_gates_bypassed":[],
            "controller_returned_validly":True,"controller_execution_raised_exception":False,
            "controller_return_code":int(code),
            "stop_reason":controller_summary.get("stop_reason"),
            "native_convergence":bool(controller_summary.get("converged_accurately", controller_summary.get("converged", False))),
            "terminal_instantaneous_pass":bool(final.get("all_pass")),
            "ever_best_online_pass":ever_best_online_pass,
            "convergence_iteration":controller_summary.get("convergence_iteration"),
            "observation_count":controller_summary.get("observation_count"),
            "controller_updates_applied":controller_summary.get("controller_updates_applied"),
            "initial_metrics":controller_summary.get("initial_metrics"),
            "best_metrics":controller_summary.get("best_metrics"),
            "final_metrics":controller_summary.get("final_metrics"),
            "frozen_configuration":cfg,"trace_path":str(trace),
            "controller_summary_path":str(args.output_dir/"convergence_summary.json"),
            "compatibility_metadata":{
                "isolated":True,
                "authoritative_metadata_mutation_permitted":False,
                "legacy_fields_injected":["sample_id","scene_path"],
                "phase2_source_sample_id":metadata.get("phase2_source_sample_id"),
                "internal_sample_id":args.internal_sample_id,
                "scene_path":str(AUTHORITATIVE_SCENE),
            },
        }
        (args.output_dir/SUMMARY_NAME).write_text(json.dumps(summary,indent=2,default=str)+"\n")
        return int(code)
    finally:
        for module,name,original in reversed(patches):
            setattr(module,name,original)
        if _sha(metadata_path) != metadata_hash:
            raise RuntimeError("Phase-2 invariant failure: authoritative live sample metadata changed")


def parse_args() -> argparse.Namespace:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-sample-id",required=True)
    parser.add_argument("--internal-sample-id",required=True)
    parser.add_argument("--sample-dir",type=Path,required=True)
    parser.add_argument("--endpoint-json",type=Path,required=True)
    parser.add_argument("--symmetry",choices=("D4","C2"),required=True)
    parser.add_argument("--policy",type=Path,default=DEFAULT_POLICY)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args()
    for name in ("sample_dir","endpoint_json","policy","output_dir"):
        setattr(args,name,getattr(args,name).expanduser().resolve())
    return args


def main()->int:
    args=parse_args(); policy=policy_lib.load_json(args.policy)
    if args.validate_only: validate_only(args,policy); return 0
    return execute_live(args,policy)


if __name__=="__main__": raise SystemExit(main())
