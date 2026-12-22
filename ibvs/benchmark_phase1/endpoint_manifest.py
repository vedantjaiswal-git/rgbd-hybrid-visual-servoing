"""Build the immutable all-50 Dataset-B A6 endpoint replay manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .constants import OUTPUT_ROOT, REPO_ROOT

CANONICAL = REPO_ROOT / "ibvs/dataset_B_fixed_cuboid/outputs/v13_candidate_full50_canonical_results.csv"
DEFAULT_OUTPUT = OUTPUT_ROOT / "endpoint_manifests/dataset_B_v13_all50_endpoint_manifest.json"


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _actual_endpoint(row: Dict[str, str]) -> Dict[str, Any]:
    summary_path = REPO_ROOT / row["summary_path"]
    summary = _load(summary_path)
    label = row["final_state"]
    matches = [state for state in summary["states"] if state.get("state_label") == label]
    if len(matches) != 1:
        raise RuntimeError(f"{row['sample']} {label}: expected one actual state")
    actual = matches[0]["actual_state"]
    move = next((item for item in summary.get("executed_moves", []) if item.get("to_state") == label), None)
    settle = (move or {}).get("settle") or (summary.get("initial_settle") if label == "S0" else None)
    if not settle:
        raise RuntimeError(f"{row['sample']} {label}: no matching settle")
    arm = np.asarray(settle["actual_q"], dtype=float).reshape(6)
    full = np.asarray(settle["full_actual_q_after"], dtype=float).reshape(-1)
    if full.size != 14 or not np.array_equal(arm, full[:6]):
        raise RuntimeError(f"{row['sample']} {label}: arm/full q mismatch")
    artifacts = {
        "rgb": actual["rgb_path"], "depth": actual["depth_path"],
        "mask": actual["mask_path"], "debug": actual["debug_image_path"],
    }
    missing = [name for name, path in artifacts.items() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"{row['sample']} {label}: missing {missing}")
    handoff_events = [event for event in summary.get("handoff_recommendations", []) if event.get("state_label") == label]
    recommendations = []
    for event in handoff_events:
        recommendations.extend(event.get("recommended_controllers") or [])
    recommendations = sorted(set(recommendations))
    supported = row["outcome"] == "SUPPORTED_HANDOFF"
    if supported and not recommendations:
        raise RuntimeError(f"{row['sample']} supported handoff lacks controller recommendation")
    if not supported:
        recommendations = []
    # Phase-1 A7/A8 are controlled endpoint refinements for every A6 outcome.
    # Automatic supervisor recommendations remain source evidence, never launch
    # authority in this manifest.
    role = "post_strict_refinement_validation"
    admissions = {}
    for controller in ("corner", "moment"):
        admissions[controller] = {
            "controller": controller,
            "admission_kind": "researcher_planned_controlled_endpoint_refinement",
            "supervisor_handoff_supported": False,
            "technical_applicability": {
                "status": "validate_fresh_recapture_before_controller_commands",
                "saved_observation_support": {
                    "saved_mask_valid": bool((actual.get("safety_gates") or {}).get("mask_valid", True)),
                    "saved_corners_extractable": actual.get("interaction_matrix_rank") is not None,
                    "saved_corner_depths_valid": all(value is not None for value in actual.get("corner_depths_m", [])),
                    "saved_corner_interaction_rank": actual.get("interaction_matrix_rank"),
                    "saved_corner_interaction_condition": actual.get("interaction_matrix_condition"),
                    "saved_visibility_margin_px": actual.get("visibility_margin_px"),
                    "saved_masked_depth_median_m": (actual.get("depth_statistics") or {}).get("median_m"),
                },
                "controller_specific_note": "Saved evidence is admission diagnostics only; the unchanged controller recomputes safety after mandatory fresh recapture.",
            },
        }
    return {
        "sample_id": row["sample"], "state_label": label,
        "experiment_role": role,
        "source_final_classification": ("v13_supervisor_recommended_handoff" if supported else "v13_strict_raw_coarse_success"),
        "source_v13_root": row["root"], "source_summary": str(summary_path),
        "source_stop_reason": row["stop_reason"],
        "actual_state_source": {
            "summary": str(summary_path),
            "json_pointer": f"states[state_label={label}].actual_state",
            "settled_q_json_pointer": f"executed_moves[to_state={label}].settle",
        },
        "actual_arm_joints_rad": arm.tolist(),
        "actual_full_articulation_joints": full.tolist(),
        "settled_q_error_norm_rad": settle.get("q_error_norm"),
        "actual_state_verification": {
            "requested_state_exists_exactly_once": True,
            "replay_q_is_actual_recaptured_state": True,
            "replay_q_is_not_taken_from_candidate_sweep": True,
            "replay_q_from_matching_executed_move_settle": move is not None,
            "arm_q_exactly_equals_full_q_prefix": True,
            "rgb_depth_mask_paths_exist": True,
        },
        "source_artifacts": artifacts,
        "common_metrics": {
            "centroid_error_px": actual.get("generated_goal_centroid_error_px"),
            "contour_signed_area_error_percent": 100.0 * float(actual["signed_relative_area_error"]),
            "contour_area_to_goal_ratio": 1.0 + float(actual["signed_relative_area_error"]),
            "absolute_c2_error_deg": actual.get("absolute_c2_goal_relative_orientation_error_deg"),
            "ordered_corner_rmse_px": actual.get("ordered_corner_rmse_px"),
            "visibility_margin_px": actual.get("visibility_margin_px"),
            "corner_interaction_rank": actual.get("interaction_matrix_rank"),
            "corner_interaction_condition": actual.get("interaction_matrix_condition"),
            "depth_statistics": actual.get("depth_statistics"),
        },
        "strict_raw_coarse_completion": summary.get("strict_raw_completion"),
        "original_supervisor_recommendations": [],
        "automatic_supervisor_recommendations_separate": recommendations,
        "controller_admissions": admissions,
        "replay_adapter_payload": {
            "q_candidate_arm_rad": arm.tolist(),
            "replay_state_is_actual": True,
            "controller_launch_contract_ok": True,
            "handoff_ok_omitted_intentionally": True,
            "semantic_note": "legacy handoff_ok is added only inside the private replay adapter; it does not change experiment role",
        },
    }


def build_endpoint_manifest() -> Dict[str, Any]:
    rows = list(csv.DictReader(CANONICAL.open("r", encoding="utf-8")))
    states = [_actual_endpoint(row) for row in rows]
    return {
        "manifest_name": "v13_endpoint_ibvs_validation_manifest",
        "manifest_version": 2,
        "benchmark_role": "Phase1_A7_A8_controlled_endpoint_refinement",
        "offline_provenance_build": True,
        "immutable_after_creation": True,
        "state_count": len(states),
        "planned_controller_run_count": 2 * len(states),
        "a7_a8_use_identical_a6_endpoint_source": True,
        "fresh_recapture_required": True,
        "saved_images_or_features_may_be_injected": False,
        "predicted_candidate_q_allowed": False,
        "frozen_controller_behavior_modified": False,
        "states": states,
    }


def validate_endpoint_manifest(manifest: Dict[str, Any]) -> List[str]:
    errors = []
    states = manifest.get("states") or []
    if len(states) != 50:
        errors.append(f"expected 50 states, found {len(states)}")
    if len({state.get("sample_id") for state in states}) != 50:
        errors.append("sample IDs are not unique")
    for state in states:
        if state.get("actual_state_verification", {}).get("replay_q_is_actual_recaptured_state") is not True:
            errors.append(f"{state.get('sample_id')}: replay q not actual")
        if set((state.get("controller_admissions") or {})) != {"corner", "moment"}:
            errors.append(f"{state.get('sample_id')}: admissions incomplete")
    return errors


def write_immutable(path: Path, manifest: Dict[str, Any]) -> None:
    errors = validate_endpoint_manifest(manifest)
    if errors: raise ValueError("; ".join(errors))
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to replace different endpoint manifest: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(); manifest = build_endpoint_manifest()
    errors = validate_endpoint_manifest(manifest)
    if errors: raise SystemExit("\n".join(errors))
    if not args.validate_only: write_immutable(args.output, manifest)
    print(json.dumps({"valid": True, "states": len(manifest["states"]),
                      "planned_controller_runs": manifest["planned_controller_run_count"],
                      "output": str(args.output), "written": not args.validate_only}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
