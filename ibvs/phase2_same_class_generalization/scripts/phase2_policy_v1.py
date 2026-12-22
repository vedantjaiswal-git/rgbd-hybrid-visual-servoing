#!/usr/bin/env python3
"""Pure, Isaac-free Phase-2 policy and schema helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "ibvs/phase2_same_class_generalization"
DEFAULT_POLICY = ROOT / "configs/phase2_frozen_policy_v1.json"
DEFAULT_SCHEMA = ROOT / "configs/phase2_result_schema_v1.json"
DEFAULT_TAXONOMY = ROOT / "configs/phase2_failure_taxonomy_v1.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_dimensions(values: Any) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("dimensions_m must contain exactly three values")
    dimensions = tuple(float(value) for value in values)
    if not all(math.isfinite(value) and value > 0.0 for value in dimensions):
        raise ValueError("dimensions_m must be finite and strictly positive")
    return dimensions


def classify_symmetry(
    object_family: str,
    dimensions_m: Any,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Classify from construction metadata only; outcomes are never consulted."""
    length, width, height = finite_dimensions(dimensions_m)
    tolerance = float(
        policy["symmetry_selection"]["dimension_equality_tolerance_m"]
    )
    if object_family == "cube":
        if max(length, width, height) - min(length, width, height) > tolerance:
            raise ValueError("cube family dimensions are not equal within tolerance")
        return {
            "symmetry_class": "D4",
            "orientation_period_deg": 90.0,
            "reason": "object_family=cube and all three metadata dimensions are equal within 1e-4 m",
            "top_aspect_ratio": length / width,
        }
    if object_family == "cuboid":
        if not (length >= width >= height and length - width > tolerance):
            raise ValueError("cuboid must satisfy length>=width>=height and length-width>1e-4 m")
        return {
            "symmetry_class": "C2",
            "orientation_period_deg": 180.0,
            "reason": "object_family=cuboid and unequal top dimensions by more than 1e-4 m; near-square cuboids remain C2",
            "top_aspect_ratio": length / width,
        }
    raise ValueError(f"unsupported object_family={object_family!r}")


def strict_a6_success(metrics: dict[str, Any], policy: dict[str, Any]) -> bool:
    thresholds = policy["a6"]["strict_success"]
    try:
        values = (
            float(metrics["centroid_error_px"]),
            abs(float(metrics["relative_area_error"])),
            abs(float(metrics["symmetry_orientation_error_deg"])),
        )
    except (KeyError, TypeError, ValueError):
        return False
    return bool(
        all(math.isfinite(value) for value in values)
        and values[0] <= thresholds["centroid_error_px_at_most"]
        and values[1] <= thresholds["absolute_relative_area_error_at_most"]
        and values[2] <= thresholds["symmetry_orientation_error_deg_at_most"]
    )


def local_entry_diagnostics(observation: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    required = policy["local_entry"]["required"]
    safety = observation.get("safety") or {}
    checks = {
        "endpoint_arm_q_finite": bool(observation.get("endpoint_arm_q_finite")),
        "endpoint_replay_q": _le(observation.get("endpoint_replay_max_abs_joint_error_rad"), required["endpoint_replay_max_abs_joint_error_rad_at_most"]),
        "rgbd_extraction_valid": bool(observation.get("rgbd_extraction_valid")),
        "segmentation_mask_valid_nonempty": bool(observation.get("segmentation_mask_valid_nonempty")),
        "full_object_visibility_margin": _ge(observation.get("bbox_margin_px"), required["full_object_visibility_margin_px_at_least"]),
        "valid_depth_fraction": _ge(observation.get("valid_depth_fraction"), required["valid_depth_fraction_at_least"]),
        "median_depth": _gt(observation.get("median_depth_m"), required["median_depth_m_strictly_greater_than"]),
        "active_interaction_rank_full": bool(observation.get("active_interaction_rank_full")),
        "active_interaction_condition": _lt(observation.get("active_interaction_condition"), required["active_interaction_condition_strictly_below"]),
        "all_required_values_finite": bool(observation.get("all_required_values_finite")),
        "symmetry_observable_valid": bool(observation.get("symmetry_observable_valid")),
        "frozen_safety_ok": bool(safety.get("safety_ok", True)),
    }
    return {
        "policy_version": policy["local_entry"]["policy_version"],
        "admitted": all(checks.values()),
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
    }


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _le(value: Any, threshold: float) -> bool:
    number = _number(value)
    return number is not None and number <= float(threshold)


def _lt(value: Any, threshold: float) -> bool:
    number = _number(value)
    return number is not None and number < float(threshold)


def _ge(value: Any, threshold: float) -> bool:
    number = _number(value)
    return number is not None and number >= float(threshold)


def _gt(value: Any, threshold: float) -> bool:
    number = _number(value)
    return number is not None and number > float(threshold)


def route_after_a6(a6: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    """Return the only permitted next branch from A6 evidence."""
    if bool(a6.get("strict_success")):
        return {"branch": "pipeline_success_after_A6", "reason": "a6_strict_success"}
    actions = int(a6.get("coarse_actions_executed", 0))
    stop = str(a6.get("stop_reason") or "")
    if actions == 0 and stop in policy["a6"]["a3_recovery_eligible_stop_reasons"]:
        return {
            "branch": "restore_S0_then_single_A3_recovery",
            "reason": "predeclared_zero_action_A6_initialization_failure",
        }
    if actions > 0 or stop == "controller_handoff_recommended_by_supervisor":
        return {
            "branch": "evaluate_actual_A6_terminal_for_local_entry",
            "reason": "actual_non_strict_A6_endpoint_available",
        }
    return {"branch": "pipeline_failure", "reason": "A6_stop_not_recoverable_under_frozen_policy"}


def new_result_skeleton(sample: dict[str, Any], policy: dict[str, Any]) -> dict[str, Any]:
    symmetry = classify_symmetry(sample["object_family"], sample["dimensions_m"], policy)
    return {
        "schema_version": policy["result_schema_version"],
        "policy_version": policy["policy_version"],
        "sample_id": sample["phase2_sample_id"],
        "object_family": sample["object_family"],
        "dimensions_m": sample["dimensions_m"],
        "top_aspect_ratio": symmetry["top_aspect_ratio"],
        "symmetry_class": symmetry["symmetry_class"],
        "symmetry_selection_rule_version": policy["symmetry_selection"]["rule_version"],
        "symmetry_selection_reason": symmetry["reason"],
        "workspace_stratum": sample["intended_workspace_stratum"],
        "orientation_stratum": sample["intended_pose_orientation_stratum"],
        "planned_pose": {
            "x_m": sample["proposed_pose_x_m"], "y_m": sample["proposed_pose_y_m"],
            "z_m": sample["proposed_pose_z_m"], "yaw_deg": sample["proposed_pose_yaw_deg"],
        },
        "actual_instantiated_pose": None,
        "live_pre_control_validation": {"status": "not_run"},
        "pipeline": {
            "a6_attempted": False, "a6_initialized": None, "a6_stop_reason": None,
            "a6_strict_success": None, "a6_steps": None, "a6_observations": None,
            "a3_recovery_attempted": False, "a3_recovery_reason": None,
            "a3_success": None, "local_controller_attempted": False,
            "local_controller_type": "none", "local_entry_admitted": None,
            "local_entry_rejection_reason": None, "local_stop_reason": None,
            "local_native_convergence": None, "local_terminal_instantaneous_pass": None,
            "local_ever_best_online_pass": None, "full_pipeline_success": None,
            "operational_visual_result": "not_adjudicated"
        },
        "errors": {
            "initial": None, "post_A6": None, "post_A3": None,
            "final_local": None, "best_online": None, "pose_space": None,
        },
        "safety_failure": {
            "primary_taxonomy_code": None, "perception_domain_exit": False,
            "fov_exit": False, "joint_clipping": False, "no_safe_recovery": False,
            "invalid_extraction": False, "max_horizon": False,
            "numerical_failure": False, "scene_instantiation_failure": False,
            "controller_exception": False,
        },
        "provenance": {
            "planning_manifest_version": sample["manifest_version"],
            "policy_path": str(DEFAULT_POLICY.relative_to(REPO)),
            "policy_sha256": sha256_path(DEFAULT_POLICY),
            "phase1_reference_commit": policy["phase1_reference_commit"],
            "phase1_master_freeze": policy["phase1_master_freeze"],
            "controller_source_hashes_sha256": policy["source_hashes_sha256"],
        },
        "completion_status": "infrastructure_failure"
    }


def validate_result_shape(result: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    errors = []
    for key in schema["required"]:
        if key not in result:
            errors.append(f"missing required result field: {key}")
    if result.get("schema_version") != "phase2_result_schema_v1":
        errors.append("schema_version mismatch")
    if result.get("policy_version") != "phase2_frozen_deployment_policy_v1":
        errors.append("policy_version mismatch")
    if result.get("symmetry_class") not in {"D4", "C2"}:
        errors.append("invalid symmetry_class")
    return errors


def self_test() -> None:
    policy = load_json(DEFAULT_POLICY)
    schema = load_json(DEFAULT_SCHEMA)
    taxonomy = load_json(DEFAULT_TAXONOMY)
    cube = classify_symmetry("cube", [0.0875, 0.0875, 0.0875], policy)
    near = classify_symmetry("cuboid", [0.08, 0.07, 0.04], policy)
    assert cube["symmetry_class"] == "D4" and near["symmetry_class"] == "C2"
    assert route_after_a6({"strict_success": True}, policy)["branch"] == "pipeline_success_after_A6"
    assert route_after_a6({"strict_success": False, "coarse_actions_executed": 0, "stop_reason": "no_safe_bounded_candidate_satisfied_coarse_progress_rule"}, policy)["branch"] == "restore_S0_then_single_A3_recovery"
    assert route_after_a6({"strict_success": False, "coarse_actions_executed": 2, "stop_reason": "max_coarse_steps_reached"}, policy)["branch"] == "evaluate_actual_A6_terminal_for_local_entry"
    observation = {
        "endpoint_arm_q_finite": True, "endpoint_replay_max_abs_joint_error_rad": 0.0,
        "rgbd_extraction_valid": True, "segmentation_mask_valid_nonempty": True,
        "bbox_margin_px": 10.0, "valid_depth_fraction": 1.0, "median_depth_m": 0.5,
        "active_interaction_rank_full": True, "active_interaction_condition": 10.0,
        "all_required_values_finite": True, "symmetry_observable_valid": True,
        "safety": {"safety_ok": True},
    }
    assert local_entry_diagnostics(observation, policy)["admitted"]
    codes = [row["code"] for row in taxonomy["categories"]]
    assert len(codes) == len(set(codes)) and len(codes) == 23
    sample = {
        "phase2_sample_id": "phase2_sample_0001", "object_family": "cube",
        "dimensions_m": [0.075, 0.075, 0.075], "manifest_version": "phase2_same_class_generalization_100_v2",
        "intended_workspace_stratum": "row_top", "intended_pose_orientation_stratum": "near_axis_0_to_15",
        "proposed_pose_x_m": 0.7, "proposed_pose_y_m": 0.0, "proposed_pose_z_m": 0.7575,
        "proposed_pose_yaw_deg": 0.0,
    }
    result = new_result_skeleton(sample, policy)
    assert not validate_result_shape(result, schema)
    print("phase2_policy_v1 self-test: PASS")
    print("isaac_imported=false")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("only --self-test is supported")
    self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
