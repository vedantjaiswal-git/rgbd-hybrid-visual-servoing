"""Canonical Phase-1 result record and lightweight runtime validation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

SCHEMA_VERSION = "phase1-result-1.0.0"

# This tuple is the canonical CSV order. Architecture-specific fields stay null.
RESULT_COLUMNS = (
    "schema_version", "benchmark_id", "dataset", "sample_id", "architecture_id",
    "evidence_mode", "termination_class", "controller_native_success",
    "controller_native_stop_reason", "formal_controller_convergence",
    "strict_geometry_success", "common_task_success", "common_task_success_status",
    "common_task_failure_reasons", "centroid_error_px", "centroid_error_x_px",
    "centroid_error_y_px", "area_relative_error", "area_absolute_percent",
    "orientation_error_task_deg", "orientation_error_task_signed_deg",
    "orientation_symmetry_class", "orientation_period_deg",
    "orientation_residual_method", "corner_rmse_px", "corner_rank",
    "corner_condition", "moment_error_norm", "rho_actual", "rho_desired",
    "rho_error", "weighted_feature_error", "visibility_margin_px", "depth_min",
    "depth_median", "depth_max", "segmentation_valid", "safe_state",
    "numerical_valid", "moves", "updates", "observations", "supported_handoff",
    "handoff_controllers", "manual_operational_status", "manual_operational_review_id",
    "source_actual_state", "source_robot_q", "source_image", "source_depth",
    "source_mask", "source_goal", "goal_source", "goal_sha256",
    "historical_goal_compatibility", "provenance_valid", "provenance_failure_reasons",
    "source_record", "controller_script", "controller_version", "controller_sha256",
    "created_utc", "notes",
)

BOOLEAN_FIELDS = {
    "controller_native_success", "formal_controller_convergence", "strict_geometry_success",
    "common_task_success", "segmentation_valid", "safe_state", "numerical_valid",
    "supported_handoff", "provenance_valid",
}
INTEGER_FIELDS = {"moves", "updates", "observations", "corner_rank"}
NUMBER_FIELDS = {
    "centroid_error_px", "centroid_error_x_px", "centroid_error_y_px",
    "area_relative_error", "area_absolute_percent", "orientation_error_task_deg",
    "orientation_error_task_signed_deg", "orientation_period_deg", "corner_rmse_px",
    "corner_condition", "moment_error_norm", "rho_actual", "rho_desired", "rho_error",
    "weighted_feature_error", "visibility_margin_px", "depth_min", "depth_median", "depth_max",
}
LIST_FIELDS = {
    "common_task_failure_reasons", "handoff_controllers", "source_robot_q",
    "provenance_failure_reasons",
}


def new_result_record(**values: Any) -> Dict[str, Any]:
    unknown = set(values).difference(RESULT_COLUMNS)
    if unknown:
        raise KeyError(f"unknown Phase-1 result fields: {sorted(unknown)}")
    record = {column: None for column in RESULT_COLUMNS}
    record["schema_version"] = SCHEMA_VERSION
    record["common_task_failure_reasons"] = []
    record["handoff_controllers"] = []
    record["provenance_failure_reasons"] = []
    record.update(values)
    return record


def validate_result_record(record: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    missing = set(RESULT_COLUMNS).difference(record)
    extra = set(record).difference(RESULT_COLUMNS)
    if missing:
        errors.append(f"missing fields: {sorted(missing)}")
    if extra:
        errors.append(f"unknown fields: {sorted(extra)}")
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    for field in BOOLEAN_FIELDS:
        value = record.get(field)
        if value is not None and not isinstance(value, bool):
            errors.append(f"{field} must be boolean or null")
    for field in INTEGER_FIELDS:
        value = record.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            errors.append(f"{field} must be a non-negative integer or null")
    for field in NUMBER_FIELDS:
        value = record.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            errors.append(f"{field} must be a finite number or null")
    for field in LIST_FIELDS:
        value = record.get(field)
        if value is not None and not isinstance(value, list):
            errors.append(f"{field} must be an array or null")
    for required in ("dataset", "sample_id", "architecture_id"):
        if not record.get(required):
            errors.append(f"{required} is required")
    return errors


def json_safe_csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def canonical_csv_row(record: Dict[str, Any]) -> Dict[str, Any]:
    errors = validate_result_record(record)
    if errors:
        raise ValueError("; ".join(errors))
    return {field: json_safe_csv_value(record[field]) for field in RESULT_COLUMNS}


def write_result_json(path: Path, record: Dict[str, Any]) -> None:
    errors = validate_result_record(record)
    if errors:
        raise ValueError("; ".join(errors))
    path = Path(path)
    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite non-identical result: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
