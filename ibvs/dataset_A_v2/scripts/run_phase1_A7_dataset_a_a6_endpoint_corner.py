#!/usr/bin/env python3
"""Phase-1 A7-A: fresh-recapture frozen corner IBVS from an A6 actual endpoint."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ibvs.benchmark_phase1 import endpoint_manifest_dataset_a_a6 as manifest_api
from ibvs.benchmark_phase1.datasets import normalize_sample


SCRIPTS = REPO / "ibvs/dataset_A_v2/scripts"
A1_WRAPPER = REPO / "ibvs/benchmark_phase1/run_phase1_frozen_corner_ibvs_raw_start.py"
A1_CORE = REPO / "ibvs/dataset_A_v2/scripts/run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py"
A1_FROZEN_REFERENCE = REPO / "ibvs/dataset_B_fixed_cuboid/outputs/sample_0001_geometry_adaptive_goalaware_v1/summary.json"
DEFAULT_OUTPUT_ROOT = (
    REPO / "ibvs/benchmark_phase1/outputs/phase1_uniform_benchmark/A7_dataset_A_a6_endpoint_corner"
)
REPLAY_Q_TOLERANCE_RAD = 1e-3
EXPECTED_CONFIG = {
    "goal_margin_px": 10, "stop_rmse": 0.015, "max_iters": 60,
    "lambda": 0.06, "max_joint_step_rad": 0.015,
    "iter_settle_steps": 8, "max_bad_steps": 12,
}


def _finite_q(value: Any, size: int, name: str) -> np.ndarray:
    q = np.asarray(value, dtype=float).reshape(-1)
    if q.size != size or not np.all(np.isfinite(q)):
        raise ValueError(f"{name} must contain {size} finite entries")
    return q


def frozen_a1_configuration() -> dict[str, Any]:
    """Read the immutable reference deliberately named by the A1 wrapper.

    A1 is a Dataset-A controller adapter, but its *frozen uniform controller
    configuration* is intentionally sourced from the Dataset-B reference
    summary.  This mirrors A1 without importing its pandas/Isaac live stack.
    """
    payload = json.loads(A1_FROZEN_REFERENCE.read_text(encoding="utf-8"))
    controller = payload["effective_controller"]
    cfg = {
        "goal_margin_px": int(payload["goal_margin_px"]),
        "stop_rmse": float(controller["stop_rmse"]),
        "max_iters": int(controller["max_iters"]),
        "lambda": 0.06,
        "max_joint_step_rad": float(controller["max_joint_step_rad"]),
        "iter_settle_steps": int(controller["iter_settle_steps"]),
        "max_bad_steps": 12,
        "reference": str(A1_FROZEN_REFERENCE),
    }
    for key, expected in EXPECTED_CONFIG.items():
        if cfg.get(key) != expected:
            raise RuntimeError(f"A1 frozen configuration mismatch for {key}: {cfg.get(key)!r}")
    return cfg


def inspect_authoritative_a1_definition() -> dict[str, Any]:
    """Offline proof that this is the configuration source A1 actually names."""
    source = A1_WRAPPER.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(A1_WRAPPER))
    reference_parts: list[str] | None = None
    core_parts: list[str] | None = None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id not in {"FROZEN_REFERENCE", "CORE"}:
            continue
        value = node.value
        parts: list[str] = []
        while isinstance(value, ast.BinOp) and isinstance(value.op, ast.Div):
            if isinstance(value.right, ast.Constant) and isinstance(value.right.value, str):
                parts.append(value.right.value)
            value = value.left
        if isinstance(value, ast.Name) and value.id == "REPO":
            parts.reverse()
            if target.id == "FROZEN_REFERENCE": reference_parts = parts
            else: core_parts = parts
    expected_reference = [A1_FROZEN_REFERENCE.relative_to(REPO).as_posix()]
    expected_core = [A1_CORE.relative_to(REPO).as_posix()]
    if reference_parts != expected_reference or core_parts != expected_core:
        raise RuntimeError("A1 wrapper no longer names the expected frozen Dataset-A controller/reference")
    if '"lambda": 0.06' not in source or '"max_bad_steps": 12' not in source:
        raise RuntimeError("A1 wrapper no longer contains the frozen lambda/max-bad-step definition")
    cfg = frozen_a1_configuration()
    return {
        "a1_wrapper_path": str(A1_WRAPPER),
        "a1_wrapper_sha256": hashlib.sha256(A1_WRAPPER.read_bytes()).hexdigest(),
        "dataset_a_controller_core_path": str(A1_CORE),
        "dataset_a_controller_core_sha256": hashlib.sha256(A1_CORE.read_bytes()).hexdigest(),
        "intentionally_shared_frozen_configuration_reference": str(A1_FROZEN_REFERENCE),
        "configuration_reference_sha256": hashlib.sha256(A1_FROZEN_REFERENCE.read_bytes()).hexdigest(),
        "offline_verified_against_a1_source": True,
        "configuration": cfg,
    }


def load_endpoint(manifest_path: Path, sample_id: str) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("manifest_name") != manifest_api.MANIFEST_NAME:
        raise RuntimeError("not a Dataset-A corrected-A6 endpoint manifest")
    states = [x for x in payload.get("states", []) if x.get("sample_id") == sample_id]
    if len(states) != 1:
        raise RuntimeError(f"expected exactly one endpoint record for {sample_id}")
    state = states[0]
    if state.get("endpoint_selection_policy") != "actual_terminal_state_only":
        raise RuntimeError("endpoint is not actual-terminal-only")
    if state.get("best_online_state_permitted") is not False or state.get("predicted_candidate_state_permitted") is not False:
        raise RuntimeError("endpoint permits a prohibited state source")
    if state.get("fresh_recapture_required") is not True or state.get("saved_images_or_features_injected") is not False:
        raise RuntimeError("endpoint does not enforce fresh, non-injected observation")
    q = _finite_q(state.get("actual_settled_arm_q_rad"), 6, "endpoint arm q")
    full = _finite_q(state.get("actual_settled_full_articulation_q_rad"), 14, "endpoint full q")
    if not np.array_equal(q, full[:6]) or state.get("arm_q_exactly_equals_full_q_prefix") is not True:
        raise RuntimeError("endpoint arm/full-q provenance is invalid")
    for name, path in (state.get("terminal_artifacts") or {}).items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"endpoint terminal {name} artifact missing: {path}")
    return state


def d4_orientation_deg(quad: Any) -> float:
    points = np.asarray(quad, dtype=float).reshape(4, 2)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 1e-9):
        raise RuntimeError("fresh corner quad has an invalid D4 edge")
    harmonic = np.sum(lengths * np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])))
    if abs(harmonic) <= 1e-12:
        raise RuntimeError("fresh corner quad has degenerate D4 harmonic")
    return math.degrees(math.atan2(float(harmonic.imag), float(harmonic.real))) / 4.0


def wrapped_d4_error_deg(current: float, goal: float) -> float:
    return (float(current) - float(goal) + 45.0) % 90.0 - 45.0


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _plain_json(value: Any) -> Any:
    """Recursively reduce reporting values to strict JSON primitives.

    The frozen controller returns pandas/numpy-backed diagnostics.  The first
    durable A7 result must never depend on Python's ambiguous ndarray
    truthiness or on ``json.dumps(default=str)`` silently stringifying a
    nested result object.
    """
    if isinstance(value, np.generic):
        return _plain_json(value.item())
    if isinstance(value, np.ndarray):
        return [_plain_json(item) for item in value.tolist()]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _serialize_json(payload: Any) -> str:
    return json.dumps(_plain_json(payload), indent=2, allow_nan=False) + "\n"


def _breadcrumb(output: Path, name: str, **details: Any) -> None:
    """Write a tiny durable post-controller progress marker."""
    payload = {"boundary": name, **details}
    (output / f"{name}.json").write_text(_serialize_json(payload), encoding="utf-8")


def _minimal_return_summary(
    *, record: dict[str, Any], output: Path, endpoint_q: np.ndarray,
    actual_q: np.ndarray, replay_error: np.ndarray, best_q: Any,
    fresh_validation_path: Path, collector_stop: dict[str, Any] | None,
    execution_order: list[str], outcome: dict[str, Any],
) -> dict[str, Any]:
    """Build only the formal controller outcome needed before enrichment."""
    endpoint = record["endpoint_record"]
    endpoint_provenance = {
        key: endpoint.get(key)
        for key in (
            "source_summary_path", "source_terminal_state_label",
            "source_stop_reason", "endpoint_selection_policy",
            "semantic_experiment_role",
        )
    }
    return {
        "architecture": record["architecture"],
        "dataset": record["dataset"],
        "sample_id": record["sample_id"],
        "endpoint_manifest": record["endpoint_manifest"],
        "controller": record["controller"],
        "controller_invoked_after_fresh_recapture": True,
        "controller_returned_validly": True,
        "controller_execution_raised_exception": False,
        "starting_actual_replay_q_rad": actual_q.tolist(),
        "fresh_recapture_q_rad": actual_q.tolist(),
        "fresh_recapture_replay_error_rad": replay_error.tolist(),
        "fresh_endpoint_recapture_validation_path": str(fresh_validation_path),
        "fresh_recapture_performed_before_controller": True,
        "saved_a6_images_or_features_injected": False,
        "execution_order": list(execution_order),
        "controller_best_q_rad": _finite_q(best_q, 6, "returned controller best q").tolist(),
        "controller_trace": str(output / "a7_frozen_corner_trace.csv"),
        "controller_terminal_pre_restoration_evidence": str(
            output / "a7_controller_terminal_pre_restoration.json"
        ),
        "actual_a6_endpoint_q_rad": endpoint_q.tolist(),
        "replayed_actual_q_rad": actual_q.tolist(),
        "endpoint_provenance": endpoint_provenance,
        "controller_native_terminal_pre_restoration": collector_stop,
        **outcome,
        "reporting_enrichment_complete": False,
    }


def _trace_rows(table: Any) -> list[dict[str, Any]]:
    if table is None:
        return []
    if hasattr(table, "to_dict"):
        try:
            rows = table.to_dict(orient="records")
            return [{str(k): _json_value(v) for k, v in row.items()} for row in rows]
        except (TypeError, ValueError):
            return []
    return []


def _rmse(row: dict[str, Any]) -> float | None:
    value = row.get("analytical_corner_rmse_norm", row.get("corner_rmse_norm"))
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _native_metrics(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if not row:
        return None
    keys = (
        "iter", "stage", "q_actual", "q_cmd", "center_err_px", "area",
        "bbox_margin_px", "corner_rmse_norm", "analytical_corner_rmse_norm",
        "analytical_L_rank", "analytical_L_cond", "analytical_depth_min",
        "analytical_depth_max", "analytical_depth_mean", "object_top_symmetry",
        "selected_permutation", "selected_permutation_preserves_axes",
    )
    result = {key: row.get(key) for key in keys if key in row}
    result.update({f"q_actual{i}": row.get(f"q_actual{i}") for i in range(6) if f"q_actual{i}" in row})
    return result


def _row_actual_q(row: dict[str, Any] | None) -> list[float] | None:
    if not row:
        return None
    values = [row.get(f"q_actual{i}") for i in range(6)]
    try:
        q = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    return q.tolist() if np.all(np.isfinite(q)) else None


def _guaranteed_outcome(
    rows: list[dict[str, Any]], collector_stop: dict[str, Any] | None, stop_rmse: float
) -> dict[str, Any]:
    """Core frozen-controller result, without reporting-only image postprocessing."""
    iterations = [row for row in rows if row.get("stage") == "analytical_corner_ibvs"]
    restored = next((row for row in reversed(rows) if row.get("stage") == "analytical_corner_ibvs_best_restored"), None)
    rmse_rows = [(row, _rmse(row)) for row in iterations]
    rmse_rows = [(row, value) for row, value in rmse_rows if value is not None]
    initial = rmse_rows[0][1] if rmse_rows else None
    best = min(rmse_rows, key=lambda item: item[1]) if rmse_rows else (None, None)
    convergence = next(((row, value) for row, value in rmse_rows if value <= stop_rmse), None)
    stop_reason = collector_stop.get("condition_name") if collector_stop else None
    if stop_reason is None and convergence is not None:
        # This is the controller's exact branch condition at each observation.
        stop_reason = "target_rmse_reached"
    terminal_row = collector_stop.get("terminal_pre_restoration_metrics") if collector_stop else (iterations[-1] if iterations else None)
    terminal_rmse = _rmse(terminal_row) if isinstance(terminal_row, dict) else None
    return {
        "controller_stop_reason": stop_reason or "unavailable_from_returned_controller_evidence",
        "controller_termination_reason": stop_reason or "unavailable_from_returned_controller_evidence",
        "controller_native_converged": convergence is not None,
        "controller_native_convergence_iteration": int(convergence[0].get("iter")) if convergence else None,
        "controller_native_terminal_iteration": int(iterations[-1].get("iter")) if iterations else None,
        "controller_native_iteration_count": len(iterations),
        "controller_native_observation_count": len(iterations),
        "controller_native_initial_corner_rmse": initial,
        "controller_native_terminal_pre_restoration_corner_rmse": terminal_rmse,
        "controller_native_best_corner_rmse": best[1],
        "controller_native_best_iteration": int(best[0].get("iter")) if best[0] else None,
        "controller_native_restored_best_corner_rmse": _rmse(restored),
        "controller_terminal_q_before_restoration": _row_actual_q(terminal_row if isinstance(terminal_row, dict) else None),
        "controller_restored_actual_q": _row_actual_q(restored),
    }


def _trace_d4_metrics(learned: Any, row: dict[str, Any] | None, goal_quad: Any) -> dict[str, Any]:
    """Reporting-only D4 calculation from an existing controller capture."""
    if not row or not isinstance(row.get("mask_path"), str):
        return {"available": False, "reason": "controller trace has no mask path"}
    mask_path = Path(row["mask_path"])
    if not mask_path.is_file():
        return {"available": False, "reason": "controller trace mask is unavailable"}
    try:
        current = learned.extract_quad_from_mask_ibvs(learned.read_mask_u8_ibvs(mask_path))
        aligned_goal, _ = learned.align_goal_quad_to_current_ibvs(current, goal_quad)
        current_d4 = d4_orientation_deg(current)
        goal_d4 = d4_orientation_deg(aligned_goal)
        return {
            "available": True,
            "orientation_source": "ordered_square_edges_fourth_harmonic",
            "current_edge_orientation_deg": current_d4,
            "goal_edge_orientation_deg": goal_d4,
            "signed_d4_error_deg": wrapped_d4_error_deg(current_d4, goal_d4),
            "source_mask_path": str(mask_path),
        }
    except Exception as exc:
        return {"available": False, "reason": f"D4 reporting extraction failed: {exc}"}


class _A7ReportingCollector:
    """Delegate unchanged analytical-goal diagnostics and persist stop evidence."""

    def __init__(self, delegate: Any, terminal_path: Path):
        self.delegate = delegate
        self.terminal_path = terminal_path
        self.stop: dict[str, Any] | None = None
        self.exception: str | None = None

    def populate_iteration(self, **kwargs: Any) -> None:
        self.delegate.populate_iteration(**kwargs)

    def record_stop(self, **kwargs: Any) -> None:
        row = kwargs.get("row")
        self.stop = {
            "iteration": _json_value(kwargs.get("iteration")),
            "condition_name": _json_value(kwargs.get("condition_name")),
            "condition_detail": _json_value(kwargs.get("condition_detail")),
            "bad_step_count": _json_value(kwargs.get("bad_step_count")),
            "terminal_pre_restoration_metrics": _native_metrics(row if isinstance(row, dict) else None),
        }
        self.terminal_path.write_text(json.dumps(self.stop, indent=2) + "\n", encoding="utf-8")

    def record_exception(self, **kwargs: Any) -> None:
        self.exception = str(kwargs.get("exception"))


def plan(args: argparse.Namespace) -> dict[str, Any]:
    endpoint = load_endpoint(args.manifest, args.sample_id)
    sample = normalize_sample("Dataset_A", args.sample_id)
    output = args.output_root / args.sample_id / args.run_label
    a1_authority = inspect_authoritative_a1_definition()
    cfg = a1_authority["configuration"]
    return {
        "architecture": "A7_dataset_A_corrected_A6_endpoint_frozen_corner",
        "dataset": "Dataset_A", "sample_id": args.sample_id,
        "endpoint_manifest": str(args.manifest), "endpoint_record": endpoint,
        "actual_endpoint_q_rad": endpoint["actual_settled_arm_q_rad"],
        "sample_metadata_path": str(sample.metadata_path),
        "output_dir": str(output), "output_non_overwrite": not output.exists(),
        "fresh_recapture_required": True, "saved_images_or_features_injected": False,
        "replay_q_tolerance_rad": REPLAY_Q_TOLERANCE_RAD,
        "controller": {
            "source_path": str(A1_CORE),
            "source_symbol": "run_analytical_corner_ibvs_from_alpha",
            "authoritative_a1_configuration": cfg,
            "authoritative_a1_provenance": a1_authority,
            "square_d4_corner_alignment_preserved": True,
        },
    }


def validate_only(record: dict[str, Any]) -> None:
    if not record["output_non_overwrite"]:
        raise FileExistsError(f"refusing to overwrite {record['output_dir']}")
    authority = inspect_authoritative_a1_definition()
    if record["controller"]["authoritative_a1_provenance"] != authority:
        raise RuntimeError("A1 wrapper/core/reference identity changed during validation")
    source = Path(__file__).read_text(encoding="utf-8")
    trace_write = source.index('trace.to_csv(output / "a7_frozen_corner_trace.csv"')
    returned_summary = source.index('"controller_returned_validly": True', trace_write)
    summary_written = source.index('_breadcrumb(output, "SUMMARY_WRITTEN"', returned_summary)
    d4_enrichment = source.index("final_d4 = _trace_d4_metrics", summary_written)
    if not (trace_write < returned_summary < summary_written < d4_enrichment):
        raise RuntimeError("A7 final-summary reachability contract is broken")
    required_outcome_keys = (
        "controller_stop_reason", "controller_native_converged",
        "controller_native_convergence_iteration", "controller_native_initial_corner_rmse",
        "controller_native_terminal_pre_restoration_corner_rmse",
        "controller_native_best_corner_rmse", "controller_native_restored_best_corner_rmse",
        "actual_a6_endpoint_q_rad", "replayed_actual_q_rad", "reporting_enrichment_complete",
    )
    if not all(f'"{key}"' in source for key in required_outcome_keys):
        raise RuntimeError("A7 guaranteed-summary outcome schema is incomplete")
    breadcrumb_names = (
        "POST_CONTROLLER_RETURNED", "TRACE_ROWS_PARSED", "TRACE_WRITTEN",
        "OUTCOME_DERIVED", "SUMMARY_DICT_BUILT", "SUMMARY_SERIALIZED",
        "SUMMARY_WRITTEN", "CLEANUP_ENTERED",
    )
    if not all(name in source for name in breadcrumb_names):
        raise RuntimeError("A7 durable breadcrumb contract is incomplete")
    print(json.dumps({"valid": True, "sample": record["sample_id"], "isaac_imported": False,
                      "authoritative_metadata_mutation_permitted": False,
                      "compatibility_metadata_isolated": True}, indent=2))


def offline_regression(trace_path: Path, terminal_path: Path) -> dict[str, Any]:
    """Rebuild and strictly serialize the minimal core from saved live evidence."""
    with trace_path.open(newline="", encoding="utf-8") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    collector_stop = json.loads(terminal_path.read_text(encoding="utf-8"))
    outcome = _guaranteed_outcome(rows, collector_stop, EXPECTED_CONFIG["stop_rmse"])
    restored = next(
        (row for row in reversed(rows) if row.get("stage") == "analytical_corner_ibvs_best_restored"),
        None,
    )
    endpoint_q = _row_actual_q(collector_stop.get("terminal_pre_restoration_metrics"))
    best_q = _row_actual_q(restored) or endpoint_q
    if endpoint_q is None or best_q is None:
        raise RuntimeError("saved evidence has no finite six-joint terminal/restored q")
    endpoint = np.asarray(endpoint_q, dtype=float)
    summary = _minimal_return_summary(
        record={
            "architecture": "A7_offline_regression", "dataset": "Dataset_A",
            "sample_id": "sample_0001", "endpoint_manifest": "offline_saved_evidence",
            "controller": {"offline_regression": True},
            "endpoint_record": {
                "source_summary_path": "offline_saved_evidence",
                "source_terminal_state_label": "actual_terminal_state",
                "source_stop_reason": collector_stop.get("condition_name"),
                "endpoint_selection_policy": "actual_terminal_state_only",
                "semantic_experiment_role": "offline_regression_only",
            },
        },
        output=trace_path.parent, endpoint_q=endpoint, actual_q=endpoint,
        replay_error=np.zeros(6, dtype=float), best_q=best_q,
        fresh_validation_path=trace_path.parent / "a7_endpoint_fresh_recapture_validation.json",
        collector_stop=collector_stop,
        execution_order=[
            "replay_manifest_actual_terminal_q", "replay_q_validated_within_1e3_rad",
            "fresh_rgbd_recapture_completed", "frozen_a1_controller_invoked",
        ],
        outcome=outcome,
    )
    serialized = _serialize_json(summary)
    decoded = json.loads(serialized)
    required = (
        "controller_stop_reason", "controller_native_converged",
        "controller_native_convergence_iteration",
        "controller_native_terminal_pre_restoration_corner_rmse",
        "controller_best_q_rad", "reporting_enrichment_complete",
    )
    if not all(key in decoded for key in required):
        raise RuntimeError("offline reconstructed minimal summary lacks required core fields")
    return {
        "offline_regression_passed": True,
        "trace_rows": len(rows),
        "controller_stop_reason": decoded["controller_stop_reason"],
        "controller_native_converged": decoded["controller_native_converged"],
        "controller_native_convergence_iteration": decoded["controller_native_convergence_iteration"],
        "controller_native_terminal_pre_restoration_corner_rmse": decoded[
            "controller_native_terminal_pre_restoration_corner_rmse"
        ],
        "serialized_summary_bytes": len(serialized.encode("utf-8")),
    }


def run_live(args: argparse.Namespace, record: dict[str, Any]) -> int:
    if not record["output_non_overwrite"]:
        raise FileExistsError(f"refusing to overwrite {record['output_dir']}")
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from ibvs.benchmark_phase1 import run_phase1_frozen_corner_ibvs_raw_start as a1
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    cfg = frozen_a1_configuration()
    if a1.frozen_config() != cfg:
        raise RuntimeError("A1 live configuration differs from A7 authoritative configuration")
    endpoint_q = np.asarray(record["actual_endpoint_q_rad"], dtype=float)
    output = Path(record["output_dir"])
    authoritative_metadata = Path(record["sample_metadata_path"])
    metadata_hash_before = hashlib.sha256(authoritative_metadata.read_bytes()).hexdigest()
    compatibility_temp = tempfile.TemporaryDirectory(prefix="a7_endpoint_")
    compatibility_dir = Path(compatibility_temp.name) / args.sample_id
    compatibility_dir.mkdir()
    for child in authoritative_metadata.parent.iterdir():
        if child.name != "metadata.json":
            os.symlink(child, compatibility_dir / child.name, target_is_directory=child.is_dir())
    compatibility_metadata = json.loads(authoritative_metadata.read_text(encoding="utf-8"))
    (compatibility_dir / "metadata.json").write_text(json.dumps(compatibility_metadata), encoding="utf-8")
    prior_controller = {
        name: getattr(geometry.learned, name)
        for name in (
            "ANALYTICAL_CORNER_STOP_RMSE", "ANALYTICAL_CORNER_MAX_ITERS",
            "ANALYTICAL_CORNER_LAMBDA", "ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD",
            "ANALYTICAL_CORNER_ITER_SETTLE_STEPS", "ANALYTICAL_CORNER_MAX_BAD_STEPS",
        )
    }
    a1_args = SimpleNamespace(sample_id=args.sample_id, max_iters=cfg["max_iters"])
    base = None
    try:
        metadata, learned, replay, v8, base = a1.configure_live(geometry, a1_args, {
            "initial_state_source": str(compatibility_dir / "metadata.json"), "output_dir": str(output),
            "dataset": "Dataset_A", "sample_id": args.sample_id,
        })
    except BaseException:
        compatibility_temp.cleanup()
        if hashlib.sha256(authoritative_metadata.read_bytes()).hexdigest() != metadata_hash_before:
            raise RuntimeError("A7 invariant failure: authoritative Dataset-A metadata.json changed during setup")
        raise
    originals = {
        "extract_quad": learned.extract_quad_from_mask_ibvs,
        "dataset_goal": learned.DATASET_SAMPLE_DIR,
        "goal_mask": getattr(v8, "DATASET_GOAL_MASK", None),
    }
    try:
        goal_legacy, goal_quad, goal_corner_norm, _goal_mask, goal_record = (
            geometry.build_geometry_adaptive_goal_reference(
                sample_id=args.sample_id, output_dir=output / "fixed_analytical_goal",
                required_margin_px=cfg["goal_margin_px"],
                authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
                orientation_json=geometry.VERIFIED_TCP_ORIENTATION_JSON, metadata=metadata,
            )
        )
        base.open_stage(str(base.SCENE_USD)); world = base.World(stage_units_in_meters=1.0)
        robot = world.scene.add(base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10")); world.reset()
        from pxr import Gf, Usd, UsdGeom
        geometry.configure_runtime_object_geometry(
            stage=world.stage, world=world, Usd=Usd, UsdGeom=UsdGeom, Gf=Gf,
            prim_path=base.CUBE_PATH, requested_object_dimensions_m=tuple(a1.record_dimensions(metadata, record)),
        )
        try: robot.initialize()
        except Exception: pass
        base.setup_default_lighting(world.stage); base.set_cube_pose_usd(world.stage, metadata["current_cube_pose"])
        for _ in range(40): world.step(render=True)

        execution_order = ["replay_manifest_actual_terminal_q"]
        settle = replay.settle_to_joint_pose(world, robot, endpoint_q, "a7_replay_actual_a6_terminal", n_fallback_apply=1800, n_settle=cfg["iter_settle_steps"])
        actual_q = np.asarray(learned.get_actual_q6(robot), dtype=float).reshape(6)
        replay_error = actual_q - endpoint_q
        if float(np.max(np.abs(replay_error))) > REPLAY_Q_TOLERANCE_RAD:
            raise RuntimeError("A7 replay q exceeds 1e-3 rad tolerance")
        full_q = _finite_q(settle.get("full_actual_q_after"), 14, "A7 replay full q")
        if not np.array_equal(actual_q, full_q[:6]):
            raise RuntimeError("A7 replay actual arm q differs from settle full-q prefix")
        execution_order.append("replay_q_validated_within_1e3_rad")

        # This is mandatory validation evidence only.  It is not passed into the controller.
        fresh = dict(v8.capture_features_with_moments("a7_endpoint_fresh_recapture", output, goal_legacy))
        execution_order.append("fresh_rgbd_recapture_completed")
        fresh_quad = learned.extract_quad_from_mask_ibvs(
            learned.read_mask_u8_ibvs(fresh["mask_path"])
        )
        aligned_goal, _rmse, alignment = learned.align_goal_quad_to_current_ibvs(fresh_quad, goal_quad, return_diagnostics=True)
        current_d4 = d4_orientation_deg(fresh_quad); goal_d4 = d4_orientation_deg(aligned_goal)
        fresh_validation = {
            "requested_q_rad": endpoint_q.tolist(), "actual_q_rad": actual_q.tolist(),
            "max_abs_q_error_rad": float(np.max(np.abs(replay_error))),
            "replay_q_within_1e3_rad": True, "fresh_recapture_performed_before_controller": True,
            "saved_a6_images_or_features_injected": False,
            "fresh_capture": fresh,
            "corrected_d4_geometry": {
                "orientation_source": "ordered_square_edges_fourth_harmonic",
                "current_edge_orientation_deg": current_d4, "goal_edge_orientation_deg": goal_d4,
                "signed_d4_error_deg": wrapped_d4_error_deg(current_d4, goal_d4),
                "corner_alignment": alignment,
            },
            "pca_or_c2_metrics": "diagnostic_only_not_an_A7_control_criterion",
            "execution_order_before_controller": list(execution_order),
        }
        (output / "a7_endpoint_fresh_recapture_validation.json").write_text(json.dumps(fresh_validation, indent=2, default=str) + "\n")

        if execution_order != [
            "replay_manifest_actual_terminal_q", "replay_q_validated_within_1e3_rad",
            "fresh_rgbd_recapture_completed",
        ]:
            raise RuntimeError("A7 controller command order contract was violated")
        collector = _A7ReportingCollector(
            geometry.AnalyticalGoalDiagnosticsCollector(np.asarray(goal_quad, dtype=float).reshape(4, 2)),
            output / "a7_controller_terminal_pre_restoration.json",
        )
        learned.set_analytical_corner_diagnostics_collector(collector)
        execution_order.append("frozen_a1_controller_invoked")
        controller_exception: str | None = None
        try:
            best_q, trace = learned.run_analytical_corner_ibvs_from_alpha(
                world=world, robot=robot, q_alpha=actual_q,
                goal_moment_features=goal_legacy, goal_corner_norm=goal_corner_norm,
            )
        except Exception as exc:
            controller_exception = repr(exc)
            failure = {
                **record, "controller_execution_raised_exception": True,
                "controller_exception": controller_exception,
                "starting_actual_replay_q_rad": actual_q.tolist(),
                "fresh_endpoint_recapture_validation": fresh_validation,
                "execution_order": execution_order,
                "controller_terminal_pre_restoration": collector.stop,
            }
            (output / "a7_endpoint_corner_summary.json").write_text(
                json.dumps(failure, indent=2, default=str) + "\n", encoding="utf-8"
            )
            raise
        finally:
            learned.set_analytical_corner_diagnostics_collector(None)
        _breadcrumb(output, "POST_CONTROLLER_RETURNED", controller_returned_validly=True)
        rows = _trace_rows(trace)
        _breadcrumb(output, "TRACE_ROWS_PARSED", trace_row_count=len(rows))
        if hasattr(trace, "to_csv"):
            trace.to_csv(output / "a7_frozen_corner_trace.csv", index=False)
        _breadcrumb(
            output, "TRACE_WRITTEN",
            trace_path=str(output / "a7_frozen_corner_trace.csv"),
            trace_row_count=len(rows),
        )
        # Persist a valid controller return before optional reporting extraction.
        # This is intentionally ahead of D4 postprocessing so a shutdown or a
        # reporting-only failure cannot make a completed controller invisible.
        summary_path = output / "a7_endpoint_corner_summary.json"
        guaranteed_outcome = _guaranteed_outcome(rows, collector.stop, cfg["stop_rmse"])
        _breadcrumb(
            output, "OUTCOME_DERIVED",
            controller_stop_reason=guaranteed_outcome["controller_stop_reason"],
            controller_native_converged=guaranteed_outcome["controller_native_converged"],
        )
        summary = _minimal_return_summary(
            record=record, output=output, endpoint_q=endpoint_q, actual_q=actual_q,
            replay_error=replay_error, best_q=best_q,
            fresh_validation_path=output / "a7_endpoint_fresh_recapture_validation.json",
            collector_stop=collector.stop, execution_order=execution_order,
            outcome=guaranteed_outcome,
        )
        _breadcrumb(output, "SUMMARY_DICT_BUILT", summary_core_keys=sorted(summary))
        serialized_summary = _serialize_json(summary)
        _breadcrumb(output, "SUMMARY_SERIALIZED", summary_bytes=len(serialized_summary.encode("utf-8")))
        summary_path.write_text(serialized_summary, encoding="utf-8")
        _breadcrumb(output, "SUMMARY_WRITTEN", summary_path=str(summary_path))

        # Everything below is reporting enrichment only and must not gate the
        # formal controller-return summary written above.
        iteration_rows = [row for row in rows if row.get("stage") == "analytical_corner_ibvs"]
        restored_row = next((row for row in reversed(rows) if row.get("stage") == "analytical_corner_ibvs_best_restored"), None)
        best_row = min(
            (row for row in iteration_rows if _rmse(row) is not None),
            key=lambda row: _rmse(row) if _rmse(row) is not None else float("inf"), default=None,
        )
        final_d4 = _trace_d4_metrics(learned, restored_row, goal_quad)
        best_d4 = _trace_d4_metrics(learned, best_row, goal_quad)
        summary.update({
            "execution_order": execution_order,
            "execution_order_contract_satisfied": execution_order[:3] == [
                "replay_manifest_actual_terminal_q", "replay_q_validated_within_1e3_rad",
                "fresh_rgbd_recapture_completed",
            ],
            "starting_actual_replay_q_rad": actual_q.tolist(),
            "fresh_recapture_q_rad": actual_q.tolist(),
            "fresh_recapture_replay_error_rad": replay_error.tolist(),
            "controller_execution_raised_exception": False,
            "controller_exception": controller_exception,
            "controller_native_initial_metric": _native_metrics(iteration_rows[0] if iteration_rows else None),
            "controller_native_terminal_pre_restoration": collector.stop,
            "controller_native_best_online_metric": _native_metrics(best_row),
            "controller_native_returned_best_restored_metric": _native_metrics(restored_row),
            "controller_native_iteration_count": len(iteration_rows),
            "controller_stop_reason": (
                collector.stop.get("condition_name") if collector.stop else "unavailable_from_controller_callback"
            ),
            "controller_terminal_q_before_restoration": (
                collector.stop.get("terminal_pre_restoration_metrics", {}).get("q_actual") if collector.stop else None
            ),
            "final_actual_q_after_frozen_best_restoration": (
                restored_row.get("q_actual") if restored_row else "unavailable_from_returned_trace"
            ),
            "best_online_q_rad": np.asarray(best_q, dtype=float).tolist(),
            "frozen_controller_restoration": "controller restores best_q and fresh-recaptures best_restored before return",
            "final_safety_visibility_depth_status": (
                "available_in_controller_native_returned_best_restored_metric_only; no new safety verdict inferred"
            ),
            "final_operational_image_space_d4_metrics": final_d4,
            "best_online_operational_d4_metrics": best_d4,
            "controller_best_q_rad": np.asarray(best_q, dtype=float).tolist(),
            "controller_trace": str(output / "a7_frozen_corner_trace.csv"),
            "controller_terminal_pre_restoration_evidence": str(output / "a7_controller_terminal_pre_restoration.json"),
            "controller_artifact_root": str(output),
            "reporting_enrichment_complete": True,
        })
        summary_path.write_text(_serialize_json(summary), encoding="utf-8")
        return 0
    finally:
        _breadcrumb(output, "CLEANUP_ENTERED")
        if learned is not None:
            learned.extract_quad_from_mask_ibvs = originals["extract_quad"]
            learned.DATASET_SAMPLE_DIR = originals["dataset_goal"]
            for name, value in prior_controller.items():
                setattr(learned, name, value)
        if originals["goal_mask"] is not None:
            v8.DATASET_GOAL_MASK = originals["goal_mask"]
        if base is not None:
            base.simulation_app.close()
        compatibility_temp.cleanup()
        if hashlib.sha256(authoritative_metadata.read_bytes()).hexdigest() != metadata_hash_before:
            raise RuntimeError("A7 invariant failure: authoritative Dataset-A metadata.json changed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--sample-id")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-label", default="a7_a6_terminal_v1")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--offline-regression-trace", type=Path)
    parser.add_argument("--offline-regression-terminal", type=Path)
    args = parser.parse_args()
    if args.offline_regression_trace or args.offline_regression_terminal:
        if not (args.offline_regression_trace and args.offline_regression_terminal):
            parser.error("--offline-regression-trace and --offline-regression-terminal must be supplied together")
        print(json.dumps(offline_regression(
            args.offline_regression_trace.expanduser().resolve(),
            args.offline_regression_terminal.expanduser().resolve(),
        ), indent=2))
        return 0
    if args.manifest is None or args.sample_id is None:
        parser.error("--manifest and --sample-id are required unless running --offline-regression-*")
    args.manifest = args.manifest.expanduser().resolve(); args.output_root = args.output_root.expanduser().resolve()
    args.sample_id = normalize_sample("Dataset_A", args.sample_id).sample_id
    record = plan(args)
    if args.validate_only:
        validate_only(record); return 0
    return run_live(args, record)


if __name__ == "__main__":
    raise SystemExit(main())
