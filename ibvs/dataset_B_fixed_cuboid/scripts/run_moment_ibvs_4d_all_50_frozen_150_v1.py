#!/usr/bin/env python3
"""Definitive all-50 evaluation for the frozen 4-DOF moment controller.

The geometric initializer is never executed by this runner.  Each sample uses
the canonical saved Dataset B handoff:

    sample_NNNN_geometric_initializer_goalaware_v1/
        selected_candidate_metrics.json

Offline modes do not import the Isaac-owning geometry module.  A live batch
constructs the inherited SimulationApp once, then reuses it while the frozen
single-sample convergence engine opens each sample scene sequentially.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
DATASET_A_SCRIPTS = THESIS_WS / "ibvs/dataset_A_v2/scripts"
for import_dir in (THIS_DIR, DATASET_A_SCRIPTS):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

# These imports are offline-safe.  The inherited SimulationApp is constructed
# only when run_live_batch() imports the geometry-adaptive corner runner.
import run_analytical_moment_ibvs_4d_dataset_B_selected_v1 as selected  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1 as convergence  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
import run_moment_ibvs_4d_staged_entry_selected_180_v1 as extended180  # noqa: E402
import run_moment_ibvs_4d_staged_entry_selected_v1 as staged  # noqa: E402


RUNNER_NAME = Path(__file__).name
DATASET_ROOT = THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4"
DATASET_B_OUTPUTS = THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs"
HANDOFF_ROOT = DATASET_B_OUTPUTS
HANDOFF_DIRECTORY_RULE = "{sample_id}_geometric_initializer_goalaware_v1"
HANDOFF_FILENAME = "selected_candidate_metrics.json"
DEFAULT_OUTPUT_ROOT = (
    DATASET_B_OUTPUTS / "moment_ibvs_4d_all_50_frozen_150_v1"
)
CORNER_OUTPUT_RULE = "{sample_id}_geometry_adaptive_goalaware_v1"
CORNER_PROGRESS_SOURCE = (
    THESIS_WS / "progress_updates/2026-07-23_Progress_Report.md"
)
GEOMETRY_MODULE_NAME = (
    "run_geometric_selected_then_analytical_corner_ibvs_"
    "geometry_adaptive_goal_v1"
)

SAMPLE_IDS = tuple(f"sample_{number:04d}" for number in range(1, 51))
FEATURE_ORDER = ("xg", "yg", "rho", "theta")
MAX_CONTROLLER_UPDATES = 150
MAX_OBSERVATIONS = 151
HARD_LIMIT_STOP_REASON = "maximum_150_updates_reached"
NOT_CONVERGED_AT_CAP = "not_converged_within_150_updates"
EVIDENCE_SCHEDULE = tuple(range(0, 151, 10))
CHECKPOINTS = (0, 30, 60, 90, 120, 150)
MAX_JOINT_STEP_RAD = staged.MAX_JOINT_STEP_RAD
ENTRY_ALPHA_THRESHOLD = staged.ENTRY_ALPHA_THRESHOLD
HANDOFF_JOINT_TOLERANCE_RAD = 1e-3
EXPECTED_CORNER_COUNTS = {
    "strict_final": 23,
    "best_online": 35,
    "operational": 45,
}
EXPECTED_CORNER_OPERATIONAL_FAILURES = (
    "sample_0014",
    "sample_0016",
    "sample_0027",
    "sample_0041",
    "sample_0047",
)
OPERATIONAL_METRIC_STATUS = "not_available_requires_review"
OPERATIONAL_WARNING_LINES = (
    "No authoritative automated operational-success criterion exists.",
    "Operational success requires post-run manual review.",
    "Strict and best-online automated metrics remain available.",
)

STRICT_THRESHOLDS = {
    "centroid_x_abs_normalized": float(
        convergence.CENTROID_X_ABS_THRESHOLD_NORMALIZED
    ),
    "centroid_y_abs_normalized": float(
        convergence.CENTROID_Y_ABS_THRESHOLD_NORMALIZED
    ),
    "rho_abs": float(convergence.RHO_ABS_THRESHOLD),
    "wrapped_c2_yaw_abs_deg": float(
        convergence.WRAPPED_C2_YAW_ABS_THRESHOLD_DEG
    ),
    "weighted_error_norm": float(
        convergence.WEIGHTED_ERROR_NORM_THRESHOLD
    ),
}
PERSISTENCE_COUNT = int(
    convergence.REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS
)

THRESHOLD_SOURCES = {
    "centroid_x_abs_normalized": {
        "value": STRICT_THRESHOLDS["centroid_x_abs_normalized"],
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "CENTROID_X_ABS_THRESHOLD_NORMALIZED",
    },
    "centroid_y_abs_normalized": {
        "value": STRICT_THRESHOLDS["centroid_y_abs_normalized"],
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "CENTROID_Y_ABS_THRESHOLD_NORMALIZED",
    },
    "rho_abs": {
        "value": STRICT_THRESHOLDS["rho_abs"],
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "RHO_ABS_THRESHOLD",
    },
    "wrapped_c2_yaw_abs_deg": {
        "value": STRICT_THRESHOLDS["wrapped_c2_yaw_abs_deg"],
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "WRAPPED_C2_YAW_ABS_THRESHOLD_DEG",
    },
    "weighted_error_norm": {
        "value": STRICT_THRESHOLDS["weighted_error_norm"],
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "WEIGHTED_ERROR_NORM_THRESHOLD",
    },
    "orientation_reliability": {
        "value": float(shadow.ORIENTATION_ANISOTROPY_THRESHOLD),
        "source_file": str(Path(inspect.getsourcefile(shadow)).resolve()),
        "source_symbol": "ORIENTATION_ANISOTROPY_THRESHOLD",
        "rule": (
            "The analytical interaction builder suppresses theta when "
            "anisotropy is below 0.15 and active_feature_mask[3] is false."
        ),
    },
    "persistence_count": {
        "value": PERSISTENCE_COUNT,
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": (
            "REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS"
        ),
    },
    "robot_jacobian_max_condition": {
        "value": float(convergence.ROBOT_JACOBIAN_MAX_CONDITION),
        "source_file": str(
            Path(inspect.getsourcefile(convergence.five_step)).resolve()
        ),
        "source_symbol": "ROBOT_JACOBIAN_MAX_CONDITION",
    },
    "strong_command_reversal_cosine": {
        "value": float(convergence.STRONG_COMMAND_REVERSAL_COSINE),
        "source_file": str(
            Path(inspect.getsourcefile(convergence.five_step)).resolve()
        ),
        "source_symbol": "STRONG_COMMAND_REVERSAL_COSINE",
    },
    "immediate_divergence_factor": {
        "value": float(convergence.IMMEDIATE_DIVERGENCE_FACTOR),
        "source_file": str(
            Path(inspect.getsourcefile(convergence.five_step)).resolve()
        ),
        "source_symbol": "IMMEDIATE_DIVERGENCE_FACTOR",
    },
    "weighted_error_increase_limit": {
        "value": int(convergence.WEIGHTED_ERROR_INCREASE_LIMIT),
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "WEIGHTED_ERROR_INCREASE_LIMIT",
    },
    "feature_zero_crossing_limit": {
        "value": int(convergence.FEATURE_ZERO_CROSSING_LIMIT),
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "FEATURE_ZERO_CROSSING_LIMIT",
    },
    "stagnation_window": {
        "value": int(convergence.STAGNATION_WINDOW_DEFAULT),
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": "STAGNATION_WINDOW_DEFAULT",
    },
    "stagnation_min_relative_improvement": {
        "value": float(
            convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT
        ),
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": (
            "STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT"
        ),
    },
    "stagnation_min_absolute_improvement": {
        "value": float(
            convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT
        ),
        "source_file": str(Path(inspect.getsourcefile(convergence)).resolve()),
        "source_symbol": (
            "STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT"
        ),
    },
    "entry_alpha_threshold": {
        "value": float(ENTRY_ALPHA_THRESHOLD),
        "source_file": str(Path(inspect.getsourcefile(staged)).resolve()),
        "source_symbol": "ENTRY_ALPHA_THRESHOLD",
    },
    "max_joint_step_rad": {
        "value": float(MAX_JOINT_STEP_RAD),
        "source_file": str(Path(inspect.getsourcefile(staged)).resolve()),
        "source_symbol": "MAX_JOINT_STEP_RAD",
    },
    "depth_valid_fraction_minimum": {
        "value": 0.90,
        "source_file": str(
            Path(inspect.getsourcefile(convergence.one_step)).resolve()
        ),
        "source_symbol": (
            "compute_observation_state:"
            "depth_valid_fraction_at_least_0_90"
        ),
    },
    "median_depth_minimum_m": {
        "value": 0.05,
        "source_file": str(
            Path(inspect.getsourcefile(convergence.one_step)).resolve()
        ),
        "source_symbol": "compute_observation_state:positive_depth",
        "comparison": ">",
    },
    "active_interaction_condition_maximum": {
        "value": 100.0,
        "source_file": str(
            Path(inspect.getsourcefile(convergence.one_step)).resolve()
        ),
        "source_symbol": (
            "compute_observation_state:"
            "interaction_condition_below_100"
        ),
        "comparison": "<",
    },
}

OBSERVATION_FIELDS = (
    "sample_id",
    "observation_iteration",
    "controller_updates_applied",
    "elapsed_runtime_seconds",
    "capture_saved",
    "capture_reason",
    "extraction_valid",
    "depth_valid",
    "geometry_valid",
    "safety_valid",
    "cx",
    "cy",
    "desired_cx",
    "desired_cy",
    "xg",
    "yg",
    "desired_xg",
    "desired_yg",
    "error_xg",
    "error_yg",
    "centroid_error_px",
    "area",
    "desired_area",
    "area_error",
    "area_error_percent",
    "rho",
    "desired_rho",
    "rho_error",
    "theta_deg",
    "desired_theta_deg",
    "wrapped_theta_error_deg",
    "orientation_reliable",
    "orientation_reliability_value",
    "active_feature_count",
    "active_feature_names",
    "active_interaction_rank",
    "active_interaction_condition",
    "weighted_energy",
    "strict_thresholds_satisfied",
    "consecutive_strict_pass_count",
    "first_threshold_pass",
    "confirmed_convergence",
    "operational_success_at_observation",
    "best_so_far",
    "limiting_feature",
    "controller_mode",
    "plane_tilt_deg",
    "stop_reason_if_terminal",
)

UPDATE_FIELDS = (
    "sample_id",
    "update_index",
    "source_observation_iteration",
    "controller_mode",
    "camera_twist_cv",
    "camera_twist_mapped",
    "world_twist",
    "predicted_feature_derivative",
    "predicted_weighted_energy_derivative",
    "robot_jacobian_source",
    "robot_jacobian_rank",
    "robot_jacobian_condition",
    "dq_raw",
    "raw_max_abs_dq",
    "uniform_scaling_alpha",
    "dq_applied",
    "applied_max_abs_dq",
    "command_safe",
    "command_rejected",
    "command_rejection_reason",
    "target_joint_positions",
    "actual_joint_positions_after_settle",
    "joint_position_error",
    "joint_position_error_norm",
    "update_applied",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_jsonable(value: Any) -> Any:
    return shadow.to_jsonable(value)


def safe_float(value: Any, default: float = math.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def csv_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def parse_jsonish(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return value
    if value in (None, ""):
        return default
    try:
        return json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def sample_id(value: str) -> str:
    text = str(value).strip()
    if text.isdigit():
        text = f"sample_{int(text):04d}"
    if text not in SAMPLE_IDS:
        raise ValueError(
            "sample must be sample_0001..sample_0050 or 1..50"
        )
    return text


def sample_range(start: str, end: str) -> tuple[str, ...]:
    first = SAMPLE_IDS.index(sample_id(start))
    last = SAMPLE_IDS.index(sample_id(end))
    if first > last:
        raise ValueError("--start-sample must not exceed --end-sample")
    return SAMPLE_IDS[first : last + 1]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(to_jsonable(payload), indent=2, allow_nan=True) + "\n",
    )


def atomic_write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    fields: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(fields), extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def parse_handoff_q(payload: Mapping[str, Any]) -> np.ndarray:
    raw = payload.get("q_candidate_arm_rad")
    if isinstance(raw, str):
        raw = raw.replace(",", " ").split()
    q = np.asarray(raw, dtype=float).reshape(-1)
    if q.size != 6 or not np.all(np.isfinite(q)):
        raise ValueError("handoff must contain six finite UR10 joints")
    return q


@dataclass
class HandoffRecord:
    sample_id: str
    status: str
    valid: bool
    output_directory: str
    pose_source_file: str
    candidate_tag: str | None = None
    q_candidate_arm_rad: list[float] | None = None
    handoff_ok: bool | None = None
    identity_source: str | None = None
    error: str | None = None
    alternate_candidates: list[str] | None = None


def canonical_handoff_path(
    sample: str, handoff_root: Path = HANDOFF_ROOT
) -> Path:
    return (
        handoff_root
        / HANDOFF_DIRECTORY_RULE.format(sample_id=sample)
        / HANDOFF_FILENAME
    )


def inventory_handoffs(
    samples: Sequence[str] = SAMPLE_IDS,
    *,
    handoff_root: Path = HANDOFF_ROOT,
) -> dict[str, Any]:
    records: list[HandoffRecord] = []
    for sid in samples:
        path = canonical_handoff_path(sid, handoff_root)
        alternates = sorted(
            str(candidate)
            for candidate in handoff_root.glob(
                f"{sid}_geometric_initializer*/{HANDOFF_FILENAME}"
            )
            if candidate != path
        )
        record = HandoffRecord(
            sample_id=sid,
            status="invalid",
            valid=False,
            output_directory=str(path.parent),
            pose_source_file=str(path),
            alternate_candidates=alternates,
        )
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            embedded = payload.get("sample_id")
            if embedded not in (None, "", sid):
                raise ValueError(
                    f"embedded sample_id {embedded!r} does not match {sid}"
                )
            if payload.get("handoff_ok") is not True:
                raise ValueError("handoff_ok is not true")
            if payload.get("status") not in (None, "ok"):
                raise ValueError(
                    f"candidate status is {payload.get('status')!r}"
                )
            if payload.get("selected") not in (None, True):
                raise ValueError("candidate is not marked selected")
            q = parse_handoff_q(payload)
            record.status = "valid"
            record.valid = True
            record.candidate_tag = payload.get("tag")
            record.q_candidate_arm_rad = q.tolist()
            record.handoff_ok = True
            record.identity_source = (
                "canonical_directory_name"
                if embedded in (None, "")
                else "embedded_sample_id"
            )
        except BaseException as exc:
            record.error = f"{type(exc).__name__}: {exc}"
        records.append(record)

    valid = [record for record in records if record.valid]
    missing = [
        record.sample_id
        for record in records
        if not Path(record.pose_source_file).is_file()
    ]
    invalid = [
        record.sample_id
        for record in records
        if not record.valid and record.sample_id not in missing
    ]
    ambiguous = [
        {
            "sample_id": record.sample_id,
            "canonical": record.pose_source_file,
            "ignored_noncanonical_candidates": record.alternate_candidates,
        }
        for record in records
        if record.alternate_candidates
    ]
    return {
        "created_at": utc_now(),
        "handoff_root": str(handoff_root),
        "directory_rule": HANDOFF_DIRECTORY_RULE,
        "filename": HANDOFF_FILENAME,
        "requested_count": len(samples),
        "valid_count": len(valid),
        "missing_samples": missing,
        "invalid_samples": invalid,
        "noncanonical_alternates": ambiguous,
        "duplicate_or_ambiguous_canonical_handoffs": [],
        "all_valid": len(valid) == len(samples),
        "records": [record.__dict__ for record in records],
    }


def print_inventory(inventory: Mapping[str, Any]) -> None:
    print(
        "[inventory] valid reusable handoffs: "
        f"{inventory['valid_count']}/{inventory['requested_count']}"
    )
    print(f"[inventory] missing: {inventory['missing_samples']}")
    print(f"[inventory] invalid: {inventory['invalid_samples']}")
    print(
        "[inventory] duplicate/ambiguous canonical handoffs: "
        f"{inventory['duplicate_or_ambiguous_canonical_handoffs']}"
    )
    if inventory["noncanonical_alternates"]:
        print(
            "[inventory] note: noncanonical historical alternatives exist "
            "but the exact canonical naming rule removes ambiguity"
        )


def git_value(*arguments: str) -> str | None:
    result = subprocess.run(
        ["git", *arguments],
        cwd=THESIS_WS,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def frozen_configuration() -> dict[str, Any]:
    return {
        "feature_definition": list(FEATURE_ORDER),
        "moment_gain": float(convergence.MOMENT_GAIN),
        "moment_damping": float(convergence.MOMENT_DAMPING),
        "strict_thresholds": STRICT_THRESHOLDS,
        "threshold_sources": THRESHOLD_SOURCES,
        "confirmed_strict_convergence": (
            "all active feature thresholds and weighted threshold pass for "
            f"{PERSISTENCE_COUNT} consecutive observations"
        ),
        "first_threshold_pass": (
            "first observation where convergence_diagnostics(all_pass) "
            "is true"
        ),
        "persistence_count": PERSISTENCE_COUNT,
        "orientation_rule": (
            "C2 wrapped theta error; theta is omitted when the analytical "
            "interaction active_feature_mask marks orientation unreliable"
        ),
        "best_state_ranking_metric": (
            "minimum weighted_error_norm among safety_ok observations"
        ),
        "best_online_strict_success_definition": (
            "Select the safety-valid observation with minimum "
            "weighted_error_norm up to the evaluation point, then require "
            "that observation to satisfy every instantaneous active strict "
            "feature threshold. Five-observation persistence is not required."
        ),
        "weighted_energy_definition": (
            "weighted_error_norm from compute_moment_ibvs_command; the "
            "frozen controller applies its active-feature weights"
        ),
        "staged_entry": {
            "transition": "uniform_scaled_entry when alpha < 0.25",
            "entry_alpha_threshold": float(ENTRY_ALPHA_THRESHOLD),
            "entry_limiter": "dq_applied = alpha * dq_raw",
            "normal_limiter": (
                "established command_mapping_diagnostics limiter; staged "
                "hook verifies the same complete-vector uniform scaling"
            ),
        },
        "max_joint_step_rad": float(MAX_JOINT_STEP_RAD),
        "operational_success_definition": {
            "available_in_validated_4d_code": False,
            "value": None,
            "status": "not_available_requires_review",
            "reason": (
                "Existing validated 4-DOF runners record strict numerical "
                "convergence and safety but do not encode a distinct "
                "operational/practical-success threshold."
            ),
        },
        "operational_success_manifest_statement": (
            "Operational success is intentionally excluded from automated "
            "validation because no frozen authoritative numerical criterion "
            "exists. It will be evaluated later from saved visual and "
            "numerical evidence using a fixed manual-review protocol."
        ),
        "stopping": {
            "weighted_error_increase_limit": int(
                convergence.WEIGHTED_ERROR_INCREASE_LIMIT
            ),
            "immediate_divergence_factor": float(
                convergence.IMMEDIATE_DIVERGENCE_FACTOR
            ),
            "feature_zero_crossing_limit": int(
                convergence.FEATURE_ZERO_CROSSING_LIMIT
            ),
            "strong_command_reversal_cosine": float(
                convergence.STRONG_COMMAND_REVERSAL_COSINE
            ),
            "robot_jacobian_max_condition": float(
                convergence.ROBOT_JACOBIAN_MAX_CONDITION
            ),
            "stagnation_window": int(
                convergence.STAGNATION_WINDOW_DEFAULT
            ),
            "stagnation_min_relative_improvement": float(
                convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT
            ),
            "stagnation_min_absolute_improvement": float(
                convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT
            ),
        },
        "hard_safety_and_command_gates": {
            "mask_valid": True,
            "visibility_margin_nonnegative": True,
            "depth_valid_fraction_minimum": 0.90,
            "median_depth_m_strictly_greater_than": 0.05,
            "active_interaction_rank_full_for_active_features": True,
            "active_interaction_condition_strictly_below": 100.0,
            "robot_jacobian_rank": 6,
            "robot_jacobian_condition_at_most": float(
                convergence.ROBOT_JACOBIAN_MAX_CONDITION
            ),
            "finite_positive_uniform_scaling_alpha": True,
            "predicted_weighted_energy_derivative_strictly_negative": True,
            "applied_max_joint_step_rad_at_most": float(
                MAX_JOINT_STEP_RAD
            ),
            "strong_command_reversal_cosine_minimum": float(
                convergence.STRONG_COMMAND_REVERSAL_COSINE
            ),
            "minimum_clipping_ratio": {
                "value": float(convergence.MIN_CLIPPING_RATIO),
                "active_in_staged_runner": False,
                "reason": (
                    "The validated staged-entry hook replaces the old "
                    "component-clipping rejection with complete-vector "
                    "uniform scaling."
                ),
            },
        },
    }


def build_run_manifest(args: argparse.Namespace) -> dict[str, Any]:
    dirty = git_value("status", "--porcelain")
    return {
        "runner_filename": RUNNER_NAME,
        "creation_timestamp": utc_now(),
        "git_branch": git_value("branch", "--show-current"),
        "git_commit_hash": git_value("rev-parse", "HEAD"),
        "dirty_working_tree": bool(dirty),
        "python_version": platform.python_version(),
        "isaac_mode": args.isaac_execution_mode,
        "dataset_root": str(DATASET_ROOT),
        "sample_range": [args.start_sample, args.end_sample],
        "output_root": str(args.output_root),
        "controller_source_files": [
            str(Path(inspect.getsourcefile(module)).resolve())
            for module in (convergence, staged, selected, shadow)
        ],
        **frozen_configuration(),
        "evidence_schedule": list(EVIDENCE_SCHEDULE),
        "forced_capture_rules": [
            "first_strict_threshold_pass",
            "confirmed_strict_convergence",
            "final_observation",
            "best_state_before_restoration",
            "best_restored_state",
            "extraction_failure",
            "safety_failure",
            "invalid_depth_or_geometry",
            "exception_when_capture_possible",
        ],
        "maximum_controller_updates": MAX_CONTROLLER_UPDATES,
        "maximum_observations": MAX_OBSERVATIONS,
        "geometric_initializer_mode": "reuse_existing",
        "handoff_root": str(HANDOFF_ROOT),
        "handoff_directory_rule": HANDOFF_DIRECTORY_RULE,
        "corner_baseline_source": {
            "per_sample_output_rule": str(
                DATASET_B_OUTPUTS / CORNER_OUTPUT_RULE
            ),
            "manual_operational_source": str(CORNER_PROGRESS_SOURCE),
            "expected_counts": EXPECTED_CORNER_COUNTS,
            "expected_operational_failures": list(
                EXPECTED_CORNER_OPERATIONAL_FAILURES
            ),
        },
        "frozen_assumptions": [
            "feature order is [xg, yg, rho, theta]",
            "cuboid orientation symmetry is C2",
            "geometric handoff is loaded, never regenerated",
            "one inherited SimulationApp is reused for the live batch",
            "no controller gain or threshold is exposed by the CLI",
        ],
        "ibvs_timing_statement": (
            "Geometric initializer execution and motion are excluded. "
            "Observation 0 follows direct restoration of its saved handoff."
        ),
    }


def parse_args(
    argv: Sequence[str] | None = None,
    *,
    validate_paths: bool = True,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--headless",
        dest="isaac_execution_mode",
        action="store_const",
        const="headless",
    )
    execution.add_argument(
        "--gui",
        dest="isaac_execution_mode",
        action="store_const",
        const="gui",
    )
    parser.set_defaults(isaac_execution_mode="headless")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--overwrite-sample", action="append", default=[], metavar="SAMPLE_ID"
    )
    parser.add_argument("--start-sample", default="sample_0001")
    parser.add_argument("--end-sample", default="sample_0050")
    parser.add_argument(
        "--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT
    )
    args = parser.parse_args(argv)
    args.start_sample = sample_id(args.start_sample)
    args.end_sample = sample_id(args.end_sample)
    args.samples = sample_range(args.start_sample, args.end_sample)
    args.overwrite_sample = tuple(
        sample_id(value) for value in args.overwrite_sample
    )
    if not set(args.overwrite_sample).issubset(set(args.samples)):
        parser.error("--overwrite-sample must be inside the selected range")
    args.output_root = args.output_root.expanduser().resolve()
    if validate_paths and not DATASET_ROOT.is_dir():
        raise FileNotFoundError(DATASET_ROOT)
    return args


def legitimate_terminal(summary: Mapping[str, Any]) -> bool:
    reason = str(summary.get("stop_reason", "")).strip()
    return bool(
        reason
        and reason
        not in {"", "running", "not_started", "unknown"}
    )


def sample_is_complete(sample_dir: Path) -> bool:
    required = (
        sample_dir / "convergence_summary.json",
        sample_dir / "trajectory_observations.csv",
        sample_dir / "trajectory_updates.csv",
        sample_dir / "sample_manifest.json",
        sample_dir / "final_rgb.png",
        sample_dir / "final_depth.npy",
        sample_dir / "final_mask.png",
        sample_dir / "final_overlay.png",
        sample_dir / "best_restored_rgb.png",
        sample_dir / "best_restored_depth.npy",
        sample_dir / "best_restored_mask.png",
        sample_dir / "best_restored_overlay.png",
    )
    if not all(path.exists() for path in required):
        return False
    try:
        summary = json.loads(required[0].read_text(encoding="utf-8"))
    except Exception:
        return False
    provenance = summary.get("geometric_handoff_provenance") or {}
    return bool(
        legitimate_terminal(summary)
        and summary.get("original_state_restoration_succeeded") is True
        and provenance.get("geometric_pose_reached") is True
        and provenance.get("geometric_initializer_mode")
        == "reuse_existing"
    )


def configure_frozen_runtime(sample: str) -> None:
    convergence.SAMPLE_ID = sample
    convergence.shadow.SAMPLE_ID = sample
    convergence.MAX_CONTROLLER_UPDATES = MAX_CONTROLLER_UPDATES
    convergence.MAX_OBSERVATIONS = MAX_OBSERVATIONS
    convergence.HARD_LIMIT_STOP_REASON = HARD_LIMIT_STOP_REASON
    if convergence.MAX_OBSERVATIONS != convergence.MAX_CONTROLLER_UPDATES + 1:
        raise RuntimeError("terminal observation bound is inconsistent")


class MappingCollector:
    def __init__(self, hooks: staged.StagedRuntimeHooks) -> None:
        self.hooks = hooks
        self.records: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        mapping = self.hooks.mapping(*args, **kwargs)
        self.records.append(
            {
                "observation_index": len(self.hooks.rows) - 1,
                "mapping": to_jsonable(mapping),
            }
        )
        return mapping


class SettleCollector:
    def __init__(self, original: Callable[..., Any]) -> None:
        self.original = original
        self.records: list[dict[str, Any]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        result = self.original(*args, **kwargs)
        label = str(args[3] if len(args) > 3 else kwargs.get("label", ""))
        target = np.asarray(args[2], dtype=float).reshape(-1)[:6]
        robot = args[1]
        actual = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)[
            :6
        ]
        error = actual - target
        self.records.append(
            {
                "label": label,
                "target_q": target.tolist(),
                "actual_q": actual.tolist(),
                "joint_error": error.tolist(),
                "joint_error_norm": float(np.linalg.norm(error)),
                "result": to_jsonable(result),
            }
        )
        return result


def find_handoff_settle(
    records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    return next(
        (
            record
            for record in records
            if str(record.get("label", "")).endswith(
                "geometric_handoff"
            )
        ),
        None,
    )


def source_iteration_rows(sample_dir: Path) -> list[dict[str, Any]]:
    path = sample_dir / "convergence_iteration_log.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def row_iteration(row: Mapping[str, Any]) -> int:
    return int(float(row.get("observation_index", -1)))


def strict_pass(row: Mapping[str, Any]) -> bool:
    return csv_bool(
        row.get("all_active_convergence_criteria_passed")
    ) is True


def classify_capture_reasons(
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> dict[int, list[str]]:
    reasons: dict[int, list[str]] = {
        value: ["scheduled_every_10"] for value in EVIDENCE_SCHEDULE
    }
    valid = [row for row in rows if row_iteration(row) >= 0]
    passing = [row for row in valid if strict_pass(row)]
    if passing:
        reasons.setdefault(row_iteration(passing[0]), []).append(
            "first_strict_threshold_pass"
        )
    convergence_iteration = summary.get("convergence_iteration")
    if convergence_iteration is not None:
        reasons.setdefault(int(convergence_iteration), []).append(
            "confirmed_strict_convergence"
        )
    if valid:
        reasons.setdefault(row_iteration(valid[-1]), []).append(
            "final_observation"
        )
    best = summary.get("best_iteration_index")
    if best is not None:
        reasons.setdefault(int(best), []).append(
            "best_state_before_restoration"
        )
    return reasons


def copy_path(source: Path, destination: Path) -> None:
    if not source.exists():
        return
    if source.is_dir():
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def preserve_iteration_evidence(
    sample_dir: Path,
    iteration: int,
) -> bool:
    prefix = f"iteration_{iteration:03d}"
    label = f"moment_convergence_iter_{iteration:03d}"
    copied = False
    for suffix in ("rgb.png", "depth.npy", "mask.png", "overlay.png"):
        destination = sample_dir / f"{prefix}_{suffix}"
        if destination.exists():
            copied = True
            continue
        source = sample_dir / f"{label}_{suffix}"
        if source.exists():
            copy_path(source, destination)
            copied = True
    extractor_source = sample_dir / f"{label}_extractor_outputs"
    extractor_destination = sample_dir / f"{prefix}_extractor_outputs"
    if extractor_source.exists() and not extractor_destination.exists():
        copy_path(extractor_source, extractor_destination)
        copied = True
    return copied


def alias_evidence(
    sample_dir: Path,
    iteration: int,
    alias: str,
) -> None:
    prefix = f"iteration_{iteration:03d}"
    for suffix in ("rgb.png", "depth.npy", "mask.png", "overlay.png"):
        copy_path(
            sample_dir / f"{prefix}_{suffix}",
            sample_dir / f"{alias}_{suffix}",
        )
    copy_path(
        sample_dir / f"{prefix}_extractor_outputs",
        sample_dir / f"{alias}_extractor_outputs",
    )


def cleanup_unscheduled_full_artifacts(
    sample_dir: Path,
    keep_iterations: Iterable[int],
) -> None:
    keep = set(int(value) for value in keep_iterations)
    for path in sample_dir.glob("moment_convergence_iter_*"):
        stem = path.name.split("_")
        try:
            iteration = int(stem[3])
        except (IndexError, ValueError):
            continue
        if iteration not in keep:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for path in sample_dir.glob("iteration_*"):
        stem = path.name.split("_")
        try:
            iteration = int(stem[1])
        except (IndexError, ValueError):
            continue
        if iteration not in keep:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def observation_record(
    sample: str,
    row: Mapping[str, Any],
    *,
    capture_reasons: Sequence[str],
    best_iteration: int | None,
) -> dict[str, Any]:
    current = parse_jsonish(row.get("current_features"), [math.nan] * 4)
    desired = parse_jsonish(row.get("desired_features"), [math.nan] * 4)
    error = parse_jsonish(row.get("feature_error"), [math.nan] * 4)
    active = parse_jsonish(row.get("active_feature_mask"), [True] * 4)
    iteration = row_iteration(row)
    area = safe_float(row.get("raw_area_px"))
    desired_area = safe_float(row.get("desired_raw_area_px"))
    return {
        "sample_id": sample,
        "observation_iteration": iteration,
        "controller_updates_applied": int(
            safe_float(row.get("controller_updates_completed"), 0)
        ),
        "elapsed_runtime_seconds": safe_float(
            row.get("elapsed_runtime_seconds")
        ),
        "capture_saved": bool(capture_reasons),
        "capture_reason": ",".join(capture_reasons),
        "extraction_valid": csv_bool(row.get("capture_valid")),
        "depth_valid": safe_float(row.get("depth_valid_fraction")) >= 0.90,
        "geometry_valid": math.isfinite(
            safe_float(row.get("interaction_condition"))
        ),
        "safety_valid": csv_bool(row.get("safety_result")),
        "cx": safe_float(row.get("centroid_error_u_px"))
        + safe_float(row.get("desired_centroid_u_px"), 636.87774658),
        "cy": safe_float(row.get("centroid_error_v_px"))
        + safe_float(row.get("desired_centroid_v_px"), 366.11541748),
        "desired_cx": safe_float(
            row.get("desired_centroid_u_px"), 636.87774658
        ),
        "desired_cy": safe_float(
            row.get("desired_centroid_v_px"), 366.11541748
        ),
        "xg": current[0] if len(current) > 0 else math.nan,
        "yg": current[1] if len(current) > 1 else math.nan,
        "desired_xg": desired[0] if len(desired) > 0 else math.nan,
        "desired_yg": desired[1] if len(desired) > 1 else math.nan,
        "error_xg": error[0] if len(error) > 0 else math.nan,
        "error_yg": error[1] if len(error) > 1 else math.nan,
        "centroid_error_px": safe_float(
            row.get("centroid_error_norm_px")
        ),
        "area": area,
        "desired_area": desired_area,
        "area_error": area - desired_area,
        "area_error_percent": safe_float(
            row.get("relative_raw_area_error_percent")
        ),
        "rho": safe_float(row.get("rho")),
        "desired_rho": safe_float(row.get("rho_desired")),
        "rho_error": safe_float(row.get("signed_rho_error")),
        "theta_deg": safe_float(row.get("current_principal_angle_deg")),
        "desired_theta_deg": safe_float(
            row.get("desired_principal_angle_deg")
        ),
        "wrapped_theta_error_deg": safe_float(
            row.get("wrapped_c2_yaw_error_deg")
        ),
        "orientation_reliable": bool(
            len(active) > 3 and bool(active[3])
        ),
        "orientation_reliability_value": (
            1.0 if len(active) > 3 and bool(active[3]) else 0.0
        ),
        "active_feature_count": int(sum(bool(value) for value in active)),
        "active_feature_names": json.dumps(
            [
                name
                for name, enabled in zip(FEATURE_ORDER, active)
                if enabled
            ],
            separators=(",", ":"),
        ),
        "active_interaction_rank": int(
            safe_float(row.get("interaction_rank"), 0)
        ),
        "active_interaction_condition": safe_float(
            row.get("interaction_condition")
        ),
        "weighted_energy": safe_float(
            row.get("weighted_feature_error_norm")
        ),
        "strict_thresholds_satisfied": strict_pass(row),
        "consecutive_strict_pass_count": int(
            safe_float(row.get("consecutive_convergence_count"), 0)
        ),
        "first_threshold_pass": (
            "first_strict_threshold_pass" in capture_reasons
        ),
        "confirmed_convergence": (
            "confirmed_strict_convergence" in capture_reasons
        ),
        "operational_success_at_observation": OPERATIONAL_METRIC_STATUS,
        "best_so_far": (
            best_iteration is not None and iteration == best_iteration
        ),
        "limiting_feature": row.get("limiting_feature", ""),
        "controller_mode": row.get("control_mode", ""),
        "plane_tilt_deg": safe_float(row.get("plane_tilt_deg")),
        "stop_reason_if_terminal": row.get("stop_reason", ""),
    }


def update_records(
    sample: str,
    rows: Sequence[Mapping[str, Any]],
    mappings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_observation = {
        int(item["observation_index"]): item["mapping"]
        for item in mappings
    }
    records: list[dict[str, Any]] = []
    for row in rows:
        iteration = row_iteration(row)
        mapping = by_observation.get(iteration)
        if mapping is None:
            continue
        applied = csv_bool(row.get("update_applied_from_observation")) is True
        raw = parse_jsonish(row.get("raw_dq"), mapping.get("dq_raw"))
        dq = parse_jsonish(
            row.get("applied_dq"),
            mapping.get("dq_applied", mapping.get("dq_scaled_proposed")),
        )
        target = parse_jsonish(row.get("requested_q_after_update"))
        actual = parse_jsonish(row.get("achieved_q_after_update"))
        error: list[float] | None = None
        if target is not None and actual is not None:
            error = (
                np.asarray(actual, dtype=float) - np.asarray(target, dtype=float)
            ).tolist()
        reason = str(row.get("stop_reason", ""))
        records.append(
            {
                "sample_id": sample,
                "update_index": len(records) + 1,
                "source_observation_iteration": iteration,
                "controller_mode": row.get("control_mode", ""),
                "camera_twist_cv": json.dumps(
                    [
                        safe_float(row.get("camera_vx")),
                        safe_float(row.get("camera_vy")),
                        safe_float(row.get("camera_vz")),
                        0.0,
                        0.0,
                        safe_float(row.get("camera_wz")),
                    ],
                    separators=(",", ":"),
                ),
                "camera_twist_mapped": json.dumps(
                    mapping.get("mapped_camera_twist", []),
                    separators=(",", ":"),
                ),
                "world_twist": json.dumps(
                    mapping.get("commanded_world_twist", []),
                    separators=(",", ":"),
                ),
                "predicted_feature_derivative": row.get(
                    "predicted_feature_derivative", ""
                ),
                "predicted_weighted_energy_derivative": safe_float(
                    row.get("predicted_weighted_energy_derivative")
                ),
                "robot_jacobian_source": "get_ur10_ee_jacobian_ibvs",
                "robot_jacobian_rank": int(
                    safe_float(row.get("robot_jacobian_rank"), 0)
                ),
                "robot_jacobian_condition": safe_float(
                    row.get("robot_jacobian_condition")
                ),
                "dq_raw": json.dumps(raw, separators=(",", ":")),
                "raw_max_abs_dq": safe_float(
                    row.get("raw_dq_max_abs")
                ),
                "uniform_scaling_alpha": safe_float(
                    row.get("uniform_scale_alpha")
                ),
                "dq_applied": json.dumps(dq, separators=(",", ":")),
                "applied_max_abs_dq": safe_float(
                    row.get("applied_dq_max_abs")
                ),
                "command_safe": csv_bool(
                    row.get("staged_pre_application_gate_pass")
                ),
                "command_rejected": not applied,
                "command_rejection_reason": "" if applied else reason,
                "target_joint_positions": json.dumps(
                    target, separators=(",", ":")
                ),
                "actual_joint_positions_after_settle": json.dumps(
                    actual, separators=(",", ":")
                ),
                "joint_position_error": json.dumps(
                    error, separators=(",", ":")
                ),
                "joint_position_error_norm": (
                    float(np.linalg.norm(error))
                    if error is not None
                    else math.nan
                ),
                "update_applied": applied,
            }
        )
    return records


def metric_from_record(record: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if record is None:
        return None
    keys = (
        "observation_iteration",
        "centroid_error_px",
        "area_error_percent",
        "rho_error",
        "wrapped_theta_error_deg",
        "weighted_energy",
        "strict_thresholds_satisfied",
        "operational_success_at_observation",
        "safety_valid",
    )
    return {key: record.get(key) for key in keys}


def best_online_record(
    records: Sequence[Mapping[str, Any]],
    *,
    maximum_updates: int | None = None,
) -> Mapping[str, Any] | None:
    eligible = [
        record
        for record in records
        if record.get("safety_valid") is True
        and math.isfinite(safe_float(record.get("weighted_energy")))
        and (
            maximum_updates is None
            or int(record["controller_updates_applied"]) <= maximum_updates
        )
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda record: (
            safe_float(record.get("weighted_energy")),
            int(record["observation_iteration"]),
        ),
    )


def checkpoint_record(
    records: Sequence[Mapping[str, Any]],
    checkpoint: int,
    *,
    converged_iteration: int | None,
) -> Mapping[str, Any] | None:
    exact = next(
        (
            record
            for record in records
            if int(record["controller_updates_applied"]) == checkpoint
        ),
        None,
    )
    if exact is not None:
        return exact
    if converged_iteration is not None and converged_iteration < checkpoint:
        return next(
            (
                record
                for record in reversed(records)
                if record.get("confirmed_convergence") is True
            ),
            records[-1] if records else None,
        )
    return None


def checkpoint_evaluation(
    records: Sequence[Mapping[str, Any]],
    checkpoint: int | None,
    *,
    converged_iteration: int | None,
) -> dict[str, Any]:
    observation = (
        records[-1]
        if checkpoint is None and records
        else checkpoint_record(
            records,
            int(checkpoint),
            converged_iteration=converged_iteration,
        )
    )
    maximum_updates = (
        None if checkpoint is None else int(checkpoint)
    )
    best = best_online_record(
        records, maximum_updates=maximum_updates
    )
    confirmed = any(
        record.get("confirmed_convergence") is True
        and (
            maximum_updates is None
            or int(record["controller_updates_applied"])
            <= maximum_updates
        )
        for record in records
    )
    return {
        "observation": metric_from_record(observation),
        "strict_instantaneous_success": bool(
            observation
            and observation.get("strict_thresholds_satisfied") is True
        ),
        "confirmed_strict_convergence": confirmed,
        "best_online_strict_success": bool(
            best and best.get("strict_thresholds_satisfied") is True
        ),
        "best_online_iteration": (
            int(best["observation_iteration"]) if best else None
        ),
        "best_online": metric_from_record(best),
        "operational_success_count": None,
        "operational_metric_status": OPERATIONAL_METRIC_STATUS,
    }


def finalize_sample_outputs(
    sample: str,
    sample_dir: Path,
    raw_summary: dict[str, Any],
    mapping_records: Sequence[Mapping[str, Any]],
    handoff: Mapping[str, Any],
    settle_records: Sequence[Mapping[str, Any]],
    started_at: float,
) -> dict[str, Any]:
    rows = source_iteration_rows(sample_dir)
    reasons = classify_capture_reasons(rows, raw_summary)
    for iteration in sorted(reasons):
        preserve_iteration_evidence(sample_dir, iteration)
    best_iteration = raw_summary.get("best_iteration_index")
    observation_records = [
        observation_record(
            sample,
            row,
            capture_reasons=reasons.get(row_iteration(row), []),
            best_iteration=(
                int(best_iteration) if best_iteration is not None else None
            ),
        )
        for row in rows
        if row_iteration(row) >= 0
    ]
    updates = update_records(sample, rows, mapping_records)
    convergence_iteration = raw_summary.get("convergence_iteration")
    final_record = observation_records[-1] if observation_records else None
    best_record = next(
        (
            record
            for record in observation_records
            if best_iteration is not None
            and record["observation_iteration"] == int(best_iteration)
        ),
        None,
    )
    first_pass = next(
        (
            record["observation_iteration"]
            for record in observation_records
            if record["first_threshold_pass"]
        ),
        None,
    )
    final_iteration = (
        int(final_record["observation_iteration"])
        if final_record is not None
        else None
    )
    if final_iteration is not None:
        alias_evidence(sample_dir, final_iteration, "final")
    if best_iteration is not None:
        alias_evidence(sample_dir, int(best_iteration), "best_restored")
    if first_pass is not None:
        alias_evidence(sample_dir, int(first_pass), "first_threshold_pass")
    if convergence_iteration is not None:
        alias_evidence(
            sample_dir,
            int(convergence_iteration),
            "confirmed_convergence",
        )

    handoff_settle = find_handoff_settle(settle_records)
    q_target = handoff.get("q_candidate_arm_rad")
    if isinstance(q_target, str):
        q_target = parse_handoff_q(handoff).tolist()
    handoff_error_norm = (
        safe_float(handoff_settle.get("joint_error_norm"))
        if handoff_settle is not None
        else math.nan
    )
    provenance = {
        "geometric_initializer_mode": "reuse_existing",
        "geometric_output_directory": handoff["output_directory"],
        "geometric_pose_source_file": handoff["pose_source_file"],
        "geometric_sample_id": sample,
        "geometric_pose_target_q": q_target,
        "geometric_pose_actual_q": (
            handoff_settle.get("actual_q")
            if handoff_settle is not None
            else None
        ),
        "geometric_pose_joint_error": (
            handoff_settle.get("joint_error")
            if handoff_settle is not None
            else None
        ),
        "geometric_pose_joint_error_norm": handoff_error_norm,
        "geometric_pose_reached": bool(
            math.isfinite(handoff_error_norm)
            and handoff_error_norm <= HANDOFF_JOINT_TOLERANCE_RAD
        ),
        "geometric_pose_validation_tolerance": (
            HANDOFF_JOINT_TOLERANCE_RAD
        ),
        "ibvs_initial_observation_iteration": 0,
    }
    stop_reason = str(raw_summary.get("stop_reason", "unknown"))
    at_cap = stop_reason == HARD_LIMIT_STOP_REASON
    if at_cap:
        stop_reason = NOT_CONVERGED_AT_CAP
    strict_final = bool(
        final_record
        and final_record["strict_thresholds_satisfied"]
        and safe_float(
            final_record["consecutive_strict_pass_count"], 0
        )
        >= PERSISTENCE_COUNT
    )
    strict_best = bool(
        best_record and best_record["strict_thresholds_satisfied"]
    )
    checkpoint_evaluations = {
        str(value): checkpoint_evaluation(
            observation_records,
            value,
            converged_iteration=(
                int(convergence_iteration)
                if convergence_iteration is not None
                else None
            ),
        )
        for value in CHECKPOINTS
    }
    final_evaluation = checkpoint_evaluation(
        observation_records,
        None,
        converged_iteration=(
            int(convergence_iteration)
            if convergence_iteration is not None
            else None
        ),
    )
    summary = {
        **raw_summary,
        "sample_id": sample,
        "status": (
            "completed"
            if raw_summary.get(
                "original_current_restoration_succeeded", False
            )
            else "failed_restoration"
        ),
        "stop_reason": stop_reason,
        "controller_updates_applied": len(
            [record for record in updates if record["update_applied"]]
        ),
        "trajectory_observation_count": len(observation_records),
        "first_threshold_pass_iteration": first_pass,
        "confirmed_convergence_iteration": convergence_iteration,
        "best_iteration": best_iteration,
        "final_iteration": final_iteration,
        "strict_success_final": strict_final,
        "strict_success_best": strict_best,
        "best_online_strict_success": final_evaluation[
            "best_online_strict_success"
        ],
        "operational_success_final": OPERATIONAL_METRIC_STATUS,
        "operational_success_best": OPERATIONAL_METRIC_STATUS,
        "operational_success_status": OPERATIONAL_METRIC_STATUS,
        "not_converged_within_150_updates": at_cap,
        "unresolved_at_cap": at_cap,
        "plateau_detected": "stagnation" in stop_reason,
        "divergence_detected": (
            "divergence" in stop_reason
            or "weighted_error_increases" in stop_reason
        ),
        "extraction_failure": "extraction" in stop_reason,
        "depth_failure": "depth" in stop_reason,
        "geometry_failure": "geometry" in stop_reason,
        "safety_failure": "safety" in stop_reason,
        "exception_failure": "exception" in stop_reason,
        "limiting_feature_final": (
            final_record.get("limiting_feature")
            if final_record is not None
            else None
        ),
        "limiting_feature_best": (
            best_record.get("limiting_feature")
            if best_record is not None
            else None
        ),
        "initial": metric_from_record(
            observation_records[0] if observation_records else None
        ),
        "checkpoints": checkpoint_evaluations,
        "final": metric_from_record(final_record),
        "final_evaluation": final_evaluation,
        "best": metric_from_record(best_record),
        "initial_weighted_energy": (
            observation_records[0]["weighted_energy"]
            if observation_records
            else None
        ),
        "final_weighted_energy": (
            final_record["weighted_energy"] if final_record else None
        ),
        "best_weighted_energy": (
            best_record["weighted_energy"] if best_record else None
        ),
        "geometric_handoff_provenance": provenance,
        "best_state_restoration_attempted": best_iteration is not None,
        "best_state_restoration_succeeded": bool(
            raw_summary.get("best_state_restoration_succeeded", False)
        ),
        "original_state_restoration_attempted": True,
        "original_state_restoration_succeeded": bool(
            raw_summary.get(
                "original_current_restoration_succeeded", False
            )
        ),
        "runtime_seconds": time.perf_counter() - started_at,
        "best_restored_evidence_note": (
            "The frozen convergence engine restores the best q before the "
            "original q. Its saved best online observation is copied as "
            "best_restored evidence; no extra controller update is applied."
        ),
    }
    atomic_write_csv(
        sample_dir / "trajectory_observations.csv",
        observation_records,
        OBSERVATION_FIELDS,
    )
    atomic_write_csv(
        sample_dir / "trajectory_updates.csv",
        updates,
        UPDATE_FIELDS,
    )
    atomic_write_json(sample_dir / "convergence_summary.json", summary)
    atomic_write_json(
        sample_dir / "sample_manifest.json",
        {
            "sample_id": sample,
            "created_at": utc_now(),
            "handoff": provenance,
            "frozen_configuration": frozen_configuration(),
            "evidence_reasons": reasons,
            "output_directory": str(sample_dir),
        },
    )
    cleanup_unscheduled_full_artifacts(sample_dir, reasons)
    return summary


def failure_summary(
    sample: str,
    sample_dir: Path,
    handoff: Mapping[str, Any] | None,
    exc: BaseException,
    *,
    original_restoration_succeeded: bool,
) -> dict[str, Any]:
    summary = {
        "sample_id": sample,
        "status": "failed",
        "stop_reason": "exception",
        "exception_failure": True,
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc(),
        "controller_updates_applied": 0,
        "trajectory_observation_count": 0,
        "geometric_handoff_provenance": handoff,
        "original_state_restoration_attempted": True,
        "original_state_restoration_succeeded": (
            original_restoration_succeeded
        ),
    }
    sample_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(sample_dir / "convergence_summary.json", summary)
    atomic_write_csv(
        sample_dir / "trajectory_observations.csv", [], OBSERVATION_FIELDS
    )
    atomic_write_csv(
        sample_dir / "trajectory_updates.csv", [], UPDATE_FIELDS
    )
    atomic_write_json(
        sample_dir / "sample_manifest.json",
        {"sample_id": sample, "failure": summary},
    )
    return summary


def aggregate_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    checkpoints = summary.get("checkpoints") or {}
    initial = summary.get("initial") or {}
    final = summary.get("final") or {}
    best = summary.get("best") or {}
    provenance = summary.get("geometric_handoff_provenance") or {}
    row = {
        "sample_id": summary.get("sample_id"),
        "completion_status": summary.get("status"),
        "handoff_validity": provenance.get("geometric_pose_reached"),
        "stop_reason": summary.get("stop_reason"),
        "updates_applied": summary.get("controller_updates_applied"),
        "observations": summary.get("trajectory_observation_count"),
        "first_threshold_pass": summary.get(
            "first_threshold_pass_iteration"
        ),
        "confirmed_convergence_iteration": summary.get(
            "confirmed_convergence_iteration"
        ),
        "best_iteration": summary.get("best_iteration"),
        "strict_success_at_60": (checkpoints.get("60") or {}).get(
            "strict_instantaneous_success"
        ),
        "confirmed_strict_convergence_at_60": (
            checkpoints.get("60") or {}
        ).get("confirmed_strict_convergence"),
        "best_online_strict_success_at_60": (
            checkpoints.get("60") or {}
        ).get("best_online_strict_success"),
        "operational_success_at_60": OPERATIONAL_METRIC_STATUS,
        "strict_success_at_120": (checkpoints.get("120") or {}).get(
            "strict_instantaneous_success"
        ),
        "confirmed_strict_convergence_at_120": (
            checkpoints.get("120") or {}
        ).get("confirmed_strict_convergence"),
        "best_online_strict_success_at_120": (
            checkpoints.get("120") or {}
        ).get("best_online_strict_success"),
        "operational_success_at_120": OPERATIONAL_METRIC_STATUS,
        "strict_success_at_final": (
            summary.get("final_evaluation") or {}
        ).get("strict_instantaneous_success"),
        "confirmed_strict_convergence_at_final": (
            summary.get("final_evaluation") or {}
        ).get("confirmed_strict_convergence"),
        "best_online_strict_success_at_final": (
            summary.get("final_evaluation") or {}
        ).get("best_online_strict_success"),
        "operational_success_at_final": OPERATIONAL_METRIC_STATUS,
        "operational_metric_status": OPERATIONAL_METRIC_STATUS,
        "unresolved_at_cap": summary.get("unresolved_at_cap"),
        "initial_errors": json.dumps(initial, separators=(",", ":")),
        "checkpoint_errors": json.dumps(
            checkpoints, separators=(",", ":")
        ),
        "final_errors": json.dumps(final, separators=(",", ":")),
        "best_errors": json.dumps(best, separators=(",", ":")),
        "restoration_status": summary.get(
            "original_state_restoration_succeeded"
        ),
        "failure_classification": (
            summary.get("stop_reason")
            if summary.get("status") != "completed"
            else ""
        ),
    }
    return row


def finite_median(values: Iterable[Any]) -> float:
    finite = np.asarray(
        [
            value
            for value in (safe_float(item) for item in values)
            if math.isfinite(value)
        ],
        dtype=float,
    )
    return float(np.median(finite)) if finite.size else math.nan


def point_statistics(
    summaries: Sequence[Mapping[str, Any]],
    checkpoint: int | None,
) -> dict[str, Any]:
    metrics: list[Mapping[str, Any]] = []
    evaluations: list[Mapping[str, Any]] = []
    for summary in summaries:
        if checkpoint is None:
            evaluation = summary.get("final_evaluation")
        else:
            evaluation = (summary.get("checkpoints") or {}).get(
                str(checkpoint)
            )
        metric = (
            evaluation.get("observation")
            if isinstance(evaluation, Mapping)
            else None
        )
        if metric:
            metrics.append(metric)
            evaluations.append(evaluation)
    return {
        "samples_with_available_checkpoint": len(metrics),
        "strict_instantaneous_success_count": sum(
            bool(evaluation.get("strict_instantaneous_success"))
            for evaluation in evaluations
        ),
        "confirmed_strict_convergence_count": sum(
            bool(evaluation.get("confirmed_strict_convergence"))
            for evaluation in evaluations
        ),
        "best_online_strict_success_count": sum(
            bool(evaluation.get("best_online_strict_success"))
            for evaluation in evaluations
        ),
        "operational_success_count": None,
        "operational_metric_status": OPERATIONAL_METRIC_STATUS,
        "unresolved": sum(
            bool(summary.get("unresolved_at_cap"))
            for summary in summaries
        ),
        "plateau": sum(
            bool(summary.get("plateau_detected"))
            for summary in summaries
        ),
        "divergence": sum(
            bool(summary.get("divergence_detected"))
            for summary in summaries
        ),
        "extraction_failures": sum(
            bool(summary.get("extraction_failure"))
            for summary in summaries
        ),
        "depth_failures": sum(
            bool(summary.get("depth_failure"))
            for summary in summaries
        ),
        "geometry_failures": sum(
            bool(summary.get("geometry_failure"))
            for summary in summaries
        ),
        "safety_failures": sum(
            bool(summary.get("safety_failure"))
            for summary in summaries
        ),
        "exceptions": sum(
            bool(summary.get("exception_failure"))
            for summary in summaries
        ),
        "missing_handoffs": sum(
            summary.get("stop_reason")
            == "missing_or_invalid_geometric_handoff"
            for summary in summaries
        ),
        "median_centroid_error": finite_median(
            metric.get("centroid_error_px") for metric in metrics
        ),
        "median_absolute_area_error_percent": finite_median(
            abs(safe_float(metric.get("area_error_percent")))
            for metric in metrics
        ),
        "median_absolute_rho_error": finite_median(
            abs(safe_float(metric.get("rho_error")))
            for metric in metrics
        ),
        "median_absolute_yaw_error": finite_median(
            abs(safe_float(metric.get("wrapped_theta_error_deg")))
            for metric in metrics
        ),
        "median_weighted_energy": finite_median(
            metric.get("weighted_energy") for metric in metrics
        ),
    }


def load_corner_baseline() -> dict[str, Any]:
    strict_final = 0
    best_online = 0
    found = 0
    for sid in SAMPLE_IDS:
        path = (
            DATASET_B_OUTPUTS
            / CORNER_OUTPUT_RULE.format(sample_id=sid)
            / "analytical_goal_feature_comparison.json"
        )
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        found += 1
        threshold = float(payload["stop_rmse"])
        best = payload.get("best_online") or {}
        final = payload.get("final_recapture") or {}
        safety = payload.get("best_online_visibility_depth_safety_ok") is True
        best_online += bool(
            safe_float(best.get("analytical_corner_rmse_norm")) < threshold
            and safety
        )
        strict_final += bool(
            safe_float(final.get("analytical_corner_rmse_norm")) < threshold
            and bool(final.get("visibility_depth_safety_ok", safety))
        )
    consistency = {
        "found": found,
        "loaded_strict_final": strict_final,
        "loaded_best_online": best_online,
        "expected_strict_final": EXPECTED_CORNER_COUNTS["strict_final"],
        "expected_best_online": EXPECTED_CORNER_COUNTS["best_online"],
        "strict_final_consistent": (
            found == 50
            and strict_final == EXPECTED_CORNER_COUNTS["strict_final"]
        ),
        "best_online_consistent": (
            found == 50
            and best_online == EXPECTED_CORNER_COUNTS["best_online"]
        ),
        "manual_review_reference": {
            "operational_success_count": EXPECTED_CORNER_COUNTS[
                "operational"
            ],
            "source": str(CORNER_PROGRESS_SOURCE),
            "operational_failures": list(
                EXPECTED_CORNER_OPERATIONAL_FAILURES
            ),
            "automated_comparison_eligible": False,
        },
        "operational_machine_aggregate_available": False,
    }
    consistency["conflict"] = not (
        consistency["strict_final_consistent"]
        and consistency["best_online_consistent"]
    )
    return consistency


def rebuild_aggregates(
    output_root: Path,
    inventory: Mapping[str, Any],
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    incomplete: list[str] = []
    failed: list[str] = []
    completed: list[str] = []
    for sid in SAMPLE_IDS:
        sample_dir = output_root / sid
        path = sample_dir / "convergence_summary.json"
        if not path.is_file():
            incomplete.append(sid)
            continue
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            incomplete.append(sid)
            continue
        summaries.append(summary)
        if sample_is_complete(sample_dir):
            completed.append(sid)
        else:
            incomplete.append(sid)
        if summary.get("status") not in {"completed", "converged"}:
            failed.append(sid)

    rows = [aggregate_row(summary) for summary in summaries]
    fields = tuple(rows[0].keys()) if rows else (
        "sample_id",
        "completion_status",
    )
    atomic_write_csv(output_root / "aggregate_results.csv", rows, fields)
    converged_iterations = [
        int(summary["confirmed_convergence_iteration"])
        for summary in summaries
        if summary.get("confirmed_convergence_iteration") is not None
    ]
    corner = load_corner_baseline()
    at_60 = point_statistics(summaries, 60)
    at_120 = point_statistics(summaries, 120)
    final = point_statistics(summaries, None)
    summary = {
        "created_at": utc_now(),
        "completed_samples": len(completed),
        "incomplete_samples": len(set(incomplete)),
        "failed_samples": len(set(failed)),
        "checkpoint_60": at_60,
        "checkpoint_120": at_120,
        "final_up_to_150": {
            **final,
            "median_confirmed_convergence_iteration": finite_median(
                converged_iterations
            ),
            "mean_confirmed_convergence_iteration": (
                float(np.mean(converged_iterations))
                if converged_iterations
                else math.nan
            ),
            "min_confirmed_convergence_iteration": (
                min(converged_iterations) if converged_iterations else None
            ),
            "max_confirmed_convergence_iteration": (
                max(converged_iterations) if converged_iterations else None
            ),
            "convergence_iteration_distribution": converged_iterations,
            **{
                f"number_converged_by_{limit}": sum(
                    iteration <= limit for iteration in converged_iterations
                )
                for limit in (30, 60, 90, 120, 150)
            },
            "entry_mode_update_statistics": {
                "median": finite_median(
                    summary.get("entry_mode_update_count")
                    for summary in summaries
                )
            },
            "normal_mode_update_statistics": {
                "median": finite_median(
                    summary.get("normal_mode_update_count")
                    for summary in summaries
                )
            },
        },
        "corner_baseline_comparison_at_60": {
            "corner": corner,
            "corner_strict_final_at_frozen_budget": corner[
                "loaded_strict_final"
            ],
            "corner_best_online_strict": corner[
                "loaded_best_online"
            ],
            "moment_strict_instantaneous_at_60": at_60[
                "strict_instantaneous_success_count"
            ],
            "moment_best_online_strict_up_to_60": at_60[
                "best_online_strict_success_count"
            ],
            "moment_operational_success_count": None,
            "moment_operational_metric_status": (
                OPERATIONAL_METRIC_STATUS
            ),
            "strict_final_vs_moment_instantaneous_count_difference": (
                at_60["strict_instantaneous_success_count"]
                - corner["loaded_strict_final"]
            ),
            "operational_comparison_available": False,
        },
        "manual_operational_review": {
            "status": "pending",
            "protocol_file": None,
            "reviewed_samples": 0,
            "success_count": None,
            "failure_count": None,
            "uncertain_count": None,
        },
        "handoff_inventory": {
            "valid_count": inventory["valid_count"],
            "missing_samples": inventory["missing_samples"],
            "invalid_samples": inventory["invalid_samples"],
        },
    }
    atomic_write_json(output_root / "aggregate_summary.json", summary)
    atomic_write_text(
        output_root / "completed_samples.txt",
        "".join(f"{sid}\n" for sid in completed),
    )
    atomic_write_text(
        output_root / "incomplete_samples.txt",
        "".join(f"{sid}\n" for sid in sorted(set(incomplete))),
    )
    atomic_write_text(
        output_root / "failed_samples.txt",
        "".join(f"{sid}\n" for sid in sorted(set(failed))),
    )
    atomic_write_json(
        output_root / "resume_state.json",
        {
            "updated_at": utc_now(),
            "completed": completed,
            "incomplete": sorted(set(incomplete)),
            "failed": sorted(set(failed)),
            "pending": [
                sid
                for sid in SAMPLE_IDS
                if sid not in completed
            ],
        },
    )
    return summary


def print_frozen_configuration() -> None:
    print("[validate] frozen 4-DOF configuration")
    print(json.dumps(frozen_configuration(), indent=2, allow_nan=True))


def print_operational_metric_warning() -> None:
    for line in OPERATIONAL_WARNING_LINES:
        print(f"[validate] WARNING: {line}")


def validate_offline_requirements(
    args: argparse.Namespace,
    inventory: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if tuple(FEATURE_ORDER) != ("xg", "yg", "rho", "theta"):
        errors.append("frozen feature order mismatch")
    if MAX_CONTROLLER_UPDATES != 150 or MAX_OBSERVATIONS != 151:
        errors.append("150/151 bounds mismatch")
    if EVIDENCE_SCHEDULE != tuple(range(0, 151, 10)):
        errors.append("evidence schedule mismatch")
    if not inventory["all_valid"]:
        errors.append(
            f"handoff inventory is {inventory['valid_count']}/"
            f"{inventory['requested_count']}"
        )
    corner = load_corner_baseline()
    if corner["conflict"]:
        errors.append(
            "loaded frozen corner strict/best-online values conflict with "
            "the expected 23/50 and 35/50 baseline"
        )
    if args.isaac_execution_mode not in {"headless", "gui"}:
        errors.append("invalid Isaac execution mode")
    return errors


def prepare_sample_args(
    sample: str,
    sample_dir: Path,
    geometric_dir: Path,
    output_dir: Path,
) -> SimpleNamespace:
    return SimpleNamespace(
        sample_id=sample,
        sample_dir=sample_dir,
        geometric_output_dir=geometric_dir,
        output_dir=output_dir,
        reuse_existing_geometric=True,
        max_joint_step_rad=MAX_JOINT_STEP_RAD,
        stagnation_window=convergence.STAGNATION_WINDOW_DEFAULT,
        stagnation_relative_improvement=(
            convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT
        ),
        stagnation_absolute_improvement=(
            convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT
        ),
    )


def run_one_sample(
    sample: str,
    output_root: Path,
    handoff_record: Mapping[str, Any],
    geometry: Any,
) -> dict[str, Any]:
    started_at = time.perf_counter()
    sample_dir = output_root / sample
    selected_json = Path(handoff_record["pose_source_file"])
    configure_frozen_runtime(sample)
    args = prepare_sample_args(
        sample,
        DATASET_ROOT / sample,
        selected_json.parent,
        sample_dir,
    )
    selected.validate_dataset_b_sample(sample, args.sample_dir)

    hooks = staged.StagedRuntimeHooks()
    hooks.install()
    collector = MappingCollector(hooks)
    convergence.shadow.command_mapping_diagnostics = collector
    settle = SettleCollector(geometry.replay.settle_to_joint_pose)
    geometry.replay.settle_to_joint_pose = settle
    try:
        raw_summary, _return_code = convergence.run_live_convergence(
            args, selected_json
        )
        raw_summary = staged.augment_summary(args, raw_summary)
        return finalize_sample_outputs(
            sample,
            sample_dir,
            raw_summary,
            collector.records,
            handoff_record,
            settle.records,
            started_at,
        )
    finally:
        geometry.replay.settle_to_joint_pose = settle.original
        hooks.restore()


def run_live_batch(
    args: argparse.Namespace,
    inventory: Mapping[str, Any],
) -> int:
    args.output_root.mkdir(parents=True, exist_ok=True)
    app_override = extended180.SimulationAppModeOverride(
        args.isaac_execution_mode
    )
    app_override.install()
    geometry: Any | None = None
    records = {
        record["sample_id"]: record for record in inventory["records"]
    }
    try:
        geometry = importlib.import_module(GEOMETRY_MODULE_NAME)
        if app_override.construction_count != 1:
            raise RuntimeError(
                "Expected exactly one inherited SimulationApp construction, "
                f"got {app_override.construction_count}"
            )
        completed_before = sum(
            sample_is_complete(args.output_root / sid)
            for sid in args.samples
        )
        print(
            f"[batch] samples={len(args.samples)} "
            f"complete_before={completed_before} "
            f"pending={len(args.samples) - completed_before}"
        )
        for sid in args.samples:
            sample_dir = args.output_root / sid
            if sid in args.overwrite_sample and sample_dir.exists():
                shutil.rmtree(sample_dir)
            if sample_is_complete(sample_dir):
                print(f"[{sid}] skipped complete")
                rebuild_aggregates(args.output_root, inventory)
                continue
            record = records[sid]
            if not record["valid"]:
                exc = RuntimeError(
                    "missing_or_invalid_geometric_handoff: "
                    f"{record.get('error')}"
                )
                failure_summary(
                    sid,
                    sample_dir,
                    record,
                    exc,
                    original_restoration_succeeded=False,
                )
                rebuild_aggregates(args.output_root, inventory)
                continue
            if sample_dir.exists():
                shutil.rmtree(sample_dir)
            print(f"[{sid}] starting frozen 4-DOF evaluation")
            try:
                run_one_sample(sid, args.output_root, record, geometry)
            except BaseException as exc:
                print(
                    f"[{sid}] ERROR {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                traceback.print_exc()
                failure_summary(
                    sid,
                    sample_dir,
                    record,
                    exc,
                    original_restoration_succeeded=False,
                )
            rebuild_aggregates(args.output_root, inventory)
        return 0
    finally:
        if geometry is not None:
            geometry.base.simulation_app.close()
        app_override.restore()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_root.mkdir(parents=True, exist_ok=True)
    inventory = inventory_handoffs(args.samples)
    atomic_write_json(
        args.output_root / "geometric_handoff_inventory.json", inventory
    )
    atomic_write_json(
        args.output_root / "run_manifest.json", build_run_manifest(args)
    )
    print_inventory(inventory)
    if args.inventory_only:
        return 0 if inventory["all_valid"] else 2
    if args.validate_only:
        print_frozen_configuration()
        print_operational_metric_warning()
        errors = validate_offline_requirements(args, inventory)
        for error in errors:
            print(f"[validate] ERROR: {error}", file=sys.stderr)
        return 0 if not errors else 2
    if not inventory["all_valid"]:
        print(
            "[batch] invalid handoffs will be recorded per sample; "
            "the remaining samples will continue"
        )
    return run_live_batch(args, inventory)


if __name__ == "__main__":
    raise SystemExit(main())
