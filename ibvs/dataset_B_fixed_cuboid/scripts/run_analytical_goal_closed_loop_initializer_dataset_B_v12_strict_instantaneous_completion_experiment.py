#!/usr/bin/env python3
"""Analytical-goal-aware closed-loop coarse initializer for Dataset B.

Purpose
-------
Replace the historical mandatory one-shot geometric H0 stage with a bounded
perception-action-recapture loop that starts directly from the actual dataset
initial state S0.

The analytical pre-grasp goal is generated once from the static task/object
definition and kept fixed throughout the coarse loop. At each actual state Sk:

    recapture RGB-D
    -> estimate top-surface geometry/features
    -> generate bounded local camera candidates
    -> evaluate task residuals relative to the fixed analytical goal
    -> apply hard geometry/IK/locality/visibility gates
    -> Pareto/balanced selection
    -> either hand off (no useful bounded improvement) or execute one move
    -> recapture and repeat

This diagnostic derivative preserves all current v12 mechanisms and changes
exactly one supervisory semantic: hysteretic all-satisfied status is not coarse
completion unless the current raw centroid, area and C2 residuals also satisfy
their existing nominal thresholds.  Residual hysteresis, candidate selection,
hold admissibility, ranking, safety, cycle and handoff behavior remain unchanged.

v10 uses active-residual semantics at every coarse state, including states where
centroid, area and C2 are all active. The historical all-active 2% corner-RMSE
gate remains available as a compatibility diagnostic, but is not a hard v10
active-residual viability requirement. The existing aggregate RMSE growth guard
and lexicographic RMSE tie-breaks remain unchanged.

v11 adds directionally sparse 20/30 mm lateral candidates, structured mixed
translation/yaw candidates, and a far-field cross-residual degradation guard.
The v10 near-goal hold-band contraction path remains unchanged.

v12 does not define a universal readiness score or fitted basin.  Historical
operating regions remain descriptive diagnostics, while actual validated
hybrid outcomes override historical envelope exclusion.

v2 explicitly separates coarse-motion admissibility from controller handoff
readiness. In particular, the historical 'area in handoff range' test is NOT
a coarse-motion validity gate. It reuses the exact
proven candidate prediction, transform, IK, gating, and Pareto helpers from the
validated Sample-47 diagnostic rather than rewriting those interfaces.

Default behavior is prediction-only at S0. Use --execute-closed-loop to permit
bounded coarse moves. The original dataset current joints are restored in
finally.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import numpy as np


THESIS_WS = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
DATASET_A_SCRIPTS = THESIS_WS / "ibvs/dataset_A_v2/scripts"
for import_dir in (THIS_DIR, DATASET_A_SCRIPTS):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

# Reuse validated implementation assets.
import diagnose_sample_0047_controller_aware_handoff_candidates_v1 as core  # noqa: E402
import diagnose_sample_0014_geometric_handoff_c2_yaw_correction_v1 as h1diag  # noqa: E402
import run_geometric_open_loop_initializer_sample_0001 as initializer  # noqa: E402
import run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1 as shadow  # noqa: E402
import analyze_historical_ibvs_handoff_readiness_envelopes as readiness  # noqa: E402
from utils.moment_visual_features import compute_moment_visual_features  # noqa: E402
_PCSEL_PATH = THIS_DIR / "utils" / "v12_prediction_consistency_selector.py"
_PCSEL_SPEC = spec_from_file_location(
    "dataset_b_v12_prediction_consistency_selector",
    _PCSEL_PATH,
)
if _PCSEL_SPEC is None or _PCSEL_SPEC.loader is None:
    raise ImportError(
        f"Could not load v12 prediction-consistency selector from {_PCSEL_PATH}"
    )
pcsel = module_from_spec(_PCSEL_SPEC)
_PCSEL_SPEC.loader.exec_module(pcsel)


_V12_SUPERVISOR_PATH = THIS_DIR / "utils" / "v12_cycle_aware_supervisor.py"
_V12_SUPERVISOR_SPEC = spec_from_file_location(
    "dataset_b_v12_cycle_aware_supervisor",
    _V12_SUPERVISOR_PATH,
)
if _V12_SUPERVISOR_SPEC is None or _V12_SUPERVISOR_SPEC.loader is None:
    raise ImportError(f"Could not load v12 supervisor from {_V12_SUPERVISOR_PATH}")
v12sup = module_from_spec(_V12_SUPERVISOR_SPEC)
_V12_SUPERVISOR_SPEC.loader.exec_module(v12sup)


DATASET_ROOT = THESIS_WS / "dataset/dataset_B_fixed_cuboid_12x5x4"
DEFAULT_OUTPUT_ROOT = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "v12_strict_instantaneous_completion_experiment"
)

EMPIRICAL_HANDOFF_ROWS_CSV = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs"
    / "empirical_ibvs_handoff_operating_region/all_controller_starts.csv"
)
HISTORICAL_READINESS_ROOT = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs/historical_ibvs_handoff_readiness"
)
HISTORICAL_REGION_JSON = {
    "corner": HISTORICAL_READINESS_ROOT / "historical_corner_metric_summary.json",
    "moment": HISTORICAL_READINESS_ROOT / "historical_moment_metric_summary.json",
}
FROZEN_V11_ROOTS = {
    "sample_0002": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_sample0002_diagnostic/sample_0002/closed_loop",
    "sample_0005": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0005/closed_loop",
    "sample_0009": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0009/closed_loop",
    "sample_0011": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0011/closed_loop",
    "sample_0014": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_failure_case_acquisition/sample_0014/closed_loop",
    "sample_0016": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0016/closed_loop",
    "sample_0019": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0019/closed_loop",
    "sample_0024": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0024/closed_loop",
    "sample_0027": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0027/closed_loop",
    "sample_0028": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_10sample_eval/sample_0028/closed_loop",
    "sample_0041": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_failure_case_acquisition/sample_0041/closed_loop",
    "sample_0048": THESIS_WS / "ibvs/dataset_B_fixed_cuboid/outputs/v11_failure_case_acquisition/sample_0048/closed_loop",
}

# Conservative v12 prototype diagnostics.  Existing v11 thresholds below are
# unchanged; these values only define when the new supervisory layer may act.
V12_CYCLE_PERIODS = v12sup.V12_CYCLE_PERIODS
V12_CYCLE_REQUIRED_REPETITIONS = v12sup.V12_CYCLE_REQUIRED_REPETITIONS
V12_CYCLE_MIN_DISTINCT_ACTIONS = v12sup.V12_CYCLE_MIN_DISTINCT_ACTIONS
STAGNATION_WINDOW_ACTIONS = v12sup.STAGNATION_WINDOW_ACTIONS
V12_ORIENTATION_RECOVERY_YAW_MAGNITUDES_DEG = (2.5, 5.0)
V12_RECOVERY_TRANSLATION_SCALES = (0.5, 1.0)

# Keep exactly the validated bounded neighborhood used in the Sample-47 study.
ATOMIC_TRANSLATION_M = 0.01
YAW_SIGN_PROBE_DEG = 5.0
YAW_REDUCTION_MAGNITUDES_DEG = (10.0, 15.0, 20.0)


COARSE_EXCLUDED_RUNTIME_GATES = {
    "predicted_area_in_handoff_range",
}
COARSE_PROGRESS_KEYS = (
    "generated_goal_centroid_error_px",
    "absolute_relative_area_error",
    "absolute_c2_error_deg",
    "ordered_corner_rmse_px",
)

# v5 provisional coarse-task bands. These are intentionally NOT frozen thesis
# thresholds yet; they exist to test the active-residual/hold-band mechanism.
# Units: centroid px, area fraction (0.10 = 10%), C2 degrees.
ACTIVE_RESIDUAL_SPECS = {
    "centroid": {
        "key": "generated_goal_centroid_error_px",
        "satisfied": 10.0,
        "hold": 20.0,
        "meaningful_improvement": 1.0,
    },
    "area": {
        "key": "absolute_relative_area_error",
        "satisfied": 0.10,
        "hold": 0.20,
        "meaningful_improvement": 0.0025,
    },
    "c2": {
        "key": "absolute_c2_error_deg",
        "satisfied": 5.0,
        "hold": 10.0,
        "meaningful_improvement": 0.5,
    },
}
COARSE_MIN_PRIMARY_IMPROVEMENT_COUNT = 4  # retained only in legacy all-active mode
COARSE_MIN_CORNER_RMSE_REDUCTION_FRACTION = 0.02
COARSE_MIN_VISIBILITY_RETENTION_FRACTION = 0.75
ACTIVE_MODE_MAX_CORNER_RMSE_GROWTH_FRACTION = 0.05
# One global far-field trade-off bound. A non-primary active residual may grow
# by at most 25% in normalized severity and may not exceed the current primary
# normalized severity. This prevents dominance inversion without requiring all
# active residuals to improve or introducing a weighted objective.
MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION = 0.25
ADAPTIVE_LATERAL_MAGNITUDES_M = (0.02, 0.03)
CORNER_RMSE_POLICY = {
    "role": "aggregate_guard_and_ranking_diagnostic",
    "hard_2_percent_gate_used_in_active_residual_mode": False,
    "historical_2_percent_gate_retained_as_diagnostic": True,
    "new_rmse_threshold_introduced": False,
    "existing_max_growth_guard_fraction": ACTIVE_MODE_MAX_CORNER_RMSE_GROWTH_FRACTION,
}

# v6: when scale/area remains active, expose larger bounded camera-z candidates.
# The existing geometry/IK/visibility/locality gates remain authoritative.
ADAPTIVE_DEPTH_MAGNITUDES_M = (0.01, 0.02, 0.03, 0.04)
FINE_TRANSLATION_MAGNITUDES_M = (0.005, 0.0025)
FINE_YAW_REDUCTION_MAGNITUDES_DEG = (2.5,)

# v7: same principle already validated for the live camera/EE mount audit.
# Do not relax the historical physical angular tolerance. If the candidate
# camera -> EE -> camera roundtrip relative transform is numerically identity
# in matrix space, treat the roundtrip rotation gate as effectively passing.
CANDIDATE_ROUNDTRIP_IDENTITY_ATOL = 1e-12


def candidate_roundtrip_identity_result(candidate: dict[str, Any]) -> dict[str, Any]:
    """Check whether the candidate camera/EE mount roundtrip is numerically identity.

    The imported historical diagnostic converts relative rotation to an angle and
    compares it to an extremely tight angular threshold. Near identity, floating
    point roundoff can produce a tiny nonzero angle even when the full relative
    transform differs from identity only at machine precision.

    v7 therefore preserves the original diagnostic gate, but adds an effective
    matrix-space acceptance path. This is the same numerical principle already
    used by v4+ for the live mount audit. No physical tolerance is relaxed.
    """
    roundtrip = candidate.get("mount_roundtrip") or {}
    raw_relative = roundtrip.get("source_inverse_times_target")

    result = {
        "available": raw_relative is not None,
        "matrix_identity_pass": False,
        "matrix_identity_atol": CANDIDATE_ROUNDTRIP_IDENTITY_ATOL,
        "relative_rotation_matrix_max_abs_error": None,
        "relative_translation_norm_m": None,
        "historical_rotation_residual_deg": roundtrip.get("rotation_residual_deg"),
    }
    if raw_relative is None:
        return result

    try:
        relative = np.asarray(raw_relative, dtype=float).reshape(4, 4)
    except Exception:
        return result

    relative_R = relative[:3, :3]
    relative_t = relative[:3, 3]
    if not (np.all(np.isfinite(relative_R)) and np.all(np.isfinite(relative_t))):
        return result

    max_r_err = float(np.max(np.abs(relative_R - np.eye(3))))
    t_norm = float(np.linalg.norm(relative_t))
    matrix_pass = bool(
        np.allclose(
            relative_R,
            np.eye(3),
            rtol=0.0,
            atol=CANDIDATE_ROUNDTRIP_IDENTITY_ATOL,
        )
        and t_norm <= CANDIDATE_ROUNDTRIP_IDENTITY_ATOL
    )
    result.update(
        {
            "matrix_identity_pass": matrix_pass,
            "relative_rotation_matrix_max_abs_error": max_r_err,
            "relative_translation_norm_m": t_norm,
        }
    )
    return result


def _base_coarse_motion_gate_result(candidate: dict[str, Any]) -> dict[str, Any]:
    """Evaluate coarse-step admissibility independently of handoff readiness.

    v7 additionally makes the candidate mount-roundtrip rotation test robust to
    the same near-identity floating-point edge case already diagnosed in the live
    camera/EE mount audit.
    """
    if candidate.get("is_h0_reference"):
        return {
            "coarse_motion_valid": False,
            "coarse_motion_validity_gates": {},
            "coarse_motion_failed_gates": ["current_state_reference_not_a_move"],
            "handoff_area_gate_excluded_from_coarse_motion": True,
        }

    runtime = dict(candidate.get("controller_stage_runtime_gates", {}))

    historical_roundtrip_rotation_pass = runtime.get(
        "mount_roundtrip_rotation_numerical"
    )
    roundtrip_identity = candidate_roundtrip_identity_result(candidate)

    effective_roundtrip_rotation_pass = bool(
        historical_roundtrip_rotation_pass
        or roundtrip_identity["matrix_identity_pass"]
    )

    # Keep the historical gate value available, but use the effective gate for
    # coarse-motion validity.
    if "mount_roundtrip_rotation_numerical" in runtime:
        runtime["mount_roundtrip_rotation_numerical"] = (
            effective_roundtrip_rotation_pass
        )

    coarse_gates = {
        key: bool(value)
        for key, value in runtime.items()
        if key not in COARSE_EXCLUDED_RUNTIME_GATES
    }
    failed = [key for key, value in coarse_gates.items() if not value]

    return {
        "coarse_motion_valid": len(failed) == 0,
        "coarse_motion_validity_gates": coarse_gates,
        "coarse_motion_failed_gates": failed,
        "handoff_area_gate_excluded_from_coarse_motion": True,
        "historical_predicted_area_in_handoff_range": (
            candidate.get("controller_stage_runtime_gates", {})
            .get("predicted_area_in_handoff_range")
        ),
        "candidate_mount_roundtrip_policy": {
            "historical_rotation_gate_pass": historical_roundtrip_rotation_pass,
            "matrix_identity_pass": roundtrip_identity["matrix_identity_pass"],
            "effective_rotation_gate_pass": effective_roundtrip_rotation_pass,
            "matrix_identity_atol": CANDIDATE_ROUNDTRIP_IDENTITY_ATOL,
            "relative_rotation_matrix_max_abs_error": roundtrip_identity[
                "relative_rotation_matrix_max_abs_error"
            ],
            "relative_translation_norm_m": roundtrip_identity[
                "relative_translation_norm_m"
            ],
            "historical_rotation_residual_deg": roundtrip_identity[
                "historical_rotation_residual_deg"
            ],
            "physical_tolerance_relaxed": False,
        },
    }


def residual_status(
    reference: dict[str, Any],
    previous_status: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Classify residuals with Schmitt-trigger-style hysteresis.

    Entry into 'satisfied' uses the tighter satisfied threshold.
    Once satisfied, the residual remains satisfied until it exceeds the wider
    hold threshold. This prevents already-solved features from chattering back
    into the active set due to small drift or extraction noise.
    """
    pred = reference["predicted"]
    result = {}
    previous_status = previous_status or {}

    for name, spec in ACTIVE_RESIDUAL_SPECS.items():
        value = float(pred[spec["key"]])
        prev = previous_status.get(name, {})
        prev_state = prev.get("status")

        if prev_state == "satisfied":
            satisfied = value <= float(spec["hold"])
            transition = (
                "remain_satisfied_inside_hold_band"
                if satisfied
                else "reactivate_exceeded_hold_band"
            )
        else:
            satisfied = value <= float(spec["satisfied"])
            transition = (
                "enter_satisfied_band"
                if satisfied
                else "remain_active_outside_satisfied_band"
            )

        result[name] = {
            "key": spec["key"],
            "value": value,
            "status": "satisfied" if satisfied else "active",
            "previous_status": prev_state,
            "transition": transition,
            "satisfied_threshold": float(spec["satisfied"]),
            "hold_threshold": float(spec["hold"]),
            "meaningful_improvement": float(spec["meaningful_improvement"]),
        }
    return result


def strict_instantaneous_completion_diagnostic(
    residual_status_rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare current raw residuals with the existing nominal thresholds."""
    raw_values = {
        "centroid_px": float(residual_status_rows["centroid"]["value"]),
        "area_abs_relative": float(residual_status_rows["area"]["value"]),
        "c2_deg": float(residual_status_rows["c2"]["value"]),
    }
    thresholds = {
        "centroid_px": float(ACTIVE_RESIDUAL_SPECS["centroid"]["satisfied"]),
        "area_abs_relative": float(ACTIVE_RESIDUAL_SPECS["area"]["satisfied"]),
        "c2_deg": float(ACTIVE_RESIDUAL_SPECS["c2"]["satisfied"]),
    }
    raw_passes = {
        "centroid": raw_values["centroid_px"] <= thresholds["centroid_px"],
        "area": raw_values["area_abs_relative"] <= thresholds["area_abs_relative"],
        "c2": raw_values["c2_deg"] <= thresholds["c2_deg"],
    }
    hysteretic_all_satisfied = all(
        row.get("status") == "satisfied" for row in residual_status_rows.values()
    )
    strict_completion = bool(all(raw_passes.values()))
    suppressed = bool(hysteretic_all_satisfied and not strict_completion)
    return {
        "enabled": True,
        "hysteretic_all_satisfied": hysteretic_all_satisfied,
        "raw_thresholds": thresholds,
        "raw_values": raw_values,
        "raw_passes": raw_passes,
        "strict_instantaneous_completion": strict_completion,
        "hysteretic_completion_suppressed": suppressed,
        "suppression_reason": (
            "hysteretic_all_satisfied_but_raw_nominal_thresholds_not_all_met"
            if suppressed
            else "no_hysteretic_completion_suppression"
        ),
        "selector_continued_after_suppression": False,
        "selected_candidate_after_suppression": None,
        "state_label": None,
        "existing_nominal_thresholds_reused": True,
        "residual_hysteresis_modified": False,
        "selection_semantics_modified": False,
        "sample_id_used_for_completion": False,
    }


def evaluate_supervisory_transition_with_strict_completion(
    *,
    sample_id: str,
    action_history: list[dict[str, Any]],
    current_state: dict[str, Any],
    residual_status_rows: dict[str, dict[str, Any]],
    primary_residual: str | None,
    normal_selected_action: Any,
    handoff_support: dict[str, dict[str, Any]],
    completion: dict[str, Any],
) -> dict[str, Any]:
    """Reuse the supervisor, replacing only its coarse-completion predicate."""
    result = v12sup.evaluate_supervisory_transition(
        sample_id=sample_id,
        action_history=action_history,
        current_state=current_state,
        residual_status=residual_status_rows,
        primary_residual=primary_residual,
        normal_selected_action=normal_selected_action,
        handoff_support=handoff_support,
    )
    result["strict_instantaneous_completion_experiment"] = dict(completion)
    if not completion["hysteretic_completion_suppressed"]:
        return result

    cycle = result["cycle"]
    stagnation = result["stagnation"]
    strict_converged = bool(completion["strict_instantaneous_completion"])
    supported = sorted(
        controller
        for controller, row in handoff_support.items()
        if row.get("support_status") == v12sup.HANDOFF_SUPPORTED
    )
    continues = v12sup.cycle_pattern_continues(cycle, normal_selected_action)
    terminal = bool(
        not strict_converged
        and v12sup.normalize_action_label(normal_selected_action) is None
    )
    recovery_type, recovery_evidence = v12sup.classify_recovery_type(
        cycle,
        residual_status_rows,
        primary_residual,
        stagnation,
    )

    if strict_converged:
        decision = "PRESERVE_V11_GEOMETRY_CONVERGED"
        recovery = False
    elif (
        not cycle["cycle_detected"]
        and not stagnation["stagnation_detected"]
        and not terminal
    ):
        decision = "PRESERVE_V11_NO_SUSTAINED_CYCLE"
        recovery = False
    elif supported:
        decision = "HANDOFF_RECOMMENDED"
        recovery = False
    elif cycle["cycle_detected"] and not continues:
        decision = "PRESERVE_V11_CYCLE_ESCAPE_SELECTED"
        recovery = False
    elif (
        terminal
        and not cycle["cycle_detected"]
        and not stagnation["stagnation_detected"]
    ):
        decision = "PRESERVE_V11_TERMINAL_NO_SUPPORTED_HANDOFF"
        recovery = False
    elif recovery_type is None:
        decision = "PRESERVE_V11_NO_EVIDENCE_SUPPORTED_RECOVERY_TYPE"
        recovery = False
    else:
        decision = "RECOVERY_ELIGIBLE"
        recovery = True

    result.update(
        {
            "decision": decision,
            "hysteretic_geometry_converged": result.get("geometry_converged"),
            "geometry_converged": strict_converged,
            "strict_instantaneous_geometry_converged": strict_converged,
            "terminal_condition": terminal,
            "recommended_controllers": supported,
            "normal_selection_continues_cycle": continues,
            "recovery_activated": recovery,
            "recovery_type": recovery_type if recovery else None,
            "recovery_classification": recovery_evidence,
            "supervisor_evidence_signals": [
                name
                for name, present in (
                    ("exact_cycle", cycle["cycle_detected"]),
                    ("residual_stagnation", stagnation["stagnation_detected"]),
                    ("terminal_condition", terminal),
                )
                if present
            ],
        }
    )
    return result


def select_raw_miss_temporary_view(
    *,
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    normal_selection: dict[str, Any],
    completion: dict[str, Any],
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, dict[str, str]],
]:
    """Run the unchanged selector with a decision-local raw-miss status view."""
    actual_status = dict(normal_selection.get("residual_status") or {})
    normal_active = [
        name for name, row in actual_status.items() if row.get("status") == "active"
    ]
    raw_missing = [
        name
        for name in ("centroid", "area", "c2")
        if not completion["raw_passes"][name]
    ]
    raw_passing = [
        name for name in ("centroid", "area", "c2") if name not in raw_missing
    ]
    activated = bool(
        not normal_active
        and completion["hysteretic_all_satisfied"]
        and not completion["strict_instantaneous_completion"]
        and raw_missing
    )
    temporary_previous_status = {
        name: {"status": "active" if name in raw_missing else "satisfied"}
        for name in ("centroid", "area", "c2")
    }
    diagnostic: dict[str, Any] = {
        "activated": activated,
        "state_label": None,
        "normal_hysteretic_active_residuals": normal_active,
        "hysteretic_all_satisfied": completion["hysteretic_all_satisfied"],
        "raw_missing_residuals": raw_missing,
        "raw_passing_residuals": raw_passing,
        "temporary_active_residuals": raw_missing if activated else [],
        "temporary_satisfied_residuals": raw_passing if activated else [],
        "primary_temporary_active_residual": None,
        "viable_candidate_names": [],
        "selected_candidate_name": None,
        "selected_candidate_family": None,
        "selected_candidate_active_improvement": None,
        "selected_candidate_satisfied_residual_holds": None,
        "all_existing_hard_gates_preserved": True,
        "hysteresis_state_mutated": False,
        "new_thresholds_introduced": False,
        "weighted_score_introduced": False,
        "sample_id_used": False,
        "selection_reason": (
            "temporary_raw_miss_view_active"
            if activated
            else "normal_hysteretic_selection_has_precedence_or_raw_complete"
        ),
    }
    if not activated:
        return None, normal_selection, diagnostic, [], temporary_previous_status

    selected, temporary_selection, pareto_rows = select_coarse_progress_candidate(
        candidates,
        reference,
        temporary_previous_status,
    )
    diagnostic.update(
        {
            "primary_temporary_active_residual": temporary_selection.get(
                "primary_active_residual"
            ),
            "viable_candidate_names": list(
                temporary_selection.get("viable_candidate_names") or []
            ),
            "selected_candidate_name": selected["name"] if selected else None,
            "selected_candidate_family": selected.get("family") if selected else None,
        }
    )
    if selected is not None:
        selected_checks = temporary_selection.get("candidate_checks", {}).get(
            selected["name"], {}
        )
        diagnostic["selected_candidate_active_improvement"] = selected_checks.get(
            "active_improvement", {}
        )
        diagnostic["selected_candidate_satisfied_residual_holds"] = (
            selected_checks.get("satisfied_residual_holds", {})
        )
    return (
        selected,
        temporary_selection,
        diagnostic,
        pareto_rows,
        temporary_previous_status,
    )



RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE = (
    "initializer_delta_q_max_abs_within_limit"
)


def coarse_motion_gate_result(
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Ignore only the legacy cumulative-S0 max-abs gate in the live loop."""

    result = _base_coarse_motion_gate_result(candidate)

    failed = list(
        result.get("coarse_motion_failed_gates", [])
    )

    gate_was_present = (
        RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE in failed
    )

    remaining = [
        gate for gate in failed
        if gate != RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE
    ]

    if gate_was_present:
        original_validity_gates = dict(
            result.get("coarse_motion_validity_gates", {})
        )
        result["coarse_motion_failed_gates_original"] = failed
        result["coarse_motion_failed_gates"] = remaining
        result["coarse_motion_valid"] = len(remaining) == 0
        result["coarse_motion_validity_gates_original"] = original_validity_gates
        result["coarse_motion_validity_gates"] = {
            gate: value
            for gate, value in original_validity_gates.items()
            if gate != RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE
        }

        result["receding_horizon_locality_experiment"] = {
            "enabled": True,
            "ignored_gate": RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE,
            "original_failed_gates": failed,
            "remaining_failed_gates": remaining,
            "candidate_restored_to_valid": len(remaining) == 0,
            "all_other_gate_semantics_unchanged": True,
        }

    return result


def canonical_candidate_action_family(candidate: dict[str, Any]) -> str:
    """Derive a cycle/exclusion family from structured candidate metadata."""
    if candidate.get("is_h0_reference"):
        return "reference"

    translation = np.asarray(
        candidate.get("requested_local_camera_translation_m", (0.0, 0.0, 0.0)),
        dtype=float,
    ).reshape(3)
    active_axes = [
        axis
        for axis, value in zip(("x", "y", "z"), translation)
        if not math.isclose(float(value), 0.0, abs_tol=1e-12)
    ]
    rotation = float(candidate.get("requested_optical_z_rotation_deg", 0.0))
    has_rotation = not math.isclose(rotation, 0.0, abs_tol=1e-12)

    if len(active_axes) == 1 and not has_rotation:
        return f"translation_{active_axes[0]}"
    if not active_axes and has_rotation:
        return "yaw"
    if active_axes and not has_rotation:
        return "translation_" + "".join(active_axes)

    structured_family = str(candidate.get("family") or "unclassified")
    return f"mixed:{structured_family}" if has_rotation else structured_family


def candidate_restored_only_by_receding_locality(candidate: dict[str, Any]) -> bool:
    diagnostic = candidate.get("receding_horizon_locality_experiment", {})
    return bool(diagnostic.get("candidate_restored_to_valid", False))


def coarse_task_vector(candidate: dict[str, Any], keys: tuple[str, ...]) -> tuple[float, ...]:
    predicted = candidate["predicted"]
    return tuple(float(predicted[key]) for key in keys)


def coarse_dominates(
    left: dict[str, Any], right: dict[str, Any], keys: tuple[str, ...]
) -> bool:
    lv = coarse_task_vector(left, keys)
    rv = coarse_task_vector(right, keys)
    no_worse = all(a <= b + 1e-12 for a, b in zip(lv, rv))
    strictly_better = any(a < b - 1e-12 for a, b in zip(lv, rv))
    return no_worse and strictly_better


def coarse_pareto_analysis(
    candidates: list[dict[str, Any]],
    *,
    keys: tuple[str, ...],
    include_reference: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    eligible = [c for c in candidates if c.get("coarse_motion_valid", False)]
    comparison = list(eligible)
    if include_reference is not None:
        comparison.append(include_reference)
    rows = []
    for candidate in eligible:
        dominators = [
            other["name"]
            for other in comparison
            if other["name"] != candidate["name"]
            and coarse_dominates(other, candidate, keys)
        ]
        rows.append(
            {
                "candidate_name": candidate["name"],
                "coarse_motion_valid": True,
                "coarse_pareto_nondominated": len(dominators) == 0,
                "coarse_dominated_by": dominators,
            }
        )
    return rows


def select_legacy_all_active_candidate(
    candidates: list[dict[str, Any]], reference: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Preserve v4 behavior while centroid, area and C2 are all still active."""
    keys = tuple(COARSE_PROGRESS_KEYS)
    pareto_rows = coarse_pareto_analysis(candidates, keys=keys)
    ref = reference["predicted"]
    pareto = {row["candidate_name"]: row for row in pareto_rows}
    required_margin = COARSE_MIN_VISIBILITY_RETENTION_FRACTION * float(
        ref["visibility_margin_px"]
    )
    checks = {}
    viable = []
    for candidate in candidates:
        if candidate.get("is_h0_reference"):
            continue
        pred = candidate["predicted"]
        improvements = {
            key: float(pred[key]) < float(ref[key]) - 1e-12
            for key in COARSE_PROGRESS_KEYS
        }
        improvement_count = sum(improvements.values())
        rmse_reduction = (
            float(ref["ordered_corner_rmse_px"])
            - float(pred["ordered_corner_rmse_px"])
        ) / max(float(ref["ordered_corner_rmse_px"]), 1e-12)
        check = {
            "coarse_motion_valid": bool(candidate.get("coarse_motion_valid", False)),
            "coarse_pareto_nondominated": bool(
                pareto.get(candidate["name"], {}).get("coarse_pareto_nondominated", False)
            ),
            "all_four_primary_task_residuals_improve": (
                improvement_count >= COARSE_MIN_PRIMARY_IMPROVEMENT_COUNT
            ),
            "corner_rmse_reduction_at_least_2_percent": (
                rmse_reduction >= COARSE_MIN_CORNER_RMSE_REDUCTION_FRACTION
            ),
            "visibility_retention_pass": (
                float(pred["visibility_margin_px"]) >= required_margin
            ),
        }
        checks[candidate["name"]] = {
            "checks": check,
            "improvement_count": improvement_count,
            "corner_rmse_reduction_fraction": rmse_reduction,
        }
        if all(check.values()):
            viable.append(candidate)

    selected = None
    if viable:
        selected = min(
            viable,
            key=lambda c: (
                float(c["predicted"]["ordered_corner_rmse_px"]),
                float(c["predicted"]["generated_goal_centroid_error_px"]),
                float(c["predicted"]["absolute_c2_error_deg"]),
                float(c["predicted"]["absolute_relative_area_error"]),
                -float(c["predicted"]["visibility_margin_px"]),
                float(c["delta_q_from_h0_norm_rad"]),
                float(c["delta_q_from_h0_max_abs_rad"]),
                c["name"],
            ),
        )
    summary = {
        "policy_mode": "legacy_all_active_v4_compatibility",
        "candidate_checks": checks,
        "viable_candidate_names": [c["name"] for c in viable],
        "selected_candidate_name": selected["name"] if selected else None,
    }
    return selected, summary, pareto_rows


def normalized_active_residual_severities(
    status: dict[str, dict[str, Any]],
    predicted: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Normalize active residuals by their existing satisfied thresholds."""
    severities = {}
    for name, row in status.items():
        if row["status"] != "active":
            continue
        value = float(row["value"])
        if predicted is not None:
            value = float(predicted[row["key"]])
        severities[name] = value / max(
            float(row["satisfied_threshold"]), 1e-12
        )
    return severities


def yaw_sign_probe_role(
    candidate: dict[str, Any],
    *,
    reference_c2_deg: float,
    primary_active_residual: str,
    meaningful_c2_improvement_deg: float,
    far_field_policy_active: bool,
) -> dict[str, Any]:
    """Classify ±5 degree probes without allowing worsening repeated actions."""
    if candidate.get("family") != "optical_z_sign_probe":
        return {
            "yaw_sign_probe_role": "not_applicable",
            "yaw_sign_probe_worsened_c2": False,
            "yaw_sign_probe_execution_pass": True,
        }

    predicted_c2 = float(candidate["predicted"]["absolute_c2_error_deg"])
    worsened = predicted_c2 > reference_c2_deg + 1e-12
    improves_meaningfully = (
        reference_c2_deg - predicted_c2
        >= meaningful_c2_improvement_deg
    )

    # Preserve v10's near-goal candidate viability exactly. In the far field,
    # probes are executable only when C2 is primary and the probe itself makes
    # meaningful C2 progress. Otherwise they are direction diagnostics only.
    if not far_field_policy_active:
        role = "executable_under_unchanged_near_goal_v10_policy"
        execution_pass = True
    elif worsened:
        role = "rejected_because_it_worsened_c2"
        execution_pass = False
    elif primary_active_residual == "c2" and improves_meaningfully:
        role = "executable"
        execution_pass = True
    else:
        role = "diagnostic_only"
        execution_pass = False
    return {
        "yaw_sign_probe_role": role,
        "yaw_sign_probe_worsened_c2": worsened,
        "yaw_sign_probe_execution_pass": execution_pass,
    }


def select_active_residual_candidate(
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    previous_status: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Optimize only active residuals while holding satisfied residuals in-band."""
    status = residual_status(reference, previous_status)
    active_names = [name for name, row in status.items() if row["status"] == "active"]
    satisfied_names = [name for name, row in status.items() if row["status"] == "satisfied"]

    if not active_names:
        return None, {
            "policy_mode": "all_primary_residuals_satisfied",
            "residual_status": status,
            "selected_candidate_name": None,
            "selection_reason_generic": (
                "Centroid, area and C2 are all inside their provisional coarse satisfied "
                "bands; no further coarse motion is requested."
            ),
        }, []

    current_normalized_severities = normalized_active_residual_severities(status)
    severity_order = sorted(
        active_names,
        key=lambda name: current_normalized_severities[name],
        reverse=True,
    )
    primary_active_residual = severity_order[0]
    inside_all_hold_bands = all(
        float(row["value"]) <= float(row["hold_threshold"])
        for row in status.values()
    )
    far_field_policy_active = not inside_all_hold_bands

    active_keys = tuple(status[name]["key"] for name in active_names)
    ref = reference["predicted"]
    required_margin = COARSE_MIN_VISIBILITY_RETENTION_FRACTION * float(
        ref["visibility_margin_px"]
    )
    rmse_limit = float(ref["ordered_corner_rmse_px"]) * (
        1.0 + ACTIVE_MODE_MAX_CORNER_RMSE_GROWTH_FRACTION
    )

    # Far-field filtering adds one bounded cross-residual rule after the existing
    # hard/hold/RMSE gates. Inside all hold bands, the new rule is diagnostic only
    # so v10 near-goal viability and contraction remain unchanged.
    pre_pareto_valid = []
    candidate_checks = {}
    for candidate in candidates:
        if candidate.get("is_h0_reference"):
            continue
        pred = candidate["predicted"]
        improvements = {}
        meaningful = {}
        for name in active_names:
            key = status[name]["key"]
            delta = float(ref[key]) - float(pred[key])
            improvements[name] = delta
            meaningful[name] = delta >= float(
                status[name]["meaningful_improvement"]
            )

        satisfied_holds = {
            name: float(pred[status[name]["key"]]) <= float(status[name]["hold_threshold"])
            for name in satisfied_names
        }
        predicted_normalized_severities = normalized_active_residual_severities(
            status, pred
        )
        non_primary_names = [
            name for name in active_names if name != primary_active_residual
        ]
        non_primary_degradation_fractions = {
            name: (
                predicted_normalized_severities[name]
                - current_normalized_severities[name]
            )
            / max(current_normalized_severities[name], 1e-12)
            for name in non_primary_names
        }
        non_primary_relative_growth_passes = {
            name: growth
            <= MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION + 1e-12
            for name, growth in non_primary_degradation_fractions.items()
        }
        dominance_inversion_passes = {
            name: predicted_normalized_severities[name]
            <= current_normalized_severities[primary_active_residual] + 1e-12
            for name in non_primary_names
        }
        dominance_inversion_guard_pass = all(
            dominance_inversion_passes.values()
        )
        cross_residual_degradation_guard_pass = bool(
            all(non_primary_relative_growth_passes.values())
            and dominance_inversion_guard_pass
        )
        yaw_probe = yaw_sign_probe_role(
            candidate,
            reference_c2_deg=float(ref[status["c2"]["key"]]),
            primary_active_residual=primary_active_residual,
            meaningful_c2_improvement_deg=float(
                status["c2"]["meaningful_improvement"]
            ),
            far_field_policy_active=far_field_policy_active,
        )
        check = {
            "coarse_motion_valid": bool(candidate.get("coarse_motion_valid", False)),
            "satisfied_residual_hold_pass": all(satisfied_holds.values()),
            "visibility_retention_pass": float(pred["visibility_margin_px"]) >= required_margin,
            "corner_rmse_guard_pass": float(pred["ordered_corner_rmse_px"]) <= rmse_limit,
            "at_least_one_active_residual_meaningfully_improves": any(
                meaningful.values()
            ),
            "primary_active_residual_meaningfully_improves": (
                meaningful[primary_active_residual]
                if far_field_policy_active
                else any(meaningful.values())
            ),
            "cross_residual_degradation_guard_pass": (
                cross_residual_degradation_guard_pass
                if far_field_policy_active
                else True
            ),
            "yaw_sign_probe_execution_pass": (
                bool(yaw_probe["yaw_sign_probe_execution_pass"])
                if far_field_policy_active
                else True
            ),
        }
        candidate_checks[candidate["name"]] = {
            "checks": check,
            "far_field_policy_active": far_field_policy_active,
            "current_normalized_severities": current_normalized_severities,
            "primary_active_residual": primary_active_residual,
            "predicted_normalized_severities": predicted_normalized_severities,
            "non_primary_degradation_fractions": (
                non_primary_degradation_fractions
            ),
            "non_primary_relative_growth_passes": (
                non_primary_relative_growth_passes
            ),
            "dominance_inversion_passes": dominance_inversion_passes,
            "dominance_inversion_guard_pass": dominance_inversion_guard_pass,
            "cross_residual_degradation_guard_pass": (
                cross_residual_degradation_guard_pass
            ),
            **yaw_probe,
            "active_improvement": improvements,
            "meaningful_active_improvement": meaningful,
            "satisfied_residual_holds": satisfied_holds,
        }
        candidate["v11_far_field_policy_diagnostics"] = candidate_checks[
            candidate["name"]
        ]
        if all(check.values()):
            pre_pareto_valid.append(candidate)

    # Pareto comparison is performed only on currently active residuals and includes
    # the current state itself. Therefore a candidate dominated by doing nothing is rejected.
    pareto_rows = coarse_pareto_analysis(
        pre_pareto_valid,
        keys=active_keys,
        include_reference=reference,
    )
    pareto = {row["candidate_name"]: row for row in pareto_rows}
    pre_pareto_names = {candidate["name"] for candidate in pre_pareto_valid}

    viable = []
    for candidate in candidates:
        if candidate.get("is_h0_reference"):
            continue
        diagnostics = candidate_checks[candidate["name"]]
        pareto_pass = bool(
            pareto.get(candidate["name"], {}).get(
                "coarse_pareto_nondominated", False
            )
        )
        diagnostics["pareto_evaluated"] = candidate["name"] in pre_pareto_names
        diagnostics["checks"][
            "active_pareto_nondominated_vs_candidates_and_current_state"
        ] = pareto_pass
        candidate["v11_far_field_policy_diagnostics"] = diagnostics
        if candidate["name"] in pre_pareto_names and pareto_pass:
            viable.append(candidate)

    # Deterministic, non-weighted selection: order active residuals by how far the
    # current state lies outside its satisfied threshold, then lexicographically
    # minimize those residuals. At S4 this naturally makes area the first key.
    selected = None
    legacy_selected = None
    near_goal_contraction_used = False
    contraction_candidate_names: list[str] = []
    contraction_primary_active_residual = (
        severity_order[0] if severity_order else None
    )

    if viable:
        legacy_selected = min(
            viable,
            key=lambda c: tuple(
                float(c["predicted"][status[name]["key"]]) for name in severity_order
            )
            + (
                float(c["predicted"]["ordered_corner_rmse_px"]),
                -float(c["predicted"]["visibility_margin_px"]),
                float(c["delta_q_from_h0_norm_rad"]),
                float(c["delta_q_from_h0_max_abs_rad"]),
                c["name"],
            ),
        )
        selected = legacy_selected

        inside_all_hold_bands = all(
            float(row["value"]) <= float(row["hold_threshold"])
            for row in status.values()
        )

        if inside_all_hold_bands and contraction_primary_active_residual is not None:
            primary = contraction_primary_active_residual
            primary_key = status[primary]["key"]
            primary_min_improvement = float(
                status[primary]["meaningful_improvement"]
            )
            primary_reference = float(ref[primary_key])

            contraction_candidates = [
                c
                for c in viable
                if (
                    primary_reference
                    - float(c["predicted"][primary_key])
                    >= primary_min_improvement
                )
            ]
            contraction_candidate_names = [
                c["name"] for c in contraction_candidates
            ]

            if contraction_candidates:
                selected = min(
                    contraction_candidates,
                    key=lambda c: (
                        float(c["delta_q_from_h0_norm_rad"]),
                        float(c["delta_q_from_h0_max_abs_rad"]),
                        float(c["predicted"][primary_key]),
                        float(c["predicted"]["ordered_corner_rmse_px"]),
                        -float(c["predicted"]["visibility_margin_px"]),
                        c["name"],
                    ),
                )
                near_goal_contraction_used = True

    summary = {
        "policy_mode": "active_residual_with_hold_bands",
        "residual_status": status,
        "active_residuals": active_names,
        "satisfied_residuals": satisfied_names,
        "active_severity_order": severity_order,
        "current_normalized_severities": current_normalized_severities,
        "primary_active_residual": primary_active_residual,
        "far_field_policy_active": far_field_policy_active,
        "cross_residual_degradation_policy": {
            "enabled_in_far_field": True,
            "disabled_inside_all_hold_bands_to_preserve_v10_contraction": True,
            "max_nonprimary_normalized_severity_growth_fraction": (
                MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION
            ),
            "dominance_inversion_rule": (
                "Each predicted non-primary normalized severity must not exceed "
                "the current primary normalized severity."
            ),
            "weighted_global_objective_used": False,
        },
        "active_pareto_keys": list(active_keys),
        "provisional_thresholds_not_frozen": True,
        "visibility_required_margin_px": required_margin,
        "corner_rmse_guard_limit_px": rmse_limit,
        "candidate_checks": candidate_checks,
        "viable_candidate_names": [c["name"] for c in viable],
        "selected_candidate_name": selected["name"] if selected else None,
        "v8_legacy_selected_candidate_name": (
            legacy_selected["name"] if legacy_selected else None
        ),
        "near_goal_contraction": {
            "enabled": True,
            "used_this_state": near_goal_contraction_used,
            "near_goal_definition": "all residual values inside existing hold bands",
            "primary_active_residual": contraction_primary_active_residual,
            "candidate_names": contraction_candidate_names,
            "action_size_metric": "delta_q_from_h0_norm_rad",
            "new_residual_thresholds_introduced": False,
        },
        "selection_reason_generic": (
            "Selected a coarse-valid candidate that makes Pareto-safe meaningful progress "
            "on currently active residuals while keeping already-satisfied residuals "
            "inside their wider hold bands. In the far field, v11 requires meaningful "
            "progress on the current primary active residual and bounds degradation "
            "of every non-primary active residual. In the near-goal hold-band regime, "
            "v11 preserves v10 contraction and "
            "prefers the smallest joint-space action that still makes meaningful "
            "progress on the most severe active residual. No weighted residual score "
            "is used."
            if selected
            else (
                "No coarse-valid candidate produced meaningful Pareto progress on the "
                "active residual set while preserving satisfied residual hold bands."
            )
        ),
    }
    return selected, summary, pareto_rows



def evaluate_primary_direct_locality_exception(
    *,
    candidates: list[dict[str, Any]],
    normal_selected: dict[str, Any] | None,
    selection: dict[str, Any],
    reference: dict[str, Any],
    previous_residual_status: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Targeted receding-horizon replay of the cumulative-S0 locality blocker.

    This helper does not modify the live candidate list and does not command
    motion.

    Evidence-supported direct mappings:
      - C2 primary   -> yaw family
      - area primary -> camera-z translation family

    A candidate is restored only when its sole coarse-motion failure is
    initializer_delta_q_max_abs_within_limit.

    No residual thresholds, local joint limits, visibility gates, depth gates,
    IK checks, Pareto rules, hold bands, or selector ranking rules are changed.
    """
    cumulative_gate = "initializer_delta_q_max_abs_within_limit"
    primary = selection.get("primary_active_residual")
    baseline_name = normal_selected["name"] if normal_selected else None

    def direct_family(candidate: dict[str, Any]) -> bool:
        name = str(candidate.get("name", "")).lower()
        family = str(candidate.get("family", "")).lower()

        if primary == "c2":
            return bool(
                "yaw" in name
                or "yaw" in family
                or family == "optical_z_sign_probe"
            )

        if primary == "area":
            # Direct scale family: pure local camera-z translation.
            # This includes normal/fine/adaptive z translations when, and only
            # when, every other existing gate already passes.
            return bool(
                (
                    "translate_z_" in name
                    or "translation_z" in family
                )
                and "yaw" not in name
                and "yaw" not in family
            )

        return False

    required_family = {
        "c2": "yaw",
        "area": "camera_z_translation",
    }.get(primary)

    diagnostic: dict[str, Any] = {
        "enabled": True,
        "policy_mode": (
            "primary_direct_family_only_cumulative_s0_locality_exception"
        ),
        "primary_active_residual": primary,
        "supported_primary_residuals": ["c2", "area"],
        "required_direct_family": required_family,
        "ignored_gate": cumulative_gate,
        "sole_failed_gate_required": True,
        "direct_family_required": True,
        "new_numeric_thresholds_introduced": False,
        "local_joint_limits_changed": False,
        "baseline_selected_candidate_name": baseline_name,
        "restored_candidate_names": [],
        "targeted_selected_candidate_name": baseline_name,
        "selection_would_change": False,
        "reason": None,
    }

    if primary not in ("c2", "area"):
        diagnostic["reason"] = (
            "primary_residual_has_no_evidence_supported_locality_exception"
        )
        return None, diagnostic

    # Shallow copies are sufficient: selector-side writes are top-level
    # diagnostics; prediction values remain read-only.
    replay_candidates = [dict(candidate) for candidate in candidates]

    restored_names: list[str] = []

    for candidate in replay_candidates:
        if candidate.get("is_h0_reference"):
            continue

        if not direct_family(candidate):
            continue

        failed = candidate.get("coarse_motion_failed_gates", [])
        if failed is None:
            failed = []
        if not isinstance(failed, list):
            failed = (
                list(failed)
                if isinstance(failed, tuple)
                else [str(failed)]
            )

        if failed != [cumulative_gate]:
            continue

        candidate["coarse_motion_valid"] = True
        restored_names.append(str(candidate.get("name", "")))

    diagnostic["restored_candidate_names"] = restored_names

    if not restored_names:
        diagnostic["reason"] = (
            "no_primary_direct_candidate_failed_only_cumulative_s0_gate"
        )
        return None, diagnostic

    targeted_selected, targeted_selection, _ = (
        select_coarse_progress_candidate(
            replay_candidates,
            reference,
            previous_residual_status,
        )
    )

    targeted_name = (
        targeted_selected["name"] if targeted_selected else None
    )

    diagnostic["targeted_selected_candidate_name"] = targeted_name
    diagnostic["selection_would_change"] = bool(
        targeted_name != baseline_name
    )
    diagnostic["targeted_primary_active_residual"] = (
        targeted_selection.get("primary_active_residual")
    )
    diagnostic["targeted_viable_candidate_names"] = (
        targeted_selection.get("viable_candidate_names", [])
    )
    diagnostic["reason"] = (
        "targeted_exact_selector_changes_normal_selection"
        if diagnostic["selection_would_change"]
        else "restored_candidates_do_not_change_exact_selector_choice"
    )

    if not diagnostic["selection_would_change"]:
        return None, diagnostic

    return targeted_selected, diagnostic


def evaluate_c2_yaw_locality_exception_candidate_only(
    *,
    candidates: list[dict[str, Any]],
    normal_selected: dict[str, Any] | None,
    selection: dict[str, Any],
    reference: dict[str, Any],
    previous_residual_status: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Compatibility wrapper for the existing C2/yaw diagnostic modes."""

    if selection.get("primary_active_residual") != "c2":
        baseline_name = (
            normal_selected["name"] if normal_selected else None
        )
        return None, {
            "enabled": True,
            "policy_mode": (
                "c2_primary_yaw_only_cumulative_s0_locality_exception"
            ),
            "primary_active_residual": selection.get(
                "primary_active_residual"
            ),
            "required_primary_active_residual": "c2",
            "ignored_gate": (
                "initializer_delta_q_max_abs_within_limit"
            ),
            "sole_failed_gate_required": True,
            "yaw_family_required": True,
            "new_numeric_thresholds_introduced": False,
            "local_joint_limits_changed": False,
            "baseline_selected_candidate_name": baseline_name,
            "restored_candidate_names": [],
            "targeted_selected_candidate_name": baseline_name,
            "selection_would_change": False,
            "reason": "inactive_primary_residual_is_not_c2",
        }

    selected, diagnostic = evaluate_primary_direct_locality_exception(
        candidates=candidates,
        normal_selected=normal_selected,
        selection=selection,
        reference=reference,
        previous_residual_status=previous_residual_status,
    )

    # Preserve the terminology expected by existing offline regressions.
    diagnostic = dict(diagnostic)
    diagnostic["policy_mode"] = (
        "c2_primary_yaw_only_cumulative_s0_locality_exception"
    )
    diagnostic["required_primary_active_residual"] = "c2"
    diagnostic["yaw_family_required"] = True

    if (
        diagnostic.get("reason")
        == "no_primary_direct_candidate_failed_only_cumulative_s0_gate"
    ):
        diagnostic["reason"] = (
            "no_c2_yaw_candidate_failed_only_cumulative_s0_gate"
        )

    return selected, diagnostic


def corner_rmse_policy_diagnostics(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    admitted_under_active_residual_semantics: bool,
) -> dict[str, Any]:
    """Describe historical compatibility and v11 admission without changing ranking."""
    reference_rmse = float(reference["predicted"]["ordered_corner_rmse_px"])
    candidate_rmse = float(candidate["predicted"]["ordered_corner_rmse_px"])
    reduction_fraction = (reference_rmse - candidate_rmse) / max(
        reference_rmse, 1e-12
    )
    historical_gate_pass = bool(
        reduction_fraction >= COARSE_MIN_CORNER_RMSE_REDUCTION_FRACTION
    )
    if admitted_under_active_residual_semantics and not historical_gate_pass:
        reason = (
            "Admitted by v11 active-residual semantics despite missing the "
            "historical 2% corner-RMSE reduction."
        )
    elif admitted_under_active_residual_semantics:
        reason = (
            "Admitted by v11 active-residual semantics and also passes the "
            "historical 2% corner-RMSE diagnostic."
        )
    elif not historical_gate_pass:
        reason = (
            "Not admitted by v11 active-residual semantics; the historical "
            "2% corner-RMSE diagnostic would also reject it."
        )
    else:
        reason = (
            "Not admitted by v11 active-residual semantics for reasons other "
            "than the historical 2% corner-RMSE diagnostic."
        )
    return {
        "historical_corner_rmse_reduction_at_least_2_percent": historical_gate_pass,
        "historical_corner_rmse_reduction_fraction": reduction_fraction,
        "would_have_been_rejected_by_old_2_percent_gate": not historical_gate_pass,
        "admitted_under_new_active_residual_semantics": bool(
            admitted_under_active_residual_semantics
        ),
        "active_residual_admission_reason": reason,
    }


def select_coarse_progress_candidate(
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    previous_status: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    status = residual_status(reference, previous_status)
    all_active = all(row["status"] == "active" for row in status.values())

    # v11 uses the active-residual/hold-band selector for the live decision,
    # including at raw S0 when every residual is active. The unchanged historical
    # all-active selector is still evaluated below for retrospective comparison.
    selected, summary, pareto_rows = select_active_residual_candidate(
        candidates, reference, previous_status
    )

    if all_active:
        legacy_selected, legacy_summary, legacy_pareto_rows = (
            select_legacy_all_active_candidate(
                candidates, reference
            )
        )
        summary["legacy_all_active_compatibility"] = {
            "historical_policy_preserved": True,
            "used_for_v11_live_selection": False,
            "selected_candidate_name": (
                legacy_selected["name"] if legacy_selected else None
            ),
            "selection_summary": legacy_summary,
            "pareto_rows": legacy_pareto_rows,
        }

    viable_names = set(summary.get("viable_candidate_names", []))
    candidate_policy_diagnostics = {}
    for candidate in candidates:
        if candidate.get("is_h0_reference"):
            continue
        diagnostics = corner_rmse_policy_diagnostics(
            candidate,
            reference,
            admitted_under_active_residual_semantics=(
                candidate["name"] in viable_names
            ),
        )
        candidate_policy_diagnostics[candidate["name"]] = diagnostics
        candidate["corner_rmse_policy_diagnostics"] = diagnostics

    summary["corner_rmse_policy"] = dict(CORNER_RMSE_POLICY)
    summary["candidate_corner_rmse_policy_diagnostics"] = (
        candidate_policy_diagnostics
    )
    return selected, summary, pareto_rows


def select_one_shot_hold_excursion(
    *,
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    normal_selection: dict[str, Any],
    supervisor: dict[str, Any],
    normal_terminal: bool,
    one_shot_consumed: bool,
    existing_selected: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Select one candidate that failed only the satisfied-residual hold rule."""
    candidate_checks = normal_selection.get("candidate_checks", {})
    active_names = list(normal_selection.get("active_residuals") or [])
    status = dict(normal_selection.get("residual_status") or {})
    primary = normal_selection.get("primary_active_residual")
    normal_viable = list(normal_selection.get("viable_candidate_names") or [])
    cycle = dict(supervisor.get("cycle") or {})
    supported = list(supervisor.get("recommended_controllers") or [])

    required_checks = (
        "coarse_motion_valid",
        "visibility_retention_pass",
        "corner_rmse_guard_pass",
        "at_least_one_active_residual_meaningfully_improves",
        "primary_active_residual_meaningfully_improves",
        "cross_residual_degradation_guard_pass",
        "yaw_sign_probe_execution_pass",
    )
    ignored_for_restoration = {
        "satisfied_residual_hold_pass",
        "active_pareto_nondominated_vs_candidates_and_current_state",
    }
    restored: list[dict[str, Any]] = []
    restored_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("is_h0_reference"):
            continue
        diagnostics = candidate_checks.get(candidate.get("name"), {})
        checks = dict(diagnostics.get("checks") or {})
        other_checks_pass = all(
            bool(value)
            for name, value in checks.items()
            if name not in ignored_for_restoration
        )
        required_pass = all(bool(checks.get(name, False)) for name in required_checks)
        hold_only = bool(
            checks.get("satisfied_residual_hold_pass") is False
            and required_pass
            and other_checks_pass
        )
        row = {
            "candidate_name": candidate.get("name"),
            "candidate_family": candidate.get("family"),
            "canonical_action_family": canonical_candidate_action_family(candidate),
            "checks_before_relaxation": checks,
            "normal_diagnostic_nonpassing_checks": [
                name for name, passed in checks.items() if not passed
            ],
            "failed_checks_before_relaxation": [
                name
                for name, passed in checks.items()
                if not passed
                and name
                != "active_pareto_nondominated_vs_candidates_and_current_state"
            ],
            "hold_only_restored": hold_only,
            "active_improvement": diagnostics.get("active_improvement", {}),
            "satisfied_residual_holds": diagnostics.get(
                "satisfied_residual_holds", {}
            ),
        }
        restored_rows.append(row)
        if hold_only:
            restored.append(candidate)

    trigger_conditions = {
        "normal_selector_terminal": bool(normal_terminal),
        "normal_selector_has_no_viable_candidate": bool(
            not normal_viable and normal_selection.get("selected_candidate_name") is None
        ),
        "no_exact_cycle": not bool(cycle.get("cycle_detected", False)),
        "no_supported_handoff": not bool(supported),
        "active_residuals_present": bool(active_names),
        "hold_only_candidate_exists": bool(restored),
        "one_shot_not_previously_consumed": not one_shot_consumed,
        "no_existing_v12_override_or_recovery": bool(
            existing_selected is None and not supervisor.get("recovery_activated", False)
        ),
    }
    eligible = all(trigger_conditions.values())
    event: dict[str, Any] = {
        "enabled": True,
        "trigger_state_label": None,
        "trigger_reason": (
            "normal_terminal_with_only_satisfied_residual_hold_blockers"
            if eligible
            else "trigger_conditions_not_all_satisfied"
        ),
        "normal_selected_candidate_name": normal_selection.get(
            "selected_candidate_name"
        ),
        "normal_viable_candidate_names": normal_viable,
        "trigger_conditions": trigger_conditions,
        "current_residual_status": status,
        "current_residual_values": {
            name: row.get("value") for name, row in status.items()
        },
        "current_primary_active_residual": primary,
        "candidate_pool_before_hold_relaxation": [
            candidate.get("name")
            for candidate in candidates
            if not candidate.get("is_h0_reference")
        ],
        "hold_only_restored_candidates": [
            candidate["name"] for candidate in restored
        ],
        "candidate_pool_after_hold_relaxation": [],
        "selected_candidate_name": None,
        "selected_candidate_family": None,
        "selection_basis": (
            "active-residual Pareto nondominance, followed by the existing "
            "far-field lexicographic residual/action-size ordering"
        ),
        "selected_candidate_checks": None,
        "selected_candidate_predicted_residuals": None,
        "selected_candidate_active_improvement": None,
        "selected_candidate_satisfied_residual_holds": None,
        "selected_candidate_failed_checks_before_relaxation": None,
        "candidate_restoration_diagnostics": restored_rows,
        "hard_safety_checks_preserved": [
            "all coarse_motion_validity_gates",
            "visibility_retention_pass",
            "corner_rmse_guard_pass",
            "yaw_sign_probe_execution_pass",
        ],
        "selection_checks_preserved": list(required_checks),
        "new_thresholds_introduced": False,
        "weighted_score_introduced": False,
        "sample_id_used": False,
        "action_executed": False,
        "fresh_reobservation_performed": False,
        "one_shot_consumed": bool(one_shot_consumed),
        "second_excursion_allowed": False,
    }
    if not eligible:
        return None, event, []

    active_keys = tuple(status[name]["key"] for name in active_names)
    pareto_rows = coarse_pareto_analysis(
        restored,
        keys=active_keys,
        include_reference=reference,
    )
    nondominated_names = {
        row["candidate_name"]
        for row in pareto_rows
        if row.get("coarse_pareto_nondominated", False)
    }
    viable = [
        candidate for candidate in restored if candidate["name"] in nondominated_names
    ]
    event["candidate_pool_after_hold_relaxation"] = [
        candidate["name"] for candidate in viable
    ]
    if not viable:
        event["trigger_reason"] = "hold_only_candidates_pareto_dominated_by_current_state"
        return None, event, pareto_rows

    severity_order = list(normal_selection.get("active_severity_order") or active_names)
    selected = min(
        viable,
        key=lambda candidate: tuple(
            float(candidate["predicted"][status[name]["key"]])
            for name in severity_order
        )
        + (
            float(candidate["predicted"]["ordered_corner_rmse_px"]),
            -float(candidate["predicted"]["visibility_margin_px"]),
            float(candidate["delta_q_from_h0_norm_rad"]),
            float(candidate["delta_q_from_h0_max_abs_rad"]),
            candidate["name"],
        ),
    )
    selected_diagnostics = candidate_checks[selected["name"]]
    selected_row = next(
        row
        for row in restored_rows
        if row["candidate_name"] == selected["name"]
    )
    event.update(
        {
            "selected_candidate_name": selected["name"],
            "selected_candidate_family": selected.get("family"),
            "selected_candidate_checks": selected_diagnostics.get("checks"),
            "selected_candidate_predicted_residuals": dict(selected["predicted"]),
            "selected_candidate_active_improvement": selected_diagnostics.get(
                "active_improvement", {}
            ),
            "selected_candidate_satisfied_residual_holds": selected_diagnostics.get(
                "satisfied_residual_holds", {}
            ),
            "selected_candidate_failed_checks_before_relaxation": selected_row[
                "failed_checks_before_relaxation"
            ],
        }
    )
    return selected, event, pareto_rows


def cycle_family_for_exclusion(cycle: dict[str, Any]) -> str | None:
    """Resolve the demonstrated family from supervisor metadata."""
    family = cycle.get("cycle_family")
    if family and "+" not in str(family):
        return str(family)

    axis = cycle.get("cycle_axis")
    if axis in {"x", "y", "z"}:
        return f"translation_{axis}"
    if axis == "yaw":
        return "yaw"
    return None


def select_after_cycle_family_exclusion(
    *,
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    previous_residual_status: dict[str, dict[str, Any]] | None,
    supervisor: dict[str, Any],
    normal_selected: dict[str, Any] | None,
    selector: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Rerun the unchanged selector once without the demonstrated cycle family."""
    cycle = dict(supervisor.get("cycle") or {})
    supported = list(supervisor.get("recommended_controllers") or [])
    excluded_family = cycle_family_for_exclusion(cycle)
    normal_family = (
        canonical_candidate_action_family(normal_selected)
        if normal_selected is not None
        else None
    )
    diagnostic: dict[str, Any] = {
        "enabled": True,
        "cycle_detected": bool(cycle.get("cycle_detected", False)),
        "cycle_axis": cycle.get("cycle_axis"),
        "cycle_family": cycle.get("cycle_family"),
        "cycle_pattern": list(cycle.get("cycle_pattern") or []),
        "cycle_period": cycle.get("cycle_period"),
        "handoff_evaluation": supervisor.get("handoff_support", {}),
        "handoff_took_precedence": bool(supported),
        "recommended_controllers": supported,
        "cycle_family_exclusion_recovery_attempted": False,
        "excluded_family": excluded_family,
        "normal_selected_candidate_name": (
            normal_selected.get("name") if normal_selected else None
        ),
        "normal_selected_family": normal_family,
        "reference_preserved_separately_for_selector": True,
        "blocked_candidate_names": [],
        "remaining_candidate_names": [],
        "recovery_candidate_selected": None,
        "no_safe_non_cycle_family_candidate": False,
        "reason": None,
    }

    if not cycle.get("cycle_detected", False):
        diagnostic["reason"] = "no_exact_cycle"
        return None, diagnostic, []
    if supported or supervisor.get("decision") == "HANDOFF_RECOMMENDED":
        diagnostic["handoff_took_precedence"] = True
        diagnostic["reason"] = "supported_controller_handoff_takes_precedence"
        return None, diagnostic, []
    if excluded_family is None:
        diagnostic["reason"] = "cycle_family_not_unambiguously_identified"
        return None, diagnostic, []
    if normal_selected is not None and normal_family != excluded_family:
        diagnostic["reason"] = "underlying_selector_already_escaped_cycle_family"
        return None, diagnostic, []

    movable = [candidate for candidate in candidates if not candidate.get("is_h0_reference")]
    blocked = [
        candidate
        for candidate in movable
        if canonical_candidate_action_family(candidate) == excluded_family
    ]
    remaining = [
        candidate
        for candidate in movable
        if canonical_candidate_action_family(candidate) != excluded_family
    ]
    diagnostic["blocked_candidate_names"] = [candidate["name"] for candidate in blocked]
    diagnostic["remaining_candidate_names"] = [candidate["name"] for candidate in remaining]
    diagnostic["cycle_family_exclusion_recovery_attempted"] = True

    selector = selector or select_coarse_progress_candidate
    selected, selection, rows = selector(
        remaining,
        reference,
        previous_residual_status,
    )
    diagnostic["underlying_selection"] = selection
    diagnostic["recovery_candidate_selected"] = (
        selected.get("name") if selected is not None else None
    )
    diagnostic["no_safe_non_cycle_family_candidate"] = selected is None
    diagnostic["reason"] = (
        "existing_selector_selected_non_cycle_family_candidate"
        if selected is not None
        else "existing_selector_found_no_safe_non_cycle_family_candidate"
    )
    return selected, diagnostic, rows


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(payload), indent=2, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(to_jsonable(value))
                    if isinstance(value, (dict, list, tuple, np.ndarray))
                    else value
                    for key, value in row.items()
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-id",
        required=False,
        help="Dataset B sample, e.g. sample_0014, sample_0016, sample_0047.",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=None,
        help="Optional explicit sample directory. Default is Dataset B/<sample-id>.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root under which <sample-id>/prediction_only or closed_loop is written.",
    )
    parser.add_argument(
        "--execute-closed-loop",
        action="store_true",
        help="Permit bounded coarse moves. Without this flag, only S0 is evaluated.",
    )
    parser.add_argument(
        "--max-coarse-steps",
        type=int,
        default=3,
        help="Maximum number of executed coarse moves when --execute-closed-loop is set.",
    )
    parser.add_argument(
        "--recovery-candidate-only",
        action="store_true",
        help=(
            "Permit normal v11 coarse moves, but stop after evaluating/logging the "
            "first v12 recovery candidate set without commanding a recovery move."
        ),
    )
    parser.add_argument(
        "--prediction-consistency-candidate-only",
        action="store_true",
        help=(
            "Permit normal coarse moves until the first prediction-consistency "
            "selection override is identified; log it and stop before commanding "
            "that override candidate."
        ),
    )
    parser.add_argument(
        "--c2-yaw-locality-exception-candidate-only",
        action="store_true",
        help=(
            "Permit unchanged normal coarse moves until the first state where "
            "restoring a yaw candidate rejected solely by the cumulative-S0 "
            "initializer max-joint gate would change the exact v11 selection "
            "while C2 is primary; log it and stop before commanding that candidate."
        ),
    )
    parser.add_argument(
        "--c2-yaw-locality-exception-one-step",
        action="store_true",
        help=(
            "Permit unchanged normal coarse moves until the first targeted C2/yaw "
            "locality-exception selection, execute exactly that one restored "
            "candidate only if same-state recomputation fails solely the cumulative-S0 "
            "initializer max-joint gate, recapture one successor state, then stop."
        ),
    )
    parser.add_argument(
        "--primary-direct-locality-exception-continuous",
        action="store_true",
        help=(
            "Continuously allow evidence-supported primary/direct-family "
            "cumulative-S0 locality exceptions during receding-horizon coarse "
            "refinement: C2->yaw and area->camera-z only. Every selected "
            "exception candidate must fail solely the cumulative-S0 initializer "
            "max-joint gate on same-state recomputation; all other gates and "
            "selector semantics remain unchanged."
        ),
    )
    parser.add_argument(
        "--cycle-moment-handoff-experimental",
        action="store_true",
        help=(
            "Experimental 3-repeat cycle handoff to the frozen Dataset-B "
            "4-DOF moment controller. Selects among already-observed cycle "
            "states using moment-specific support class and moment-native "
            "weighted error, returns once, freshly recaptures, then runs the "
            "unchanged frozen moment convergence/staged-entry controller."
        ),
    )

    parser.add_argument(
        "--cycle-corner-handoff-experimental",
        action="store_true",
        help=(
            "Experimental end-to-end handoff validation. With continuous "
            "primary/direct locality enabled, detect an exact period-2/3/4 "
            "cycle after three complete repetitions, select the best already-"
            "observed cycle state using existing corner-controller support "
            "class followed by controller-native corner error, return once to "
            "that saved state, freshly recapture/revalidate it, then launch the "
            "unchanged analytical corner RGB-D IBVS controller."
        ),
    )
    parser.add_argument(
        "--goal-margin-px",
        type=int,
        default=10,
        help="Analytical visual-goal margin. Keep 10 for frozen Dataset B comparisons.",
    )
    parser.add_argument("--initial-settle-steps", type=int, default=30)
    parser.add_argument("--move-settle-steps", type=int, default=5)
    parser.add_argument("--restore-settle-steps", type=int, default=20)
    parser.add_argument(
        "--offline-state-dir",
        type=Path,
        default=None,
        help=(
            "Offline policy replay from an existing S-state directory containing "
            "actual_state_metrics.json and candidate_sweep.csv. No scene is opened."
        ),
    )
    parser.add_argument(
        "--offline-prev-state-dir",
        type=Path,
        default=None,
        help=(
            "Optional previous S-state directory used to reconstruct hysteresis state "
            "for offline replay. Example: replay S8 with S7 as the previous state."
        ),
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return args

    if (
        args.primary_direct_locality_exception_continuous
        and not args.execute_closed_loop
    ):
        raise ValueError(
            "--primary-direct-locality-exception-continuous requires "
            "--execute-closed-loop"
        )

    if args.cycle_moment_handoff_experimental:
        if not args.execute_closed_loop:
            raise ValueError(
                "--cycle-moment-handoff-experimental requires "
                "--execute-closed-loop"
            )
        if not args.primary_direct_locality_exception_continuous:
            raise ValueError(
                "--cycle-moment-handoff-experimental requires "
                "--primary-direct-locality-exception-continuous"
            )

    if (
        args.cycle_corner_handoff_experimental
        and args.cycle_moment_handoff_experimental
    ):
        raise ValueError(
            "corner and moment cycle-handoff experimental modes are "
            "mutually exclusive"
        )

    if args.cycle_corner_handoff_experimental:
        if not args.execute_closed_loop:
            raise ValueError(
                "--cycle-corner-handoff-experimental requires "
                "--execute-closed-loop"
            )
        if not args.primary_direct_locality_exception_continuous:
            raise ValueError(
                "--cycle-corner-handoff-experimental requires "
                "--primary-direct-locality-exception-continuous"
            )

    diagnostic_locality_modes = (
        int(bool(args.c2_yaw_locality_exception_candidate_only))
        + int(bool(args.c2_yaw_locality_exception_one_step))
        + int(bool(args.primary_direct_locality_exception_continuous))
    )
    if diagnostic_locality_modes > 1:
        raise ValueError(
            "The C2/yaw candidate-only, C2/yaw one-step, and continuous "
            "primary/direct locality modes are mutually exclusive"
        )

    sample_id = str(args.sample_id).strip()
    if not sample_id.startswith("sample_") or len(sample_id) != 11:
        raise ValueError("--sample-id must look like sample_0047")
    args.sample_id = sample_id

    if args.sample_dir is None:
        args.sample_dir = DATASET_ROOT / sample_id
    args.sample_dir = args.sample_dir.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()

    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    metadata_path = args.sample_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(metadata_path.read_text())
    if metadata.get("sample_id") not in (None, sample_id):
        raise ValueError(
            f"Metadata sample mismatch: requested {sample_id}, "
            f"metadata has {metadata.get('sample_id')}"
        )

    dimensions = np.asarray(metadata["object_dimensions_m"], dtype=float).reshape(3)
    if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0.0):
        raise ValueError(f"Invalid object_dimensions_m: {dimensions}")

    if args.max_coarse_steps < 0 or args.max_coarse_steps > 100:
        raise ValueError("--max-coarse-steps must be in [0, 100]")
    if args.recovery_candidate_only and not args.execute_closed_loop:
        raise ValueError(
            "--recovery-candidate-only requires --execute-closed-loop"
        )
    if (
        args.c2_yaw_locality_exception_candidate_only
        and not args.execute_closed_loop
    ):
        raise ValueError(
            "--c2-yaw-locality-exception-candidate-only requires "
            "--execute-closed-loop"
        )
    if (
        args.c2_yaw_locality_exception_one_step
        and not args.execute_closed_loop
    ):
        raise ValueError(
            "--c2-yaw-locality-exception-one-step requires "
            "--execute-closed-loop"
        )
    if (
        args.c2_yaw_locality_exception_candidate_only
        and args.c2_yaw_locality_exception_one_step
    ):
        raise ValueError(
            "--c2-yaw-locality-exception-candidate-only and "
            "--c2-yaw-locality-exception-one-step are mutually exclusive"
        )
    if args.goal_margin_px < 0:
        raise ValueError("--goal-margin-px must be nonnegative")
    if min(args.initial_settle_steps, args.move_settle_steps, args.restore_settle_steps) < 1:
        raise ValueError("settle-step arguments must be >= 1")

    if args.offline_state_dir is not None:
        args.offline_state_dir = args.offline_state_dir.expanduser().resolve()
        if not args.offline_state_dir.is_dir():
            raise FileNotFoundError(args.offline_state_dir)
        if args.offline_prev_state_dir is not None:
            args.offline_prev_state_dir = args.offline_prev_state_dir.expanduser().resolve()
            if not args.offline_prev_state_dir.is_dir():
                raise FileNotFoundError(args.offline_prev_state_dir)
        return args

    mode = "closed_loop" if args.execute_closed_loop else "prediction_only"
    args.run_output_dir = args.output_root / sample_id / mode
    if args.run_output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {args.run_output_dir}"
        )
    return args


def renamed_reference(measured: dict[str, Any], state_label: str) -> dict[str, Any]:
    ref = core.reference_candidate(measured)
    ref["name"] = f"{state_label}_reference"
    ref["family"] = "actual_closed_loop_state_reference"
    ref["is_h0_reference"] = True  # core selection API treats this as "current reference"
    return ref


def build_candidate_set(
    *,
    state_label: str,
    measured: dict[str, Any],
    camera_optical: np.ndarray,
    audit: dict[str, Any],
    mount: np.ndarray,
    top_points_world: np.ndarray,
    desired_moments: dict[str, Any],
    goal_quad: np.ndarray,
    learned: Any,
    world_T_base: np.ndarray,
    ik_solver: Any,
    q_dataset_initial: np.ndarray,
    q_state: np.ndarray,
    output_dir: Path,
    previous_residual_status: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Build the same bounded local candidate neighborhood around actual Sk."""

    common = {
        "h0": measured,  # semantic current state; retained for proven core API
        "h0_camera_optical": camera_optical,
        "mount": mount,
        "camera_interpretation": audit["selected_camera_interpretation"],
        "ee_interpretation": audit["selected_ee_interpretation"],
        "top_points_world": top_points_world,
        "desired_angle_deg": float(desired_moments["principal_angle_deg"]),
        "desired_moments": desired_moments,
        "goal_quad": goal_quad,
        "learned": learned,
        "world_T_base": world_T_base,
        "ik_solver": ik_solver,
        # Cumulative locality is measured from original dataset S0.
        "q_current": q_dataset_initial,
        # Per-step locality is measured from current recaptured Sk.
        "q_h0": q_state,
        "output_dir": output_dir,
    }

    reference = renamed_reference(measured, state_label)
    candidates: list[dict[str, Any]] = [reference]

    current_residual_status = residual_status(reference, previous_residual_status)
    generation_far_field_policy_active = not all(
        float(row["value"]) <= float(row["hold_threshold"])
        for row in current_residual_status.values()
    )

    sign_probes: list[dict[str, Any]] = []
    for rotation in (-YAW_SIGN_PROBE_DEG, YAW_SIGN_PROBE_DEG):
        candidate = core.evaluate_candidate(
            name=(
                f"{state_label}_yaw_sign_probe_"
                f"{'plus' if rotation > 0 else 'minus'}{int(YAW_SIGN_PROBE_DEG)}"
            ),
            family="optical_z_sign_probe",
            rotation_deg=rotation,
            local_translation_m=(0.0, 0.0, 0.0),
            **common,
        )
        sign_probes.append(candidate)
        candidates.append(candidate)

    reducing_sign = min(
        sign_probes,
        key=lambda item: item["predicted"]["absolute_c2_error_deg"],
    )["requested_optical_z_rotation_deg"] / YAW_SIGN_PROBE_DEG

    for magnitude in YAW_REDUCTION_MAGNITUDES_DEG:
        candidates.append(
            core.evaluate_candidate(
                name=f"{state_label}_yaw_reducing_{magnitude:g}deg",
                family="optical_z_yaw_reduction",
                rotation_deg=reducing_sign * magnitude,
                local_translation_m=(0.0, 0.0, 0.0),
                **common,
            )
        )

    for magnitude in FINE_YAW_REDUCTION_MAGNITUDES_DEG:
        candidates.append(
            core.evaluate_candidate(
                name=f"{state_label}_yaw_reducing_{magnitude:g}deg_fine",
                family="optical_z_yaw_reduction_fine",
                rotation_deg=reducing_sign * magnitude,
                local_translation_m=(0.0, 0.0, 0.0),
                **common,
            )
        )

    atomic: dict[str, list[dict[str, Any]]] = {"x": [], "y": [], "z": []}
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        for sign in (-1.0, 1.0):
            translation = [0.0, 0.0, 0.0]
            translation[axis_index] = sign * ATOMIC_TRANSLATION_M
            candidate = core.evaluate_candidate(
                name=(
                    f"{state_label}_translate_{axis_name}_"
                    f"{'plus' if sign > 0 else 'minus'}10mm"
                ),
                family=f"local_camera_translation_{axis_name}",
                rotation_deg=0.0,
                local_translation_m=tuple(translation),
                **common,
            )
            candidates.append(candidate)
            atomic[axis_name].append(candidate)

    for axis_index, axis_name in enumerate(("x", "y", "z")):
        for magnitude_m in FINE_TRANSLATION_MAGNITUDES_M:
            for sign in (-1.0, 1.0):
                translation = [0.0, 0.0, 0.0]
                translation[axis_index] = sign * magnitude_m
                mm = magnitude_m * 1000.0
                candidates.append(
                    core.evaluate_candidate(
                        name=f"{state_label}_translate_{axis_name}_{'plus' if sign > 0 else 'minus'}{mm:g}mm_fine",
                        family=f"local_camera_translation_{axis_name}_fine",
                        rotation_deg=0.0,
                        local_translation_m=tuple(translation),
                        **common,
                    )
                )

    # Infer useful translation directions from this actual recaptured state.
    best_x = min(
        atomic["x"],
        key=lambda item: item["predicted"]["generated_goal_centroid_error_px"],
    )
    best_y = min(
        atomic["y"],
        key=lambda item: item["predicted"]["generated_goal_centroid_error_px"],
    )
    best_z = min(
        atomic["z"],
        key=lambda item: (
            item["predicted"]["absolute_relative_area_error"],
            item["predicted"]["ordered_corner_rmse_px"],
        ),
    )
    tx = float(best_x["requested_local_camera_translation_m"][0])
    ty = float(best_y["requested_local_camera_translation_m"][1])
    tz = float(best_z["requested_local_camera_translation_m"][2])

    # Preferred far-field directions must be established by the existing ±10 mm
    # probes. Gate those probes now so larger candidates are generated only from
    # a direction that both improves centroid meaningfully and is coarse-valid.
    for candidate in sign_probes + atomic["x"] + atomic["y"]:
        candidate.update(coarse_motion_gate_result(candidate))

    current_centroid_error = float(
        reference["predicted"]["generated_goal_centroid_error_px"]
    )
    centroid_meaningful_improvement = float(
        current_residual_status["centroid"]["meaningful_improvement"]
    )

    def preferred_lateral_probe(
        axis_candidates: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        best = min(
            axis_candidates,
            key=lambda item: item["predicted"][
                "generated_goal_centroid_error_px"
            ],
        )
        improvement = current_centroid_error - float(
            best["predicted"]["generated_goal_centroid_error_px"]
        )
        if (
            current_residual_status["centroid"]["status"] == "active"
            and improvement >= centroid_meaningful_improvement
            and bool(best.get("coarse_motion_valid", False))
        ):
            return best
        return None

    preferred_x_probe = preferred_lateral_probe(atomic["x"])
    preferred_y_probe = preferred_lateral_probe(atomic["y"])
    preferred_lateral_probes = [
        probe for probe in (preferred_x_probe, preferred_y_probe) if probe is not None
    ]
    best_lateral_probe = (
        min(
            preferred_lateral_probes,
            key=lambda item: item["predicted"][
                "generated_goal_centroid_error_px"
            ],
        )
        if preferred_lateral_probes
        else None
    )

    def preferred_sign(probe: dict[str, Any] | None, axis_index: int) -> float | None:
        if probe is None:
            return None
        value = float(probe["requested_local_camera_translation_m"][axis_index])
        return 1.0 if value > 0.0 else -1.0

    preferred_x_sign = preferred_sign(preferred_x_probe, 0)
    preferred_y_sign = preferred_sign(preferred_y_probe, 1)
    preferred_yaw_sign = 1.0 if reducing_sign > 0.0 else -1.0
    adaptive_lateral_candidate_names: list[str] = []
    mixed_candidate_names: list[str] = []

    # v6 adaptive scale/depth candidates:
    # If area is active, probe larger translations in the empirically useful z
    # direction inferred from the ±10 mm atomic pair. Safety/locality/IK gates
    # remain unchanged and can reject larger steps.
    if current_residual_status["area"]["status"] == "active":
        preferred_z_sign = 1.0 if tz >= 0.0 else -1.0
        for magnitude_m in ADAPTIVE_DEPTH_MAGNITUDES_M:
            # ±10 mm already exists as an atomic candidate; keep a canonical
            # adaptive name only for magnitudes > 10 mm.
            if abs(magnitude_m - ATOMIC_TRANSLATION_M) < 1e-12:
                continue
            signed_z = preferred_z_sign * magnitude_m
            candidates.append(
                core.evaluate_candidate(
                    name=(
                        f"{state_label}_adaptive_z_"
                        f"{'plus' if signed_z > 0 else 'minus'}"
                        f"{int(round(abs(signed_z) * 1000.0))}mm"
                    ),
                    family="adaptive_scale_depth_translation_z",
                    rotation_deg=0.0,
                    local_translation_m=(0.0, 0.0, signed_z),
                    **common,
                )
            )

    # v11 adaptive lateral candidates are far-field-only. Generate them along
    # the safe, meaningful direction identified independently by each ±10 mm
    # axis probe; retaining v10's exact candidate neighborhood inside all hold
    # bands prevents these additions from changing near-goal contraction.
    adaptive_direction_specs = (
        ("x", 0, preferred_x_sign),
        ("y", 1, preferred_y_sign),
    ) if generation_far_field_policy_active else ()
    for axis_name, axis_index, sign in adaptive_direction_specs:
        if sign is None:
            continue
        for magnitude_m in ADAPTIVE_LATERAL_MAGNITUDES_M:
            translation = [0.0, 0.0, 0.0]
            translation[axis_index] = sign * magnitude_m
            name = (
                f"{state_label}_adaptive_{axis_name}_"
                f"{'plus' if sign > 0 else 'minus'}"
                f"{int(round(magnitude_m * 1000.0))}mm"
            )
            candidates.append(
                core.evaluate_candidate(
                    name=name,
                    family="adaptive_lateral",
                    rotation_deg=0.0,
                    local_translation_m=tuple(translation),
                    **common,
                )
            )
            adaptive_lateral_candidate_names.append(name)

    centroid_and_c2_active = bool(
        generation_far_field_policy_active
        and current_residual_status["centroid"]["status"] == "active"
        and current_residual_status["c2"]["status"] == "active"
    )

    def add_structured_candidate(
        *,
        suffix: str,
        family: str,
        rotation_deg: float,
        translation_m: tuple[float, float, float],
    ) -> None:
        name = f"{state_label}_{suffix}"
        candidates.append(
            core.evaluate_candidate(
                name=name,
                family=family,
                rotation_deg=rotation_deg,
                local_translation_m=translation_m,
                **common,
            )
        )
        mixed_candidate_names.append(name)

    # Small structured coupling only; no Cartesian product. Every candidate is
    # passed through the same full transform, IK, projection, and hard gates.
    if centroid_and_c2_active and best_lateral_probe is not None:
        requested = np.asarray(
            best_lateral_probe["requested_local_camera_translation_m"],
            dtype=float,
        )
        best_axis_index = int(np.argmax(np.abs(requested[:2])))
        best_axis_name = "x" if best_axis_index == 0 else "y"
        best_axis_sign = 1.0 if requested[best_axis_index] > 0.0 else -1.0
        for lateral_mm, yaw_deg in ((10, 5), (20, 5), (20, 10), (30, 5)):
            translation = [0.0, 0.0, 0.0]
            translation[best_axis_index] = best_axis_sign * lateral_mm / 1000.0
            add_structured_candidate(
                suffix=(
                    f"mixed_best_{best_axis_name}_"
                    f"{'plus' if best_axis_sign > 0 else 'minus'}{lateral_mm}mm_"
                    f"yaw_{'plus' if preferred_yaw_sign > 0 else 'minus'}{yaw_deg}deg"
                ),
                family="mixed_translation_yaw",
                rotation_deg=preferred_yaw_sign * yaw_deg,
                translation_m=tuple(translation),
            )

    if (
        centroid_and_c2_active
        and preferred_x_sign is not None
        and preferred_y_sign is not None
    ):
        for x_mm, y_mm in ((10, 10), (20, 10), (10, 20)):
            translation = (
                preferred_x_sign * x_mm / 1000.0,
                preferred_y_sign * y_mm / 1000.0,
                0.0,
            )
            direction_tag = (
                f"x_{'plus' if preferred_x_sign > 0 else 'minus'}{x_mm}mm_"
                f"y_{'plus' if preferred_y_sign > 0 else 'minus'}{y_mm}mm"
            )
            add_structured_candidate(
                suffix=f"mixed_{direction_tag}",
                family="mixed_xy",
                rotation_deg=0.0,
                translation_m=translation,
            )
            add_structured_candidate(
                suffix=(
                    f"mixed_{direction_tag}_yaw_"
                    f"{'plus' if preferred_yaw_sign > 0 else 'minus'}5deg"
                ),
                family="mixed_xy_yaw",
                rotation_deg=preferred_yaw_sign * 5.0,
                translation_m=translation,
            )

    # Core selector gives special preference to this exact name.
    combined_specs = (
        (f"{state_label}_yaw10_best_x", reducing_sign * 10.0, (tx, 0.0, 0.0)),
        (f"{state_label}_yaw10_best_y", reducing_sign * 10.0, (0.0, ty, 0.0)),
        (f"{state_label}_yaw10_best_z", reducing_sign * 10.0, (0.0, 0.0, tz)),
        (f"{state_label}_yaw10_best_xy", reducing_sign * 10.0, (tx, ty, 0.0)),
        (
            core.PREFERRED_BALANCED_CANDIDATE_NAME,
            reducing_sign * 10.0,
            (tx, ty, tz),
        ),
    )
    for name, rotation, translation in combined_specs:
        candidates.append(
            core.evaluate_candidate(
                name=name,
                family="bounded_yaw_translation_combination",
                rotation_deg=rotation,
                local_translation_m=translation,
                **common,
            )
        )

    def v11_candidate_family(candidate: dict[str, Any]) -> str:
        family = str(candidate.get("family", ""))
        if candidate.get("is_h0_reference"):
            return "reference"
        if family in {
            "adaptive_lateral",
            "mixed_translation_yaw",
            "mixed_xy",
            "mixed_xy_yaw",
        }:
            return family
        if "fine" in family:
            return "near_goal_fine"
        if family.startswith("optical_z"):
            return "pure_yaw"
        if family.startswith("local_camera_translation") or family == (
            "adaptive_scale_depth_translation_z"
        ):
            return "pure_translation"
        if family == "bounded_yaw_translation_combination":
            translation = np.asarray(
                candidate.get("requested_local_camera_translation_m", [0, 0, 0]),
                dtype=float,
            )
            return (
                "mixed_xy_yaw"
                if abs(translation[0]) > 0.0 and abs(translation[1]) > 0.0
                else "mixed_translation_yaw"
            )
        return family or "unclassified"

    # Explicitly separate coarse-motion admissibility from handoff readiness.
    for candidate in candidates:
        candidate["v11_candidate_family"] = v11_candidate_family(candidate)
        candidate.update(coarse_motion_gate_result(candidate))

    selected, selection, pareto_rows = select_coarse_progress_candidate(
        candidates, reference, previous_residual_status
    )
    selection["method_context"] = (
        f"bounded analytical-goal-aware coarse comparison at actual {state_label}; "
        "v11 preserves v10 near-goal contraction and adds far-field primary-residual "
        "progress, bounded cross-residual degradation, adaptive lateral resolution, "
        "and structured mixed translation/yaw candidates"
    )
    selection["candidate_generation"] = {
        "far_field_policy_active": generation_far_field_policy_active,
        "v10_candidate_set_preserved_inside_all_hold_bands": True,
        "preferred_x_sign": (
            "plus" if preferred_x_sign and preferred_x_sign > 0 else
            "minus" if preferred_x_sign and preferred_x_sign < 0 else None
        ),
        "preferred_y_sign": (
            "plus" if preferred_y_sign and preferred_y_sign > 0 else
            "minus" if preferred_y_sign and preferred_y_sign < 0 else None
        ),
        "preferred_yaw_sign": "plus" if preferred_yaw_sign > 0 else "minus",
        "adaptive_lateral_magnitudes_m": list(ADAPTIVE_LATERAL_MAGNITUDES_M),
        "adaptive_lateral_candidates_generated": adaptive_lateral_candidate_names,
        "mixed_candidates_generated": mixed_candidate_names,
        "full_cartesian_product_used": False,
    }

    candidate_rows = [
        core.candidate_csv_row(candidate, reference) for candidate in candidates
    ]
    pareto_by_name = {row["candidate_name"]: row for row in pareto_rows}
    coarse_by_name = {c["name"]: c for c in candidates}
    for row in candidate_rows:
        row.update(pareto_by_name.get(row["candidate_name"], {}))
        c = coarse_by_name[row["candidate_name"]]
        row.update(c.get("corner_rmse_policy_diagnostics", {}))
        row["v11_candidate_family"] = c.get("v11_candidate_family")
        row.update(c.get("v11_far_field_policy_diagnostics", {}))
        row["coarse_motion_valid"] = c.get("coarse_motion_valid", False)
        row["coarse_motion_failed_gates"] = c.get("coarse_motion_failed_gates", [])
        row["historical_area_handoff_gate_pass"] = c.get(
            "historical_predicted_area_in_handoff_range"
        )
        roundtrip_policy = c.get("candidate_mount_roundtrip_policy", {})
        row["candidate_roundtrip_historical_rotation_gate_pass"] = (
            roundtrip_policy.get("historical_rotation_gate_pass")
        )
        row["candidate_roundtrip_matrix_identity_pass"] = (
            roundtrip_policy.get("matrix_identity_pass")
        )
        row["candidate_roundtrip_effective_rotation_gate_pass"] = (
            roundtrip_policy.get("effective_rotation_gate_pass")
        )
        row["candidate_roundtrip_relative_rotation_matrix_max_abs_error"] = (
            roundtrip_policy.get("relative_rotation_matrix_max_abs_error")
        )
        row["candidate_roundtrip_relative_translation_norm_m"] = (
            roundtrip_policy.get("relative_translation_norm_m")
        )
        row["selected_next_state"] = bool(
            selected and row["candidate_name"] == selected["name"]
        )
        row["closed_loop_state_label"] = state_label

    return candidates, selected, selection, candidate_rows


def frozen_v11_prefix_matches(
    sample_id: str, action_history: list[dict[str, Any]]
) -> bool:
    """Require exact selected-action provenance before using state-specific evidence."""
    root = FROZEN_V11_ROOTS.get(sample_id)
    if root is None or not root.is_dir():
        return False
    for record in action_history:
        selection_path = root / record["state_label"] / "selection.json"
        if not selection_path.is_file():
            return False
        frozen = json.loads(selection_path.read_text(encoding="utf-8"))
        expected = v12sup.normalize_action_label(
            frozen.get("selected_candidate_name")
        )
        if expected != v12sup.normalize_action_label(
            record.get("selected_action_label")
        ):
            return False
    return True


def handoff_state_metrics(measured: dict[str, Any]) -> dict[str, Any]:
    """Expose current state through the existing controller-specific metrics."""
    corner_goal_area = readiness.polygon_area(
        v12sup.legacy_json_cell_compatible(
            measured.get("aligned_goal_ordered_corners_uv")
        )
    )
    contour_ratio, contour_signed, contour_abs = readiness.area_metrics(
        measured.get("area_px"), corner_goal_area
    )
    moment_ratio, moment_signed, moment_abs = readiness.area_metrics(
        measured.get("moment_area_px"), measured.get("analytical_goal_area_px")
    )
    try:
        moment = readiness.moment_metrics_for_v11_state(measured)
    except Exception as exc:
        moment = {
            "moment_native_weighted_error_norm": None,
            "moment_interaction_rank": None,
            "moment_interaction_condition": None,
            "abs_moment_error_xg": None,
            "moment_metric_exception": f"{type(exc).__name__}: {exc}",
        }
    depth = measured.get("depth_statistics") or {}
    return {
        "centroid_error_px": float(measured["generated_goal_centroid_error_px"]),
        "absolute_relative_area_error": float(
            measured["absolute_relative_area_error"]
        ),
        "absolute_c2_error_deg": float(
            measured["absolute_c2_goal_relative_orientation_error_deg"]
        ),
        "corner_rmse_px": float(measured["ordered_corner_rmse_px"]),
        "visibility_margin_px": float(measured["visibility_margin_px"]),
        "corner_native_error": readiness.finite_float(
            measured.get("ordered_corner_rmse_norm")
        ),
        "moment_native_error": readiness.finite_float(
            moment.get("moment_native_weighted_error_norm")
        ),
        "contour_area_ratio": contour_ratio,
        "contour_signed_area_error_percent": contour_signed,
        "contour_abs_area_error_percent": contour_abs,
        "moment_area_ratio": moment_ratio,
        "moment_signed_area_error_percent": moment_signed,
        "moment_abs_area_error_percent": moment_abs,
        "corner_rank": readiness.finite_float(
            measured.get("interaction_matrix_rank")
        ),
        "corner_condition": readiness.finite_float(
            measured.get("interaction_matrix_condition")
        ),
        "moment_rank": readiness.finite_float(
            moment.get("moment_interaction_rank")
        ),
        "moment_condition": readiness.finite_float(
            moment.get("moment_interaction_condition")
        ),
        "depth_min_m": readiness.finite_float(depth.get("minimum_m")),
        "depth_median_m": readiness.finite_float(depth.get("median_m")),
        "depth_max_m": readiness.finite_float(depth.get("maximum_m")),
        "abs_moment_error_xg": readiness.finite_float(
            moment.get("abs_moment_error_xg")
        ),
        **moment,
    }


def evaluate_handoff_support_for_supervisor(
    *,
    sample_id: str,
    evidence_state_label: str,
    state: dict[str, Any],
    action_history: list[dict[str, Any]],
    empirical_rows: list[dict[str, Any]],
    empirical_regions: dict[str, dict[str, Any] | None],
    allow_frozen_exact_evidence: bool,
) -> dict[str, dict[str, Any]]:
    prefix_matches = bool(
        allow_frozen_exact_evidence
        and frozen_v11_prefix_matches(sample_id, action_history)
    )
    return {
        controller: v12sup.evaluate_controller_handoff_support(
            sample_id=sample_id,
            evidence_state_label=evidence_state_label,
            state=state,
            controller=controller,
            empirical_rows=empirical_rows,
            empirical_region=empirical_regions[controller],
            frozen_v11_prefix_matches=prefix_matches,
        )
        for controller in ("corner", "moment")
    }


def build_v12_recovery_candidates(
    *,
    recovery_type: str,
    state_label: str,
    measured: dict[str, Any],
    camera_optical: np.ndarray,
    audit: dict[str, Any],
    mount: np.ndarray,
    top_points_world: np.ndarray,
    desired_moments: dict[str, Any],
    goal_quad: np.ndarray,
    learned: Any,
    world_T_base: np.ndarray,
    ik_solver: Any,
    q_dataset_initial: np.ndarray,
    q_state: np.ndarray,
    output_dir: Path,
    existing_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Generate a small recovery-only neighborhood through the proven evaluator."""
    common = {
        "h0": measured,
        "h0_camera_optical": camera_optical,
        "mount": mount,
        "camera_interpretation": audit["selected_camera_interpretation"],
        "ee_interpretation": audit["selected_ee_interpretation"],
        "top_points_world": top_points_world,
        "desired_angle_deg": float(desired_moments["principal_angle_deg"]),
        "desired_moments": desired_moments,
        "goal_quad": goal_quad,
        "learned": learned,
        "world_T_base": world_T_base,
        "ik_solver": ik_solver,
        "q_current": q_dataset_initial,
        "q_h0": q_state,
        "output_dir": output_dir,
    }

    def request(
        label: str, rotation_deg: float, translation: tuple[float, float, float]
    ) -> dict[str, Any]:
        candidate = core.evaluate_candidate(
            name=f"{state_label}_v12_{label}",
            family=f"v12_{recovery_type}",
            rotation_deg=float(rotation_deg),
            local_translation_m=tuple(float(value) for value in translation),
            **common,
        )
        candidate["v12_recovery_type"] = recovery_type
        candidate["v12_recovery_probe"] = {
            "rotation_deg": float(rotation_deg),
            "local_camera_translation_m": list(translation),
        }
        candidate.update(coarse_motion_gate_result(candidate))
        return candidate

    valid_existing = [
        candidate
        for candidate in existing_candidates
        if not candidate.get("is_h0_reference")
        and candidate.get("coarse_motion_valid", False)
    ]

    if recovery_type == "orientation_coupled_recovery":
        yaw_probes = [
            candidate
            for candidate in existing_candidates
            if candidate.get("family") == "optical_z_sign_probe"
        ]
        if not yaw_probes:
            return []
        reducing_probe = min(
            yaw_probes,
            key=lambda candidate: float(
                candidate["predicted"]["absolute_c2_error_deg"]
            ),
        )
        reducing_sign = 1.0 if float(
            reducing_probe["requested_optical_z_rotation_deg"]
        ) > 0.0 else -1.0
        compensation: list[tuple[str, tuple[float, float, float]]] = [
            ("pure", (0.0, 0.0, 0.0))
        ]
        for axis_index, axis_name in enumerate(("x", "y", "z")):
            probes = [
                candidate
                for candidate in valid_existing
                if "_fine" in str(candidate.get("family", ""))
                and np.count_nonzero(
                    np.abs(
                        np.asarray(
                            candidate["requested_local_camera_translation_m"],
                            dtype=float,
                        )
                    )
                    > 1e-12
                ) == 1
                and abs(
                    float(candidate["requested_local_camera_translation_m"][axis_index])
                ) > 1e-12
            ]
            if probes:
                best = min(
                    probes,
                    key=lambda candidate: (
                        float(candidate["predicted"]["generated_goal_centroid_error_px"]),
                        float(candidate["predicted"]["absolute_relative_area_error"]),
                        float(candidate["predicted"]["absolute_c2_error_deg"]),
                    ),
                )
                compensation.append(
                    (
                        f"compensate_{axis_name}",
                        tuple(best["requested_local_camera_translation_m"]),
                    )
                )
        candidates = []
        for magnitude in V12_ORIENTATION_RECOVERY_YAW_MAGNITUDES_DEG:
            for tag, translation in compensation:
                candidates.append(
                    request(
                        f"orientation_{tag}_{magnitude:g}deg",
                        reducing_sign * magnitude,
                        translation,
                    )
                )
        return candidates

    if recovery_type == "centroid_scale_coupled_recovery":
        axis_best: dict[str, dict[str, Any]] = {}
        for axis_index, axis_name in enumerate(("x", "y", "z")):
            probes = [
                candidate
                for candidate in valid_existing
                if np.count_nonzero(
                    np.abs(
                        np.asarray(
                            candidate["requested_local_camera_translation_m"],
                            dtype=float,
                        )
                    )
                    > 1e-12
                ) == 1
                and abs(
                    float(candidate["requested_local_camera_translation_m"][axis_index])
                ) > 1e-12
            ]
            if probes:
                axis_best[axis_name] = min(
                    probes,
                    key=lambda candidate: (
                        float(
                            candidate["predicted"][
                                "generated_goal_centroid_error_px"
                                if axis_name != "z"
                                else "absolute_relative_area_error"
                            ]
                        ),
                        float(candidate["predicted"]["ordered_corner_rmse_px"]),
                    ),
                )
        if "z" not in axis_best or not ({"x", "y"} & set(axis_best)):
            return []
        candidates = []
        lateral_sets = [(axis, axis_best[axis]) for axis in ("x", "y") if axis in axis_best]
        for scale in V12_RECOVERY_TRANSLATION_SCALES:
            z = scale * np.asarray(
                axis_best["z"]["requested_local_camera_translation_m"], dtype=float
            )
            for axis, lateral_candidate in lateral_sets:
                lateral = scale * np.asarray(
                    lateral_candidate["requested_local_camera_translation_m"],
                    dtype=float,
                )
                combined = lateral + z
                candidates.append(
                    request(
                        f"centroid_scale_{axis}z_scale_{scale:g}",
                        0.0,
                        tuple(combined),
                    )
                )
            if len(lateral_sets) == 2:
                combined = z.copy()
                for _axis, lateral_candidate in lateral_sets:
                    combined += scale * np.asarray(
                        lateral_candidate["requested_local_camera_translation_m"],
                        dtype=float,
                    )
                candidates.append(
                    request(
                        f"centroid_scale_xyz_scale_{scale:g}",
                        0.0,
                        tuple(combined),
                    )
                )
        return candidates

    return []


def select_v12_recovery_candidate(
    *,
    candidates: list[dict[str, Any]],
    reference: dict[str, Any],
    residual_status_rows: dict[str, dict[str, Any]],
    recovery_type: str,
    primary_residual: str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]:
    """Apply hard gates, hold protection, and Pareto selection without weighting."""
    ref = reference["predicted"]
    required_margin = COARSE_MIN_VISIBILITY_RETENTION_FRACTION * float(
        ref["visibility_margin_px"]
    )
    rmse_limit = float(ref["ordered_corner_rmse_px"]) * (
        1.0 + ACTIVE_MODE_MAX_CORNER_RMSE_GROWTH_FRACTION
    )
    key_for = {
        "centroid": "generated_goal_centroid_error_px",
        "area": "absolute_relative_area_error",
        "c2": "absolute_c2_error_deg",
    }
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        pred = candidate["predicted"]
        improvements = {
            name: float(ref[key]) - float(pred[key]) for name, key in key_for.items()
        }
        meaningful = {
            name: improvements[name]
            >= float(residual_status_rows[name]["meaningful_improvement"])
            for name in key_for
        }
        hold = {
            name: float(pred[key_for[name]])
            <= float(residual_status_rows[name]["hold_threshold"])
            for name in key_for
            if residual_status_rows[name]["status"] == "satisfied"
        }
        active_growth = {
            name: (
                float(pred[key_for[name]]) - float(ref[key_for[name]])
            )
            / max(float(ref[key_for[name]]), 1e-12)
            for name in key_for
            if residual_status_rows[name]["status"] == "active"
        }
        checks = {
            "coarse_motion_valid": bool(candidate.get("coarse_motion_valid", False)),
            "visibility_retention_pass": float(pred["visibility_margin_px"])
            >= required_margin,
            "corner_rmse_guard_pass": float(pred["ordered_corner_rmse_px"])
            <= rmse_limit,
            "satisfied_residual_hold_pass": all(hold.values()),
        }
        if recovery_type == "orientation_coupled_recovery":
            checks.update(
                {
                    "c2_meaningfully_improves": meaningful["c2"],
                    "centroid_protected": hold.get(
                        "centroid",
                        active_growth.get("centroid", 0.0)
                        <= MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION,
                    ),
                    "scale_protected": hold.get(
                        "area",
                        active_growth.get("area", 0.0)
                        <= MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION,
                    ),
                }
            )
        else:
            centroid_nonmaterial = float(pred[key_for["centroid"]]) <= float(
                ref[key_for["centroid"]]
            ) + float(residual_status_rows["centroid"]["meaningful_improvement"])
            area_nonmaterial = float(pred[key_for["area"]]) <= float(
                ref[key_for["area"]]
            ) + float(residual_status_rows["area"]["meaningful_improvement"])
            checks.update(
                {
                    "centroid_or_scale_meaningfully_improves": meaningful["centroid"]
                    or meaningful["area"],
                    "other_coupled_residual_does_not_materially_regress": (
                        (meaningful["centroid"] and area_nonmaterial)
                        or (meaningful["area"] and centroid_nonmaterial)
                    ),
                    "c2_protected": hold.get(
                        "c2",
                        active_growth.get("c2", 0.0)
                        <= MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION,
                    ),
                }
            )
        row = {
            "candidate_label": candidate["name"],
            "recovery_type": recovery_type,
            "camera_delta_or_probe": candidate.get("v12_recovery_probe"),
            "predicted_centroid_error_px": float(
                pred["generated_goal_centroid_error_px"]
            ),
            "predicted_absolute_scale_error": float(
                pred["absolute_relative_area_error"]
            ),
            "predicted_absolute_c2_error_deg": float(
                pred["absolute_c2_error_deg"]
            ),
            "predicted_corner_rmse_px": float(pred["ordered_corner_rmse_px"]),
            "predicted_visibility_margin_px": float(pred["visibility_margin_px"]),
            "meaningful_improvement_flags": meaningful,
            "hold_band_flags": hold,
            "checks": checks,
            "all_pre_pareto_checks_pass": all(checks.values()),
            "coarse_motion_failed_gates": candidate.get(
                "coarse_motion_failed_gates", []
            ),
            "delta_q_norm_rad": candidate.get("delta_q_from_h0_norm_rad"),
            "delta_q_max_abs_rad": candidate.get("delta_q_from_h0_max_abs_rad"),
        }
        rows.append(row)

    pre_pareto = [row for row in rows if row["all_pre_pareto_checks_pass"]]
    pareto_input = [
        {
            "candidate_label": row["candidate_label"],
            "centroid": row["predicted_centroid_error_px"],
            "area": row["predicted_absolute_scale_error"],
            "c2": row["predicted_absolute_c2_error_deg"],
        }
        for row in pre_pareto
    ]
    pareto_input.append(
        {
            "candidate_label": "current_state_reference",
            "centroid": float(ref[key_for["centroid"]]),
            "area": float(ref[key_for["area"]]),
            "c2": float(ref[key_for["c2"]]),
        }
    )
    pareto_names = v12sup.pareto_nondominated_candidate_names(
        pareto_input, ("centroid", "area", "c2")
    )
    viable = []
    by_name = {candidate["name"]: candidate for candidate in candidates}
    for row in rows:
        row["pareto_nondominated"] = row["candidate_label"] in pareto_names
        row["selected"] = False
        failed = [name for name, passed in row["checks"].items() if not passed]
        if not row["pareto_nondominated"]:
            failed.append("pareto_dominated_by_candidate_or_current_state")
        row["rejection_reason"] = failed
        if not failed:
            viable.append(by_name[row["candidate_label"]])

    selected = None
    if viable:
        if recovery_type == "orientation_coupled_recovery":
            order = ("c2", "centroid", "area")
        else:
            first = primary_residual if primary_residual in {"centroid", "area"} else "area"
            second = "centroid" if first == "area" else "area"
            order = (first, second, "c2")
        selected = min(
            viable,
            key=lambda candidate: tuple(
                float(candidate["predicted"][key_for[name]]) for name in order
            )
            + (
                float(candidate["predicted"]["ordered_corner_rmse_px"]),
                -float(candidate["predicted"]["visibility_margin_px"]),
                float(candidate["delta_q_from_h0_norm_rad"]),
                candidate["name"],
            ),
        )
        for row in rows:
            row["selected"] = row["candidate_label"] == selected["name"]
        selected["v12_recovery_selection_diagnostics"] = next(
            row for row in rows if row["selected"]
        )

    summary = {
        "recovery_type": recovery_type,
        "candidate_count": len(candidates),
        "viable_candidate_names": [candidate["name"] for candidate in viable],
        "selected_candidate_name": selected["name"] if selected else None,
        "candidate_diagnostics": rows,
        "pareto_keys": ["centroid", "area", "c2"],
        "weighted_score_used": False,
        "existing_v11_hard_gates_reused": True,
        "existing_v11_hold_bands_reused": True,
        "existing_v11_visibility_retention_fraction": (
            COARSE_MIN_VISIBILITY_RETENTION_FRACTION
        ),
        "existing_v11_corner_rmse_growth_fraction": (
            ACTIVE_MODE_MAX_CORNER_RMSE_GROWTH_FRACTION
        ),
    }
    return selected, summary, rows



def resolve_live_mount_with_retry(
    *,
    state_label: str,
    world: Any,
    stage: Any,
    UsdGeom: Any,
    Usd: Any,
    camera_path: str,
    ee_path: str,
    mount: np.ndarray,
    output_dir: Path,
    max_retries: int = 3,
    extra_render_steps_per_retry: int = 8,
) -> dict[str, Any]:
    """Resolve camera/EE convention robustly after articulation motion.

    Isaac/USD transforms can occasionally be sampled on adjacent update frames
    immediately after a commanded settle. Since S0/S1 pass the exact same mount
    test and S2 failed only after a second move, v3 treats a first failed audit
    as a synchronization diagnostic rather than immediate evidence of a bad
    transform. It advances a few rendered frames and retries the unchanged
    authoritative mount-consistency test. No tolerance is relaxed.
    """
    attempts: list[dict[str, Any]] = []
    last_audit: dict[str, Any] | None = None

    for attempt in range(max_retries + 1):
        audit = h1diag.resolve_live_h0_camera_convention(
            stage=stage,
            UsdGeom=UsdGeom,
            Usd=Usd,
            camera_path=camera_path,
            ee_path=ee_path,
            tcp_T_camera_optical=mount,
        )
        last_audit = audit
        attempts.append(
            {
                "attempt": attempt,
                "final_mount_consistency_pass": bool(
                    audit.get("final_mount_consistency_pass", False)
                ),
                "final_mount_consistency": audit.get("final_mount_consistency"),
                "selected_camera_interpretation": audit.get(
                    "selected_camera_interpretation"
                ),
                "selected_ee_interpretation": audit.get(
                    "selected_ee_interpretation"
                ),
            }
        )

        strict_pass = bool(audit.get("final_mount_consistency_pass", False))

        # The legacy angular residual is obtained through an acos-style conversion.
        # For rotations that are numerically identity, floating-point roundoff can
        # report ~1.2e-6 deg even when the relative matrix differs from I only at
        # ~1e-15. v4 therefore adds a matrix-space numerical-equivalence check;
        # it does NOT relax physical translation/rotation tolerances.
        comparison = audit.get("final_mount_consistency", {}) or {}
        relative = np.asarray(
            comparison.get("source_inverse_times_target", np.eye(4)),
            dtype=float,
        ).reshape(4, 4)
        relative_R = relative[:3, :3]
        relative_t = relative[:3, 3]
        matrix_identity_pass = bool(
            np.all(np.isfinite(relative_R))
            and np.all(np.isfinite(relative_t))
            and np.allclose(relative_R, np.eye(3), rtol=0.0, atol=1e-12)
            and np.linalg.norm(relative_t) <= 1e-12
        )

        attempts[-1]["strict_legacy_pass"] = strict_pass
        attempts[-1]["matrix_identity_numerical_pass"] = matrix_identity_pass
        attempts[-1]["relative_rotation_matrix_max_abs_error"] = float(
            np.max(np.abs(relative_R - np.eye(3)))
        )
        attempts[-1]["relative_translation_norm_m"] = float(
            np.linalg.norm(relative_t)
        )

        if strict_pass or matrix_identity_pass:
            audit = dict(audit)
            audit["final_mount_consistency_pass_strict_legacy"] = strict_pass
            audit["final_mount_consistency_pass_matrix_numerical"] = matrix_identity_pass
            audit["final_mount_consistency_pass_effective"] = True
            audit["mount_retry_diagnostics"] = {
                "state_label": state_label,
                "attempt_count": attempt + 1,
                "extra_render_steps_used": attempt * extra_render_steps_per_retry,
                "physical_tolerances_relaxed": False,
                "acceptance_basis": (
                    "strict_legacy_angular_test"
                    if strict_pass
                    else "relative_transform_numerically_identity"
                ),
                "matrix_identity_atol": 1e-12,
                "attempts": attempts,
            }
            return audit

        if attempt < max_retries:
            for _ in range(extra_render_steps_per_retry):
                world.step(render=True)

    diagnostic = {
        "state_label": state_label,
        "attempt_count": len(attempts),
        "extra_render_steps_used": max_retries * extra_render_steps_per_retry,
        "physical_tolerances_relaxed": False,
        "matrix_identity_atol": 1e-12,
        "attempts": attempts,
        "final_audit": last_audit,
    }
    write_json(output_dir / f"{state_label}_mount_consistency_failure.json", diagnostic)
    raise RuntimeError(
        f"{state_label}: live camera/EE mount consistency failed after "
        f"{len(attempts)} unchanged-tolerance audits; diagnostics saved"
    )


def _csv_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def offline_candidate_from_row(row: dict[str, str]) -> dict[str, Any]:
    return {
        "name": row["candidate_name"],
        "family": row.get("family", "offline_replay"),
        "is_h0_reference": _csv_bool(row.get("is_h0_reference", "false")),
        "coarse_motion_valid": _csv_bool(row.get("coarse_motion_valid", "false")),
        "coarse_motion_failed_gates": row.get("coarse_motion_failed_gates", ""),
        "delta_q_from_h0_norm_rad": float(row.get("delta_q_from_h0_norm_rad") or 0.0),
        "delta_q_from_h0_max_abs_rad": float(row.get("delta_q_from_h0_max_abs_rad") or 0.0),
        "predicted": {
            "generated_goal_centroid_error_px": float(row["generated_goal_centroid_error_px"]),
            "absolute_relative_area_error": float(row["absolute_relative_area_error"]),
            "absolute_c2_error_deg": float(row["predicted_absolute_c2_error_deg"]),
            "ordered_corner_rmse_px": float(row["predicted_corner_rmse_px"]),
            "visibility_margin_px": float(row["predicted_visibility_margin_px"]),
        },
    }


def run_offline_state_policy_replay(
    state_dir: Path,
    prev_state_dir: Path | None = None,
) -> dict[str, Any]:
    metrics_path = state_dir / "actual_state_metrics.json"
    sweep_path = state_dir / "candidate_sweep.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not sweep_path.is_file():
        raise FileNotFoundError(sweep_path)

    measured = json.loads(metrics_path.read_text())
    reference = {
        "name": f"{state_dir.name}_actual_reference",
        "family": "offline_actual_state_reference",
        "is_h0_reference": True,
        "coarse_motion_valid": False,
        "delta_q_from_h0_norm_rad": 0.0,
        "delta_q_from_h0_max_abs_rad": 0.0,
        "predicted": {
            "generated_goal_centroid_error_px": float(measured["generated_goal_centroid_error_px"]),
            "absolute_relative_area_error": float(measured["absolute_relative_area_error"]),
            "absolute_c2_error_deg": float(measured["absolute_c2_goal_relative_orientation_error_deg"]),
            "ordered_corner_rmse_px": float(measured["ordered_corner_rmse_px"]),
            "visibility_margin_px": float(measured["visibility_margin_px"]),
        },
    }
    with sweep_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    candidates = [
        offline_candidate_from_row(row)
        for row in rows
        if not _csv_bool(row.get("is_h0_reference", "false"))
    ]

    previous_status = None
    if prev_state_dir is not None:
        prev_metrics_path = prev_state_dir / "actual_state_metrics.json"
        if not prev_metrics_path.is_file():
            raise FileNotFoundError(prev_metrics_path)
        prev_measured = json.loads(prev_metrics_path.read_text())
        prev_reference = {
            "predicted": {
                "generated_goal_centroid_error_px": float(
                    prev_measured["generated_goal_centroid_error_px"]
                ),
                "absolute_relative_area_error": float(
                    prev_measured["absolute_relative_area_error"]
                ),
                "absolute_c2_error_deg": float(
                    prev_measured["absolute_c2_goal_relative_orientation_error_deg"]
                ),
                "ordered_corner_rmse_px": float(
                    prev_measured["ordered_corner_rmse_px"]
                ),
                "visibility_margin_px": float(prev_measured["visibility_margin_px"]),
            }
        }
        # Reconstruct the previous state's classification assuming its own predecessor
        # had already established any satisfied residuals. For the intended S7->S8
        # replay this preserves centroid/C2 satisfaction inside the hold band.
        previous_status = residual_status(prev_reference)
        for name, row in previous_status.items():
            if row["value"] <= row["hold_threshold"]:
                # If a feature is inside the hold band and was demonstrably satisfied
                # in the live trajectory, the supplied previous state acts as memory.
                # The tighter threshold still controls first entry in live operation.
                if row["value"] <= row["satisfied_threshold"]:
                    row["status"] = "satisfied"

    selected, selection, pareto = select_coarse_progress_candidate(
        candidates, reference, previous_status
    )
    result = {
        "mode": "offline_state_policy_replay",
        "state_dir": str(state_dir),
        "prev_state_dir": str(prev_state_dir) if prev_state_dir is not None else None,
        "reference": reference,
        "selection": selection,
        "selected_candidate": selected,
        "pareto_rows": pareto,
    }
    write_json(state_dir / "v11_offline_policy_replay.json", result)
    print("=== v11 Offline Active-Residual Policy Replay ===")
    print("state:", state_dir.name)
    print("residual status:", selection.get("residual_status"))
    print("policy mode:", selection.get("policy_mode"))
    print("viable:", selection.get("viable_candidate_names", []))
    print("selected:", selection.get("selected_candidate_name"))
    print("saved:", state_dir / "v11_offline_policy_replay.json")
    return result



def configure_modules(args: argparse.Namespace, metadata: dict[str, Any], output_dir: Path):
    import run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1 as geometry

    learned, replay, v8, base = geometry.learned, geometry.replay, geometry.v8, geometry.base
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])

    geometry.SAMPLE_ID = args.sample_id
    geometry.SAMPLE_DIR = args.sample_dir
    geometry.OUTPUT_DIR = output_dir
    geometry.DEFAULT_OUTPUT_DIR = output_dir

    learned.SAMPLE_ID = args.sample_id
    learned.SAMPLE_DIR = args.sample_dir
    learned.DATASET_SAMPLE_DIR = args.sample_dir
    learned.OUTPUT_DIR = output_dir
    learned.configure_analytical_corner_object_dimensions(dimensions)

    replay.SAMPLE_ID = args.sample_id
    replay.SAMPLE_DIR = args.sample_dir
    replay.OUTPUT_DIR = output_dir

    v8.SAMPLE_DIR = args.sample_dir
    v8.OUTPUT_DIR = output_dir
    v8.num.ARTIFACT_MODE = "full"

    base.METADATA_PATH = args.sample_dir / "metadata.json"
    base.SCENE_USD = Path(metadata["scene_path"]).expanduser().resolve()
    base.ROBOT_PATH = str(metadata.get("robot_path", "/World/ur10"))
    base.CAMERA_PATH = str(
        metadata.get("camera_path", "/World/ur10/ee_link/EIH_Camera")
    )
    base.CUBE_PATH = str(metadata.get("cube_path", "/World/object_cube"))
    learned.CAMERA_PRIM_PATH = base.CAMERA_PATH
    return geometry, learned, replay, v8, base


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    metadata = json.loads((args.sample_dir / "metadata.json").read_text())
    dimensions = tuple(float(value) for value in metadata["object_dimensions_m"])
    q_dataset_initial = np.asarray(metadata["current_joints"], dtype=float).reshape(6)
    mount = np.asarray(metadata["tcp_T_camera_optical"], dtype=float).reshape(4, 4)

    verified_orientation = json.loads(shadow.ORIENTATION_JSON.read_text())
    verified_mount = np.asarray(
        verified_orientation["fixed_tcp_T_camera_optical"], dtype=float
    ).reshape(4, 4)
    if not np.allclose(mount, verified_mount, atol=1e-9):
        raise RuntimeError("Sample mount differs from authoritative fixed mount")

    output_dir = args.run_output_dir
    output_dir.mkdir(parents=True)
    geometry, learned, replay, v8, base = configure_modules(
        args, metadata, output_dir
    )

    # Generate the analytical task goal ONCE. This remains fixed through all Sk.
    goal_legacy, goal_quad, goal_corner_norm, goal_mask, goal_record = (
        geometry.build_geometry_adaptive_goal_reference(
            sample_id=args.sample_id,
            output_dir=output_dir / "fixed_analytical_goal",
            required_margin_px=args.goal_margin_px,
            authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
            orientation_json=shadow.ORIENTATION_JSON,
            metadata=metadata,
        )
    )
    desired_moments = compute_moment_visual_features(goal_mask, h1diag.INTRINSICS)
    goal_quad = np.asarray(goal_quad, dtype=float).reshape(4, 2)

    print(f"[closed-loop] opening {args.sample_id} scene")
    print("[closed-loop] analytical goal generated once and frozen for this run")
    base.open_stage(str(base.SCENE_USD))
    world = base.World(stage_units_in_meters=1.0)
    robot = world.scene.add(
        base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10")
    )
    world.reset()
    from pxr import Gf, Usd, UsdGeom

    stage = world.stage
    object_geometry = geometry.configure_runtime_object_geometry(
        stage=stage,
        world=world,
        Usd=Usd,
        UsdGeom=UsdGeom,
        Gf=Gf,
        prim_path=base.CUBE_PATH,
        requested_object_dimensions_m=dimensions,
    )
    try:
        robot.initialize()
    except Exception:
        pass
    base.setup_default_lighting(stage)
    base.set_cube_pose_usd(stage, metadata["current_cube_pose"])
    for _ in range(40):
        world.step(render=True)

    try:
        from isaacsim.robot_motion.motion_generation import (
            ArticulationKinematicsSolver,
            LulaKinematicsSolver,
            load_supported_lula_kinematics_solver_config,
        )
    except Exception:
        from omni.isaac.motion_generation import (
            ArticulationKinematicsSolver,
            LulaKinematicsSolver,
            load_supported_lula_kinematics_solver_config,
        )

    lula = LulaKinematicsSolver(
        **load_supported_lula_kinematics_solver_config("UR10")
    )
    ik_solver = ArticulationKinematicsSolver(
        robot, lula, initializer.EE_FRAME_NAME
    )
    live_runtime_context = getattr(args, "live_runtime_context", None)
    if live_runtime_context is not None:
        if not isinstance(live_runtime_context, dict):
            raise TypeError("live_runtime_context must be a mutable dictionary")
        live_runtime_context.update(
            {
                "world": world,
                "robot": robot,
                "stage": stage,
                "geometry": geometry,
                "learned": learned,
                "replay": replay,
                "v8": v8,
                "base": base,
                "object_geometry": object_geometry,
                "metadata": metadata,
                "q_dataset_initial": q_dataset_initial.copy(),
                "ik_solver": ik_solver,
            }
        )
    empirical_handoff_rows = v12sup.read_empirical_handoff_rows(
        EMPIRICAL_HANDOFF_ROWS_CSV
    )
    empirical_regions = {
        controller: v12sup.load_empirical_region(path)
        for controller, path in HISTORICAL_REGION_JSON.items()
    }

    summary: dict[str, Any] = {
        "sample_id": args.sample_id,
        "pipeline": "analytical_goal_closed_loop_initializer_dataset_B_v12_strict_instantaneous_completion_experiment",
        "receding_horizon_locality_experiment_enabled": True,
        "cumulative_s0_maxabs_gate_ignored_for_live_coarse_motion": True,
        "ignored_cumulative_s0_gate": RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE,
        "candidates_restored_because_only_cumulative_s0_maxabs_gate_failed": 0,
        "receding_horizon_locality_restoration_events": [],
        "generic_exact_cycle_family_exclusion_enabled": True,
        "cycle_family_exclusion_events": [],
        "strict_instantaneous_completion_experiment": {
            "enabled": True,
            "raw_thresholds": {
                "centroid_px": float(
                    ACTIVE_RESIDUAL_SPECS["centroid"]["satisfied"]
                ),
                "area_abs_relative": float(
                    ACTIVE_RESIDUAL_SPECS["area"]["satisfied"]
                ),
                "c2_deg": float(ACTIVE_RESIDUAL_SPECS["c2"]["satisfied"]),
            },
            "residual_hysteresis_modified": False,
            "selection_semantics_modified": False,
            "new_thresholds_introduced": False,
            "sample_id_used_for_completion": False,
            "raw_miss_selection_activation": {
                "enabled": True,
                "temporary_decision_view_only": True,
                "normal_hysteretic_active_residuals_take_precedence": True,
                "hysteresis_state_mutated": False,
                "existing_selector_reused": True,
                "new_thresholds_introduced": False,
                "weighted_score_introduced": False,
                "sample_id_used": False,
            },
        },
        "number_of_hysteretic_completion_suppressions": 0,
        "states_where_hysteretic_completion_was_suppressed": [],
        "first_suppression_state": None,
        "final_strict_instantaneous_completion": None,
        "final_raw_values": None,
        "final_residual_statuses": None,
        "raw_miss_activation_count": 0,
        "raw_miss_activation_states": [],
        "raw_miss_selected_actions": [],
        "first_raw_miss_activation_state": None,
        "strict_instantaneous_completion_reached": False,
        "strict_instantaneous_completion_state": None,
        "final_raw_residuals": None,
        "one_shot_hold_excursion": {
            "enabled": True,
            "trigger_state_label": None,
            "trigger_reason": "not_triggered",
            "action_executed": False,
            "fresh_reobservation_performed": False,
            "one_shot_consumed": False,
            "second_excursion_allowed": False,
            "new_thresholds_introduced": False,
            "weighted_score_introduced": False,
            "sample_id_used": False,
            "post_excursion_state_label": None,
            "post_excursion_residuals": None,
            "post_excursion_residual_status": None,
            "previously_satisfied_residuals_reactivated": [],
            "did_normal_selector_resume": False,
            "next_normal_selected_candidate": None,
            "eventual_stop_reason": None,
            "eventual_final_state_label": None,
        },
        "historical_one_shot_initializer_executed": False,
        "mount_consistency_policy": {
            "authoritative_mount_unchanged": True,
            "numerical_tolerances_relaxed": False,
            "relative_transform_identity_override_enabled": True,
            "relative_transform_identity_atol": 1e-12,
            "post_motion_retry_enabled": True,
            "max_retries": 3,
            "extra_render_steps_per_retry": 8,
        },
        "ibvs_executed": False,
        "active_residual_policy": {
            "enabled": True,
            "thresholds_provisional_not_frozen": True,
            "hysteresis_enabled": True,
            "adaptive_depth_candidates_m": list(ADAPTIVE_DEPTH_MAGNITUDES_M),
            "candidate_roundtrip_matrix_identity_override_enabled": True,
            "candidate_roundtrip_matrix_identity_atol": CANDIDATE_ROUNDTRIP_IDENTITY_ATOL,
            "candidate_roundtrip_physical_tolerance_relaxed": False,
            "centroid_satisfied_px": 10.0,
            "centroid_hold_px": 20.0,
            "c2_satisfied_deg": 5.0,
            "c2_hold_deg": 10.0,
            "area_satisfied_fraction": 0.10,
            "area_hold_fraction": 0.20,
        },
        "corner_rmse_policy": dict(CORNER_RMSE_POLICY),
        "far_field_coupled_policy": {
            "enabled_outside_all_hold_bands": True,
            "near_goal_v10_contraction_preserved": True,
            "adaptive_lateral_magnitudes_m": list(
                ADAPTIVE_LATERAL_MAGNITUDES_M
            ),
            "max_nonprimary_normalized_severity_growth_fraction": (
                MAX_NONPRIMARY_NORMALIZED_SEVERITY_GROWTH_FRACTION
            ),
            "dominance_inversion_guard_enabled": True,
            "structured_mixed_candidates_enabled": True,
            "weighted_global_objective_used": False,
        },
        "coarse_motion_vs_handoff_policy": {
            "coarse_motion_area_handoff_gate_used": False,
            "historical_area_handoff_gate_retained_as_diagnostic": True,
            "handoff_readiness_evaluated_separately": True,
        },
        "v12_cycle_aware_supervisor": {
            "enabled": True,
            "frozen_v11_behavior_is_default": True,
            "cycle_periods": list(V12_CYCLE_PERIODS),
            "cycle_required_repetitions": V12_CYCLE_REQUIRED_REPETITIONS,
            "cycle_minimum_distinct_actions": V12_CYCLE_MIN_DISTINCT_ACTIONS,
            "single_reversal_can_trigger": False,
            "residual_stagnation_parallel_signal": True,
            "stagnation_window_actions": STAGNATION_WINDOW_ACTIONS,
            "stagnation_window_observations": STAGNATION_WINDOW_ACTIONS + 1,
            "stagnation_duration_is_evidence_derived_prototype": True,
            "controller_specific_handoff_first": True,
            "actual_validation_overrides_historical_envelope_exclusion": True,
            "historical_region_is_diagnostic_not_a_basin": True,
            "universal_readiness_score_used": False,
            "fitted_classifier_used": False,
            "one_recovery_action_before_fresh_reobservation": True,
            "orientation_recovery_yaw_magnitudes_deg": list(
                V12_ORIENTATION_RECOVERY_YAW_MAGNITUDES_DEG
            ),
            "centroid_scale_translation_scales": list(
                V12_RECOVERY_TRANSLATION_SCALES
            ),
            "existing_v11_thresholds_retuned": False,
        },
        "closed_loop_execution_requested": bool(args.execute_closed_loop),
        "recovery_candidate_only": bool(args.recovery_candidate_only),
        "prediction_consistency_candidate_only": bool(args.prediction_consistency_candidate_only),
        "prediction_consistency_policy": {
            "enabled": True,
            "prior_prediction_miss_requirement": pcsel.PREDICTION_MISS_REQUIREMENT,
            "miss_uses_existing_v11_meaningful_improvement": True,
            "direct_mapping": {"centroid": ["x", "y"], "area": ["z"], "c2": ["yaw"]},
            "weighted_score_used": False,
            "new_residual_threshold_added": False,
            "sample_id_used": False,
        },
        "max_coarse_steps": int(args.max_coarse_steps),
        "settling_configuration": {
            "initial": int(args.initial_settle_steps),
            "per_move": int(args.move_settle_steps),
            "restore": int(args.restore_settle_steps),
            "legacy": {"initial": 180, "per_move": 220, "restore": 120},
            "controller_policy_changed": False,
        },
        "fixed_analytical_goal": {
            "goal_margin_px": int(args.goal_margin_px),
            "exact_s_star": goal_quad,
            "goal_record": goal_record,
            "desired_moment_features": desired_moments,
            "policy": (
                "Generated once from static object/task definition and retained "
                "throughout coarse recapture iterations."
            ),
        },
        "runtime_object_geometry": object_geometry,
        "states": [],
        "executed_moves": [],
        "cycle_detection_events": [],
        "stagnation_detection_events": [],
        "handoff_recommendations": [],
        "recovery_events": [],
        "prediction_delivery_history": [],
        "prediction_consistency_events": [],
        "c2_yaw_locality_exception_events": [],
        "primary_direct_locality_exception_events": [],
        "primary_direct_locality_exception_executions": [],
        "cycle_moment_handoff_experimental": {
            "enabled": bool(args.cycle_moment_handoff_experimental),
            "required_cycle_repetitions": 3,
            "triggered": False,
            "cycle_detection_state": None,
            "cycle_start_state": None,
            "cycle_period": None,
            "cycle_pattern": None,
            "evaluated_cycle_states": [],
            "selected_history_state": None,
            "selected_history_q_rad": None,
            "selected_moment_native_error": None,
            "selected_support": None,
            "return_settle": None,
            "fresh_state": None,
            "fresh_moment_support": None,
            "diagnostic_unsupported_override": False,
            "controller_launched": False,
            "controller_summary": None,
            "controller_output_dir": None,
        },
        "cycle_corner_handoff_experimental": {
            "enabled": bool(args.cycle_corner_handoff_experimental),
            "required_cycle_repetitions": 3,
            "triggered": False,
            "cycle_detection_state": None,
            "cycle_start_state": None,
            "cycle_period": None,
            "cycle_pattern": None,
            "evaluated_cycle_states": [],
            "selected_history_state": None,
            "selected_history_q_rad": None,
            "selected_corner_native_error": None,
            "selected_support": None,
            "return_settle": None,
            "fresh_state": None,
            "fresh_corner_support": None,
            "controller_launched": False,
            "controller_success": None,
            "controller_convergence_reason": None,
            "controller_initial_rmse": None,
            "controller_best_rmse": None,
            "controller_best_iter": None,
            "controller_final_q": None,
            "controller_log_csv": None,
        },
        "c2_yaw_locality_exception_one_step": {
            "enabled": bool(args.c2_yaw_locality_exception_one_step),
            "executed": False,
            "from_state": None,
            "to_state": None,
            "selected_candidate_name": None,
            "recomputed_failed_gates_before_exception": None,
            "prediction_delivery": None,
            "successor_captured": False,
        },
        "restoration": {"attempted": False, "succeeded": False},
    }

    failure: BaseException | None = None
    try:
        settle_initial = replay.settle_to_joint_pose(
            world,
            robot,
            q_dataset_initial,
            f"{args.sample_id}_closed_loop_S0_reference",
            n_fallback_apply=1600,
            n_settle=args.initial_settle_steps,
        )
        summary["initial_settle"] = settle_initial

        q_state = np.asarray(
            settle_initial["actual_q"], dtype=float
        ).reshape(6)

        # prediction-only evaluates S0 once; executing mode may perform up to N moves.
        max_state_evaluations = (
            args.max_coarse_steps + 1 if args.execute_closed_loop else 1
        )

        residual_status_memory: dict[str, dict[str, Any]] | None = None
        action_history: list[dict[str, Any]] = []
        prediction_delivery_history: list[dict[str, Any]] = []
        pending_prediction_delivery: dict[str, Any] | None = None
        trajectory_matches_frozen_v11 = True
        hold_excursion_consumed = False

        for state_index in range(max_state_evaluations):
            state_label = f"S{state_index}"
            state_dir = output_dir / state_label
            state_dir.mkdir(parents=True, exist_ok=True)

            measured = h1diag.measure_state(
                label=f"actual_{state_label.lower()}",
                output_dir=state_dir,
                goal_legacy_features=goal_legacy,
                desired_moments=desired_moments,
                goal_quad=goal_quad,
                geometry=geometry,
                stage=stage,
                UsdGeom=UsdGeom,
                Usd=Usd,
                robot=robot,
                camera_path=base.CAMERA_PATH,
                ee_path=initializer.EE_PATH,
            )
            core.enrich_measured_state(
                measured,
                {
                    "area_px": float(desired_moments["area_px"]),
                },
            )

            audit = resolve_live_mount_with_retry(
                state_label=state_label,
                world=world,
                stage=stage,
                UsdGeom=UsdGeom,
                Usd=Usd,
                camera_path=base.CAMERA_PATH,
                ee_path=initializer.EE_PATH,
                mount=mount,
                output_dir=state_dir,
            )

            camera_optical = np.asarray(
                audit["selected_standard_world_T_camera_optical"], dtype=float
            )
            measured["standard_world_T_camera_optical"] = camera_optical
            measured["live_camera_convention_audit"] = audit
            measured["exact_analytical_s_star_uv"] = goal_quad
            measured["closed_loop_state_label"] = state_label

            hold_event = summary["one_shot_hold_excursion"]
            if (
                hold_event.get("action_executed")
                and not hold_event.get("fresh_reobservation_performed")
                and hold_event.get("expected_post_excursion_state_label")
                == state_label
            ):
                post_status = residual_status(
                    renamed_reference(measured, state_label),
                    residual_status_memory,
                )
                previously_satisfied = {
                    name
                    for name, row in hold_event.get(
                        "current_residual_status", {}
                    ).items()
                    if row.get("status") == "satisfied"
                }
                reactivated = sorted(
                    name
                    for name in previously_satisfied
                    if post_status.get(name, {}).get("status") == "active"
                )
                hold_event.update(
                    {
                        "fresh_reobservation_performed": True,
                        "post_excursion_state_label": state_label,
                        "post_excursion_residuals": v12sup.metric_snapshot(measured),
                        "post_excursion_residual_status": post_status,
                        "previously_satisfied_residuals_reactivated": reactivated,
                    }
                )

            if summary["recovery_events"]:
                latest_recovery = summary["recovery_events"][-1]
                latest_move = (
                    summary["executed_moves"][-1]
                    if summary["executed_moves"]
                    else {}
                )
                if (
                    latest_recovery.get("executed")
                    and "fresh_recapture_state" not in latest_recovery
                    and latest_move.get("to_state") == state_label
                    and latest_move.get("v12_recovery")
                ):
                    latest_recovery["fresh_recapture_state"] = {
                        "state_label": state_label,
                        "metrics": v12sup.metric_snapshot(measured),
                        "corner_rank": measured.get("interaction_matrix_rank"),
                        "corner_condition": measured.get(
                            "interaction_matrix_condition"
                        ),
                    }

            base_raw = h1diag.read_raw_usd_pose_for_convention_audit(
                stage, UsdGeom, Usd, initializer.BASE_LINK_PATH
            )
            world_T_base = h1diag.standard_pose_from_raw_usd(
                base_raw, audit["selected_ee_interpretation"]
            )
            top_points_world = h1diag.reconstruct_h0_top_points_world(measured)
            q_state_actual = np.asarray(
                measured["pose"]["arm_joints_rad"], dtype=float
            ).reshape(6)

            candidates, selected, selection, candidate_rows = build_candidate_set(
                state_label=state_label,
                measured=measured,
                camera_optical=camera_optical,
                audit=audit,
                mount=mount,
                top_points_world=top_points_world,
                desired_moments=desired_moments,
                goal_quad=goal_quad,
                learned=learned,
                world_T_base=world_T_base,
                ik_solver=ik_solver,
                q_dataset_initial=q_dataset_initial,
                q_state=q_state_actual,
                output_dir=state_dir,
                previous_residual_status=residual_status_memory,
            )

            normal_selected = selected

            hold_event = summary["one_shot_hold_excursion"]
            if (
                hold_event.get("fresh_reobservation_performed")
                and hold_event.get("post_excursion_state_label") == state_label
            ):
                hold_event["did_normal_selector_resume"] = True
                hold_event["next_normal_selected_candidate"] = (
                    normal_selected["name"] if normal_selected else None
                )

            locality_restored = [
                candidate["name"]
                for candidate in candidates
                if candidate_restored_only_by_receding_locality(candidate)
            ]
            summary[
                "candidates_restored_because_only_cumulative_s0_maxabs_gate_failed"
            ] += len(locality_restored)
            if locality_restored:
                summary["receding_horizon_locality_restoration_events"].append(
                    {
                        "state_label": state_label,
                        "candidate_names": locality_restored,
                        "count": len(locality_restored),
                    }
                )
            selection["receding_horizon_locality_experiment"] = {
                "enabled": True,
                "ignored_gate": RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE,
                "restored_candidate_names": locality_restored,
                "restored_candidate_count": len(locality_restored),
                "all_other_gate_semantics_unchanged": True,
            }
            candidates_by_name = {candidate["name"]: candidate for candidate in candidates}
            for row in candidate_rows:
                candidate = candidates_by_name[row["candidate_name"]]
                row["canonical_action_family"] = canonical_candidate_action_family(
                    candidate
                )
                row["restored_only_by_ignored_cumulative_s0_maxabs_gate"] = (
                    candidate_restored_only_by_receding_locality(candidate)
                )

            locality_exception_selected = None
            locality_exception_diag = {
                "enabled": False,
                "reason": "locality_exception_mode_not_requested",
                "selection_would_change": False,
                "restored_candidate_names": [],
                "baseline_selected_candidate_name": (
                    normal_selected["name"] if normal_selected else None
                ),
                "targeted_selected_candidate_name": (
                    normal_selected["name"] if normal_selected else None
                ),
            }

            if args.primary_direct_locality_exception_continuous:
                (
                    locality_exception_selected,
                    locality_exception_diag,
                ) = evaluate_primary_direct_locality_exception(
                    candidates=candidates,
                    normal_selected=normal_selected,
                    selection=selection,
                    reference=renamed_reference(measured, state_label),
                    previous_residual_status=residual_status_memory,
                )

                selection["v12_primary_direct_locality_exception"] = (
                    locality_exception_diag
                )

                if locality_exception_diag.get("selection_would_change"):
                    summary[
                        "primary_direct_locality_exception_events"
                    ].append(
                        {
                            "state_label": state_label,
                            **locality_exception_diag,
                        }
                    )

                # Keep old diagnostic field explicit but inactive.
                selection["v12_c2_yaw_locality_exception"] = {
                    "enabled": False,
                    "reason": (
                        "continuous_primary_direct_locality_mode_active"
                    ),
                }

            elif (
                args.c2_yaw_locality_exception_candidate_only
                or args.c2_yaw_locality_exception_one_step
            ):
                (
                    locality_exception_selected,
                    locality_exception_diag,
                ) = evaluate_c2_yaw_locality_exception_candidate_only(
                    candidates=candidates,
                    normal_selected=normal_selected,
                    selection=selection,
                    reference=renamed_reference(measured, state_label),
                    previous_residual_status=residual_status_memory,
                )

                selection["v12_c2_yaw_locality_exception"] = (
                    locality_exception_diag
                )

                if locality_exception_diag.get("selection_would_change"):
                    summary["c2_yaw_locality_exception_events"].append(
                        {
                            "state_label": state_label,
                            **locality_exception_diag,
                        }
                    )

                selection["v12_primary_direct_locality_exception"] = {
                    "enabled": False,
                    "reason": "c2_yaw_diagnostic_mode_active",
                }

            else:
                selection["v12_c2_yaw_locality_exception"] = (
                    locality_exception_diag
                )
                selection["v12_primary_direct_locality_exception"] = (
                    locality_exception_diag
                )

            current_snapshot = v12sup.metric_snapshot(measured)
            strict_completion = strict_instantaneous_completion_diagnostic(
                selection.get("residual_status", {})
            )
            strict_completion["state_label"] = state_label
            selection["strict_instantaneous_completion_experiment"] = (
                strict_completion
            )
            if strict_completion["hysteretic_completion_suppressed"]:
                summary["number_of_hysteretic_completion_suppressions"] += 1
                summary[
                    "states_where_hysteretic_completion_was_suppressed"
                ].append(state_label)
                if summary["first_suppression_state"] is None:
                    summary["first_suppression_state"] = state_label

            (
                raw_miss_selected,
                raw_miss_selection,
                raw_miss_activation,
                raw_miss_pareto_rows,
                raw_miss_previous_status,
            ) = select_raw_miss_temporary_view(
                candidates=candidates,
                reference=renamed_reference(measured, state_label),
                normal_selection=selection,
                completion=strict_completion,
            )
            raw_miss_activation["state_label"] = state_label
            raw_miss_activation["pareto_rows"] = raw_miss_pareto_rows
            strict_completion["raw_miss_selection_activation"] = (
                raw_miss_activation
            )
            selection["raw_miss_selection_activation"] = raw_miss_activation
            if raw_miss_activation["activated"]:
                summary["raw_miss_activation_count"] += 1
                summary["raw_miss_activation_states"].append(state_label)
                if summary["first_raw_miss_activation_state"] is None:
                    summary["first_raw_miss_activation_state"] = state_label
            if strict_completion["strict_instantaneous_completion"]:
                summary["strict_instantaneous_completion_reached"] = True
                if summary["strict_instantaneous_completion_state"] is None:
                    summary["strict_instantaneous_completion_state"] = state_label

            control_selected = (
                raw_miss_selected
                if raw_miss_activation["activated"]
                else normal_selected
            )
            control_selection = (
                raw_miss_selection
                if raw_miss_activation["activated"]
                else selection
            )
            control_previous_status = (
                raw_miss_previous_status
                if raw_miss_activation["activated"]
                else residual_status_memory
            )
            selected = control_selected
            if raw_miss_activation["activated"]:
                selection["raw_miss_temporary_selection_summary"] = (
                    raw_miss_selection
                )
                selection["selected_candidate_name"] = (
                    raw_miss_selected["name"] if raw_miss_selected else None
                )
                for row in candidate_rows:
                    row["selected_next_state"] = bool(
                        raw_miss_selected is not None
                        and row.get("candidate_name") == raw_miss_selected["name"]
                    )
                    row["raw_miss_selection_selected"] = bool(
                        raw_miss_selected is not None
                        and row.get("candidate_name") == raw_miss_selected["name"]
                    )

            if pending_prediction_delivery is not None:
                delivered = pcsel.finalize_pending_transition(
                    pending_prediction_delivery,
                    to_state_label=state_label,
                    measured_successor=measured,
                )
                prediction_delivery_history.append(delivered)
                summary["prediction_delivery_history"].append(delivered)

                locality_one_step = summary[
                    "c2_yaw_locality_exception_one_step"
                ]
                if (
                    locality_one_step.get("executed")
                    and not locality_one_step.get("successor_captured")
                    and locality_one_step.get("to_state") == state_label
                ):
                    locality_one_step["prediction_delivery"] = delivered
                    locality_one_step["successor_captured"] = True

                pending_prediction_delivery = None

            prediction_override, prediction_override_diag = pcsel.choose_direct_selected_override(
                candidates=candidates,
                normal_selected=control_selected,
                selection=control_selection,
                reference=renamed_reference(measured, state_label),
                previous_residual_status=control_previous_status,
                prediction_delivery_history=prediction_delivery_history,
                rerun_selector=select_coarse_progress_candidate,
            )

            preliminary_cycle = v12sup.detect_sustained_cycle(
                action_history, current_snapshot
            )

            experimental_handoff_cycle = (
                v12sup.detect_sustained_cycle(
                    action_history,
                    current_snapshot,
                    required_repetitions=3,
                )
                if (
                    args.cycle_corner_handoff_experimental
                    or args.cycle_moment_handoff_experimental
                )
                else {"cycle_detected": False}
            )
            preliminary_stagnation = v12sup.detect_residual_stagnation(
                action_history,
                current_snapshot,
                selection.get("residual_status", {}),
                selection.get("primary_active_residual"),
            )
            preliminary_terminal = bool(
                not strict_completion["strict_instantaneous_completion"]
                and control_selected is None
            )
            supervisor_evidence_available = bool(
                preliminary_cycle["cycle_detected"]
                or preliminary_stagnation["stagnation_detected"]
                or preliminary_terminal
            )
            if supervisor_evidence_available:
                evidence_state_label = (
                    str(preliminary_cycle["cycle_start_state"])
                    if preliminary_cycle["cycle_detected"]
                    else state_label
                )
                controller_state = handoff_state_metrics(measured)
                handoff_support = evaluate_handoff_support_for_supervisor(
                    sample_id=args.sample_id,
                    evidence_state_label=evidence_state_label,
                    state=controller_state,
                    action_history=action_history,
                    empirical_rows=empirical_handoff_rows,
                    empirical_regions=empirical_regions,
                    allow_frozen_exact_evidence=trajectory_matches_frozen_v11,
                )
            else:
                controller_state = None
                handoff_support = {
                    controller: {
                        "controller": controller,
                        "support_status": v12sup.HANDOFF_INSUFFICIENT,
                        "support_reason": "no supervisor evidence signal; handoff-first layer inactive",
                        "provenance": "not_evaluated_without_supervisor_signal",
                    }
                    for controller in ("corner", "moment")
                }

            supervisor = evaluate_supervisory_transition_with_strict_completion(
                sample_id=args.sample_id,
                action_history=action_history,
                current_state=current_snapshot,
                residual_status_rows=selection.get("residual_status", {}),
                primary_residual=selection.get("primary_active_residual"),
                normal_selected_action=(
                    control_selected.get("name") if control_selected else None
                ),
                handoff_support=handoff_support,
                completion=strict_completion,
            )
            supervisor["controller_state_metrics"] = controller_state
            supervisor["frozen_v11_prefix_matches"] = (
                trajectory_matches_frozen_v11
                and frozen_v11_prefix_matches(args.sample_id, action_history)
                if supervisor_evidence_available
                else None
            )
            selection["v12_supervisory_decision"] = supervisor
            recovery_selection = None
            recovery_rows: list[dict[str, Any]] = []
            selected_is_recovery = False

            cycle_escape_selected, cycle_escape, cycle_escape_rows = (
                select_after_cycle_family_exclusion(
                    candidates=candidates,
                    reference=renamed_reference(measured, state_label),
                    previous_residual_status=control_previous_status,
                    supervisor=supervisor,
                    normal_selected=control_selected,
                )
            )
            selection["generic_exact_cycle_family_exclusion"] = cycle_escape
            cycle_escape_applied = bool(cycle_escape_selected is not None)

            if cycle_escape.get("cycle_detected"):
                summary["cycle_family_exclusion_events"].append(
                    {"state_label": state_label, **cycle_escape}
                )

            if cycle_escape.get("cycle_family_exclusion_recovery_attempted"):
                selected = cycle_escape_selected
                supervisor["recovery_activated"] = True
                supervisor["recovery_type"] = "exact_cycle_family_exclusion_recovery"
                supervisor["decision"] = (
                    "EXACT_CYCLE_FAMILY_EXCLUSION_SELECTED"
                    if cycle_escape_applied
                    else "EXACT_CYCLE_FAMILY_EXCLUSION_NO_SAFE_CANDIDATE"
                )
                selection["v12_supervisory_decision"] = supervisor
                selection["v12_recovery_selection"] = cycle_escape.get(
                    "underlying_selection"
                )
                summary["recovery_events"].append(
                    {
                        "state_label": state_label,
                        "supervisor": supervisor,
                        "selection": cycle_escape.get("underlying_selection"),
                        "exact_cycle_family_exclusion_recovery": True,
                        "excluded_family": cycle_escape.get("excluded_family"),
                        "selected_candidate_name": cycle_escape.get(
                            "recovery_candidate_selected"
                        ),
                        "executed": False,
                    }
                )

            if cycle_escape_applied:
                selected = cycle_escape_selected
                selected_is_recovery = True
                selected["v12_recovery_type"] = supervisor["recovery_type"]
                selected["v12_recovery_probe"] = {
                    "rotation_deg": float(
                        selected.get("requested_optical_z_rotation_deg", 0.0)
                    ),
                    "local_camera_translation_m": list(
                        selected.get(
                            "requested_local_camera_translation_m",
                            (0.0, 0.0, 0.0),
                        )
                    ),
                    "source": "existing_candidate_after_cycle_family_exclusion",
                    "excluded_family": cycle_escape.get("excluded_family"),
                }
                selection["selected_candidate_name"] = selected["name"]
                for row in candidate_rows:
                    row["selected_next_state"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )
                    row["exact_cycle_family_exclusion_selected"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )

            if cycle_escape.get("cycle_family_exclusion_recovery_attempted"):
                # Selection already performed above. Execution is handled
                # later by the unchanged selected_is_recovery path, or the
                # existing no-safe-recovery stop when selection returned None.
                pass

            elif supervisor["decision"] == "HANDOFF_RECOMMENDED":
                selected = None
                summary["handoff_recommendations"].append(
                    {
                        "state_label": state_label,
                        **supervisor,
                    }
                )
            elif supervisor["recovery_activated"]:
                recovery_candidates = build_v12_recovery_candidates(
                    recovery_type=str(supervisor["recovery_type"]),
                    state_label=state_label,
                    measured=measured,
                    camera_optical=camera_optical,
                    audit=audit,
                    mount=mount,
                    top_points_world=top_points_world,
                    desired_moments=desired_moments,
                    goal_quad=goal_quad,
                    learned=learned,
                    world_T_base=world_T_base,
                    ik_solver=ik_solver,
                    q_dataset_initial=q_dataset_initial,
                    q_state=q_state_actual,
                    output_dir=state_dir,
                    existing_candidates=candidates,
                )
                recovery_selected, recovery_selection, recovery_rows = (
                    select_v12_recovery_candidate(
                        candidates=recovery_candidates,
                        reference=renamed_reference(measured, state_label),
                        residual_status_rows=selection["residual_status"],
                        recovery_type=str(supervisor["recovery_type"]),
                        primary_residual=selection.get("primary_active_residual"),
                    )
                )
                candidates.extend(recovery_candidates)
                candidate_rows.extend(recovery_rows)
                selected = recovery_selected
                selected_is_recovery = selected is not None
                selection["v12_recovery_selection"] = recovery_selection
                selection["selected_candidate_name"] = (
                    selected["name"] if selected else None
                )
                summary["recovery_events"].append(
                    {
                        "state_label": state_label,
                        "supervisor": supervisor,
                        "selection": recovery_selection,
                    }
                )

            selected_is_prediction_consistency_override = False
            selection["v12_prediction_consistency_selection"] = prediction_override_diag

            if (
                supervisor["decision"] != "HANDOFF_RECOMMENDED"
                and not supervisor["recovery_activated"]
                and prediction_override is not None
            ):
                selected = prediction_override
                selected_is_prediction_consistency_override = True
                selection["selected_candidate_name"] = selected["name"]
                summary["prediction_consistency_events"].append({
                    "state_label": state_label,
                    **prediction_override_diag,
                })
                for row in candidate_rows:
                    row["selected_next_state"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )
                    row["v12_prediction_consistency_override_selected"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )

            selected_is_hold_excursion = False
            hold_selected, hold_selection, hold_pareto_rows = (
                select_one_shot_hold_excursion(
                    candidates=candidates,
                    reference=renamed_reference(measured, state_label),
                    normal_selection=selection,
                    supervisor=supervisor,
                    normal_terminal=preliminary_terminal,
                    one_shot_consumed=hold_excursion_consumed,
                    existing_selected=selected,
                )
            )
            selection["one_shot_satisfied_residual_hold_excursion"] = hold_selection
            if (
                not hold_excursion_consumed
                and hold_selection["trigger_conditions"]["normal_selector_terminal"]
            ):
                summary["one_shot_hold_excursion"] = {
                    **hold_selection,
                    "trigger_state_label": (
                        state_label if hold_selected is not None else None
                    ),
                    "hold_relaxed_pareto_rows": hold_pareto_rows,
                    "post_excursion_state_label": None,
                    "post_excursion_residuals": None,
                    "post_excursion_residual_status": None,
                    "previously_satisfied_residuals_reactivated": [],
                    "did_normal_selector_resume": False,
                    "next_normal_selected_candidate": None,
                    "eventual_stop_reason": None,
                    "eventual_final_state_label": None,
                }

            if hold_selected is not None:
                selected = hold_selected
                selected_is_hold_excursion = True
                selected["v12_one_shot_hold_excursion"] = True
                selection["selected_candidate_name"] = selected["name"]
                for row in candidate_rows:
                    row["selected_next_state"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )
                    row["one_shot_hold_excursion_selected"] = bool(
                        row.get("candidate_name") == selected["name"]
                    )

            selected_is_c2_yaw_locality_exception_one_step = False
            selected_is_primary_direct_locality_exception_continuous = False

            # ----------------------------------------------------------
            # Experimental 3-repetition cycle -> historical-state moment
            # handoff validation using frozen all-50 controller semantics.
            # ----------------------------------------------------------
            if (
                args.cycle_moment_handoff_experimental
                and experimental_handoff_cycle.get("cycle_detected", False)
                and not summary["cycle_moment_handoff_experimental"]["triggered"]
            ):
                # Load the frozen Dataset-B moment controller only when
                # the experimental cycle handoff is actually triggered.
                import run_moment_ibvs_4d_all_50_frozen_150_v1 as moment_batch

                moment_convergence = moment_batch.convergence
                moment_batch.configure_frozen_runtime(args.sample_id)

                expm = summary["cycle_moment_handoff_experimental"]
                expm["triggered"] = True
                expm["cycle_detection_state"] = state_label
                expm["cycle_start_state"] = experimental_handoff_cycle.get(
                    "cycle_start_state"
                )
                expm["cycle_period"] = experimental_handoff_cycle.get(
                    "cycle_period"
                )
                expm["cycle_pattern"] = experimental_handoff_cycle.get(
                    "cycle_pattern"
                )

                cycle_start_index = int(
                    experimental_handoff_cycle["cycle_start_state_index"]
                )

                historical_records = [
                    record
                    for record in summary["states"]
                    if (
                        cycle_start_index + 1
                        <= int(str(record["state_label"])[1:])
                        <= state_index
                    )
                ]

                evaluated = []

                for record in historical_records:
                    hist_label = str(record["state_label"])
                    hist_measured = record["actual_state"]
                    hist_controller_state = handoff_state_metrics(
                        hist_measured
                    )

                    hist_support = (
                        v12sup.evaluate_controller_handoff_support(
                            sample_id=args.sample_id,
                            evidence_state_label=hist_label,
                            state=hist_controller_state,
                            controller="moment",
                            empirical_rows=empirical_handoff_rows,
                            empirical_region=empirical_regions["moment"],
                            frozen_v11_prefix_matches=False,
                        )
                    )

                    native = hist_controller_state.get(
                        "moment_native_error"
                    )

                    evaluated.append(
                        {
                            "state_label": hist_label,
                            "state_index": int(hist_label[1:]),
                            "q_rad": list(
                                np.asarray(
                                    hist_measured["pose"]["arm_joints_rad"],
                                    dtype=float,
                                ).reshape(6)
                            ),
                            "moment_native_error": (
                                float(native)
                                if native is not None
                                and math.isfinite(float(native))
                                else None
                            ),
                            "moment_support": hist_support,
                            "controller_state_metrics": hist_controller_state,
                        }
                    )

                expm["evaluated_cycle_states"] = evaluated

                support_rank = {
                    v12sup.HANDOFF_SUPPORTED: 2,
                    v12sup.HANDOFF_BOUNDARY: 1,
                }

                supported = [
                    row
                    for row in evaluated
                    if (
                        support_rank.get(
                            row["moment_support"].get("support_status"), 0
                        )
                        > 0
                        and row["moment_native_error"] is not None
                    )
                ]

                if supported:
                    pool = supported
                    expm["diagnostic_unsupported_override"] = False
                else:
                    # Diagnostic basin test only:
                    # moment readiness may be too conservative. We still
                    # choose the best finite moment-native state, then require
                    # fresh controller-native safety before any command.
                    pool = [
                        row
                        for row in evaluated
                        if row["moment_native_error"] is not None
                    ]
                    expm["diagnostic_unsupported_override"] = True

                if not pool:
                    state_record["action"] = (
                        "experimental_cycle_no_moment_handoff_state"
                    )
                    summary["stop_reason"] = (
                        "experimental_cycle_no_moment_handoff_state"
                    )
                    break

                pool.sort(
                    key=lambda row: (
                        -support_rank.get(
                            row["moment_support"].get("support_status"), 0
                        ),
                        float(row["moment_native_error"]),
                        -int(row["state_index"]),
                    )
                )

                chosen = pool[0]
                chosen_label = str(chosen["state_label"])
                chosen_q = np.asarray(
                    chosen["q_rad"], dtype=float
                ).reshape(6)

                expm["selected_history_state"] = chosen_label
                expm["selected_history_q_rad"] = chosen_q.tolist()
                expm["selected_moment_native_error"] = float(
                    chosen["moment_native_error"]
                )
                expm["selected_support"] = chosen["moment_support"]

                print(
                    f"[{state_label}] experimental moment handoff: "
                    f"cycle start={expm['cycle_start_state']} "
                    f"period={expm['cycle_period']} "
                    f"selected={chosen_label} "
                    f"moment_native={chosen['moment_native_error']:.6f} "
                    f"support="
                    f"{chosen['moment_support']['support_status']} "
                    f"diagnostic_override="
                    f"{expm['diagnostic_unsupported_override']}"
                )

                handoff_root = (
                    output_dir
                    / "experimental_cycle_moment_handoff"
                )
                handoff_root.mkdir(parents=True, exist_ok=True)

                return_settle = replay.settle_to_joint_pose(
                    world,
                    robot,
                    chosen_q,
                    (
                        f"{args.sample_id}_{state_label}_"
                        f"return_to_{chosen_label}_for_moment_handoff"
                    ),
                    n_fallback_apply=800,
                    n_settle=args.move_settle_steps,
                )
                expm["return_settle"] = return_settle

                returned_q = np.asarray(
                    return_settle["actual_q"], dtype=float
                ).reshape(6)

                fresh_dir = handoff_root / "fresh_return"
                fresh_dir.mkdir(parents=True, exist_ok=True)

                fresh = h1diag.measure_state(
                    label="moment_cycle_handoff_fresh_return",
                    output_dir=fresh_dir,
                    goal_legacy_features=goal_legacy,
                    desired_moments=desired_moments,
                    goal_quad=goal_quad,
                    geometry=geometry,
                    stage=stage,
                    UsdGeom=UsdGeom,
                    Usd=Usd,
                    robot=robot,
                    camera_path=base.CAMERA_PATH,
                    ee_path=initializer.EE_PATH,
                )

                core.enrich_measured_state(
                    fresh,
                    {
                        "area_px": float(desired_moments["area_px"]),
                    },
                )

                fresh_controller_state = handoff_state_metrics(fresh)

                fresh_support = (
                    v12sup.evaluate_controller_handoff_support(
                        sample_id=args.sample_id,
                        evidence_state_label=(
                            "moment_cycle_handoff_fresh_return"
                        ),
                        state=fresh_controller_state,
                        controller="moment",
                        empirical_rows=empirical_handoff_rows,
                        empirical_region=empirical_regions["moment"],
                        frozen_v11_prefix_matches=False,
                    )
                )

                expm["fresh_state"] = fresh
                expm["fresh_moment_support"] = fresh_support

                write_json(
                    fresh_dir / "actual_state_metrics.json",
                    fresh,
                )
                write_json(
                    fresh_dir / "moment_handoff_support.json",
                    fresh_support,
                )

                print(
                    "[moment handoff fresh] "
                    f"centroid="
                    f"{fresh['generated_goal_centroid_error_px']:.3f}px "
                    f"area="
                    f"{100.0*fresh['absolute_relative_area_error']:.3f}% "
                    f"C2="
                    f"{fresh['absolute_c2_goal_relative_orientation_error_deg']:.3f}deg "
                    f"moment_native="
                    f"{fresh_controller_state['moment_native_error']:.6f} "
                    f"rank="
                    f"{fresh_controller_state['moment_rank']} "
                    f"cond="
                    f"{fresh_controller_state['moment_condition']:.3f} "
                    f"support={fresh_support['support_status']}"
                )

                # ------------------------------------------------------
                # Build a controller-local selected-candidate payload.
                # The frozen all-50 engine expects an existing handoff JSON;
                # we provide the freshly returned historical-cycle pose.
                # ------------------------------------------------------
                controller_dir = handoff_root / "moment_ibvs"

                if controller_dir.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite moment controller output: "
                        f"{controller_dir}"
                    )

                selected_json = (
                    handoff_root
                    / "moment_selected_candidate_metrics.json"
                )
                selected_payload = {
                    "sample_id": args.sample_id,
                    "status": "ok",
                    "selected": True,
                    "handoff_ok": True,
                    "tag": (
                        "v12_experimental_cycle_history_"
                        f"{chosen_label}_moment_handoff"
                    ),
                    "q_candidate_arm_rad": returned_q.tolist(),
                    "provenance": {
                        "cycle_detection_state": state_label,
                        "cycle_start_state": expm["cycle_start_state"],
                        "selected_history_state": chosen_label,
                        "fresh_support_status": fresh_support[
                            "support_status"
                        ],
                        "diagnostic_unsupported_override": expm[
                            "diagnostic_unsupported_override"
                        ],
                        "controller_authority": (
                            "run_moment_ibvs_4d_all_50_frozen_150_v1.py"
                        ),
                    },
                }
                write_json(selected_json, selected_payload)

                # ------------------------------------------------------
                # Reuse frozen convergence/staged-entry engine.
                # ------------------------------------------------------
                controller_args = moment_batch.prepare_sample_args(
                    args.sample_id,
                    args.sample_dir,
                    controller_dir,
                    controller_dir,
                )

                # The controller itself performs fresh observation 0,
                # safety checks, staged-entry mapping, repeated recapture,
                # best-safe-state restoration, and termination logic.
                moment_batch.configure_frozen_runtime(args.sample_id)

                # Redirect expected selected handoff path to our controller-
                # local payload without touching the canonical all-50 outputs.
                original_run_geometric = (
                    moment_convergence.shadow.run_geometric_initializer
                )

                def _reuse_cycle_handoff(_args):
                    return selected_json

                moment_convergence.shadow.run_geometric_initializer = (
                    _reuse_cycle_handoff
                )

                expm["controller_launched"] = True
                summary["ibvs_executed"] = True
                expm["controller_output_dir"] = str(controller_dir)

                # The frozen moment convergence runner reopens the USD stage
                # and creates a new World inside the existing SimulationApp.
                # From this point onward the outer v12 world/robot handles
                # must not be used for motion commands.
                summary["nested_moment_runner_owned_scene"] = True

                try:
                    (
                        controller_summary,
                        controller_return_code,
                    ) = moment_convergence.run_live_convergence(
                        controller_args,
                        selected_json,
                    )
                finally:
                    moment_convergence.shadow.run_geometric_initializer = (
                        original_run_geometric
                    )

                expm["controller_summary"] = controller_summary
                expm["controller_return_code"] = int(
                    controller_return_code
                )

                state_record["action"] = (
                    "experimental_cycle_moment_handoff_ibvs_executed"
                )
                summary["stop_reason"] = (
                    "experimental_cycle_moment_handoff_ibvs_complete"
                )

                print(
                    "[moment IBVS] "
                    f"stop_reason="
                    f"{controller_summary.get('stop_reason')} "
                    f"converged="
                    f"{controller_summary.get('converged_accurately')} "
                    f"best_iter="
                    f"{controller_summary.get('best_iteration_index')} "
                    f"best_error="
                    f"{controller_summary.get('best_weighted_error_norm')}"
                )

                break

            # ----------------------------------------------------------
            # Experimental 3-repetition cycle -> historical-state corner
            # handoff validation.
            #
            # This is deliberately separate from the normal frozen v12
            # four-repetition supervisor. It is an experimental validation
            # mode only.
            # ----------------------------------------------------------
            if (
                args.cycle_corner_handoff_experimental
                and experimental_handoff_cycle.get("cycle_detected", False)
                and not summary["cycle_corner_handoff_experimental"]["triggered"]
            ):
                exp = summary["cycle_corner_handoff_experimental"]
                exp["triggered"] = True
                exp["cycle_detection_state"] = state_label
                exp["cycle_start_state"] = experimental_handoff_cycle.get(
                    "cycle_start_state"
                )
                exp["cycle_period"] = experimental_handoff_cycle.get(
                    "cycle_period"
                )
                exp["cycle_pattern"] = experimental_handoff_cycle.get(
                    "cycle_pattern"
                )

                cycle_start_index = int(
                    experimental_handoff_cycle["cycle_start_state_index"]
                )

                # Action at cycle-start state produces the first resulting
                # observation at cycle_start+1. All candidate handoff states
                # therefore lie in [cycle_start+1, current_state].
                historical_records = [
                    record
                    for record in summary["states"]
                    if (
                        cycle_start_index + 1
                        <= int(str(record["state_label"])[1:])
                        <= state_index
                    )
                ]

                evaluated_cycle_states = []

                for record in historical_records:
                    hist_label = str(record["state_label"])
                    hist_measured = record["actual_state"]
                    hist_controller_state = handoff_state_metrics(hist_measured)

                    hist_corner_support = (
                        v12sup.evaluate_controller_handoff_support(
                            sample_id=args.sample_id,
                            evidence_state_label=hist_label,
                            state=hist_controller_state,
                            controller="corner",
                            empirical_rows=empirical_handoff_rows,
                            empirical_region=empirical_regions["corner"],
                            # This trajectory contains experimental locality
                            # exceptions, so frozen-v11 exact evidence must not
                            # be imported as if this were the original prefix.
                            frozen_v11_prefix_matches=False,
                        )
                    )

                    native = hist_controller_state.get(
                        "corner_native_error"
                    )

                    evaluated_cycle_states.append(
                        {
                            "state_label": hist_label,
                            "state_index": int(hist_label[1:]),
                            "q_rad": list(
                                np.asarray(
                                    hist_measured["pose"]["arm_joints_rad"],
                                    dtype=float,
                                ).reshape(6)
                            ),
                            "corner_native_error": (
                                float(native)
                                if native is not None
                                and math.isfinite(float(native))
                                else None
                            ),
                            "corner_support": hist_corner_support,
                            "controller_state_metrics": hist_controller_state,
                        }
                    )

                exp["evaluated_cycle_states"] = evaluated_cycle_states

                support_rank = {
                    v12sup.HANDOFF_SUPPORTED: 2,
                    v12sup.HANDOFF_BOUNDARY: 1,
                }

                eligible = [
                    row
                    for row in evaluated_cycle_states
                    if (
                        support_rank.get(
                            row["corner_support"].get("support_status"), 0
                        )
                        > 0
                        and row["corner_native_error"] is not None
                    )
                ]

                if not eligible:
                    state_record["action"] = (
                        "experimental_cycle_detected_no_corner_handoff_state"
                    )
                    summary["stop_reason"] = (
                        "experimental_cycle_detected_no_corner_handoff_state"
                    )
                    print(
                        f"[{state_label}] experimental 3-repeat cycle detected "
                        "but no already-observed cycle state has at least "
                        "mixed-boundary corner support"
                    )
                    break

                # Controller-specific ordering only:
                #   1. existing support class
                #   2. lower corner-native normalized RMSE
                #   3. latest state for an exact numerical tie
                eligible.sort(
                    key=lambda row: (
                        -support_rank[
                            row["corner_support"]["support_status"]
                        ],
                        float(row["corner_native_error"]),
                        -int(row["state_index"]),
                    )
                )
                chosen = eligible[0]

                chosen_label = str(chosen["state_label"])
                chosen_q = np.asarray(
                    chosen["q_rad"], dtype=float
                ).reshape(6)

                exp["selected_history_state"] = chosen_label
                exp["selected_history_q_rad"] = chosen_q.tolist()
                exp["selected_corner_native_error"] = float(
                    chosen["corner_native_error"]
                )
                exp["selected_support"] = chosen["corner_support"]

                print(
                    f"[{state_label}] experimental cycle handoff: "
                    f"3-repeat cycle start="
                    f"{experimental_handoff_cycle['cycle_start_state']} "
                    f"period={experimental_handoff_cycle['cycle_period']} "
                    f"-> selected historical corner state {chosen_label} "
                    f"native={chosen['corner_native_error']:.6f} "
                    f"support="
                    f"{chosen['corner_support']['support_status']}"
                )

                # ------------------------------------------------------
                # Return once to selected already-observed state.
                # ------------------------------------------------------
                handoff_root = (
                    output_dir
                    / "experimental_cycle_corner_handoff"
                )
                handoff_root.mkdir(parents=True, exist_ok=True)

                return_settle = replay.settle_to_joint_pose(
                    world,
                    robot,
                    chosen_q,
                    (
                        f"{args.sample_id}_{state_label}_"
                        f"return_to_{chosen_label}_for_corner_handoff"
                    ),
                    n_fallback_apply=800,
                    n_settle=args.move_settle_steps,
                )
                exp["return_settle"] = return_settle

                returned_q = np.asarray(
                    return_settle["actual_q"], dtype=float
                ).reshape(6)

                # ------------------------------------------------------
                # Fresh recapture after return. Historical metrics are
                # never reused as controller input.
                # ------------------------------------------------------
                fresh_dir = handoff_root / "fresh_return"
                fresh_dir.mkdir(parents=True, exist_ok=True)

                fresh = h1diag.measure_state(
                    label="cycle_handoff_fresh_return",
                    output_dir=fresh_dir,
                    goal_legacy_features=goal_legacy,
                    desired_moments=desired_moments,
                    goal_quad=goal_quad,
                    geometry=geometry,
                    stage=stage,
                    UsdGeom=UsdGeom,
                    Usd=Usd,
                    robot=robot,
                    camera_path=base.CAMERA_PATH,
                    ee_path=initializer.EE_PATH,
                )
                core.enrich_measured_state(
                    fresh,
                    {
                        "area_px": float(desired_moments["area_px"]),
                    },
                )

                fresh_audit = resolve_live_mount_with_retry(
                    state_label="cycle_handoff_fresh_return",
                    world=world,
                    stage=stage,
                    UsdGeom=UsdGeom,
                    Usd=Usd,
                    camera_path=base.CAMERA_PATH,
                    ee_path=initializer.EE_PATH,
                    mount=mount,
                    output_dir=fresh_dir,
                )

                fresh_camera = np.asarray(
                    fresh_audit[
                        "selected_standard_world_T_camera_optical"
                    ],
                    dtype=float,
                )
                fresh["standard_world_T_camera_optical"] = fresh_camera
                fresh["live_camera_convention_audit"] = fresh_audit
                fresh["exact_analytical_s_star_uv"] = goal_quad
                fresh["closed_loop_state_label"] = (
                    "cycle_handoff_fresh_return"
                )

                fresh_controller_state = handoff_state_metrics(fresh)

                fresh_support = (
                    v12sup.evaluate_controller_handoff_support(
                        sample_id=args.sample_id,
                        evidence_state_label=(
                            "cycle_handoff_fresh_return"
                        ),
                        state=fresh_controller_state,
                        controller="corner",
                        empirical_rows=empirical_handoff_rows,
                        empirical_region=empirical_regions["corner"],
                        frozen_v11_prefix_matches=False,
                    )
                )

                exp["fresh_state"] = fresh
                exp["fresh_corner_support"] = fresh_support

                write_json(
                    fresh_dir / "actual_state_metrics.json",
                    fresh,
                )
                write_json(
                    fresh_dir / "corner_handoff_support.json",
                    fresh_support,
                )

                print(
                    "[handoff fresh] "
                    f"centroid="
                    f"{fresh['generated_goal_centroid_error_px']:.3f}px "
                    f"area="
                    f"{100.0*fresh['absolute_relative_area_error']:.3f}% "
                    f"C2="
                    f"{fresh['absolute_c2_goal_relative_orientation_error_deg']:.3f}deg "
                    f"corner_rmse="
                    f"{fresh['ordered_corner_rmse_px']:.3f}px "
                    f"native="
                    f"{fresh_controller_state['corner_native_error']:.6f} "
                    f"support={fresh_support['support_status']}"
                )

                # For this validation experiment, mixed-boundary is
                # intentionally permitted so that the unchanged controller
                # can generate actual operational evidence. Unsupported or
                # insufficient states are not commanded.
                if fresh_support.get("support_status") not in {
                    v12sup.HANDOFF_SUPPORTED,
                    v12sup.HANDOFF_BOUNDARY,
                }:
                    state_record["action"] = (
                        "experimental_cycle_corner_handoff_fresh_validation_failed"
                    )
                    summary["stop_reason"] = (
                        "experimental_cycle_corner_handoff_fresh_validation_failed"
                    )
                    print(
                        "[handoff] fresh returned state is not supported/"
                        "mixed-boundary for corner IBVS; controller NOT launched"
                    )
                    break

                # ------------------------------------------------------
                # Unchanged analytical corner controller.
                # ------------------------------------------------------
                controller_dir = handoff_root / "corner_ibvs"
                controller_dir.mkdir(parents=True, exist_ok=True)

                # Redirect only controller artifacts. The fixed analytical
                # goal configured earlier remains unchanged.
                geometry.OUTPUT_DIR = controller_dir
                geometry.DEFAULT_OUTPUT_DIR = controller_dir
                learned.OUTPUT_DIR = controller_dir
                replay.OUTPUT_DIR = controller_dir
                v8.OUTPUT_DIR = controller_dir

                learned.set_analytical_corner_diagnostics_collector(
                    geometry.AnalyticalGoalDiagnosticsCollector(
                        np.asarray(goal_quad, dtype=float).reshape(4, 2)
                    )
                )

                exp["controller_launched"] = True
                summary["ibvs_executed"] = True

                try:
                    q_final, analytical_df = (
                        learned.run_analytical_corner_ibvs_from_alpha(
                            world=world,
                            robot=robot,
                            q_alpha=returned_q,
                            goal_moment_features=goal_legacy,
                            goal_corner_norm=goal_corner_norm,
                        )
                    )
                finally:
                    learned.set_analytical_corner_diagnostics_collector(
                        None
                    )

                controller_csv = (
                    controller_dir
                    / "experimental_corner_ibvs_log.csv"
                )
                analytical_df.to_csv(controller_csv, index=False)

                (
                    controller_start,
                    controller_best,
                    convergence_reason,
                    controller_success,
                ) = geometry.summarize_analytical_df(
                    analytical_df
                )
                controller_diag = (
                    geometry.analytical_run_diagnostics(
                        analytical_df
                    )
                )

                exp["controller_success"] = bool(
                    controller_success
                )
                exp["controller_convergence_reason"] = (
                    convergence_reason
                )
                exp["controller_initial_rmse"] = (
                    geometry.safe_float(
                        controller_start.get(
                            "analytical_corner_rmse_norm"
                        )
                    )
                )
                exp["controller_best_rmse"] = (
                    geometry.safe_float(
                        controller_diag.get("best_rmse")
                    )
                )
                exp["controller_best_iter"] = (
                    controller_diag.get("best_iter")
                )
                exp["controller_final_q"] = (
                    np.asarray(q_final, dtype=float)
                    .reshape(6)
                    .tolist()
                )
                exp["controller_log_csv"] = str(controller_csv)

                state_record["action"] = (
                    "experimental_cycle_corner_handoff_ibvs_executed"
                )
                summary["stop_reason"] = (
                    "experimental_cycle_corner_handoff_ibvs_complete"
                )

                print(
                    "[handoff IBVS] "
                    f"initial_rmse="
                    f"{exp['controller_initial_rmse']:.6f} "
                    f"best_rmse="
                    f"{exp['controller_best_rmse']:.6f} "
                    f"best_iter={exp['controller_best_iter']} "
                    f"reason={convergence_reason} "
                    f"success={bool(controller_success)}"
                )

                # Do not command any further coarse action. Outer finally
                # restores original Dataset-B sample joints.
                break

            locality_one_step = summary[
                "c2_yaw_locality_exception_one_step"
            ]

            if (
                args.c2_yaw_locality_exception_one_step
                and not locality_one_step.get("executed")
                and locality_exception_diag.get("selection_would_change")
                and locality_exception_selected is not None
                and supervisor["decision"] != "HANDOFF_RECOMMENDED"
                and not supervisor["recovery_activated"]
                and not selected_is_prediction_consistency_override
                and not selected_is_hold_excursion
                and not raw_miss_activation["activated"]
            ):
                selected = locality_exception_selected
                selected_is_c2_yaw_locality_exception_one_step = True
                selection["selected_candidate_name"] = selected["name"]
                selection[
                    "v12_c2_yaw_locality_exception_one_step_execution_intent"
                ] = {
                    "enabled": True,
                    "candidate_name": selected["name"],
                    "baseline_candidate_name": (
                        normal_selected["name"] if normal_selected else None
                    ),
                    "execution_count_limit": 1,
                    "same_state_recomputation_required": True,
                    "sole_recomputation_failure_required": (
                        "initializer_delta_q_max_abs_within_limit"
                    ),
                }

            if (
                args.primary_direct_locality_exception_continuous
                and locality_exception_diag.get("selection_would_change")
                and locality_exception_selected is not None
                and not supervisor["recovery_activated"]
                and not selected_is_prediction_consistency_override
                and not selected_is_hold_excursion
                and not raw_miss_activation["activated"]
            ):
                # In this experimental mode a supported locally-safe coarse
                # correction is deliberately allowed before handoff. The
                # supervisor recommendation is retained as evidence but does
                # not terminate the run while such a correction exists.
                selected = locality_exception_selected
                selected_is_primary_direct_locality_exception_continuous = True
                selection["selected_candidate_name"] = selected["name"]

                selection[
                    "v12_primary_direct_locality_exception_execution_intent"
                ] = {
                    "enabled": True,
                    "candidate_name": selected["name"],
                    "baseline_candidate_name": (
                        normal_selected["name"] if normal_selected else None
                    ),
                    "primary_active_residual": (
                        locality_exception_diag.get(
                            "primary_active_residual"
                        )
                    ),
                    "required_direct_family": (
                        locality_exception_diag.get(
                            "required_direct_family"
                        )
                    ),
                    "same_state_recomputation_required": True,
                    "sole_recomputation_failure_required": (
                        "initializer_delta_q_max_abs_within_limit"
                    ),
                    "continuous_receding_horizon": True,
                }

                if supervisor["decision"] == "HANDOFF_RECOMMENDED":
                    selection[
                        "v12_handoff_deferred_for_primary_direct_locality_exception"
                    ] = {
                        "deferred": True,
                        "supervisor_recommended_controllers": (
                            supervisor.get(
                                "recommended_controllers", []
                            )
                        ),
                        "reason": (
                            "evidence_supported_locally_admissible_coarse_"
                            "correction_available"
                        ),
                    }

            if supervisor["cycle"]["cycle_detected"]:
                summary["cycle_detection_events"].append(
                    {"state_label": state_label, **supervisor["cycle"]}
                )
            if supervisor["stagnation"]["stagnation_detected"]:
                summary["stagnation_detection_events"].append(
                    {"state_label": state_label, **supervisor["stagnation"]}
                )

            selected_is_raw_miss_selection = bool(
                raw_miss_activation["activated"]
                and selected is not None
                and not selected_is_recovery
                and not selected_is_hold_excursion
                and not selected_is_c2_yaw_locality_exception_one_step
                and not selected_is_primary_direct_locality_exception_continuous
                and supervisor["decision"] != "HANDOFF_RECOMMENDED"
            )
            raw_miss_activation.update(
                {
                    "final_selected_candidate_name": (
                        selected["name"] if selected else None
                    ),
                    "action_selected_under_raw_miss_view": (
                        selected_is_raw_miss_selection
                    ),
                    "handoff_took_precedence": (
                        supervisor["decision"] == "HANDOFF_RECOMMENDED"
                    ),
                    "cycle_recovery_took_precedence": selected_is_recovery,
                }
            )

            if strict_completion["hysteretic_completion_suppressed"]:
                strict_completion.update(
                    {
                        "selector_continued_after_suppression": selected is not None,
                        "selected_candidate_after_suppression": (
                            selected["name"] if selected else None
                        ),
                        "normal_selected_candidate_after_suppression": (
                            normal_selected["name"] if normal_selected else None
                        ),
                    }
                )
                supervisor[
                    "strict_instantaneous_completion_experiment"
                ] = dict(strict_completion)

            write_json(state_dir / "actual_state_metrics.json", measured)
            write_csv(state_dir / "candidate_sweep.csv", candidate_rows)
            write_json(state_dir / "selection.json", selection)

            state_record = {
                "state_label": state_label,
                "actual_state": measured,
                "candidate_count": len(candidates),
                "coarse_motion_valid_candidate_count": int(
                    sum(c.get("coarse_motion_valid", False) for c in candidates)
                ),
                "normal_v11_selected_candidate": normal_selected,
                "selected_candidate": selected,
                "selected_candidate_is_v12_recovery": selected_is_recovery,
                "selected_candidate_is_prediction_consistency_override": selected_is_prediction_consistency_override,
                "selected_candidate_is_one_shot_hold_excursion": (
                    selected_is_hold_excursion
                ),
                "one_shot_hold_excursion": hold_selection,
                "strict_instantaneous_completion_experiment": strict_completion,
                "raw_miss_selection_activation": raw_miss_activation,
                "selected_candidate_is_raw_miss_selection": (
                    selected_is_raw_miss_selection
                ),
                "prediction_consistency": prediction_override_diag,
                "c2_yaw_locality_exception": locality_exception_diag,
                "c2_yaw_locality_exception_candidate": locality_exception_selected,
                "selected_candidate_is_c2_yaw_locality_exception_one_step": (
                    selected_is_c2_yaw_locality_exception_one_step
                ),
                "selected_candidate_is_primary_direct_locality_exception_continuous": (
                    selected_is_primary_direct_locality_exception_continuous
                ),
                "selection": selection,
                "v12_supervisor": supervisor,
                "action": None,
            }
            summary["states"].append(state_record)

            residual_status_memory = selection.get(
                "residual_status", residual_status_memory
            )

            print(
                f"\n[{state_label}] "
                f"centroid={measured['generated_goal_centroid_error_px']:.3f}px "
                f"area={100.0*measured['absolute_relative_area_error']:.3f}% "
                f"|C2|={measured['absolute_c2_goal_relative_orientation_error_deg']:.3f}deg "
                f"corner_rmse={measured['ordered_corner_rmse_px']:.3f}px "
                f"margin={measured['visibility_margin_px']:.3f}px "
                f"rank/cond={measured['interaction_matrix_rank']}/"
                f"{measured['interaction_matrix_condition']:.3f}"
            )

            if supervisor["cycle"]["cycle_detected"]:
                print(
                    f"[{state_label}] v12 cycle: "
                    f"start={supervisor['cycle']['cycle_start_state']} "
                    f"period={supervisor['cycle']['cycle_period']} "
                    f"axis={supervisor['cycle']['cycle_axis']} "
                    f"decision={supervisor['decision']}"
                )
            if supervisor["stagnation"]["stagnation_detected"]:
                print(
                    f"[{state_label}] v12 stagnation: "
                    f"window={supervisor['stagnation']['window_start_state']}-"
                    f"{supervisor['stagnation']['window_end_state']} "
                    f"residuals={supervisor['stagnation']['stagnating_residuals']}"
                )
            if strict_completion["hysteretic_completion_suppressed"]:
                print(
                    f"[{state_label}] hysteretic completion suppressed: "
                    f"raw={strict_completion['raw_values']} "
                    f"selected={strict_completion['selected_candidate_after_suppression']}"
                )
            if raw_miss_activation["activated"]:
                print(
                    f"[{state_label}] raw-miss selection: "
                    f"active={raw_miss_activation['temporary_active_residuals']} "
                    f"selected={raw_miss_activation['final_selected_candidate_name']}"
                )
            if selected_is_hold_excursion:
                print(
                    f"[{state_label}] one-shot hold excursion selected: "
                    f"{selected['name']}; normal policy resumes after S{state_index+1} "
                    "fresh recapture; second excursion disabled"
                )

            locality_one_step = summary[
                "c2_yaw_locality_exception_one_step"
            ]
            if (
                args.c2_yaw_locality_exception_one_step
                and locality_one_step.get("executed")
                and locality_one_step.get("successor_captured")
                and locality_one_step.get("to_state") == state_label
            ):
                state_record["action"] = (
                    "c2_yaw_locality_exception_successor_captured_no_further_move"
                )
                summary["stop_reason"] = (
                    "c2_yaw_locality_exception_one_step_complete"
                )
                print(
                    f"[{state_label}] C2/yaw locality-exception one-step successor "
                    "captured; no further move commanded"
                )
                break

            if strict_completion["strict_instantaneous_completion"]:
                state_record["action"] = "strict_instantaneous_completion_reached"
                summary["stop_reason"] = "strict_instantaneous_completion_reached"
                print(
                    f"[{state_label}] strict instantaneous completion reached; "
                    "no further coarse move commanded"
                )
                break

            if (
                supervisor["decision"] == "HANDOFF_RECOMMENDED"
                and not selected_is_primary_direct_locality_exception_continuous
            ):
                state_record["action"] = "HANDOFF_RECOMMENDED"
                summary["stop_reason"] = "controller_handoff_recommended_by_supervisor"
                print(
                    f"[{state_label}] HANDOFF_RECOMMENDED controllers="
                    f"{supervisor['recommended_controllers']}; no IBVS launched"
                )
                break

            if (
                args.c2_yaw_locality_exception_candidate_only
                and locality_exception_diag.get("selection_would_change")
                and supervisor["decision"] != "HANDOFF_RECOMMENDED"
                and not supervisor["recovery_activated"]
            ):
                state_record["action"] = (
                    "c2_yaw_locality_exception_candidate_evaluated_not_commanded"
                )
                summary["stop_reason"] = (
                    "c2_yaw_locality_exception_candidate_only_complete"
                )
                print(
                    f"[{state_label}] C2/yaw locality-exception candidate-only stop; "
                    f"normal="
                    f"{normal_selected['name'] if normal_selected else None} "
                    f"targeted="
                    f"{locality_exception_selected['name'] if locality_exception_selected else None} "
                    f"restored="
                    f"{locality_exception_diag.get('restored_candidate_names', [])}; "
                    "no locality-exception move commanded"
                )
                break

            if supervisor["recovery_activated"] and args.recovery_candidate_only:
                state_record["action"] = "recovery_candidates_evaluated_not_commanded"
                summary["stop_reason"] = "recovery_candidate_only_complete"
                print(
                    f"[{state_label}] recovery candidate-only stop; "
                    "no recovery move commanded"
                )
                break

            if selected_is_prediction_consistency_override and args.prediction_consistency_candidate_only:
                state_record["action"] = "prediction_consistency_candidate_evaluated_not_commanded"
                summary["stop_reason"] = "prediction_consistency_candidate_only_complete"
                print(
                    f"[{state_label}] prediction-consistency candidate-only stop; "
                    f"normal={normal_selected['name'] if normal_selected else None} "
                    f"override={selected['name']}; no override move commanded"
                )
                break

            if supervisor["recovery_activated"] and selected is None:
                state_record["action"] = "recovery_activated_no_safe_candidate"
                summary["stop_reason"] = "no_safe_v12_recovery_candidate"
                print(
                    f"[{state_label}] recovery type={supervisor['recovery_type']} "
                    "activated, but no candidate passed unchanged gates"
                )
                break

            if selected is None:
                state_record["action"] = "coarse_stop_no_safe_meaningful_progress"
                summary["stop_reason"] = (
                    "no_safe_bounded_candidate_satisfied_coarse_progress_rule"
                )
                print(
                    f"[{state_label}] no conservative balanced bounded improvement; "
                    "coarse loop stops and exposes this state for downstream handoff evaluation"
                )
                break

            print(
                f"[{state_label}] selected candidate: {selected['name']} "
                f"rot={selected['requested_optical_z_rotation_deg']:.1f}deg "
                f"trans={tuple(selected['requested_local_camera_translation_m'])}"
            )

            if not args.execute_closed_loop:
                state_record["action"] = "prediction_only_selected_move_not_commanded"
                summary["stop_reason"] = "prediction_only_complete"
                break

            if state_index >= args.max_coarse_steps:
                state_record["action"] = "max_coarse_steps_reached_no_move"
                summary["stop_reason"] = "max_coarse_steps_reached"
                break

            # Recompute immediately before execution from the same actual state.
            recomputed = core.evaluate_candidate(
                name=selected["name"] + "_recomputed",
                family=selected["family"],
                rotation_deg=float(selected["requested_optical_z_rotation_deg"]),
                local_translation_m=tuple(
                    selected["requested_local_camera_translation_m"]
                ),
                h0=measured,
                h0_camera_optical=camera_optical,
                mount=mount,
                camera_interpretation=audit["selected_camera_interpretation"],
                ee_interpretation=audit["selected_ee_interpretation"],
                top_points_world=top_points_world,
                desired_angle_deg=float(desired_moments["principal_angle_deg"]),
                desired_moments=desired_moments,
                goal_quad=goal_quad,
                learned=learned,
                world_T_base=world_T_base,
                ik_solver=ik_solver,
                q_current=q_dataset_initial,
                q_h0=q_state_actual,
                output_dir=state_dir,
            )
            recomputed.update(coarse_motion_gate_result(recomputed))

            if (
                selected_is_c2_yaw_locality_exception_one_step
                or selected_is_primary_direct_locality_exception_continuous
            ):
                required_sole_failure = (
                    "initializer_delta_q_max_abs_within_limit"
                )
                recomputed_failed_gates = list(
                    recomputed.get("coarse_motion_failed_gates", [])
                )

                if recomputed_failed_gates != [required_sole_failure]:
                    locality_mode = (
                        "C2/yaw one-step"
                        if selected_is_c2_yaw_locality_exception_one_step
                        else "continuous primary/direct"
                    )
                    raise RuntimeError(
                        f"{state_label}: targeted {locality_mode} locality "
                        "exception same-state recomputation did not reproduce "
                        "the required sole cumulative-S0 failure; "
                        f"got {recomputed_failed_gates}"
                    )

                metadata_key = (
                    "v12_c2_yaw_locality_exception_one_step"
                    if selected_is_c2_yaw_locality_exception_one_step
                    else "v12_primary_direct_locality_exception_continuous"
                )

                recomputed[metadata_key] = {
                    "executed_under_targeted_exception": True,
                    "primary_active_residual": (
                        selection.get("primary_active_residual")
                    ),
                    "required_direct_family": (
                        locality_exception_diag.get(
                            "required_direct_family"
                        )
                    ),
                    "ignored_gate": required_sole_failure,
                    "original_coarse_motion_valid": False,
                    "original_coarse_motion_failed_gates": (
                        recomputed_failed_gates
                    ),
                    "all_other_existing_gates_required": True,
                    "new_numeric_thresholds_introduced": False,
                    "local_joint_limits_changed": False,
                }

                # Admission is local to this recomputed candidate only.
                # Gate constants, evaluator semantics, and future candidate
                # evaluation remain unchanged.
                recomputed["coarse_motion_valid"] = True

            elif not recomputed["coarse_motion_valid"]:
                raise RuntimeError(
                    f"{state_label}: selected move failed same-state coarse-motion "
                    f"recomputation: {recomputed['coarse_motion_failed_gates']}"
                )
            if not np.allclose(
                np.asarray(recomputed["q_candidate_arm_rad"], dtype=float),
                np.asarray(selected["q_candidate_arm_rad"], dtype=float),
                atol=1e-8,
            ):
                raise RuntimeError(
                    f"{state_label}: selected move changed during recomputation"
                )
            if selected_is_recovery:
                recomputed["v12_recovery_type"] = selected["v12_recovery_type"]
                recomputed["v12_recovery_probe"] = selected[
                    "v12_recovery_probe"
                ]
                if supervisor["recovery_type"] == (
                    "exact_cycle_family_exclusion_recovery"
                ):
                    excluded_family = selection[
                        "generic_exact_cycle_family_exclusion"
                    ]["excluded_family"]
                    if canonical_candidate_action_family(recomputed) == excluded_family:
                        raise RuntimeError(
                            f"{state_label}: cycle-family recovery recomputed into "
                            f"excluded family {excluded_family!r}"
                        )
                    recomputed_selected, recomputed_recovery, _ = (
                        select_coarse_progress_candidate(
                            [recomputed],
                            renamed_reference(measured, state_label),
                            control_previous_status,
                        )
                    )
                else:
                    recomputed_selected, recomputed_recovery, _ = (
                        select_v12_recovery_candidate(
                            candidates=[recomputed],
                            reference=renamed_reference(measured, state_label),
                            residual_status_rows=selection["residual_status"],
                            recovery_type=str(supervisor["recovery_type"]),
                            primary_residual=selection.get("primary_active_residual"),
                        )
                    )
                if recomputed_selected is None:
                    raise RuntimeError(
                        f"{state_label}: selected v12 recovery failed same-state "
                        f"semantic recomputation: {recomputed_recovery}"
                    )

            if selected_is_hold_excursion:
                _, recomputed_normal_selection, _ = (
                    select_coarse_progress_candidate(
                        [recomputed],
                        renamed_reference(measured, state_label),
                        selection.get("residual_status"),
                    )
                )
                recomputed_hold_selected, recomputed_hold, recomputed_hold_pareto = (
                    select_one_shot_hold_excursion(
                        candidates=[recomputed],
                        reference=renamed_reference(measured, state_label),
                        normal_selection=recomputed_normal_selection,
                        supervisor=supervisor,
                        normal_terminal=True,
                        one_shot_consumed=hold_excursion_consumed,
                        existing_selected=None,
                    )
                )
                if recomputed_hold_selected is None:
                    raise RuntimeError(
                        f"{state_label}: one-shot hold excursion failed same-state "
                        f"semantic recomputation: {recomputed_hold}"
                    )
                recomputed["v12_one_shot_hold_excursion"] = True
                summary["one_shot_hold_excursion"].update(
                    {
                        "same_state_recomputation": recomputed_hold,
                        "same_state_recomputation_pareto_rows": (
                            recomputed_hold_pareto
                        ),
                    }
                )

            if selected_is_raw_miss_selection:
                _, recomputed_normal_selection, _ = (
                    select_coarse_progress_candidate(
                        [recomputed],
                        renamed_reference(measured, state_label),
                        residual_status_memory,
                    )
                )
                recomputed_completion = strict_instantaneous_completion_diagnostic(
                    recomputed_normal_selection["residual_status"]
                )
                (
                    recomputed_raw_selected,
                    _,
                    recomputed_raw_activation,
                    recomputed_raw_pareto,
                    _,
                ) = select_raw_miss_temporary_view(
                    candidates=[recomputed],
                    reference=renamed_reference(measured, state_label),
                    normal_selection=recomputed_normal_selection,
                    completion=recomputed_completion,
                )
                if recomputed_raw_selected is None:
                    raise RuntimeError(
                        f"{state_label}: raw-miss selection failed same-state "
                        f"semantic recomputation: {recomputed_raw_activation}"
                    )
                recomputed["v12_raw_miss_selection_activation"] = True
                raw_miss_activation.update(
                    {
                        "same_state_recomputation": recomputed_raw_activation,
                        "same_state_recomputation_pareto_rows": (
                            recomputed_raw_pareto
                        ),
                    }
                )

            q_target = np.asarray(
                recomputed["q_candidate_arm_rad"], dtype=float
            ).reshape(6)
            settle = replay.settle_to_joint_pose(
                world,
                robot,
                q_target,
                f"{args.sample_id}_{state_label}_to_S{state_index+1}",
                n_fallback_apply=200,
                n_settle=args.move_settle_steps,
            )
            state_record["action"] = (
                "raw_miss_selection_move_executed"
                if selected_is_raw_miss_selection
                else (
                    "one_shot_satisfied_residual_hold_excursion_executed"
                    if selected_is_hold_excursion
                    else (
                        "v12_single_recovery_move_executed"
                        if selected_is_recovery
                        else (
                            "c2_yaw_locality_exception_one_step_executed"
                            if selected_is_c2_yaw_locality_exception_one_step
                            else (
                                "primary_direct_locality_exception_continuous_executed"
                                if selected_is_primary_direct_locality_exception_continuous
                                else "bounded_move_executed"
                            )
                        )
                    )
                )
            )
            state_record["executed_move"] = recomputed
            state_record["settle"] = settle
            summary["executed_moves"].append(
                {
                    "from_state": state_label,
                    "to_state": f"S{state_index+1}",
                    "candidate": recomputed,
                    "settle": settle,
                    "v12_recovery": selected_is_recovery,
                    "v12_one_shot_hold_excursion": selected_is_hold_excursion,
                    "v12_raw_miss_selection_activation": (
                        selected_is_raw_miss_selection
                    ),
                    "v12_c2_yaw_locality_exception_one_step": (
                        selected_is_c2_yaw_locality_exception_one_step
                    ),
                    "v12_primary_direct_locality_exception_continuous": (
                        selected_is_primary_direct_locality_exception_continuous
                    ),
                }
            )
            q_state = np.asarray(settle["actual_q"], dtype=float).reshape(6)

            if selected_is_raw_miss_selection:
                summary["raw_miss_selected_actions"].append(
                    {
                        "from_state": state_label,
                        "to_state": f"S{state_index+1}",
                        "candidate_name": selected["name"],
                        "candidate_family": selected.get("family"),
                        "raw_missing_residuals": raw_miss_activation[
                            "raw_missing_residuals"
                        ],
                        "primary_temporary_active_residual": raw_miss_activation[
                            "primary_temporary_active_residual"
                        ],
                    }
                )

            if selected_is_hold_excursion:
                if hold_excursion_consumed:
                    raise RuntimeError(
                        "one-shot satisfied-residual hold excursion attempted twice"
                    )
                hold_excursion_consumed = True
                summary["one_shot_hold_excursion"].update(
                    {
                        "action_executed": True,
                        "one_shot_consumed": True,
                        "executed_candidate": recomputed,
                        "settle": settle,
                        "expected_post_excursion_state_label": f"S{state_index+1}",
                    }
                )

            if selected_is_primary_direct_locality_exception_continuous:
                summary[
                    "primary_direct_locality_exception_executions"
                ].append(
                    {
                        "from_state": state_label,
                        "to_state": f"S{state_index+1}",
                        "primary_active_residual": (
                            selection.get("primary_active_residual")
                        ),
                        "required_direct_family": (
                            locality_exception_diag.get(
                                "required_direct_family"
                            )
                        ),
                        "baseline_candidate_name": (
                            normal_selected["name"]
                            if normal_selected
                            else None
                        ),
                        "executed_candidate_name": selected["name"],
                        "recomputed_failed_gates_before_exception": list(
                            recomputed[
                                "v12_primary_direct_locality_exception_continuous"
                            ][
                                "original_coarse_motion_failed_gates"
                            ]
                        ),
                        "candidate": recomputed,
                        "settle": settle,
                    }
                )

            if selected_is_c2_yaw_locality_exception_one_step:
                locality_one_step = summary[
                    "c2_yaw_locality_exception_one_step"
                ]
                if locality_one_step.get("executed"):
                    raise RuntimeError(
                        "C2/yaw locality-exception one-step attempted more than once"
                    )

                locality_one_step.update(
                    {
                        "executed": True,
                        "from_state": state_label,
                        "to_state": f"S{state_index+1}",
                        "selected_candidate_name": selected["name"],
                        "baseline_candidate_name": (
                            normal_selected["name"]
                            if normal_selected
                            else None
                        ),
                        "recomputed_failed_gates_before_exception": list(
                            recomputed[
                                "v12_c2_yaw_locality_exception_one_step"
                            ][
                                "original_coarse_motion_failed_gates"
                            ]
                        ),
                        "recomputed_candidate": recomputed,
                        "settle": settle,
                    }
                )

            if selected_is_recovery:
                pending_prediction_delivery = None
            else:
                action_selection = (
                    control_selection
                    if selected_is_raw_miss_selection
                    else selection
                )
                pending_prediction_delivery = pcsel.make_pending_transition(
                    from_state_label=state_label,
                    candidate=recomputed,
                    primary_residual=action_selection.get(
                        "primary_active_residual"
                    ),
                    residual_status=action_selection.get("residual_status", {}),
                    measured=measured,
                    is_prediction_consistency_override=selected_is_prediction_consistency_override,
                )

            history_record = v12sup.make_history_record(
                state_index=state_index,
                selected_action_label=selected["name"],
                candidate_family=canonical_candidate_action_family(selected),
                primary_residual=(
                    control_selection.get("primary_active_residual")
                    if selected_is_raw_miss_selection
                    else selection.get("primary_active_residual")
                ),
                metrics=current_snapshot,
                residual_status=selection.get("residual_status", {}),
            )
            if selected_is_recovery:
                state_record["action_history_before_recovery"] = list(action_history)
                state_record["recovery_action_history_record"] = history_record
                state_record["action_history_reset_after_recovery"] = True
                action_history = []
                trajectory_matches_frozen_v11 = False
                summary["recovery_events"][-1].update(
                    {
                        "executed": True,
                        "executed_candidate": recomputed,
                        "history_reset_pending_fresh_cycle_evidence": True,
                    }
                )
            else:
                action_history.append(history_record)
                if (
                    selected_is_prediction_consistency_override
                    or selected_is_hold_excursion
                    or selected_is_raw_miss_selection
                ):
                    trajectory_matches_frozen_v11 = False

        else:
            summary["stop_reason"] = "state_evaluation_cap_reached"

        summary["completed"] = True
        summary["coarse_move_count"] = len(summary["executed_moves"])
        summary["v12_recovery_move_count"] = sum(
            bool(move.get("v12_recovery")) for move in summary["executed_moves"]
        )
        summary["recovery_move_count"] = summary["v12_recovery_move_count"]
        summary["final_state_label"] = (
            summary["states"][-1]["state_label"] if summary["states"] else None
        )
        summary["final_geometric_residuals"] = (
            v12sup.metric_snapshot(summary["states"][-1]["actual_state"])
            if summary["states"]
            else None
        )
        final_strict = (
            summary["states"][-1][
                "strict_instantaneous_completion_experiment"
            ]
            if summary["states"]
            else None
        )
        summary["final_strict_instantaneous_completion"] = (
            final_strict.get("strict_instantaneous_completion")
            if final_strict
            else None
        )
        summary["final_raw_values"] = (
            final_strict.get("raw_values") if final_strict else None
        )
        summary["final_raw_residuals"] = summary["final_raw_values"]
        summary["final_residual_statuses"] = (
            summary["states"][-1]["selection"].get("residual_status")
            if summary["states"]
            else None
        )
        summary["eventual_stop_reason"] = summary.get("stop_reason")
        summary["eventual_final_state_label"] = summary.get("final_state_label")

    except BaseException as exc:
        failure = exc
        summary.update(
            {
                "completed": False,
                "stop_reason": "closed_loop_exception",
                "failure": {
                    "exception_type": type(exc).__name__,
                    "exception_message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
    finally:
        nested_moment_owned_scene = bool(
            summary.get("nested_moment_runner_owned_scene", False)
        )
        preserve_terminal_state = bool(
            getattr(args, "preserve_terminal_state", False)
            and failure is None
            and summary.get("completed", False)
            and not nested_moment_owned_scene
        )

        if preserve_terminal_state:
            print(
                f"[closed-loop] preserving live terminal state for {args.sample_id}: "
                "Phase-2 continuous handoff"
            )
            summary["restoration"].update(
                {
                    "attempted": False,
                    "succeeded": None,
                    "skipped_for_phase2_continuous_handoff": True,
                }
            )
            summary["handoff_mode"] = "continuous_same_live_session"
            summary["no_home_restore_between_stages"] = True
            summary["no_endpoint_replay"] = True
            if live_runtime_context is not None:
                live_runtime_context["a6_terminal_state_preserved"] = True
                live_runtime_context["a6_summary"] = summary
        elif nested_moment_owned_scene:
            # The frozen moment convergence runner reopened the USD stage,
            # created its own World/robot handles, and performs restoration
            # to metadata current_joints in its own finally block.
            # The outer v12 handles are stale after that stage transition and
            # must never be commanded again.
            print(
                f"[closed-loop] outer restore skipped for {args.sample_id}: "
                "delegated to frozen moment runner"
            )

            nested = (
                summary
                .get("cycle_moment_handoff_experimental", {})
                .get("controller_summary")
            )

            nested = nested if isinstance(nested, dict) else {}

            summary["restoration"].update(
                {
                    "attempted": False,
                    "succeeded": None,
                    "delegated_to_nested_moment_runner": True,
                    "outer_restore_skipped_due_stale_scene_handles": True,
                    "nested_controller_return_code": (
                        summary
                        .get(
                            "cycle_moment_handoff_experimental",
                            {},
                        )
                        .get("controller_return_code")
                    ),
                    "nested_original_restored": nested.get(
                        "original_restored"
                    ),
                    "nested_original_restoration": nested.get(
                        "original_restoration"
                    ),
                    "nested_original_restoration_failure": nested.get(
                        "original_restoration_failure"
                    ),
                }
            )
        else:
            print(
                f"[closed-loop] restoring original {args.sample_id} joints"
            )
            summary["restoration"]["attempted"] = True
            try:
                restore = replay.settle_to_joint_pose(
                    world,
                    robot,
                    q_dataset_initial,
                    f"{args.sample_id}_closed_loop_restore_original",
                    n_fallback_apply=1200,
                    n_settle=args.restore_settle_steps,
                )
                summary["restoration"].update(
                    {"succeeded": True, "diagnostics": restore}
                )
            except Exception as restore_error:
                summary["restoration"].update(
                    {
                        "succeeded": False,
                        "exception_type": type(restore_error).__name__,
                        "exception_message": str(restore_error),
                        "traceback": traceback.format_exc(),
                    }
                )

        summary["original_state_restoration_status"] = dict(
            summary.get("restoration", {})
        )
        summary["one_shot_hold_excursion"].update(
            {
                "eventual_stop_reason": summary.get("stop_reason"),
                "eventual_final_state_label": (
                    summary.get("final_state_label")
                    or (
                        summary["states"][-1]["state_label"]
                        if summary.get("states")
                        else None
                    )
                ),
            }
        )
        summary["eventual_stop_reason"] = summary.get("stop_reason")
        summary["eventual_final_state_label"] = (
            summary.get("final_state_label")
            or (
                summary["states"][-1]["state_label"]
                if summary.get("states")
                else None
            )
        )
        write_json(
            output_dir / "closed_loop_initializer_summary.json",
            summary,
        )

    if failure is not None:
        raise failure
    return summary


def self_test() -> None:
    # No Isaac imports/execution. Test only local naming/serialization assumptions.
    fake = argparse.Namespace(
        sample_id="sample_0047",
        self_test=True,
    )
    assert fake.sample_id == "sample_0047"
    assert core.PREFERRED_BALANCED_CANDIDATE_NAME == "yaw10_best_xyz_auto"
    assert math.isclose(ATOMIC_TRANSLATION_M, 0.01)
    s2_R = np.array([
        [1.0000000000000004, -5.653889930109651e-16, -2.6047351421111575e-16],
        [2.601592746103976e-16, 1.0000000000000007, -4.596746917582428e-16],
        [3.4970820111587663e-16, 6.407271248791797e-16, 1.0],
    ])
    assert np.allclose(s2_R, np.eye(3), rtol=0.0, atol=1e-12)
    fake_s4 = {
        "predicted": {
            "generated_goal_centroid_error_px": 4.772,
            "absolute_relative_area_error": 0.83816,
            "absolute_c2_error_deg": 4.405,
            "ordered_corner_rmse_px": 99.982,
            "visibility_margin_px": 103.0,
        }
    }
    s4_status = residual_status(fake_s4)
    assert s4_status["centroid"]["status"] == "satisfied"
    assert s4_status["c2"]["status"] == "satisfied"
    assert s4_status["area"]["status"] == "active"

    fake_s8 = {
        "predicted": {
            "generated_goal_centroid_error_px": 12.151,
            "absolute_relative_area_error": 0.81307,
            "absolute_c2_error_deg": 4.552,
            "ordered_corner_rmse_px": 95.526,
            "visibility_margin_px": 86.0,
        }
    }
    s8_status = residual_status(fake_s8, s4_status)
    assert s8_status["centroid"]["status"] == "satisfied"
    assert s8_status["centroid"]["transition"] == "remain_satisfied_inside_hold_band"
    assert s8_status["c2"]["status"] == "satisfied"
    assert s8_status["area"]["status"] == "active"

    # Exact-scale numerical identity case: historical angular conversion may
    # fail its ultra-tight threshold while the relative transform is identity
    # to machine precision. v7 must accept this for coarse-motion validity.
    fake_candidate = {
        "is_h0_reference": False,
        "controller_stage_runtime_gates": {
            "mount_roundtrip_rotation_numerical": False,
            "predicted_area_in_handoff_range": False,
            "camera_translation_within_0p03_m": True,
        },
        "mount_roundtrip": {
            "rotation_residual_deg": 1.2074182697257333e-06,
            "source_inverse_times_target": [
                [1.0000000000000004, -5.653889930109651e-16, -2.6047351421111575e-16, 0.0],
                [2.601592746103976e-16, 1.0000000000000007, -4.596746917582428e-16, 0.0],
                [3.4970820111587663e-16, 6.407271248791797e-16, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        },
    }
    gate_test = coarse_motion_gate_result(fake_candidate)
    assert gate_test["candidate_mount_roundtrip_policy"]["historical_rotation_gate_pass"] is False
    assert gate_test["candidate_mount_roundtrip_policy"]["matrix_identity_pass"] is True
    assert gate_test["candidate_mount_roundtrip_policy"]["effective_rotation_gate_pass"] is True
    assert gate_test["coarse_motion_valid"] is True

    # Sample-0002-style S0 policy regression: all active task residuals improve
    # meaningfully, but corner RMSE falls by only ~1.635%. v11 must admit this
    # candidate while the unchanged legacy compatibility selector rejects it.
    sample_0002_reference = {
        "name": "sample_0002_S0_reference",
        "is_h0_reference": True,
        "predicted": {
            "generated_goal_centroid_error_px": 494.245,
            "absolute_relative_area_error": 0.82376,
            "absolute_c2_error_deg": 11.846,
            "ordered_corner_rmse_px": 503.815,
            "visibility_margin_px": 38.0,
        },
    }
    sample_0002_candidate = {
        "name": "S0_translate_y_minus10mm",
        "is_h0_reference": False,
        "coarse_motion_valid": True,
        "delta_q_from_h0_norm_rad": 0.10,
        "delta_q_from_h0_max_abs_rad": 0.08,
        "predicted": {
            "generated_goal_centroid_error_px": 490.0,
            "absolute_relative_area_error": 0.80,
            "absolute_c2_error_deg": 11.2,
            "ordered_corner_rmse_px": 495.58,
            "visibility_margin_px": 37.0,
        },
    }
    selected_v11, selection_v11, _ = select_coarse_progress_candidate(
        [sample_0002_candidate], sample_0002_reference
    )
    assert selected_v11 is sample_0002_candidate
    diagnostics = selection_v11[
        "candidate_corner_rmse_policy_diagnostics"
    ][sample_0002_candidate["name"]]
    expected_reduction = (503.815 - 495.58) / 503.815
    assert math.isclose(
        diagnostics["historical_corner_rmse_reduction_fraction"],
        expected_reduction,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    assert 0.0163 < expected_reduction < 0.0164
    assert diagnostics[
        "historical_corner_rmse_reduction_at_least_2_percent"
    ] is False
    assert diagnostics[
        "would_have_been_rejected_by_old_2_percent_gate"
    ] is True
    assert diagnostics[
        "admitted_under_new_active_residual_semantics"
    ] is True
    assert selection_v11["corner_rmse_policy"] == CORNER_RMSE_POLICY
    legacy_compatibility = selection_v11["legacy_all_active_compatibility"]
    assert legacy_compatibility["historical_policy_preserved"] is True
    assert legacy_compatibility["used_for_v11_live_selection"] is False
    assert legacy_compatibility["selected_candidate_name"] is None
    assert legacy_compatibility["selection_summary"][
        "viable_candidate_names"
    ] == []

    def synthetic_candidate(
        name: str,
        *,
        family: str,
        centroid: float,
        area: float,
        c2: float,
        rmse: float,
        dq_norm: float = 0.10,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "family": family,
            "is_h0_reference": False,
            "coarse_motion_valid": True,
            "delta_q_from_h0_norm_rad": dq_norm,
            "delta_q_from_h0_max_abs_rad": dq_norm,
            "predicted": {
                "generated_goal_centroid_error_px": centroid,
                "absolute_relative_area_error": area,
                "absolute_c2_error_deg": c2,
                "ordered_corner_rmse_px": rmse,
                "visibility_margin_px": 39.0,
            },
        }

    far_reference = {
        "name": "sample_0002_pathology_reference",
        "family": "reference",
        "is_h0_reference": True,
        "predicted": {
            "generated_goal_centroid_error_px": 490.0,
            "absolute_relative_area_error": 0.82,
            "absolute_c2_error_deg": 12.0,
            "ordered_corner_rmse_px": 500.0,
            "visibility_margin_px": 40.0,
        },
    }

    # Test A: a +5 degree sign probe that worsens C2 by 5 degrees is diagnostic
    # only and also violates the single 25% non-primary growth bound.
    worsening_probe = synthetic_candidate(
        "yaw_sign_probe_plus5",
        family="optical_z_sign_probe",
        centroid=480.0,
        area=0.82,
        c2=17.0,
        rmse=495.0,
    )
    selected_a, summary_a, _ = select_active_residual_candidate(
        [worsening_probe], far_reference
    )
    assert selected_a is None
    diagnostics_a = summary_a["candidate_checks"][worsening_probe["name"]]
    assert diagnostics_a["yaw_sign_probe_role"] == (
        "rejected_because_it_worsened_c2"
    )
    assert diagnostics_a["checks"]["yaw_sign_probe_execution_pass"] is False
    assert diagnostics_a["cross_residual_degradation_guard_pass"] is False

    # Test B: strong primary centroid progress with only small bounded area/C2
    # deterioration remains admissible; not every active residual must improve.
    acceptable_tradeoff = synthetic_candidate(
        "acceptable_centroid_tradeoff",
        family="local_camera_translation_y",
        centroid=420.0,
        area=0.83,
        c2=13.0,
        rmse=490.0,
    )
    selected_b, summary_b, _ = select_active_residual_candidate(
        [acceptable_tradeoff], far_reference
    )
    assert selected_b is acceptable_tradeoff
    diagnostics_b = summary_b["candidate_checks"][acceptable_tradeoff["name"]]
    assert diagnostics_b["cross_residual_degradation_guard_pass"] is True
    assert diagnostics_b["checks"][
        "primary_active_residual_meaningfully_improves"
    ] is True

    # Test C: a mixed candidate that improves centroid and C2 dominates a pure
    # candidate that improves centroid but worsens C2, without a weighted score.
    pure_candidate = synthetic_candidate(
        "pure_centroid_candidate",
        family="local_camera_translation_y",
        centroid=450.0,
        area=0.82,
        c2=13.0,
        rmse=492.0,
    )
    mixed_candidate = synthetic_candidate(
        "mixed_centroid_c2_candidate",
        family="mixed_translation_yaw",
        centroid=440.0,
        area=0.82,
        c2=8.0,
        rmse=488.0,
    )
    selected_c, summary_c, _ = select_active_residual_candidate(
        [pure_candidate, mixed_candidate], far_reference
    )
    assert selected_c is mixed_candidate
    assert summary_c["active_pareto_keys"] == [
        "generated_goal_centroid_error_px",
        "absolute_relative_area_error",
        "absolute_c2_error_deg",
    ]

    # Test D: inside all hold bands, preserve v10's contraction rule: among
    # nondominated candidates that meaningfully improve the primary residual,
    # choose the smaller joint-space action.
    near_reference = {
        "name": "near_goal_reference",
        "family": "reference",
        "is_h0_reference": True,
        "predicted": {
            "generated_goal_centroid_error_px": 15.0,
            "absolute_relative_area_error": 0.15,
            "absolute_c2_error_deg": 4.0,
            "ordered_corner_rmse_px": 90.0,
            "visibility_margin_px": 50.0,
        },
    }
    near_small = synthetic_candidate(
        "near_small_action",
        family="local_camera_translation_x_fine",
        centroid=13.0,
        area=0.14,
        c2=4.5,
        rmse=89.0,
        dq_norm=0.01,
    )
    near_large = synthetic_candidate(
        "near_large_action",
        family="local_camera_translation_x",
        centroid=11.0,
        area=0.149,
        c2=4.0,
        rmse=88.0,
        dq_norm=0.10,
    )
    selected_d, summary_d, _ = select_active_residual_candidate(
        [near_small, near_large], near_reference
    )
    assert summary_d["far_field_policy_active"] is False
    assert summary_d["near_goal_contraction"]["used_this_state"] is True
    assert selected_d is near_small

    # 1-2: only the isolated cumulative-S0 gate is ignored. Any additional
    # local/safety failure remains authoritative.
    cumulative_only = {
        "is_h0_reference": False,
        "controller_stage_runtime_gates": {
            RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE: False,
            "candidate_delta_q_norm_within_limit": True,
            "candidate_delta_q_max_abs_within_limit": True,
            "ik_success": True,
        },
    }
    cumulative_only_result = coarse_motion_gate_result(cumulative_only)
    assert cumulative_only_result["coarse_motion_valid"] is True
    assert candidate_restored_only_by_receding_locality(cumulative_only_result)

    cumulative_and_local = {
        "is_h0_reference": False,
        "controller_stage_runtime_gates": {
            RECEDING_HORIZON_IGNORED_CUMULATIVE_GATE: False,
            "candidate_delta_q_norm_within_limit": False,
            "candidate_delta_q_max_abs_within_limit": True,
            "ik_success": True,
        },
    }
    cumulative_and_local_result = coarse_motion_gate_result(cumulative_and_local)
    assert cumulative_and_local_result["coarse_motion_valid"] is False
    assert cumulative_and_local_result["coarse_motion_failed_gates"] == [
        "candidate_delta_q_norm_within_limit"
    ]
    assert not candidate_restored_only_by_receding_locality(
        cumulative_and_local_result
    )

    def cycle_candidate(
        name: str,
        *,
        translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        yaw_deg: float = 0.0,
        valid: bool = True,
        reference: bool = False,
    ) -> dict[str, Any]:
        predicted = {
            "generated_goal_centroid_error_px": 490.0 if reference else 420.0,
            "absolute_relative_area_error": 0.82,
            "absolute_c2_error_deg": 12.0 if reference else 10.0,
            "ordered_corner_rmse_px": 500.0 if reference else 490.0,
            "visibility_margin_px": 40.0 if reference else 39.0,
        }
        return {
            "name": name,
            "family": "synthetic_structured_family",
            "is_h0_reference": reference,
            "requested_local_camera_translation_m": translation,
            "requested_optical_z_rotation_deg": yaw_deg,
            "coarse_motion_valid": valid,
            "delta_q_from_h0_norm_rad": 0.1,
            "delta_q_from_h0_max_abs_rad": 0.08,
            "predicted": predicted,
        }

    def exact_period_two_cycle(axis: str) -> dict[str, Any]:
        history = []
        for index in range(8):
            plus = index % 2 == 0
            if axis == "yaw":
                label = f"S{index}_yaw_{'plus' if plus else 'minus'}5deg"
                family = "yaw"
            else:
                label = (
                    f"S{index}_translate_{axis}_"
                    f"{'plus' if plus else 'minus'}10mm"
                )
                family = f"translation_{axis}"
            history.append(
                v12sup.make_history_record(
                    state_index=index,
                    selected_action_label=label,
                    candidate_family=family,
                    primary_residual="centroid",
                    metrics={
                        "centroid_error_px": 20.0,
                        "absolute_relative_area_error": 0.2,
                        "absolute_c2_error_deg": 8.0,
                        "corner_rmse_px": 30.0,
                        "visibility_margin_px": 20.0,
                    },
                    residual_status={},
                )
            )
        return v12sup.detect_sustained_cycle(
            history,
            {
                "centroid_error_px": 20.0,
                "absolute_relative_area_error": 0.2,
                "absolute_c2_error_deg": 8.0,
                "corner_rmse_px": 30.0,
                "visibility_margin_px": 20.0,
            },
        )

    x_candidate = cycle_candidate(
        "translate_x_plus10mm", translation=(0.01, 0.0, 0.0)
    )
    z_candidate = cycle_candidate(
        "translate_z_plus2p5mm", translation=(0.0, 0.0, 0.0025)
    )
    h0_reference = cycle_candidate(
        "current_state_reference", reference=True, valid=False
    )
    unsupported_x = {
        "cycle": exact_period_two_cycle("x"),
        "recommended_controllers": [],
        "decision": "PRESERVE_V11_NO_EVIDENCE_SUPPORTED_RECOVERY_TYPE",
        "handoff_support": {},
    }
    selected_x, diagnostic_x, _ = select_after_cycle_family_exclusion(
        candidates=[h0_reference, x_candidate, z_candidate],
        reference=h0_reference,
        previous_residual_status=None,
        supervisor=unsupported_x,
        normal_selected=x_candidate,
    )
    assert selected_x is z_candidate
    assert diagnostic_x["excluded_family"] == "translation_x"
    assert diagnostic_x["blocked_candidate_names"] == [x_candidate["name"]]
    assert diagnostic_x["reference_preserved_separately_for_selector"] is True

    yaw_candidate = cycle_candidate("yaw_plus5deg", yaw_deg=5.0)
    y_candidate = cycle_candidate(
        "translate_y_plus10mm", translation=(0.0, 0.01, 0.0)
    )
    unsupported_yaw = {
        **unsupported_x,
        "cycle": exact_period_two_cycle("yaw"),
    }
    selected_yaw, diagnostic_yaw, _ = select_after_cycle_family_exclusion(
        candidates=[yaw_candidate, y_candidate],
        reference=h0_reference,
        previous_residual_status=None,
        supervisor=unsupported_yaw,
        normal_selected=yaw_candidate,
    )
    assert selected_yaw is y_candidate
    assert diagnostic_yaw["excluded_family"] == "yaw"

    supported_handoff = {
        **unsupported_x,
        "recommended_controllers": ["corner"],
        "decision": "HANDOFF_RECOMMENDED",
    }
    selected_handoff, diagnostic_handoff, _ = (
        select_after_cycle_family_exclusion(
            candidates=[x_candidate, z_candidate],
            reference=h0_reference,
            previous_residual_status=None,
            supervisor=supported_handoff,
            normal_selected=x_candidate,
        )
    )
    assert selected_handoff is None
    assert diagnostic_handoff["handoff_took_precedence"] is True
    assert not diagnostic_handoff["cycle_family_exclusion_recovery_attempted"]

    invalid_z = cycle_candidate(
        "translate_z_invalid", translation=(0.0, 0.0, 0.01), valid=False
    )
    selected_none, diagnostic_none, _ = select_after_cycle_family_exclusion(
        candidates=[x_candidate, invalid_z],
        reference=h0_reference,
        previous_residual_status=None,
        supervisor=unsupported_x,
        normal_selected=x_candidate,
    )
    assert selected_none is None
    assert diagnostic_none["no_safe_non_cycle_family_candidate"] is True

    non_cycle = {
        **unsupported_x,
        "cycle": {"cycle_detected": False},
        "decision": "PRESERVE_V11_NO_SUSTAINED_CYCLE",
    }
    selected_normal, diagnostic_normal, _ = select_after_cycle_family_exclusion(
        candidates=[x_candidate, z_candidate],
        reference=h0_reference,
        previous_residual_status=None,
        supervisor=non_cycle,
        normal_selected=x_candidate,
    )
    assert selected_normal is None
    assert diagnostic_normal["reason"] == "no_exact_cycle"
    assert x_candidate["name"] == "translate_x_plus10mm"

    # One-shot satisfied-residual hold-excursion tests A-J.
    hold_reference = {
        "name": "hold_excursion_reference",
        "is_h0_reference": True,
        "predicted": {
            "generated_goal_centroid_error_px": 18.0,
            "absolute_relative_area_error": 0.4569,
            "absolute_c2_error_deg": 23.62,
            "ordered_corner_rmse_px": 30.0,
            "visibility_margin_px": 20.0,
        },
    }
    previous_hold_status = {
        "centroid": {"status": "satisfied"},
        "area": {"status": "active"},
        "c2": {"status": "active"},
    }

    def hold_candidate(
        name: str,
        *,
        centroid: float = 21.0,
        area: float = 0.40,
        c2: float = 12.0,
        margin: float = 19.0,
        coarse_valid: bool = True,
        dq_norm: float = 0.10,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "family": "bounded_yaw_translation_combination",
            "is_h0_reference": False,
            "coarse_motion_valid": coarse_valid,
            "requested_local_camera_translation_m": (0.0, 0.0, 0.0),
            "requested_optical_z_rotation_deg": -10.0,
            "delta_q_from_h0_norm_rad": dq_norm,
            "delta_q_from_h0_max_abs_rad": 0.08,
            "predicted": {
                "generated_goal_centroid_error_px": centroid,
                "absolute_relative_area_error": area,
                "absolute_c2_error_deg": c2,
                "ordered_corner_rmse_px": 28.0,
                "visibility_margin_px": margin,
            },
        }

    no_cycle_no_handoff = {
        "cycle": {"cycle_detected": False},
        "recommended_controllers": [],
        "decision": "PRESERVE_V11_TERMINAL_NO_SUPPORTED_HANDOFF",
        "recovery_activated": False,
        "handoff_support": {},
    }

    def normal_hold_selection(
        candidates: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        selected_candidate, normal_summary, _ = select_coarse_progress_candidate(
            candidates,
            hold_reference,
            previous_hold_status,
        )
        return selected_candidate, normal_summary

    # A: an ordinary viable candidate keeps the new mechanism inactive.
    productive = hold_candidate("productive", centroid=19.0)
    productive_selected, productive_summary = normal_hold_selection([productive])
    assert productive_selected is productive
    hold_a, diag_a, _ = select_one_shot_hold_excursion(
        candidates=[productive],
        reference=hold_reference,
        normal_selection=productive_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=False,
        one_shot_consumed=False,
        existing_selected=productive_selected,
    )
    assert hold_a is None
    assert not diag_a["trigger_conditions"]["normal_selector_terminal"]

    hold_only = hold_candidate("generic_hold_only_candidate")
    hold_only_normal, hold_only_summary = normal_hold_selection([hold_only])
    assert hold_only_normal is None

    # B: an exact cycle blocks hold excursion.
    cycle_supervisor = {
        **no_cycle_no_handoff,
        "cycle": {"cycle_detected": True},
    }
    hold_b, diag_b, _ = select_one_shot_hold_excursion(
        candidates=[hold_only],
        reference=hold_reference,
        normal_selection=hold_only_summary,
        supervisor=cycle_supervisor,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_b is None
    assert not diag_b["trigger_conditions"]["no_exact_cycle"]

    # C: supported handoff takes precedence.
    handoff_supervisor = {
        **no_cycle_no_handoff,
        "recommended_controllers": ["corner"],
        "decision": "HANDOFF_RECOMMENDED",
    }
    hold_c, diag_c, _ = select_one_shot_hold_excursion(
        candidates=[hold_only],
        reference=hold_reference,
        normal_selection=hold_only_summary,
        supervisor=handoff_supervisor,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_c is None
    assert not diag_c["trigger_conditions"]["no_supported_handoff"]

    # D: a candidate failing only satisfied hold becomes eligible.
    hold_d, diag_d, _ = select_one_shot_hold_excursion(
        candidates=[hold_only],
        reference=hold_reference,
        normal_selection=hold_only_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_d is hold_only
    assert diag_d["hold_only_restored_candidates"] == [hold_only["name"]]
    assert diag_d["selected_candidate_failed_checks_before_relaxation"] == [
        "satisfied_residual_hold_pass"
    ]

    # E-G: hold plus visibility, coarse-motion, or primary-progress failure
    # can never be restored.
    visibility_failure = hold_candidate("hold_plus_visibility", margin=10.0)
    _, visibility_summary = normal_hold_selection([visibility_failure])
    hold_e, diag_e, _ = select_one_shot_hold_excursion(
        candidates=[visibility_failure],
        reference=hold_reference,
        normal_selection=visibility_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_e is None
    assert not diag_e["trigger_conditions"]["hold_only_candidate_exists"]

    coarse_failure = hold_candidate("hold_plus_coarse", coarse_valid=False)
    _, coarse_summary = normal_hold_selection([coarse_failure])
    hold_f, diag_f, _ = select_one_shot_hold_excursion(
        candidates=[coarse_failure],
        reference=hold_reference,
        normal_selection=coarse_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_f is None
    assert not diag_f["trigger_conditions"]["hold_only_candidate_exists"]

    primary_failure = hold_candidate("hold_plus_primary", c2=23.4)
    _, primary_summary = normal_hold_selection([primary_failure])
    hold_g, diag_g, _ = select_one_shot_hold_excursion(
        candidates=[primary_failure],
        reference=hold_reference,
        normal_selection=primary_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_g is None
    assert not diag_g["trigger_conditions"]["hold_only_candidate_exists"]

    # H: two Pareto-safe hold-only candidates use current primary-residual
    # ordering, not lexical candidate-name preference.
    primary_better = hold_candidate(
        "zzz_primary_better", area=0.44, c2=10.0, dq_norm=0.12
    )
    secondary_better = hold_candidate(
        "aaa_secondary_better", area=0.36, c2=12.0, dq_norm=0.05
    )
    _, multiple_summary = normal_hold_selection(
        [primary_better, secondary_better]
    )
    hold_h, diag_h, _ = select_one_shot_hold_excursion(
        candidates=[primary_better, secondary_better],
        reference=hold_reference,
        normal_selection=multiple_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=False,
        existing_selected=None,
    )
    assert hold_h is primary_better
    assert len(diag_h["candidate_pool_after_hold_relaxation"]) == 2

    # I: consuming the one-shot permanently blocks a second excursion.
    hold_i, diag_i, _ = select_one_shot_hold_excursion(
        candidates=[hold_only],
        reference=hold_reference,
        normal_selection=hold_only_summary,
        supervisor=no_cycle_no_handoff,
        normal_terminal=True,
        one_shot_consumed=True,
        existing_selected=None,
    )
    assert hold_i is None
    assert not diag_i["trigger_conditions"]["one_shot_not_previously_consumed"]

    # J: ordinary hysteresis reactivates a previously satisfied centroid when
    # the fresh observation exceeds its existing 20 px hold threshold.
    post_excursion_reference = {
        **hold_reference,
        "predicted": {
            **hold_reference["predicted"],
            "generated_goal_centroid_error_px": 20.1,
        },
    }
    post_status = residual_status(post_excursion_reference, previous_hold_status)
    assert post_status["centroid"]["status"] == "active"
    assert post_status["centroid"]["transition"] == (
        "reactivate_exceeded_hold_band"
    )

    # Strict instantaneous completion tests A-J.
    def completion_reference(
        centroid: float,
        area: float,
        c2: float,
    ) -> dict[str, Any]:
        return {
            "name": "strict_completion_reference",
            "is_h0_reference": True,
            "predicted": {
                "generated_goal_centroid_error_px": centroid,
                "absolute_relative_area_error": area,
                "absolute_c2_error_deg": c2,
                "ordered_corner_rmse_px": 30.0,
                "visibility_margin_px": 20.0,
            },
        }

    prior_satisfied = {
        "centroid": {"status": "satisfied"},
        "area": {"status": "satisfied"},
        "c2": {"status": "satisfied"},
    }
    statuses_a = residual_status(completion_reference(8.0, 0.08, 4.0))
    completion_a = strict_instantaneous_completion_diagnostic(statuses_a)
    assert completion_a["hysteretic_all_satisfied"] is True
    assert completion_a["strict_instantaneous_completion"] is True
    assert completion_a["hysteretic_completion_suppressed"] is False

    statuses_b = residual_status(
        completion_reference(13.9, 0.099, 3.7),
        prior_satisfied,
    )
    completion_b = strict_instantaneous_completion_diagnostic(statuses_b)
    assert completion_b["hysteretic_all_satisfied"] is True
    assert completion_b["strict_instantaneous_completion"] is False
    assert completion_b["hysteretic_completion_suppressed"] is True
    assert completion_b["raw_passes"]["centroid"] is False

    statuses_c = residual_status(
        completion_reference(8.0, 0.11, 4.0),
        prior_satisfied,
    )
    completion_c = strict_instantaneous_completion_diagnostic(statuses_c)
    assert completion_c["hysteretic_completion_suppressed"] is True
    assert completion_c["raw_passes"]["area"] is False

    statuses_d = residual_status(
        completion_reference(8.0, 0.08, 6.0),
        prior_satisfied,
    )
    completion_d = strict_instantaneous_completion_diagnostic(statuses_d)
    assert completion_d["hysteretic_completion_suppressed"] is True
    assert completion_d["raw_passes"]["c2"] is False

    strict_current_state = {
        "centroid_error_px": 13.9,
        "absolute_relative_area_error": 0.099,
        "absolute_c2_error_deg": 3.7,
        "corner_rmse_px": 30.0,
        "visibility_margin_px": 20.0,
    }
    insufficient_handoff = {
        controller: {
            "controller": controller,
            "support_status": v12sup.HANDOFF_INSUFFICIENT,
        }
        for controller in ("corner", "moment")
    }

    # E: without hysteretic all-satisfied status, the wrapper is byte-for-byte
    # decision-equivalent to the existing supervisor result.
    statuses_e = residual_status(
        completion_reference(13.9, 0.099, 3.7),
        {
            "centroid": {"status": "active"},
            "area": {"status": "satisfied"},
            "c2": {"status": "satisfied"},
        },
    )
    completion_e = strict_instantaneous_completion_diagnostic(statuses_e)
    base_e = v12sup.evaluate_supervisory_transition(
        sample_id="synthetic",
        action_history=[],
        current_state=strict_current_state,
        residual_status=statuses_e,
        primary_residual="centroid",
        normal_selected_action=None,
        handoff_support=insufficient_handoff,
    )
    wrapped_e = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=[],
        current_state=strict_current_state,
        residual_status_rows=statuses_e,
        primary_residual="centroid",
        normal_selected_action=None,
        handoff_support=insufficient_handoff,
        completion=completion_e,
    )
    assert completion_e["hysteretic_completion_suppressed"] is False
    assert wrapped_e["decision"] == base_e["decision"]
    assert wrapped_e["geometry_converged"] == base_e["geometry_converged"]

    # F: suppression with no viable selector action exposes the unchanged
    # terminal/no-candidate path; it does not invent motion.
    wrapped_f = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=[],
        current_state=strict_current_state,
        residual_status_rows=statuses_b,
        primary_residual=None,
        normal_selected_action=None,
        handoff_support=insufficient_handoff,
        completion=completion_b,
    )
    assert wrapped_f["terminal_condition"] is True
    assert wrapped_f["recovery_activated"] is False
    assert wrapped_f["decision"] == (
        "PRESERVE_V11_TERMINAL_NO_SUPPORTED_HANDOFF"
    )

    # G: if the unchanged selector supplies an action, strict suppression does
    # not block or replace it.
    wrapped_g = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=[],
        current_state=strict_current_state,
        residual_status_rows=statuses_b,
        primary_residual=None,
        normal_selected_action="synthetic_existing_selector_action",
        handoff_support=insufficient_handoff,
        completion=completion_b,
    )
    assert wrapped_g["terminal_condition"] is False
    assert wrapped_g["normal_selected_action"] == (
        "synthetic_existing_selector_action"
    )
    assert wrapped_g["decision"] == "PRESERVE_V11_NO_SUSTAINED_CYCLE"

    strict_cycle_history: list[dict[str, Any]] = []
    for index in range(8):
        plus = index % 2 == 0
        strict_cycle_history.append(
            v12sup.make_history_record(
                state_index=index,
                selected_action_label=(
                    f"S{index}_translate_x_"
                    f"{'plus' if plus else 'minus'}10mm"
                ),
                candidate_family="translation_x",
                primary_residual=None,
                metrics=strict_current_state,
                residual_status=statuses_b,
            )
        )

    # H: cycle evidence remains active after completion suppression.
    wrapped_h = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=strict_cycle_history,
        current_state=strict_current_state,
        residual_status_rows=statuses_b,
        primary_residual=None,
        normal_selected_action="translate_x_plus10mm",
        handoff_support=insufficient_handoff,
        completion=completion_b,
    )
    assert wrapped_h["cycle"]["cycle_detected"] is True
    assert wrapped_h["decision"] != "PRESERVE_V11_GEOMETRY_CONVERGED"

    # I: supported handoff retains precedence after suppression.
    supported_corner = {
        **insufficient_handoff,
        "corner": {
            "controller": "corner",
            "support_status": v12sup.HANDOFF_SUPPORTED,
        },
    }
    wrapped_i = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=[],
        current_state=strict_current_state,
        residual_status_rows=statuses_b,
        primary_residual=None,
        normal_selected_action=None,
        handoff_support=supported_corner,
        completion=completion_b,
    )
    assert wrapped_i["decision"] == "HANDOFF_RECOMMENDED"
    assert wrapped_i["recommended_controllers"] == ["corner"]

    # J: completion itself depends only on residual values/statuses and the
    # existing threshold table, never sample identity or candidate labels.
    completion_varnames = set(
        strict_instantaneous_completion_diagnostic.__code__.co_varnames
    )
    completion_constants = " ".join(
        str(value)
        for value in strict_instantaneous_completion_diagnostic.__code__.co_consts
    )
    assert "sample_id" not in completion_varnames
    assert "candidate" not in completion_varnames
    assert "sample_0014" not in completion_constants
    assert "yaw10_best_xyz_auto" not in completion_constants

    # Raw-miss temporary-selection tests 1-12.
    def raw_candidate(
        name: str,
        *,
        centroid: float,
        area: float,
        c2: float,
        margin: float = 19.0,
        rmse: float = 28.0,
        coarse_valid: bool = True,
        dq_norm: float = 0.10,
    ) -> dict[str, Any]:
        return {
            "name": name,
            "family": "bounded_yaw_translation_combination",
            "is_h0_reference": False,
            "coarse_motion_valid": coarse_valid,
            "requested_local_camera_translation_m": (0.0, 0.0, 0.0),
            "requested_optical_z_rotation_deg": -5.0,
            "delta_q_from_h0_norm_rad": dq_norm,
            "delta_q_from_h0_max_abs_rad": 0.08,
            "predicted": {
                "generated_goal_centroid_error_px": centroid,
                "absolute_relative_area_error": area,
                "absolute_c2_error_deg": c2,
                "ordered_corner_rmse_px": rmse,
                "visibility_margin_px": margin,
            },
        }

    def raw_miss_test_selection(
        reference: dict[str, Any],
        candidates: list[dict[str, Any]],
        previous: dict[str, dict[str, Any]] = prior_satisfied,
    ) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
        normal_selected_test, normal_summary_test, _ = (
            select_coarse_progress_candidate(candidates, reference, previous)
        )
        completion_test = strict_instantaneous_completion_diagnostic(
            normal_summary_test["residual_status"]
        )
        raw_selected_test, _, raw_diag_test, _, _ = (
            select_raw_miss_temporary_view(
                candidates=candidates,
                reference=reference,
                normal_selection=normal_summary_test,
                completion=completion_test,
            )
        )
        assert normal_selected_test is None or not raw_diag_test["activated"]
        return raw_selected_test, raw_diag_test, completion_test

    # 1: raw completion means no temporary selector activation.
    raw_complete_candidate = raw_candidate(
        "raw_complete_unused", centroid=7.0, area=0.07, c2=3.0
    )
    raw_1, raw_diag_1, raw_completion_1 = raw_miss_test_selection(
        completion_reference(8.0, 0.08, 4.0),
        [raw_complete_candidate],
    )
    assert raw_completion_1["strict_instantaneous_completion"] is True
    assert raw_diag_1["activated"] is False
    assert raw_1 is None

    # 2-4: each residual can generically become the sole temporary active one.
    centroid_ref = completion_reference(13.9, 0.099, 3.7)
    centroid_candidate = raw_candidate(
        "generic_centroid_raw_progress", centroid=8.0, area=0.09, c2=3.8
    )
    raw_2, raw_diag_2, _ = raw_miss_test_selection(
        centroid_ref, [centroid_candidate]
    )
    assert raw_2 is centroid_candidate
    assert raw_diag_2["temporary_active_residuals"] == ["centroid"]
    assert raw_diag_2["temporary_satisfied_residuals"] == ["area", "c2"]

    area_ref = completion_reference(8.0, 0.11, 4.0)
    area_candidate = raw_candidate(
        "generic_area_raw_progress", centroid=9.0, area=0.09, c2=4.0
    )
    raw_3, raw_diag_3, _ = raw_miss_test_selection(area_ref, [area_candidate])
    assert raw_3 is area_candidate
    assert raw_diag_3["temporary_active_residuals"] == ["area"]

    c2_ref = completion_reference(8.0, 0.08, 6.0)
    c2_candidate = raw_candidate(
        "generic_c2_raw_progress", centroid=9.0, area=0.09, c2=4.0
    )
    raw_4, raw_diag_4, _ = raw_miss_test_selection(c2_ref, [c2_candidate])
    assert raw_4 is c2_candidate
    assert raw_diag_4["temporary_active_residuals"] == ["c2"]

    # 5: multiple raw misses use existing normalized-severity priority and
    # active-residual Pareto ordering.
    two_miss_ref = completion_reference(13.9, 0.11, 4.0)
    centroid_priority = raw_candidate(
        "zzz_centroid_priority", centroid=8.0, area=0.105, c2=4.0
    )
    area_priority = raw_candidate(
        "aaa_area_priority", centroid=10.0, area=0.08, c2=4.0
    )
    raw_5, raw_diag_5, _ = raw_miss_test_selection(
        two_miss_ref,
        [centroid_priority, area_priority],
    )
    assert raw_diag_5["temporary_active_residuals"] == ["centroid", "area"]
    assert raw_diag_5["primary_temporary_active_residual"] == "centroid"
    assert raw_5 is centroid_priority

    # 6: any real hysteretic active residual gives the unchanged normal selector
    # precedence and disables the temporary view.
    normal_active_candidate = raw_candidate(
        "normal_active_candidate", centroid=8.0, area=0.09, c2=3.7
    )
    normal_active_selected, normal_active_summary, _ = (
        select_coarse_progress_candidate(
            [normal_active_candidate],
            centroid_ref,
            {
                "centroid": {"status": "active"},
                "area": {"status": "satisfied"},
                "c2": {"status": "satisfied"},
            },
        )
    )
    normal_active_completion = strict_instantaneous_completion_diagnostic(
        normal_active_summary["residual_status"]
    )
    raw_6, _, raw_diag_6, _, _ = select_raw_miss_temporary_view(
        candidates=[normal_active_candidate],
        reference=centroid_ref,
        normal_selection=normal_active_summary,
        completion=normal_active_completion,
    )
    assert normal_active_selected is normal_active_candidate
    assert raw_6 is None
    assert raw_diag_6["activated"] is False
    assert raw_diag_6["normal_hysteretic_active_residuals"] == ["centroid"]

    # 7: raw-passing area/C2 remain protected by their existing hold bands.
    hold_breaker = raw_candidate(
        "raw_progress_but_area_hold_break", centroid=8.0, area=0.21, c2=3.7
    )
    raw_7, raw_diag_7, _ = raw_miss_test_selection(
        centroid_ref, [hold_breaker]
    )
    assert raw_diag_7["activated"] is True
    assert raw_7 is None
    assert raw_diag_7["viable_candidate_names"] == []

    # 8: visibility, RMSE and coarse-motion gates remain authoritative.
    unsafe_candidates = [
        raw_candidate(
            "visibility_failure", centroid=8.0, area=0.09, c2=3.7, margin=10.0
        ),
        raw_candidate(
            "rmse_failure", centroid=8.0, area=0.09, c2=3.7, rmse=40.0
        ),
        raw_candidate(
            "coarse_failure",
            centroid=8.0,
            area=0.09,
            c2=3.7,
            coarse_valid=False,
        ),
    ]
    raw_8, raw_diag_8, _ = raw_miss_test_selection(
        centroid_ref, unsafe_candidates
    )
    assert raw_diag_8["activated"] is True
    assert raw_8 is None
    assert raw_diag_8["viable_candidate_names"] == []

    # 9: repeated raw-miss actions remain visible to the unchanged cycle detector.
    raw_cycle = v12sup.detect_sustained_cycle(
        strict_cycle_history,
        strict_current_state,
    )
    assert raw_cycle["cycle_detected"] is True
    assert raw_cycle["cycle_family"] == "translation_x"

    # 10: the existing supervisor still gives supported handoff precedence.
    wrapped_raw_handoff = evaluate_supervisory_transition_with_strict_completion(
        sample_id="synthetic",
        action_history=strict_cycle_history,
        current_state=strict_current_state,
        residual_status_rows=statuses_b,
        primary_residual=None,
        normal_selected_action="translate_x_plus10mm",
        handoff_support=supported_corner,
        completion=completion_b,
    )
    assert wrapped_raw_handoff["decision"] == "HANDOFF_RECOMMENDED"

    # 11: activation with no viable candidate returns None; no escape is created.
    assert raw_diag_7["activated"] is True
    assert raw_7 is None
    assert raw_diag_7["selected_candidate_name"] is None

    # 12: no identity or named-candidate input exists in raw-miss logic.
    raw_miss_varnames = set(select_raw_miss_temporary_view.__code__.co_varnames)
    raw_miss_constants = " ".join(
        str(value) for value in select_raw_miss_temporary_view.__code__.co_consts
    )
    assert "sample_id" not in raw_miss_varnames
    assert "sample_0014" not in raw_miss_constants
    assert "yaw10_best_xyz_auto" not in raw_miss_constants

    print("self-test: PASS")


def main() -> int:
    args = parse_args()

    if args.self_test:
        self_test()
        return 0
    if args.sample_id is None:
        raise ValueError("--sample-id is required unless --self-test is used")
    if args.offline_state_dir is not None:
        run_offline_state_policy_replay(
            args.offline_state_dir, args.offline_prev_state_dir
        )
        return 0

    summary = run_live(args)
    print("\n=== v12 Strict Instantaneous Completion Experiment ===")
    print("sample:", summary["sample_id"])
    print("completed:", summary.get("completed"))
    print("historical one-shot initializer executed:", False)
    print("IBVS executed:", summary.get("ibvs_executed", False))
    print("coarse moves:", summary.get("coarse_move_count", 0))
    print("stop:", summary.get("stop_reason"))
    print("final state:", summary.get("final_state_label"))
    print("restored:", summary.get("restoration", {}).get("succeeded"))
    print("output:", args.run_output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
