#!/usr/bin/env python3
"""Pure policy hooks for the Dataset-B v13 candidate supervisor.

This module has no Isaac imports and never executes motion.  It centralizes
strict raw completion and removes decision authority from prediction-
consistency, generic stagnation, and the generic v12 recovery classes.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping


INACTIVE_EXPERIMENTAL_MODES = {
    "prediction_consistency_override": {
        "active": False,
        "decision_authority": False,
        "role": "telemetry_only",
    },
    "generic_stagnation_recovery": {
        "active": False,
        "decision_authority": False,
        "role": "telemetry_only",
    },
    "orientation_coupled_recovery": {
        "active": False,
        "decision_authority": False,
    },
    "centroid_scale_coupled_recovery": {
        "active": False,
        "decision_authority": False,
    },
    "c2_yaw_locality_exception": {
        "active": False,
        "decision_authority": False,
    },
    "primary_direct_locality_exception": {
        "active": False,
        "decision_authority": False,
    },
    "experimental_controller_execution": {
        "active": False,
        "decision_authority": False,
    },
}


def strict_raw_completion_diagnostic(
    residual_status_rows: Mapping[str, Mapping[str, Any]],
    *,
    supervisor_module: Any,
) -> dict[str, Any]:
    """Use the shared supervisor as the single raw-completion authority."""
    names = ("centroid", "area", "c2")
    value_keys = {
        "centroid": "centroid_error_px",
        "area": "absolute_relative_area_error",
        "c2": "absolute_c2_error_deg",
    }
    rows = {name: dict(residual_status_rows.get(name) or {}) for name in names}
    raw_values = {
        value_keys[name]: float(rows[name]["value"])
        for name in names
    }
    thresholds = {
        value_keys[name]: float(rows[name]["satisfied_threshold"])
        for name in names
    }
    raw_passes = {
        name: raw_values[value_keys[name]] <= thresholds[value_keys[name]]
        for name in names
    }
    hysteretic_all_satisfied = bool(
        rows and all(rows[name].get("status") == "satisfied" for name in names)
    )
    all_pass = bool(supervisor_module.geometry_converged(rows))
    suppressed = bool(hysteretic_all_satisfied and not all_pass)
    return {
        "enabled": True,
        "authoritative_definition": "shared_v12_supervisor.geometry_converged",
        "centroid_pass": raw_passes["centroid"],
        "area_pass": raw_passes["area"],
        "c2_pass": raw_passes["c2"],
        "all_pass": all_pass,
        "raw_values": raw_values,
        "thresholds": thresholds,
        "raw_passes": raw_passes,
        "strict_raw_complete": all_pass,
        # Compatibility keys consumed by the validated strict-v12 engine.
        "strict_instantaneous_completion": all_pass,
        "raw_thresholds": thresholds,
        "hysteretic_all_satisfied": hysteretic_all_satisfied,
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
        "new_thresholds": False,
    }


def prediction_consistency_diagnostic_only(
    original_chooser: Callable[..., tuple[dict[str, Any] | None, dict[str, Any]]],
    **kwargs: Any,
) -> tuple[None, dict[str, Any]]:
    """Compute the historical override counterfactual without applying it."""
    diagnostic_candidate, original = original_chooser(**kwargs)
    normal = kwargs.get("normal_selected")
    diagnostic = dict(original)
    would_have_overridden = diagnostic_candidate is not None
    diagnostic.update(
        {
            "enabled": True,
            "enabled_for_diagnostics": True,
            "decision_authority": False,
            "would_have_overridden": would_have_overridden,
            "normal_candidate": normal.get("name") if normal else None,
            "diagnostic_candidate": (
                diagnostic_candidate.get("name")
                if diagnostic_candidate is not None
                else None
            ),
            "diagnostic_override_would_have_activated": bool(
                original.get("override_activated", False)
            ),
            "override_activated": False,
            "selection_changed": False,
        }
    )
    return None, diagnostic


def evaluate_supervisory_transition(
    *,
    sample_id: str,
    action_history: list[dict[str, Any]],
    current_state: dict[str, Any],
    residual_status_rows: dict[str, dict[str, Any]],
    primary_residual: str | None,
    normal_selected_action: Any,
    handoff_support: dict[str, dict[str, Any]],
    completion: dict[str, Any],
    supervisor_module: Any,
) -> dict[str, Any]:
    """Evaluate only strict completion, exact cycle, terminal, and handoff.

    Stagnation remains present in the returned evidence but cannot recommend a
    handoff, activate recovery, or change the proposed selector action.
    """
    cycle = supervisor_module.detect_sustained_cycle(action_history, current_state)
    stagnation = supervisor_module.detect_residual_stagnation(
        action_history,
        current_state,
        residual_status_rows,
        primary_residual,
    )
    stagnation = {
        **stagnation,
        "detected": bool(stagnation.get("stagnation_detected", False)),
        "evidence_window": {
            "actions": stagnation.get("window_actions"),
            "observations": stagnation.get("window_observations"),
            "start_state": stagnation.get("window_start_state"),
            "end_state": stagnation.get("window_end_state"),
        },
        "decision_authority": False,
        "recovery_authority": False,
        "handoff_authority": False,
    }
    strict_complete = bool(completion["strict_instantaneous_completion"])
    cycle_detected = bool(cycle.get("cycle_detected", False))
    terminal = bool(
        not strict_complete
        and supervisor_module.normalize_action_label(normal_selected_action) is None
    )
    supervisory_event = bool(cycle_detected or terminal)
    supported = (
        sorted(
            controller
            for controller, row in handoff_support.items()
            if row.get("support_status") == supervisor_module.HANDOFF_SUPPORTED
        )
        if supervisory_event and not strict_complete
        else []
    )
    continues = supervisor_module.cycle_pattern_continues(
        cycle, normal_selected_action
    )

    if strict_complete:
        decision = "STRICT_INSTANTANEOUS_GEOMETRY_CONVERGED"
    elif supported:
        decision = "HANDOFF_RECOMMENDED"
    elif cycle_detected and not continues:
        decision = "PRESERVE_BASE_SELECTOR_CYCLE_FAMILY_ESCAPE"
    elif cycle_detected:
        decision = "EXACT_CYCLE_FAMILY_EXCLUSION_ELIGIBLE"
    elif terminal:
        decision = "TERMINAL_NO_SUPPORTED_HANDOFF"
    else:
        decision = "PRESERVE_BASE_SELECTOR_NO_SUPERVISORY_EVENT"

    return {
        "sample_id": sample_id,
        "decision": decision,
        "geometry_converged": strict_complete,
        "strict_instantaneous_geometry_converged": strict_complete,
        "strict_raw_completion": dict(completion),
        "cycle": cycle,
        "stagnation": stagnation,
        "terminal_condition": terminal,
        "supervisory_event": supervisory_event,
        "supervisor_evidence_signals": [
            name
            for name, present in (
                ("exact_cycle", cycle_detected),
                ("terminal_condition", terminal),
            )
            if present
        ],
        "handoff_support": {key: dict(value) for key, value in handoff_support.items()},
        "recommended_controllers": supported,
        "normal_selected_action": supervisor_module.normalize_action_label(
            normal_selected_action
        ),
        "normal_selection_continues_cycle": continues,
        "recovery_activated": False,
        "recovery_type": None,
        "recovery_classification": {
            "generic_recovery_classes_enabled": False,
            "orientation_coupled_recovery_enabled": False,
            "centroid_scale_coupled_recovery_enabled": False,
            "stagnation_recovery_authority": False,
        },
        "exact_cycle_family_exclusion_evaluated_separately": cycle_detected,
        "one_recovery_action_max_before_fresh_reobservation": True,
        "universal_readiness_score_used": False,
        "fitted_basin_boundary_used": False,
        "sample_id_used_for_recovery_classification": False,
    }


def enrich_raw_miss_diagnostic(diagnostic: dict[str, Any]) -> dict[str, Any]:
    """Add the v13 report schema without changing selector semantics."""
    enriched = dict(diagnostic)
    enriched.update(
        {
            "persistent_active_residuals": list(
                diagnostic.get("normal_hysteretic_active_residuals") or []
            ),
            "primary_residual": diagnostic.get(
                "primary_temporary_active_residual"
            ),
            "viable_candidates": list(
                diagnostic.get("viable_candidate_names") or []
            ),
            "selected_candidate": diagnostic.get("selected_candidate_name"),
            "selected_family": diagnostic.get("selected_candidate_family"),
            "hysteresis_mutated": False,
            "new_thresholds": False,
        }
    )
    return enriched


def self_test(supervisor_module: Any) -> None:
    rows = {
        "centroid": {"status": "satisfied", "value": 9.0, "satisfied_threshold": 10.0},
        "area": {"status": "satisfied", "value": 0.09, "satisfied_threshold": 0.10},
        "c2": {"status": "satisfied", "value": 4.0, "satisfied_threshold": 5.0},
    }
    complete = strict_raw_completion_diagnostic(
        rows, supervisor_module=supervisor_module
    )
    assert complete["all_pass"] is True
    rows["centroid"]["value"] = 12.0
    incomplete = strict_raw_completion_diagnostic(
        rows, supervisor_module=supervisor_module
    )
    assert incomplete["all_pass"] is False
    assert incomplete["hysteretic_completion_suppressed"] is True
    assert incomplete["raw_values"] == {
        "centroid_error_px": 12.0,
        "absolute_relative_area_error": 0.09,
        "absolute_c2_error_deg": 4.0,
    }

    normal_candidate = {"name": "normal"}
    diagnostic_candidate = {"name": "diagnostic"}

    def fake_chooser(**_kwargs: Any):
        return diagnostic_candidate, {"override_activated": True}

    authoritative, diagnostic = prediction_consistency_diagnostic_only(
        fake_chooser, normal_selected=normal_candidate
    )
    assert authoritative is None
    assert diagnostic["would_have_overridden"] is True
    assert diagnostic["decision_authority"] is False
    assert diagnostic["normal_candidate"] == "normal"
    assert diagnostic["diagnostic_candidate"] == "diagnostic"

    no_event = evaluate_supervisory_transition(
        sample_id="synthetic",
        action_history=[],
        current_state={},
        residual_status_rows=rows,
        primary_residual="centroid",
        normal_selected_action="normal",
        handoff_support={
            "corner": {
                "support_status": supervisor_module.HANDOFF_SUPPORTED,
            }
        },
        completion=incomplete,
        supervisor_module=supervisor_module,
    )
    assert no_event["recommended_controllers"] == []
    assert no_event["recovery_activated"] is False
    assert no_event["stagnation"]["decision_authority"] is False

    terminal = evaluate_supervisory_transition(
        sample_id="synthetic",
        action_history=[],
        current_state={},
        residual_status_rows=rows,
        primary_residual="centroid",
        normal_selected_action=None,
        handoff_support={
            "corner": {
                "support_status": supervisor_module.HANDOFF_SUPPORTED,
            }
        },
        completion=incomplete,
        supervisor_module=supervisor_module,
    )
    assert terminal["decision"] == "HANDOFF_RECOMMENDED"
    assert terminal["recommended_controllers"] == ["corner"]
    assert all(
        mode.get("decision_authority") is False
        for mode in INACTIVE_EXPERIMENTAL_MODES.values()
    )
