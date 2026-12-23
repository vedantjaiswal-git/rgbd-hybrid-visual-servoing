#!/usr/bin/env python3
"""Pure v12 prediction-consistency selection helper.

This module never imports Isaac and never executes motion.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping, Sequence

PREDICTION_MISS_REQUIREMENT = 2
PRIMARY_ACTUAL_KEYS = {
    "centroid": "generated_goal_centroid_error_px",
    "area": "absolute_relative_area_error",
    "c2": "absolute_c2_goal_relative_orientation_error_deg",
}
PRIMARY_PREDICTED_KEYS = {
    "centroid": "generated_goal_centroid_error_px",
    "area": "absolute_relative_area_error",
    "c2": "absolute_c2_error_deg",
}


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def action_axis_family(candidate_or_label: Any) -> str | None:
    if candidate_or_label is None:
        return None
    if isinstance(candidate_or_label, Mapping):
        family = str(
            candidate_or_label.get("v11_candidate_family")
            or candidate_or_label.get("family")
            or ""
        )
        label = str(candidate_or_label.get("name") or "")
        text = f"{family} {label}".lower()
    else:
        text = str(candidate_or_label).lower()

    if "mixed" in text:
        return "mixed"
    if any(token in text for token in ("translation_x", "translate_x_", "adaptive_x_", "lateral_x")):
        return "x"
    if any(token in text for token in ("translation_y", "translate_y_", "adaptive_y_", "lateral_y")):
        return "y"
    if any(token in text for token in ("translation_z", "translate_z_", "adaptive_z_", "depth")):
        return "z"
    if "yaw" in text or "optical_z" in text:
        return "yaw"
    if re.search(r"(?:^|_)x_(?:plus|minus)", text):
        return "x"
    if re.search(r"(?:^|_)y_(?:plus|minus)", text):
        return "y"
    if re.search(r"(?:^|_)z_(?:plus|minus)", text):
        return "z"
    return "other"


def family_direct_for_primary(family: str | None, primary: str | None) -> bool:
    if primary == "centroid":
        return family in {"x", "y"}
    if primary == "area":
        return family == "z"
    if primary == "c2":
        return family == "yaw"
    return False


def candidate_direct_for_primary(candidate: Mapping[str, Any] | None, primary: str | None) -> bool:
    return bool(candidate is not None and family_direct_for_primary(action_axis_family(candidate), primary))


def primary_actual_value(measured: Mapping[str, Any], primary: str | None) -> float | None:
    key = PRIMARY_ACTUAL_KEYS.get(str(primary))
    return finite(measured.get(key)) if key else None


def primary_predicted_value(candidate: Mapping[str, Any], primary: str | None) -> float | None:
    key = PRIMARY_PREDICTED_KEYS.get(str(primary))
    predicted = candidate.get("predicted") or {}
    return finite(predicted.get(key)) if key else None


def make_pending_transition(*, from_state_label: str, candidate: Mapping[str, Any], primary_residual: str | None,
                            residual_status: Mapping[str, Mapping[str, Any]], measured: Mapping[str, Any],
                            is_prediction_consistency_override: bool) -> dict[str, Any] | None:
    primary = str(primary_residual) if primary_residual else None
    status = residual_status.get(primary or "") or {}
    threshold = finite(status.get("meaningful_improvement"))
    current = primary_actual_value(measured, primary)
    predicted = primary_predicted_value(candidate, primary)
    family = action_axis_family(candidate)
    if primary not in PRIMARY_ACTUAL_KEYS or threshold is None or current is None or predicted is None or family is None:
        return None
    return {
        "from_state": str(from_state_label),
        "candidate_name": str(candidate.get("name")),
        "action_axis_family": family,
        "primary_residual": primary,
        "meaningful_improvement_threshold": threshold,
        "current_primary_value": current,
        "predicted_primary_value": predicted,
        "predicted_improvement": current - predicted,
        "prediction_consistency_override": bool(is_prediction_consistency_override),
    }


def finalize_pending_transition(pending: Mapping[str, Any], *, to_state_label: str,
                                measured_successor: Mapping[str, Any]) -> dict[str, Any]:
    primary = str(pending["primary_residual"])
    actual = primary_actual_value(measured_successor, primary)
    if actual is None:
        return {**dict(pending), "to_state": str(to_state_label), "actual_successor_primary_value": None,
                "actual_improvement": None, "predicted_meaningful": False, "actual_meaningful": False,
                "prediction_miss": False, "valid": False, "reason": "missing_actual_successor_primary_value"}
    current = float(pending["current_primary_value"])
    predicted_improvement = float(pending["predicted_improvement"])
    threshold = float(pending["meaningful_improvement_threshold"])
    actual_improvement = current - actual
    predicted_meaningful = predicted_improvement >= threshold
    actual_meaningful = actual_improvement >= threshold
    miss = bool(predicted_meaningful and not actual_meaningful)
    ratio = actual_improvement / predicted_improvement if abs(predicted_improvement) > 1e-12 else None
    return {**dict(pending), "to_state": str(to_state_label), "actual_successor_primary_value": actual,
            "actual_improvement": actual_improvement, "delivery_ratio_actual_over_predicted": ratio,
            "predicted_meaningful": predicted_meaningful, "actual_meaningful": actual_meaningful,
            "prediction_miss": miss, "valid": True, "reason": "prediction_delivery_evaluated"}


def consecutive_prior_misses(history: Sequence[Mapping[str, Any]], *, family: str | None,
                              primary_residual: str | None) -> int:
    if family is None or primary_residual is None:
        return 0
    count = 0
    for row in reversed(history):
        if not bool(row.get("valid", True)):
            break
        if row.get("action_axis_family") != family or row.get("primary_residual") != primary_residual:
            break
        if row.get("prediction_miss") is not True:
            break
        count += 1
    return count


def choose_direct_selected_override(*, candidates: Sequence[dict[str, Any]], normal_selected: dict[str, Any] | None,
                                    selection: Mapping[str, Any], reference: Mapping[str, Any],
                                    previous_residual_status: Mapping[str, Mapping[str, Any]] | None,
                                    prediction_delivery_history: Sequence[Mapping[str, Any]],
                                    rerun_selector: Callable[..., tuple[dict[str, Any] | None, dict[str, Any], list[dict[str, Any]]]],
                                    miss_requirement: int = PREDICTION_MISS_REQUIREMENT) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    primary = selection.get("primary_active_residual")
    normal_family = action_axis_family(normal_selected)
    far_field = selection.get("far_field_policy_active") is True
    normal_direct = candidate_direct_for_primary(normal_selected, primary)
    diagnostic = {
        "enabled": True,
        "miss_requirement": int(miss_requirement),
        "primary_residual": primary,
        "far_field_policy_active": far_field,
        "normal_selected_candidate": normal_selected.get("name") if normal_selected else None,
        "normal_selected_family": normal_family,
        "normal_selected_is_direct": normal_direct,
        "prior_consecutive_prediction_misses": 0,
        "blocked_family": None,
        "counterfactual_selected_candidate": None,
        "counterfactual_selected_family": None,
        "counterfactual_selected_is_direct": False,
        "override_activated": False,
        "reason": None,
        "new_residual_threshold_added": False,
        "weighted_score_added": False,
        "sample_id_used": False,
    }
    if normal_selected is None:
        diagnostic["reason"] = "no_normal_v11_candidate"
        return None, diagnostic
    if not far_field:
        diagnostic["reason"] = "near_goal_v10_v11_contraction_preserved"
        return None, diagnostic
    if primary not in PRIMARY_ACTUAL_KEYS:
        diagnostic["reason"] = "unsupported_or_missing_primary_residual"
        return None, diagnostic
    if normal_direct:
        diagnostic["reason"] = "normal_v11_winner_already_direct"
        return None, diagnostic

    misses = consecutive_prior_misses(prediction_delivery_history, family=normal_family, primary_residual=str(primary))
    diagnostic["prior_consecutive_prediction_misses"] = misses
    if misses < int(miss_requirement):
        diagnostic["reason"] = "insufficient_prior_prediction_misses"
        return None, diagnostic

    filtered = [c for c in candidates if c.get("is_h0_reference") or action_axis_family(c) != normal_family]
    diagnostic["blocked_family"] = normal_family
    fallback, fallback_selection, _ = rerun_selector(filtered, reference, previous_residual_status)
    diagnostic["counterfactual_selection"] = fallback_selection
    diagnostic["counterfactual_selected_candidate"] = fallback.get("name") if fallback else None
    diagnostic["counterfactual_selected_family"] = action_axis_family(fallback)
    diagnostic["counterfactual_selected_is_direct"] = candidate_direct_for_primary(fallback, str(primary))
    if fallback is None:
        diagnostic["reason"] = "no_counterfactual_candidate_after_family_removal"
        return None, diagnostic
    if not candidate_direct_for_primary(fallback, str(primary)):
        diagnostic["reason"] = "counterfactual_winner_not_direct_for_primary_residual"
        return None, diagnostic
    diagnostic["override_activated"] = True
    diagnostic["reason"] = "repeated_indirect_family_prediction_misses_and_unchanged_selector_chooses_direct_family_after_family_removal"
    return fallback, diagnostic


def self_test() -> None:
    assert action_axis_family("S31_translate_x_minus10mm") == "x"
    assert action_axis_family("S31_translate_z_plus2.5mm_fine") == "z"
    assert action_axis_family({"family": "mixed_xy", "name": "mixed"}) == "mixed"
    assert family_direct_for_primary("z", "area")
    assert not family_direct_for_primary("x", "area")
    assert family_direct_for_primary("x", "centroid")
    assert family_direct_for_primary("yaw", "c2")
    history = [
        {"valid": True, "action_axis_family": "x", "primary_residual": "area", "prediction_miss": True},
        {"valid": True, "action_axis_family": "x", "primary_residual": "area", "prediction_miss": True},
    ]
    assert consecutive_prior_misses(history, family="x", primary_residual="area") == 2
    print("v12 prediction-consistency selector self-test: PASS")


if __name__ == "__main__":
    self_test()
