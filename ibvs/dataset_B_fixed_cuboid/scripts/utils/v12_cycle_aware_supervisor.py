#!/usr/bin/env python3
"""Pure offline/live supervisory logic for the first minimal v12 prototype.

This module deliberately has no Isaac imports.  It detects exact sustained
finite-action cycles and complementary residual stagnation, preserves evidence
provenance for controller handoff recommendations, and decides whether a
residual-aware recovery path may be considered.  It does not generate robot
commands or define a basin boundary.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


V12_CYCLE_PERIODS = (2, 3, 4)
V12_CYCLE_REQUIRED_REPETITIONS = 4
V12_CYCLE_MIN_DISTINCT_ACTIONS = 2

# Evidence-derived prototype duration from the frozen 12-case panel and the
# corrected live sample0016 history.  This is not a universal threshold.
STAGNATION_WINDOW_ACTIONS = 16
# Existing v11 candidate visibility gate, reused as a trajectory-validity gate.
STAGNATION_MIN_VISIBILITY_MARGIN_PX = 10.0

HANDOFF_SUPPORTED = "actual_validated_or_strongly_supported"
HANDOFF_BOUNDARY = "mixed_boundary"
HANDOFF_UNSUPPORTED = "unsupported"
HANDOFF_INSUFFICIENT = "insufficient_data"

ACTION_PREFIX_RE = re.compile(r"^S\d+_")
TRANSLATION_RE = re.compile(
    r"(?:^|_)(?P<axis>[xyz])_(?P<sign>plus|minus)"
    r"(?P<magnitude>[0-9.]+)mm(?:_|$)"
)
YAW_RE = re.compile(
    r"yaw(?:_reducing|_sign_probe)?_(?P<sign>plus|minus)"
    r"(?P<magnitude>[0-9.]+)(?:deg)?(?:_|$)"
)

STATE_METRIC_KEYS = {
    "centroid": "centroid_error_px",
    "scale": "absolute_relative_area_error",
    "c2": "absolute_c2_error_deg",
    "corner_rmse": "corner_rmse_px",
    "visibility": "visibility_margin_px",
    "corner_native": "corner_native_error",
    "moment_native": "moment_native_error",
}

def finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def action_signature(label: Any) -> str | None:
    """Return the state-independent finite-action signature for a label."""
    if label is None:
        return None
    text = str(label)
    if text == "":
        return None
    return ACTION_PREFIX_RE.sub("", text)


def normalize_action_label(label: Any) -> str | None:
    return action_signature(label)


def legacy_json_cell_compatible(value: Any) -> Any:
    """Convert array-like values before calling legacy scalar/JSON parsers."""
    if value is None or isinstance(value, (str, list, dict)):
        return value
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value


def action_metadata(
    label: Any, candidate_family: Any = None
) -> dict[str, Any]:
    normalized = normalize_action_label(label)
    result = {
        "selected_action_label": normalized,
        "action_signature": normalized,
        "action_family": str(candidate_family) if candidate_family else None,
        "axis": None,
        "signed_magnitude": None,
        "magnitude_unit": None,
    }
    if normalized is None:
        return result

    translation = TRANSLATION_RE.search(normalized)
    if translation:
        sign = 1.0 if translation.group("sign") == "plus" else -1.0
        result.update(
            {
                "axis": translation.group("axis"),
                "signed_magnitude": sign
                * float(translation.group("magnitude")),
                "magnitude_unit": "mm",
            }
        )
        if result["action_family"] is None:
            result["action_family"] = (
                "adaptive_translation"
                if normalized.startswith("adaptive_")
                else "translation"
            )
        return result

    yaw = YAW_RE.search(normalized)
    if yaw or "yaw" in normalized:
        sign = -1.0 if "minus" in normalized else 1.0
        magnitude = float(yaw.group("magnitude")) if yaw else None
        result.update(
            {
                "axis": "yaw",
                "signed_magnitude": sign * magnitude if magnitude else None,
                "magnitude_unit": "deg",
                "action_family": result["action_family"] or "yaw",
            }
        )
        return result

    result["axis"] = "mixed" if "mixed" in normalized else "other"
    result["action_family"] = result["action_family"] or result["axis"]
    return result


def metric_snapshot(metrics: Mapping[str, Any]) -> dict[str, float | None]:
    aliases = {
        "centroid_error_px": (
            "centroid_error_px",
            "generated_goal_centroid_error_px",
        ),
        "absolute_relative_area_error": (
            "absolute_relative_area_error",
            "moment_abs_area_error_fraction",
        ),
        "absolute_c2_error_deg": (
            "absolute_c2_error_deg",
            "absolute_c2_goal_relative_orientation_error_deg",
        ),
        "corner_rmse_px": ("corner_rmse_px", "ordered_corner_rmse_px"),
        "visibility_margin_px": ("visibility_margin_px",),
        "corner_native_error": (
            "corner_native_error",
            "ordered_corner_rmse_norm",
        ),
        "moment_native_error": (
            "moment_native_error",
            "moment_native_weighted_error_norm",
        ),
        "depth_min_m": ("depth_min_m",),
        "corner_rank": ("corner_rank", "interaction_matrix_rank"),
        "corner_condition": (
            "corner_condition",
            "interaction_matrix_condition",
        ),
        "moment_rank": ("moment_rank", "moment_interaction_rank"),
        "moment_condition": (
            "moment_condition",
            "moment_interaction_condition",
        ),
    }
    result: dict[str, float | None] = {}
    for destination, keys in aliases.items():
        value = None
        for key in keys:
            value = finite(metrics.get(key))
            if value is not None:
                break
        result[destination] = value
    depth_statistics = metrics.get("depth_statistics")
    if result["depth_min_m"] is None and isinstance(depth_statistics, Mapping):
        result["depth_min_m"] = finite(depth_statistics.get("minimum_m"))
    return result


def make_history_record(
    *,
    state_index: int,
    selected_action_label: Any,
    candidate_family: Any,
    primary_residual: Any,
    metrics: Mapping[str, Any],
    residual_status: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "state_index": int(state_index),
        "state_label": f"S{int(state_index)}",
        **action_metadata(selected_action_label, candidate_family),
        "primary_residual": str(primary_residual) if primary_residual else None,
        "residual_status": {
            str(name): dict(status)
            for name, status in (residual_status or {}).items()
        },
        **metric_snapshot(metrics),
    }


def _range(values: Sequence[Any]) -> dict[str, float | None]:
    parsed = [value for item in values if (value := finite(item)) is not None]
    if not parsed:
        return {"minimum": None, "maximum": None, "range": None}
    return {
        "minimum": min(parsed),
        "maximum": max(parsed),
        "range": max(parsed) - min(parsed),
    }


def _metric_change(
    start: Mapping[str, Any], end: Mapping[str, Any], key: str
) -> dict[str, float | None]:
    first = finite(start.get(key))
    last = finite(end.get(key))
    if first is None or last is None:
        return {
            "start": first,
            "end": last,
            "end_minus_start": None,
            "improvement_start_minus_end": None,
        }
    return {
        "start": first,
        "end": last,
        "end_minus_start": last - first,
        "improvement_start_minus_end": first - last,
    }


def detect_sustained_cycle(
    action_history: Sequence[Mapping[str, Any]],
    current_metrics: Mapping[str, Any] | None = None,
    *,
    periods: Sequence[int] = V12_CYCLE_PERIODS,
    required_repetitions: int = V12_CYCLE_REQUIRED_REPETITIONS,
) -> dict[str, Any]:
    """Detect an exact period-2..4 cycle sustained through the latest action.

    Four complete repetitions are required by the conservative prototype.
    This is intentionally stricter than the three-repetition retrospective
    audit and cannot trigger on one reversal or two isolated opposite commands.
    """
    labels = []
    for row in action_history:
        signature = row.get("action_signature")
        if signature is None:
            signature = row.get("selected_action_label")
        labels.append(action_signature(signature))
    count = len(labels)
    found: tuple[int, int, list[str]] | None = None
    for start in range(count):
        for period in periods:
            minimum = required_repetitions * int(period)
            if start + minimum > count:
                continue
            pattern_raw = labels[start : start + period]
            if None in pattern_raw:
                continue
            pattern = [str(value) for value in pattern_raw]
            if len(set(pattern)) < V12_CYCLE_MIN_DISTINCT_ACTIONS:
                continue
            if any(
                labels[position] != pattern[(position - start) % period]
                for position in range(start, count)
            ):
                continue
            found = (start, int(period), pattern)
            break
        if found is not None:
            break

    base = {
        "cycle_detected": found is not None,
        "periods_tested": list(periods),
        "required_consecutive_repetitions": int(required_repetitions),
        "minimum_distinct_actions": V12_CYCLE_MIN_DISTINCT_ACTIONS,
        "isolated_reversal_can_trigger": False,
        "detection_rule": (
            "Exact action-label period 2-4, at least two distinct labels, four "
            "complete repetitions, and the pattern must continue through the "
            "latest selected action."
        ),
    }
    if found is None:
        return {
            **base,
            "cycle_axis": None,
            "cycle_family": None,
            "cycle_period": None,
            "cycle_pattern": [],
            "cycle_start_state": None,
            "reversal_count": 0,
        }

    start, period, pattern = found
    window = [dict(row) for row in action_history[start:]]
    terminal = metric_snapshot(current_metrics or window[-1])
    metric_rows = window + [terminal]
    axes = sorted({str(row.get("axis")) for row in window if row.get("axis")})
    families = sorted(
        {str(row.get("action_family")) for row in window if row.get("action_family")}
    )
    magnitudes = sorted(
        {
            abs(value)
            for row in window
            if (value := finite(row.get("signed_magnitude"))) is not None
        }
    )
    reversals = 0
    for previous, current in zip(window, window[1:]):
        prev_value = finite(previous.get("signed_magnitude"))
        curr_value = finite(current.get("signed_magnitude"))
        if (
            previous.get("axis") == current.get("axis")
            and prev_value is not None
            and curr_value is not None
            and prev_value * curr_value < 0.0
        ):
            reversals += 1

    start_metrics = metric_snapshot(window[0])
    changes = {
        name: _metric_change(start_metrics, terminal, key)
        for name, key in STATE_METRIC_KEYS.items()
    }
    ranges = {
        name: _range([row.get(key) for row in metric_rows])
        for name, key in STATE_METRIC_KEYS.items()
    }
    repeated_magnitude = magnitudes[0] if len(magnitudes) == 1 else None
    unit_values = sorted(
        {str(row.get("magnitude_unit")) for row in window if row.get("magnitude_unit")}
    )
    return {
        **base,
        "cycle_axis": axes[0] if len(axes) == 1 else "+".join(axes),
        "cycle_family": families[0] if len(families) == 1 else "+".join(families),
        "cycle_period": period,
        "cycle_pattern": pattern,
        "cycle_start_state": window[0]["state_label"],
        "cycle_start_state_index": int(window[0]["state_index"]),
        "cycle_latest_action_state": window[-1]["state_label"],
        "cycle_command_count": len(window),
        "reversal_count": reversals,
        "repeated_magnitude": repeated_magnitude,
        "observed_magnitudes": magnitudes,
        "magnitude_unit": unit_values[0] if len(unit_values) == 1 else unit_values,
        "residual_ranges": ranges,
        "residual_changes": changes,
        "net_centroid_change_px": changes["centroid"]["end_minus_start"],
        "net_scale_change": changes["scale"]["end_minus_start"],
        "net_c2_change_deg": changes["c2"]["end_minus_start"],
        "net_corner_native_change": changes["corner_native"]["end_minus_start"],
        "net_moment_native_change": changes["moment_native"]["end_minus_start"],
    }


def detect_residual_stagnation(
    action_history: Sequence[Mapping[str, Any]],
    current_metrics: Mapping[str, Any],
    residual_status: Mapping[str, Mapping[str, Any]],
    primary_residual: str | None,
    *,
    window_actions: int = STAGNATION_WINDOW_ACTIONS,
) -> dict[str, Any]:
    """Evaluate active-residual progress over executed actions.

    ``window_actions`` executed actions span ``window_actions + 1`` state
    observations.  Each history record is the observation at the start of its
    executed action; ``current_metrics`` is the final observation.  Thus the
    evidence-derived 16-action prototype window S29->...->S45 contains the 16
    records S29..S44 plus the current S45 observation.
    """
    required = int(window_actions)
    base = {
        "stagnation_detected": False,
        "window_actions": required,
        "window_observations": required + 1,
        "window_duration_provenance": (
            "evidence-derived prototype duration; not a universal threshold"
        ),
        "indexing_semantics": (
            "N executed actions use N action-start observations plus the current "
            "final observation (N+1 states)."
        ),
        "primary_residual": primary_residual,
        "stagnating_residuals": [],
        "residuals": {},
    }
    if required <= 0:
        return {**base, "reason": "invalid_nonpositive_window"}
    if len(action_history) < required:
        return {
            **base,
            "reason": "insufficient_executed_actions",
            "available_actions": len(action_history),
        }

    actions = [dict(row) for row in action_history[-required:]]
    observations = [metric_snapshot(row) for row in actions]
    observations.append(metric_snapshot(current_metrics))
    indices = [int(row["state_index"]) for row in actions]
    contiguous = all(b == a + 1 for a, b in zip(indices, indices[1:]))
    action_labels_valid = all(
        action_signature(
            row.get("action_signature") or row.get("selected_action_label")
        )
        is not None
        for row in actions
    )

    visibility = [finite(row.get("visibility_margin_px")) for row in observations]
    visibility_valid = all(
        value is not None and value >= STAGNATION_MIN_VISIBILITY_MARGIN_PX
        for value in visibility
    )
    task_metrics_complete = all(
        finite(row.get(key)) is not None
        for row in observations
        for key in (
            "centroid_error_px",
            "absolute_relative_area_error",
            "absolute_c2_error_deg",
        )
    )

    depth = [finite(row.get("depth_min_m")) for row in observations]
    depth_applicable = any(value is not None for value in depth)
    depth_valid = not depth_applicable or all(
        value is not None and value > 0.0 for value in depth
    )

    rank_condition_details: dict[str, Any] = {}
    rank_condition_valid = True
    for key, expected in (
        ("corner_rank", 6.0),
        ("corner_condition", None),
        ("moment_rank", 4.0),
        ("moment_condition", None),
    ):
        values = [finite(row.get(key)) for row in observations]
        applicable = any(value is not None for value in values)
        valid = not applicable or all(
            value is not None and (expected is None or value == expected)
            for value in values
        )
        rank_condition_valid = rank_condition_valid and valid
        rank_condition_details[key] = {
            "applicable": applicable,
            "valid_throughout": valid,
        }

    trajectory_valid = bool(
        contiguous
        and action_labels_valid
        and visibility_valid
        and task_metrics_complete
        and depth_valid
        and rank_condition_valid
    )
    residual_results: dict[str, dict[str, Any]] = {}
    stagnating: list[str] = []
    metric_keys = {
        "centroid": "centroid_error_px",
        "area": "absolute_relative_area_error",
        "c2": "absolute_c2_error_deg",
    }
    for name, metric_key in metric_keys.items():
        current_row = residual_status.get(name) or {}
        history_statuses = [
            ((row.get("residual_status") or {}).get(name) or {}).get("status")
            for row in actions
        ]
        statuses = history_statuses + [current_row.get("status")]
        values = [finite(row.get(metric_key)) for row in observations]
        complete = all(value is not None for value in values)
        parsed = [float(value) for value in values if value is not None]
        start_value = parsed[0] if complete else None
        best_value = min(parsed) if complete else None
        end_value = parsed[-1] if complete else None
        best_progress = (
            start_value - best_value
            if start_value is not None and best_value is not None
            else None
        )
        net_progress = (
            start_value - end_value
            if start_value is not None and end_value is not None
            else None
        )
        threshold = finite(current_row.get("meaningful_improvement"))
        active_throughout = bool(
            statuses and all(item == "active" for item in statuses)
        )
        meaningful = bool(
            best_progress is not None
            and threshold is not None
            and best_progress >= threshold
        )

        protected = True
        protection: dict[str, Any] = {}
        start_status_map = actions[0].get("residual_status") or {}
        for other, other_key in metric_keys.items():
            if other == name:
                continue
            other_start = (start_status_map.get(other) or {}).get("status")
            other_current = residual_status.get(other) or {}
            hold = finite(
                (start_status_map.get(other) or {}).get("hold_threshold")
            )
            if hold is None:
                hold = finite(other_current.get("hold_threshold"))
            other_values = [finite(row.get(other_key)) for row in observations]
            within_hold = bool(
                hold is not None
                and all(value is not None and value <= hold for value in other_values)
            )
            if other_start == "satisfied":
                protected = protected and within_hold
            protection[other] = {
                "satisfied_at_window_start": other_start == "satisfied",
                "hold_threshold": hold,
                "remained_inside_existing_hold_band": within_hold,
            }

        qualifies = bool(
            trajectory_valid
            and complete
            and active_throughout
            and primary_residual == name
            and threshold is not None
            and not meaningful
            and protected
        )
        if qualifies:
            stagnating.append(name)
        residual_results[name] = {
            "metric_key": metric_key,
            "start_value": start_value,
            "best_value": best_value,
            "end_value": end_value,
            "best_progress": best_progress,
            "net_progress": net_progress,
            "meaningful_improvement_threshold": threshold,
            "meaningful_progress": meaningful,
            "active_at_window_start": statuses[0] == "active" if statuses else False,
            "active_at_window_end": statuses[-1] == "active" if statuses else False,
            "active_throughout_window": active_throughout,
            "is_current_primary_residual": primary_residual == name,
            "satisfied_residuals_protected": protected,
            "satisfied_residual_protection": protection,
            "stagnation_qualified": qualifies,
        }

    reasons = []
    if not contiguous:
        reasons.append("noncontiguous_action_state_indices")
    if not action_labels_valid:
        reasons.append("invalid_or_missing_action_label")
    if not task_metrics_complete:
        reasons.append("invalid_or_missing_task_residual_history")
    if not visibility_valid:
        reasons.append("visibility_below_existing_10px_gate_or_missing")
    if not depth_valid:
        reasons.append("invalid_or_missing_depth_where_available")
    if not rank_condition_valid:
        reasons.append("invalid_or_missing_rank_conditioning_where_available")
    if trajectory_valid and not stagnating:
        reasons.append("no_active_primary_residual_failed_meaningful_progress")

    return {
        **base,
        "stagnation_detected": bool(stagnating),
        "reason": ";".join(reasons) if reasons else "qualified",
        "window_start_state": f"S{indices[0]}",
        "window_start_state_index": indices[0],
        "window_end_state": f"S{indices[-1] + 1}",
        "window_end_state_index": indices[-1] + 1,
        "available_actions": len(action_history),
        "trajectory_valid": trajectory_valid,
        "validity": {
            "action_state_indices_contiguous": contiguous,
            "action_labels_valid": action_labels_valid,
            "task_residual_history_complete": task_metrics_complete,
            "visibility_valid_existing_10px_gate": visibility_valid,
            "visibility_min_px": min(visibility) if visibility_valid else None,
            "depth_check_applicable": depth_applicable,
            "positive_depth_throughout": depth_valid,
            "rank_conditioning": rank_condition_details,
            "rank_conditioning_valid": rank_condition_valid,
        },
        "stagnating_residuals": stagnating,
        "residuals": residual_results,
        "controller_native_metrics_reported_but_not_triggered": {
            name: {
                "start": finite(observations[0].get(key)),
                "end": finite(observations[-1].get(key)),
            }
            for name, key in (
                ("corner_native", "corner_native_error"),
                ("moment_native", "moment_native_error"),
            )
        },
    }


def cycle_pattern_continues(
    cycle: Mapping[str, Any], selected_action_label: Any
) -> bool:
    if not cycle.get("cycle_detected"):
        return False
    pattern = list(cycle.get("cycle_pattern") or [])
    if not pattern:
        return False
    command_count = int(cycle.get("cycle_command_count", 0))
    expected = pattern[command_count % int(cycle["cycle_period"])]
    return normalize_action_label(selected_action_label) == expected


def geometry_converged(residual_status: Mapping[str, Mapping[str, Any]]) -> bool:
    """Return strict task convergence, distinguishing it from hold retention.

    A residual retained as ``satisfied`` only because it remains inside its
    wider hysteresis hold band is protected, but is not a new strict geometry
    convergence.  Older/synthetic callers without values retain the historical
    status-only interpretation.
    """
    if not residual_status:
        return False
    for row in residual_status.values():
        if row.get("status") != "satisfied":
            return False
        value = finite(row.get("value"))
        threshold = finite(row.get("satisfied_threshold"))
        if value is not None and threshold is not None and value > threshold:
            return False
    return True


def primary_cycle_progress(
    cycle: Mapping[str, Any],
    residual_status: Mapping[str, Mapping[str, Any]],
    primary_residual: str | None,
) -> dict[str, Any]:
    key_map = {"centroid": "centroid", "area": "scale", "c2": "c2"}
    cycle_key = key_map.get(str(primary_residual))
    change = (cycle.get("residual_changes") or {}).get(cycle_key, {})
    improvement = finite(change.get("improvement_start_minus_end"))
    threshold = finite(
        (residual_status.get(str(primary_residual)) or {}).get(
            "meaningful_improvement"
        )
    )
    meaningful = bool(
        improvement is not None
        and threshold is not None
        and improvement >= threshold
    )
    return {
        "primary_residual": primary_residual,
        "cycle_metric": cycle_key,
        "improvement": improvement,
        "meaningful_improvement_threshold": threshold,
        "meaningful_progress": meaningful,
    }


def classify_recovery_type(
    cycle: Mapping[str, Any],
    residual_status: Mapping[str, Mapping[str, Any]],
    primary_residual: str | None,
    stagnation: Mapping[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any]]:
    statuses = {
        name: (residual_status.get(name) or {}).get("status")
        for name in ("centroid", "area", "c2")
    }
    stagnation = stagnation or {}
    stagnation_progress = (stagnation.get("residuals") or {}).get(
        str(primary_residual), {}
    )
    use_stagnation = bool(
        not cycle.get("cycle_detected")
        and stagnation.get("stagnation_detected")
        and primary_residual in (stagnation.get("stagnating_residuals") or [])
    )
    progress = (
        {
            "primary_residual": primary_residual,
            "cycle_metric": None,
            "improvement": finite(stagnation_progress.get("best_progress")),
            "meaningful_improvement_threshold": finite(
                stagnation_progress.get("meaningful_improvement_threshold")
            ),
            "meaningful_progress": bool(
                stagnation_progress.get("meaningful_progress")
            ),
            "evidence_source": "residual_stagnation",
        }
        if use_stagnation
        else {
            **primary_cycle_progress(cycle, residual_status, primary_residual),
            "evidence_source": "exact_cycle",
        }
    )
    orientation_eligible = bool(
        statuses["c2"] == "active"
        and primary_residual == "c2"
        and not progress["meaningful_progress"]
    )
    centroid_scale_eligible = bool(
        statuses["centroid"] == "active"
        and statuses["area"] == "active"
        and statuses["c2"] == "satisfied"
        and primary_residual in {"centroid", "area"}
        and not progress["meaningful_progress"]
    )
    recovery_type = (
        "orientation_coupled_recovery"
        if orientation_eligible
        else "centroid_scale_coupled_recovery"
        if centroid_scale_eligible
        else None
    )
    return recovery_type, {
        "residual_statuses": statuses,
        "primary_cycle_progress": progress,
        "primary_evidence_progress": progress,
        "orientation_coupled_eligible": orientation_eligible,
        "centroid_scale_coupled_eligible": centroid_scale_eligible,
        "classification_uses_sample_id": False,
    }


def read_empirical_handoff_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_empirical_region(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    region = payload.get("empirical_readiness_region")
    return dict(region) if isinstance(region, Mapping) else None


def empirical_region_pass(
    state: Mapping[str, Any], controller: str, region: Mapping[str, Any] | None
) -> tuple[bool | None, dict[str, Any]]:
    if region is None:
        return None, {"available": False, "reason": "region_file_unavailable"}
    expected_rank = 6.0 if controller == "corner" else 4.0
    rank_key = "corner_rank" if controller == "corner" else "moment_rank"
    condition_key = (
        "corner_condition" if controller == "corner" else "moment_condition"
    )
    ratio_key = "contour_area_ratio" if controller == "corner" else "moment_area_ratio"
    metric_aliases = {
        "corner_native_error_norm": "corner_native_error",
        "moment_native_weighted_error_norm": "moment_native_error",
        "abs_area_error_percent": (
            "contour_abs_area_error_percent"
            if controller == "corner"
            else "moment_abs_area_error_percent"
        ),
        "abs_c2_error_deg": "absolute_c2_error_deg",
        "abs_moment_error_xg": "abs_moment_error_xg",
        "centroid_error_px": "centroid_error_px",
    }
    rank = finite(state.get(rank_key))
    condition = finite(state.get(condition_key))
    margin = finite(state.get("visibility_margin_px"))
    depth = finite(state.get("depth_min_m")) or finite(state.get("depth_median_m"))
    observability = {
        "rank": rank == expected_rank,
        "finite_condition": condition is not None,
        "moment_historical_condition_below_100": (
            condition is not None and condition < 100.0
            if controller == "moment"
            else True
        ),
        "nonnegative_visibility_margin": margin is not None and margin >= 0.0,
        "positive_depth": depth is not None and depth > 0.0,
    }
    metric_passes = {}
    metric_values = {}
    for source_name, upper in region.get("upper_bounds_success_p90", {}).items():
        key = metric_aliases.get(source_name, source_name)
        value = finite(state.get(key))
        metric_values[source_name] = value
        metric_passes[source_name] = value is not None and value <= float(upper)
    ratio = finite(state.get(ratio_key))
    low, high = region.get("scale_ratio_success_p10_p90", [None, None])
    scale_pass = bool(
        ratio is not None
        and low is not None
        and high is not None
        and float(low) <= ratio <= float(high)
    )
    passed = bool(all(observability.values()) and all(metric_passes.values()) and scale_pass)
    return passed, {
        "available": True,
        "interpretation": region.get("interpretation"),
        "observability": observability,
        "metric_values": metric_values,
        "metric_upper_bound_passes": metric_passes,
        "scale_ratio": ratio,
        "scale_ratio_success_p10_p90": [low, high],
        "scale_ratio_pass": scale_pass,
        "no_new_threshold_introduced": True,
    }


def evaluate_controller_handoff_support(
    *,
    sample_id: str,
    evidence_state_label: str,
    state: Mapping[str, Any],
    controller: str,
    empirical_rows: Sequence[Mapping[str, Any]],
    empirical_region: Mapping[str, Any] | None,
    frozen_v11_prefix_matches: bool,
) -> dict[str, Any]:
    exact_rows = [
        row
        for row in empirical_rows
        if row.get("source_type") == "hybrid_v11_handoff"
        and row.get("sample_id") == sample_id
        and row.get("controller") == controller
        and (row.get("handoff_state") or row.get("state")) == evidence_state_label
    ]
    exact = exact_rows[-1] if exact_rows else None
    if exact is not None and frozen_v11_prefix_matches:
        success = parse_bool(exact.get("hybrid_operational_success"))
        label = exact.get("hybrid_operational_label") or exact.get("outcome_category")
        if success is True:
            status = HANDOFF_SUPPORTED
            reason = "actual unchanged-controller operational success at this frozen v11 state"
        elif str(label) in {"partial", "incomplete_fov"}:
            status = HANDOFF_BOUNDARY
            reason = f"actual unchanged-controller evidence is {label}"
        else:
            status = HANDOFF_UNSUPPORTED
            reason = f"actual unchanged-controller evidence is {label or 'failure'}"
        return {
            "controller": controller,
            "support_status": status,
            "support_reason": reason,
            "provenance": "actual_validated_hybrid_rollout",
            "evidence_state_label": evidence_state_label,
            "actual_evidence": dict(exact),
            "historical_region": None,
            "actual_validation_overrides_envelope_exclusion": True,
            "guaranteed_basin_claim": False,
        }

    region_pass, region_diagnostics = empirical_region_pass(
        state, controller, empirical_region
    )
    if region_pass is True:
        status = HANDOFF_BOUNDARY
        reason = (
            "inside the existing historical strict-success operating region, but "
            "no exact actual hybrid success exists for this state"
        )
    elif region_pass is False:
        status = HANDOFF_UNSUPPORTED
        reason = (
            "outside the descriptive historical strict-success operating region "
            "and no exact actual success overrides that exclusion"
        )
    else:
        status = HANDOFF_INSUFFICIENT
        reason = "insufficient existing evidence to evaluate controller handoff"
    return {
        "controller": controller,
        "support_status": status,
        "support_reason": reason,
        "provenance": (
            "historical_strict_operating_region_diagnostic"
            if region_pass is not None
            else "insufficient_data"
        ),
        "evidence_state_label": evidence_state_label,
        "actual_evidence": dict(exact) if exact is not None else None,
        "historical_region": region_diagnostics,
        "actual_validation_overrides_envelope_exclusion": True,
        "historical_region_is_not_a_frozen_basin_metric": True,
        "guaranteed_basin_claim": False,
    }


def evaluate_supervisory_transition(
    *,
    sample_id: str,
    action_history: Sequence[Mapping[str, Any]],
    current_state: Mapping[str, Any],
    residual_status: Mapping[str, Mapping[str, Any]],
    primary_residual: str | None,
    normal_selected_action: Any,
    handoff_support: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    cycle = detect_sustained_cycle(action_history, current_state)
    stagnation = detect_residual_stagnation(
        action_history,
        current_state,
        residual_status,
        primary_residual,
    )
    converged = geometry_converged(residual_status)
    supported = sorted(
        controller
        for controller, row in handoff_support.items()
        if row.get("support_status") == HANDOFF_SUPPORTED
    )
    continues = cycle_pattern_continues(cycle, normal_selected_action)
    terminal = bool(
        not converged and normalize_action_label(normal_selected_action) is None
    )
    recovery_type, recovery_evidence = classify_recovery_type(
        cycle, residual_status, primary_residual, stagnation
    )

    if converged:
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

    return {
        "sample_id": sample_id,
        "decision": decision,
        "geometry_converged": converged,
        "cycle": cycle,
        "stagnation": stagnation,
        "terminal_condition": terminal,
        "supervisor_evidence_signals": [
            name
            for name, present in (
                ("exact_cycle", cycle["cycle_detected"]),
                ("residual_stagnation", stagnation["stagnation_detected"]),
                ("terminal_condition", terminal),
            )
            if present
        ],
        "handoff_support": {key: dict(value) for key, value in handoff_support.items()},
        "recommended_controllers": supported,
        "normal_selected_action": normalize_action_label(normal_selected_action),
        "normal_selection_continues_cycle": continues,
        "recovery_activated": recovery,
        "recovery_type": recovery_type if recovery else None,
        "recovery_classification": recovery_evidence,
        "one_recovery_action_max_before_fresh_reobservation": True,
        "universal_readiness_score_used": False,
        "fitted_basin_boundary_used": False,
        "sample_id_used_for_recovery_classification": False,
    }


def pareto_nondominated_candidate_names(
    rows: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> set[str]:
    result: set[str] = set()
    for row in rows:
        values = [finite(row.get(key)) for key in keys]
        if any(value is None for value in values):
            continue
        dominated = False
        for other in rows:
            if other is row:
                continue
            other_values = [finite(other.get(key)) for key in keys]
            if any(value is None for value in other_values):
                continue
            if all(b <= a for a, b in zip(values, other_values)) and any(
                b < a for a, b in zip(values, other_values)
            ):
                dominated = True
                break
        if not dominated:
            result.add(str(row["candidate_label"]))
    return result
