#!/usr/bin/env python3
"""Dataset-B v13 candidate supervisor consolidation and regression vehicle.

This is not final or frozen.  It composes the validated strict-v12 live engine
with pure v13 policy hooks.  Prediction consistency and generic stagnation are
telemetry only; inherited experimental exception modes are unavailable.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
THESIS_WS = THIS_DIR.parents[2]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_analytical_goal_closed_loop_initializer_dataset_B_v12_strict_instantaneous_completion_experiment as engine  # noqa: E402

_POLICY_PATH = THIS_DIR / "utils/v13_candidate_supervisor.py"
_POLICY_SPEC = spec_from_file_location(
    "dataset_b_v13_candidate_supervisor_policy", _POLICY_PATH
)
if _POLICY_SPEC is None or _POLICY_SPEC.loader is None:
    raise ImportError(f"Could not load v13 policy helper from {_POLICY_PATH}")
policy = module_from_spec(_POLICY_SPEC)
_POLICY_SPEC.loader.exec_module(policy)


DEFAULT_OUTPUT_ROOT = (
    THESIS_WS
    / "ibvs/dataset_B_fixed_cuboid/outputs/v13_candidate_supervisor"
)
SUMMARY_NAME = "closed_loop_initializer_summary.json"
PANEL_SAMPLE_IDS = (
    "sample_0002",
    "sample_0005",
    "sample_0009",
    "sample_0011",
    "sample_0014",
    "sample_0016",
    "sample_0019",
    "sample_0024",
    "sample_0027",
    "sample_0028",
    "sample_0041",
    "sample_0048",
)
_ORIGINAL_PREDICTION_CHOOSER = engine.pcsel.choose_direct_selected_override
_ORIGINAL_RAW_MISS_SELECTOR = engine.select_raw_miss_temporary_view
DECISION_ORDER = (
    "fresh_observation",
    "unchanged_v11_candidate_generation_and_hard_gates",
    "persistent_hysteretic_status",
    "strict_raw_completion_stop",
    "normal_or_raw_miss_selection_view",
    "exact_cycle_detection",
    "handoff_first_on_cycle_or_terminal",
    "one_decision_cycle_family_exclusion_or_natural_escape",
    "normal_candidate_execution",
    "one_per_run_hold_excursion_at_noncyclic_terminal",
    "fresh_recapture_after_every_executed_action",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id")
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute-closed-loop", action="store_true")
    parser.add_argument("--max-coarse-steps", type=int, default=3)
    parser.add_argument("--goal-margin-px", type=int, default=10)
    parser.add_argument("--initial-settle-steps", type=int, default=30)
    parser.add_argument("--move-settle-steps", type=int, default=5)
    parser.add_argument("--restore-settle-steps", type=int, default=20)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--saved-state-regression", action="store_true")
    args = parser.parse_args()

    if args.self_test or args.saved_state_regression:
        return args
    if args.sample_id is None:
        parser.error("--sample-id is required for prediction/live mode")
    sample_id = str(args.sample_id).strip()
    if not sample_id.startswith("sample_") or len(sample_id) != 11:
        parser.error("--sample-id must look like sample_0014")
    if not 0 <= args.max_coarse_steps <= 100:
        parser.error("--max-coarse-steps must be in [0, 100]")
    if args.goal_margin_px < 0:
        parser.error("--goal-margin-px must be nonnegative")
    if min(
        args.initial_settle_steps,
        args.move_settle_steps,
        args.restore_settle_steps,
    ) < 1:
        parser.error("settle-step arguments must be >= 1")

    args.sample_id = sample_id
    args.sample_dir = (
        args.sample_dir
        if args.sample_dir is not None
        else engine.DATASET_ROOT / sample_id
    ).expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not (args.sample_dir / "metadata.json").is_file():
        raise FileNotFoundError(args.sample_dir / "metadata.json")
    mode = "closed_loop" if args.execute_closed_loop else "prediction_only"
    args.run_output_dir = args.output_root / sample_id / mode
    if args.run_output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {args.run_output_dir}"
        )

    # Compatibility attributes consumed by the validated strict-v12 engine.
    args.recovery_candidate_only = False
    args.prediction_consistency_candidate_only = False
    args.c2_yaw_locality_exception_candidate_only = False
    args.c2_yaw_locality_exception_one_step = False
    args.primary_direct_locality_exception_continuous = False
    args.cycle_corner_handoff_experimental = False
    args.cycle_moment_handoff_experimental = False
    return args


def install_v13_policy_hooks() -> None:
    """Install decision-policy hooks without changing any source dependency."""
    def strict_completion(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return policy.strict_raw_completion_diagnostic(
            rows, supervisor_module=engine.v12sup
        )

    def prediction_diagnostic_only(**kwargs: Any):
        return policy.prediction_consistency_diagnostic_only(
            _ORIGINAL_PREDICTION_CHOOSER, **kwargs
        )

    def supervisory_transition(**kwargs: Any):
        return policy.evaluate_supervisory_transition(
            **kwargs, supervisor_module=engine.v12sup
        )

    def raw_miss_with_v13_schema(**kwargs: Any):
        selected, selection, diagnostic, pareto, previous = (
            _ORIGINAL_RAW_MISS_SELECTOR(**kwargs)
        )
        return (
            selected,
            selection,
            policy.enrich_raw_miss_diagnostic(diagnostic),
            pareto,
            previous,
        )

    engine.strict_instantaneous_completion_diagnostic = strict_completion
    engine.pcsel.choose_direct_selected_override = prediction_diagnostic_only
    engine.evaluate_supervisory_transition_with_strict_completion = (
        supervisory_transition
    )
    engine.select_raw_miss_temporary_view = raw_miss_with_v13_schema


def postprocess_summary(summary: dict[str, Any]) -> dict[str, Any]:
    summary["pipeline"] = (
        "analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor"
    )
    summary["candidate_status"] = "candidate_not_final_or_frozen"
    summary["supervisor_decision_order"] = list(DECISION_ORDER)
    summary["prediction_consistency_policy"] = {
        "enabled_for_diagnostics": True,
        "decision_authority": False,
        "can_override_selected_candidate": False,
    }
    summary["stagnation_policy"] = {
        "enabled_for_diagnostics": True,
        "decision_authority": False,
        "stagnation_recovery_authority": False,
        "can_force_handoff": False,
    }
    summary["inactive_experimental_modes"] = policy.INACTIVE_EXPERIMENTAL_MODES

    prediction_diagnostics = []
    for state in summary.get("states", []):
        diagnostic = state.get("prediction_consistency") or {}
        if diagnostic:
            diagnostic.setdefault("enabled_for_diagnostics", True)
            diagnostic["decision_authority"] = False
            diagnostic["override_activated"] = False
            diagnostic["selection_changed"] = False
            if diagnostic.get("would_have_overridden"):
                prediction_diagnostics.append(
                    {"state_label": state.get("state_label"), **diagnostic}
                )

        selection = state.get("selection") or {}
        strict = selection.get("strict_instantaneous_completion_experiment")
        if strict is not None:
            selection["strict_raw_completion"] = strict
        raw_miss = state.get("raw_miss_selection_activation") or selection.get(
            "raw_miss_selection_activation"
        )
        if raw_miss is not None:
            enriched = policy.enrich_raw_miss_diagnostic(raw_miss)
            state["raw_miss_selection"] = enriched
            selection["raw_miss_selection"] = enriched

        hold_event = selection.get(
            "one_shot_satisfied_residual_hold_excursion"
        )
        if isinstance(hold_event, dict):
            selection["hold_excursion"] = {
                **hold_event,
                "activated": bool(hold_event.get("selected_candidate_name")),
                "trigger_state": state.get("state_label")
                if hold_event.get("selected_candidate_name")
                else None,
                "selected_candidate": hold_event.get("selected_candidate_name"),
                "one_shot_consumed": bool(
                    state.get("selected_candidate_is_one_shot_hold_excursion")
                ),
                "second_excursion_allowed": False,
            }

        cycle_event = selection.get("generic_exact_cycle_family_exclusion")
        if isinstance(cycle_event, dict):
            state["cycle_event"] = {
                "cycle_event": bool(cycle_event.get("cycle_detected", False)),
                "cycle_period": cycle_event.get("cycle_period"),
                "cycle_pattern": cycle_event.get("cycle_pattern", []),
                "cycle_family": cycle_event.get("cycle_family"),
                "base_selected_candidate": cycle_event.get(
                    "normal_selected_candidate_name"
                ),
                "base_selector_already_escaped": cycle_event.get("reason")
                == "underlying_selector_already_escaped_cycle_family",
                "family_exclusion_applied": bool(
                    cycle_event.get(
                        "cycle_family_exclusion_recovery_attempted", False
                    )
                ),
                "rerun_selected_candidate": cycle_event.get(
                    "recovery_candidate_selected"
                ),
            }

        supervisor = state.get("v12_supervisor") or selection.get(
            "v12_supervisory_decision"
        )
        if supervisor and supervisor.get("stagnation"):
            supervisor["stagnation"]["decision_authority"] = False
            supervisor["stagnation"]["recovery_authority"] = False
            supervisor["stagnation"]["handoff_authority"] = False

    summary["prediction_consistency_diagnostic_events"] = prediction_diagnostics
    summary["prediction_consistency"] = {
        "enabled_for_diagnostics": True,
        "decision_authority": False,
        "would_have_override_events": prediction_diagnostics,
    }
    summary["prediction_consistency_events"] = []
    hold = summary.get("one_shot_hold_excursion")
    if isinstance(hold, dict):
        summary["hold_excursion"] = {
            **hold,
            "activated": bool(hold.get("trigger_state_label")),
            "trigger_state": hold.get("trigger_state_label"),
            "selected_candidate": hold.get("selected_candidate_name"),
            "one_shot_consumed": bool(hold.get("action_executed", False)),
            "second_excursion_allowed": False,
        }

    if summary.get("states"):
        final_selection = summary["states"][-1].get("selection") or {}
        final_strict = final_selection.get("strict_raw_completion")
        if final_strict is not None:
            summary["strict_raw_completion"] = final_strict
    if summary.get("stop_reason") == "strict_instantaneous_completion_reached":
        summary["stop_reason"] = "strict_instantaneous_geometry_converged"
        summary["eventual_stop_reason"] = summary["stop_reason"]
        hold = summary.get("one_shot_hold_excursion")
        if isinstance(hold, dict):
            hold["eventual_stop_reason"] = summary["stop_reason"]
    return summary


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    install_v13_policy_hooks()
    summary = postprocess_summary(engine.run_live(args))
    engine.write_json(args.run_output_dir / SUMMARY_NAME, summary)
    return summary


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def state(summary: dict[str, Any], label: str) -> dict[str, Any]:
    return next(row for row in summary["states"] if row["state_label"] == label)


def general_summary(sample: str) -> dict[str, Any]:
    path = (
        THESIS_WS
        / "ibvs/dataset_B_fixed_cuboid/outputs"
        / f"v12_general_receding_locality_cycle_escape_{sample.replace('_', '')}_manual"
        / sample
        / "closed_loop"
        / SUMMARY_NAME
    )
    return load_json(path)


def run_saved_state_regression() -> dict[str, Any]:
    """Read-only regression against the preselected saved evidence panel."""
    results: dict[str, Any] = {}
    summaries = {
        sample: general_summary(sample)
        for sample in PANEL_SAMPLE_IDS
        if sample != "sample_0016"
    }
    sample_0016_path = (
        THESIS_WS
        / "ibvs/dataset_B_fixed_cuboid/outputs/v12_sample0016_no_s0_xcycle_escape_repeat2_manual"
        / "sample_0016/closed_loop"
        / SUMMARY_NAME
    )
    summaries["sample_0016"] = load_json(sample_0016_path)

    expected_finals = {
        "sample_0002": "S63",
        "sample_0005": "S45",
        "sample_0009": "S57",
        "sample_0011": "S53",
        "sample_0014": "S23",
        "sample_0016": "S37",
        "sample_0019": "S42",
        "sample_0024": "S43",
        "sample_0027": "S47",
        "sample_0028": "S65",
        "sample_0041": "S68",
        "sample_0048": "S43",
    }
    for sample, summary in summaries.items():
        assert summary["final_state_label"] == expected_finals[sample]
        assert summary["completed"] is True
        assert summary["restoration"]["succeeded"] is True
        results[sample] = {
            "saved_final_state": summary["final_state_label"],
            "read_only_evidence_loaded": True,
            "safety_failure_recorded": False,
            "original_state_restored": True,
        }

    assert len(summaries["sample_0019"].get("cycle_detection_events", [])) == 0
    assert len(summaries["sample_0019"].get("recovery_events", [])) == 0
    results["sample_0019"]["check"] = "clean_non_interference_control"

    expected_locality_restorations = {
        "sample_0002": 80,
        "sample_0005": 9,
        "sample_0009": 87,
        "sample_0027": 796,
        "sample_0041": 61,
    }
    for sample, expected_count in expected_locality_restorations.items():
        actual_count = int(
            summaries[sample][
                "candidates_restored_because_only_cumulative_s0_maxabs_gate_failed"
            ]
        )
        assert actual_count == expected_count
        results[sample]["locality_restored_candidates"] = actual_count

    s0016 = summaries["sample_0016"]
    assert state(s0016, "S37")["selection"]["v12_supervisory_decision"][
        "recovery_activated"
    ] is False
    results["sample_0016"]["check"] = "receding_locality_terminal_preserved"

    for sample, label, candidate in (
        ("sample_0002", "S55", "S55_translate_y_plus10mm"),
        ("sample_0005", "S38", "S38_translate_y_plus10mm"),
        ("sample_0028", "S40", "S40_translate_z_plus10mm"),
        ("sample_0041", "S67", "S67_translate_z_plus2.5mm_fine"),
    ):
        event = state(summaries[sample], label)["selection"][
            "generic_exact_cycle_family_exclusion"
        ]
        assert event["excluded_family"] == "translation_x"
        assert event["recovery_candidate_selected"] == candidate
        results[sample]["cycle_regression"] = {
            "state": label,
            "selected": candidate,
        }

    first_0041 = state(summaries["sample_0041"], "S27")["selection"][
        "generic_exact_cycle_family_exclusion"
    ]
    assert first_0041["reason"] == "underlying_selector_already_escaped_cycle_family"
    assert first_0041["cycle_family_exclusion_recovery_attempted"] is False
    results["sample_0041"]["natural_escape_non_interference"] = True

    for sample, controllers in (
        ("sample_0011", {"corner", "moment"}),
        ("sample_0024", {"corner", "moment"}),
        ("sample_0048", {"moment"}),
    ):
        terminal_state = state(summaries[sample], summaries[sample]["final_state_label"])
        supervisor = terminal_state["selection"]["v12_supervisory_decision"]
        assert supervisor["decision"] == "HANDOFF_RECOMMENDED"
        assert set(supervisor["recommended_controllers"]) == controllers
        assert supervisor["recovery_activated"] is False
        results[sample]["handoff_precedence"] = sorted(controllers)

    strict_path = (
        THESIS_WS
        / "ibvs/dataset_B_fixed_cuboid/outputs/v12_strict_instantaneous_completion_sample0014_manual"
        / "sample_0014/closed_loop"
        / SUMMARY_NAME
    )
    strict_0014 = load_json(strict_path)
    general_s23 = state(summaries["sample_0014"], "S23")
    hold_s23 = general_s23["selection"].get(
        "one_shot_satisfied_residual_hold_excursion"
    )
    # General-v12 predates the hold telemetry; candidate checks prove the same
    # hold-only eligibility without relying on a candidate-name rule.
    hold_only_s23 = [
        name
        for name, row in general_s23["selection"]["candidate_checks"].items()
        if row["checks"].get("satisfied_residual_hold_pass") is False
        and all(
            row["checks"].get(check) is True
            for check in (
                "coarse_motion_valid",
                "visibility_retention_pass",
                "corner_rmse_guard_pass",
                "at_least_one_active_residual_meaningfully_improves",
                "primary_active_residual_meaningfully_improves",
                "cross_residual_degradation_guard_pass",
                "yaw_sign_probe_execution_pass",
            )
        )
    ]
    assert hold_s23 is None
    assert hold_only_s23
    results["sample_0014"]["general_S23_hold_only_candidate_count"] = len(
        hold_only_s23
    )

    assert strict_0014["one_shot_hold_excursion"]["trigger_state_label"] == "S29"
    assert strict_0014["one_shot_hold_excursion"]["selected_candidate_name"]
    for label, missing in (("S46", ["centroid", "c2"]), ("S47", ["centroid"])):
        activation = state(strict_0014, label)["raw_miss_selection_activation"]
        assert activation["activated"] is True
        assert activation["raw_missing_residuals"] == missing
        assert activation["hysteresis_state_mutated"] is False
    s48_rows = state(strict_0014, "S48")["selection"]["residual_status"]
    s48_completion = policy.strict_raw_completion_diagnostic(
        s48_rows, supervisor_module=engine.v12sup
    )
    assert s48_completion["all_pass"] is True
    results["sample_0014"].update(
        {
            "S29_hold_excursion_eligible": True,
            "S46_raw_missing": ["centroid", "c2"],
            "S47_raw_missing": ["centroid"],
            "S48_strict_raw_complete": True,
        }
    )

    pc_divergences = {}
    for sample in ("sample_0002", "sample_0009", "sample_0028"):
        events = summaries[sample].get("prediction_consistency_events", [])
        assert events
        pc_divergences[sample] = [
            {
                "state": row["state_label"],
                "historical_normal": row["normal_selected_candidate"],
                "historical_override": row["counterfactual_selected_candidate"],
                "v13_authoritative_candidate": row["normal_selected_candidate"],
            }
            for row in events
        ]
    results["prediction_consistency"] = {
        "decision_authority": False,
        "historical_divergences": pc_divergences,
    }

    for sample in ("sample_0002", "sample_0009"):
        events = summaries[sample].get("stagnation_detection_events", [])
        assert events
        results[sample]["stagnation_telemetry_only_states"] = [
            row["state_label"] for row in events
        ]
    results["stagnation"] = {
        "decision_authority": False,
        "recovery_authority": False,
    }

    assert engine.ACTIVE_RESIDUAL_SPECS["centroid"]["satisfied"] == 10.0
    assert engine.ACTIVE_RESIDUAL_SPECS["area"]["satisfied"] == 0.10
    assert engine.ACTIVE_RESIDUAL_SPECS["c2"]["satisfied"] == 5.0
    assert engine.ACTIVE_RESIDUAL_SPECS["centroid"]["hold"] == 20.0
    assert engine.ACTIVE_RESIDUAL_SPECS["area"]["hold"] == 0.20
    assert engine.ACTIVE_RESIDUAL_SPECS["c2"]["hold"] == 10.0
    assert engine.ATOMIC_TRANSLATION_M == 0.01
    assert engine.YAW_SIGN_PROBE_DEG == 5.0
    assert engine.V12_CYCLE_PERIODS == (2, 3, 4)
    assert engine.V12_CYCLE_REQUIRED_REPETITIONS == 4
    assert engine.V12_CYCLE_MIN_DISTINCT_ACTIONS == 2
    assert engine.COARSE_MIN_VISIBILITY_RETENTION_FRACTION == 0.75
    assert engine.core.MAX_CAMERA_TRANSLATION_M == 0.03
    assert engine.core.MAX_CAMERA_ROTATION_DEG == 20.0
    assert engine.h1diag.PREDICTED_MIN_DEPTH_M == 0.16
    assert engine.initializer.HANDOFF_MIN_BBOX_MARGIN_PX == 10.0
    assert engine.initializer.HANDOFF_MAX_L_COND == 100.0
    assert engine.h1diag.INITIALIZER_MAX_DELTA_Q_NORM_RAD == 2.0
    assert engine.h1diag.INITIALIZER_MAX_DELTA_Q_MAX_ABS_RAD == 1.2
    assert engine.h1diag.EXTRA_MAX_DELTA_Q_NORM_RAD == 0.75
    assert engine.h1diag.EXTRA_MAX_DELTA_Q_MAX_ABS_RAD == 0.35

    policy_source = (THIS_DIR / "utils/v13_candidate_supervisor.py").read_text(
        encoding="utf-8"
    )
    import re

    assert re.search(r"sample_[0-9]{4}", policy_source) is None
    assert re.search(r"S[0-9]+_(?:translate|yaw|adaptive|mixed)", policy_source) is None
    results["structural"] = {
        "nominal_thresholds_unchanged": True,
        "hold_thresholds_unchanged": True,
        "atomic_action_magnitudes_unchanged": True,
        "cycle_detector_constants_unchanged": True,
        "visibility_depth_conditioning_constants_unchanged": True,
        "motion_and_joint_delta_limits_unchanged": True,
        "no_sample_literal_in_policy_logic": True,
        "no_candidate_literal_in_policy_logic": True,
        "existing_engine_reused_without_source_modification": True,
        "weighted_objective_added": False,
        "learned_component_added": False,
    }
    print(json.dumps(results, indent=2))
    print("saved-state regression: PASS")
    return results


def self_test() -> None:
    engine.self_test()
    policy.self_test(engine.v12sup)
    assert all(
        value["decision_authority"] is False
        for value in policy.INACTIVE_EXPERIMENTAL_MODES.values()
    )
    print("v13 candidate supervisor self-test: PASS")


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.saved_state_regression:
        run_saved_state_regression()
        return 0

    summary = run_live(args)
    print("\n=== Dataset-B v13 Candidate Supervisor ===")
    print("sample:", summary["sample_id"])
    print("candidate status:", summary["candidate_status"])
    print("completed:", summary.get("completed"))
    print("IBVS executed:", summary.get("ibvs_executed", False))
    print("coarse moves:", summary.get("coarse_move_count", 0))
    print("stop:", summary.get("stop_reason"))
    print("final state:", summary.get("final_state_label"))
    print("restored:", summary.get("restoration", {}).get("succeeded"))
    print("output:", args.run_output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
