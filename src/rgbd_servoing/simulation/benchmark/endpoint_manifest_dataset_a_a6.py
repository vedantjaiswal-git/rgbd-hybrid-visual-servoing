#!/usr/bin/env python3
"""Build an immutable Dataset-A corrected-A6 endpoint manifest for A7/A8.

Only an A6 summary's actual terminal state is admissible.  This module never
selects a best, predicted, or diagnostic state.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SUMMARY_NAME = "closed_loop_initializer_summary.json"
MANIFEST_NAME = "dataset_a_corrected_a6_endpoint_manifest"
MANIFEST_VERSION = 1
STRICT_ROLE = "controlled_local_refinement_after_a6_strict_terminal"
NONSTRICT_ROLE = "controlled_local_refinement_after_a6_nonstrict_terminal"
HANDOFF_ROLE = "supervisor_supported_handoff_validation"
TERMINAL_SETTLE_Q_TOLERANCE_RAD = 1e-3


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_q(value: Any, size: int, name: str) -> np.ndarray:
    try:
        q = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric") from exc
    if q.size != size or not np.all(np.isfinite(q)):
        raise ValueError(f"{name} must contain {size} finite entries")
    return q


def _terminal_label(summary: dict[str, Any]) -> str:
    """Use the v13 engine's canonical final-state field, never a fallback."""
    label = summary.get("final_state_label")
    if not isinstance(label, str) or not label.startswith("S") or not label[1:].isdigit():
        raise RuntimeError("A6 summary has no valid final_state_label")
    for compatibility_key in ("eventual_final_state_label", "terminal_state"):
        other = summary.get(compatibility_key)
        if other is not None and other != label:
            raise RuntimeError(
                f"A6 {compatibility_key} disagrees with canonical final_state_label"
            )
    return label


def _one_state(summary: dict[str, Any], label: str) -> dict[str, Any]:
    matches = [
        state for state in summary.get("states", []) if state.get("state_label") == label
    ]
    if len(matches) != 1:
        raise RuntimeError(f"terminal state {label!r} must occur exactly once")
    state = matches[0]
    if not isinstance(state.get("actual_state"), dict):
        raise RuntimeError(f"terminal state {label!r} lacks actual_state")
    return state


def _terminal_settle(summary: dict[str, Any], label: str) -> dict[str, Any]:
    if label == "S0":
        settle = summary.get("initial_settle")
        if not isinstance(settle, dict):
            raise RuntimeError("S0 terminal lacks initial_settle")
        return settle
    matches = [
        move.get("settle")
        for move in summary.get("executed_moves", [])
        if move.get("to_state") == label and isinstance(move.get("settle"), dict)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"terminal state {label!r} requires exactly one matching executed-move settle"
        )
    return matches[0]


def _strict_terminal(summary: dict[str, Any]) -> bool:
    record = summary.get("final_strict_instantaneous_completion")
    if isinstance(record, dict):
        value = record.get("strict_instantaneous_completion")
    else:
        value = record
    if not isinstance(value, bool):
        raise RuntimeError("A6 terminal strict-completion status is absent")
    return value


def _supported_recommendations(state: dict[str, Any]) -> list[str]:
    """Return genuine supervisor-supported recommendations at this terminal only."""
    supervisor = (state.get("selection") or {}).get("v12_supervisory_decision")
    if not isinstance(supervisor, dict):
        return []
    if supervisor.get("decision") != "HANDOFF_RECOMMENDED":
        return []
    if supervisor.get("supervisory_event") is not True:
        return []
    support = supervisor.get("handoff_support")
    requested = supervisor.get("recommended_controllers")
    if not isinstance(support, dict) or not isinstance(requested, list):
        return []
    return sorted(
        controller for controller in requested
        if controller in {"corner", "moment"}
        and isinstance(support.get(controller), dict)
        and support[controller].get("support_status") == "supported"
    )


def _terminal_artifacts(actual: dict[str, Any]) -> dict[str, str]:
    fields = {"rgb": "rgb_path", "depth": "depth_path", "mask": "mask_path"}
    artifacts: dict[str, str] = {}
    for name, key in fields.items():
        value = actual.get(key)
        if not isinstance(value, str) or not Path(value).is_file():
            raise FileNotFoundError(f"terminal actual_state missing {name} artifact: {value!r}")
        artifacts[name] = value
    debug = actual.get("debug_image_path")
    if debug is not None:
        if not isinstance(debug, str) or not Path(debug).is_file():
            raise FileNotFoundError(f"terminal debug artifact missing: {debug!r}")
        artifacts["debug"] = debug
    return artifacts


def build_record(summary_path: Path, campaign_root: Path) -> dict[str, Any]:
    summary = _load(summary_path)
    sample_id = str(summary.get("sample_id", ""))
    if not sample_id.startswith("sample_"):
        raise RuntimeError(f"invalid A6 sample_id in {summary_path}: {sample_id!r}")
    if summary.get("dataset") not in (None, "Dataset_A"):
        raise RuntimeError(f"not a Dataset-A A6 summary: {summary_path}")

    label = _terminal_label(summary)
    state = _one_state(summary, label)
    actual = state["actual_state"]
    summary_symmetry = summary.get("task_symmetry")
    actual_symmetry = actual.get("orientation_task_symmetry")
    if str(summary_symmetry or actual_symmetry or "").upper() != "D4":
        raise RuntimeError(f"A6 terminal state is not D4: {summary_path}")
    settle = _terminal_settle(summary, label)
    arm = _finite_q(settle.get("actual_q"), 6, "settled arm q")
    full = _finite_q(settle.get("full_actual_q_after"), 14, "settled full q")
    if not np.array_equal(arm, full[:6]):
        raise RuntimeError("settled arm q does not exactly equal full-q prefix")

    actual_pose = actual.get("pose") or {}
    actual_arm = _finite_q(actual_pose.get("arm_joints_rad"), 6, "actual-state arm q")
    actual_full = _finite_q(
        actual_pose.get("full_articulation_joints"), 14, "actual-state full q"
    )
    if not np.array_equal(actual_arm, actual_full[:6]):
        raise RuntimeError("actual-state arm q does not exactly equal full-q prefix")
    state_settle_delta = float(np.max(np.abs(actual_arm - arm)))
    if state_settle_delta > TERMINAL_SETTLE_Q_TOLERANCE_RAD:
        raise RuntimeError(
            "terminal actual-state q is materially inconsistent with its matching settle "
            f"({state_settle_delta:.9g} rad > {TERMINAL_SETTLE_Q_TOLERANCE_RAD:.9g} rad)"
        )

    artifacts = _terminal_artifacts(actual)
    strict = _strict_terminal(summary)
    recommendations = _supported_recommendations(state)
    role = HANDOFF_ROLE if recommendations else (STRICT_ROLE if strict else NONSTRICT_ROLE)
    d4_keys = (
        "signed_d4_goal_relative_orientation_error_deg",
        "absolute_d4_goal_relative_orientation_error_deg",
        "d4_current_edge_orientation_deg",
        "d4_goal_edge_orientation_deg",
        "d4_orientation_source",
        "orientation_equivalence_deg",
        "orientation_task_symmetry",
    )
    d4 = {key: actual.get(key) for key in d4_keys}
    if d4["d4_orientation_source"] != "ordered_square_edges_fourth_harmonic":
        raise RuntimeError("terminal A6 state lacks corrected ordered-edge D4 provenance")
    if d4["orientation_task_symmetry"] != "D4":
        raise RuntimeError("terminal A6 state does not declare D4 symmetry")

    return {
        "sample_id": sample_id,
        "experiment_role": role,
        "source_corrected_a6_root": str(campaign_root),
        "source_summary": str(summary_path),
        "source_stop_reason": summary.get("stop_reason"),
        "source_terminal_state_label": label,
        "actual_state_json_pointer": f"states[state_label={label}].actual_state",
        "settle_json_pointer": (
            "initial_settle" if label == "S0" else f"executed_moves[to_state={label}].settle"
        ),
        "actual_settled_arm_q_rad": arm.tolist(),
        "actual_settled_full_articulation_q_rad": full.tolist(),
        "actual_state_arm_q_rad": actual_arm.tolist(),
        "actual_state_full_articulation_q_rad": actual_full.tolist(),
        "actual_state_vs_preceding_settle_max_abs_q_delta_rad": state_settle_delta,
        "actual_state_vs_settle_q_tolerance_rad": TERMINAL_SETTLE_Q_TOLERANCE_RAD,
        "actual_state_vs_settle_q_within_tolerance": True,
        "arm_q_exactly_equals_full_q_prefix": True,
        "terminal_artifacts": artifacts,
        "terminal_a6_strict": strict,
        "terminal_a6_nonstrict": not strict,
        "corrected_d4_terminal_metrics": d4,
        "genuine_supported_controller_recommendations": recommendations,
        "endpoint_selection_policy": "actual_terminal_state_only",
        "best_online_state_permitted": False,
        "predicted_candidate_state_permitted": False,
        "a7_a8_identical_endpoint_source": True,
        "fresh_recapture_required": True,
        "saved_images_or_features_injected": False,
    }


def summary_paths(campaign_root: Path) -> Iterable[Path]:
    yield from sorted(campaign_root.glob(f"sample_*/closed_loop/{SUMMARY_NAME}"))


def build_manifest(campaign_root: Path, *, require_all_50: bool) -> dict[str, Any]:
    root = campaign_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    records = [build_record(path, root) for path in summary_paths(root)]
    if not records:
        raise RuntimeError(f"no corrected A6 summaries under {root}")
    sample_ids = [record["sample_id"] for record in records]
    if len(set(sample_ids)) != len(sample_ids):
        raise RuntimeError("campaign root contains duplicate sample endpoint records")
    if require_all_50:
        expected = {f"sample_{number:04d}" for number in range(1, 51)}
        if set(sample_ids) != expected:
            raise RuntimeError("--require-all-50 requires exactly sample_0001..sample_0050")
    return {
        "manifest_name": MANIFEST_NAME,
        "manifest_version": MANIFEST_VERSION,
        "dataset": "Dataset_A",
        "task_symmetry": "D4",
        "source_campaign_root": str(root),
        "state_count": len(records),
        "require_all_50_validation": bool(require_all_50),
        "endpoint_selection_policy": "actual_terminal_state_only",
        "best_online_state_permitted": False,
        "predicted_candidate_state_permitted": False,
        "a7_a8_identical_endpoint_source": True,
        "fresh_recapture_required": True,
        "saved_images_or_features_injected": False,
        "states": records,
    }


def validate_manifest(manifest: dict[str, Any], *, require_all_50: bool = False) -> list[str]:
    errors: list[str] = []
    if manifest.get("manifest_name") != MANIFEST_NAME:
        errors.append("wrong manifest_name")
    states = manifest.get("states")
    if not isinstance(states, list) or not states:
        errors.append("states must be a nonempty list")
        return errors
    ids = [state.get("sample_id") for state in states]
    if len(set(ids)) != len(ids):
        errors.append("duplicate sample IDs")
    if require_all_50 and set(ids) != {f"sample_{n:04d}" for n in range(1, 51)}:
        errors.append("not exactly 50 unique samples")
    for state in states:
        if state.get("endpoint_selection_policy") != "actual_terminal_state_only":
            errors.append(f"{state.get('sample_id')}: nonterminal selection policy")
        if state.get("best_online_state_permitted") is not False:
            errors.append(f"{state.get('sample_id')}: best-online permitted")
        if state.get("predicted_candidate_state_permitted") is not False:
            errors.append(f"{state.get('sample_id')}: predicted candidate permitted")
        try:
            arm = _finite_q(state.get("actual_settled_arm_q_rad"), 6, "manifest arm q")
            full = _finite_q(state.get("actual_settled_full_articulation_q_rad"), 14, "manifest full q")
            if not np.array_equal(arm, full[:6]):
                errors.append(f"{state.get('sample_id')}: arm/full q mismatch")
            actual_arm = _finite_q(state.get("actual_state_arm_q_rad"), 6, "actual-state arm q")
            if float(np.max(np.abs(actual_arm - arm))) > TERMINAL_SETTLE_Q_TOLERANCE_RAD:
                errors.append(f"{state.get('sample_id')}: actual-state/settle q mismatch")
        except ValueError as exc:
            errors.append(f"{state.get('sample_id')}: {exc}")
    return errors


def write_immutable(path: Path, manifest: dict[str, Any]) -> None:
    errors = validate_manifest(manifest, require_all_50=bool(manifest.get("require_all_50_validation")))
    if errors:
        raise ValueError("; ".join(errors))
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"refusing to overwrite different manifest: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def self_test() -> None:
    """Pure temporary-tree tests for required rejection paths."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        actual = root / "actual"
        actual.mkdir()
        for name in ("rgb.png", "depth.npy", "mask.png", "debug.png"):
            (actual / name).write_bytes(b"x")
        good_q = [0.0] * 6
        good_full = [0.0] * 14
        state = {
            "state_label": "S1",
            "actual_state": {
                "rgb_path": str(actual / "rgb.png"), "depth_path": str(actual / "depth.npy"),
                "mask_path": str(actual / "mask.png"), "debug_image_path": str(actual / "debug.png"),
                "pose": {"arm_joints_rad": good_q, "full_articulation_joints": good_full},
                "d4_orientation_source": "ordered_square_edges_fourth_harmonic",
                "orientation_task_symmetry": "D4",
            },
        }
        summary = {
            "sample_id": "sample_0001", "dataset": "Dataset_A", "task_symmetry": "D4",
            "final_state_label": "S1", "states": [state], "executed_moves": [
                {"to_state": "S1", "settle": {"actual_q": good_q, "full_actual_q_after": good_full}}
            ], "final_strict_instantaneous_completion": {"strict_instantaneous_completion": True},
        }
        path = root / "sample_0001" / "closed_loop" / SUMMARY_NAME
        path.parent.mkdir(parents=True); path.write_text(json.dumps(summary))
        assert build_record(path, root)["source_terminal_state_label"] == "S1"
        for mutate in (
            lambda x: x["executed_moves"][0]["settle"].update({"actual_q": [0.0] * 5}),
            lambda x: x["executed_moves"][0]["settle"].update({"full_actual_q_after": [1.0] + [0.0] * 13}),
            lambda x: x["states"][0]["actual_state"]["pose"].update({"arm_joints_rad": [0.002] + [0.0] * 5, "full_articulation_joints": [0.002] + [0.0] * 13}),
            lambda x: x["states"][0]["actual_state"].update({"mask_path": str(root / "missing.png")}),
            lambda x: x.update({"final_state_label": "S9"}),
            # A plausible predicted candidate must not substitute for the actual terminal state.
            lambda x: (
                x["states"][0].pop("actual_state"),
                x["states"][0].update({"predicted_candidate": {"arm_joints_rad": good_q}}),
            ),
        ):
            broken = json.loads(json.dumps(summary)); mutate(broken); path.write_text(json.dumps(broken))
            try:
                build_record(path, root)
            except (RuntimeError, ValueError, FileNotFoundError):
                pass
            else:
                raise AssertionError("malformed endpoint source was accepted")
        print("Dataset-A A6 endpoint-manifest self-test: PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--require-all-50", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return 0
    if args.campaign_root is None:
        parser.error("--campaign-root is required")
    root = args.campaign_root.expanduser().resolve()
    output = (args.output or (root / "dataset_a_a6_endpoint_manifest.json")).expanduser().resolve()
    manifest = build_manifest(root, require_all_50=args.require_all_50)
    errors = validate_manifest(manifest, require_all_50=args.require_all_50)
    if errors:
        raise RuntimeError("; ".join(errors))
    if not args.validate_only:
        write_immutable(output, manifest)
    print(json.dumps({"valid": True, "states": len(manifest["states"]), "output": str(output), "written": not args.validate_only}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
