#!/usr/bin/env python3
"""Phase-1 A6: Dataset-A/D4 adapter for the frozen Dataset-B v13 supervisor.

This is intentionally a thin, in-memory adaptation.  It reuses the Dataset-B
v13 policy and validated v12 closed-loop engine unchanged.  The only task
semantic substitution is the orientation residual supplied to that engine:
the compatibility field ``absolute_c2_error_deg`` carries the genuine
Dataset-A square/D4 modulo-90-degree residual for this invocation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
THESIS_WS = THIS_DIR.parents[2]
DATASET_B_SCRIPTS = THESIS_WS / "ibvs/dataset_B_fixed_cuboid/scripts"
if str(DATASET_B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DATASET_B_SCRIPTS))

import run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor as frozen_v13  # noqa: E402
import run_geometric_open_loop_initializer_sample_0001 as dataset_a_initializer  # noqa: E402


engine = frozen_v13.engine

DATASET_ROOT = THESIS_WS / "dataset/dataset_A_clean_cuboid_v2"
DEFAULT_OUTPUT_ROOT = (
    THESIS_WS
    / "ibvs/benchmark_phase1/outputs/phase1_uniform_benchmark/A6_dataset_A_v13_d4"
)
SUMMARY_NAME = "closed_loop_initializer_summary.json"
EXPERIMENT = "A6"
TASK_SYMMETRY = "D4"
ORIENTATION_EQUIVALENCE_DEG = 90.0
D4_SATISFIED_THRESHOLD_DEG = 5.0
D4_HOLD_THRESHOLD_DEG = 10.0

_ORIGINAL_MEASURE_STATE = engine.h1diag.measure_state
_ORIGINAL_PREDICT_TASK_METRICS = engine.core.predict_task_metrics
_ORIGINAL_CONFIGURE_MODULES = engine.configure_modules
_HOOKS_INSTALLED = False


def signed_d4_orientation_error_deg(theta_deg: float, goal_deg: float) -> float:
    """Return the signed shortest orientation residual modulo 90 degrees."""
    theta = float(theta_deg)
    goal = float(goal_deg)
    if not (math.isfinite(theta) and math.isfinite(goal)):
        raise ValueError("D4 orientation inputs must be finite")
    return (theta - goal + 0.5 * ORIENTATION_EQUIVALENCE_DEG) % (
        ORIENTATION_EQUIVALENCE_DEG
    ) - 0.5 * ORIENTATION_EQUIVALENCE_DEG


def d4_quad_orientation_deg(quad: Any) -> float:
    """Return square orientation from all four ordered edges modulo D4.

    The fourth angular harmonic collapses edge directions separated by
    90 degrees, which are task-equivalent for the square top surface.
    This avoids the poorly conditioned second-moment/PCA orientation of
    a nearly isotropic square.
    """
    q = np.asarray(quad, dtype=float).reshape(4, 2)
    edges = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edges, axis=1)

    valid = np.isfinite(lengths) & (lengths > 1e-9)
    if not bool(np.all(valid)):
        raise RuntimeError("Cannot compute D4 orientation from invalid square edges")

    theta = np.arctan2(edges[:, 1], edges[:, 0])

    # All four square-edge directions are equivalent modulo 90 degrees.
    z = np.sum(lengths * np.exp(1j * 4.0 * theta))
    if not (math.isfinite(float(z.real)) and math.isfinite(float(z.imag))):
        raise RuntimeError("Non-finite D4 fourth-harmonic orientation")
    if abs(z) < 1e-12:
        raise RuntimeError("Degenerate D4 fourth-harmonic orientation")

    return math.degrees(math.atan2(float(z.imag), float(z.real))) / 4.0


def _apply_d4_orientation_metric(metrics: dict[str, Any]) -> dict[str, Any]:
    """Populate Dataset-A D4 residual from ordered square-corner geometry.

    Both actual-state measurement and candidate prediction expose the same
    ordered-corner representation, so this definition is shared by both
    paths. The inherited v12/v13 supervisor still consumes its legacy C2
    field names, but their values here are genuine D4/modulo-90 residuals.
    """
    try:
        current_quad = metrics["current_ordered_corners_uv"]
        goal_quad = metrics["aligned_goal_ordered_corners_uv"]
    except KeyError as exc:
        raise RuntimeError(
            "Cannot supply D4 residual: ordered current/goal corners are missing"
        ) from exc

    current_theta = d4_quad_orientation_deg(current_quad)
    goal_theta = d4_quad_orientation_deg(goal_quad)

    signed = signed_d4_orientation_error_deg(current_theta, goal_theta)
    absolute = abs(signed)

    metrics.update(
        {
            "d4_orientation_source": "ordered_square_edges_fourth_harmonic",
            "d4_current_edge_orientation_deg": current_theta,
            "d4_goal_edge_orientation_deg": goal_theta,
            "signed_d4_goal_relative_orientation_error_deg": signed,
            "absolute_d4_goal_relative_orientation_error_deg": absolute,
            "orientation_task_symmetry": TASK_SYMMETRY,
            "orientation_equivalence_deg": ORIENTATION_EQUIVALENCE_DEG,
            "legacy_c2_key_semantics": "compatibility_only_d4_modulo_90_error",

            # Frozen v12/v13 API compatibility only.
            "signed_c2_goal_relative_orientation_error_deg": signed,
            "absolute_c2_goal_relative_orientation_error_deg": absolute,
            "absolute_c2_error_deg": absolute,
        }
    )
    return metrics


def install_dataset_a_d4_hooks() -> None:
    """Install only in-memory metric-producer hooks for this A6 process."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    def measure_state_with_d4(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return _apply_d4_orientation_metric(_ORIGINAL_MEASURE_STATE(*args, **kwargs))

    def predict_task_metrics_with_d4(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return _apply_d4_orientation_metric(
            _ORIGINAL_PREDICT_TASK_METRICS(*args, **kwargs)
        )

    def configure_modules_with_dataset_a_object(
        args: argparse.Namespace, metadata: dict[str, Any], output_dir: Path
    ) -> tuple[Any, Any, Any, Any, Any]:
        configured = _ORIGINAL_CONFIGURE_MODULES(args, metadata, output_dir)
        configured[-1].CUBE_PATH = "/World/object_cube"
        return configured

    # All actual-state recaptures enter through h1diag.measure_state; all local
    # candidates enter through core.predict_task_metrics.  Thus the inherited
    # ranking, strict completion, hysteresis, cycle, handoff and safety paths
    # see a real modulo-90 value without a copy of the frozen engine.
    engine.h1diag.measure_state = measure_state_with_d4
    engine.core.predict_task_metrics = predict_task_metrics_with_d4
    engine.configure_modules = configure_modules_with_dataset_a_object
    _HOOKS_INSTALLED = True


def build_dataset_a_compatibility_sample(
    original_sample_dir: Path,
    output_root: Path,
    sample_id: str,
) -> Path:
    """Create a generated B-v12 metadata compatibility view without altering Dataset A."""
    original_meta = json.loads((original_sample_dir / "metadata.json").read_text())

    compat_meta = dict(original_meta)
    compat_meta["object_dimensions_m"] = list(
        dataset_a_initializer.object_dimensions_from_metadata(original_meta)
    )
    # Legacy Dataset-B v12/v13 compatibility only.  Phase-2 keeps its immutable
    # external ID, while the frozen engine requires the historical sample_XXXX
    # ID passed on its CLI and rejects any different metadata sample_id.
    compat_meta["phase2_source_sample_id"] = original_meta.get("sample_id")
    compat_meta["sample_id"] = sample_id

    # Legacy Dataset-B v12/v13 compatibility only.  This is the same
    # authoritative scene used to construct the frozen Phase-2 v5 samples; the
    # source metadata and dataset artifacts are not modified.
    compat_meta["scene_path"] = str(
        THESIS_WS / "isaac/scenes/finalised_scene_workbench_v1.usd"
    )

    task_goal_payload = json.loads(
        dataset_a_initializer.VERIFIED_TASK_GOAL_JSON.read_text()
    )
    compat_meta["tcp_T_camera_optical"] = task_goal_payload[
        "fixed_tcp_T_camera_optical"
    ]

    compat_root = output_root / "_a6_dataset_a_compatibility_inputs"
    compat_sample_dir = compat_root / sample_id
    compat_sample_dir.mkdir(parents=True, exist_ok=True)

    for child in original_sample_dir.iterdir():
        if child.name == "metadata.json":
            continue
        dst = compat_sample_dir / child.name
        if dst.exists() or dst.is_symlink():
            continue
        dst.symlink_to(child.resolve(), target_is_directory=child.is_dir())

    (compat_sample_dir / "metadata.json").write_text(
        json.dumps(compat_meta, indent=2) + "\n"
    )

    return compat_sample_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-id")
    parser.add_argument("--sample-dir", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute-closed-loop", action="store_true")
    parser.add_argument("--max-coarse-steps", type=int, default=100)
    parser.add_argument("--goal-margin-px", type=int, default=10)
    parser.add_argument("--initial-settle-steps", type=int, default=30)
    parser.add_argument("--move-settle-steps", type=int, default=5)
    parser.add_argument("--restore-settle-steps", type=int, default=20)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return args
    if args.sample_id is None:
        parser.error("--sample-id is required unless --self-test is used")
    sample_id = str(args.sample_id).strip()
    if not sample_id.startswith("sample_") or len(sample_id) != 11:
        parser.error("--sample-id must look like sample_0001")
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
        args.sample_dir if args.sample_dir is not None else DATASET_ROOT / sample_id
    ).expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if not args.sample_dir.is_dir():
        raise FileNotFoundError(args.sample_dir)
    if not (args.sample_dir / "metadata.json").is_file():
        raise FileNotFoundError(args.sample_dir / "metadata.json")
    mode = "closed_loop" if args.execute_closed_loop else "prediction_only"
    args.run_output_dir = args.output_root / sample_id / mode
    if args.run_output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.run_output_dir}")

    # Required by the validated v12 engine; A6 deliberately enables none of
    # its historical experimental exceptions.
    args.recovery_candidate_only = False
    args.prediction_consistency_candidate_only = False
    args.c2_yaw_locality_exception_candidate_only = False
    args.c2_yaw_locality_exception_one_step = False
    args.primary_direct_locality_exception_continuous = False
    args.cycle_corner_handoff_experimental = False
    args.cycle_moment_handoff_experimental = False
    return args


def postprocess_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Add A6 provenance without changing inherited execution evidence."""
    summary = frozen_v13.postprocess_summary(summary)
    summary.update(
        {
            "experiment": EXPERIMENT,
            "dataset": "Dataset_A",
            "task_symmetry": TASK_SYMMETRY,
            "orientation_equivalence_deg": ORIENTATION_EQUIVALENCE_DEG,
            "adaptation_source": "frozen Phase-1 Dataset-B v13 configuration",
            "centroid_satisfied_threshold_px": 10.0,
            "area_satisfied_threshold": 0.10,
            "d4_satisfied_threshold_deg": D4_SATISFIED_THRESHOLD_DEG,
            "d4_hold_threshold_deg": D4_HOLD_THRESHOLD_DEG,
            "object_prim": "/World/object_cube",
            "generated_analytical_geometry_goal_is_controller_target": True,
            "recorded_goal_joints_used_as_controller_target": False,
            "recorded_goal_image_features_used_as_controller_target": False,
            "legacy_c2_key_compatibility": {
                "present": True,
                "meaning": "Dataset-A D4/modulo-90 orientation error",
                "not_a_c2_task_error": True,
            },
            "supervisor_decision_order": list(frozen_v13.DECISION_ORDER),
            "terminal_state": summary.get("eventual_final_state_label")
            or summary.get("final_state_label"),
        }
    )
    policy = summary.setdefault("active_residual_policy", {})
    policy.update(
        {
            "orientation_residual_name": "D4_modulo_90_deg",
            "orientation_satisfied_deg": D4_SATISFIED_THRESHOLD_DEG,
            "orientation_hold_deg": D4_HOLD_THRESHOLD_DEG,
            "legacy_c2_fields_are_compatibility_only": True,
        }
    )
    for state in summary.get("states", []):
        state["task_symmetry"] = TASK_SYMMETRY
        state["legacy_c2_key_semantics"] = "compatibility_only_d4_modulo_90_error"
    if summary.get("states"):
        terminal_actual = summary["states"][-1].get("actual_state") or {}
        terminal_pose = terminal_actual.get("pose") or {}
        arm_q = terminal_pose.get("arm_joints_rad")
        full_q = terminal_pose.get("full_articulation_joints")
        if full_q is None:
            full_q = terminal_pose.get("full_joints_rad")

        if arm_q is not None:
            arm_q = np.asarray(arm_q, dtype=float).tolist()
        if full_q is not None:
            full_q = np.asarray(full_q, dtype=float).tolist()

        summary["terminal_actual_arm_q_rad"] = arm_q
        summary["terminal_actual_full_q_rad"] = full_q
    return summary


def run_live(args: argparse.Namespace) -> dict[str, Any]:
    """Run inherited v13 logic with Dataset-A paths and D4 metric producers."""
    original_sample_dir = args.sample_dir

    compat_sample_dir = build_dataset_a_compatibility_sample(
        original_sample_dir=original_sample_dir,
        output_root=args.output_root,
        sample_id=args.sample_id,
    )

    args.sample_dir = compat_sample_dir

    engine.DATASET_ROOT = DATASET_ROOT
    install_dataset_a_d4_hooks()
    frozen_v13.install_v13_policy_hooks()

    try:
        summary = postprocess_summary(engine.run_live(args))
    finally:
        args.sample_dir = original_sample_dir

    summary["dataset_a_original_sample_dir"] = str(original_sample_dir)
    summary["dataset_a_compatibility_sample_dir"] = str(compat_sample_dir)
    summary["dataset_a_metadata_compatibility_fields"] = [
        "sample_id",
        "scene_path",
        "object_dimensions_m",
        "tcp_T_camera_optical",
    ]
    summary["phase2_source_sample_id"] = json.loads(
        (original_sample_dir / "metadata.json").read_text()
    ).get("sample_id")

    engine.write_json(args.run_output_dir / SUMMARY_NAME, summary)
    return summary


def self_test() -> None:
    """Pure arithmetic/schema checks only; no simulator or sample is opened."""
    assert signed_d4_orientation_error_deg(89.0, 0.0) == -1.0
    assert signed_d4_orientation_error_deg(-89.0, 0.0) == 1.0
    assert signed_d4_orientation_error_deg(45.0, 0.0) == -45.0
    current = np.array(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
        dtype=float,
    )
    goal = np.array(
        [[0.0, 0.0], [0.0, 2.0], [-2.0, 2.0], [-2.0, 0.0]],
        dtype=float,
    )
    row = _apply_d4_orientation_metric(
        {
            "current_ordered_corners_uv": current,
            "aligned_goal_ordered_corners_uv": goal,
        }
    )
    assert abs(row["absolute_d4_goal_relative_orientation_error_deg"]) < 1e-9
    assert abs(row["absolute_c2_error_deg"]) < 1e-9
    assert row["legacy_c2_key_semantics"] == "compatibility_only_d4_modulo_90_error"
    assert row["d4_orientation_source"] == "ordered_square_edges_fourth_harmonic"
    print("A6 Dataset-A/D4 adapter self-test: PASS")


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    run_live(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
