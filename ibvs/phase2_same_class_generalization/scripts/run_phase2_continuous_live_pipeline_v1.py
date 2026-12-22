#!/usr/bin/env python3
"""Run Phase-2 A6 and local IBVS in one continuous Isaac session.

Imports that own SimulationApp are confined to the explicit live path.
`--validate-only` is purely static and never imports an Isaac-owning module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / "ibvs/phase2_same_class_generalization"
THIS_DIR = Path(__file__).resolve().parent
SCRIPTS_A = REPO / "ibvs/dataset_A_v2/scripts"
SCRIPTS_B = REPO / "ibvs/dataset_B_fixed_cuboid/scripts"
AUTHORITATIVE_SCENE = REPO / "isaac/scenes/finalised_scene_workbench_v1.usd"
STAGE_RESULT = "phase2_continuous_stage_result.json"
for path in (REPO, THIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import phase2_policy_v1 as policy_lib  # noqa: E402


def _write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def _terminal_q(summary: dict[str, Any]) -> tuple[list[float], list[float] | None]:
    arm = summary.get("terminal_actual_arm_q_rad")
    full = summary.get("terminal_actual_full_q_rad")

    if arm is None and summary.get("states"):
        pose = ((summary["states"][-1].get("actual_state") or {}).get("pose") or {})
        arm = pose.get("arm_joints_rad")

        full = pose.get("full_articulation_joints")
        if full is None:
            full = pose.get("full_joints_rad")

    if arm is not None:
        arm = np.asarray(arm, dtype=float).reshape(-1).tolist()

    if full is not None:
        full = np.asarray(full, dtype=float).reshape(-1).tolist()

    if arm is None or len(arm) != 6:
        raise RuntimeError("A6 summary lacks actual terminal 6-arm q")

    return arm, full


def _compatibility_sample(source: Path, output: Path, internal: str) -> Path:
    target = output / "_phase2_a6_compatibility_inputs" / internal
    target.mkdir(parents=True, exist_ok=False)
    for child in source.iterdir():
        if child.name != "metadata.json":
            os.symlink(child, target / child.name, target_is_directory=child.is_dir())
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    # Legacy Dataset-B A6 compatibility fields derived from the immutable v5
    # sample and its authoritative construction scene.  Source metadata is not
    # modified or copied back.
    metadata["phase2_source_sample_id"] = metadata.get("sample_id")
    metadata["sample_id"] = internal
    metadata["scene_path"] = str(AUTHORITATIVE_SCENE)
    _write(target / "metadata.json", metadata)
    return target


def _a6_args(args: argparse.Namespace, sample_dir: Path, output_root: Path) -> SimpleNamespace:
    namespace = SimpleNamespace(
        sample_id=args.internal_sample_id,
        sample_dir=sample_dir,
        output_root=output_root,
        execute_closed_loop=True,
        max_coarse_steps=args.max_coarse_steps,
        goal_margin_px=args.goal_margin_px,
        initial_settle_steps=args.initial_settle_steps,
        move_settle_steps=args.move_settle_steps,
        restore_settle_steps=args.restore_settle_steps,
        run_output_dir=output_root / args.internal_sample_id / "closed_loop",
        recovery_candidate_only=False,
        prediction_consistency_candidate_only=False,
        c2_yaw_locality_exception_candidate_only=False,
        c2_yaw_locality_exception_one_step=False,
        primary_direct_locality_exception_continuous=False,
        cycle_corner_handoff_experimental=False,
        cycle_moment_handoff_experimental=False,
        preserve_terminal_state=True,
        live_runtime_context={},
    )
    return namespace


def validate_only(args: argparse.Namespace) -> None:
    for path in (
        args.sample_dir / "metadata.json",
        args.policy,
        AUTHORITATIVE_SCENE,
        THIS_DIR / "run_phase2_local_moment_from_endpoint_v1.py",
        SCRIPTS_A / "run_phase1_A6_dataset_A_v13_d4_supervisor.py",
        SCRIPTS_B / "run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    print(json.dumps({
        "valid": True,
        "isaac_imported": False,
        "handoff_mode": "continuous_same_live_session",
        "symmetry": args.symmetry,
        "no_home_restore_between_stages": True,
        "no_endpoint_replay": True,
    }, indent=2))


def run_live(args: argparse.Namespace) -> int:
    for path in (SCRIPTS_A, SCRIPTS_B):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    policy = policy_lib.load_json(args.policy)
    stage_result_path = args.sample_output_dir / STAGE_RESULT
    if stage_result_path.exists():
        raise FileExistsError(stage_result_path)
    a6_root = args.sample_output_dir / "A6_primary"
    runtime: dict[str, Any]
    try:
        print(f"[A6] starting {args.symmetry} coarse supervisor", flush=True)
        if args.symmetry == "D4":
            import run_phase1_A6_dataset_A_v13_d4_supervisor as a6_module

            a6_args = _a6_args(args, args.sample_dir, a6_root)
            a6_summary = a6_module.run_live(a6_args)
        else:
            import run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor as a6_module

            compat = _compatibility_sample(
                args.sample_dir, args.sample_output_dir, args.internal_sample_id,
            )
            a6_args = _a6_args(args, compat, a6_root)
            a6_summary = a6_module.run_live(a6_args)
        runtime = a6_args.live_runtime_context
        a6_summary_path = a6_args.run_output_dir / "closed_loop_initializer_summary.json"
        strict = bool(a6_summary.get("strict_instantaneous_completion_reached"))
        actions = int(
            a6_summary.get("coarse_move_count")
            or len(a6_summary.get("executed_moves") or [])
        )
        stop = str(
            a6_summary.get("eventual_stop_reason")
            or a6_summary.get("stop_reason")
            or ""
        )
        route = policy_lib.route_after_a6({
            "strict_success": strict,
            "coarse_actions_executed": actions,
            "stop_reason": stop,
        }, policy)
        result: dict[str, Any] = {
            "handoff_mode": "continuous_same_live_session",
            "no_home_restore_between_stages": True,
            "no_endpoint_replay": True,
            "a6_summary_path": str(a6_summary_path),
            "a6_strict_success": strict,
            "a6_actions": actions,
            "a6_stop_reason": stop,
            "route": route,
            "local_summary_path": None,
            "local_return_code": None,
            "a3_continuous_handoff": False,
        }
        if route["branch"] == "restore_S0_then_single_A3_recovery":
            print("[A3 ROUTE] restoring frozen S0 before process handoff", flush=True)
            restore = runtime["replay"].settle_to_joint_pose(
                runtime["world"],
                runtime["robot"],
                runtime["q_dataset_initial"],
                f"{args.internal_sample_id}_phase2_restore_S0_before_A3",
                n_fallback_apply=1200,
                n_settle=args.restore_settle_steps,
            )
            runtime["a6_terminal_state_preserved"] = False
            result.update({
                "handoff_mode": "historical_reset_replay_after_A3",
                "no_home_restore_between_stages": False,
                "no_endpoint_replay": False,
                "a3_s0_restoration": restore,
            })
        if route["branch"] == "evaluate_actual_A6_terminal_for_local_entry":
            arm, full = _terminal_q(a6_summary)
            endpoint = args.sample_output_dir / "A6_actual_terminal_endpoint.json"
            _write(endpoint, {
                "actual_settled_arm_q_rad": arm,
                "actual_settled_full_articulation_q_rad": full,
                "source_summary": str(a6_summary_path),
                "endpoint_selection_policy": "actual_A6_terminal_state_only",
                "handoff_mode": "continuous_same_live_session",
            })
            print(f"[LOCAL {args.symmetry}] fresh terminal observation", flush=True)
            import run_phase2_local_moment_from_endpoint_v1 as local_module

            local_output = args.sample_output_dir / "local_after_A6"
            local_args = SimpleNamespace(
                phase2_sample_id=args.phase2_sample_id,
                internal_sample_id=args.internal_sample_id,
                sample_dir=args.sample_dir,
                endpoint_json=endpoint,
                symmetry=args.symmetry,
                policy=args.policy,
                output_dir=local_output,
            )
            local_code = local_module.execute_live(
                local_args, policy, live_runtime_context=runtime,
            )
            result["local_summary_path"] = str(
                local_output / local_module.SUMMARY_NAME
            )
            result["local_return_code"] = int(local_code)
        _write(stage_result_path, result)
        return 0
    finally:
        runtime_candidate = locals().get("runtime")
        if isinstance(runtime_candidate, dict):
            base = runtime_candidate.get("base")
            app = getattr(base, "simulation_app", None)
            if app is not None:
                app.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-sample-id", required=True)
    parser.add_argument("--internal-sample-id", required=True)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--sample-output-dir", type=Path, required=True)
    parser.add_argument("--symmetry", choices=("D4", "C2"), required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--max-coarse-steps", type=int, required=True)
    parser.add_argument("--goal-margin-px", type=int, required=True)
    parser.add_argument("--initial-settle-steps", type=int, required=True)
    parser.add_argument("--move-settle-steps", type=int, required=True)
    parser.add_argument("--restore-settle-steps", type=int, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    for name in ("sample_dir", "sample_output_dir", "policy"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main() -> int:
    args = parse_args()
    if args.validate_only:
        validate_only(args)
        return 0
    return run_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
