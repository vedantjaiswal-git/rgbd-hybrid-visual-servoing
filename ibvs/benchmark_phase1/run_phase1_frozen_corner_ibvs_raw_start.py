#!/usr/bin/env python3
"""Phase-1 A1: frozen Dataset-B corner IBVS directly from metadata S0.

``--validate-only`` is intentionally offline: it imports no Isaac-owning
modules and creates no output directory.  The live path is a thin adapter
around the frozen corner controller; it neither runs nor represents a
geometric initializer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ibvs.benchmark_phase1.constants import OUTPUT_ROOT
from ibvs.benchmark_phase1.datasets import normalize_sample

CORE = REPO / "ibvs/dataset_A_v2/scripts/run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py"
GEOMETRY_DIR = REPO / "ibvs/dataset_A_v2/scripts"
FROZEN_REFERENCE = REPO / "ibvs/dataset_B_fixed_cuboid/outputs/sample_0001_geometry_adaptive_goalaware_v1/summary.json"
RAW_START_GATES = ("ANALYTICAL_CORNER_MAX_CENTER_ERR_PX", "ANALYTICAL_CORNER_MIN_AREA_PX")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_config() -> dict[str, Any]:
    payload = json.loads(FROZEN_REFERENCE.read_text())
    controller = payload["effective_controller"]
    return {
        "goal_margin_px": int(payload["goal_margin_px"]),
        "stop_rmse": float(controller["stop_rmse"]),
        "max_iters": int(controller["max_iters"]),
        "lambda": 0.06,
        "max_joint_step_rad": float(controller["max_joint_step_rad"]),
        "iter_settle_steps": int(controller["iter_settle_steps"]),
        "max_bad_steps": 12,
        "reference": str(FROZEN_REFERENCE),
    }


def output_dir(dataset: str, sample_id: str, run_label: str) -> Path:
    return OUTPUT_ROOT / dataset / "A1" / sample_id / run_label


def plan(args: argparse.Namespace) -> dict[str, Any]:
    sample = normalize_sample(args.dataset, args.sample_id)
    q = np.asarray(sample.initial_robot_state, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("metadata S0 must be six finite arm joints")
    target = output_dir(args.dataset, args.sample_id, args.run_label)
    return {
        "architecture": "A1_direct_raw_start_frozen_corner_ibvs",
        "dataset": args.dataset,
        "sample_id": sample.sample_id,
        "actual_initial_q": q.tolist(),
        "initial_state_source": sample.metadata_path,
        "goal_source": sample.benchmark_goal_source,
        "symmetry_class": sample.symmetry_class,
        "geometric_initialization_executed": False,
        "selected_geometric_candidate_created": False,
        "controller": {
            "source_path": str(CORE),
            "source_symbol": "run_analytical_corner_ibvs_from_alpha",
            "sha256": sha256(CORE),
            "frozen_dataset_b_configuration": frozen_config(),
        },
        "raw_start_gates_bypassed_for_full_a1_rollout": list(RAW_START_GATES),
        "gate_reactivation": "after run_analytical_corner_ibvs_from_alpha returns (finally)",
        "safety_and_validity_gates_retained": [
            "RGB-D/segmentation/quad/depth extraction validity",
            "interaction-matrix rank and numerical checks",
            "frozen gain, Jacobian mapping, joint-step limiter, settling",
            "target convergence, bad-step handling, and best-state restoration",
        ],
        "output_dir": str(target),
        "output_non_overwrite": not target.exists(),
        "provenance": "metadata_S0_plus_runtime_geometry_goal_only",
    }


def configure_live(geometry: Any, args: argparse.Namespace, record: dict[str, Any]) -> tuple[Any, Any, Any, Any, Any]:
    """Configure the frozen modules exactly once, without a geometric stage."""
    sample_dir = Path(record["initial_state_source"]).parent
    metadata = json.loads((sample_dir / "metadata.json").read_text())
    learned, replay, v8, base = geometry.learned, geometry.replay, geometry.v8, geometry.base
    cfg = frozen_config()
    target = Path(record["output_dir"])
    target.mkdir(parents=True, exist_ok=False)
    geometry.SAMPLE_ID = args.sample_id; geometry.SAMPLE_DIR = sample_dir; geometry.OUTPUT_DIR = target; geometry.DEFAULT_OUTPUT_DIR = target
    for module in (learned, replay, v8):
        module.SAMPLE_DIR = sample_dir; module.OUTPUT_DIR = target
    learned.SAMPLE_ID = args.sample_id; learned.DATASET_SAMPLE_DIR = sample_dir
    learned.configure_analytical_corner_object_dimensions(tuple(record_dimensions(metadata, record)))
    v8.num.ARTIFACT_MODE = "full"
    base.METADATA_PATH = sample_dir / "metadata.json"; base.SCENE_USD = Path(metadata["scene_path"]).expanduser().resolve()
    base.ROBOT_PATH = str(metadata.get("robot_path", "/World/ur10")); base.CAMERA_PATH = str(metadata.get("camera_path", "/World/ur10/ee_link/EIH_Camera")); base.CUBE_PATH = str(metadata.get("cube_path", "/World/object_cube")); learned.CAMERA_PRIM_PATH = base.CAMERA_PATH
    learned.ANALYTICAL_CORNER_STOP_RMSE = cfg["stop_rmse"]; learned.ANALYTICAL_CORNER_MAX_ITERS = int(args.max_iters); learned.ANALYTICAL_CORNER_LAMBDA = cfg["lambda"]
    learned.ANALYTICAL_CORNER_MAX_JOINT_STEP_RAD = cfg["max_joint_step_rad"]; learned.ANALYTICAL_CORNER_ITER_SETTLE_STEPS = cfg["iter_settle_steps"]; learned.ANALYTICAL_CORNER_MAX_BAD_STEPS = cfg["max_bad_steps"]
    return metadata, learned, replay, v8, base


def record_dimensions(metadata: dict[str, Any], record: dict[str, Any]) -> list[float]:
    return normalize_sample(record["dataset"], record["sample_id"]).object_dimensions_m


def _controller_rows(table: Any) -> list[dict[str, Any]]:
    if table is None:
        return []

    if isinstance(table, pd.DataFrame):
        return table.to_dict(orient="records")

    if hasattr(table, "to_dict"):
        try:
            rows = table.to_dict(orient="records")
            if isinstance(rows, list):
                return [dict(r) for r in rows]
        except Exception:
            pass

    if isinstance(table, (list, tuple)):
        return [dict(r) for r in table if isinstance(r, dict)]

    return []


def _finite_float(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _row_rmse(row: dict[str, Any]) -> float | None:
    for key in (
        "corner_rmse_norm",
        "analytical_corner_rmse_norm",
        "legacy_corner_rmse_norm",
        "rmse",
        "feature_rmse",
    ):
        if key in row:
            value = _finite_float(row[key])
            if value is not None:
                return value
    return None


def _row_iteration(row: dict[str, Any], fallback: int) -> int:
    for key in ("iteration", "iter", "iteration_index", "iter_idx"):
        if key in row:
            try:
                return int(row[key])
            except (TypeError, ValueError):
                pass
    return int(fallback)


def _write_a1_summary(
    *,
    args: argparse.Namespace,
    record: dict[str, Any],
    output: Path,
    best_q: np.ndarray,
    table: Any,
) -> None:
    rows = _controller_rows(table)
    cfg = frozen_config()
    stop_rmse = float(cfg["stop_rmse"])

    if isinstance(table, pd.DataFrame):
        table.to_csv(output / "controller_trace.csv", index=False)
    elif rows:
        pd.DataFrame(rows).to_csv(output / "controller_trace.csv", index=False)

    rmse_trace = []
    for fallback, row in enumerate(rows):
        rmse = _row_rmse(row)
        if rmse is not None:
            rmse_trace.append((_row_iteration(row, fallback), rmse))

    convergence_iteration = None
    for iteration, rmse in rmse_trace:
        if rmse <= stop_rmse:
            convergence_iteration = int(iteration)
            break

    best_iteration = None
    best_rmse = None
    if rmse_trace:
        best_iteration, best_rmse = min(rmse_trace, key=lambda item: item[1])

    def success_by(limit: int) -> bool:
        return (
            convergence_iteration is not None
            and convergence_iteration < limit
        )

    observed = len(rows)

    if convergence_iteration is not None:
        termination_reason = "native_corner_convergence"
    elif observed >= int(args.max_iters):
        termination_reason = "maximum_evaluation_horizon_reached"
    else:
        termination_reason = "early_controller_or_safety_stop"

    summary = {
        "architecture": "A1",
        "architecture_full": record["architecture"],
        "dataset": record["dataset"],
        "sample_id": record["sample_id"],
        "raw_start": True,
        "max_iterations_evaluation": int(args.max_iters),
        "reporting_checkpoints": [80, 120, 160],
        "controller_native_stop_rmse": stop_rmse,
        "controller_native_converged": convergence_iteration is not None,
        "convergence_iteration": convergence_iteration,
        "success_by_80": success_by(80),
        "success_by_120": success_by(120),
        "success_by_160": success_by(160),
        "controller_rows": observed,
        "best_iteration": best_iteration,
        "best_corner_rmse_norm": best_rmse,
        "termination_reason": termination_reason,
        "initial_joint_state": record["actual_initial_q"],
        "best_q": np.asarray(best_q, dtype=float).tolist(),
        "goal_source": record["goal_source"],
        "goal_record": record.get("goal_record"),
        "symmetry_class": record["symmetry_class"],
        "geometric_initialization_executed": False,
        "selected_geometric_candidate_created": False,
        "raw_start_gate_bypass": {
            "center_error_gate_bypassed": True,
            "minimum_area_gate_bypassed": True,
            "scope": "entire_A1_rollout",
            "actual_joint_step_limiter_retained": True,
        },
        "controller": record["controller"],
        "controller_trace_csv": (
            str(output / "controller_trace.csv") if rows else None
        ),
        "provenance_json": str(
            output / "phase1_raw_start_provenance.json"
        ),
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )


def run_live(args: argparse.Namespace, record: dict[str, Any]) -> int:
    if not record["output_non_overwrite"]:
        raise FileExistsError(f"Refusing to overwrite output: {record['output_dir']}")
    if str(GEOMETRY_DIR) not in sys.path:
        sys.path.insert(0, str(GEOMETRY_DIR))
    geometry = importlib.import_module("run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1")
    metadata, learned, replay, _v8, base = configure_live(geometry, args, record)
    output = Path(record["output_dir"])
    original_limits = {name: getattr(learned, name) for name in RAW_START_GATES}
    q0 = np.asarray(record["actual_initial_q"], dtype=float)
    learned.ANALYTICAL_CORNER_MAX_CENTER_ERR_PX = float("inf")
    learned.ANALYTICAL_CORNER_MIN_AREA_PX = 0.0
    try:
        goal_legacy, _goal_quad, goal_corner, goal_mask, goal_record = geometry.build_geometry_adaptive_goal_reference(
            sample_id=args.sample_id,
            output_dir=output,
            required_margin_px=frozen_config()["goal_margin_px"],
            authoritative_jsonl=geometry.AUTHORITATIVE_TRANSFORMS_JSONL,
            orientation_json=geometry.VERIFIED_TCP_ORIENTATION_JSON,
            metadata=metadata,
        )
        base.open_stage(str(base.SCENE_USD)); world = base.World(stage_units_in_meters=1.0); robot = world.scene.add(base.SingleArticulation(prim_path=base.ROBOT_PATH, name="ur10")); world.reset()
        from pxr import Gf, Usd, UsdGeom
        geometry.configure_runtime_object_geometry(
            stage=world.stage, world=world, Usd=Usd, UsdGeom=UsdGeom, Gf=Gf,
            prim_path=base.CUBE_PATH,
            requested_object_dimensions_m=tuple(record_dimensions(metadata, record)),
        )
        try: robot.initialize()
        except Exception: pass
        base.setup_default_lighting(world.stage); base.set_cube_pose_usd(world.stage, metadata["current_cube_pose"])
        for _ in range(40): world.step(render=True)
        best_q, table = learned.run_analytical_corner_ibvs_from_alpha(
            world, robot, q0, goal_legacy, goal_corner
        )

        print("[A1 wrapper] controller returned; writing run-level artifacts", flush=True)

        record.update({
            "goal_record": goal_record,
            "best_q": np.asarray(best_q).tolist(),
            "controller_rows": len(table),
        })

        provenance_path = output / "phase1_raw_start_provenance.json"
        provenance_path.write_text(json.dumps(record, indent=2))
        _write_a1_summary(
            args=args,
            record=record,
            output=output,
            best_q=np.asarray(best_q),
            table=table,
        )

        print(
            f"[A1 wrapper] wrote {provenance_path} and {output / 'summary.json'}",
            flush=True,
        )
        return 0
    finally:
        for name, value in original_limits.items(): setattr(learned, name, value)
        base.simulation_app.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("Dataset_A", "Dataset_B"), required=True)
    p.add_argument("--sample-id", required=True)
    p.add_argument("--run-label", default="frozen_raw_start_v1")
    p.add_argument(
        "--max-iters",
        type=int,
        default=160,
        help="A1-only raw-start evaluation horizon; controller law remains frozen.",
    )
    p.add_argument("--validate-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args(); record = plan(args)
    if args.validate_only:
        print(json.dumps(record, indent=2)); return 0
    return run_live(args, record)


if __name__ == "__main__":
    raise SystemExit(main())
