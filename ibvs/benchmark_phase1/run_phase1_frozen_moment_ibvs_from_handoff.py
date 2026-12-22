#!/usr/bin/env python3
"""Run frozen Phase-1 moment IBVS from an immutable saved A3 handoff.

Dataset A:
    frozen A2-A moment policy, D4 adapter, 300 updates.
Dataset B:
    frozen historical C2 moment policy, 150 updates.

No geometric initializer is executed here and no controller law is changed.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "ibvs/dataset_A_v2/scripts"
B_SCRIPTS = REPO / "ibvs/dataset_B_fixed_cuboid/scripts"

for p in (REPO, SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ibvs.benchmark_phase1.datasets import normalize_sample

GAIN = 0.06
DAMPING = 0.01
MAX_JOINT_STEP_RAD = 0.008


def install_d4_adapter(convergence: Any):
    patched = []

    for module, name in (
        (
            convergence.one_step,
            "build_analytical_moment_interaction_matrix",
        ),
        (
            convergence.one_step,
            "moment_feature_error",
        ),
        (
            convergence,
            "compute_moment_ibvs_command",
        ),
    ):
        original = getattr(module, name)

        def d4(*args, __original=original, **kwargs):
            kwargs["symmetry"] = "d4"
            return __original(*args, **kwargs)

        setattr(module, name, d4)
        patched.append((module, name, original))

    return patched


def cleanup_heavy_iteration_artifacts(output: Path, summary: dict[str, Any]):
    """Keep observation 0 and best/convergence/final evidence only."""
    import re

    keep = {0}

    for key in (
        "best_iteration_index",
        "best_iteration",
        "convergence_iteration",
    ):
        value = summary.get(key)
        if value is not None:
            try:
                keep.add(int(value))
            except Exception:
                pass

    log = output / "convergence_iteration_log.csv"
    if log.is_file():
        try:
            with log.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                keep.add(int(float(rows[-1]["observation_index"])))
        except Exception:
            pass

    patterns = (
        re.compile(r"^moment_convergence_iter_(\d{3})(?:_|$)"),
        re.compile(r"^iteration_(\d{3})(?:_|$)"),
    )

    removed = 0

    for path in list(output.iterdir()):
        match = None

        for pattern in patterns:
            match = pattern.match(path.name)
            if match:
                break

        if not match:
            continue

        iteration = int(match.group(1))

        if iteration in keep:
            continue

        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()

        removed += 1

    print(
        f"[A5 storage cleanup] keep={sorted(keep)} "
        f"removed_paths={removed}"
    )


def run(args: argparse.Namespace) -> int:
    sample = normalize_sample(args.dataset, args.sample_id)
    selected_json = args.handoff_json.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()

    if not selected_json.is_file():
        raise FileNotFoundError(selected_json)

    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")

    payload = json.loads(selected_json.read_text(encoding="utf-8"))
    raw_q = payload.get("q_candidate_arm_rad")
    if isinstance(raw_q, str):
        raw_q = raw_q.replace(",", " ").split()
    q = np.asarray(raw_q, dtype=float).reshape(-1)

    if q.size != 6 or not np.isfinite(q).all():
        raise ValueError(
            "saved A3 candidate must contain six finite q_candidate_arm_rad"
        )

    convergence = importlib.import_module(
        "run_geometric_selected_then_analytical_moment_ibvs_4d_"
        "convergence_sample_0001_v1"
    )

    if args.dataset == "Dataset_A":
        maximum_updates = 300
        symmetry = "d4"
    else:
        maximum_updates = 150
        symmetry = "c2"

    convergence.SAMPLE_ID = args.sample_id
    convergence.MAX_CONTROLLER_UPDATES = maximum_updates
    convergence.MAX_OBSERVATIONS = maximum_updates + 1
    convergence.HARD_LIMIT_STOP_REASON = (
        f"maximum_{maximum_updates}_updates_reached"
    )
    convergence.MOMENT_GAIN = GAIN
    convergence.MOMENT_DAMPING = DAMPING

    patched = (
        install_d4_adapter(convergence)
        if args.dataset == "Dataset_A"
        else []
    )

    source_sample_dir = Path(sample.metadata_path).parent

    try:
        with tempfile.TemporaryDirectory(
            prefix="phase1_a5_saved_handoff_"
        ) as temp_root:

            sample_dir = source_sample_dir

            # Same Dataset-A runtime geometry adapter used by the frozen
            # Phase-1 A2-A wrapper. Repository metadata remains untouched.
            if args.dataset == "Dataset_A":
                sample_dir = Path(temp_root) / args.sample_id
                sample_dir.mkdir()

                for child in source_sample_dir.iterdir():
                    if child.name != "metadata.json":
                        os.symlink(
                            child,
                            sample_dir / child.name,
                            target_is_directory=child.is_dir(),
                        )

                metadata = json.loads(
                    (source_sample_dir / "metadata.json").read_text()
                )

                metadata["object_dimensions_m"] = sample.object_dimensions_m
                metadata["camera_intrinsics"] = {
                    "fx": 606.32611084,
                    "fy": 606.06768799,
                    "cx": 636.87774658,
                    "cy": 366.11541748,
                    "width": 1280,
                    "height": 720,
                }

                (sample_dir / "metadata.json").write_text(
                    json.dumps(metadata)
                )

            live_args = SimpleNamespace(
                sample_id=args.sample_id,
                sample_dir=sample_dir,
                output_dir=output,
                max_joint_step_rad=MAX_JOINT_STEP_RAD,
                stagnation_window=convergence.STAGNATION_WINDOW_DEFAULT,
                stagnation_relative_improvement=(
                    convergence.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT
                ),
                stagnation_absolute_improvement=(
                    convergence.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT
                ),
            )

            # Dataset B must retain the exact staged-entry command mapping
            # used by the frozen historical 150-update controller.
            if args.dataset == "Dataset_B":
                frozen_b = importlib.import_module(
                    "run_moment_ibvs_4d_all_50_frozen_150_v1"
                )

                convergence.shadow.SAMPLE_ID = args.sample_id

                hooks = frozen_b.staged.StagedRuntimeHooks()
                hooks.install()

                collector = frozen_b.MappingCollector(hooks)
                original_mapping = (
                    convergence.shadow.command_mapping_diagnostics
                )
                convergence.shadow.command_mapping_diagnostics = collector

                try:
                    summary, controller_return_code = (
                        convergence.run_live_convergence(
                            live_args,
                            selected_json,
                        )
                    )
                    summary = frozen_b.staged.augment_summary(
                        live_args,
                        summary,
                    )
                finally:
                    convergence.shadow.command_mapping_diagnostics = (
                        original_mapping
                    )
                    hooks.restore()

            else:
                summary, controller_return_code = (
                    convergence.run_live_convergence(
                        live_args,
                        selected_json,
                    )
                )

        provenance = {
            "architecture": "A5",
            "dataset": args.dataset,
            "sample_id": args.sample_id,
            "source": "saved_immutable_A3_handoff",
            "source_handoff_json": str(selected_json),
            "source_handoff_q": q.tolist(),
            "maximum_controller_updates": maximum_updates,
            "maximum_observations": maximum_updates + 1,
            "gain": GAIN,
            "damping": DAMPING,
            "max_joint_step_rad": MAX_JOINT_STEP_RAD,
            "symmetry": symmetry,
            "dataset_A_D4_adapter": args.dataset == "Dataset_A",
            "raw_start_clipping_bypass": False,
            "controller_return_code": int(controller_return_code),
        }

        (output / "phase1_a5_handoff_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n",
            encoding="utf-8",
        )

        cleanup_heavy_iteration_artifacts(output, summary)

        # Non-convergence is an experimental outcome, not an infrastructure
        # failure. If run_live_convergence returned normally, this adapter
        # itself completed successfully.
        return 0

    finally:
        for module, name, original in reversed(patched):
            setattr(module, name, original)

        geometry = sys.modules.get(
            "run_geometric_selected_then_analytical_corner_ibvs_"
            "geometry_adaptive_goal_v1"
        )
        if geometry is not None:
            geometry.base.simulation_app.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        choices=("Dataset_A", "Dataset_B"),
        required=True,
    )
    p.add_argument("--sample-id", required=True)
    p.add_argument("--handoff-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
