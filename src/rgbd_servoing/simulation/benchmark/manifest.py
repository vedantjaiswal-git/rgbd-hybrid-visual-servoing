"""Build and validate the immutable 8 x 2 x 50 benchmark manifest."""

from __future__ import annotations

# Historical benchmark-manifest tooling. CONTROLLERS preserves the earlier
# registry, including sources not bundled here; it is not the current executable
# entry-point map. See docs/architecture.md for final comparison sources. Complete
# raw campaign inputs are also required to use this historical tooling.

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .constants import ARCHITECTURES, DATASET_ROOTS, OUTPUT_ROOT, REPO_ROOT
from .datasets import normalize_sample

EVIDENCE_MODES = {"HISTORICAL_REAGGREGATION", "FRESH_EXECUTION", "ENDPOINT_REPLAY"}

CONTROLLERS = {
    "A1": "src/rgbd_servoing/simulation/cube/run_direct_initial_ibvs_any_sample_clean.py",
    "A2": "src/rgbd_servoing/simulation/cuboid/moment_campaign.py",
    "A3": "src/rgbd_servoing/simulation/cube/geometric_initializer.py",
    "A4": "src/rgbd_servoing/simulation/cube/adaptive_corner_goal.py",
    "A5": "src/rgbd_servoing/simulation/cuboid/moment_campaign.py",
    "A6": "src/rgbd_servoing/simulation/cuboid/geometric_supervisor.py",
    "A7": "src/rgbd_servoing/simulation/cuboid/run_v13_endpoint_ibvs_validation.py",
    "A8": "src/rgbd_servoing/simulation/cuboid/run_v13_endpoint_ibvs_validation.py",
}


def _sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_state() -> Dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=REPO_ROOT, text=True, check=True, capture_output=True
        ).stdout.strip()
    try:
        commit = run("git", "rev-parse", "HEAD")
        dirty = bool(run("git", "status", "--short"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty_at_manifest_creation": dirty}


def _mode(dataset: str, architecture: str) -> str:
    if architecture in {"A7", "A8"}:
        return "ENDPOINT_REPLAY"
    reusable = {
        ("Dataset_B", "A3"), ("Dataset_B", "A4"),
        ("Dataset_B", "A5"), ("Dataset_B", "A6"),
    }
    # Dataset-A A3 has only partial settled-q provenance and is therefore a
    # fresh-execution cell in the immutable execution manifest.
    return "HISTORICAL_REAGGREGATION" if (dataset, architecture) in reusable else "FRESH_EXECUTION"


def _historical_source(dataset: str, architecture: str, sample_id: str) -> Optional[str]:
    number = sample_id.split("_")[-1]
    mapping = {
        ("Dataset_B", "A3"): f"ibvs/dataset_B_fixed_cuboid/outputs/{sample_id}_geometry_adaptive_goalaware_v1#geometric_start",
        ("Dataset_B", "A4"): f"ibvs/dataset_B_fixed_cuboid/outputs/{sample_id}_geometry_adaptive_goalaware_v1",
        ("Dataset_B", "A5"): f"ibvs/dataset_B_fixed_cuboid/outputs/moment_ibvs_4d_all_50_frozen_150_v1/{sample_id}",
        ("Dataset_B", "A6"): "ibvs/dataset_B_fixed_cuboid/outputs/v13_candidate_full50_canonical_results.csv",
    }
    return mapping.get((dataset, architecture))


def _contextual_historical_source(dataset: str, architecture: str, sample_id: str) -> Optional[str]:
    number = sample_id.split("_")[-1]
    if dataset != "Dataset_A":
        return None
    mapping = {
        "A1": f"ibvs/dataset_A_v2/outputs/direct_initial_ibvs_clean_sample_{number}",
        "A3": f"ibvs/dataset_A_v2/outputs/geometric_open_loop_initializer_sample_{number}",
        "A4": f"ibvs/dataset_A_v2/outputs/sample_{number}_margin_010_full50_margin010_v1",
    }
    return mapping.get(architecture)


def _historical_goal_compatibility(dataset: str, architecture: str) -> str:
    if dataset == "Dataset_B":
        return "ANALYTICAL_GOAL_COMPATIBLE"
    if architecture in {"A1", "A3", "A4"}:
        return "HISTORICAL_GOAL_INCOMPATIBLE"
    if architecture in {"A2", "A5", "A6"}:
        return "NO_COMPATIBLE_POPULATION_EVIDENCE"
    return "BLOCKED_ON_NEW_DATASET_A_A6_ENDPOINT"


def build_manifest() -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    for dataset in ("Dataset_A", "Dataset_B"):
        for architecture, name in ARCHITECTURES.items():
            for index in range(1, 51):
                sample_id = f"sample_{index:04d}"
                sample = normalize_sample(dataset, sample_id)
                controller_rel = CONTROLLERS[architecture]
                controller_path = REPO_ROOT / controller_rel
                mode = _mode(dataset, architecture)
                entries.append({
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "architecture_id": architecture,
                    "architecture_name": name,
                    "dataset_root": sample.dataset_root,
                    "initial_state_source": (
                        "exact_actual_A6_terminal_state_then_fresh_recapture"
                        if mode == "ENDPOINT_REPLAY" else sample.metadata_path
                    ),
                    "object_dimensions_m": sample.object_dimensions_m,
                    "object_prim": sample.object_prim,
                    "camera_calibration_reference": sample.camera_calibration_reference,
                    "symmetry_class": sample.symmetry_class,
                    "goal_definition": "frozen_geometry_adaptive_analytical_projection",
                    "benchmark_goal_source": sample.benchmark_goal_source,
                    "historical_goal_source": sample.historical_goal_source,
                    "historical_goal_compatibility": _historical_goal_compatibility(dataset, architecture),
                    "canonical_historical_source": _historical_source(dataset, architecture, sample_id),
                    "contextual_historical_source_not_benchmark_evidence": _contextual_historical_source(dataset, architecture, sample_id),
                    "evidence_mode": mode,
                    "execution_required": mode != "HISTORICAL_REAGGREGATION",
                    "expected_output_location": str(
                        OUTPUT_ROOT / dataset / architecture / sample_id / "result.json"
                    ),
                    "controller_script": controller_rel,
                    "controller_sha256": _sha256(controller_path),
                    "actual_state_evidence_required": ["settled_arm6_q", "rgb", "depth", "mask"],
                    "predicted_state_substitution_allowed": False,
                })
    return {
        "manifest_schema_version": "phase1-manifest-1.0.0",
        "benchmark_id": "phase1_uniform_8x2_frozen_2026-08-27",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "immutable_after_creation": True,
        "matrix": {"architectures": 8, "datasets": 2, "samples_per_cell": 50, "entries": 800},
        "evidence_modes": sorted(EVIDENCE_MODES),
        "scientific_invariants": {
            "frozen_architecture_ids": list(ARCHITECTURES),
            "predicted_state_never_substitutes_actual_settled_state": True,
            "historical_outputs_are_read_only": True,
        },
        **_git_state(),
        "entries": entries,
    }


def validate_manifest(manifest: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    entries = manifest.get("entries") or []
    if len(entries) != 800:
        errors.append(f"expected 800 entries, found {len(entries)}")
    keys = {(e.get("dataset"), e.get("architecture_id"), e.get("sample_id")) for e in entries}
    if len(keys) != len(entries):
        errors.append("duplicate dataset/architecture/sample key")
    for entry in entries:
        if entry.get("evidence_mode") not in EVIDENCE_MODES:
            errors.append(f"invalid evidence mode for {entry.get('sample_id')}")
        if entry.get("predicted_state_substitution_allowed") is not False:
            errors.append("predicted-state substitution must be false")
    return errors


def write_immutable_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    path = Path(path)
    errors = validate_manifest(manifest)
    if errors:
        raise ValueError("; ".join(errors))
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        errors = validate_manifest(existing)
        if errors:
            raise FileExistsError(f"existing manifest is invalid: {errors}")
        # Creation time is expected to differ between builds. Every scientific
        # field and captured provenance field must otherwise be identical.
        comparable_existing = {k: v for k, v in existing.items() if k != "created_utc"}
        comparable_new = {k: v for k, v in manifest.items() if k != "created_utc"}
        if comparable_existing != comparable_new:
            raise FileExistsError(f"refusing to replace a different immutable manifest: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "manifest.json")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest()
    errors = validate_manifest(manifest)
    if errors:
        raise SystemExit("\n".join(errors))
    existed_before = args.output.exists()
    if not args.validate_only:
        write_immutable_manifest(args.output, manifest)
    print(json.dumps({
        "valid": True,
        "entries": len(manifest["entries"]),
        "output": str(args.output),
        "written": not args.validate_only and not existed_before,
        "existing_immutable_manifest_validated": not args.validate_only and existed_before,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
