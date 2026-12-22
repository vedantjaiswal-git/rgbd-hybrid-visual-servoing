"""Null-safe aggregation of common Phase-1 records."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from .constants import OUTPUT_ROOT
from .schema import RESULT_COLUMNS, canonical_csv_row, validate_result_record

SUMMARY_METRICS = {
    "moves": "moves",
    "centroid": "centroid_error_px",
    "area": "area_absolute_percent",
    "orientation": "orientation_error_task_deg",
}


def _numbers(records: Sequence[Dict[str, Any]], field: str) -> List[float]:
    values = []
    for record in records:
        value = record.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            values.append(float(value))
    return values


def _boolean_summary(records: Sequence[Dict[str, Any]], field: str) -> Dict[str, Any]:
    available = [r[field] for r in records if isinstance(r.get(field), bool)]
    count = sum(available)
    return {f"{field}_available_n": len(available), f"{field}_count": count,
            f"{field}_rate": count / len(available) if available else None}


def summarize_group(records: Sequence[Dict[str, Any]], identity: Dict[str, Any]) -> Dict[str, Any]:
    row = {**identity, "N": len(records)}
    for field in ("controller_native_success", "common_task_success"):
        row.update(_boolean_summary(records, field))
    operational = [r.get("manual_operational_status") for r in records]
    op_available = [v for v in operational if v not in (None, "", "N/A", "UNREVIEWED")]
    op_success = sum(v in (True, "SUCCESS", "PASS", "SUPPORTED_SUCCESS") for v in op_available)
    row.update(operational_success_available_n=len(op_available), operational_success_count=op_success,
               operational_success_rate=op_success / len(op_available) if op_available else None)
    unsupported = [r.get("termination_class") == "UNSUPPORTED_FAILURE" for r in records]
    safety = [r.get("safe_state") is False for r in records if isinstance(r.get("safe_state"), bool)]
    row.update(
        unsupported_failure_count=sum(unsupported),
        unsupported_failure_rate=sum(unsupported) / len(records) if records else None,
        safety_failure_available_n=len(safety),
        safety_failure_count=sum(safety),
        safety_failure_rate=sum(safety) / len(safety) if safety else None,
    )
    for prefix, field in SUMMARY_METRICS.items():
        values = _numbers(records, field)
        row[f"{prefix}_available_n"] = len(values)
        row[f"{prefix}_mean"] = statistics.fmean(values) if values else None
        row[f"{prefix}_median"] = statistics.median(values) if values else None
        row[f"{prefix}_min"] = min(values) if values else None
        row[f"{prefix}_max"] = max(values) if values else None
    return row


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def aggregate_records(records: Sequence[Dict[str, Any]], output_dir: Path) -> Dict[str, Path]:
    for index, record in enumerate(records):
        errors = validate_result_record(record)
        if errors:
            raise ValueError(f"record {index}: {'; '.join(errors)}")
    ordered = sorted(records, key=lambda r: (r["dataset"], r["architecture_id"], r["sample_id"]))
    per_sample = output_dir / "phase1_per_sample_results.csv"
    _write_csv(per_sample, [canonical_csv_row(r) for r in ordered], RESULT_COLUMNS)
    architecture_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    dataset_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for record in ordered:
        architecture_groups[(record["dataset"], record["architecture_id"])].append(record)
        dataset_groups[record["dataset"]].append(record)
    architecture_rows = [
        summarize_group(group, {"dataset": key[0], "architecture_id": key[1]})
        for key, group in sorted(architecture_groups.items())
    ]
    dataset_rows = [summarize_group(group, {"dataset": key}) for key, group in sorted(dataset_groups.items())]
    architecture_summary = output_dir / "phase1_architecture_summary.csv"
    dataset_summary = output_dir / "phase1_dataset_summary.csv"
    architecture_fields = list(architecture_rows[0]) if architecture_rows else ["dataset", "architecture_id", "N"]
    dataset_fields = list(dataset_rows[0]) if dataset_rows else ["dataset", "N"]
    _write_csv(architecture_summary, architecture_rows, architecture_fields)
    _write_csv(dataset_summary, dataset_rows, dataset_fields)
    secondary_fields = ["dataset", "architecture_id", "sample_id", "corner_rmse_px", "corner_rank",
                        "corner_condition", "moment_error_norm", "rho_error", "weighted_feature_error",
                        "formal_controller_convergence", "strict_geometry_success"]
    secondary = output_dir / "phase1_controller_secondary_metrics.csv"
    _write_csv(secondary, ordered, secondary_fields)
    return {"per_sample": per_sample, "architecture": architecture_summary,
            "dataset": dataset_summary, "secondary": secondary}


def load_records(root: Path) -> List[Dict[str, Any]]:
    records = []
    for path in sorted(Path(root).glob("dataset_*/A*/sample_*/result.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "aggregate")
    args = parser.parse_args()
    paths = aggregate_records(load_records(args.result_root), args.output_dir)
    print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
