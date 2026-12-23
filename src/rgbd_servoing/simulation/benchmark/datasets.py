"""Read-only adapters for the two frozen dataset metadata layouts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .constants import (
    DATASET_A_INTRINSICS,
    DATASET_A_OBJECT_DIMENSIONS_M,
    DATASET_ROOTS,
)


@dataclass(frozen=True)
class NormalizedSample:
    dataset: str
    sample_id: str
    dataset_root: str
    metadata_path: str
    initial_robot_state: List[float]
    object_dimensions_m: List[float]
    object_prim: str
    object_pose: Dict[str, Any]
    camera_prim: str
    camera_calibration: Dict[str, Any]
    camera_calibration_reference: str
    current_rgb: Optional[str]
    current_depth: Optional[str]
    current_mask: Optional[str]
    symmetry_class: str
    task_semantics: Dict[str, Any]
    dataset_goal_metadata: Optional[Dict[str, Any]]
    benchmark_goal_source: str
    historical_goal_source: Optional[str]
    historical_goal_metadata: Optional[Dict[str, Any]]
    exact_source_pairing: Optional[bool]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _path(value: Any) -> Optional[str]:
    return str(value) if value not in (None, "") else None


def normalize_dataset_a(sample_id: str, root: Optional[Path] = None) -> NormalizedSample:
    root = Path(root or DATASET_ROOTS["Dataset_A"]).resolve()
    metadata_path = root / sample_id / "metadata.json"
    data = _read_json(metadata_path)
    features = data.get("current_features") or {}
    sample_dir = metadata_path.parent
    return NormalizedSample(
        dataset="Dataset_A",
        sample_id=data.get("sample_id", sample_id),
        dataset_root=str(root),
        metadata_path=str(metadata_path),
        initial_robot_state=[float(v) for v in data["current_joints"][:6]],
        object_dimensions_m=list(DATASET_A_OBJECT_DIMENSIONS_M),
        object_prim=data.get("cube_path", "/World/object_cube"),
        object_pose=data.get("current_cube_pose") or data.get("current_object_pose") or {},
        camera_prim=data.get("camera_path", "/World/ur10/ee_link/EIH_Camera"),
        camera_calibration=dict(DATASET_A_INTRINSICS),
        camera_calibration_reference=(
            "frozen Dataset-A camera model; also recorded in "
            "ibvs/dataset_A_v2/outputs/task_coupled_visual_pregrasp_goal_evaluation/"
            "preferred_task_and_visual_goal.json"
        ),
        current_rgb=_path(features.get("rgb_path") or sample_dir / "current_rgb.png"),
        current_depth=_path(features.get("depth_path") or sample_dir / "current_depth.npy"),
        current_mask=_path(sample_dir / "current_mask.png") if (sample_dir / "current_mask.png").exists() else None,
        symmetry_class="D4",
        task_semantics={
            "object": "cube",
            "top_surface": "square",
            "orientation_period_deg": 90.0,
            "physical_rotation_equivalence": "C4",
            "corner_correspondence_group": "D4",
            "orientation_task_applicability": "APPLICABLE_MODULO_90_NOT_UNIQUE",
            "common_success_threshold_status": "PROVISIONAL_THRESHOLDS_UNAPPROVED",
        },
        dataset_goal_metadata={
            "goal_source": "ANALYTICAL_RUNTIME_GEOMETRY_D4",
            "goal_dependency_mode": "runtime_geometry_calibration_and_task_only",
        },
        benchmark_goal_source="ANALYTICAL_RUNTIME_GEOMETRY_D4",
        historical_goal_source="HISTORICAL_RECORDED_GOAL",
        historical_goal_metadata={
            "goal_features": data.get("goal_features"),
            "goal_joints_available": isinstance(data.get("goal_joints"), list),
            "goal_rgb": str(sample_dir / "goal_rgb.png"),
            "goal_depth": str(sample_dir / "goal_depth.npy"),
            "context_only_not_benchmark_input": True,
        },
        exact_source_pairing=None,
    )


def normalize_dataset_b(sample_id: str, root: Optional[Path] = None) -> NormalizedSample:
    root = Path(root or DATASET_ROOTS["Dataset_B"]).resolve()
    dataset_meta_path = root / "dataset_metadata.json"
    metadata_path = root / sample_id / "metadata.json"
    common = _read_json(dataset_meta_path)
    data = _read_json(metadata_path)
    features = data.get("current_features") or {}
    sample_dir = metadata_path.parent
    placement = data.get("placement_adjustment") or {}
    calibration = data.get("camera_intrinsics") or common["camera_intrinsics"]
    calibration = dict(calibration)
    calibration["tcp_T_camera_optical"] = data.get("tcp_T_camera_optical") or common.get("tcp_T_camera_optical")
    return NormalizedSample(
        dataset="Dataset_B",
        sample_id=data.get("sample_id", sample_id),
        dataset_root=str(root),
        metadata_path=str(metadata_path),
        initial_robot_state=[float(v) for v in (data.get("current_joints_arm6") or data["current_joints"])[:6]],
        object_dimensions_m=[float(v) for v in (data.get("object_dimensions_m") or common["object_dimensions_m"])],
        object_prim=data.get("object_path") or common.get("object_path", "/World/object_cube"),
        object_pose=data.get("current_object_pose") or data.get("current_cube_pose") or {},
        camera_prim=data.get("camera_path") or common["camera_path"],
        camera_calibration=calibration,
        camera_calibration_reference=str(dataset_meta_path),
        current_rgb=_path(features.get("rgb_path") or sample_dir / "current_rgb.png"),
        current_depth=_path(features.get("depth_path") or sample_dir / "current_depth.npy"),
        current_mask=_path(sample_dir / "current_mask.png") if (sample_dir / "current_mask.png").exists() else None,
        symmetry_class="C2",
        task_semantics={
            "object": "rectangular_cuboid",
            "top_surface": "rectangle",
            "orientation_period_deg": 180.0,
            "orientation_task_applicability": "APPLICABLE",
            "common_success_threshold_status": "AUTHORITATIVE_FROZEN_V13",
        },
        dataset_goal_metadata={
            "goal_source": data.get("goal_source", common.get("goal_source")),
            "goal_dependency_mode": data.get("goal_dependency_mode", common.get("goal_dependency_mode")),
        },
        benchmark_goal_source="ANALYTICAL_RUNTIME_GEOMETRY_C2",
        historical_goal_source=None,
        historical_goal_metadata=None,
        exact_source_pairing=placement.get("exact_reuse"),
    )


def normalize_sample(dataset: str, sample_id: str, root: Optional[Path] = None) -> NormalizedSample:
    if dataset == "Dataset_A":
        return normalize_dataset_a(sample_id, root)
    if dataset == "Dataset_B":
        return normalize_dataset_b(sample_id, root)
    raise ValueError(f"unsupported dataset: {dataset}")
