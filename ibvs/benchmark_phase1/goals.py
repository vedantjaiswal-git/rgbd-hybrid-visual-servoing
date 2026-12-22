"""Read-only normalized representation of frozen analytical visual goals."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


def polygon_area(corners: Optional[List[List[float]]]) -> Optional[float]:
    if not corners or len(corners) < 3:
        return None
    return abs(sum(
        float(corners[i][0]) * float(corners[(i + 1) % len(corners)][1])
        - float(corners[(i + 1) % len(corners)][0]) * float(corners[i][1])
        for i in range(len(corners))
    )) / 2.0


@dataclass(frozen=True)
class GoalRecord:
    goal_definition: str
    goal_source: str
    goal_dependency_mode: str
    desired_centroid_px: Optional[List[float]]
    desired_area_px2: Optional[float]
    desired_scale_rho: Optional[float]
    desired_task_orientation_deg: Optional[float]
    desired_top_surface_geometry: Optional[str]
    desired_corners_px: Optional[List[List[float]]]
    desired_moment_representation: Optional[Dict[str, Any]]
    symmetry_class: str
    source_record: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalized_goal_record(
    *,
    dataset: str,
    centroid_px: Optional[List[float]],
    corners_px: Optional[List[List[float]]] = None,
    area_px2: Optional[float] = None,
    orientation_deg: Optional[float] = None,
    moment_representation: Optional[Dict[str, Any]] = None,
    source_record: Optional[str] = None,
) -> GoalRecord:
    """Adapt an existing frozen analytical goal; never solve or alter it here."""
    if area_px2 is None:
        area_px2 = polygon_area(corners_px)
    rho = math.sqrt(float(area_px2)) if area_px2 is not None and area_px2 >= 0 else None
    if dataset == "Dataset_A":
        symmetry, surface = "D4", "square_top_surface"
        goal_source = "ANALYTICAL_RUNTIME_GEOMETRY_D4"
    elif dataset == "Dataset_B":
        symmetry, surface = "C2", "rectangular_top_surface"
        goal_source = "ANALYTICAL_RUNTIME_GEOMETRY_C2"
    else:
        raise ValueError(f"unsupported dataset: {dataset}")
    return GoalRecord(
        goal_definition="frozen_geometry_adaptive_analytical_projection",
        goal_source=goal_source,
        goal_dependency_mode="initial_state_only",
        desired_centroid_px=centroid_px,
        desired_area_px2=area_px2,
        desired_scale_rho=rho,
        desired_task_orientation_deg=orientation_deg,
        desired_top_surface_geometry=surface,
        desired_corners_px=corners_px,
        desired_moment_representation=moment_representation,
        symmetry_class=symmetry,
        source_record=source_record,
    )
