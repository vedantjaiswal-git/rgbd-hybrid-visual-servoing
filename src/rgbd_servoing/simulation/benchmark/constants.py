"""Frozen paths and scientific constants for the Phase-1 benchmark."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DATASET_ROOTS = {
    "Dataset_A": REPO_ROOT / "dataset/dataset_A_clean_cuboid_v2",
    "Dataset_B": REPO_ROOT / "dataset/dataset_B_fixed_cuboid_12x5x4",
}
OUTPUT_ROOT = REPO_ROOT / "src/rgbd_servoing/simulation/benchmark/outputs/phase1_uniform_benchmark"

ARCHITECTURES = {
    "A1": "direct_corner_ibvs",
    "A2": "direct_moment_ibvs",
    "A3": "one_shot_analytical_geometry_only",
    "A4": "one_shot_geometry_plus_corner_ibvs",
    "A5": "one_shot_geometry_plus_moment_ibvs",
    "A6": "frozen_v13_closed_loop_geometry",
    "A7": "v13_endpoint_plus_corner_ibvs",
    "A8": "v13_endpoint_plus_moment_ibvs",
}

# Frozen Dataset-B v13 task thresholds. They are intentionally not asserted as
# authoritative for Dataset A.
DATASET_B_COMMON_THRESHOLDS = {
    "centroid_error_px_max": 10.0,
    "area_absolute_percent_max": 10.0,
    "orientation_error_task_deg_max": 5.0,
}

DATASET_A_INTRINSICS = {
    "fx": 606.32611084,
    "fy": 606.06768799,
    "cx": 636.87774658,
    "cy": 366.11541748,
    "width": 1280,
    "height": 720,
}
DATASET_A_OBJECT_DIMENSIONS_M = [0.10, 0.10, 0.10]
