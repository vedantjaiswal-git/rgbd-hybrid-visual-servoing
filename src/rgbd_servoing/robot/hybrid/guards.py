"""Hardware interlocks after frozen selection; never rerank candidates."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load_jacobian_artifact(qdot_path):
    """Resolve the actual referenced diagnostics, refuse absent/invalid evidence."""
    qdot_path = Path(qdot_path).resolve(strict=True)
    qdot = json.loads(qdot_path.read_text())
    name = qdot.get("jacobian_file")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing jacobian_file in command diagnostics")
    path = (qdot_path.parent / name).resolve(strict=True)
    if path.parent != qdot_path.parent:
        raise ValueError("Jacobian artifact must be beside the command artifact")
    jac = json.loads(path.read_text())
    validate_jacobian(jac)
    return jac


def validate_jacobian(jac, condition_max=None):
    matrix = np.asarray(jac.get("matrix"), float)
    if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
        raise ValueError("Missing/nonfinite 6x6 Jacobian diagnostics")
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.sum(singular > 1e-9))
    condition = float(singular[0]/singular[-1]) if rank == 6 else math.inf
    saved_rank, saved_condition = jac.get("rank"), jac.get("condition_number")
    if isinstance(saved_rank, bool) or saved_rank is None or saved_condition is None:
        raise ValueError("Missing Jacobian rank/condition")
    if (not math.isfinite(float(saved_condition)) or not math.isfinite(float(saved_rank))
            or float(saved_rank) != rank):
        raise ValueError("Invalid/inconsistent Jacobian rank/condition")
    if not math.isclose(float(saved_condition), condition, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError("Saved Jacobian condition disagrees with its matrix")
    if rank != 6 or (condition_max is not None and condition > condition_max):
        raise ValueError(f"Physical Jacobian guard failed: rank={rank}, condition={condition}")
    return rank, condition


def observation_guards(observation, condition_max=15.0):
    checks = {}
    q = np.asarray(observation["q"], float)
    checks["six_finite_named_joints"] = q.shape == (6,) and bool(np.isfinite(q).all())
    checks["stationary_capture"] = bool(observation.get("stationary_capture", False))
    checks["color_aligned_depth"] = observation["capture_metadata"].get("depth_saved_type") == "transformed_depth_to_color"
    checks["valid_top_mask"] = bool(np.any(observation["mask"]))
    for key, threshold in (() if observation.get('red_workspace_reference') else (("z50_m", .18), ("z10_m", .16))):
        value = observation["perception"]["selected_component"].get(key)
        checks[key] = value is not None and math.isfinite(float(value)) and float(value) > threshold
    if observation.get('red_workspace_reference'):
        try:
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import validate_observation, plane_depths
            report = validate_observation(observation)
            depths, _ = plane_depths(report, observation['coarse_state']['current_ordered_corners_uv'], observation['intrinsics'])
            checks['measured_workspace_reference_valid'] = True
            checks['workspace_model_z50_above_018'] = float(np.median(depths)) > .18
            checks['workspace_model_minimum_depth_above_016'] = float(np.min(depths)) > .16
        except (ValueError, KeyError, TypeError, OSError, RuntimeError):
            checks['measured_workspace_reference_valid'] = False
    try:
        validate_jacobian(observation["jacobian"], condition_max)
        checks["jacobian_rank_condition_finite"] = True
    except (ValueError, TypeError, np.linalg.LinAlgError):
        checks["jacobian_rank_condition_finite"] = False
    checks["extrinsic_fk_roundtrip"] = bool(observation.get("fk_verified", False))
    # No commissioning 25 px margin here: stage-specific frozen gates apply
    # (>10 predicted coarse / >=0 local) separately inside the frozen policy.
    return {"passed": all(checks.values()), "checks": checks,
            "failed": [k for k, v in checks.items() if not v]}
