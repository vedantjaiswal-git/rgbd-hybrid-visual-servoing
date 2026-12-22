#!/usr/bin/env python3
"""Pure offline four-DOF moment-based IBVS control law."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .moment_visual_features import wrap_orientation_error_deg


def moment_feature_error(
    current_features: Sequence[float],
    desired_features: Sequence[float],
    *,
    symmetry: str,
    orientation_enabled: bool = True,
) -> np.ndarray:
    """Return current-minus-desired error with wrapped orientation in radians."""
    current = np.asarray(current_features, dtype=float).reshape(4)
    desired = np.asarray(desired_features, dtype=float).reshape(4)
    if not np.all(np.isfinite(current)) or not np.all(np.isfinite(desired)):
        raise ValueError("Current and desired features must be finite")
    error = current - desired
    if orientation_enabled:
        error[3] = math.radians(
            wrap_orientation_error_deg(
                math.degrees(float(current[3])),
                math.degrees(float(desired[3])),
                symmetry,
            )
        )
    else:
        error[3] = 0.0
    return error


def damped_pseudoinverse(
    matrix: np.ndarray,
    *,
    damping: float,
    singular_value_tolerance: float = 1e-9,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute V diag(s/(s^2+mu^2)) U^T and its diagnostics."""
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2 or not np.all(np.isfinite(array)):
        raise ValueError("Interaction matrix must be a finite 2-D array")
    damping = float(damping)
    if not math.isfinite(damping) or damping < 0.0:
        raise ValueError("Damping must be finite and nonnegative")
    tolerance = float(singular_value_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("singular_value_tolerance must be positive")
    u, singular_values, vt = np.linalg.svd(array, full_matrices=False)
    if damping == 0.0:
        filters = np.array(
            [1.0 / value if value > tolerance else 0.0 for value in singular_values]
        )
    else:
        filters = singular_values / (singular_values * singular_values + damping * damping)
    pseudoinverse = vt.T @ np.diag(filters) @ u.T
    rank = int(np.sum(singular_values > tolerance))
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > tolerance
        else math.inf
    )
    return pseudoinverse, {
        "rank": rank,
        "condition_number": condition_number,
        "singular_values": singular_values.tolist(),
        "damping": damping,
        "damped_inverse_factors": filters.tolist(),
        "singular_value_tolerance": tolerance,
        "rank_deficient": bool(rank < min(array.shape)),
    }


def compute_moment_ibvs_command(
    current_features: Sequence[float],
    desired_features: Sequence[float],
    interaction_matrix: np.ndarray,
    *,
    symmetry: str,
    feature_weights: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    orientation_enabled: bool = True,
    orientation_reliability: float = 1.0,
    gain: float = 0.5,
    damping: float = 0.01,
    embed_six_dof: bool = False,
) -> dict[str, Any]:
    """Return the damped weighted IBVS command [vx, vy, vz, wz]."""
    matrix = np.asarray(interaction_matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("interaction_matrix must be finite with shape (4, 4)")
    weights = np.asarray(feature_weights, dtype=float).reshape(4)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("feature_weights must be finite and nonnegative")
    reliability = float(orientation_reliability)
    if not math.isfinite(reliability) or not 0.0 <= reliability <= 1.0:
        raise ValueError("orientation_reliability must lie in [0, 1]")
    gain = float(gain)
    if not math.isfinite(gain) or gain <= 0.0:
        raise ValueError("gain must be positive and finite")

    error = moment_feature_error(
        current_features,
        desired_features,
        symmetry=symmetry,
        orientation_enabled=orientation_enabled,
    )
    effective_weights = weights.copy()
    if orientation_enabled:
        effective_weights[3] *= reliability
    else:
        effective_weights[3] = 0.0
    sqrt_weights = np.sqrt(effective_weights)
    weighted_matrix = sqrt_weights[:, None] * matrix
    weighted_error = sqrt_weights * error
    pseudoinverse, diagnostics = damped_pseudoinverse(
        weighted_matrix,
        damping=damping,
    )
    command = -gain * (pseudoinverse @ weighted_error)
    embedded = np.array(
        [command[0], command[1], command[2], 0.0, 0.0, command[3]],
        dtype=float,
    )
    return {
        "camera_velocity_vx_vy_vz_wz": command.tolist(),
        "camera_twist_vx_vy_vz_wx_wy_wz": (
            embedded.tolist() if embed_six_dof else None
        ),
        "feature_error": error.tolist(),
        "weighted_feature_error": weighted_error.tolist(),
        "weighted_error_norm": float(np.linalg.norm(weighted_error)),
        "feature_weights": weights.tolist(),
        "effective_feature_weights": effective_weights.tolist(),
        "orientation_enabled": bool(orientation_enabled),
        "orientation_reliability": reliability,
        "gain": gain,
        "weighted_interaction_matrix": weighted_matrix.tolist(),
        **diagnostics,
    }


__all__ = [
    "compute_moment_ibvs_command",
    "damped_pseudoinverse",
    "moment_feature_error",
]
