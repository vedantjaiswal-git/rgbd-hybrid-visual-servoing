#!/usr/bin/env python3
"""Confidence-weighted damped planar moment IBVS controller."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .moment_ibvs_controller import damped_pseudoinverse
from .moment_visual_features import wrap_orientation_error_deg
from .planar_moment_visual_features_6d import FEATURE_NAMES_6D


def planar_feature_error_6d(
    current: Sequence[float],
    desired: Sequence[float],
    *,
    symmetry: str = "c2",
    orientation_enabled: bool = True,
) -> np.ndarray:
    current_values = np.asarray(current, dtype=float).reshape(6)
    desired_values = np.asarray(desired, dtype=float).reshape(6)
    if not (
        np.all(np.isfinite(current_values))
        and np.all(np.isfinite(desired_values))
    ):
        raise ValueError("Current and desired features must be finite")
    error = current_values - desired_values
    if orientation_enabled:
        error[3] = math.radians(
            wrap_orientation_error_deg(
                math.degrees(current_values[3]),
                math.degrees(desired_values[3]),
                symmetry,
            )
        )
    else:
        error[3] = 0.0
    return error


def compute_planar_moment_ibvs_command_6d(
    current_features: Sequence[float],
    desired_features: Sequence[float],
    interaction: np.ndarray | Mapping[str, Any],
    *,
    symmetry: str = "c2",
    active_feature_mask: Sequence[bool] | None = None,
    confidence_weights: Sequence[float] | None = None,
    feature_weights: Sequence[float] = (1, 1, 1, 1, 1, 1),
    gain: float = 0.5,
    damping: float = 0.01,
) -> dict[str, Any]:
    """Return body camera twist `[vx,vy,vz,wx,wy,wz]`."""
    if isinstance(interaction, Mapping):
        matrix = np.asarray(
            interaction["interaction_matrix"], dtype=float
        ).reshape(6, 6)
        if active_feature_mask is None:
            active_feature_mask = interaction["active_feature_mask"]
        if confidence_weights is None:
            confidence_weights = interaction[
                "feature_confidence_weights"
            ]
    else:
        matrix = np.asarray(interaction, dtype=float).reshape(6, 6)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("interaction matrix must be finite")
    active = np.asarray(
        active_feature_mask
        if active_feature_mask is not None
        else np.ones(6, dtype=bool),
        dtype=bool,
    ).reshape(6)
    confidence = np.asarray(
        confidence_weights
        if confidence_weights is not None
        else np.ones(6),
        dtype=float,
    ).reshape(6)
    weights = np.asarray(feature_weights, dtype=float).reshape(6)
    if (
        not np.all(np.isfinite(confidence))
        or not np.all(np.isfinite(weights))
        or np.any(confidence < 0.0)
        or np.any(weights < 0.0)
    ):
        raise ValueError("Feature confidence/weights must be nonnegative")
    gain = float(gain)
    if not math.isfinite(gain) or gain <= 0.0:
        raise ValueError("gain must be positive and finite")
    orientation_enabled = bool(active[3] and confidence[3] > 0.0)
    error = planar_feature_error_6d(
        current_features,
        desired_features,
        symmetry=symmetry,
        orientation_enabled=orientation_enabled,
    )
    effective_weights = weights * confidence
    effective_weights[~active] = 0.0
    active_indices = np.flatnonzero(effective_weights > 0.0)
    if active_indices.size == 0:
        raise ValueError("No active positive-confidence features")
    sqrt_weights = np.sqrt(effective_weights[active_indices])
    weighted_matrix = (
        sqrt_weights[:, None] * matrix[active_indices]
    )
    weighted_error = sqrt_weights * error[active_indices]
    pseudoinverse, diagnostics = damped_pseudoinverse(
        weighted_matrix, damping=float(damping)
    )
    command = -gain * pseudoinverse @ weighted_error
    derivative = matrix @ command
    energy_derivative = float(
        (effective_weights * error) @ derivative
    )
    return {
        "camera_twist_vx_vy_vz_wx_wy_wz": command,
        "feature_error": error,
        "feature_weights": weights,
        "confidence_weights": confidence,
        "effective_feature_weights": effective_weights,
        "active_feature_mask": active,
        "active_feature_names": [
            FEATURE_NAMES_6D[index] for index in active_indices
        ],
        "active_row_count": int(active_indices.size),
        "weighted_feature_error": weighted_error,
        "weighted_error_norm": float(
            np.linalg.norm(weighted_error)
        ),
        "weighted_interaction_matrix": weighted_matrix,
        "predicted_feature_derivative": derivative,
        "predicted_weighted_energy_derivative": energy_derivative,
        "gain": gain,
        **diagnostics,
    }


__all__ = [
    "compute_planar_moment_ibvs_command_6d",
    "planar_feature_error_6d",
]
