#!/usr/bin/env python3
"""Analytical planar six-feature interaction matrix."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .analytical_moment_interaction_matrix import (
    build_analytical_moment_interaction_matrix,
)
from .numerical_planar_moment_interaction_matrix_6d import (
    ACTIVE_DOF_NAMES_6D,
)
from .planar_moment_visual_features_6d import FEATURE_NAMES_6D


def _orientation_row_wx_wy(
    covariance: np.ndarray,
    centroid: np.ndarray,
    *,
    epsilon: float,
) -> tuple[np.ndarray, str]:
    """Local-affine principal-axis derivatives for camera wx and wy.

    Rotational point flow is quadratic. Linearizing its spatial Jacobian at the
    centroid omits third-order central-moment terms; the numerical reference
    quantifies this approximation.
    """
    x, y = (float(value) for value in centroid)
    sxx = float(covariance[0, 0])
    sxy = float(covariance[0, 1])
    syy = float(covariance[1, 1])
    denominator = (sxx - syy) ** 2 + 4.0 * sxy * sxy
    if denominator <= epsilon:
        return np.zeros(2), "second_moment_isotropic"
    jacobians = (
        np.array([[y, x], [0.0, 2.0 * y]], dtype=float),
        np.array([[-2.0 * x, 0.0], [-y, -x]], dtype=float),
    )
    values = np.zeros(2, dtype=float)
    for index, jacobian in enumerate(jacobians):
        covariance_dot = (
            jacobian @ covariance + covariance @ jacobian.T
        )
        sxx_dot = float(covariance_dot[0, 0])
        sxy_dot = float(covariance_dot[0, 1])
        syy_dot = float(covariance_dot[1, 1])
        values[index] = (
            (sxx - syy) * sxy_dot
            - sxy * (sxx_dot - syy_dot)
        ) / denominator
    return values, "local_affine_rotation_approximation"


def _diagnostics(
    matrix: np.ndarray,
    active_mask: np.ndarray,
    confidence: np.ndarray,
    *,
    tolerance: float,
) -> dict[str, Any]:
    active = matrix[active_mask]
    active_confidence = confidence[active_mask]
    weighted = np.sqrt(active_confidence)[:, None] * active
    singular = np.linalg.svd(weighted, compute_uv=False)
    rank = int(np.sum(singular > tolerance))
    condition = (
        float(singular[0] / singular[-1])
        if singular.size and singular[-1] > tolerance
        else math.inf
    )
    return {
        "active_interaction_matrix": active,
        "confidence_weighted_active_matrix": weighted,
        "active_row_count": int(np.count_nonzero(active_mask)),
        "active_rank": rank,
        "active_singular_values": singular,
        "active_condition_number": condition,
    }


def build_analytical_planar_moment_interaction_matrix_6d(
    planar_features: Mapping[str, Any],
    *,
    symmetry: str = "c2",
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    epsilon: float = 1e-12,
    singular_value_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Build ``ds/d[vx,vy,vz,wx,wy,wz]`` for `[xg,yg,rho,theta,A,B]`."""
    moments = planar_features["moment_features"]
    plane = planar_features["plane_fit"]
    if not moments["mask_valid"]:
        raise ValueError("A valid moment mask is required")
    coefficients = plane["inverse_depth_plane"]
    if not plane["plane_features_valid"]:
        raise ValueError(
            "A valid inverse-depth plane is required to build the matrix"
        )
    A, B, C = (
        float(coefficients[key]) for key in ("A", "B", "C")
    )
    reduced = build_analytical_moment_interaction_matrix(
        moments,
        inverse_depth_plane=(A, B, C),
        symmetry=symmetry,
        orientation_mode=orientation_mode,
        orientation_anisotropy_threshold=(
            orientation_anisotropy_threshold
        ),
        epsilon=epsilon,
        singular_value_tolerance=singular_value_tolerance,
    )
    reduced_matrix = np.asarray(
        reduced["interaction_matrix"], dtype=float
    )
    matrix = np.zeros((6, 6), dtype=float)
    matrix[:4, [0, 1, 2, 5]] = reduced_matrix

    centroid = np.asarray(
        moments["centroid_normalized"], dtype=float
    ).reshape(2)
    covariance = np.asarray(
        moments["second_moment_covariance_normalized"], dtype=float
    ).reshape(2, 2)
    x, y = (float(value) for value in centroid)
    sxx = float(covariance[0, 0])
    sxy = float(covariance[0, 1])
    syy = float(covariance[1, 1])
    rho = float(moments["inverse_sqrt_area"])
    ex2 = sxx + x * x
    ey2 = syy + y * y
    exy = sxy + x * y

    matrix[0, 3] = exy
    matrix[0, 4] = -(1.0 + ex2)
    matrix[1, 3] = 1.0 + ey2
    matrix[1, 4] = -exy
    matrix[2, 3] = -1.5 * rho * y
    matrix[2, 4] = 1.5 * rho * x

    orientation_wx_wy, orientation_source = (
        _orientation_row_wx_wy(
            covariance, centroid, epsilon=float(epsilon)
        )
    )
    reliability = float(reduced["orientation_reliability"])
    matrix[3, 3:5] = reliability * orientation_wx_wy

    matrix[4] = [A * A, A * B, A * C, 0.0, -C, B]
    matrix[5] = [A * B, B * B, B * C, C, 0.0, -A]

    active_mask = np.asarray(
        planar_features["feature_validity_mask"], dtype=bool
    ).reshape(6)
    confidence = np.asarray(
        planar_features["feature_confidence_weights"], dtype=float
    ).reshape(6)
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("Analytical planar matrix is non-finite")
    diagnostics = _diagnostics(
        matrix,
        active_mask,
        confidence,
        tolerance=float(singular_value_tolerance),
    )
    suppressed = [
        {
            "feature": FEATURE_NAMES_6D[index],
            "reason": (
                "invalid_feature"
                if not active_mask[index]
                else "zero_confidence"
            ),
        }
        for index in range(6)
        if not active_mask[index] or confidence[index] <= 0.0
    ]
    return {
        "interaction_matrix": matrix,
        "feature_names": list(FEATURE_NAMES_6D),
        "dof_names": list(ACTIVE_DOF_NAMES_6D),
        "active_feature_mask": active_mask,
        "feature_confidence_weights": confidence,
        "active_feature_names": [
            FEATURE_NAMES_6D[index]
            for index in range(6)
            if active_mask[index]
        ],
        "suppressed_features": suppressed,
        "inverse_depth_plane": {"A": A, "B": B, "C": C},
        "orientation_reliability": reliability,
        "orientation_wx_wy_formula_source": orientation_source,
        "row_derivations": {
            "centroid": (
                "area-average standard normalized point interaction "
                "matrix under q=A*x+B*y+C"
            ),
            "rho": (
                "rho_dot=-0.5*rho*mean(image_flow_divergence)"
            ),
            "theta_vx_vy_vz_wz": reduced[
                "orientation_formula_source"
            ],
            "theta_wx_wy": orientation_source,
            "plane_A_B": (
                "exact rigid-plane dynamics h_dot=h*(h^T*v)-omega×h"
            ),
        },
        **diagnostics,
    }


__all__ = [
    "build_analytical_planar_moment_interaction_matrix_6d"
]
