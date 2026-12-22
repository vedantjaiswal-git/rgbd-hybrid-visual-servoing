#!/usr/bin/env python3
"""Analytical reduced interaction matrix for four moment visual features.

The camera convention matches ``numerical_moment_interaction_matrix``:
OpenCV camera coordinates (+x right, +y down, +z forward) and camera body
velocity ``[vx, vy, vz, wz]``. The feature derivative is ``s_dot = L_s v``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .moment_visual_features import wrap_orientation_error_deg
from .numerical_moment_interaction_matrix import (
    ACTIVE_DOF_NAMES,
    FEATURE_NAMES,
    orientation_reliability_from_anisotropy,
)


def _finite_scalar(value: Any, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _parse_inverse_depth_plane(
    *,
    depth_m: float | None,
    inverse_depth_plane: Sequence[float] | Mapping[str, float] | None,
) -> tuple[float, float, float, str]:
    if (depth_m is None) == (inverse_depth_plane is None):
        raise ValueError(
            "Provide exactly one of depth_m or inverse_depth_plane=(A, B, C)"
        )
    if depth_m is not None:
        depth = _finite_scalar(depth_m, "depth_m")
        if depth <= 0.0:
            raise ValueError("depth_m must be strictly positive")
        return 0.0, 0.0, 1.0 / depth, "constant_depth"

    if isinstance(inverse_depth_plane, Mapping):
        coefficients = [
            inverse_depth_plane[key] for key in ("A", "B", "C")
        ]
    else:
        coefficients = list(inverse_depth_plane or ())
    if len(coefficients) != 3:
        raise ValueError("inverse_depth_plane must contain A, B, C")
    A, B, C = (
        _finite_scalar(value, name)
        for value, name in zip(coefficients, ("A", "B", "C"))
    )
    return A, B, C, "inverse_depth_plane"


def _active_matrix_diagnostics(
    matrix: np.ndarray,
    active_feature_mask: np.ndarray,
    *,
    singular_value_tolerance: float,
) -> dict[str, Any]:
    active_matrix = matrix[active_feature_mask, :]
    singular_values = np.linalg.svd(active_matrix, compute_uv=False)
    rank = int(np.sum(singular_values > singular_value_tolerance))
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values.size and singular_values[-1] > singular_value_tolerance
        else math.inf
    )
    full_singular_values = np.linalg.svd(matrix, compute_uv=False)
    return {
        "rank": rank,
        "singular_values": singular_values.tolist(),
        "condition_number": condition_number,
        "active_interaction_matrix": active_matrix.tolist(),
        "full_matrix_rank": int(
            np.sum(full_singular_values > singular_value_tolerance)
        ),
        "full_matrix_singular_values": full_singular_values.tolist(),
    }


def _orientation_row_from_covariance(
    covariance: np.ndarray,
    *,
    x_centroid: float,
    y_centroid: float,
    A: float,
    B: float,
    C: float,
    epsilon: float,
) -> tuple[np.ndarray, str]:
    """Differentiate principal-axis angle through a local affine image flow.

    For constant depth this gives the exact reduced row [0, 0, 0, -1].
    For a slanted inverse-depth plane it is a local-affine approximation:
    finite shapes can additionally depend on third-order moments.
    """
    sxx = float(covariance[0, 0])
    sxy = float(covariance[0, 1])
    syy = float(covariance[1, 1])
    denominator = (sxx - syy) ** 2 + 4.0 * sxy * sxy
    if denominator <= epsilon:
        return np.zeros(4, dtype=float), "second_moment_isotropic"

    q_centroid = A * x_centroid + B * y_centroid + C
    flow_jacobians = (
        np.array([[-A, -B], [0.0, 0.0]], dtype=float),
        np.array([[0.0, 0.0], [-A, -B]], dtype=float),
        np.array(
            [
                [q_centroid + x_centroid * A, x_centroid * B],
                [y_centroid * A, q_centroid + y_centroid * B],
            ],
            dtype=float,
        ),
        np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=float),
    )
    row = np.zeros(4, dtype=float)
    for column, flow_jacobian in enumerate(flow_jacobians):
        covariance_dot = (
            flow_jacobian @ covariance + covariance @ flow_jacobian.T
        )
        sxx_dot = float(covariance_dot[0, 0])
        sxy_dot = float(covariance_dot[0, 1])
        syy_dot = float(covariance_dot[1, 1])
        row[column] = (
            (sxx - syy) * sxy_dot - sxy * (sxx_dot - syy_dot)
        ) / denominator
    source = (
        "exact_constant_depth_second_moment"
        if A == 0.0 and B == 0.0
        else "local_affine_inverse_depth_plane_approximation"
    )
    return row, source


def build_analytical_moment_interaction_matrix(
    moment_features: Mapping[str, Any],
    *,
    depth_m: float | None = None,
    inverse_depth_plane: Sequence[float] | Mapping[str, float] | None = None,
    symmetry: str = "c2",
    orientation_mode: str = "anisotropy",
    orientation_anisotropy_threshold: float = 0.05,
    epsilon: float = 1e-12,
    singular_value_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Build ``ds/d[vx, vy, vz, wz]`` for the reduced moment feature vector.

    ``moment_features`` must be the result of
    :func:`compute_moment_visual_features`; feature extraction is deliberately
    not repeated here.
    """
    if not bool(moment_features.get("mask_valid", False)):
        raise ValueError("moment_features must describe a valid mask")
    epsilon = _finite_scalar(epsilon, "epsilon")
    tolerance = _finite_scalar(
        singular_value_tolerance, "singular_value_tolerance"
    )
    if epsilon <= 0.0 or tolerance <= 0.0:
        raise ValueError("epsilon and singular_value_tolerance must be positive")

    # Validate the symmetry name with the shared wrapping implementation.
    wrap_orientation_error_deg(0.0, 0.0, symmetry)
    A, B, C, depth_model = _parse_inverse_depth_plane(
        depth_m=depth_m,
        inverse_depth_plane=inverse_depth_plane,
    )

    centroid = np.asarray(
        moment_features["centroid_normalized"], dtype=float
    ).reshape(2)
    covariance = np.asarray(
        moment_features["second_moment_covariance_normalized"], dtype=float
    ).reshape(2, 2)
    rho = _finite_scalar(
        moment_features["inverse_sqrt_area"], "inverse_sqrt_area"
    )
    anisotropy = _finite_scalar(moment_features["anisotropy"], "anisotropy")
    if not np.all(np.isfinite(centroid)) or not np.all(np.isfinite(covariance)):
        raise ValueError("Centroid and covariance must be finite")
    if rho <= 0.0:
        raise ValueError("inverse_sqrt_area must be strictly positive")
    covariance = 0.5 * (covariance + covariance.T)
    x_centroid, y_centroid = (float(value) for value in centroid)
    q_centroid = A * x_centroid + B * y_centroid + C
    if q_centroid <= 0.0:
        raise ValueError("Inverse depth at the centroid must be positive")

    sxx = float(covariance[0, 0])
    sxy = float(covariance[0, 1])
    syy = float(covariance[1, 1])
    mean_x_inverse_depth = (
        A * (sxx + x_centroid * x_centroid)
        + B * (sxy + x_centroid * y_centroid)
        + C * x_centroid
    )
    mean_y_inverse_depth = (
        A * (sxy + x_centroid * y_centroid)
        + B * (syy + y_centroid * y_centroid)
        + C * y_centroid
    )

    matrix = np.zeros((4, 4), dtype=float)
    matrix[0] = [
        -q_centroid,
        0.0,
        mean_x_inverse_depth,
        y_centroid,
    ]
    matrix[1] = [
        0.0,
        -q_centroid,
        mean_y_inverse_depth,
        -x_centroid,
    ]
    matrix[2] = [
        0.5 * rho * A,
        0.5 * rho * B,
        -0.5
        * rho
        * (3.0 * A * x_centroid + 3.0 * B * y_centroid + 2.0 * C),
        0.0,
    ]

    reliability = orientation_reliability_from_anisotropy(
        anisotropy,
        mode=orientation_mode,
        threshold=orientation_anisotropy_threshold,
    )
    orientation_row, orientation_formula_source = (
        _orientation_row_from_covariance(
            covariance,
            x_centroid=x_centroid,
            y_centroid=y_centroid,
            A=A,
            B=B,
            C=C,
            epsilon=epsilon,
        )
    )
    matrix[3] = reliability * orientation_row
    orientation_active = bool(reliability > 0.0)
    active_mask = np.array([True, True, True, orientation_active], dtype=bool)
    if not np.all(np.isfinite(matrix)):
        raise RuntimeError("Analytical interaction matrix contains non-finite values")

    diagnostics = _active_matrix_diagnostics(
        matrix,
        active_mask,
        singular_value_tolerance=tolerance,
    )
    return {
        "interaction_matrix": matrix,
        "active_feature_mask": active_mask.tolist(),
        "feature_names": list(FEATURE_NAMES),
        "dof_names": list(ACTIVE_DOF_NAMES),
        "depth_model": depth_model,
        "inverse_depth_plane": {"A": A, "B": B, "C": C},
        "inverse_depth_at_centroid": q_centroid,
        "orientation_mode": str(orientation_mode),
        "orientation_symmetry": str(symmetry),
        "orientation_anisotropy_threshold": float(
            orientation_anisotropy_threshold
        ),
        "orientation_reliability": reliability,
        "orientation_formula_source": orientation_formula_source,
        "centroid_normalized": centroid.tolist(),
        "inverse_sqrt_area": rho,
        "second_moment_covariance_normalized": covariance.tolist(),
        "anisotropy": anisotropy,
        "formula_notes": {
            "centroid": (
                "area-average point-feature flow under inverse depth "
                "1/Z=A*x+B*y+C"
            ),
            "inverse_sqrt_area": (
                "rho_dot=-0.5*rho*(area_dot/area), using image-flow divergence"
            ),
            "orientation": orientation_formula_source,
        },
        **diagnostics,
    }


__all__ = ["build_analytical_moment_interaction_matrix"]
