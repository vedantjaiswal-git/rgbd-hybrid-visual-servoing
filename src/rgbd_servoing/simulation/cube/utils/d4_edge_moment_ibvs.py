#!/usr/bin/env python3
"""Pure analytical D4 edge-orientation feature for Dataset-A A8 moment IBVS.

The live row is derived from point interaction matrices; finite differences
appear only in ``--self-test`` as an independent mathematical check.
"""
from __future__ import annotations

import argparse
import math
from typing import Any, Sequence

import numpy as np

ORIENTATION_SOURCE = "ordered_square_edges_fourth_harmonic"
MIN_EDGE_LENGTH = 1e-8
MIN_HARMONIC_MAGNITUDE = 1e-8
ACTIVE_COLUMNS = (0, 1, 2, 5)  # vx, vy, vz, wz


def _quad(value: Any) -> np.ndarray:
    points = np.asarray(value, dtype=float).reshape(4, 2)
    if not np.all(np.isfinite(points)):
        raise ValueError("D4 quad must be finite")
    return points


def point_interaction_matrix_ibvs(x: float, y: float, z: float) -> np.ndarray:
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z) and z > 0.0):
        raise ValueError("point coordinates/depth must be finite and depth positive")
    return np.array([
        [-1.0 / z, 0.0, x / z, x * y, -(1.0 + x * x), y],
        [0.0, -1.0 / z, y / z, 1.0 + y * y, -x * y, -x],
    ], dtype=float)


def harmonic_diagnostics(quad: Any) -> dict[str, Any]:
    points = _quad(quad)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= MIN_EDGE_LENGTH):
        raise ValueError("D4 quad has a nonfinite or degenerate edge")
    phi = np.arctan2(edges[:, 1], edges[:, 0])
    harmonic = np.sum(lengths * np.exp(4j * phi))
    magnitude = float(abs(harmonic))
    if not np.isfinite(magnitude) or magnitude <= MIN_HARMONIC_MAGNITUDE:
        raise ValueError("D4 fourth harmonic is nonfinite or insufficiently nondegenerate")
    return {"orientation_source": ORIENTATION_SOURCE, "edge_lengths": lengths.tolist(),
            "edge_angles_rad": phi.tolist(), "harmonic_real": float(harmonic.real),
            "harmonic_imag": float(harmonic.imag), "harmonic_magnitude": magnitude,
            "valid": True}


def d4_edge_orientation_rad(quad: Any) -> float:
    diag = harmonic_diagnostics(quad)
    return float(math.atan2(diag["harmonic_imag"], diag["harmonic_real"]) / 4.0)


def wrapped_d4_residual_rad(current: float, desired: float) -> float:
    value = float(current) - float(desired)
    if not np.isfinite(value):
        raise ValueError("D4 orientations must be finite")
    return float((value + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0)


def d4_orientation_interaction_row(quad: Any, depths: Sequence[float]) -> np.ndarray:
    """Analytical d theta_D4 / d[vx,vy,vz,wz], retaining l_dot exactly."""
    points = _quad(quad)
    z_values = np.asarray(depths, dtype=float).reshape(4)
    if np.any(~np.isfinite(z_values)) or np.any(z_values <= 0.0):
        raise ValueError("D4 corner depths must be finite and positive")
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths <= MIN_EDGE_LENGTH):
        raise ValueError("D4 quad has a degenerate edge")
    phi = np.arctan2(edges[:, 1], edges[:, 0])
    point_rows = np.stack([
        point_interaction_matrix_ibvs(x, y, z)[:, ACTIVE_COLUMNS]
        for (x, y), z in zip(points, z_values)
    ])
    edge_rows = np.roll(point_rows, -1, axis=0) - point_rows
    z_h = np.sum(lengths * np.exp(4j * phi))
    if abs(z_h) <= MIN_HARMONIC_MAGNITUDE:
        raise ValueError("D4 fourth harmonic is insufficiently nondegenerate")
    z_dot_rows = []
    for edge, length, angle, edge_row in zip(edges, lengths, phi, edge_rows):
        # l_dot = e^T e_dot/l; phi_dot = (e_x e_dot_y-e_y e_dot_x)/l^2.
        l_dot = (edge[0] * edge_row[0] + edge[1] * edge_row[1]) / length
        phi_dot = (edge[0] * edge_row[1] - edge[1] * edge_row[0]) / (length * length)
        z_dot_rows.append(np.exp(4j * angle) * (l_dot + 4j * length * phi_dot))
    z_dot = np.sum(np.asarray(z_dot_rows), axis=0)
    row = 0.25 * np.imag(np.conj(z_h) * z_dot) / (abs(z_h) ** 2)
    row = np.asarray(row, dtype=float).reshape(1, 4)
    if not np.all(np.isfinite(row)):
        raise ValueError("D4 analytical interaction row is nonfinite")
    return row


def a8_feature_vectors(current_moments: dict[str, Any], desired_moments: dict[str, Any], current_quad: Any, desired_quad: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    current = np.array([current_moments["xg"], current_moments["yg"], current_moments["inverse_sqrt_area"], d4_edge_orientation_rad(current_quad)], dtype=float)
    desired = np.array([desired_moments["xg"], desired_moments["yg"], desired_moments["inverse_sqrt_area"], d4_edge_orientation_rad(desired_quad)], dtype=float)
    if not np.all(np.isfinite(current)) or not np.all(np.isfinite(desired)):
        raise ValueError("A8 feature vectors must be finite")
    return current, desired, {"orientation_source": ORIENTATION_SOURCE,
        "current_theta_d4_rad": float(current[3]), "desired_theta_d4_rad": float(desired[3]),
        "residual_theta_d4_rad": wrapped_d4_residual_rad(current[3], desired[3])}


def assemble_a8_interaction_matrix(existing_interaction: Any, d4_row: Any) -> np.ndarray:
    matrix = np.asarray(existing_interaction, dtype=float)
    row = np.asarray(d4_row, dtype=float).reshape(1, 4)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(row)):
        raise ValueError("A8 interactions must be finite 4x4/1x4 arrays")
    result = np.vstack((matrix[:3], row))
    if not np.array_equal(result[:3], matrix[:3]):
        raise AssertionError("A8 changed existing centroid/rho interaction rows")
    return result


def _fd_row(quad: np.ndarray, depths: np.ndarray, h: float = 1e-7) -> np.ndarray:
    rows = []
    for col in range(4):
        velocity = np.zeros(4); velocity[col] = h
        point_dot = np.array([point_interaction_matrix_ibvs(x, y, z)[:, ACTIVE_COLUMNS] @ velocity for (x, y), z in zip(quad, depths)])
        plus = d4_edge_orientation_rad(quad + point_dot)
        minus = d4_edge_orientation_rad(quad - point_dot)
        rows.append(wrapped_d4_residual_rad(plus, minus) / (2.0 * h))
    return np.asarray(rows).reshape(1, 4)


def self_test() -> None:
    quad = np.array([[-.20,-.12],[.23,-.08],[.18,.16],[-.17,.13]], float)
    depths = np.array([.72,.75,.78,.74])
    theta = d4_edge_orientation_rad(quad)
    assert abs(wrapped_d4_residual_rad(d4_edge_orientation_rad(np.roll(quad, 2, axis=0)), theta)) < 1e-12
    assert abs(wrapped_d4_residual_rad(d4_edge_orientation_rad(quad[::-1]), theta)) < 1e-12
    rotation = np.array([[0.,-1.],[1.,0.]])
    assert abs(wrapped_d4_residual_rad(d4_edge_orientation_rad(quad @ rotation.T), theta)) < 1e-12
    assert math.isclose(math.degrees(wrapped_d4_residual_rad(math.radians(-44), math.radians(44))), 2.0, abs_tol=1e-10)
    for invalid in (np.zeros((4,2)), np.array([[np.nan,0],[1,0],[1,1],[0,1]])):
        try: d4_edge_orientation_rad(invalid)
        except ValueError: pass
        else: raise AssertionError("invalid D4 quad accepted")
    max_abs = max_rel = 0.0
    for scale in (.7, 1.0, 1.3):
        q = quad * scale; analytical = d4_orientation_interaction_row(q, depths); numerical = _fd_row(q, depths)
        diff = np.abs(analytical - numerical); max_abs=max(max_abs,float(diff.max())); max_rel=max(max_rel,float((diff / np.maximum(abs(numerical),1e-8)).max()))
    # h=1e-7 central differences: 1e-6 absolute is stringent relative to image-flow scale.
    assert max_abs < 1e-6, (max_abs, max_rel)
    base = np.arange(16., dtype=float).reshape(4,4); assembled=assemble_a8_interaction_matrix(base, analytical)
    assert np.array_equal(base[:3], assembled[:3])
    print(f"D4 A8 utility self-test: PASS max_abs={max_abs:.3e} max_rel={max_rel:.3e}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--self-test",action="store_true"); args=parser.parse_args()
    if not args.self_test: parser.error("--self-test is required for this pure utility")
    self_test()
