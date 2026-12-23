"""Idempotent runtime sizing for the shared USD object prim.

The pure scale helpers are intentionally independent of Isaac Sim so their
idempotence can be tested offline. USD modules are supplied by live callers.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


OBJECT_DIMENSION_TOLERANCE_M = 1e-4


def dimension_vector(values: Iterable[float], label: str) -> np.ndarray:
    vector = np.asarray(tuple(values), dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must contain three finite values: {values}")
    if np.any(vector <= 0.0):
        raise ValueError(f"{label} must be strictly positive: {values}")
    return vector


def infer_authored_base_dimensions(
    measured_world_dimensions_m: Iterable[float],
    current_scale: Iterable[float],
) -> np.ndarray:
    """Infer zero-yaw dimensions at unit object scale."""
    measured = dimension_vector(
        measured_world_dimensions_m,
        "measured_world_dimensions_m",
    )
    scale = np.asarray(tuple(current_scale), dtype=np.float64)
    if scale.shape != (3,) or not np.all(np.isfinite(scale)):
        raise ValueError(f"current_scale must contain three finite values: {current_scale}")
    scale_magnitude = np.abs(scale)
    if np.any(scale_magnitude <= 1e-12):
        raise ValueError(f"current_scale must be nonzero on every axis: {current_scale}")
    return measured / scale_magnitude


def absolute_scale_for_dimensions(
    authored_base_dimensions_m: Iterable[float],
    requested_object_dimensions_m: Iterable[float],
) -> np.ndarray:
    base = dimension_vector(
        authored_base_dimensions_m,
        "authored_base_dimensions_m",
    )
    requested = dimension_vector(
        requested_object_dimensions_m,
        "requested_object_dimensions_m",
    )
    return requested / base


def dimensions_for_scale(
    authored_base_dimensions_m: Iterable[float],
    scale: Iterable[float],
) -> np.ndarray:
    base = dimension_vector(
        authored_base_dimensions_m,
        "authored_base_dimensions_m",
    )
    scale_array = np.asarray(tuple(scale), dtype=np.float64)
    if scale_array.shape != (3,) or not np.all(np.isfinite(scale_array)):
        raise ValueError(f"scale must contain three finite values: {scale}")
    return base * np.abs(scale_array)


def _get_xform_op(xformable, op_type, add_method):
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == op_type:
            return op
    return add_method()


def _set_vec3_op(op, values: np.ndarray, Gf) -> None:
    current = op.Get()
    vec_type = Gf.Vec3f if isinstance(current, Gf.Vec3f) else Gf.Vec3d
    op.Set(vec_type(float(values[0]), float(values[1]), float(values[2])))


def _zero_rotation_ops(xformable, UsdGeom, Gf) -> None:
    scalar_types = {
        UsdGeom.XformOp.TypeRotateX,
        UsdGeom.XformOp.TypeRotateY,
        UsdGeom.XformOp.TypeRotateZ,
    }
    vector_types = {
        UsdGeom.XformOp.TypeRotateXYZ,
        UsdGeom.XformOp.TypeRotateXZY,
        UsdGeom.XformOp.TypeRotateYXZ,
        UsdGeom.XformOp.TypeRotateYZX,
        UsdGeom.XformOp.TypeRotateZXY,
        UsdGeom.XformOp.TypeRotateZYX,
    }
    found = False
    for op in xformable.GetOrderedXformOps():
        op_type = op.GetOpType()
        if op_type in scalar_types:
            op.Set(0.0)
            found = True
        elif op_type in vector_types:
            _set_vec3_op(op, np.zeros(3, dtype=np.float64), Gf)
            found = True
    if not found:
        xformable.AddRotateZOp().Set(0.0)


def _world_aligned_dimensions(stage, prim_path: str, Usd, UsdGeom) -> np.ndarray:
    prim = stage.GetPrimAtPath(prim_path)
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
    )
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    minimum = np.asarray(aligned.GetMin(), dtype=np.float64)
    maximum = np.asarray(aligned.GetMax(), dtype=np.float64)
    return dimension_vector(maximum - minimum, "measured_world_dimensions_m")


def _step_for_geometry_update(world, count: int = 2) -> None:
    for _ in range(count):
        world.step(render=False)


def configure_runtime_object_geometry(
    *,
    stage,
    world,
    Usd,
    UsdGeom,
    Gf,
    prim_path: str,
    requested_object_dimensions_m: Iterable[float],
    tolerance_m: float = OBJECT_DIMENSION_TOLERANCE_M,
) -> dict:
    """Apply metadata dimensions as one absolute, zero-yaw object scale."""
    requested = dimension_vector(
        requested_object_dimensions_m,
        "requested_object_dimensions_m",
    )
    tolerance_m = float(tolerance_m)
    if not np.isfinite(tolerance_m) or tolerance_m <= 0.0:
        raise ValueError(f"tolerance_m must be finite and positive: {tolerance_m}")

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Object prim not found: {prim_path}")
    xformable = UsdGeom.Xformable(prim)
    _zero_rotation_ops(xformable, UsdGeom, Gf)
    scale_op = _get_xform_op(
        xformable,
        UsdGeom.XformOp.TypeScale,
        xformable.AddScaleOp,
    )
    current_scale_value = scale_op.Get()
    current_scale = (
        np.ones(3, dtype=np.float64)
        if current_scale_value is None
        else np.asarray(current_scale_value, dtype=np.float64)
    )

    _step_for_geometry_update(world)
    dimensions_before = _world_aligned_dimensions(stage, prim_path, Usd, UsdGeom)
    authored_base = infer_authored_base_dimensions(
        dimensions_before,
        current_scale,
    )
    applied_scale = absolute_scale_for_dimensions(authored_base, requested)
    _set_vec3_op(scale_op, applied_scale, Gf)

    _step_for_geometry_update(world)
    measured = _world_aligned_dimensions(stage, prim_path, Usd, UsdGeom)
    matches = bool(np.all(np.abs(measured - requested) <= tolerance_m))
    diagnostics = {
        "requested_object_dimensions_m": requested.tolist(),
        "authored_base_dimensions_m": authored_base.tolist(),
        "applied_object_scale": applied_scale.tolist(),
        "measured_world_dimensions_m": measured.tolist(),
        "object_geometry_matches_metadata": matches,
        "object_dimension_tolerance_m": tolerance_m,
    }
    if not matches:
        raise RuntimeError(
            "Runtime object geometry does not match metadata: "
            f"{diagnostics}"
        )
    return diagnostics
