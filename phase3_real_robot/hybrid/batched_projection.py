"""Opt-in offline acceleration of the existing measured-point predictor.

Only the first point-transform assignment is replaced. The remaining frozen
function body, including its geometric checks and exception handlers, is reused
verbatim through the project's established AST source-reuse mechanism. No ROS,
camera, kinematics, controller or motion API is imported here.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap

import numpy as np

PROJECTION_MODES = ('legacy', 'batched')
_HELPER_NAME = '_phase3_batched_selected_points'
_EXPECTED_ASSIGNMENT = ast.parse('''selected_points = np.vstack(
    [initializer.selected_camera_point_from_world(camera_pose, point)
     for point in points_world])''').body[0]
_EXPECTED_POINT_BODY = ast.parse('''
def selected_camera_point_from_world(T_usd_cam, p_usd):
    p_usd = np.asarray(p_usd, dtype=np.float64).reshape(3)
    delta_world = p_usd - T_usd_cam[:3, 3]
    return SELECTED_CAMERA_FLIP @ (T_usd_cam[:3, :3] @ delta_world)
''').body[0].body


def _body_without_docstring(node):
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, (ast.Str, ast.Constant)):
        body = body[1:]
    return body


def _dump(nodes):
    return ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)


def _selected_points(points, pose, initializer, canonical_code):
    def legacy():
        # Retain scalar conversion, iteration order and original exceptions for
        # unusual inputs; do not replace them with new admission rules.
        return np.vstack([initializer.selected_camera_point_from_world(pose, p) for p in points])

    if (type(points) is not np.ndarray or points.dtype != np.float64
            or points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or type(pose) is not np.ndarray or pose.dtype != np.float64 or pose.shape != (4, 4)):
        return legacy()
    point_function = initializer.selected_camera_point_from_world
    if getattr(point_function, '__code__', None) is not canonical_code:
        return legacy()
    namespace = point_function.__globals__
    flip = namespace.get('SELECTED_CAMERA_FLIP')
    if (namespace.get('np') is not np or type(flip) is not np.ndarray
            or flip.shape != (3, 3) or flip.dtype != np.float64
            or not np.isfinite(points).all() or not np.isfinite(pose).all()
            or not np.isfinite(flip).all()
            or np.geterr() != dict(divide='warn', over='warn', under='ignore', invalid='warn')):
        return legacy()
    # Broadcasting keeps the same TWO matmul operations and their operand order
    # as the scalar routine (unlike combining matrices or row-matrix GEMM).
    # On overflow/nonfinite results rerun scalar arithmetic to retain its warnings
    # and exception behavior. Nondefault NumPy error policies always use legacy.
    with np.errstate(all='ignore'):
        transformed = (flip @ (pose[:3, :3] @ (points-pose[:3, 3])[:, :, None]))[:, :, 0]
    if not np.isfinite(transformed).all():
        return legacy()
    return transformed


class _OriginalGlobals(dict):
    """Forward source globals, including deleted/reassigned calibration bindings."""
    def __init__(self, original):
        super().__init__()
        self.original = original

    def __missing__(self, name):
        return self.original[name]


class BatchedProjection:
    """A pure callable; reads the original calibration globals on EVERY call."""
    projection_mode = 'batched'

    def __init__(self, original):
        source = textwrap.dedent(inspect.getsource(original))
        function = ast.parse(source).body[0]
        body = _body_without_docstring(function)
        if (not isinstance(function, ast.FunctionDef) or function.decorator_list
                or ast.dump(body[0], include_attributes=False) != ast.dump(_EXPECTED_ASSIGNMENT, include_attributes=False)):
            raise ValueError('Unsupported legacy projection source; review required before batching')
        point_function = original.__globals__['initializer'].selected_camera_point_from_world
        point_ast = ast.parse(textwrap.dedent(inspect.getsource(point_function))).body[0]
        if _dump(_body_without_docstring(point_ast)) != _dump(_EXPECTED_POINT_BODY):
            raise ValueError('Unsupported scalar camera transform; review required before batching')
        if _HELPER_NAME in original.__globals__:
            raise ValueError('Projection adapter helper name collides with source globals')
        self.original = original
        self.source_sha256 = hashlib.sha256(source.encode()).hexdigest()
        self.original_tail_ast_sha256 = hashlib.sha256(_dump(body[1:]).encode()).hexdigest()
        canonical_code = point_function.__code__
        helper = lambda points, pose, initializer: _selected_points(points, pose, initializer, canonical_code)
        body[0].value = ast.parse(f'{_HELPER_NAME}(points_world, camera_pose, initializer)').body[0].value
        module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), function], type_ignores=[])
        ast.fix_missing_locations(module)
        self._namespace = _OriginalGlobals(original.__globals__)
        self._namespace['__builtins__'] = original.__globals__['__builtins__']
        self._namespace[_HELPER_NAME] = helper
        exec(compile(module, original.__code__.co_filename, 'exec'), self._namespace)
        self._compiled = self._namespace.pop(function.name)
        self.batched_tail_ast_sha256 = hashlib.sha256(_dump(body[1:]).encode()).hexdigest()
        assert self.original_tail_ast_sha256 == self.batched_tail_ast_sha256

    def __call__(self, *args, **kwargs):
        # No observation/pose/result cache: changed intrinsics, point support,
        # calibration bindings and helper functions are visible immediately.
        return self._compiled(*args, **kwargs)


def select_projection(original, mode='legacy'):
    if mode not in PROJECTION_MODES:
        raise ValueError('Unknown validation projection mode')
    return original if mode == 'legacy' else BatchedProjection(original)
