"""Load named frozen function bodies without importing simulator-owning scripts.

This is source reuse, not a rewrite: compile the original AST nodes, retaining
their filenames/line numbers. Only named functions, their same-file helpers,
and resolvable uppercase assignments are loaded. No top-level imports, live
entry points, simulation constructors or experiment jobs execute.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "ibvs/dataset_A_v2/scripts"
B = ROOT / "ibvs/dataset_B_fixed_cuboid/scripts"
P = ROOT / "ibvs/phase2_same_class_generalization"
SOURCES = {
    "a6": A / "run_phase1_A6_dataset_A_v13_d4_supervisor.py",
    "a7": A / "run_phase1_A7_dataset_a_a6_endpoint_corner.py",
    "a8": A / "run_phase1_A8_dataset_a_a6_endpoint_d4_moment.py",
    "engine": B / "run_analytical_goal_closed_loop_initializer_dataset_B_v12_strict_instantaneous_completion_experiment.py",
    "v13": B / "run_analytical_goal_closed_loop_initializer_dataset_B_v13_candidate_supervisor.py",
    "supervisor": B / "utils/v13_candidate_supervisor.py",
    "cycle": B / "utils/v12_cycle_aware_supervisor.py",
    "consistency": B / "utils/v12_prediction_consistency_selector.py",
    "candidate": B / "diagnose_sample_0047_controller_aware_handoff_candidates_v1.py",
    "geometry": B / "diagnose_sample_0014_geometric_handoff_c2_yaw_correction_v1.py",
    "initializer": A / "run_geometric_open_loop_initializer_sample_0001.py",
    "corner": A / "run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py",
    "moment": A / "run_geometric_selected_then_analytical_moment_ibvs_4d_convergence_sample_0001_v1.py",
    "one_step": A / "run_geometric_selected_then_analytical_moment_ibvs_4d_one_step_v1.py",
    "five_step": A / "run_geometric_selected_then_analytical_moment_ibvs_4d_five_step_v1.py",
    "diagnostic30": A / "run_geometric_selected_then_analytical_moment_ibvs_4d_30_step_diagnostic_v1.py",
    "shadow": A / "run_geometric_selected_then_analytical_moment_ibvs_4d_shadow_v1.py",
    "joint_scale": A / "run_decoupled_centroid_area_ibvs_sample_0001_v8_late_plane_normal_control.py",
    "setter": A / "run_learned_coarse_goal_pose_sample_0001.py",
    "d4": A / "utils/d4_edge_moment_ibvs.py",
    "interaction": A / "utils/analytical_moment_interaction_matrix.py",
    "control": A / "utils/moment_ibvs_controller.py",
    "features": A / "utils/moment_visual_features.py",
    "depth": B / "validate_moment_ibvs_on_dataset_B_observations.py",
    "routing": P / "scripts/phase2_policy_v1.py",
    "deployment": P / "configs/phase2_frozen_policy_v1.json",
    "continuous": P / "scripts/run_phase2_continuous_live_pipeline_v1.py",
    "local_entry": P / "scripts/run_phase2_local_moment_from_endpoint_v1.py",
    "goal_reference": A / "run_geometric_selected_then_analytical_corner_ibvs_geometry_adaptive_goal_v1.py",
    "goal_solver": A / "utils/geometry_adaptive_visual_goal.py",
}
MANIFEST = ROOT / "phase3_real_robot/config/frozen_A6_A7_A8_source_manifest.json"


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, set):
        return sorted(serial(v) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(serial(value), indent=2, allow_nan=False) + "\n")


def source_record(path):
    path = Path(path)
    return {"path": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def verify_sources():
    manifest = json.loads(MANIFEST.read_text())
    for key, path in SOURCES.items():
        if manifest["sources"][key] != source_record(path):
            raise RuntimeError(f"Frozen source changed: {key}. Review provenance before running.")
    return manifest


def load(key, names, injected=None, overrides=None):
    """Compile exact source nodes; inject only explicit I/O/dependency namespaces.

    Constants are resolved in original order (and retried for dependencies).
    Overrides are recorded by the caller and only replace calibration, object
    metadata, or wrapper-authoritative runtime values, never policy formulas.
    """
    path = SOURCES[key]
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    selected = set(names)
    if selected - functions.keys():
        raise ValueError(f"Unknown frozen symbols in {key}: {selected-functions.keys()}")
    pending = list(selected)
    while pending:
        name = pending.pop()
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in functions and node.id not in selected:
                    selected.add(node.id)
                    pending.append(node.id)
    namespace = {"np": np, "cv2": cv2, "math": math, "Path": Path,
                 "json": json, "csv": csv, "re": re, "Any": Any,
                 "Callable": Callable, "Mapping": Mapping, "Sequence": Sequence,
                 "SimpleNamespace": SimpleNamespace,
                 "__file__": str(path), "__name__": f"frozen_{key}"}
    namespace.update(injected or {})
    assignments = [n for n in tree.body if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id.isupper()]
    unresolved = list(assignments)
    for _ in range(len(assignments) + 1):
        remaining = []
        for node in unresolved:
            name = node.targets[0].id
            if name in namespace:
                continue
            try:
                namespace[name] = eval(compile(ast.Expression(node.value), str(path), "eval"), namespace)
            except (NameError, AttributeError):
                remaining.append(node)
        if len(remaining) == len(unresolved):
            break
        unresolved = remaining
    namespace.update(overrides or {})
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    body += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    ast.fix_missing_locations(module := ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    module_object = SimpleNamespace(**namespace)
    module_object._globals = namespace
    module_object._source_symbols = {
        n: {"path": str(path.relative_to(ROOT)), "line": functions[n].lineno,
            "end_line": functions[n].end_lineno} for n in sorted(selected)}
    return module_object


def bind(module, name, value):
    """Update both the exported namespace and frozen functions' actual globals."""
    setattr(module, name, value)
    module._globals[name] = value


def numeric_parameter_inventory():
    """Machine-readable source table, including inline numerical conditions.

    Inline literals retain their context instead of inventing parameter names.
    Formula coefficients and reporting literals are explicitly not all guards.
    """
    result = {}
    for key, path in SOURCES.items():
        if path.suffix != ".py":
            continue
        source = path.read_text()
        tree = ast.parse(source)
        lines = source.encode("utf-8").splitlines(keepends=True)
        def segment(node):
            first, last = node.lineno-1, node.end_lineno-1
            if first == last:
                return lines[first][node.col_offset:node.end_col_offset].decode("utf-8")
            return (lines[first][node.col_offset:]+b"".join(lines[first+1:last])
                    +lines[last][:node.end_col_offset]).decode("utf-8")
        named, inline, all_literals, defaults = [], [], [], []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
                all_literals.append(dict(line=node.lineno, column=node.col_offset,
                    value=node.value, context="original source literal; includes formulas, logging and inactive branches"))
            if isinstance(node, ast.FunctionDef):
                positional = node.args.posonlyargs+node.args.args
                pairs = list(zip(positional[len(positional)-len(node.args.defaults):], node.args.defaults))
                pairs += list(zip(node.args.kwonlyargs, node.args.kw_defaults))
                for argument, expression in pairs:
                    if expression is not None:
                        defaults.append(dict(function=node.name, parameter=argument.arg,
                            line=expression.lineno, expression=segment(expression)))
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id.isupper():
                    named.append({"name": target.id, "line": node.lineno,
                                  "expression": segment(node.value)})
            if isinstance(node, (ast.Compare, ast.Call)):
                numbers = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant)
                           and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)]
                if numbers:
                    inline.append({"line": node.lineno, "expression": segment(node),
                                   "numeric_literals": numbers})
        result[key] = {**source_record(path), "named_assignments": named,
                       "inline_numeric_contexts": inline, "function_defaults": defaults,
                       "all_numeric_and_boolean_literals": all_literals}
    return result
