#!/usr/bin/env python3
"""Current saved-snapshot D4 row comparison, ending at offline EE-frame twists.

Frozen helper bodies are reused without importing their simulator-bearing
legacy module. Only the corrected fourth row and independent projection check
are new mathematical implementations. Existing output directories are refused.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from ibvs.benchmark_phase1.analytical_goal import _goal_mask
from ibvs.benchmark_phase1.constants import DATASET_A_INTRINSICS
from ibvs.dataset_A_v2.scripts.utils import d4_edge_moment_ibvs as d4
from ibvs.dataset_A_v2.scripts.utils.analytical_moment_interaction_matrix import (
    build_analytical_moment_interaction_matrix,
)
from ibvs.dataset_A_v2.scripts.utils.moment_ibvs_controller import (
    compute_moment_ibvs_command, moment_feature_error,
)
from ibvs.dataset_A_v2.scripts.utils.moment_visual_features import compute_moment_visual_features
from ibvs.dataset_B_fixed_cuboid.scripts.validate_moment_ibvs_on_dataset_B_observations import (
    ORIENTATION_ANISOTROPY_THRESHOLD, fit_inverse_depth_plane,
)
from phase3_real_robot.adapters.transforms.real_camera_transform import (
    DEFAULT_CONFIG, adjoint, camera_twist_to_ee, invert_transform,
    load_ee_T_camera_optical,
)

SNAPSHOT = ROOT / "data/phase3_2026-10-01/shadow_reference"
EXPECTED = {"rgb": SNAPSHOT / "rgb.png", "depth": SNAPSHOT / "depth.npy",
            "mask": SNAPSHOT / "perception/top_surface_mask.png",
            "perception_summary": SNAPSHOT / "perception/summary.json",
            "goal": ROOT / "data/phase3_2026-10-01/real_80mm_d4_goal_candidate/goal_candidate.json",
            "extrinsic": DEFAULT_CONFIG}
LEGACY = ROOT / "ibvs/dataset_A_v2/scripts/run_learned_alpha075_then_analytical_corner_ibvs_sample_0001.py"
AUDITS = [ROOT / "progress_updates" / name for name in (
    "2026-10-01_D4_coordinate_consistency_resolution.md",
    "2026-10-01_FZT9_full_D4_goal_recovery_audit.md",
    "2026-10-01_real_80mm_D4_goal_generation_audit.md",
)]
GAIN, DAMPING = .06, .01
FLAGS = {"shadow_only": True, "command_published": False, "robot_motion": False,
         "ready_for_robot_motion": False}


def read_json(path):
    return json.loads(Path(path).read_text())


def evidence(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, np.generic):
        return serial(value.item())
    if isinstance(value, dict):
        return {key: serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "Infinity" if value == math.inf else "-Infinity" if value == -math.inf else "NaN"
    return value


def safe_frozen_helpers(dimensions):
    """Compile exact whitelisted AST bodies, never the legacy module/imports."""
    def numpy_internal_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split('.')[0] != "numpy":
            raise ImportError(f"Unexpected isolated-helper import: {name}")
        return __import__(name, globals, locals, fromlist, level)

    source = LEGACY.read_text()
    tree = ast.parse(source, filename=str(LEGACY))
    names = ("order_points_clockwise_ibvs", "configure_analytical_corner_object_dimensions",
             "object_top_symmetry_ibvs", "corner_permutation_specs_ibvs",
             "normalize_uv_points_ibvs", "corner_rmse_norm_uv_ibvs",
             "align_goal_quad_to_current_ibvs", "extract_quad_from_mask_ibvs",
             "sample_depth_at_uv_ibvs")
    constants = ("CAMERA_FX", "CAMERA_FY", "CAMERA_CX", "CAMERA_CY",
                 "ANALYTICAL_CORNER_MIN_DEPTH", "ANALYTICAL_CORNER_MAX_DEPTH",
                 "ANALYTICAL_CORNER_DEPTH_INWARD_FRACTION", "ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX",
                 "ANALYTICAL_CORNER_DEPTH_MIN_VALID_PIXELS", "ANALYTICAL_CORNER_DEPTH_OUTLIER_THRESHOLD_M",
                 "ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M", "ANALYTICAL_CORNER_SQUARE_DIMENSION_TOLERANCE_M",
                 "ANALYTICAL_CORNER_LAST_ALIGNMENT_DIAGNOSTICS")
    namespace = {"np": np, "cv2": cv2, "__builtins__": {
        "float": float, "int": int, "bool": bool, "tuple": tuple, "list": list,
        "dict": dict, "len": len, "all": all, "max": max, "min": min,
        "abs": abs, "range": range, "enumerate": enumerate, "round": round,
        "ValueError": ValueError, "RuntimeError": RuntimeError,
        "__import__": numpy_internal_import,
    }}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in constants:
                namespace[name] = ast.literal_eval(node.value)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if set(constants) - namespace.keys() or set(names) - functions.keys():
        raise ValueError("Missing frozen helper/constant; no replacement allowed")
    selected = [functions[name] for name in names]
    for node in selected:
        if node.decorator_list or any(isinstance(part, (ast.Import, ast.ImportFrom)) for part in ast.walk(node)):
            raise ValueError("Unexpected helper import/decorator; offline extraction refused")
    isolated = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(isolated, str(LEGACY), "exec"), namespace)
    namespace["configure_analytical_corner_object_dimensions"](dimensions)
    provenance = {**evidence(LEGACY), "mode": "exact_whitelisted_AST_definitions_no_legacy_module_import",
                  "functions": [{"name": name, "line": functions[name].lineno,
                                 "AST_sha256": hashlib.sha256(ast.dump(functions[name]).encode()).hexdigest()}
                                for name in names],
                  "constants": {name: namespace[name] for name in constants},
                  "runtime_dimensions_m": dimensions}
    return namespace, provenance


def corrected_pixel_row(quad, depths, intrinsics):
    """Derivative of the frozen pixel-edge harmonic through pinhole pixel flow."""
    points = np.asarray(quad, float).reshape(4, 2)
    diag = d4.harmonic_diagnostics(points)
    normalized = (points - [intrinsics["cx"], intrinsics["cy"]]) / [intrinsics["fx"], intrinsics["fy"]]
    scale = np.diag([intrinsics["fx"], intrinsics["fy"]])
    point_rows = np.stack([scale @ d4.point_interaction_matrix_ibvs(x, y, z)[:, d4.ACTIVE_COLUMNS]
                           for (x, y), z in zip(normalized, depths)])
    edges = np.roll(points, -1, axis=0) - points
    edge_rows = np.roll(point_rows, -1, axis=0) - point_rows
    lengths = np.asarray(diag["edge_lengths"])
    angles = np.asarray(diag["edge_angles_rad"])
    length_dot = np.einsum("ij,ijk->ik", edges, edge_rows) / lengths[:, None]
    angle_dot = (edges[:, 0, None] * edge_rows[:, 1, :] - edges[:, 1, None] * edge_rows[:, 0, :]) / lengths[:, None]**2
    harmonic = complex(diag["harmonic_real"], diag["harmonic_imag"])
    harmonic_dot = np.sum(np.exp(4j * angles)[:, None] * (length_dot + 4j * lengths[:, None] * angle_dot), axis=0)
    row = (.25 * np.imag(np.conj(harmonic) * harmonic_dot) / abs(harmonic)**2).reshape(1, 4)
    if not np.all(np.isfinite(row)):
        raise ValueError("Nonfinite corrected row")
    return row, {"normalized_corner_coordinates": normalized, "pixel_flow_rows": point_rows,
                 "formula": "diag(fx,fy)*L_point((u-cx)/fx,(v-cy)/fy,Z), then exact pixel-edge harmonic derivative"}


def projection_finite_difference(quad, depths, intrinsics, frozen_row, corrected_row):
    """Independent fixed-3D-point camera pose perturbation and reprojection."""
    points = np.asarray(quad, float).reshape(4, 2)
    xy = (points - [intrinsics["cx"], intrinsics["cy"]]) / [intrinsics["fx"], intrinsics["fy"]]
    xyz = np.column_stack((xy * np.asarray(depths)[:, None], depths))

    def theta_after_camera_increment(column, increment):
        transformed = xyz.copy()
        if column < 3:
            transformed[:, column] -= increment
        else:
            c, s = math.cos(increment), math.sin(increment)
            # Row-vector P @ R equals column-vector R.T @ P: moving camera.
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            transformed = xyz @ rotation
        if np.any(transformed[:, 2] <= 0):
            raise ValueError("Finite-difference point behind camera")
        uv = transformed[:, :2] / transformed[:, 2, None] * [intrinsics["fx"], intrinsics["fy"]] + [intrinsics["cx"], intrinsics["cy"]]
        return d4.d4_edge_orientation_rad(uv)

    sweeps = []
    for step in (1e-5, 1e-6, 1e-7):
        derivative = np.array([d4.wrapped_d4_residual_rad(theta_after_camera_increment(i, step),
                                                        theta_after_camera_increment(i, -step)) / (2 * step)
                               for i in range(4)])
        sweeps.append({"translation_step_m": step, "yaw_step_rad": step,
                       "numerical_fourth_row": derivative,
                       "frozen_minus_numerical": frozen_row.reshape(4) - derivative,
                       "corrected_minus_numerical": corrected_row.reshape(4) - derivative})
    main = sweeps[1]
    if not np.allclose(main["numerical_fourth_row"], corrected_row.reshape(4), atol=1e-7, rtol=1e-6):
        raise ValueError("Corrected row does not match independent projection derivative")
    return {"method": "central difference of exact rigid-camera translation/yaw with stationary backprojected 3D corners",
            "derivative_units": ["rad/m", "rad/m", "rad/m", "rad/rad"],
            "virtual_corner_points_optical_m": xyz, "primary": main, "step_sweep": sweeps,
            "max_abs_frozen_residual": float(max(abs(main["frozen_minus_numerical"]))),
            "max_abs_corrected_residual": float(max(abs(main["corrected_minus_numerical"]))),
            "corrected_check_passed": True,
            "scope": "local virtual-corner model with inward sampled depths; not resegmentation/refitted-minAreaRect sensitivity, measured boundary depths, or real closed-loop validation"}


def relative_changes(difference, baseline):
    return [float(delta / abs(value)) if value != 0 else None for delta, value in zip(difference, baseline)]


def branch(matrix, current, desired, transform):
    command = compute_moment_ibvs_command(current, desired, matrix, symmetry="d4",
                                         orientation_enabled=True, orientation_reliability=1.,
                                         gain=GAIN, damping=DAMPING, embed_six_dof=True)
    twist = np.asarray(command["camera_twist_vx_vy_vz_wx_wy_wz"])
    ee_twist = camera_twist_to_ee(twist, transform)
    if not np.allclose(adjoint(invert_transform(transform)) @ ee_twist, twist, atol=1e-12, rtol=1e-12):
        raise ValueError("Camera/EE adjoint round trip failed")
    return {"matrix": matrix, "fourth_row": matrix[3], "shape": list(matrix.shape),
            "rank": command["rank"], "singular_values": command["singular_values"],
            "condition_number": command["condition_number"], "gain": GAIN, "damping": DAMPING,
            "inverse_method": "frozen SVD: V diag(s/(s^2+0.01^2)) U^T; rank tolerance 1e-9",
            "camera_twist_4": command["camera_velocity_vx_vy_vz_wz"], "camera_twist_6": twist,
            "ee_twist_6": ee_twist, "controller_record": command,
            "camera_clipping_before_mapping": None}


def terminal_summary(summary):
    frozen = summary["FROZEN_ACCEPTED_D4"]
    corrected = summary["CHAIN_RULE_CORRECTED_D4"]
    fields = [("INPUT SNAPSHOT", {name: item["path"] for name, item in summary["inputs"].items()}),
              ("CURRENT D4 FEATURES", summary["current"]), ("DESIRED D4 FEATURES", summary["desired"]),
              ("D4 ERROR", summary["error"]),
              ("FROZEN FOURTH ROW", frozen["fourth_row"]), ("CORRECTED FOURTH ROW", corrected["fourth_row"]),
              ("FROZEN MATRIX", frozen["matrix"]), ("CORRECTED MATRIX", corrected["matrix"]),
              ("FROZEN SINGULAR VALUES / RANK / CONDITION", [frozen["singular_values"], frozen["rank"], frozen["condition_number"]]),
              ("CORRECTED SINGULAR VALUES / RANK / CONDITION", [corrected["singular_values"], corrected["rank"], corrected["condition_number"]]),
              ("FROZEN CAMERA TWIST", frozen["camera_twist_6"]), ("CORRECTED CAMERA TWIST", corrected["camera_twist_6"]),
              ("FROZEN EE TWIST", frozen["ee_twist_6"]), ("CORRECTED EE TWIST", corrected["ee_twist_6"]),
              ("TWIST DIFFERENCE", summary["difference"]),
              ("FINITE-DIFFERENCE CHECK", summary["finite_difference"]),
              ("HISTORICAL FIDELITY", "FROZEN_ACCEPTED_D4: exact accepted row implementation and shared numerical controller"),
              ("MATHEMATICAL CONSISTENCY", "CHAIN_RULE_CORRECTED_D4: pixel-flow-consistent edge derivative, checked by independent local reprojection"),
              ("READY FOR ROBOT MOTION", "NO"), ("MOTION STATUS", "NO COMMAND PUBLISHED\nNO ROBOT MOTION")]
    return "\n\n".join(f"{name}:\n" + (value if isinstance(value, str) else json.dumps(value, indent=2))
                       for name, value in fields) + "\n"


def compare(args):
    paths = {name: getattr(args, name).expanduser().resolve(strict=True) for name in EXPECTED}

    # Current-snapshot variant:
    # RGB-D, perception summary, and top-surface mask may come from a new
    # internally consistent saved capture. The audited physical goal and
    # real-camera extrinsic remain fixed.
    for name in ("goal", "extrinsic"):
        if paths[name] != EXPECTED[name].resolve(strict=True):
            raise ValueError(f"Audited fixed input substitution refused: {name}: {paths[name]}")

    # The fresh RGB and depth must belong to the same Azure Kinect capture.
    if paths["rgb"].parent != paths["depth"].parent:
        raise ValueError("RGB and depth are not from the same saved capture directory")

    capture_path = (paths["rgb"].parent / "metadata.json").resolve(strict=True)

    # The mask must be the top-surface result stored beside its perception summary.
    if paths["mask"].parent != paths["perception_summary"].parent:
        raise ValueError("Top-surface mask and perception summary are not from the same association run")
    if paths["mask"].name != "top_surface_mask.png":
        raise ValueError("Expected saved top_surface_mask.png from real target association")

    print(
        "VERIFIED CURRENT-SNAPSHOT INPUT PATHS BEFORE COMPUTATION:\n"
        + json.dumps({k: str(v) for k, v in paths.items()}, indent=2),
        flush=True,
    )
    print(f"CAPTURE METADATA: {capture_path}", flush=True)

    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing output directory: {output}")
    if ROOT / "data" not in output.parents:
        raise ValueError("Output must remain under repository data/")

    capture, perception, goal = (
        read_json(capture_path),
        read_json(paths["perception_summary"]),
        read_json(paths["goal"]),
    )
    for name in ("rgb", "depth"):
        recorded = Path(perception[name])
        if (recorded if recorded.is_absolute() else ROOT / recorded).resolve(strict=True) != paths[name]:
            raise ValueError("Perception RGB-D provenance mismatch")
    if capture["depth_saved_type"] != "transformed_depth_to_color":
        raise ValueError("Requires recorded color-aligned Azure Kinect depth")
    if perception["depth_mode"] != "mm_to_m" or perception["depth_scale"] != .001:
        raise ValueError("Recorded depth conversion not established")
    if goal["object_dimensions_m"] != [.08, .08, .04] or goal["image_size_px"] != [1280, 720]:
        raise ValueError("Goal is not the declared physical geometry/resolution")
    intrinsics = {**goal["intrinsics"], "width": 1280, "height": 720}
    if intrinsics != DATASET_A_INTRINSICS:
        raise ValueError("Goal/calibration differs from audited snapshot K")
    rgb = cv2.imread(str(paths["rgb"]), cv2.IMREAD_COLOR)
    raw_mask = cv2.imread(str(paths["mask"]), cv2.IMREAD_GRAYSCALE)
    raw_depth = np.load(paths["depth"], allow_pickle=False)
    if rgb is None or raw_mask is None or rgb.shape != (720, 1280, 3) or raw_mask.shape != (720, 1280) or raw_depth.shape != (720, 1280) or raw_depth.dtype != np.uint16:
        raise ValueError("Saved image/depth shape or dtype mismatch; no resize allowed")
    mask = (raw_mask > 0).astype(np.uint8) * 255
    # Same conversion as real perception and the preserved C2 snapshot.
    depth = raw_depth.astype(np.float32) * .001
    current_moments = compute_moment_visual_features(mask, intrinsics)
    if not current_moments["mask_valid"]:
        raise ValueError("Invalid saved current mask")
    current_moments.update(xg=current_moments["centroid_normalized"][0], yg=current_moments["centroid_normalized"][1])
    helper, helper_provenance = safe_frozen_helpers(goal["object_dimensions_m"])
    if [helper[name] for name in ("CAMERA_FX", "CAMERA_FY", "CAMERA_CX", "CAMERA_CY")] != [intrinsics[name] for name in ("fx", "fy", "cx", "cy")]:
        raise ValueError("Frozen helper calibration mismatch")
    quad = helper["extract_quad_from_mask_ibvs"](mask)
    goal_quad = np.asarray(goal["solver"]["desired_ordered_corners_uv"], float).reshape(4, 2)
    aligned, alignment_rmse, alignment = helper["align_goal_quad_to_current_ibvs"](quad, goal_quad, return_diagnostics=True)
    depths, depth_sampling = sample_depth_at_uv_real_robust(depth, quad, mask, helper, perception, intrinsics)
    desired = np.asarray(goal["desired_feature_vector_xg_yg_rho_theta_d4"], float).reshape(4)
    goal_mask = _goal_mask(goal_quad, 1280, 720)
    desired_moments = compute_moment_visual_features(goal_mask, intrinsics)
    if not np.array_equal(desired[:3], [*desired_moments["centroid_normalized"], desired_moments["inverse_sqrt_area"]]):
        raise ValueError("Stored desired first three features do not match exact goal raster")
    if desired[3] != goal["d4_orientation_rad"] or desired[3] != d4.d4_edge_orientation_rad(goal_quad):
        raise ValueError("Stored desired angle differs from exact candidate quad")
    desired_moments.update(xg=desired[0], yg=desired[1])
    current, adapter_desired, adapter = d4.a8_feature_vectors(current_moments, desired_moments, quad, aligned)
    if not np.allclose(adapter_desired, desired, atol=1e-12, rtol=0):
        raise ValueError("Aligned frozen desired representation disagrees with stored candidate")
    fit = fit_inverse_depth_plane(depth, mask, intrinsics)
    base = build_analytical_moment_interaction_matrix(current_moments,
        inverse_depth_plane=fit["inverse_depth_plane"], symmetry="c2", orientation_mode="anisotropy",
        orientation_anisotropy_threshold=ORIENTATION_ANISOTROPY_THRESHOLD)
    frozen_row = d4.d4_orientation_interaction_row(quad, depths)
    corrected_row, chain_details = corrected_pixel_row(quad, depths, intrinsics)
    frozen_matrix = d4.assemble_a8_interaction_matrix(base["interaction_matrix"], frozen_row)
    corrected_matrix = d4.assemble_a8_interaction_matrix(base["interaction_matrix"], corrected_row)
    if not np.array_equal(frozen_matrix[:3], corrected_matrix[:3]):
        raise ValueError("Comparison changed first three frozen rows")
    transform_config = read_json(paths["extrinsic"])
    if transform_config["frame_parent"] != "ee_link" or transform_config["frame_child"] != "camera_3d_link_optical":
        raise ValueError("Unexpected nominal camera/EE frame labels")
    transform = load_ee_T_camera_optical(paths["extrinsic"])
    frozen = branch(frozen_matrix, current, desired, transform)
    corrected = branch(corrected_matrix, current, desired, transform)
    finite_difference = projection_finite_difference(quad, depths, intrinsics, frozen_row, corrected_row)
    f_twist = np.asarray(frozen["camera_twist_4"])
    c_twist = np.asarray(corrected["camera_twist_4"])
    twist_delta = c_twist - f_twist
    row_delta = (corrected_row - frozen_row).reshape(4)
    error = moment_feature_error(current, desired, symmetry="d4")
    wrapped = d4.wrapped_d4_residual_rad(current[3], desired[3])
    if not np.allclose(error, frozen["controller_record"]["feature_error"], atol=0, rtol=0):
        raise ValueError("Logged error differs from frozen command's error")
    funcs = (compute_moment_visual_features, build_analytical_moment_interaction_matrix,
             fit_inverse_depth_plane, d4.a8_feature_vectors, d4.d4_orientation_interaction_row,
             d4.assemble_a8_interaction_matrix, d4.wrapped_d4_residual_rad,
             moment_feature_error, compute_moment_ibvs_command, camera_twist_to_ee)
    summary = {**FLAGS, "pipeline_stop": "ee_link_twist", "active_camera_dofs": ["vx", "vy", "vz", "wz"],
               "gain": GAIN, "damping": DAMPING, "inputs": {name: evidence(path) for name, path in paths.items()},
               "capture_metadata": {"source": evidence(capture_path), "record": capture},
               "context_audits": [evidence(path) for path in AUDITS], "intrinsics": intrinsics,
               "intrinsics_status": "audited user-supplied K; original capture metadata lacks independent device calibration",
               "frozen_functions": [{"function": f"{f.__module__}.{f.__name__}", **evidence(inspect.getfile(f))} for f in funcs],
               "isolated_legacy_helpers": helper_provenance,
               "current": {"vector_xg_yg_rho_theta_D4": current, "feature_units": ["dimensionless", "dimensionless", "dimensionless", "rad"],
                           "quad_ordered_uv_px": quad, "corner_depths_m": depths,
                           "corner_depth_sampling": depth_sampling, "mask_moments": current_moments, "inverse_depth_plane": fit},
               "desired": {"stored_vector_used": desired, "status": goal["status"], "source": evidence(paths["goal"]),
                           "provenance": "new unvalidated 80mm analytical candidate constructed with simulated task/mount; not measured real desired goal or accepted historical target",
                           "candidate_record": goal, "quad_aligned_float32_px": aligned,
                           "frozen_adapter_aligned_desired_vector": adapter_desired,
                           "aligned_angle_minus_stored_angle_rad": adapter_desired[3] - desired[3],
                           "alignment_rmse_normalized": alignment_rmse, "alignment": alignment,
                           "shared_target_policy": "use exact stored candidate vector in BOTH commands; aligned adapter angle logged separately for floating-point canonicalization parity"},
               "error": {"raw_orientation_difference_rad": current[3] - desired[3],
                         "wrapped_D4_difference_rad": wrapped, "final_controller_error_vector": error,
                         "A8_rad_wrapper_error_vector": [*error[:3], wrapped],
                         "core_degree_wrapper_minus_rad_wrapper_rad": error[3] - wrapped},
               "matrix_units": {"rows": ["normalized xg", "normalized yg", "dimensionless rho", "theta_D4 rad"],
                                "row_1_to_3_coefficients": ["1/m", "1/m", "1/m", "1/rad"],
                                "corrected_row_4_coefficients": ["rad/m", "rad/m", "rad/m", "rad/rad"],
                                "frozen_row_4_note": "nominal angular derivative labels only: pixel inputs used in normalized formula do not define consistent physical pixel-feature dynamics",
                                "camera_twist_units": ["m/s", "m/s", "m/s", "rad/s"],
                                "timing_note": "formal kinematic rate units; frozen numerical gain does not establish physical robot update timing"},
               "FROZEN_ACCEPTED_D4": frozen, "CHAIN_RULE_CORRECTED_D4": corrected,
               "first_three_rows_bitwise_equal": True, "chain_rule_details": chain_details,
               "difference": {"convention": "corrected minus frozen; relative delta divided by absolute frozen baseline",
                              "fourth_row_coefficient_delta": row_delta,
                              "fourth_row_relative_delta": relative_changes(row_delta, frozen_row.reshape(4)),
                              "fourth_row_norm_corrected_over_frozen": np.linalg.norm(corrected_row) / np.linalg.norm(frozen_row),
                              "rank_delta": corrected["rank"] - frozen["rank"],
                              "condition_number_delta": corrected["condition_number"] - frozen["condition_number"],
                              "singular_values_delta": np.asarray(corrected["singular_values"]) - frozen["singular_values"],
                              "camera_twist_delta_4": twist_delta, "camera_twist_relative_delta_4": relative_changes(twist_delta, f_twist),
                              "camera_twist_percentage_delta_4": [100*x if x is not None else None for x in relative_changes(twist_delta, f_twist)],
                              "ee_twist_delta_6": np.asarray(corrected["ee_twist_6"]) - frozen["ee_twist_6"],
                              "wz_changes_sign": bool(np.sign(c_twist[3]) != np.sign(f_twist[3])),
                              "abs_wz_corrected_over_frozen": abs(c_twist[3]) / abs(f_twist[3]) if f_twist[3] != 0 else None,
                              "translation_changed_by_inverse_coupling": bool(np.any(twist_delta[:3] != 0))},
               "finite_difference": finite_difference, "ee_T_camera_optical": transform,
               "interpretation": {"historical_fidelity": "FROZEN_ACCEPTED_D4", "mathematical_consistency": "CHAIN_RULE_CORRECTED_D4",
                                  "execution_status": "neither motion-approved; one virtual-geometry derivative check is not closed-loop validation"}}
    if any(name.split('.')[0] in {"omni", "isaacsim"} for name in sys.modules):
        raise RuntimeError("Offline import boundary violated")
    summary = serial(summary)
    # Finish all validation before creating the four requested artifacts.
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report = terminal_summary(summary)
    (output / "comparison_summary.txt").write_text(report)
    np.save(output / "frozen_d4_matrix.npy", frozen_matrix, allow_pickle=False)
    np.save(output / "corrected_d4_matrix.npy", corrected_matrix, allow_pickle=False)
    print(report, end="")



def sample_depth_at_uv_real_robust(depth, pts_uv, mask, frozen, perception, intrinsics):
    """Phase-3 real-sensor wrapper around the frozen corner-depth sampler.

    The frozen sampler is always attempted first and remains authoritative
    whenever it succeeds.  Only the specific real RGB-D failure in which the
    original inward 9x9 patch contains no valid depth triggers a larger,
    mask-constrained local search.

    This changes only real-sensor depth association.  It does not modify the
    frozen controller, corner geometry, feature definition, interaction
    matrix, gain, or desired representation.
    """
    try:
        depths, diagnostics = frozen["sample_depth_at_uv_ibvs"](
            depth,
            pts_uv,
            mask=mask,
        )

        for info in diagnostics:
            info["real_depth_recovery_used"] = False
            info["real_depth_recovery_radius_px"] = None
            info["real_depth_recovery_method"] = "frozen_sampler"

        return depths, diagnostics

    except RuntimeError as exc:
        if "No valid depth near inward corner sample" not in str(exc):
            raise

        frozen_failure = str(exc)

    depth_arr = np.asarray(depth, dtype=np.float64)

    if depth_arr.ndim != 2:
        raise ValueError(
            f"Expected 2-D depth image, got {depth_arr.shape}"
        )

    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 2)

    if pts.shape[0] != 4:
        raise ValueError(
            f"Expected four corners, got shape {pts.shape}"
        )

    mask_arr = np.asarray(mask)

    if mask_arr.ndim == 3:
        mask_arr = mask_arr[..., 0]

    if mask_arr.shape != depth_arr.shape:
        raise ValueError(
            f"Depth/mask shape mismatch: "
            f"depth={depth_arr.shape}, mask={mask_arr.shape}"
        )

    mask_arr = mask_arr > 0

    inward_fraction = float(
        frozen["ANALYTICAL_CORNER_DEPTH_INWARD_FRACTION"]
    )
    original_radius = int(
        frozen["ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX"]
    )
    min_valid_pixels = int(
        frozen["ANALYTICAL_CORNER_DEPTH_MIN_VALID_PIXELS"]
    )
    min_depth = float(
        frozen["ANALYTICAL_CORNER_MIN_DEPTH"]
    )
    max_depth = float(
        frozen["ANALYTICAL_CORNER_MAX_DEPTH"]
    )
    outlier_threshold_m = float(
        frozen["ANALYTICAL_CORNER_DEPTH_OUTLIER_THRESHOLD_M"]
    )

    # Frozen sampler has already attempted original_radius.
    # 7, 10, 15 correspond to 15x15, 21x21, 31x31 patches.
    recovery_radii = [
        r for r in (7, 10, 15)
        if r > original_radius
    ]

    center = pts.mean(axis=0)
    h, w = depth_arr.shape

    def _recursive_find(obj, key):
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for value in obj.values():
                result = _recursive_find(value, key)
                if result is not None:
                    return result
        elif isinstance(obj, list):
            for value in obj:
                result = _recursive_find(value, key)
                if result is not None:
                    return result
        return None

    # Real target association already fitted the physical top surface.
    # This is used ONLY if measured depth is absent throughout the
    # progressively enlarged local top-surface patches.
    plane_n = np.array(
        [
            _recursive_find(perception, "plane_normal_x"),
            _recursive_find(perception, "plane_normal_y"),
            _recursive_find(perception, "plane_normal_z"),
        ],
        dtype=np.float64,
    )
    plane_d = _recursive_find(perception, "plane_d")

    if plane_d is not None:
        plane_d = float(plane_d)

    plane_available = (
        plane_d is not None
        and np.all(np.isfinite(plane_n))
        and np.linalg.norm(plane_n) > 0
    )

    fx = float(intrinsics["fx"])
    fy = float(intrinsics["fy"])
    cx = float(intrinsics["cx"])
    cy = float(intrinsics["cy"])

    raw_depths = []
    diagnostics = []

    for corner_index, corner in enumerate(pts):
        sample_uv = (
            (1.0 - inward_fraction) * corner
            + inward_fraction * center
        )

        ui = int(round(float(sample_uv[0])))
        vi = int(round(float(sample_uv[1])))

        chosen_values = None
        chosen_radius = None

        for radius in recovery_radii:
            x0 = max(0, ui - radius)
            x1 = min(w, ui + radius + 1)
            y0 = max(0, vi - radius)
            y1 = min(h, vi + radius + 1)

            depth_patch = depth_arr[y0:y1, x0:x1]
            mask_patch = mask_arr[y0:y1, x0:x1]

            valid = (
                mask_patch
                & np.isfinite(depth_patch)
                & (depth_patch > min_depth)
                & (depth_patch < max_depth)
            )

            values = depth_patch[valid]

            if values.size >= min_valid_pixels:
                chosen_values = values
                chosen_radius = radius
                break

        if chosen_values is not None:
            raw_depth = float(np.median(chosen_values))
            recovery_method = "expanded_top_surface_masked_median"
            valid_pixel_count = int(chosen_values.size)
            patch_depth_min = float(np.min(chosen_values))
            patch_depth_max = float(np.max(chosen_values))
            recovery_radius = int(chosen_radius)

        else:
            # Final Phase-3 real-sensor fallback:
            # intersect this camera ray with the top-surface plane that was
            # fitted from the SAME saved RGB-D/perception observation.
            if not plane_available:
                raise RuntimeError(
                    "Real RGB-D corner-depth recovery failed and recorded "
                    "top-surface plane is unavailable. "
                    f"corner_index={corner_index}, "
                    f"corner={corner.tolist()}, "
                    f"sample=({ui}, {vi}), "
                    f"searched_radii={recovery_radii}, "
                    f"original_failure={frozen_failure}"
                )

            xn = (float(ui) - cx) / fx
            yn = (float(vi) - cy) / fy

            denominator = (
                plane_n[0] * xn
                + plane_n[1] * yn
                + plane_n[2]
            )

            if (
                not np.isfinite(denominator)
                or abs(denominator) < 1e-9
            ):
                raise RuntimeError(
                    "Plane-ray depth fallback has invalid denominator: "
                    f"{denominator}"
                )

            plane_depth = -plane_d / denominator

            if (
                not np.isfinite(plane_depth)
                or plane_depth <= min_depth
                or plane_depth >= max_depth
            ):
                raise RuntimeError(
                    "Plane-ray depth fallback produced invalid depth: "
                    f"{plane_depth} m at sample=({ui}, {vi})"
                )

            raw_depth = float(plane_depth)
            recovery_method = "recorded_top_surface_plane_ray_intersection"
            valid_pixel_count = 0
            patch_depth_min = raw_depth
            patch_depth_max = raw_depth
            recovery_radius = None

        raw_depths.append(raw_depth)

        diagnostics.append(
            {
                "corner_index": int(corner_index),
                "corner_u": float(corner[0]),
                "corner_v": float(corner[1]),
                "sample_u": int(ui),
                "sample_v": int(vi),
                "valid_pixel_count": valid_pixel_count,
                "fallback_used": True,
                "patch_depth_min_m": patch_depth_min,
                "patch_depth_max_m": patch_depth_max,
                "raw_depth_m": raw_depth,
                "real_depth_recovery_used": True,
                "real_depth_recovery_radius_px": recovery_radius,
                "real_depth_recovery_method": recovery_method,
                "plane_normal": plane_n.tolist()
                    if recovery_method ==
                    "recorded_top_surface_plane_ray_intersection"
                    else None,
                "plane_d": plane_d
                    if recovery_method ==
                    "recorded_top_surface_plane_ray_intersection"
                    else None,
                "frozen_sampler_failure": frozen_failure,
            }
        )

    depths = np.asarray(raw_depths, dtype=np.float64)

    median_depth = float(np.median(depths))

    outlier_mask = (
        np.abs(depths - median_depth)
        > outlier_threshold_m
    )

    if np.any(outlier_mask):
        depths = depths.copy()
        depths[outlier_mask] = median_depth

    for i, info in enumerate(diagnostics):
        info["quad_median_depth_m"] = median_depth
        info["depth_outlier_replaced"] = bool(outlier_mask[i])
        info["final_depth_m"] = float(depths[i])

    print(
        "REAL RGB-D DEPTH RECOVERY USED: "
        "frozen inward patch had no valid depth; "
        "used expanded top-surface-masked measured-depth search"
    )

    for info in diagnostics:
        print(
            "  corner {}: sample=({}, {}) radius={} px "
            "valid={} raw_z={:.6f} final_z={:.6f}".format(
                info["corner_index"],
                info["sample_u"],
                info["sample_v"],
                info["real_depth_recovery_radius_px"],
                info["valid_pixel_count"],
                info["raw_depth_m"],
                info["final_depth_m"],
            )
        )

    return depths, diagnostics

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, path in EXPECTED.items():
        option = "--top-surface-mask" if name == "mask" else "--" + name.replace("_", "-")
        parser.add_argument(option, dest=name, type=Path, default=path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/phase3_2026-10-01/d4_row_comparison")
    try:
        compare(parser.parse_args())
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        print(f"OFFLINE COMPARISON STOPPED: {exc}\nNO COMMAND PUBLISHED\nNO ROBOT MOTION", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
