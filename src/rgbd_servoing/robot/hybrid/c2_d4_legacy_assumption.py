"""Explicit D4-model transfer experiment; never a physical TCP calibration."""
import copy
import json
import math

import cv2
import numpy as np

from rgbd_servoing.robot.hybrid import real_c2
from rgbd_servoing.robot.hybrid.frozen_source import ROOT, serial, source_record
from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (
    grasp_coupled_top_T_tcp_orientation, invert_transform, physical_top_corners, solve_visual_goal)
from rgbd_servoing.simulation.cube.utils.moment_visual_features import compute_moment_visual_features

MODE = 'd4_legacy_assumption'
STATUS = 'offline_d4_legacy_assumption_not_motion_approved'


def configuration_template():
    corrected = json.loads(real_c2.D4_CORRECTED_GOAL.read_text())
    real_c2.checked_source(corrected['source_original_goal'])
    original = json.loads((ROOT/corrected['source_original_goal']['path']).read_text())
    return dict(mode=MODE, source_d4_goal=source_record(real_c2.D4_CORRECTED_GOAL),
        source_unshifted_d4_goal=corrected['source_original_goal'],
        physical_camera_calibration=source_record(real_c2.PHYSICAL_INTRINSICS),
        real_camera_extrinsic=copy.deepcopy(corrected['archived_EE_pose_extrinsic']),
        nominal_initial_tcp_height_m=original['solver']['selected_tcp_height_m'],
        experimental_optical_depth_bounds_m=[original['policy']['minimum_corner_depth_m'], .708],
        minimum_measured_depth_fraction=.40,
        depth_evidence=source_record(ROOT/'docs/2026-10-07_real_perception_stack_frozen.md'),
        assumptions=[
            'Author-selected D4 empirical baseline; transferred TCP/task model is not measured physical grasp geometry.',
            'Recover TCP_T_camera from the original unshifted D4 task/camera poses; do not substitute the corrected pose as an unshifted baseline.',
            'Nominal EE_T_TCP is derived from existing EE_T_camera and the transferred TCP_T_camera model, not surveyed.',
            'Reuse the D4 nominal height as the search lower bound; retain its 0.600 m upper search bound.',
            'Apply the recovered +35 mm TCP jaw-axis correction exactly once before projection and height selection.',
            'Reuse D4 minimum corner depth (0.18 m); projection/margins select the final depth. The 0.708 m ceiling is retained from the sparse sweep.',
            'This experiment requires 40% actual measured depth over the full completed target mask; completion does not supply measurements.',
            'Jaw opening, physical contact midpoint, finger/table clearance and physical C2 reachability remain unverified.',
            'Candidates support stationary/shadow review only; hardware execution remains disabled.'])


def generate_goal(color, config):
    if 'task_approach_revision' in config:
        from rgbd_servoing.robot.hybrid.c2_pregrasp_approach import generate_goal as generate_revision
        return generate_revision(color, config)
    if config.get('mode') != MODE:
        raise ValueError('Explicit d4_legacy_assumption configuration required')
    for name in ('source_d4_goal', 'source_unshifted_d4_goal', 'physical_camera_calibration',
                 'real_camera_extrinsic', 'depth_evidence'):
        real_c2.checked_source(config[name])
    corrected = json.loads((ROOT/config['source_d4_goal']['path']).read_text())
    if (config['source_d4_goal'] != source_record(real_c2.D4_CORRECTED_GOAL)
            or config['source_unshifted_d4_goal'] != corrected['source_original_goal']
            or config['real_camera_extrinsic'] != corrected['archived_EE_pose_extrinsic']
            or config['physical_camera_calibration'] != source_record(real_c2.PHYSICAL_INTRINSICS)):
        raise ValueError('Legacy experiment sources must match the established D4/calibration records')
    original = json.loads((ROOT/config['source_unshifted_d4_goal']['path']).read_text())
    baseline = np.asarray(original['solver']['top_T_tcp_visual'], float)
    mount = invert_transform(baseline) @ np.asarray(original['solver']['top_T_camera_optical_visual'], float)
    nominal_height = float(original['solver']['selected_tcp_height_m'])
    if not math.isclose(config['nominal_initial_tcp_height_m'], nominal_height, abs_tol=1e-12):
        raise ValueError('Nominal initial height must be recovered from the unshifted D4 model')
    low_z, high_z = map(float, config['experimental_optical_depth_bounds_m'])
    if not all(math.isfinite(v) for v in (low_z, high_z)) or not 0 < low_z <= high_z:
        raise ValueError('Invalid experimental optical-depth window')
    if 'minimum_measured_depth_fraction' in config and config['minimum_measured_depth_fraction'] != .40:
        raise ValueError('The legacy measured-depth override must be exactly 40 percent')
    calibration = json.loads((ROOT/config['physical_camera_calibration']['path']).read_text())
    k = calibration['physical_intrinsics']
    width, height = calibration['color_resolution']
    dimensions = real_c2.object_dimensions(color)
    rotation, semantics = grasp_coupled_top_T_tcp_orientation(width_m=dimensions[1], length_m=dimensions[0],
        square_baseline_top_T_tcp_orientation=baseline[:3, :3], tcp_T_camera_optical=mount)
    correction = real_c2.recover_d4_metric_adjustment()
    offset = np.asarray(correction['translation_tcp_m'], float)
    effective_mount = mount.copy()
    effective_mount[:3, 3] += offset
    policy = original['policy']
    solver_config = dict(min_tcp_height_m=max(nominal_height, policy['tcp_height_search_bounds_m'][0]),
        max_tcp_height_m=policy['tcp_height_search_bounds_m'][1],
        required_margin_px=policy['minimum_image_border_margin_px'],
        minimum_corner_depth_m=max(low_z, policy['minimum_corner_depth_m']),
        maximum_bbox_area_ratio=policy['maximum_bbox_area_ratio'], height_step_m=policy['coarse_step_m'],
        binary_refinement=True, refinement_tolerance_m=policy['binary_tolerance_m'])
    result = solve_visual_goal(width_m=dimensions[1], length_m=dimensions[0], top_T_tcp_orientation=rotation,
        tcp_T_camera_optical=effective_mount, intrinsics=k, image_width=width, image_height=height, **solver_config)
    if not result['success']:
        raise ValueError('D4 legacy C2 projection failed: '+result['failure_reason'])
    tcp = np.asarray(result['top_T_tcp_visual'], float).copy()
    tcp[:3, 3] += rotation @ offset
    result['top_T_tcp_visual'] = tcp
    camera = np.asarray(result['top_T_camera_optical_visual'], float)
    corners = np.column_stack([physical_top_corners(dimensions[1], dimensions[0]), np.ones(4)])
    depths = (invert_transform(camera) @ corners.T).T[:, 2]
    if not np.allclose(tcp @ mount, camera, atol=1e-10, rtol=0) or np.max(depths) > high_z + 1e-12:
        raise ValueError('Legacy transform chain or experimental depth ceiling failed')
    ee_camera = np.asarray(json.loads((ROOT/config['real_camera_extrinsic']['path']).read_text())['ee_T_camera_optical'], float)
    quad = np.asarray(result['desired_ordered_corners_uv'], float)
    polygon = np.rint(quad).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    features = compute_moment_visual_features(mask, k)
    if not features['mask_valid'] or not features['mask_validity']['orientation_reliable']:
        raise ValueError('Legacy C2 raster/PCA features invalid')
    return dict(schema=real_c2.SCHEMA, status=STATUS, experimental_mode=MODE,
        deployment_ready=False, physical_execution_authorized=False, physically_calibrated_tcp=False,
        perception_profile='C2', object_color=color, object_dimensions_m=dimensions,
        orientation_symmetry='C2', orientation_period_deg=180., image_size_px=[width, height], intrinsics=k,
        legacy_configuration=copy.deepcopy(config), transferred_nominal_tcp_T_camera=mount,
        assumed_ee_T_tcp=ee_camera @ invert_transform(mount), grasp_axis_semantics=semantics,
        metric_task_adjustment=dict(application_count=1, recovered_d4=correction,
            applied_task_offset_tcp_m=offset, applied_task_offset_top_m=rotation @ offset),
        solver=result, effective_solver_configuration=solver_config,
        top_T_ee_candidate_only_not_motion_approved=camera @ invert_transform(ee_camera),
        policy=dict(minimum_image_border_margin_px=solver_config['required_margin_px']),
        corners_normalized=((quad-[k['cx'], k['cy']])/[k['fx'], k['fy']]).tolist(),
        raster_polygon_vertices_rounded_px=polygon.tolist(),
        desired_image_features=dict(centroid_px=features['centroid_px'], area_px=features['area_px'],
            area_normalized=features['area_normalized'], rho=features['inverse_sqrt_area'],
            theta_c2_deg_mod_180=features['principal_angle_deg'] % 180.),
        desired_feature_vector_xg_yg_rho_theta_c2=[*features['centroid_normalized'],
            features['inverse_sqrt_area'], math.radians(features['principal_angle_deg'])])


def validate_goal(goal):
    expected = generate_goal(goal['object_color'], goal['legacy_configuration'])
    for key in ('status', 'experimental_mode', 'physically_calibrated_tcp', 'deployment_ready',
                'image_size_px', 'intrinsics', 'policy', 'transferred_nominal_tcp_T_camera', 'assumed_ee_T_tcp',
                'metric_task_adjustment', 'top_T_ee_candidate_only_not_motion_approved',
                'solver', 'corners_normalized', 'raster_polygon_vertices_rounded_px', 'desired_image_features'):
        if serial(goal[key]) != serial(expected[key]):
            raise ValueError('D4 legacy candidate differs from its declared assumptions: '+key)


def depth_policy_for_goal(goal):
    """Only explicitly selected legacy candidates receive the 40% override."""
    if goal.get('status') == 'offline_c2_trial04_measured_plane_approach_not_motion_approved':
        from rgbd_servoing.robot.hybrid.c2_trial04_closer import validate_goal as validate_trial04_goal
        validate_trial04_goal(goal)
        reference = json.loads((ROOT/goal['actual_endpoint_approach_inputs']['reference_goal']['path']).read_text())
        return depth_policy_for_goal(reference)
    if (goal.get('status') != STATUS or goal.get('experimental_mode') != MODE
            or 'minimum_measured_depth_fraction' not in goal.get('legacy_configuration', {})):
        return None
    validate_goal(goal)
    return dict(name='c2-d4-legacy-measured-40', minimum_measured_depth_fraction=.40,
        coverage_denominator='full_completed_target_mask_pixels',
        reconstructed_depth_counted_as_measured=False, physical_execution_authorized=False)


def apply_depth_policy(local, goal, *, experimental_policy=None):
    """Override this C2 instance's state/admission coverage gates; no frozen edits."""
    selected = depth_policy_for_goal(goal)
    if experimental_policy is not None:
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import depth_policy
        if experimental_policy != depth_policy(goal, profile=experimental_policy.get('name')):
            raise ValueError('Unknown C2 experimental measured-depth override')
        selected = experimental_policy
    if selected is None:
        return local
    if not getattr(local, 'c2', False):
        raise ValueError('The legacy C2 depth policy cannot change D4')
    if getattr(local, 'c2_experimental_depth_policy', None) == selected:
        return local
    original_observe = local.observe_state
    original_admission = local.s.routing.local_entry_diagnostics

    def observe(observation):
        state = original_observe(observation)
        # The frozen fit uses this same raw aligned depth, never plane-ray fills.
        depth = (np.asarray(observation['depth_m'], float) if 'depth_m' in observation else
            np.load(observation['metric_dir']/(observation['label']+'_depth.npy'), allow_pickle=False))
        mask = np.asarray(state['mask']) > 0
        if depth.shape != mask.shape:
            raise ValueError('Raw measured depth and completed C2 mask must align')
        valid = mask & np.isfinite(depth) & (depth > .05) & (depth < 5.)
        count, total = int(valid.sum()), int(mask.sum())
        fraction = count/max(total, 1)
        consistent = (total > 0 and count == state['depth_fit']['valid_pixel_count']
            and fraction == state['depth_fit']['valid_fraction'])
        state['c2_experimental_depth_policy'] = dict(selected, measured_pixel_count=count,
            completed_mask_pixel_count=total, actual_measured_depth_fraction=fraction)
        safety = state['safety']
        # Preserve the historical evidence key; record the effective fraction above.
        safety['depth_valid_fraction_at_least_0_90'] = bool(consistent and fraction >= selected['minimum_measured_depth_fraction'])
        safety['c2_measured_depth_provenance_consistent'] = bool(consistent)
        safety['safety_ok'] = bool(all(v for k, v in safety.items() if k != 'safety_ok'))
        return state

    def admission(observation, policy):
        selected_policy = copy.deepcopy(policy)
        selected_policy['local_entry']['required']['valid_depth_fraction_at_least'] = selected['minimum_measured_depth_fraction']
        return original_admission(observation, selected_policy)

    local.s = copy.copy(local.s)
    local.s.routing = copy.copy(local.s.routing)
    local.s.routing.local_entry_diagnostics = admission
    local.observe_state = observe
    local.c2_experimental_depth_policy = selected
    return local
