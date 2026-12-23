"""Endpoint-referenced C2 approach variants. Geometry only; no hardware APIs.

The TCP remains the explicit legacy assumption. Measured endpoint plane/pose
provide an approach-distance reference, not a fingertip/contact calibration.
"""
import copy
import json
import math

import cv2
import numpy as np

from rgbd_servoing.robot.hybrid import real_c2
from rgbd_servoing.robot.hybrid.frozen_source import ROOT
from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (
    invert_transform, _projection_at_height, solve_visual_goal)
from rgbd_servoing.simulation.cube.utils.moment_visual_features import compute_moment_visual_features

SCHEMA = 'trial02_endpoint_approach_v1'


def endpoint_reference(revision, baseline):
    for key in ('endpoint', 'trial_summary', 'reference_green_goal'):
        real_c2.checked_source(revision[key])
    summary = json.loads((ROOT/revision['trial_summary']['path']).read_text())
    obs = json.loads((ROOT/revision['endpoint']['path']).read_text())
    green = json.loads((ROOT/revision['reference_green_goal']['path']).read_text())
    if (summary['stop_reason'] != 'precision_pregrasp_converged'
            or not summary['precision_operational_converged']
            or summary['goal'] != revision['reference_green_goal']
            or obs['goal'] != revision['reference_green_goal']
            or green['object_color'] != 'green' or not obs['physical_observation_guards']['passed']):
        raise ValueError('Approach reference must be the successful green Trial 02 endpoint')
    ee_camera = np.asarray(json.loads((ROOT/baseline['legacy_configuration']['real_camera_extrinsic']['path']).read_text())['ee_T_camera_optical'])
    ee_tcp = np.asarray(baseline['assumed_ee_T_tcp'])
    if not np.allclose(ee_tcp, green['assumed_ee_T_tcp'], atol=1e-12, rtol=0):
        raise ValueError('Both cuboids must retain the same legacy TCP assumption')
    if not np.allclose(np.asarray(obs['base_T_ee']) @ ee_camera,
                       obs['base_T_camera'], atol=1e-10, rtol=0):
        raise ValueError('Endpoint EE/camera chain differs from the physical extrinsic')
    plane = obs['perception']['plane_info']
    if plane['ransac_distance_threshold'] != .006:
        raise ValueError('Endpoint measured-plane tolerance changed')
    n = np.array([plane['plane_normal_'+axis] for axis in 'xyz'])
    camera_tcp = invert_transform(ee_camera) @ ee_tcp
    approach = camera_tcp[:3, 0]
    denominator = float(n @ approach)
    if not np.isfinite(n).all() or denominator <= 0:
        raise ValueError('Endpoint plane does not face the established +X TCP approach')
    # Ray/plane intersection FROM the nominal TCP ALONG physical +X_TCP.
    # This handles the recorded plane tilt; mask median Z is not TCP height.
    height = -float(n @ camera_tcp[:3, 3]+plane['plane_d'])/denominator
    if not math.isfinite(height) or height <= 0:
        raise ValueError('Invalid endpoint approach-distance reference')
    return dict(nominal_tcp_approach_distance_to_measured_plane_m=height,
        approach_axis_tcp=[1., 0., 0.], approach_axis_camera=approach.tolist(),
        approach_axis_base=(np.asarray(obs['base_T_ee'])[:3, :3] @ ee_tcp[:3, 0]).tolist(),
        approach_plane_normal_cosine=denominator/float(np.linalg.norm(n)),
        measured_mask_median_optical_depth_m=obs['coarse_state']['depth_statistics']['median_m'],
        physical_contact_or_fingertip_clearance_verified=False,
        red_reference='same nominal physical TCP-to-top-plane arrangement as green endpoint; no red endpoint measured')


def evaluate(color, config, restore_visibility):
    from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import generate_goal as legacy_goal
    revision = config['task_approach_revision']
    if (revision['schema'] != SCHEMA or revision['reference'] != 'achieved_trial02_endpoint'
            or revision['approach_distance_m'] not in (.030, .035, .040, .050)
            or revision['visibility_policy'] != 'explicit_minimum_negative_long_axis_translation'):
        raise ValueError('Unknown endpoint approach revision')
    original = copy.deepcopy(config)
    del original['task_approach_revision']
    baseline = legacy_goal(color, original)
    reference = endpoint_reference(revision, baseline)
    height = reference['nominal_tcp_approach_distance_to_measured_plane_m']-revision['approach_distance_m']
    rotation = np.asarray(baseline['solver']['top_T_tcp_visual'])[:3, :3]
    mount = np.asarray(baseline['transferred_nominal_tcp_T_camera'])
    d4_offset = np.asarray(baseline['metric_task_adjustment']['applied_task_offset_tcp_m'])
    offset = d4_offset.copy()
    effective = mount.copy()
    effective[:3, 3] += offset
    k = baseline['intrinsics']
    width, length, _ = (baseline['object_dimensions_m'][1], baseline['object_dimensions_m'][0], baseline['object_dimensions_m'][2])
    w, h = baseline['image_size_px']
    policy = baseline['effective_solver_configuration']

    def project():
        return _projection_at_height(height, width, length, rotation, effective, k, w, h,
            policy['required_margin_px'], policy['minimum_corner_depth_m'], policy['maximum_bbox_area_ratio'])

    pure = project()
    long_shift = 0.
    if restore_visibility and not pure['checks']['minimum_margin']:
        # In this preserved grasp convention camera Y=-top Y and +Y_TCP=top Y.
        # Move the CAMERA/GRIPPER along -Y_top (finger axis), never the image.
        if not np.allclose(rotation[:, 1], [0, 1, 0], atol=1e-10, rtol=0):
            raise ValueError('Long-axis visibility adjustment convention changed')
        camera = np.asarray(pure['top_T_camera_optical_visual'])
        if not np.allclose(camera[:3, :3], np.diag([1., -1., -1.]), atol=1e-10, rtol=0):
            raise ValueError('Explicit long-axis visibility solution requires the established camera convention')
        maximum_y = max(np.asarray(pure['desired_corners_uv'])[:, 1])
        deficit = maximum_y-(h-1-policy['required_margin_px'])
        if deficit <= 0:
            raise ValueError('Clipping is not the expected bottom-boundary constraint')
        z = pure['minimum_corner_depth_m']
        long_shift = float(np.nextafter(deficit*z/k['fy'], math.inf))
        offset[1] -= long_shift
        effective[:3, 3] -= [0., long_shift, 0.]
    projection = project()
    return baseline, reference, height, rotation, mount, offset, effective, pure, projection, long_shift


def generate_goal(color, config):
    baseline, reference, height, rotation, mount, offset, effective, pure, projection, shift = evaluate(color, config, True)
    if not projection['valid']:
        raise ValueError('Requested approach is invalid: '+str(projection['failed_checks']))
    policy = dict(baseline['effective_solver_configuration'], min_tcp_height_m=height, max_tcp_height_m=height)
    result = solve_visual_goal(width_m=baseline['object_dimensions_m'][1], length_m=baseline['object_dimensions_m'][0],
        top_T_tcp_orientation=rotation, tcp_T_camera_optical=effective, intrinsics=baseline['intrinsics'],
        image_width=baseline['image_size_px'][0], image_height=baseline['image_size_px'][1], **policy)
    if not result['success'] or abs(result['selected_tcp_height_m']-height) > 1e-12:
        raise ValueError('Fixed-height approach solver failed; cannot silently return the old height')
    tcp = np.asarray(result['top_T_tcp_visual']).copy()
    tcp[:3, 3] += rotation @ offset
    result['top_T_tcp_visual'] = tcp
    camera = np.asarray(result['top_T_camera_optical_visual'])
    if not np.allclose(tcp @ mount, camera, atol=1e-10, rtol=0):
        raise ValueError('Revised TCP/camera chain disagrees')
    k = baseline['intrinsics']
    quad = np.asarray(result['desired_ordered_corners_uv'])
    polygon = np.rint(quad).astype(np.int32)
    w, h = baseline['image_size_px']
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    features = compute_moment_visual_features(mask, k)
    if not features['mask_valid'] or not features['mask_validity']['orientation_reliable']:
        raise ValueError('Revised C2 raster/PCA invalid')
    goal = copy.deepcopy(baseline)
    ee_camera = np.asarray(json.loads((ROOT/config['real_camera_extrinsic']['path']).read_text())['ee_T_camera_optical'])
    goal.update(legacy_configuration=copy.deepcopy(config), solver=result, effective_solver_configuration=policy,
        top_T_ee_candidate_only_not_motion_approved=camera @ invert_transform(ee_camera),
        corners_normalized=((quad-[k['cx'], k['cy']])/[k['fx'], k['fy']]).tolist(),
        raster_polygon_vertices_rounded_px=polygon.tolist(),
        desired_image_features=dict(centroid_px=features['centroid_px'], area_px=features['area_px'],
            area_normalized=features['area_normalized'], rho=features['inverse_sqrt_area'],
            theta_c2_deg_mod_180=features['principal_angle_deg'] % 180.),
        desired_feature_vector_xg_yg_rho_theta_c2=[*features['centroid_normalized'], features['inverse_sqrt_area'],
            math.radians(features['principal_angle_deg'])],
        pregrasp_approach_revision=dict(reference=reference,
            requested_approach_distance_m=config['task_approach_revision']['approach_distance_m'],
            pure_approach_failed_checks=pure['failed_checks'],
            additional_translation_top_m=[0., -shift, 0.],
            additional_translation_tcp_m=[0., -shift, 0.],
            lateral_35mm_correction_unchanged=True,
            depth_coverage='not predicted: requires at least 40% actual measurements on the future full target mask'))
    goal['metric_task_adjustment']['additional_long_axis_translation_top_m'] = [0., -shift, 0.]
    return goal
