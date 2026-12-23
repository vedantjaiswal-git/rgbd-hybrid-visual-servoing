"""Transport the ACTUAL Trial04 C2 footprint along explicit physical EE axes.

Uses the existing recorded-plane C2 projector, not a rescaled nominal rectangle.
Known dimensions remain metadata; the measured footprint retains sensor/model
error. TCP contact geometry remains the inherited empirical assumption.
"""
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from rgbd_servoing.robot.hybrid.frozen_source import ROOT, serial, source_record
from rgbd_servoing.robot.hybrid import real_c2
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack
from rgbd_servoing.robot.hybrid.c2_optimized_execution import CompletedC2Prediction
from rgbd_servoing.simulation.cube.utils.moment_visual_features import compute_moment_visual_features, wrap_orientation_error_deg

STATUS = 'offline_c2_trial04_measured_plane_approach_not_motion_approved'
OUT = ROOT/'data/phase3_2026-11-02/c2_green_trial04_closer_10_20mm_v1'
MANIFEST = OUT/'experimental_goal_manifest.json'
TRIAL = ROOT/'data/phase3_2026-11-02/green_C2_optimized_precision_depth35_trial04'


def inputs(mm):
    summary = json.loads((TRIAL/'summary.json').read_text())
    decision = json.loads((ROOT/summary['decision_file']).read_text())
    observation = Path(decision['observation_path'])
    obs = json.loads(observation.read_text())
    return dict(schema='actual_trial04_ee_approach_v1', approach_m=mm/1000.,
        summary=source_record(TRIAL/'summary.json'), observation=source_record(observation),
        reference_goal=summary['goal'], reference_mask=source_record(ROOT/obs['mask_path']))


def margins(quad):
    q = np.asarray(quad)
    return [float(q[:, 0].min()), float(1279-q[:, 0].max()),
            float(q[:, 1].min()), float(719-q[:, 1].max())]


def generate(config):
    if config['schema'] != 'actual_trial04_ee_approach_v1' or config['approach_m'] not in (0., .01, .02):
        raise ValueError('Only actual Trial04 baseline/10/20-mm candidates are supported')
    for key in ('summary', 'observation', 'reference_goal', 'reference_mask'):
        real_c2.checked_source(config[key])
    summary = json.loads((ROOT/config['summary']['path']).read_text())
    obs = json.loads((ROOT/config['observation']['path']).read_text())
    reference = json.loads((ROOT/config['reference_goal']['path']).read_text())
    if (config['summary']['path'] != str((TRIAL/'summary.json').relative_to(ROOT))
            or not summary['precision_operational_converged'] or summary['goal'] != config['reference_goal']
            or summary['decision_file'] != str((ROOT/config['observation']['path']).parent.parent.parent/'decision_033/decision.json')
            or obs['goal'] != config['reference_goal'] or reference['object_color'] != 'green'
            or not obs['physical_observation_guards']['passed']):
        raise ValueError('Reference is not the successful actual green Trial04 endpoint')
    # Validate inherited correction/calibration, but NEVER add its translation
    # to the achieved pose again. The physical endpoint already embodies it.
    real_c2.validate_goal(reference, 'green')
    calibration_source = reference['legacy_configuration']['real_camera_extrinsic']
    real_c2.checked_source(calibration_source)
    ee_camera = np.asarray(json.loads((ROOT/calibration_source['path']).read_text())['ee_T_camera_optical'])
    source_ee = np.asarray(obs['base_T_ee'])
    source_camera = np.asarray(obs['base_T_camera'])
    ee_tcp = np.asarray(reference['assumed_ee_T_tcp'])
    source_tcp = source_ee @ ee_tcp
    if not np.allclose(source_ee @ ee_camera, source_camera, atol=1e-10, rtol=0):
        raise ValueError('Actual EE/camera chain does not match the physical calibration')
    mask = cv2.imread(str(ROOT/config['reference_mask']['path']), 0)
    k = dict(obs['intrinsics'])
    stack = make_stack(k, reference['object_dimensions_m'], 'C2')
    model = CompletedC2Prediction(mask, source_camera, obs['perception']['plane_info'], k, stack)
    quad = np.asarray(obs['coarse_state']['current_ordered_corners_uv'])
    rays = np.c_[(quad[:, 0]-k['cx'])/k['fx'], (quad[:, 1]-k['cy'])/k['fy'], np.ones(4)]
    corner_points = rays*model._depths(rays, model.normal, model.offset)[:, None]
    distance = config['approach_m']
    approach_base, negative_finger_base = source_tcp[:3, 0], -source_tcp[:3, 1]
    # Fixed rotation makes the confirmed axes camera +Z and camera +Y.
    forward = source_camera[:3, :3].T @ approach_base
    finger = source_camera[:3, :3].T @ negative_finger_base
    if not np.allclose(forward, [0, 0, 1], atol=1e-10, rtol=0) or not np.allclose(finger, [0, 1, 0], atol=1e-10, rtol=0):
        raise ValueError('Confirmed physical approach/finger convention changed')
    pure_points = corner_points-distance*forward
    pure_uv = pure_points[:, :2]/pure_points[:, 2:3]*[k['fx'], k['fy']]+[k['cx'], k['cy']]
    # Keep the ACTUAL baseline unchanged. For candidates solve the metric
    # camera-Y translation needed for every projected auxiliary corner <=709.
    shift = (max(0., float(np.max(pure_points[:, 1]-(709-k['cy'])*pure_points[:, 2]/k['fy'])))
             if distance > 0 else 0.)
    if shift:
        shift = float(np.nextafter(shift, math.inf))
    delta_base = distance*approach_base+shift*negative_finger_base
    target_ee = source_ee.copy()
    target_ee[:3, 3] += delta_base
    target_tcp, target_camera = target_ee @ ee_tcp, target_ee @ ee_camera
    points = pure_points-shift*finger
    uv = points[:, :2]/points[:, 2:3]*[k['fx'], k['fy']]+[k['cx'], k['cy']]
    mask_target, prediction = model.predict(target_camera, reference['desired_image_features']['theta_c2_deg_mod_180'])
    features = compute_moment_visual_features(mask_target, k)
    margin = margins(uv)
    visible = min(margin) >= 10.-1e-9
    low, high = reference['legacy_configuration']['experimental_optical_depth_bounds_m']
    if (not features['mask_valid'] or not features['mask_validity']['orientation_reliable']
            or np.min(points[:, 2]) < low or np.max(points[:, 2]) > high
            or distance > 0 and not visible):
        raise ValueError('Candidate projection, depth or visibility constraints failed')
    # The source camera frame is a fixed, measured reference frame. No new
    # ideal-object pose or calibrated TCP/contact origin is invented.
    source_camera_T_tcp = np.linalg.inv(source_camera) @ target_tcp
    goal = dict(schema=real_c2.SCHEMA, status=STATUS,
        experimental_mode='actual_trial04_measured_plane_transport', deployment_ready=False,
        physically_calibrated_tcp=False, physical_execution_authorized=False,
        perception_profile='C2', object_color='green', object_dimensions_m=reference['object_dimensions_m'],
        orientation_symmetry='C2', orientation_period_deg=180., image_size_px=[1280, 720], intrinsics=reference['intrinsics'],
        actual_endpoint_approach_inputs=copy.deepcopy(config), assumed_ee_T_tcp=ee_tcp,
        metric_task_adjustment=dict(inherited_d4=reference['metric_task_adjustment'],
            d4_correction_application_count=1, incremental_d4_correction_application_count=0,
            relative_translation_tcp_m=[distance, -shift, 0.], relative_translation_base_m=delta_base),
        actual_reference_base_T_ee=source_ee, actual_reference_base_T_camera=source_camera,
        base_T_ee_candidate=target_ee, base_T_tcp_candidate=target_tcp, base_T_camera_candidate=target_camera,
        solver=dict(success=True, method='existing CompletedC2Prediction measured-plane homography',
            reference_frame='actual Trial04 camera optical frame',
            nominal_tcp_distance_to_plane_along_approach_m=-(model.normal@source_camera_T_tcp[:3, 3]+model.offset)/(model.normal@forward),
            desired_ordered_corners_uv=uv, corner_depths_m=points[:, 2],
            nominal_optical_depth_m=float(np.mean(points[:, 2])), minimum_corner_depth_m=float(np.min(points[:, 2])),
            minimum_image_margin_px=min(margin), full_10px_projection_margin=visible,
            margins_lrtb_px=margin, pure_approach_margins_lrtb_px=margins(pure_uv)),
        policy=dict(minimum_image_border_margin_px=10.),
        corners_normalized=((uv-[k['cx'], k['cy']])/[k['fx'], k['fy']]).tolist(),
        raster_polygon_vertices_rounded_px=np.rint(uv).astype(np.int32).tolist(),
        raster_semantics='desired_mask is the measured silhouette transported analytically; four vertices describe auxiliary controller corners, not a replacement ideal rectangle',
        desired_image_features=dict(centroid_px=features['centroid_px'], area_px=features['area_px'],
            area_normalized=features['area_normalized'], rho=features['inverse_sqrt_area'],
            theta_c2_deg_mod_180=features['principal_angle_deg'] % 180.),
        desired_feature_vector_xg_yg_rho_theta_c2=[*features['centroid_normalized'],features['inverse_sqrt_area'],math.radians(features['principal_angle_deg'])],
        additional_negative_finger_axis_m=shift,
        depth_coverage='untested; unchanged runtime requires 35% ACTUAL measurements; mask/plane completion is not measured depth')
    return goal, mask_target


def validate_goal(goal):
    expected, mask = generate(goal['actual_endpoint_approach_inputs'])
    declared = copy.deepcopy(goal)
    desired_mask = declared.pop('desired_mask')
    actual_angle = declared['desired_feature_vector_xg_yg_rho_theta_c2'][3]
    expected_angle = expected['desired_feature_vector_xg_yg_rho_theta_c2'][3]
    if abs(wrap_orientation_error_deg(math.degrees(actual_angle), math.degrees(expected_angle), 'c2')) > 1e-8:
        raise ValueError('Trial04 C2 orientation differs modulo 180 degrees')
    declared['desired_feature_vector_xg_yg_rho_theta_c2'][3] = expected_angle
    if serial(declared) != serial(expected):
        raise ValueError('Trial04 candidate differs from its measured-pose translation/projection')
    real_c2.checked_source(desired_mask)
    if not np.array_equal(mask, cv2.imread(str(ROOT/desired_mask['path']), 0)):
        raise ValueError('Desired transported raster differs from its metric projection')
