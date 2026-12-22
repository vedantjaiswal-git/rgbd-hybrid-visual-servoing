#!/usr/bin/env python3
"""Replay saved RealIO observations; no ROS, camera, motion or gripper interface.

Print JSON to stdout; --output creates a NEW report, refusing overwrite.
Saved geometry can never authorize motion. See the November 6 diagnostic notes
for the optional measurement schema and the distinction between fit scatter
and calibrated uncertainty.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ibvs.dataset_B_fixed_cuboid.scripts.validate_moment_ibvs_on_dataset_B_observations import (  # noqa: E402
    fit_inverse_depth_plane,
)


def read(path):
    return json.loads(Path(path).read_text())


def source(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def saved_path(value):
    """Resolve saved absolute paths on this PC, or relocate their repo suffix."""
    path = Path(value)
    if path.exists():
        return path.resolve()
    parts = path.parts
    if 'thesis_ws' in parts:
        path = ROOT.joinpath(*parts[parts.index('thesis_ws')+1:])
    elif not path.is_absolute():
        path = ROOT / path
    return path.resolve(strict=True)


def vector(value, size=3):
    value = np.asarray(value, float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f'Expected {size} finite coordinates')
    return value


def unit(value):
    value = vector(value)
    if np.linalg.norm(value) <= 1e-12:
        raise ValueError('Zero direction/normal')
    return value / np.linalg.norm(value)


def transform(value):
    value = np.asarray(value, float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-8, rtol=0)):
        raise ValueError('Invalid rigid transform')
    return value


def finite_scalar(value, minimum=0.):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a measurement')
    value = float(value)
    if not np.isfinite(value) or value < minimum:
        raise ValueError('Invalid finite nonnegative measurement')
    return value


def point_at_pixel(uv, coefficients, k):
    ray = np.array([(uv[0]-k['cx'])/k['fx'], (uv[1]-k['cy'])/k['fy'], 1.])
    inverse_depth = float(ray @ coefficients)
    if inverse_depth <= 0 or not np.isfinite(inverse_depth):
        raise ValueError('Nonpositive plane-ray depth')
    return ray / inverse_depth


def approach_distance(point, plane_point, normal, approach, engagement):
    """Positive engagement places the fingertip below the upward top plane."""
    closing_rate = -float(normal @ approach)
    if closing_rate <= 1e-8:
        raise ValueError('Approach does not move into the top plane')
    separation = float(normal @ (point-plane_point))
    displacement = (separation+engagement)/closing_rate
    if displacement < 0:
        raise ValueError('Requested engagement is already exceeded')
    return separation, displacement


def measurement_provenance(record):
    if (not isinstance(record, dict) or record.get('kind') != 'measured'
            or not all(isinstance(record.get(k), str) and record[k].strip()
                       for k in ('method', 'date', 'reference'))):
        raise ValueError('Require measured provenance: kind, method, date, reference, uncertainty_m')
    return finite_scalar(record['uncertainty_m'])


def vertical_descent_mm(camera_surface_vertical_mm, camera_fingertip_offset_mm,
                        object_height_mm, engagement_mm=None, *, distance_is_vertical):
    """Scalar illustration only; optical Z is not accepted as vertical distance."""
    if distance_is_vertical is not True:
        raise ValueError('Transform optical depth into the descent frame before using this formula')
    distance = finite_scalar(camera_surface_vertical_mm)
    offset = finite_scalar(camera_fingertip_offset_mm)
    height = finite_scalar(object_height_mm)
    engagement = height/2 if engagement_mm is None else finite_scalar(engagement_mm)
    if min(distance, offset, height) <= 0 or engagement >= height:
        raise ValueError('Require positive geometry and engagement below the object height')
    gap = distance-offset
    if gap < 0:
        raise ValueError('Fingertip already below top: not an initial pre-grasp approach')
    return dict(camera_surface_vertical_mm=distance,
                camera_fingertip_vertical_offset_mm=offset,
                fingertip_surface_gap_mm=gap, object_height_mm=height,
                proposed_engagement_mm=engagement, total_descent_mm=gap+engagement,
                conditional_fingertip_table_clearance_mm=height-engagement,
                entire_finger_clearance_verified=False)


def vertical_assessment(report, offset_mm, engagement_mm, illustrative_surface_mm=None):
    """Keep operator illustration, archived frame conversion and calibration apart."""
    height_mm = 1000*report['object_dimensions_from_task_m'][2]
    # The 215 mm illustration belongs to blue P0, not every selected observation.
    if illustrative_surface_mm is None and report['object'] == 'blue':
        illustrative_surface_mm = 215.
    example = (vertical_descent_mm(illustrative_surface_mm, offset_mm, height_mm, engagement_mm,
                                  distance_is_vertical=True) if illustrative_surface_mm is not None else None)
    result = dict(operator_illustration=example, offset_status='OPERATOR PROVISIONAL, not ruler calibrated',
                  illustration_source='Explicit vertical-distance hypothesis; blue P0 default 215 mm, never inferred from optical Z',
                  engagement_status='Geometric hypothesis, not a validated grasp depth',
                  fresh_measured_depth_mm=None, measured_camera_fingertip_offsets_mm=None,
                  actual_gripper_opening_mm=None, lateral_cube_clearances_mm=None, nominal_maximum_opening_mm=140.,
                  nominal_maximum_opening_status='Operator-reported maximum, not actual opening',
                  optical_depth_used_as_vertical=False, execution_ready=False)
    if 'surface' in report:
        s = report['surface']
        camera = np.asarray(report['poses']['base_T_camera'])
        point, normal = np.asarray(s['point_base_m']), np.asarray(s['normal_base'])
        down = np.array([0., 0., -1.])
        angle = float(np.degrees(np.arccos(np.clip(camera[:3, 2] @ down, -1, 1))))
        result['camera_optical_axis_to_base_down_deg'] = angle
        result['optical_axis_exactly_parallel_to_descent'] = bool(np.allclose(camera[:3, 2], down, atol=1e-8, rtol=0))
        result['archived_measured_median_optical_depth_mm'] = 1000*s['median_optical_depth_m']
        if normal[2] <= 1e-8:
            raise ValueError('Top plane cannot support a base-vertical intersection')
        vertical = float(normal @ (camera[:3, 3]-point)/normal[2])
        result['camera_origin_to_fitted_plane_along_base_down_mm'] = 1000*vertical
        result['plane_conversion_scope'] = ('Plane intersection below camera origin; may be outside object. '
            'With tilt/lateral finger offsets, evaluate each measured contact point, not this scalar.')
    g = report.get('contact_geometry', {})
    if g.get('contact_geometry_source') is not None:
        cz = report['poses']['base_T_camera'][2][3]
        result['measured_camera_fingertip_offsets_mm'] = {
            row['name']: 1000*(cz-row['contact_point_base_m'][2]) for row in g['fingers']}
        result['offset_status'] = 'Derived from supplied measured EE-to-finger geometry at saved orientation'
        result['actual_gripper_opening_mm'] = 1000*g['opening_m']
        result['lateral_cube_clearances_mm'] = {key: 1000*value for key, value in g['lateral_cube_clearances_m'].items()}
    result['checks'] = dict(fresh_depth_and_joints=False,
        measured_fingertip_geometry=result['measured_camera_fingertip_offsets_mm'] is not None,
        actual_opening_known=result['actual_gripper_opening_mm'] is not None,
        contact_region_depth_support_reviewed=False, calibrated_uncertainty_bounds_available=False,
        full_finger_and_closure_clearance_verified=False, descent_path_verified=False)
    result['opening_requirement'] = ('For an edge-aligned blue cube: actual opening > 80 mm + two side margins; '
        'yaw increases required span. Use measured corners/jaw axis in contact_geometry for a numeric check.')
    return result


def cartesian_path_preview(trial, observation, descent_m, sample_count=21):
    """Offline fixed-orientation vertical IK knots and interpolated FK checks.

    No q targets are exported and no motion-interface function is called.
    Sampling is diagnostic resolution, not a continuous-path certificate.
    """
    if sample_count < 2 or sample_count > 101:
        raise ValueError('Preview sample count must be between 2 and 101')
    descent_m = finite_scalar(descent_m)
    if descent_m <= 0:
        raise ValueError('Require positive preview displacement')
    result = dict(execution_ready=False, command_generated=False, path_verified=False,
        control_mode='Single-capture visual open loop; joint safety feedback remains active',
        visual_updates_during_descent=0, trajectory_replanning_during_descent=False,
        input_descent_m=descent_m, input_status='HYPOTHETICAL until measured geometry is accepted',
        continuous_straightness_guaranteed=False, collision_clearance_verified=False,
        speed_timing_and_tracking_verified=False,
        limitations=['Archived state, provisional displacement',
                     'Sampled IK/FK and projection only, not continuous collision detection',
                     'Full fingers, camera, cables, table and closure sweep are not collision-modelled',
                     'No reviewed Cartesian speed, tracking-error or straightness tolerance supplied'])
    try:
        from types import SimpleNamespace
        from phase3_real_robot.hybrid.frozen_source import load
        from phase3_real_robot.hybrid.real_kinematics import RealKinematics
        from phase3_real_robot.hybrid.guards import validate_jacobian
        from phase3_real_robot.hybrid.trajectory import samples
        from phase3_real_robot.adapters.robot.ur10_jacobian_shadow import fk

        urdf = Path(trial)/'observations/robot_description.urdf'
        points_path = Path(observation['metric_dir'])/'top_points_base.npy'
        points = np.load(saved_path(points_path), allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 20 or not np.isfinite(points).all():
            raise ValueError('Missing/invalid saved measured top points for path projection')
        init = load('initializer', ['matrix_to_quat_wxyz', 'quat_wxyz_to_matrix', 'rotation_error_deg'])
        ee, camera = transform(observation['base_T_ee']), transform(observation['base_T_camera'])
        mount = np.linalg.inv(ee) @ camera
        kin = RealKinematics(urdf.read_text(), SimpleNamespace(initializer=init), mount)
        q0 = vector(observation['q'], 6)
        if not np.allclose(fk(kin.chain, q0), ee, atol=1e-5, rtol=0):
            raise ValueError('Saved URDF/joints do not reproduce the saved EE pose')
        quat = init.matrix_to_quat_wxyz(ee[:3, :3])
        positions = ee[:3, 3]+np.linspace(0, descent_m, sample_count)[:, None]*[0., 0., -1.]
        result.update(urdf=source(urdf), measured_points=source(saved_path(points_path)),
            desired_positions_base_m=positions.tolist(), fixed_ee_rotation=ee[:3, :3].tolist(),
            existing_guard_reference='RealIO.target_guards: joint limits, J condition<=15, depth>=0.16m, image margin>=0')
        qs = [q0]
        for position in positions[1:]:
            kin.set_seed(qs[-1])
            action, success = kin.compute_inverse_kinematics(target_position=position, target_orientation=quat)
            if not success:
                result.update(ik_passed=False, failed_knot=len(qs), ik_diagnostics=kin.last_ik_diagnostics)
                return result
            qs.append(action.joint_positions.copy())
        result.update(ik_passed=True, ik_knots=len(qs))
        k = observation['intrinsics']
        def assess(segments, projection):
            stats = dict(samples=0, joint_limits_passed=True, jacobian_passed=True,
                         peak_finite_jacobian_condition=0., rank_deficient_samples=0, maximum_lateral_deviation_m=0.,
                         maximum_orientation_deviation_deg=0., minimum_optical_depth_m=None,
                         minimum_image_margin_px=None, first_existing_guard_failure=None)
            for a, b in segments:
                for q in samples(dict(q_current=a, dq=b-a)):
                    record = kin.record(q)
                    pose = np.asarray(record['base_T_ee_link'])
                    stats['samples'] += 1
                    stats['joint_limits_passed'] &= bool(np.all(q >= kin.lower) and np.all(q <= kin.upper))
                    try:
                        validate_jacobian(record, 15.)
                    except ValueError:
                        stats['jacobian_passed'] = False
                    if record['condition_number'] is None:
                        stats['rank_deficient_samples'] += 1
                    else:
                        stats['peak_finite_jacobian_condition'] = max(stats['peak_finite_jacobian_condition'], record['condition_number'])
                    stats['maximum_lateral_deviation_m'] = max(stats['maximum_lateral_deviation_m'],
                        float(np.linalg.norm(pose[:2, 3]-ee[:2, 3])))
                    stats['maximum_orientation_deviation_deg'] = max(stats['maximum_orientation_deviation_deg'],
                        float(init.rotation_error_deg(pose[:3, :3], ee[:3, :3])))
                    if projection:
                        cam = pose @ mount
                        pc = (points-cam[:3, 3]) @ cam[:3, :3]
                        z = pc[:, 2]
                        if np.any(z <= 0):
                            raise ValueError('Top points pass behind camera during hypothetical descent')
                        uv = pc[:, :2]/z[:, None]*[k['fx'], k['fy']]+[k['cx'], k['cy']]
                        margin = float(np.min(np.c_[uv, [k['width']-1, k['height']-1]-uv]))
                        minimum = float(z.min())
                        for key, value in [('minimum_image_margin_px', margin), ('minimum_optical_depth_m', minimum)]:
                            stats[key] = value if stats[key] is None else min(stats[key], value)
                        if stats['first_existing_guard_failure'] is None and (margin < 0 or minimum < .16):
                            stats['first_existing_guard_failure'] = dict(ee_downward_displacement_m=float(ee[2, 3]-pose[2, 3]),
                                image_margin_px=margin, minimum_optical_depth_m=minimum)
            return stats
        result['segmented_joint_interpolation'] = assess(zip(qs[:-1], qs[1:]), True)
        result['single_joint_interpolation_comparison'] = assess([(qs[0], qs[-1])], False)
        s = result['segmented_joint_interpolation']
        result['sampled_existing_pregrasp_guards_passed'] = bool(s['joint_limits_passed'] and s['jacobian_passed']
            and s['minimum_optical_depth_m'] >= .16 and s['minimum_image_margin_px'] >= 0)
        result['sampled_robot_kinematics_passed'] = bool(s['joint_limits_passed'] and s['jacobian_passed'])
        result['pregrasp_projection_checks_are_open_loop_execution_gates'] = False
        result['projection_scope'] = ('Predictions from the single saved observation only. FOV/depth-envelope exit '
            'is expected for an open-loop final descent; it is not a request for recapture or visual replanning. '
            'Collision, path tracking, clearance and stopping must still be verified separately.')
    except (ImportError, ValueError, RuntimeError, OSError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        result['preview_error'] = f'{type(exc).__name__}: {exc}'
    return result


def endpoint(trial):
    trial = Path(trial).resolve(strict=True)
    summary, config = read(trial/'summary.json'), read(trial/'run_config.json')
    decision = read(trial/Path(summary['decision_file']).parent.name/'decision.json')
    # Select the accepted decision observation, never the lexically last capture.
    observation_path = saved_path(decision['observation_path'])
    if trial not in observation_path.parents:
        raise ValueError('Decision observation belongs to a different trial')
    return summary, config, observation_path, read(observation_path)


def surface(observation, folder, *, ransac_inliers=False, capture_folder=None):
    k = observation['intrinsics']
    mask_path = folder/'target_association/top_surface_mask.png'
    depth_path = (folder/'capture' if capture_folder is None else Path(capture_folder))/'depth.npy'
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    depth_raw = np.load(depth_path, allow_pickle=False)
    if (mask is None or mask.shape != depth_raw.shape
            or mask.shape != (k['height'], k['width']) or depth_raw.dtype != np.uint16
            or observation['capture_metadata']['depth_saved_type'] != 'transformed_depth_to_color'):
        raise ValueError('Require original color-aligned uint16 mm depth and matching mask')
    depth = depth_raw.astype(float)*.001
    mask = mask > 0
    valid = mask & np.isfinite(depth) & (depth > .05) & (depth < 5.)
    recorded = observation['perception']['plane_info']
    support_source = 'Valid measured pixels inside completed top mask'
    if ransac_inliers:
        # Recover measured inliers from this capture's selected target and plane.
        # The saved plane-mask image has morphology/contour filling; membership
        # must additionally be checked against the actual measured depth.
        selected_path = folder/'target_association/selected_component_mask.png'
        selected = cv2.imread(str(selected_path), cv2.IMREAD_GRAYSCALE)
        if selected is None or selected.shape != mask.shape:
            raise ValueError('Missing matching selected-target mask for measured RANSAC support')
        rn = vector([recorded['plane_normal_'+axis] for axis in 'xyz'])
        rd = finite_scalar(recorded['plane_d'], minimum=-np.inf)
        length = float(np.linalg.norm(rn))
        tolerance = finite_scalar(recorded['ransac_distance_threshold'])
        if length <= 1e-12 or tolerance != .006:
            raise ValueError('Invalid plane or changed frozen 6 mm RANSAC threshold')
        vv, uu = np.indices(depth.shape)
        distance = np.abs(depth*((uu-k['cx'])/k['fx']*rn[0]
                          +(vv-k['cy'])/k['fy']*rn[1]+rn[2])+rd)/length
        valid &= (selected > 0) & (distance < tolerance)
        if not np.any(valid):
            raise ValueError('No valid measured target top-surface RANSAC inliers')
        support_source = 'Same-frame selected cube + completed top region + measured 6 mm RANSAC inliers'
    fit = fit_inverse_depth_plane(depth, valid if ransac_inliers else mask, k)
    v, u = np.nonzero(valid)
    rays = np.c_[(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], np.ones(len(u))]
    if np.linalg.matrix_rank(rays, tol=1e-9) != 3:
        raise ValueError('Measured support does not span a 2D plane')
    coefficients = vector(fit['inverse_depth_plane'])
    inverse = rays @ coefficients
    if np.any(inverse <= 0):
        raise ValueError('Plane has invalid depths over measured support')
    camera = transform(observation['base_T_camera'])
    normal_camera = unit(coefficients)
    normal_base = camera[:3, :3] @ normal_camera
    if normal_base[2] < 0:  # Reporting sign convention only, not a table calibration.
        normal_camera, normal_base = -normal_camera, -normal_base
    centroid_uv = np.array([np.nonzero(mask)[1].mean(), np.nonzero(mask)[0].mean()])
    center_camera = point_at_pixel(centroid_uv, coefficients, k)
    center_base = camera[:3, :3] @ center_camera+camera[:3, 3]
    hull = cv2.convexHull(np.c_[u, v].astype(np.float32))
    def support_distance(uv):
        return float(cv2.pointPolygonTest(hull, tuple(map(float, uv)), True))
    quadrants = (u < centroid_uv[0]).astype(int)+2*(v < centroid_uv[1]).astype(int)
    counts = np.bincount(quadrants, minlength=4)[[3, 2, 1, 0]]
    points = rays*depth[valid, None]
    residual = np.abs((points-center_camera) @ normal_camera)
    recorded = observation['perception']['plane_info']
    rn = vector([recorded['plane_normal_'+axis] for axis in 'xyz'])
    rd = float(recorded['plane_d'])
    recorded_z = -rd/(rays @ rn)
    if not np.isfinite(recorded_z).all() or np.any(recorded_z <= 0):
        raise ValueError('Recorded RANSAC plane invalid over measured support')
    comparison = np.abs(recorded_z-1/inverse)
    center_ransac = -rd/float(rn @ (center_camera/center_camera[2]))
    corners = observation['coarse_state']['current_ordered_corners_uv']
    corner_points = [point_at_pixel(uv, coefficients, k) for uv in corners]
    report = dict(
        depth_source=source(depth_path), mask_source=source(mask_path),
        measured_support_source=support_source,
        ransac_comparison_is_diagnostic_only=ransac_inliers,
        valid_pixels=int(valid.sum()), completed_mask_pixels=int(mask.sum()),
        valid_fraction=float(valid.sum()/mask.sum()), median_optical_depth_m=float(np.median(depth[valid])),
        measured_quadrant_pixels_tl_tr_bl_br=counts.tolist(),
        measured_support_hull_area_px2=float(cv2.contourArea(hull)),
        measured_support_ray_design_condition=float(np.linalg.cond(rays)),
        measured_support_pixel_spans_xy=[int(np.ptp(u)), int(np.ptp(v))],
        centroid_support_signed_distance_px=support_distance(centroid_uv),
        centroid_extrapolated=support_distance(centroid_uv) < 0,
        corners_support_signed_distance_px=[support_distance(uv) for uv in corners],
        point_base_m=center_base.tolist(), normal_base=normal_base.tolist(),
        point_camera_m=center_camera.tolist(), normal_camera=normal_camera.tolist(),
        inverse_depth_fit=fit, recorded_ransac=recorded,
        orthogonal_residual_median_p95_m=np.percentile(residual, [50, 95]).tolist(),
        ransac_vs_inverse_fit_depth_difference_median_p95_m=np.percentile(comparison, [50, 95]).tolist(),
        centroid_ransac_vs_inverse_fit_depth_difference_m=abs(center_ransac-center_camera[2]),
        corners_base_m=[(camera[:3, :3] @ p+camera[:3, 3]).tolist() for p in corner_points],
        depth_counting='Only original valid sensor depth counts as measured; plane center/corners are estimates',
        uncertainty='Residuals/model disagreement are descriptive, not calibrated error bounds; single frame only',
        low_coverage_is_not_an_automatic_rejection=True,
    )
    return report, center_base, normal_base


def contact_geometry(geometry, observation, plane_point, normal, object_name):
    missing, checks = [], {}
    result = dict(contact_geometry_source=None, ee_T_tcp=None, base_T_tcp=None,
                  fingers=[dict(name=n, separation_m=None, required_approach_m=None,
                                minimum_final_table_clearance_m=None) for n in ('left', 'right')],
                  engagement_m=None, candidate_approach_m=None, table_clearance_verified=False)
    ee = transform(observation['base_T_ee'])
    approach = ee[:3, 0]  # Documented camera +Z / EE +X hypothesis, never approval.
    result['approach_source'] = 'nominal EE +X (camera +Z); physical direction not measured/approved'
    if not geometry:
        missing.extend(['Measured EE-to-left/right fingertip contact points and full finger envelopes at this opening',
                        'Measured TCP frame (optional for direct EE-to-finger geometry)',
                        'Measured jaw axis/opening, object dimensions, side clearance and engagement selection',
                        'Measured table plane/uncertainty and required finger-to-table margin',
                        'Measured approach direction and contact-geometry uncertainty'])
    else:
        if geometry.get('object') != object_name:
            raise ValueError('Measurement object does not match selected object')
        uncertainty = measurement_provenance(geometry['provenance'])
        result['contact_geometry_source'] = geometry['provenance']
        result['contact_geometry_uncertainty_m'] = uncertainty
        approach = ee[:3, :3] @ unit(geometry['approach_axis_ee'])
        result['approach_source'] = 'measurement record approach_axis_ee; no execution authorization'
        if geometry.get('ee_T_tcp') is not None:
            tcp = transform(geometry['ee_T_tcp'])
            result.update(ee_T_tcp=tcp.tolist(), base_T_tcp=(ee @ tcp).tolist())
        engagement = finite_scalar(geometry['engagement_m'])
        opening = finite_scalar(geometry['opening_m'])
        dimensions = vector(geometry['object_dimensions_m'])
        measurement_provenance(geometry['object_dimensions_provenance'])
        if np.any(dimensions <= 0):
            raise ValueError('Object dimensions must be positive')
        clearance = finite_scalar(geometry['side_clearance_each_m'])
        jaw_axis = ee[:3, :3] @ unit(geometry['jaw_axis_ee'])
        corners = np.asarray(geometry['object_top_corners_base_m'], float)
        if corners.shape != (4, 3) or not np.isfinite(corners).all():
            raise ValueError('Require four measured object top corners in base frame')
        span = float(np.ptp(corners @ jaw_axis))
        checks['jaw_opening_exceeds_projected_width_plus_margins'] = opening > span+2*clearance
        checks['engagement_less_than_object_height'] = engagement < dimensions[2]
        result.update(engagement_m=engagement, opening_m=opening,
                      projected_object_width_m=span,
                      required_opening_lower_bound_m=span+2*clearance)
        fingers = geometry['fingers']
        if len(fingers) != 2 or {f['name'] for f in fingers} != {'left', 'right'}:
            raise ValueError('Require distinct left AND right fingers')
        rows, envelopes = [], []
        for f in fingers:
            p = ee[:3, :3] @ vector(f['contact_point_ee_m'])+ee[:3, 3]
            lo, hi = vector(f['envelope_min_ee_m']), vector(f['envelope_max_ee_m'])
            if np.any(lo >= hi):
                raise ValueError('Finger envelope must have positive extent on all axes')
            vertices = np.array(list(itertools.product(*zip(lo, hi))))
            envelopes.append(vertices @ ee[:3, :3].T+ee[:3, 3])
            separation, distance = approach_distance(p, plane_point, normal, approach, engagement)
            rows.append(dict(name=f['name'], contact_point_base_m=p.tolist(), separation_m=separation,
                             required_approach_m=distance))
        candidate = max(row['required_approach_m'] for row in rows)
        pad_coordinates = np.array([row['contact_point_base_m'] for row in rows]) @ jaw_axis
        object_coordinates = corners @ jaw_axis
        lateral = dict(negative_jaw_axis=float(object_coordinates.min()-pad_coordinates.min()),
                       positive_jaw_axis=float(pad_coordinates.max()-object_coordinates.max()))
        checks['both_lateral_cube_clearances'] = min(lateral.values()) >= clearance
        result['lateral_cube_clearances_m'] = lateral
        result['opening_vs_contact_span_difference_m'] = abs(float(np.ptp(pad_coordinates))-opening)
        checks['opening_and_contact_span_consistent'] = result['opening_vs_contact_span_difference_m'] <= 2*uncertainty
        checks['approach_within_supplied_bound'] = candidate <= finite_scalar(geometry['maximum_approach_m'])
        table = geometry['table_plane_base']
        table_uncertainty = measurement_provenance(table['provenance'])
        raw_n = vector(table['normal'])
        tn = unit(raw_n)
        td = float(table['d_m'])/np.linalg.norm(raw_n)
        if not np.isfinite(td) or tn @ normal <= 0:
            raise ValueError('Table plane must face the same upward half-space as the object top')
        margin = finite_scalar(geometry['minimum_table_clearance_m'])
        for row, envelope in zip(rows, envelopes):
            c0 = float(np.min(envelope @ tn+td))
            c1 = c0+candidate*float(tn @ approach)
            row.update(minimum_initial_table_clearance_m=c0, minimum_final_table_clearance_m=c1,
                       clearance_minus_supplied_uncertainties_m=min(c0, c1)-uncertainty-table_uncertainty,
                       resulting_engagement_m=candidate*(-float(normal @ approach))-row['separation_m'])
            checks[row['name']+'_table_clearance'] = row['clearance_minus_supplied_uncertainties_m'] >= margin
            checks[row['name']+'_engagement_bound'] = row['resulting_engagement_m'] <= finite_scalar(geometry['maximum_engagement_m'])
        result.update(fingers=rows, candidate_approach_m=candidate,
                      table_clearance_verified=False,
                      table_clearance_scope='Two static finger boxes under linear translation; supplied uncertainties only, no FK error bound or swept robot/camera/closure model')
    result.update(approach_unit_base=approach.tolist(), checks=checks)
    return result, missing


def diagnose(trial, object_name, geometry=None, *, illustrative_offset_mm=140., engagement_mm=None,
             illustrative_surface_mm=None, preview_descent=False, preview_samples=21):
    summary, config, op, obs = endpoint(trial)
    profile = 'D4' if object_name == 'blue' else 'C2'
    if obs['perception_profile'] != profile or (profile == 'C2' and config.get('c2_object') != 'green'):
        raise ValueError('Selected object differs from saved perception configuration')
    ee, camera = transform(obs['base_T_ee']), transform(obs['base_T_camera'])
    mount = np.linalg.inv(ee) @ camera
    missing = ['Fresh stationary endpoint RGB-D/joint feedback: this is an archived observation',
               'Reviewed spatial support/extrapolation and calibrated surface/mount error bounds',
               'Full arm/gripper/camera/cable swept clearance, gripper status and operator motion authorization']
    report = dict(schema='saved_pregrasp_grasp_geometry_v1', object=object_name,
                  reference_trial=str(Path(trial).resolve()), observation=source(op),
                  historical_pregrasp_accepted=summary.get('precision_operational_converged') is True,
                  saved_stop_reason=summary.get('stop_reason'),
                  visual_residuals=summary.get('precision_operational_diagnostics'),
                  provenance=dict(summary=source(Path(trial)/'summary.json'),
                                  run_config=source(Path(trial)/'run_config.json'),
                                  runner=config.get('runner_source'), goal=summary.get('goal')),
                  poses=dict(base_T_ee=ee.tolist(), base_T_camera=camera.tolist(),
                             derived_ee_T_camera=mount.tolist(),
                             camera_mount_status='empirical axes; nominal translation, not contact calibration',
                             actual_tcp_pose_known=False),
                  object_dimensions_from_task_m=[.08, .08, .04] if object_name == 'blue' else [.12, .05, .04],
                  object_dimensions_status='documented task dimensions; no independent metrology uncertainty',
                  archived_observation_guards=obs.get('physical_observation_guards'),
                  archived_stationary_capture=obs.get('stationary_capture'),
                  readiness='NOT READY', execution_ready=False, actuator_commands_generated=False)
    report['approach_calculation'] = 's=(n dot (finger-plane_point)+engagement)/(-n dot approach); metres, base frame'
    report['uncertainty_assessment'] = dict(calibrated_surface_error_bound_m=None,
        temporal_consistency_assessed=False, calibrated_mount_error_bound_m=None,
        temporal_recapture_required_by_this_protocol=False,
        spatial_support_accepted_for_grasp=False,
        reason='No reviewed contact-region support/extrapolation or uncertainty limits supplied; never motion-ready')
    report['grasp_sequence_protocol'] = dict(
        pregrasp='Existing closed-loop A6/A8 precision stopping, unchanged',
        approach='One stationary fresh RGB-D observation, one geometry/path calculation, operator authorization',
        accepted_rgbd_observations_for_final_approach=1,
        geometry_and_path_calculations_per_attempt=1,
        invalid_observation_policy='Abort attempt; no automatic visual recapture/retry',
        rgbd_updates_during_descent=0, visual_servoing_during_descent=False,
        replanning_during_descent=False, joint_feedback_and_stopping_monitoring=True,
        after_descent='Stop verification, separately authorized closure; lift only after grasp confirmation',
        implemented_scope='Offline calculation and preview only; no capture or executor is implemented here')
    if not report['historical_pregrasp_accepted']:
        missing.append('Reference trial did not finish with accepted precision pre-grasp')
    if not obs.get('stationary_capture') or not obs.get('physical_observation_guards', {}).get('passed'):
        missing.append('Saved observation fails stationarity/physical observation checks')
    try:
        goal_path = saved_path(summary['goal']['path'])
        if source(goal_path)['sha256'] != summary['goal']['sha256']:
            raise ValueError('Reference goal hash differs from the successful trial')
        dimensions = vector(read(goal_path)['object_dimensions_m'])
        if np.any(dimensions <= 0):
            raise ValueError('Invalid goal object dimensions')
        report['object_dimensions_from_task_m'] = dimensions.tolist()
        report['object_geometry_source'] = source(goal_path)
        s, point, normal = surface(obs, op.parent)
        report['surface'] = s
        if min(s['corners_support_signed_distance_px']) < 0:
            missing.append('Top corners extend beyond measured-depth support; contact-region extrapolation requires review')
        g, unknown = contact_geometry(geometry, obs, point, normal, object_name)
        report['contact_geometry'] = g
        report['poses']['actual_tcp_pose_known'] = g['base_T_tcp'] is not None
        missing.extend(unknown)
        missing.extend('Failed calculation check: '+name for name, passed in g['checks'].items() if not passed)
    except (ValueError, RuntimeError, KeyError, OSError, TypeError, np.linalg.LinAlgError) as exc:
        report['geometry_error'] = f'{type(exc).__name__}: {exc}'
        missing.append('Geometry calculation incomplete/invalid; no executable result')
    report['vertical_grasp_assessment'] = vertical_assessment(report, illustrative_offset_mm, engagement_mm, illustrative_surface_mm)
    if preview_descent and 'surface' in report and 'geometry_error' not in report:
        g = report['contact_geometry']
        example = report['vertical_grasp_assessment']['operator_illustration']
        if g['contact_geometry_source'] is not None:
            if not np.allclose(g['approach_unit_base'], [0, 0, -1], atol=1e-8, rtol=0) or not all(g['checks'].values()):
                report['cartesian_descent_preview'] = dict(path_verified=False, execution_ready=False,
                    preview_error='Measured geometry fails static checks or approach is not base-vertical')
            else:
                report['cartesian_descent_preview'] = cartesian_path_preview(trial, obs, g['candidate_approach_m'], preview_samples)
                report['cartesian_descent_preview']['input_status'] = 'Conditional supplied measured geometry; archived state, not authorized motion'
        elif example is not None:
            # The operator illustration is deliberately not promoted to a measured target.
            report['cartesian_descent_preview'] = cartesian_path_preview(trial, obs, example['total_descent_mm']*.001, preview_samples)
        else:
            report['cartesian_descent_preview'] = dict(path_verified=False, execution_ready=False,
                preview_error='Supply a vertical-distance hypothesis or measured contact geometry for this object')
    else:
        report['cartesian_descent_preview'] = dict(path_verified=False, execution_ready=False,
            reason='No valid nonexecuting path preview requested/available')
    report['missing_or_unverified'] = missing
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--object', choices=('blue', 'green'), required=True)
    parser.add_argument('--geometry', type=Path, help='Optional measured geometry JSON; never nominal offsets')
    parser.add_argument('--illustrative-offset-mm', type=float, default=140., help='Operator provisional example only; never calibration')
    parser.add_argument('--illustrative-surface-vertical-mm', type=float, help='Explicit vertical-distance hypothesis; blue P0 default 215 mm')
    parser.add_argument('--engagement-mm', type=float, help='Hypothesis; default half the task object height')
    parser.add_argument('--preview-descent', action='store_true', help='Offline hypothetical Cartesian/IK preview, no actuator interface')
    parser.add_argument('--preview-samples', type=int, default=21, help='Diagnostic IK knots, not a safety guarantee')
    parser.add_argument('--output', type=Path, help='Create NEW JSON report; default stdout only')
    args = parser.parse_args()
    try:
        report = diagnose(args.trial.resolve(strict=True), args.object,
                          read(args.geometry) if args.geometry else None,
                          illustrative_offset_mm=args.illustrative_offset_mm, engagement_mm=args.engagement_mm,
                          illustrative_surface_mm=args.illustrative_surface_vertical_mm,
                          preview_descent=args.preview_descent, preview_samples=args.preview_samples)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        report = dict(readiness='NOT READY', execution_ready=False,
                      actuator_commands_generated=False, input_error=f'{type(exc).__name__}: {exc}')
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as stream:
            stream.write(text)
    print(text, end='')
    return 2 if 'input_error' in report or 'geometry_error' in report else 0


if __name__ == '__main__':
    raise SystemExit(main())
