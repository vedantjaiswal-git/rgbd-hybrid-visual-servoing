"""Explicit red-only analytical C2 geometry from freshly measured workbench support.

Raw sensor depth is never filled. The inherited C2 parameter bundle remains
pinned; its object-depth admission is replaced, visibly, by this separate policy.
"""
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from phase3_real_robot.grasp.blue_p0_sequence import require, DEPTH_DISAGREEMENT_M
from phase3_real_robot.grasp.red_workspace_surface import estimate_workspace_surface, PRIOR
from phase3_real_robot.hybrid.frozen_source import ROOT, bind, source_record, write_json

NAME = 'red-direct-with-workspace-fallback-c2-v1'


def policy_record():
    return dict(name=NAME, object='red', dimensions_m=[.15, .05, .04],
                source=source_record(Path(__file__)),
                estimator=source_record(ROOT/'phase3_real_robot/grasp/red_workspace_surface.py'),
                historical_calibration=source_record(PRIOR),
                selection='Direct object first; same-capture independently measured workspace fallback on depth/plane failure only',
                reconstructed_depth_counted_as_measured=False,
                historical_reference_used_for_admission=False,
                acceptance='Fresh measured table: robust fit, four-side support, independent fits, horizontal normal and red footprint')


def validate_args(args):
    if not getattr(args, 'red_workspace_reference', False):
        return
    require(args.perception_profile == 'C2' and args.c2_object == 'red'
            and args.c2_execution_profile == 'c2-d4-optimized-precision-depth35-v4'
            and args.controller == 'phase2' and args.require_home
            and args.a8_precision_pregrasp_5 and args.a8_convergence_policy == 'operational-pregrasp',
            'Workspace policy requires explicit red HOME-start C2 precision protocol')
    from phase3_real_robot.grasp.red_p0_sequence import GOAL, GOAL_SHA
    from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import source
    require(Path(args.goal_json).resolve() == GOAL and source(GOAL)['sha256'] == GOAL_SHA,
            'Workspace policy requires the exact existing red goal')


def extract_rgb(capture, output):
    """Use established red HSV/morphology; reject ambiguous RGB identities."""
    from phase3_real_robot.adapters.perception import real_target_association as a
    rgb = cv2.imread(str(capture/'rgb.png'))
    raw = np.load(capture/'depth.npy', allow_pickle=False)
    require(rgb is not None and raw.dtype == np.uint16 and raw.shape == rgb.shape[:2],
            'Workspace RGB/depth acquisition mismatch')
    depth = raw.astype(float)*.001
    hsv = a.frozen_hsv_mask_all_components(rgb, 'red')
    records = [r for r in a.enumerate_components(hsv, depth) if r['area'] >= 1000]
    require(len(records) == 1, 'Workspace red RGB identity absent or ambiguous')
    record = records[0]
    mask = np.zeros(raw.shape, np.uint8)
    cv2.drawContours(mask, [record['_contour']], -1, 255, -1)
    features, _ = a.FROZEN.features_from_mask(mask)
    output.mkdir(parents=True, exist_ok=True)
    for name in ('selected_component_mask.png', 'top_surface_mask.png'):
        require(cv2.imwrite(str(output/name), mask), 'Could not save RGB object mask')
    summary = dict(rgb=str((capture/'rgb.png').resolve()), depth=str((capture/'depth.npy').resolve()),
                   depth_scale=.001, depth_mode='mm_to_m', features=features,
                   selected_component=a.clean_record(record), components=[a.clean_record(record)],
                   association_policy='unique_red_RGB_component_plus_independent_measured_workspace',
                   c2_top_surface_completion=dict(enabled=True, active=False,
                       method='RGB extent; metric top comes from measured workbench plus 40 mm'),
                   workspace_reference_policy=policy_record())
    write_json(output/'summary.json', summary)


def _direct_geometry(capture, perception, observation):
    """Existing measured red surface, including 35% coverage and shared fit guards."""
    from phase3_real_robot.adapters.perception import real_target_association as a
    from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import surface, source
    raw = np.load(capture/'depth.npy', allow_pickle=False)
    depth = raw.astype(float)*.001
    selected = cv2.imread(str(perception/'selected_component_mask.png'), 0)
    require(selected is not None and np.count_nonzero(selected) > 0, 'Missing red RGB mask')
    valid = (selected > 0) & (raw > 50) & (raw < 5000)
    require(np.count_nonzero(valid)/np.count_nonzero(selected) >= .35, 'Direct red measured depth below 35%')
    k = observation['intrinsics']
    pm, plane = a.FROZEN.make_ransac_plane_mask(selected, depth, k['fx'], k['fy'], k['cx'], k['cy'])
    top, _, _ = a.apply_c2_top_surface_completion(a.FROZEN.make_convex_hull_mask(pm), selected,
                                                depth_m=depth, plane_info=plane)
    valid = (top > 0) & (raw > 50) & (raw < 5000)
    require(np.count_nonzero(top) > 0 and np.count_nonzero(valid)/np.count_nonzero(top) >= .35,
            'Direct filtered red depth below 35%')
    require(cv2.imwrite(str(perception/'top_surface_mask.png'), top), 'Could not save measured top mask')
    contour = a.FROZEN.largest_contour(top)
    obs = dict(observation, capture_metadata=json.loads((capture/'metadata.json').read_text()),
               perception=dict(plane_info=plane), coarse_state=dict(current_ordered_corners_uv=cv2.boxPoints(cv2.minAreaRect(contour))))
    report, _, _ = surface(obs, perception.parent, ransac_inliers=True, capture_folder=capture)
    require(report['normal_base'][2] >= np.cos(np.radians(5.))
            and report['orthogonal_residual_median_p95_m'][1] <= .005
            and not report['centroid_extrapolated'] and report['centroid_support_signed_distance_px'] > 0
            and report['measured_support_ray_design_condition'] <= 1e4, 'Direct red plane/support quality failed')
    corners = np.asarray(report['corners_base_m'])
    edges = np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)
    require(np.all(abs(np.sort(edges)-[.05, .05, .15, .15]) <= .012), 'Direct red footprint inconsistent')
    n = np.asarray(report['normal_camera']); d = -float(n @ report['point_camera_m'])
    report.update(selected_surface_source='direct-object', top_plane_camera=dict(normal=n.tolist(), d=d),
                  surface_estimation='direct_measured_red_top', direct_acceptance_passed=True,
                  intrinsics=k, base_T_camera=np.asarray(observation['base_T_camera']).tolist(),
                  rgb_source=source(capture/'rgb.png'),
                  footprint_edges_m=edges.tolist(), object_measured_depth_fraction=float(np.count_nonzero(valid)/np.count_nonzero(top)),
                  object_depth_35_passed=True, reconstructed_depth_counted_as_measured=False)
    return report


def geometry(io, capture, perception, observation):
    try:
        report = _direct_geometry(capture, perception, observation)
        trigger = None
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
        trigger = str(exc)
        # Discard any rejected depth-veto mask; fallback image features are RGB-only.
        rgb_mask = cv2.imread(str(perception/'selected_component_mask.png'), 0)
        require(rgb_mask is not None and cv2.imwrite(str(perception/'top_surface_mask.png'), rgb_mask), 'Could not restore RGB mask')
        report, _, _ = estimate_workspace_surface(observation, capture)
        report['selected_surface_source'] = 'workspace-table'
    report['fallback_trigger'] = trigger
    report['policy'] = policy_record()
    report['capture_folder'] = str(capture.resolve())
    from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import source
    report['mask_source'] = source(perception/'top_surface_mask.png')
    return report


def plane_depths(report, uv, k):
    n = np.asarray(report['top_plane_camera']['normal'], float)
    d = float(report['top_plane_camera']['d'])
    uv = np.asarray(uv, float)
    rays = np.c_[(uv[:, 0]-k['cx'])/k['fx'], (uv[:, 1]-k['cy'])/k['fy'], np.ones(len(uv))]
    z = -d/(rays @ n)
    require(np.isfinite(z).all() and np.all((z > .05) & (z < 5.)), 'Invalid workspace top-plane depths')
    return z, rays


def validate_observation(observation):
    """Bind the accepted fit to this capture, pose, calibration and unchanged raw depth."""
    report = observation['workspace_surface']
    require(observation.get('red_workspace_reference') is True and report['policy'] == policy_record(),
            'Workspace policy/source changed')
    selected = report['selected_surface_source']
    if selected == 'direct-object':
        require(report['direct_acceptance_passed'] is True and report['object_depth_35_passed'] is True
                and report['object_measured_depth_fraction'] >= .35
                and report['orthogonal_residual_median_p95_m'][1] <= .005
                and not report['centroid_extrapolated']
                and report['centroid_support_signed_distance_px'] > 0
                and report['measured_support_ray_design_condition'] <= 1e4,
                'Direct red support/plane acceptance failed')
    else:
        require(selected == 'workspace-table' and report['workspace_acceptance_passed'] is True
                and report['object_height_m'] == .04, 'Workspace acceptance/height invalid')
        require(report['table_measured_inliers'] >= 591
            and min(report['table_measured_quadrant_pixels_tl_tr_bl_br']) >= 591
            and report['orthogonal_residual_median_p95_m'][1] <= .005
            and np.ptp(report['independent_table_ray_depths_m']) <= .005
            and report['measured_support_ray_design_condition'] <= 1e4
            and not report['centroid_extrapolated']
            and report['centroid_support_signed_distance_px'] > 0,
                'Workspace support, quality or consistency failed')
    require(np.asarray(report['normal_base'])[2] >= np.cos(np.radians(5.)), 'Workspace top tilt failed')
    require(np.allclose(report['base_T_camera'], observation['base_T_camera'], atol=1e-10, rtol=0)
            and report['intrinsics'] == observation['intrinsics'], 'Workspace pose/intrinsics mismatch')
    from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import source
    capture = Path(report['capture_folder'])
    require(Path(observation['perception']['rgb']).resolve() == capture/'rgb.png'
            and Path(observation['perception']['depth']).resolve() == capture/'depth.npy',
            'Workspace fit belongs to another observation')
    require(report['depth_source'] == source(capture/'depth.npy')
            and report['rgb_source'] == source(capture/'rgb.png'), 'Workspace source pixels changed')
    require(report['mask_source'] == source(observation['mask_path'])
            and np.array_equal(observation['mask'], cv2.imread(str(observation['mask_path']), 0)),
            'Accepted RGB mask changed')
    plane = observation['perception']['plane_info']
    require(np.allclose([plane['plane_normal_'+a] for a in 'xyz'],
                        report['top_plane_camera']['normal'], atol=1e-10, rtol=0)
            and abs(plane['plane_d']-report['top_plane_camera']['d']) < 1e-10,
            'A6/A8/grasp plane geometry differs')
    measured = np.load(capture/'depth.npy', allow_pickle=False).astype(np.float32)*.001
    require(np.array_equal(np.asarray(observation['depth_m'], dtype=np.float32), measured), 'Raw depth was modified or filled')
    if selected == 'workspace-table':
        require(np.allclose(report['top_plane_camera']['normal'], report['table_plane_camera']['normal'])
                and abs(report['top_plane_camera']['d']-(report['table_plane_camera']['d']-.04)) < 1e-12,
                'Workspace top is not the 40 mm normal offset')
    return report


def surface_provider(observation, folder, *, ransac_inliers=True):
    report = validate_observation(observation)
    return report, np.asarray(report['point_base_m']), np.asarray(report['normal_base'])


def configure_local(local):
    """Reuse frozen RGB features, analytical interaction/controller and all non-depth gates."""
    original_observe = local.observe_state
    original_admission = local.s.routing.local_entry_diagnostics
    active = {}

    def fit(depth, mask, intrinsics):
        observation = active['observation']; report = validate_observation(observation)
        require(np.allclose(depth, observation['depth_m'], atol=1e-7, rtol=0), 'A8 read a different depth image')
        n = np.asarray(report['top_plane_camera']['normal']); d = report['top_plane_camera']['d']
        count = int(np.count_nonzero((mask > 0) & np.isfinite(depth) & (depth > .05) & (depth < 5.)))
        v, u = np.where(mask > 0); z, _ = plane_depths(report, np.c_[u, v], intrinsics)
        return dict(inverse_depth_plane=(-n/d).tolist(), median_depth_m=float(np.median(z)),
                    valid_pixel_count=count, valid_fraction=count/max(np.count_nonzero(mask), 1),
                    plane_residual_rmse_inverse_m=None,
                    plane_inlier_fraction=(report['table_measured_inliers']/report['table_candidate_pixels']
                        if report['selected_surface_source'] == 'workspace-table' else report['inverse_depth_fit']['plane_inlier_fraction']),
                    depth_geometry_source=NAME, selected_surface_source=report['selected_surface_source'],
                    measured_support_is_table=report['selected_surface_source'] == 'workspace-table',
                    reconstructed_depth_counted_as_measured=False)

    bind(local.adapter.one_step, 'fit_inverse_depth_plane', fit)

    def observe(observation):
        validate_observation(observation)
        active['observation'] = observation
        state = original_observe(observation)
        safety = state['safety']
        original = safety.pop('depth_valid_fraction_at_least_0_90')
        state['superseded_object_depth_requirement'] = dict(passed=original,
            actual_fraction=state['depth_fit']['valid_fraction'], applied=False)
        safety['direct_object_35_or_independent_workspace_valid'] = True
        safety['safety_ok'] = all(v for k, v in safety.items() if k != 'safety_ok')
        state['convergence'] = local.adapter.convergence_diagnostics(state)
        state['workspace_surface'] = observation['workspace_surface']
        return state

    def admission(payload, policy):
        report = original_admission(payload, policy)
        old = report['checks'].pop('valid_depth_fraction')
        valid = validate_observation(active['observation'])
        report['checks']['direct_object_35_or_independent_workspace_support'] = True
        report['superseded_object_depth_admission'] = dict(passed=old,
            actual_fraction=payload['valid_depth_fraction'], applied=False)
        report['depth_policy'] = NAME
        report['selected_surface_source'] = valid['selected_surface_source']
        report['object_depth_35_requirement_applied'] = valid['selected_surface_source'] == 'direct-object'
        report['admitted'] = all(report['checks'].values())
        report['failed_checks'] = [k for k, v in report['checks'].items() if not v]
        return report

    local.s = copy.copy(local.s); local.s.routing = copy.copy(local.s.routing)
    local.s.routing.local_entry_diagnostics = admission
    local.observe_state = observe


def quality(observation, state, stack):
    report = validate_observation(observation)
    coefficients = -np.asarray(report['top_plane_camera']['normal'])/report['top_plane_camera']['d']
    from ibvs.dataset_A_v2.scripts.utils.analytical_moment_interaction_matrix import build_analytical_moment_interaction_matrix
    from ibvs.dataset_B_fixed_cuboid.scripts.validate_moment_ibvs_on_dataset_B_observations import ORIENTATION_ANISOTROPY_THRESHOLD
    expected = build_analytical_moment_interaction_matrix(state['moments'], inverse_depth_plane=coefficients.tolist(),
        symmetry='c2', orientation_mode='anisotropy', orientation_anisotropy_threshold=ORIENTATION_ANISOTROPY_THRESHOLD)
    checks = dict(direct_object_35_or_independent_workspace_support=True,
        analytical_interaction_matches_workspace_plane=bool(np.allclose(state['interaction_matrix'], expected['interaction_matrix'], atol=1e-9, rtol=0)),
        interaction_rank_full=state['interaction']['rank'] == int(np.sum(state['interaction']['active_feature_mask'])),
        interaction_condition_below_100=state['interaction']['condition_number'] < 100.)
    return dict(passed=all(checks.values()), checks=checks, failed=[k for k, v in checks.items() if not v],
                policy=NAME, actual_object_measured_depth_fraction=state['depth_fit']['valid_fraction'],
                selected_surface_source=report['selected_surface_source'],
                object_depth_35_requirement_applied=report['selected_surface_source'] == 'direct-object',
                reconstructed_depth_counted_as_measured=False)


def continuity_reference(observation):
    """Keep capture/pose provenance so a source transition can compare like with like."""
    from phase3_real_robot.hybrid.a6_target_continuity import reference
    report = observation['workspace_surface']
    result = reference(observation)
    result.update(selected_surface_source=report['selected_surface_source'],
                  capture_folder=report['capture_folder'])
    if report['selected_surface_source'] == 'workspace-table':
        result['workspace_anchor'] = report
    elif observation.get('workspace_continuity_anchor') is not None:
        result['workspace_anchor'] = observation['workspace_continuity_anchor']
    return result


def _workspace_anchor(reference):
    """Only fit on a source transition; reuse already validated workspace estimates."""
    if reference.get('workspace_anchor') is None:
        report, _, _ = estimate_workspace_surface(
            dict(intrinsics=reference['intrinsics'], base_T_camera=reference['base_T_camera']),
            Path(reference['capture_folder']))
        reference['workspace_anchor'] = report
    return reference['workspace_anchor']


def _base_plane(normal, offset, camera):
    normal = np.asarray(normal, float); length = np.linalg.norm(normal)
    require(np.isfinite(length) and length > 0, 'Invalid continuity plane')
    n = np.asarray(camera)[:3, :3] @ (normal/length)
    d = float(offset)/length-float(n @ np.asarray(camera)[:3, 3])
    if n[2] < 0:
        n, d = -n, -d
    return n, d


def continuity(previous, observation):
    """RGB identity plus same-base-frame geometry; never compare unlike depth sources."""
    report = validate_observation(observation)
    current = continuity_reference(observation)
    require(previous['intrinsics'] == current['intrinsics'], 'Continuity intrinsics changed')
    transition = previous['selected_surface_source'] != current['selected_surface_source']
    workspace_comparison = transition or current['selected_surface_source'] == 'workspace-table'
    if workspace_comparison:
        before = _workspace_anchor(previous)
        after = _workspace_anchor(current)
        observation['workspace_continuity_anchor'] = after
        pa, pb = before['table_plane_base'], after['table_plane_base']
        na, da = np.asarray(pa['normal']), float(pa['d'])
        nb, db = np.asarray(pb['normal']), float(pb['d'])
        projection_plane = before['top_plane_camera']
        xy = np.asarray(after['corners_base_m']+[
            after['point_base_m'], before['point_base_m']])[:, :2]
        comparison = 'independently_validated_workbench_planes_in_base'
    else:
        pp = previous['plane']
        na, da = _base_plane([pp['plane_normal_'+a] for a in 'xyz'], pp['plane_d'], previous['base_T_camera'])
        cp = report['top_plane_camera']
        nb, db = _base_plane(cp['normal'], cp['d'], current['base_T_camera'])
        projection_plane = dict(normal=[pp['plane_normal_'+a] for a in 'xyz'], d=pp['plane_d'])
        xy = np.asarray(report['corners_base_m']+[report['point_base_m']])[:, :2]
        comparison = 'same_source_object_planes_in_base'
    # Evaluate at the SAME physical XY positions, rather than comparing camera
    # offsets or base-origin intercepts whose normals may differ slightly.
    za = -(xy @ na[:2]+da)/na[2]
    zb = -(xy @ nb[:2]+db)/nb[2]
    differences = abs(za-zb)
    # Preserve the existing RGB projection/overlap contract using the reliable
    # workspace top for a source transition, not the biased direct plane.
    source = np.asarray(previous['base_T_camera']); target = np.asarray(current['base_T_camera'])
    rotation = target[:3, :3].T @ source[:3, :3]
    translation = target[:3, :3].T @ (source[:3, 3]-target[:3, 3])
    k = current['intrinsics']; K = np.array([[k['fx'], 0., k['cx']], [0., k['fy'], k['cy']], [0., 0., 1.]])
    homography = K @ (rotation-np.outer(translation, projection_plane['normal'])/projection_plane['d']) @ np.linalg.inv(K)
    require(np.isfinite(homography).all() and abs(np.linalg.det(homography)) > 1e-12, 'Invalid continuity projection')
    projected = cv2.warpPerspective(previous['mask'], homography, (k['width'], k['height']),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    overlap = int(np.count_nonzero((np.asarray(observation['mask']) > 0) & (projected > 0)))
    checks = dict(projected_target_overlap=overlap > 0,
        common_base_geometry_consistent=bool(np.isfinite(differences).all()
                                          and np.max(differences) <= DEPTH_DISAGREEMENT_M))
    return dict(passed=all(checks.values()), checks=checks,
        failed=[key for key, value in checks.items() if not value],
        reference_observation=previous['source'], overlap_pixels=overlap,
        previous_surface_source=previous['selected_surface_source'],
        current_surface_source=current['selected_surface_source'], source_transition=transition,
        comparison_geometry=comparison, comparison_frame='base_link',
        previous_direct_plane_used_as_workspace_reference=False if transition else None,
        normal_difference_deg=float(np.degrees(np.arccos(np.clip(na @ nb, -1., 1.)))),
        base_plane_offset_difference_m=db-da, compared_xy_base_m=xy.tolist(),
        previous_heights_m=za.tolist(), current_heights_m=zb.tolist(),
        median_plane_residual_m=float(np.median(differences)),
        p95_plane_residual_m=float(np.percentile(differences, 95)),
        maximum_height_difference_m=float(np.max(differences)),
        plane_residual_limit_m=DEPTH_DISAGREEMENT_M,
        limit_source='Existing shared DEPTH_DISAGREEMENT_M, applied to common-coordinate plane-height agreement; not RANSAC inlier tolerance',
        policy=NAME, reconstructed_depth_counted_as_measured=False)
