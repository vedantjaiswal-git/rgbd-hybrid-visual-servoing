"""C2 schema/configuration glue. Frozen geometry and controller sources stay intact.

No default TCP/task calibration is supplied. C2 actuation requires an explicit
accepted-goal, live HOME-start, single-target profile and terminal review.
"""
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

from rgbd_servoing.simulation.cube.utils.geometry_adaptive_visual_goal import (
    rigid_errors, solve_visual_goal, invert_transform,
    grasp_coupled_top_T_tcp_orientation, physical_top_corners, _projection_at_height,
)
from rgbd_servoing.simulation.cube.utils.moment_visual_features import compute_moment_visual_features, wrap_orientation_error_deg
from rgbd_servoing.robot.hybrid.frozen_source import ROOT, SOURCES, source_record

PROFILE = ROOT / 'src/rgbd_servoing/robot/config/real_c2_shadow_v1.json'
SCHEMA = 'real_c2_goal_v1'
IMAGE_GOAL_STATUS = 'offline_d4_derived_c2_image_goal_not_motion_approved'
TCP_AXIS_CONVENTION = '+X_approach_+Y_finger_length_+Z_jaw_closure'
PHYSICAL_INTRINSICS = ROOT / 'data/phase3_2026-09-29/calibration/azure_kinect_720p_nfov_calibration.json'
D4_CORRECTED_GOAL = ROOT / 'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
C2_EXECUTION_PROFILE = 'c2-d4-legacy-depth40-v2'
C2_EXECUTION_CONFIGURATION = ROOT / 'src/rgbd_servoing/robot/config/real_c2_execution_depth40_v2.json'


def configuration():
    return json.loads(PROFILE.read_text())


def object_dimensions(color):
    objects = configuration()['objects']
    if color not in objects:
        raise ValueError('C2 object must explicitly be red or green')
    return objects[color]['object_dimensions_m']


def orientation_metrics(metrics):
    """Populate the existing A6 API with the frozen rectangular PCA residual."""
    signed = wrap_orientation_error_deg(metrics['raw_principal_theta_deg'],
        metrics['desired_goal_principal_theta_deg'], 'rectangle_c2')
    return dict(orientation_task_symmetry='C2', orientation_equivalence_deg=180.,
        signed_c2_goal_relative_orientation_error_deg=signed,
        absolute_c2_goal_relative_orientation_error_deg=abs(signed), absolute_c2_error_deg=abs(signed))


def validate_run(args):
    if getattr(args, 'perception_profile', None) != 'C2':
        if getattr(args, 'c2_object', None) is not None:
            raise ValueError('--c2-object requires --perception-profile C2')
        if getattr(args, 'c2_execution_profile', None) is not None:
            raise ValueError('--c2-execution-profile requires --perception-profile C2')
        return {}
    requested_execution = getattr(args, 'c2_execution_profile', None)
    if requested_execution in ('c2-d4-optimized-depth40-v3', 'c2-d4-optimized-precision-depth35-v4', 'c2-d4-optimized-precision-depth30-v5', 'c2-d4-optimized-precision-depth25-v6', 'c2-d4-optimized-precision-depth20-v7'):
        from rgbd_servoing.robot.hybrid.c2_optimized_execution import validate_run as validate_optimized
        return validate_optimized(args)
    if (args.mode not in ('shadow', 'execute') or getattr(args, 'autonomous_execute', False)
            or args.mode == 'execute' and requested_execution is None):
        raise ValueError('Real C2 integration is shadow-only; physical commissioning is not enabled')
    color = getattr(args, 'c2_object', None)
    object_dimensions(color)
    expected = configuration()['required_arguments']
    if any(getattr(args, key, None) != value for key, value in expected.items()):
        raise ValueError('C2 requires frozen-c2-shadow settings; D4 runtime/depth/precision bundles are incompatible')
    if getattr(args, 'goal_json', None) is None or getattr(args, 'endpoint_json', None) is not None:
        raise ValueError('C2 shadow requires an explicit C2 goal and fresh controller history')
    authorization = None
    if requested_execution is not None:
        if requested_execution != C2_EXECUTION_PROFILE:
            raise ValueError('Unknown C2 execution profile')
        if getattr(args, 'snapshot_dir', None):
            raise ValueError('The C2 execution profile requires fresh live observations')
        selected = Path(args.goal_json).expanduser().resolve()
        execution = json.loads(C2_EXECUTION_CONFIGURATION.read_text())
        if (execution['name'] != requested_execution or execution['maximum_physical_targets'] != 1
                or execution['autonomous_execution'] is not False or execution['minimum_measured_depth_fraction'] != .40):
            raise ValueError('C2 execution profile differs from the single-target 40% contract')
        if source_record(selected) != execution['approved_goals'][color]:
            raise ValueError('C2 execution requires the exact accepted v2 goal for the requested color')
        goal = json.loads(selected.read_text())
        validate_goal(goal, color)
        from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import depth_policy_for_goal
        if depth_policy_for_goal(goal) is None:
            raise ValueError('C2 execution requires the explicit actual-measured-depth 40% goal policy')
        authorization = dict(profile=source_record(C2_EXECUTION_CONFIGURATION),
            name=requested_execution, mode=args.mode, goal=source_record(selected), object_color=color,
            maximum_physical_targets=1, autonomous_execution=False)
    return dict(real_c2_profile=source_record(PROFILE), c2_adapter_source=source_record(Path(__file__)), c2_object=color,
        frozen_c2_controller=json.loads(SOURCES['deployment'].read_text())['local_controllers']['C2'],
        object_dimensions_m=object_dimensions(color),
        physical_execution_enabled=bool(authorization is not None and args.mode == 'execute'),
        **({'c2_execution_authorization': authorization} if authorization is not None else {}))


def check_execution_authorization(io, autonomous_execute=False):
    """C2-only actuator prerequisite; all existing D4 trajectory guards follow."""
    authorization = getattr(io, 'c2_execution_authorization', None)
    if not authorization:
        raise RuntimeError('C2 physical execution is disabled without the explicit accepted-goal execution profile')
    if authorization.get('name') in ('c2-d4-optimized-depth40-v3', 'c2-d4-optimized-precision-depth35-v4', 'c2-d4-optimized-precision-depth30-v5', 'c2-d4-optimized-precision-depth25-v6', 'c2-d4-optimized-precision-depth20-v7'):
        from rgbd_servoing.robot.hybrid.c2_optimized_execution import check_execution_authorization as check_optimized
        return check_optimized(io, autonomous_execute)
    checked_source(authorization['profile'])
    config = json.loads(C2_EXECUTION_CONFIGURATION.read_text())
    if (authorization['profile'] != source_record(C2_EXECUTION_CONFIGURATION)
            or authorization['name'] != C2_EXECUTION_PROFILE or authorization['mode'] != 'execute'
            or autonomous_execute or authorization['autonomous_execution'] is not False
            or authorization['maximum_physical_targets'] != 1
            or source_record(io.goal_path) != authorization['goal']
            or authorization['goal'] != config['approved_goals'][authorization['object_color']]):
        raise RuntimeError('C2 execution authorization does not match the bounded live trial')
    goal = json.loads(io.goal_path.read_text())
    validate_goal(goal, authorization['object_color'])


def checked_source(record):
    if not isinstance(record, dict) or set(record) != {'path', 'sha256'}:
        raise ValueError('Explicit path/SHA256 provenance is required')
    path = ROOT / record['path']
    if source_record(path) != record:
        raise ValueError('C2 configuration source hash differs')


def validate_real_configuration(config):
    required = ('intrinsics', 'image_size_px', 'ee_T_tcp', 'top_T_tcp_orientation',
                'real_camera_extrinsic', 'task_configuration_source', 'solver_configuration')
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError('Missing real C2 calibration/task inputs: ' + ', '.join(missing))
    checked_source(config['real_camera_extrinsic'])
    checked_source(config['task_configuration_source'])
    camera = json.loads((ROOT / config['real_camera_extrinsic']['path']).read_text())
    if camera.get('frame_parent') != 'ee_link' or camera.get('frame_child') != 'camera_3d_link_optical':
        raise ValueError('Real camera extrinsic frame convention differs')
    ee_tcp = np.asarray(config['ee_T_tcp'], float)
    ee_camera = np.asarray(camera['ee_T_camera_optical'], float)
    for transform in (ee_tcp, ee_camera):
        if transform.shape != (4, 4) or not np.isfinite(transform).all() or max(rigid_errors(transform).values()) > 1e-9:
            raise ValueError('Invalid explicit real rigid transform')
    rotation = np.asarray(config['top_T_tcp_orientation'], float)
    transform = np.eye(4)
    if rotation.shape != (3, 3):
        raise ValueError('Explicit real task orientation must be 3x3')
    transform[:3, :3] = rotation
    if not np.isfinite(rotation).all() or max(rigid_errors(transform).values()) > 1e-9:
        raise ValueError('Invalid real task orientation')
    return np.linalg.inv(ee_tcp) @ ee_camera, rotation


def validate_goal(goal, expected_color=None):
    if (goal.get('schema') != SCHEMA or goal.get('perception_profile') != 'C2'
            or goal.get('orientation_symmetry') != 'C2' or goal.get('orientation_period_deg') != 180.
            or goal.get('physical_execution_authorized') is not False):
        raise ValueError('Explicit non-deployable real C2 goal schema/180-degree symmetry is required')
    if goal.get('image_size_px') != [1280, 720]:
        raise ValueError('Real C2 pipeline requires registered 1280x720 color/depth')
    k = goal.get('intrinsics', {})
    if (not all(key in k and math.isfinite(float(k[key])) for key in ('fx', 'fy', 'cx', 'cy'))
            or min(k['fx'], k['fy']) <= 0 or not 0 <= k['cx'] < 1280 or not 0 <= k['cy'] < 720):
        raise ValueError('Explicit valid real camera intrinsics required')
    color = goal.get('object_color')
    if expected_color is not None and color != expected_color:
        raise ValueError('C2 goal color/geometry differs from requested object')
    if not np.array_equal(np.asarray(goal.get('object_dimensions_m')), object_dimensions(color)):
        raise ValueError('C2 goal dimensions differ from declared real object')
    if goal.get('status') == 'offline_observed_reference_not_a_task_goal':
        # A recorded observation may be used as a NON-DEPLOYABLE test reference.
        # It is never represented as a calibrated desired physical task pose.
        checked_source(goal['observed_reference'])
    elif goal.get('status') == 'offline_real_candidate_not_motion_approved':
        mount, _ = validate_real_configuration(goal['real_configuration'])
        if goal.get('goal_generation_method') == 'metric_task_geometry_adaptive_projection':
            if goal['intrinsics'] != goal['real_configuration']['intrinsics']:
                raise ValueError('Analytical goal intrinsics differ from its real configuration')
            tcp = np.asarray(goal['solver']['top_T_tcp_visual'], float)
            camera = np.asarray(goal['solver']['top_T_camera_optical_visual'], float)
            if not np.allclose(tcp @ mount, camera, atol=1e-10, rtol=0):
                raise ValueError('Analytical goal TCP/camera transform chain differs')
            corners = np.column_stack([physical_top_corners(goal['object_dimensions_m'][1],
                goal['object_dimensions_m'][0]), np.ones(4)])
            points = (invert_transform(camera) @ corners.T).T[:, :3]
            k = goal['intrinsics']
            uv = points[:, :2] / points[:, 2:3] * [k['fx'], k['fy']] + [k['cx'], k['cy']]
            if np.any(points[:, 2] <= 0) or not np.allclose(uv,
                    goal['solver']['desired_ordered_corners_uv'], atol=1e-8, rtol=0):
                raise ValueError('Analytical goal corners differ from its metric camera pose')
    elif goal.get('status') == 'offline_c2_trial04_measured_plane_approach_not_motion_approved':
        from rgbd_servoing.robot.hybrid.c2_trial04_closer import validate_goal as validate_trial04_goal
        validate_trial04_goal(goal)
    elif goal.get('status') == 'offline_d4_legacy_assumption_not_motion_approved':
        from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import validate_goal as validate_legacy_goal
        validate_legacy_goal(goal)
    elif goal.get('status') == IMAGE_GOAL_STATUS:
        checked_source(goal['source_d4_goal'])
        if (goal.get('goal_space') != 'image_only' or not goal.get('desired_image_features')
                or goal.get('orientation_convention') != 'C2_long_axis_vertical_operator_confirmed'):
            raise ValueError('Explicit image-only C2 feature/orientation provenance required')
        reference = json.loads((ROOT / goal['source_d4_goal']['path']).read_text())
        checked_source(reference['archived_EE_pose_extrinsic'])
        if (goal['intrinsics'] != reference['intrinsics'] or goal['policy'] != reference['policy']
                or goal['desired_image_features']['centroid_px'] != reference['raster_moments']['centroid_px']
                or goal['archived_visual_model_extrinsic'] != reference['archived_EE_pose_extrinsic']
                or goal['image_goal_derivation']['model_status'] != 'archived_nominal_visual_geometry_not_independent_real_calibration'):
            raise ValueError('Image-only C2 reference intrinsics, centroid, safeguards or nominal provenance differ')
    else:
        raise ValueError('Unknown/unreviewed C2 goal status')


def generate_image_goal(color, d4_goal_path):
    """Reuse a recorded visual reference, not a new metric TCP calibration.

    Operator-selected vertical C2 convention; preserve the D4 raster centroid
    and shrink the image polygon only as needed for its original border guard.
    All transforms used below come from the archived visual model. No output
    transform, equivalent depth or image translation authorizes a robot pose.
    """
    from rgbd_servoing.robot.hybrid.real_io import load_goal
    reference, k, _, desired, _ = load_goal(d4_goal_path)
    if reference.get('perception_profile') != 'D4':
        raise ValueError('Image-goal reference must be an explicit D4 artifact')
    checked_source(reference['archived_EE_pose_extrinsic'])
    dimensions = object_dimensions(color)
    solver = reference['solver']
    tcp = np.asarray(solver['top_T_tcp_visual'], float)
    camera = np.asarray(solver['top_T_camera_optical_visual'], float)
    for transform in (tcp, camera):
        if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                or max(rigid_errors(transform).values()) > 1e-9):
            raise ValueError('Invalid archived visual-reference transform')
    mount = invert_transform(tcp) @ camera
    rotation, semantics = grasp_coupled_top_T_tcp_orientation(width_m=dimensions[1], length_m=dimensions[0],
        square_baseline_top_T_tcp_orientation=tcp[:3, :3], tcp_T_camera_optical=mount)
    if not semantics['desired_goal_long_edge_vertical']:
        raise ValueError('Archived visual model does not support the requested vertical C2 convention')
    width, height = reference['image_size_px']
    policy = copy.deepcopy(reference['policy'])
    margin = policy['minimum_image_border_margin_px']
    projection = _projection_at_height(solver['selected_tcp_height_m'], dimensions[1], dimensions[0],
        rotation, mount, k, width, height, margin, policy['minimum_corner_depth_m'], policy['maximum_bbox_area_ratio'])
    if not all(projection['checks'][name] for name in ('finite_projection', 'all_positive_depth', 'minimum_depth', 'rigid_transforms')):
        raise ValueError('Archived nominal projection is invalid')
    quad = np.asarray(projection['desired_corners_uv'], float)
    center = np.asarray(desired['centroid_px'], float)
    delta = quad-quad.mean(axis=0)
    scale = 1.
    for axis, size in enumerate((width, height)):
        if not margin < center[axis] < size-1-margin:
            raise ValueError('Reference centroid is outside its required border margin')
        for offset in delta[:, axis]:
            if abs(offset) > 1e-12:
                clearance = center[axis]-margin if offset < 0 else size-1-margin-center[axis]
                scale = min(scale, clearance/abs(offset))
    fitted = center+scale*delta
    polygon = np.rint(fitted).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    moments = compute_moment_visual_features(mask, k)
    ratio = dimensions[0]*dimensions[1]/np.prod(reference['object_dimensions_m'][:2])
    vector = [*moments['centroid_normalized'], moments['inverse_sqrt_area'], math.radians(moments['principal_angle_deg'])]
    return dict(schema=SCHEMA, status=IMAGE_GOAL_STATUS, goal_space='image_only', perception_profile='C2',
        physical_execution_authorized=False, object_color=color, object_dimensions_m=dimensions,
        orientation_symmetry='C2', orientation_period_deg=180.,
        orientation_convention='C2_long_axis_vertical_operator_confirmed',
        source_d4_goal=source_record(Path(d4_goal_path).resolve()),
        archived_visual_model_extrinsic=reference['archived_EE_pose_extrinsic'],
        image_size_px=[width, height], intrinsics=reference['intrinsics'], policy=policy,
        solver=dict(desired_ordered_corners_uv=fitted.tolist(), mode='image_only_no_metric_TCP_solution'),
        corners_normalized=((fitted-[k['cx'], k['cy']])/[k['fx'], k['fy']]).tolist(),
        raster_polygon_vertices_rounded_px=polygon.tolist(), desired_feature_vector_xg_yg_rho_theta_c2=vector,
        desired_image_features=dict(centroid_px=moments['centroid_px'], area_px=moments['area_px'],
            area_normalized=moments['area_normalized'], rho=moments['inverse_sqrt_area'],
            theta_c2_deg_mod_180=moments['principal_angle_deg'] % 180.),
        image_goal_derivation=dict(source_status=reference['status'],
            model_status='archived_nominal_visual_geometry_not_independent_real_calibration',
            fit_policy='preserve_D4_raster_centroid_reduce_area_to_original_border_margin',
            grasp_axis_semantics=semantics, physical_top_area_ratio=float(ratio),
            preliminary_scaled_D4_raster_area_px=float(desired['area_px']*ratio),
            preliminary_rho=float(desired['inverse_sqrt_area']/math.sqrt(ratio)),
            nominal_projected_polygon_area_px=float(abs(np.cross(delta[1]-delta[0], delta[3]-delta[0]))),
            nominal_reference_minimum_depth_m=projection['minimum_corner_depth_m'],
            unscaled_vertical_bounds_px=(center[1]+np.array([delta[:, 1].min(), delta[:, 1].max()])).tolist(),
            maximum_centroid_v_for_unscaled_model_px=float(height-1-margin-delta[:, 1].max()),
            linear_image_scale=float(scale),
            equivalent_nominal_frontal_depth_m=float(projection['minimum_corner_depth_m']/scale),
            equivalent_depth_is_not_a_verified_pregrasp_pose=True))


def recover_d4_metric_adjustment():
    """Recover the archived empirical translation in TCP axes, never pixel units."""
    corrected = json.loads(D4_CORRECTED_GOAL.read_text())
    checked_source(corrected['source_original_goal'])
    original = json.loads((ROOT / corrected['source_original_goal']['path']).read_text())
    correction = corrected['real_goal_correction']
    before = np.asarray(original['solver']['top_T_tcp_visual'], float)
    after = np.asarray(corrected['solver']['top_T_tcp_visual'], float)
    camera_rotation = np.asarray(original['solver']['top_T_camera_optical_visual'], float)[:3, :3]
    object_shift = np.asarray(correction['object_center_translation_camera_m'], float)
    top_shift = after[:3, 3] - before[:3, 3]
    if (correction['application_count'] != 1 or correction['runtime_shift_applied']
            or not np.allclose(before[:3, :3], after[:3, :3], atol=1e-12, rtol=0)
            or not np.allclose(top_shift, -camera_rotation @ object_shift, atol=1e-12, rtol=0)
            or not math.isclose(np.linalg.norm(object_shift), correction['shift_mm']/1000., abs_tol=1e-12)):
        raise ValueError('Archived D4 correction is not a single consistent metric translation')
    return dict(source=source_record(D4_CORRECTED_GOAL),
        translation_tcp_m=(before[:3, :3].T @ top_shift).tolist(),
        reference_translation_top_m=top_shift.tolist(),
        axis_convention=TCP_AXIS_CONVENTION, physically_calibrated_hand_eye=False)


def _metric_task_inputs(config, dimensions, mount, rotation):
    """Require reviewed physical inputs; nominal apparatus is never a TCP default."""
    required = ('physical_camera_calibration', 'tcp_axis_convention', 'task_geometry')
    missing = [key for key in required if config.get(key) is None]
    if missing:
        raise ValueError('Missing physical C2 inputs: ' + ', '.join(missing))
    checked_source(config['physical_camera_calibration'])
    if (ROOT / config['physical_camera_calibration']['path']).resolve() != PHYSICAL_INTRINSICS:
        raise ValueError('Use the recorded physical Azure Kinect calibration')
    calibration = json.loads(PHYSICAL_INTRINSICS.read_text())
    k = config['intrinsics']
    if config['image_size_px'] != calibration['color_resolution'] or not np.allclose(
            [k[name] for name in ('fx', 'fy', 'cx', 'cy')],
            [calibration['physical_intrinsics'][name] for name in ('fx', 'fy', 'cx', 'cy')],
            atol=1e-7, rtol=0):
        raise ValueError('Goal intrinsics differ from physical Azure Kinect calibration')
    if config['tcp_axis_convention'] != TCP_AXIS_CONVENTION:
        raise ValueError('Physical ee_T_tcp must explicitly use the simulation TCP axis convention')
    expected, semantics = grasp_coupled_top_T_tcp_orientation(width_m=dimensions[1], length_m=dimensions[0],
        square_baseline_top_T_tcp_orientation=rotation, tcp_T_camera_optical=mount)
    if not np.allclose(rotation, expected, atol=1e-10, rtol=0):
        raise ValueError('Task rotation must align approach downward and jaw closure with the short axis')
    task = config['task_geometry']
    names = ('minimum_tcp_clearance_m', 'maximum_tcp_clearance_m', 'minimum_camera_depth_m',
             'maximum_camera_depth_m', 'gripper_opening_m', 'jaw_clearance_each_side_m',
             'task_offset_tcp_m', 'd4_correction_mode')
    missing = [name for name in names if task.get(name) is None]
    if missing:
        raise ValueError('Missing physical C2 task geometry: ' + ', '.join(missing))
    values = [float(task[name]) for name in names[:6]]
    if (not all(math.isfinite(value) for value in values) or min(values[:5]) <= 0
            or values[5] < 0 or values[1] < values[0] or values[3] < values[2]
            or values[4] < min(dimensions[:2]) + 2*values[5]):
        raise ValueError('Invalid physical clearance/depth/opening bounds or insufficient jaw opening')
    offset = np.asarray(task['task_offset_tcp_m'], float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or abs(offset[0]) > 1e-12:
        raise ValueError('task_offset_tcp_m must be finite and lateral; approach clearance is selected separately')
    correction = recover_d4_metric_adjustment()
    mode = task['d4_correction_mode']
    if mode == 'apply_empirical_d4_tcp':
        offset = offset + correction['translation_tcp_m']
    elif mode != 'none_already_accounted_for_in_physical_task':
        raise ValueError('Explicit D4 metric correction policy required; never apply a reference-depth pixel shift')
    return task, offset, dict(mode=mode, recovered_d4=correction,
        applied_task_offset_tcp_m=offset.tolist(), applied_task_offset_top_m=(rotation @ offset).tolist(),
        grasp_axis_semantics=semantics)


def generate_goal(color, real_configuration):
    """Solve a physical task's projection and standoff; never fit a polygon in image space."""
    dimensions = object_dimensions(color)
    mount, rotation = validate_real_configuration(real_configuration)
    task, offset, adjustment = _metric_task_inputs(real_configuration, dimensions, mount, rotation)
    solver = dict(real_configuration['solver_configuration'])
    required = ('min_tcp_height_m', 'max_tcp_height_m', 'required_margin_px', 'minimum_corner_depth_m',
                'maximum_bbox_area_ratio', 'height_step_m', 'binary_refinement', 'refinement_tolerance_m')
    if set(solver) != set(required):
        raise ValueError('Explicit C2 solver configuration required; no simulated/default task settings')
    solver['min_tcp_height_m'] = max(solver['min_tcp_height_m'], task['minimum_tcp_clearance_m'])
    solver['max_tcp_height_m'] = min(solver['max_tcp_height_m'], task['maximum_tcp_clearance_m'])
    solver['minimum_corner_depth_m'] = max(solver['minimum_corner_depth_m'], task['minimum_camera_depth_m'])
    # [R,(0,0,h)] @ Translate(offset_TCP) @ TCP_T_C is exactly
    # [R,(0,0,h)+R@offset_TCP] @ TCP_T_C. The frozen solver is unchanged.
    solver_mount = mount.copy()
    solver_mount[:3, 3] += offset
    width, height = real_configuration['image_size_px']
    k = real_configuration['intrinsics']
    result = solve_visual_goal(width_m=dimensions[1], length_m=dimensions[0],
        top_T_tcp_orientation=rotation, tcp_T_camera_optical=solver_mount, intrinsics=k,
        image_width=width, image_height=height, **solver)
    if not result['success']:
        raise ValueError('Real C2 analytical goal has no feasible projection: ' + str(result.get('failure_reason')))
    tcp = np.asarray(result['top_T_tcp_visual'], float).copy()
    tcp[:3, 3] += rotation @ offset
    result['top_T_tcp_visual'] = tcp
    camera = np.asarray(result['top_T_camera_optical_visual'], float)
    if not np.allclose(tcp @ mount, camera, atol=1e-10, rtol=0):
        raise ValueError('Physical TCP/camera transform chain failed')
    corners = np.column_stack([physical_top_corners(dimensions[1], dimensions[0]), np.ones(4)])
    depths = (invert_transform(camera) @ corners.T).T[:, 2]
    if np.max(depths) > task['maximum_camera_depth_m'] + 1e-12:
        raise ValueError('Selected goal exceeds explicit physical camera depth range')
    quad = np.asarray(result['desired_ordered_corners_uv'], float)
    polygon = np.rint(quad).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(mask, polygon, 255)
    moments = compute_moment_visual_features(mask, k)
    if not moments['mask_valid'] or not moments['mask_validity']['orientation_reliable']:
        raise ValueError('Generated C2 raster features are invalid or orientation is unreliable')
    return dict(schema=SCHEMA, status='offline_real_candidate_not_motion_approved', perception_profile='C2',
        goal_generation_method='metric_task_geometry_adaptive_projection', deployment_ready=False,
        physical_execution_authorized=False, object_color=color, object_dimensions_m=dimensions,
        orientation_symmetry='C2', orientation_period_deg=180., image_size_px=[width, height], intrinsics=k,
        real_configuration=copy.deepcopy(real_configuration), solver=result,
        effective_solver_configuration=solver, metric_task_adjustment=adjustment,
        top_T_ee_candidate_only_not_motion_approved=tcp @ invert_transform(np.asarray(real_configuration['ee_T_tcp'], float)),
        desired_image_features=dict(centroid_px=moments['centroid_px'], area_px=moments['area_px'],
            area_normalized=moments['area_normalized'], rho=moments['inverse_sqrt_area'],
            theta_c2_deg_mod_180=moments['principal_angle_deg'] % 180.),
        policy=dict(minimum_image_border_margin_px=solver['required_margin_px']),
        corners_normalized=((quad-[k['cx'], k['cy']])/[k['fx'], k['fy']]).tolist(),
        raster_polygon_vertices_rounded_px=polygon.tolist(),
        desired_feature_vector_xg_yg_rho_theta_c2=[*moments['centroid_normalized'],
            moments['inverse_sqrt_area'], math.radians(moments['principal_angle_deg'])])
