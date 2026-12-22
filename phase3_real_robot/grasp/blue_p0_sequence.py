"""Single-capture grasp planning/state machine; hardware is dependency-injected.

No actuator imports or default motion authorization. Saved depths never select
live descent. Every plan uses the passed observation's original sensor pixels.
"""
from __future__ import annotations

import hashlib
import copy
import json
from pathlib import Path
import time
from datetime import datetime, timezone

import numpy as np

from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import (
    endpoint, source, surface, transform, vector,
)
from phase3_real_robot.hybrid.frozen_source import serial

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT/'data/phase3_2026-10-29/2026-10-29_P0_blue_D4_optimized_repeat02_video'
GOAL = ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
GOAL_SHA = '80cf519444fe6e4e054648df6f8705e2abdd2befaafd111f88e3effbace04106'
RUNNER = ROOT/'phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py'


class NotReady(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise NotReady(reason)


def digest(value):
    return hashlib.sha256(json.dumps(serial(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def positive(value, name, zero=False):
    require(not isinstance(value, bool) and value is not None, 'Missing '+name)
    value = float(value)
    require(np.isfinite(value) and (value >= 0 if zero else value > 0), 'Invalid '+name)
    return value


def validate_precision(summary, config):
    require(summary.get('stop_reason') == 'precision_pregrasp_converged', 'Precision pre-grasp did not finish successfully')
    require(summary.get('precision_operational_converged') is True and summary.get('experiment_success') is True,
            'Endpoint lacks explicit precision success')
    checks = summary.get('precision_operational_diagnostics', {})
    require(checks.get('passed') is True and checks.get('checks') and all(checks['checks'].values()),
            'Precision validity checks incomplete/failed')
    require(summary.get('goal', {}).get('sha256') == GOAL_SHA, 'Endpoint uses another goal')
    require(config.get('mode') == 'execute' and config.get('perception_profile') == 'D4'
            and config.get('a8_precision_pregrasp_5') is True, 'Not the physical D4 precision protocol')
    baseline = json.loads((BASELINE/'run_config.json').read_text())
    baseline.update(a8_min_measured_depth_pct=30., a8_min_depth_fraction_pct=30.)
    for key in ('controller', 'runtime_optimization_profile', 'a6_prediction_mode', 'camera_acquisition',
                'a8_gain_mode', 'a8_depth_profile', 'a8_min_measured_depth_pct', 'a8_min_depth_fraction_pct',
                'a8_experimental_depth_40', 'a8_max_joint_step_rad', 'trajectory_speed_ceiling',
                'trajectory_timing_profile', 'trajectory_path_tolerance_profile'):
        require(config.get(key) == baseline[key], 'Pre-grasp differs from validated P0 setting: '+key)


def baseline_command(output):
    """Exact validated settings, current unchanged runner, unique output only."""
    import sys
    c = json.loads((BASELINE/'run_config.json').read_text())
    c.update(a8_min_measured_depth_pct=30., a8_min_depth_fraction_pct=30.)
    require(source(GOAL)['sha256'] == GOAL_SHA, 'Approved blue goal changed')
    cmd = [sys.executable, '-B', str(RUNNER), '--mode', 'execute', '--output', str(output)]
    keys = ('controller', 'validation_projection', 'runtime_optimization_profile', 'perception_profile',
            'a6_prediction_mode', 'a8_depth_profile', 'camera_acquisition', 'max_physical_targets',
            'trajectory_speed_ceiling', 'a6_min_trajectory_duration_s', 'trajectory_timing_profile',
            'trajectory_path_tolerance_profile', 'a8_min_measured_depth_pct', 'a8_min_depth_fraction_pct',
            'a8_convergence_policy', 'a8_max_joint_step_rad', 'a8_gain_mode')
    for key in keys:
        cmd += ['--'+key.replace('_', '-'), str(c[key])]
    cmd += ['--goal-json', str(GOAL)]
    for flag in ('require_home', 'autonomous_execute', 'a8_experimental_depth_40', 'a8_precision_pregrasp_5'):
        require(c[flag] is True, 'Baseline flag changed: '+flag)
        cmd.append('--'+flag.replace('_', '-'))
    return cmd


# Software rejection limits, not measured calibration or clearance guarantees.
WAYPOINT_SPACING_M = .00475
CARTESIAN_ERROR_M = .005
ORIENTATION_ERROR_DEG = 5.
DEPTH_DISAGREEMENT_M = .005


def configuration_errors(cfg):
    """Only inputs consumed by this one operator-verified experiment."""
    errors = []
    expected = {
        'experiment': 'blue_P0_ruler_open_loop',
        'operator_verified_vertical_finger_table_clearance': True,
        'ruler_reference': 'visible_lens_approximation_not_optical_calibration',
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            errors.append(key)
    for key, value in (('object_dimensions_m', [.08, .08, .04]),
                       ('gripper_opening_m', .14),
                       ('engagement_m', .02)):
        try:
            actual = np.asarray(cfg[key], dtype=float)
            if actual.shape != np.asarray(value).shape or not np.isfinite(actual).all() or not np.allclose(actual, value, atol=1e-12, rtol=0):
                errors.append(key)
        except (KeyError, TypeError, ValueError):
            errors.append(key)
    try:
        positive(cfg.get('lens_to_fingertip_vertical_m'), 'recorded visible-lens ruler measurement')
    except (NotReady,TypeError,ValueError):
        errors.append('lens_to_fingertip_vertical_m')
    # Trial08 reached the table with the visible-lens approximation. It must
    # never enable another descent: require a separately measured optical-frame
    # to LOWEST fingertip vertical separation at the achieved grasp orientation.
    try:
        positive(cfg.get('camera_optical_to_lowest_tip_vertical_m'), 'measured optical-frame fingertip offset')
    except (NotReady, TypeError, ValueError):
        errors.append('camera_optical_to_lowest_tip_vertical_m (measure at grasp orientation; ruler lens offset cannot substitute)')
    if not isinstance(cfg.get('camera_optical_to_lowest_tip_source'),str) or not cfg['camera_optical_to_lowest_tip_source'].strip():
        errors.append('camera_optical_to_lowest_tip_source')
    if not isinstance(cfg.get('robot_safety', {}).get('host'), str) or not cfg['robot_safety']['host'].strip():
        errors.append('robot_safety.host')
    g = cfg.get('gripper', {})
    if not isinstance(g.get('serial_device'), str) or not g['serial_device'].strip():
        errors.append('gripper.serial_device')
    for key, value in (('open_feedback_register', 3), ('empty_closed_feedback_register', 227),
                       ('close_speed_register', 30), ('close_force_register', 25), ('closure_timeout_s', 5.)):
        if isinstance(g.get(key), bool) or g.get(key) != value:
            errors.append('gripper.'+key)
    return errors


def continuous_waypoints(path, kin):
    """C2 joint quintics through Cartesian IK knots, preserving original timing/limits."""
    from phase3_real_robot.hybrid.guards import validate_jacobian
    knots=path['knots'];t=np.array([k['time_s'] for k in knots]);q=np.array([k['q'] for k in knots])
    require(len(knots)>=2 and np.all(np.diff(t)>0), 'Invalid Cartesian knot times')
    velocity=np.zeros_like(q);acceleration=np.zeros_like(q)
    for i in range(1,len(knots)-1):
        left,right=t[i]-t[i-1],t[i+1]-t[i]
        velocity[i]=(q[i+1]-q[i-1])/(left+right)
        acceleration[i]=2*((q[i+1]-q[i])/right-(q[i]-q[i-1])/left)/(left+right)
    matrix=np.array([[1.,1.,1.],[3.,4.,5.],[6.,12.,20.]])
    peak_v=peak_a=lateral=orientation=condition=0.;segments=[]
    for i,dt in enumerate(np.diff(t)):
        c=np.zeros((6,6));c[0]=q[i];c[1]=velocity[i]*dt;c[2]=acceleration[i]*dt*dt/2
        c[3:]=np.linalg.solve(matrix,np.array([q[i+1]-c[:3].sum(axis=0),
                    velocity[i+1]*dt-c[1]-2*c[2],acceleration[i+1]*dt*dt-2*c[2]]))
        v=np.array([j*c[j]/dt for j in range(1,6)])
        a=np.array([j*(j-1)*c[j]/dt**2 for j in range(2,6)])
        jerk=np.array([j*(j-1)*(j-2)*c[j]/dt**3 for j in range(3,6)])
        points=set(np.linspace(0.,1.,41))
        for derivative in (v,a,jerk):
            for joint in range(6):
                for root in np.polynomial.polynomial.polyroots(derivative[:,joint]):
                    if abs(root.imag)<1e-9 and 0.<root.real<1.:points.add(float(root.real))
        for u in sorted(points):
            sampled=np.polynomial.polynomial.polyval(u,c)
            speed=np.polynomial.polynomial.polyval(u,v);acc=np.polynomial.polynomial.polyval(u,a)
            peak_v=max(peak_v,float(abs(speed).max()));peak_a=max(peak_a,float(abs(acc).max()))
            require(np.all(abs(speed)<=np.minimum(kin.velocity,.018)+1e-10), 'Smooth path exceeds approved joint speed')
            require(np.all(abs(acc)<=1.+1e-10), 'Smooth path exceeds approved joint acceleration')
            require(np.all(sampled>=kin.lower) and np.all(sampled<=kin.upper), 'Smooth path exceeds joint limits')
            record=kin.record(sampled);validate_jacobian(record,15.)
            pose=np.array(record['base_T_ee_link'])
            lateral=max(lateral,float(np.linalg.norm(pose[:2,3]-np.array(path['start_position'])[:2])))
            orientation=max(orientation,kin.stack.initializer.rotation_error_deg(pose[:3,:3],path['fixed_rotation']))
            travel=path['direction']*(pose[2,3]-path['start_position'][2])
            require(-CARTESIAN_ERROR_M<=travel<=path['distance_m']+CARTESIAN_ERROR_M, 'Smooth path vertical overshoot')
            condition=max(condition,record['condition_number'])
        segments.append(dict(duration_s=float(dt),coefficients_normalized=c.tolist(),interpolation='C2 quintic Hermite'))
    require(lateral<=CARTESIAN_ERROR_M and orientation<=ORIENTATION_ERROR_DEG, 'Smooth Cartesian path deviation')
    for i,knot in enumerate(knots):
        knot.update(velocities_rad_s=velocity[i].tolist(),accelerations_rad_s2=acceleration[i].tolist())
    path.update(segments=segments,time_parameterization='C2 quintic through Cartesian IK knots; unchanged total duration',
                peak_joint_speed_rad_s=peak_v,peak_joint_acceleration_rad_s2=peak_a,
                sampled_maximum_lateral_error_m=lateral,sampled_maximum_orientation_error_deg=orientation,
                peak_jacobian_condition=condition)
    return path


def plan_vertical(kin, q_start, start, distance, direction):
    """Precompute every IK knot, timed quintic segment and 41 samples/segment."""
    from phase3_real_robot.hybrid.trajectory import plan, samples
    from phase3_real_robot.hybrid.guards import validate_jacobian
    step = WAYPOINT_SPACING_M
    require(step <= .005, 'Diagnostic waypoint spacing may not exceed 5 mm')
    count = max(2, int(np.ceil(distance/step))+1)
    require(count <= 201, 'Excessive path length/sample count')
    q = np.asarray(q_start, float)
    positions = start[:3, 3]+np.linspace(0, distance, count)[:, None]*np.array([0., 0., direction])
    quaternion = kin.stack.initializer.matrix_to_quat_wxyz(start[:3, :3])
    knots, segments, elapsed = [dict(q=q.tolist(), time_s=0.)], [], 0.
    peak_condition, lateral, orientation = 0., 0., 0.
    maximum_joint_step = .036  # Existing approved-expanded A8 cap; no larger grasp step.
    for position in positions[1:]:
        kin.set_seed(q)
        action, success = kin.compute_inverse_kinematics(target_position=position, target_orientation=quaternion)
        require(success, 'Waypoint IK failure')
        target = np.asarray(action.joint_positions)
        require(np.max(abs(target-q)) <= maximum_joint_step, 'Waypoint exceeds existing joint-step cap')
        # Existing conservative trajectory defaults: .018 rad/s, 1 rad/s2, >=.5s.
        segment = plan(q, target, kin.velocity, speed_ceiling=.018)
        for sampled_q in samples(segment):
            record = kin.record(sampled_q)
            validate_jacobian(record, 15.)
            require(np.all(sampled_q >= kin.lower) and np.all(sampled_q <= kin.upper), 'Path joint-limit failure')
            pose = np.asarray(record['base_T_ee_link'])
            lateral = max(lateral, float(np.linalg.norm(pose[:2, 3]-start[:2, 3])))
            orientation = max(orientation, kin.stack.initializer.rotation_error_deg(pose[:3, :3], start[:3, :3]))
            peak_condition = max(peak_condition, record['condition_number'])
        elapsed += segment['duration_s']
        knots.append(dict(q=target.tolist(), time_s=elapsed))
        segments.append(serial(segment))
        q = target
    require(lateral <= CARTESIAN_ERROR_M, 'Nonvertical path')
    require(orientation <= ORIENTATION_ERROR_DEG, 'Path rotation error')
    return continuous_waypoints(dict(knots=knots, segments=segments, duration_s=elapsed, q_start=list(q_start), q_end=q.tolist(),
                fixed_rotation=start[:3, :3].tolist(), start_position=start[:3, 3].tolist(),
                distance_m=distance, direction=direction, peak_jacobian_condition=peak_condition,
                sampled_maximum_lateral_error_m=lateral, sampled_maximum_orientation_error_deg=orientation,
                clearance_source='Operator physical verification; no numeric collision model fabricated'), kin)


def prepare_plan(observation, folder, cfg, kin, *, perception_profile='D4',
                 config_validator=configuration_errors, geometry_validator=None,
                 surface_estimator=None):
    """No saved depth/illustrative calculation is called here."""
    result = dict(ready=False, blockers=[], created_monotonic=time.monotonic(),
                  capture_finished_monotonic=observation.get('capture_finished_monotonic'),
                  observation=str(folder), config=cfg, visual_updates_during_sequence=0)
    try:
        require(observation.get('stationary_capture') and observation.get('physical_observation_guards', {}).get('passed'),
                'Fresh observation invalid/not stationary')
        require(observation.get('perception_profile') == perception_profile, 'Fresh observation has wrong perception profile')
        errors = config_validator(cfg)
        residual_limit = positive(cfg.get('surface_fit_p95_limit_m', DEPTH_DISAGREEMENT_M),
                                  'surface_fit_p95_limit_m')
        result['surface_fit_p95_limit_m'] = residual_limit
        other_errors = [e for e in errors if not e.startswith('camera_optical_to_lowest_tip_')]
        require(not other_errors, 'Incomplete Blue P0 configuration: '+', '.join(other_errors))
        fitted, top, normal = (surface if surface_estimator is None else surface_estimator)(
            observation, Path(folder), ransac_inliers=True)
        result['surface'] = fitted
        if geometry_validator is not None:
            result['object_grasp_geometry'] = geometry_validator(observation, fitted, cfg)
        ee, camera = transform(observation['base_T_ee']), transform(observation['base_T_camera'])
        result['q_start'] = vector(observation['q'], 6).tolist()
        require(np.isfinite(normal).all() and normal[2] >= np.cos(np.radians(ORIENTATION_ERROR_DEG)),
                'Fresh top plane is not horizontal within the software tilt limit')
        require(not fitted['centroid_extrapolated'] and fitted['centroid_support_signed_distance_px'] > 0
                and fitted['measured_support_hull_area_px2'] > 0,
                'Measured depth does not spatially support the top centre')
        require(np.isfinite(fitted['measured_support_ray_design_condition'])
                and fitted['measured_support_ray_design_condition'] <= 1e4,
                'Ill-conditioned measured depth support')
        # Validate measured inliers against their robust refit. The recorded
        # three-point RANSAC proposal is used for membership, not as a second
        # distance estimate whose agreement could veto credible measurements.
        residual = fitted['orthogonal_residual_median_p95_m'][1]
        require(np.isfinite(residual) and 0 <= residual <= residual_limit,
                f'Measured target-surface fit residual exceeds {residual_limit*1000:g} mm software limit')
        vertical = float(normal @ (camera[:3, 3]-top)/normal[2])
        require(np.isfinite(vertical) and vertical > 0, 'Invalid camera-to-top vertical separation')
        result.update(fresh_camera_surface_vertical_m=vertical,
                      ruler_lens_to_lowest_tip_vertical_m=cfg['lens_to_fingertip_vertical_m'],
                      conditional_ruler_descent_m=vertical-cfg['lens_to_fingertip_vertical_m']+cfg['engagement_m'],
                      ruler_estimate_status='Nonexecuting estimate: visible lens is not registered to optical origin')
        require(not errors, 'NOT READY after Trial08 table contact: '+', '.join(errors))
        distance = vertical-cfg['camera_optical_to_lowest_tip_vertical_m']+cfg['engagement_m']
        # Bounded single-object experiment: never descend more than one open-jaw span.
        # This is a software cap, not a claim about measured workspace clearance.
        require(0 < distance <= cfg['gripper_opening_m'], 'Dynamic descent outside (0, 140 mm] bound')
        result.update(fresh_camera_surface_vertical_m=vertical, calculated_descent_m=distance,
                      engagement_m=cfg['engagement_m'],
                      software_rejection_limits=dict(maximum_descent_m=cfg['gripper_opening_m'],
                          lateral_and_vertical_overshoot_m=CARTESIAN_ERROR_M,
                          orientation_and_top_tilt_deg=ORIENTATION_ERROR_DEG,
                          depth_consistency_m=DEPTH_DISAGREEMENT_M,
                          surface_fit_p95_limit_m=residual_limit,
                          source='Software policies, not measured/calibrated uncertainty bounds'),
                      nominal_fingertip_table_separation_m=cfg['object_dimensions_m'][2]-cfg['engagement_m'],
                      approach_direction_source='Base -Z, fixed achieved EE orientation',
                      descent_reference='Measured optical-frame-to-lowest-fingertip vertical separation at grasp orientation',
                      fingertip_reference_source=cfg['camera_optical_to_lowest_tip_source'],
                      camera_optical_to_lowest_tip_vertical_m=cfg['camera_optical_to_lowest_tip_vertical_m'],
                      uncertainty='Visible RGB-lens ruler measurement is unregistered to the optical frame; nominal table separation remains distinct from measured clearance')
        down = plan_vertical(kin, result['q_start'], ee, distance, -1.)
        # Lift retraces the identical accepted path to pre-grasp, avoiding a new lift extent.
        up = copy.deepcopy(down)
        up.pop('segments')
        up.update(knots=[dict(q=k['q'],time_s=down['duration_s']-k['time_s'],
                                   velocities_rad_s=(-np.array(k['velocities_rad_s'])).tolist(),
                                   accelerations_rad_s2=k['accelerations_rad_s2']) for k in reversed(down['knots'])],
                  q_start=down['q_end'], q_end=down['q_start'], direction=1.,
                  start_position=np.asarray(kin.record(down['q_end'])['base_T_ee_link'])[:3, 3].tolist(),
                  reverses_descent=True)
        result.update(descent=down, lift=up, ready=True,
                      collision_scope='Operator-verified vertical approach, finger and table clearance; unchanged single-object setup')
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, np.linalg.LinAlgError) as exc:
        result['blockers'].append(str(exc))
    result['sha256'] = digest(result)
    return result


class Journal:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.trial_id = self.folder.name
        self.save('run_metadata.json', dict(trial_id=self.trial_id, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                                            output_directory=str(self.folder.resolve())))

    def event(self, state, **data):
        with (self.folder/'events.jsonl').open('a') as f:
            f.write(json.dumps(serial(dict(state=state, trial_id=self.trial_id, wall_time=time.time(), **data)), allow_nan=False)+'\n')

    def save(self, name, value):
        with (self.folder/name).open('w') as f:
            json.dump(serial(value), f, indent=2, allow_nan=False)
            f.write('\n')


def run_sequence(hardware, gripper, cfg, journal, authorize, *, execute=False, clock=time.monotonic,
                 precision_validator=validate_precision):
    """One attempt, one accepted RGB-D frame, one approval, no automatic retries."""
    result = dict(precision_pregrasp_success=False, descent_completed=False, physical_engagement_verified=False,
                  grasp_contact_evidence=False, lift_motion_completed=False,
                  object_visibly_lifted=None, success=False, authorization_count=0)
    try:
        journal.event('HOME_READY')
        journal.event('RUN_PRECISION_PREGRASP')
        summary, run_config = hardware.pregrasp()
        precision_validator(summary, run_config)
        result['precision_pregrasp_success'] = True
        journal.save('pregrasp_outcome.json', dict(summary=summary, run_config=run_config))
        journal.event('VERIFY_PRECISION_SUCCESS')
        hardware.verify_pregrasp_current()
        journal.event('CAPTURE_FRESH_RGBD')
        observation, folder = hardware.capture_once()
        journal.event('ESTIMATE_TOP_SURFACE')
        journal.event('CALCULATE_DESCENT')
        plan = hardware.prepare(observation, folder, cfg)
        journal.event('VALIDATE_GEOMETRY_AND_PATH', ready=plan['ready'])
        journal.save('complete_plan.json', plan)
        journal.event('VERIFY_GRIPPER_READINESS')
        status = None
        try:
            status = gripper.read_status()
            journal.save('gripper_post_pregrasp_status.json',status)
            journal.event('GRIPPER_READINESS_STATUS',status=status)
            gripper.check_ready(status, cfg)
        except Exception as exc:
            plan['ready'] = False
            plan['blockers'].append('Gripper readiness: '+str(exc))
        plan['initial_gripper'] = status
        if plan.get('ready'):
            plan['descent']['authorization_deadline_monotonic'] = observation['capture_finished_monotonic']+30.
        plan.pop('sha256', None)
        plan['sha256'] = digest(plan)
        journal.save('complete_plan.json', plan)
        journal.event('PREVIEW_COMPLETE_GRASP_PLAN', sha256=plan['sha256'], ready=plan['ready'])
        if not execute:
            result.update(classification='NONEXECUTING_PREVIEW', plan_ready=plan['ready'], blockers=plan['blockers'])
            return result
        require(plan['ready'], 'NOT READY: '+'; '.join(plan['blockers']))
        require(observation.get('current_live_capture') is True, 'Saved observations can never authorize actuation')
        journal.event('OPERATOR_AUTHORIZE_COMPLETE_SEQUENCE')
        require(authorize(plan, hardware, gripper), 'Complete-sequence authorization absent/denied/expired')
        result['authorization_count'] = 1
        expected_hash = plan['sha256']
        def intact():
            require(digest({k: v for k, v in plan.items() if k != 'sha256'}) == expected_hash, 'Authorized plan changed')
        intact()
        require(0 <= clock()-observation['capture_finished_monotonic'] <= 30., 'Plan authorization expired')
        hardware.verify_at(plan['descent']['q_start'])
        gripper.check_unchanged(gripper.read_status(), status)
        journal.event('EXECUTE_BOUNDED_DESCENT')
        hardware.execute_path(plan['descent'], cfg, lambda: (intact(), gripper.check_unchanged(gripper.read_status(), status)), journal)
        hardware.verify_at(plan['descent']['q_end'])
        result['descent_completed'] = True
        journal.event('VERIFY_DESCENT_COMPLETION')
        intact()
        journal.event('CLOSE_GRIPPER')
        contact = gripper.close_authorized(cfg, lambda: (intact(), hardware.verify_at(plan['descent']['q_end'])), journal,
            contact_monitor=lambda deadline: (intact(), hardware.verify_contact_at(plan['descent']['q_end'], deadline))[-1])
        journal.save('closure_result.json', contact)
        require(contact.get('contact_confirmed') is True, 'Closure lacks required grasp evidence; lift blocked')
        result['grasp_contact_evidence'] = True
        journal.event('VERIFY_GRIPPER_STATUS')
        hardware.verify_lift_start(plan['lift']['q_start'])
        journal.event('EXECUTE_BOUNDED_LIFT')
        hardware.execute_path(plan['lift'], cfg, lambda: (intact(), gripper.check_holding(gripper.read_status(), cfg)), journal)
        hardware.verify_at(plan['lift']['q_end'])
        result['lift_motion_completed'] = True
        gripper.check_holding(gripper.read_status(), cfg)
        result.update(lift_motion_completed=True, success=None, classification='LIFT_MOTION_WITH_CONTACT_EVIDENCE_VIDEO_REVIEW_REQUIRED')
        journal.event('VERIFY_AND_RECORD_RESULT')
        # No second prompt or fabricated visual confirmation. Review external video later.
        return result
    except BaseException as exc:
        result.update(classification='FAILED_OR_INTERRUPTED', error=f'{type(exc).__name__}: {exc}')
        journal.event('FAILED_OR_INTERRUPTED', error=result['error'])
        return result
    finally:
        journal.save('result.json', result)
