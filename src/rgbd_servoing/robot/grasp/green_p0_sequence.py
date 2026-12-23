"""Isolated green C2 protocol; shared grasp mechanics retain blue defaults."""
import copy
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np

from rgbd_servoing.robot.grasp.blue_p0_sequence import (
    ROOT, RUNNER, NotReady, require, source, endpoint, prepare_plan, ORIENTATION_ERROR_DEG,
)
from rgbd_servoing.robot.grasp.live_hardware import LiveHardware

BASELINE = ROOT/'data/phase3_2026-11-02/green_C2_optimized_precision_depth35_trial04'
GOAL = ROOT/'data/phase3_2026-11-02/c2_endpoint_approach_30_35_40_50_v1/green_40mm_candidate.json'
GOAL_SHA = '13a64f368ecfda5bfb10a21ea45c59c9b33805ac1af8c1d6ad6ccc299494427f'
PROFILE = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth35_v4.json'
CONFIRMATIONS = ('jaw_axis_and_50mm_closure', 'both_fingers_straddle_short_sides',
    'mounting_unchanged', 'optical_tip_offset_applicable', 'finger_table_clearance',
    'full_descent_lift_clearance', 'engagement_20mm_approved')


def positioning_configuration():
    cfg = json.loads((BASELINE/'run_config.json').read_text())
    profile = json.loads(PROFILE.read_text())
    require(source(GOAL)['sha256'] == GOAL_SHA, 'Green goal hash changed')
    require(all(cfg.get(k) == v for k, v in profile['settings'].items()), 'Green Trial04 profile changed')
    require(profile['approved_goals']['green']['sha256'] == GOAL_SHA, 'Green profile goal changed')
    require(cfg['c2_object'] == 'green' and cfg['c2_execution_profile'] == profile['name'], 'Wrong green protocol')
    return cfg


def positioning_command(output):
    cfg = positioning_configuration()
    cmd = [sys.executable, '-B', str(RUNNER), '--mode', 'execute', '--output', str(output)]
    for key, value in json.loads(PROFILE.read_text())['settings'].items():
        if isinstance(value, bool):
            if value: cmd.append('--'+key.replace('_', '-'))
        else: cmd.extend(('--'+key.replace('_', '-'), str(value)))
    cmd.extend(('--c2-object', 'green', '--c2-execution-profile', cfg['c2_execution_profile'],
                '--goal-json', str(GOAL), '--autonomous-execute'))
    return cmd


def validate_precision(summary, config):
    expected = positioning_configuration()
    require(summary.get('stop_reason') == 'precision_pregrasp_converged'
            and summary.get('precision_operational_converged') is True
            and summary.get('experiment_success') is True, 'Green precision pre-grasp failed')
    diag = summary.get('precision_operational_diagnostics', {})
    require(diag.get('passed') is True and diag.get('checks') and all(diag['checks'].values()),
            'Green precision/validity checks failed')
    require(summary.get('goal', {}).get('sha256') == GOAL_SHA, 'Wrong green endpoint goal')
    for key in list(json.loads(PROFILE.read_text())['settings'])+['mode', 'c2_object', 'c2_execution_profile', 'autonomous_execute']:
        require(config.get(key) == expected[key], 'Green pre-grasp setting differs: '+key)
    require(Path(config['goal_json']).resolve() == GOAL, 'Wrong green endpoint goal path')


def configuration_errors(cfg):
    errors = []
    limit = cfg.get('surface_fit_p95_limit_m', .005)
    if isinstance(limit, bool) or limit not in (.005, .006):
        errors.append('surface_fit_p95_limit_m')
    fixed = dict(experiment='green_P0_c2_grasp', object='green',
                 object_dimensions_m=[.12, .05, .04], gripper_opening_m=.14, engagement_m=.02,
                 camera_optical_to_lowest_tip_vertical_m=.15416789791206797,
                 jaw_axis_ee=[0., -1., 0.], operator_verified_vertical_finger_table_clearance=True)
    for key, expected in fixed.items():
        if cfg.get(key) != expected: errors.append(key)
    for key in CONFIRMATIONS:
        if cfg.get('operator_confirmations', {}).get(key) is not True: errors.append('operator_confirmations.'+key)
    for key in ('camera_optical_to_lowest_tip_source', 'ruler_reference'):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip(): errors.append(key)
    if not isinstance(cfg.get('lens_to_fingertip_vertical_m'), (int, float)) or not np.isfinite(cfg['lens_to_fingertip_vertical_m']) or cfg['lens_to_fingertip_vertical_m'] <= 0:
        errors.append('lens_to_fingertip_vertical_m')
    if cfg.get('robot_safety', {}).get('host') != __import__('os').environ.get('THESIS_ROBOT_HOST', ''): errors.append('robot_safety.host')
    gripper = cfg.get('gripper', {})
    fixed_gripper = dict(serial_device=__import__('os').environ.get('THESIS_GRIPPER_DEVICE', ''),
        open_feedback_register=3, empty_closed_feedback_register=227,
        close_speed_register=30, close_force_register=25, closure_timeout_s=5.)
    for key, value in fixed_gripper.items():
        if gripper.get(key) != value: errors.append('gripper.'+key)
    return errors


def grasp_geometry(observation, fitted, cfg):
    corners = np.asarray(fitted['corners_base_m'], float)
    require(corners.shape == (4, 3) and np.isfinite(corners).all(), 'Invalid green corners')
    edges = np.roll(corners, -1, axis=0)-corners
    lengths = np.linalg.norm(edges, axis=1)
    ordered = np.sort(lengths)
    # Existing perception metric tolerance: twice the 6 mm RANSAC distance.
    require(np.all(abs(ordered-np.array([.05, .05, .12, .12])) <= .012), 'Green footprint dimensions disagree')
    jaw = np.asarray(observation['base_T_ee'])[:3, :3] @ np.asarray(cfg['jaw_axis_ee'])
    short = edges[int(np.argmin(lengths))]
    angle = float(np.degrees(np.arccos(np.clip(abs(jaw @ short)/np.linalg.norm(short), 0., 1.))))
    require(angle <= ORIENTATION_ERROR_DEG, 'Jaw axis does not align with green short axis')
    span = float(np.ptp(corners @ jaw))
    require(span < cfg['gripper_opening_m'], 'Green footprint exceeds opening')
    return dict(object_dimensions_m=cfg['object_dimensions_m'], short_axis_alignment_error_deg=angle,
        projected_jaw_span_m=span, jaw_axis_ee=cfg['jaw_axis_ee'],
        axis_source='EE -Y physically confirmed by operator; no nominal TCP treated as calibrated',
        clearance_source='Explicit operator confirmation of both fingers and complete swept paths')


def surface_fit_policy(cfg):
    """Numerical preview is separate from physical authorization of the experiment."""
    limit = cfg.get('surface_fit_p95_limit_m', .005)
    experimental = limit != .005
    operator_authorized = cfg.get('operator_authorized_experimental_descent') is True
    clearance_confirmed = cfg.get('operator_verified_vertical_finger_table_clearance') is True
    return dict(surface_fit_p95_limit_m=limit, experimental=experimental,
        status='EXPERIMENTAL_NOT_PHYSICALLY_VALIDATED' if experimental else 'ESTABLISHED_5MM_POLICY',
        autonomous_descent_enabled=not experimental or (operator_authorized and clearance_confirmed),
        operator_authorized_experimental_descent=operator_authorized,
        operator_clearance_confirmed=clearance_confirmed,
        operator_authorization_source=cfg.get('experimental_descent_authorization_source'),
        independent_centre_support_resolved=False if experimental else None,
        limitation=('Saved G1 robust-consensus hull leaves centre 4.788 px outside; '
                    'no measured depth within 5 px of centre. A 6 mm residual pass does not resolve this.')
                   if experimental else None)


def prepare_green_plan(observation, folder, cfg, kin):
    plan = prepare_plan(observation, folder, cfg, kin, perception_profile='C2',
                        config_validator=configuration_errors, geometry_validator=grasp_geometry)
    plan['surface_fit_policy'] = surface_fit_policy(cfg)
    return plan


class GreenHardware(LiveHardware):
    def __init__(self, journal, cfg):
        from rgbd_servoing.robot.hybrid.real_io import RealIO, load_goal
        from rgbd_servoing.robot.hybrid.frozen_policy import make_stack
        from rgbd_servoing.robot.grasp.ur_safety import SafetyMonitor
        positioning_configuration()
        goal, k, *_ = load_goal(GOAL)
        require(goal['object_dimensions_m'] == [.12, .05, .04], 'Wrong green goal dimensions')
        stack = make_stack(k, goal['object_dimensions_m'], 'C2')
        self.io = RealIO(stack, journal.folder/'fresh_observation', live=True,
            perception_profile='C2', goal_path=GOAL, a6_prediction_mode='completed-c2-mask',
            camera_acquisition='persistent', validation_projection='batched')
        self.kin, self.journal = self.io.kin, journal
        self.pregrasp_run, self.run_pregrasp, self.pregrasp_observation = None, True, None
        self.safety = SafetyMonitor(cfg['robot_safety']['host'])

    def pregrasp(self):
        self.verify_at(self.io.home)
        self.pregrasp_run = self.journal.folder/'precision_pregrasp'
        cmd = positioning_command(self.pregrasp_run)
        self.journal.save('pregrasp_command.json', cmd)
        previous = sys.argv
        try:
            sys.argv = cmd[2:]
            runpy.run_path(cmd[2], run_name='__main__')
        finally:
            sys.argv = previous
        summary, cfg, _, observation = endpoint(self.pregrasp_run)
        validate_precision(summary, cfg)
        decision = json.loads((self.pregrasp_run/Path(summary['decision_file']).parent.name/'decision.json').read_text())
        require(0 <= time.time()-decision['decision_timestamp_unix'] <= 30., 'Green precision evidence expired')
        self.pregrasp_observation = observation
        return summary, cfg

    def prepare(self, observation, folder, cfg):
        return prepare_green_plan(observation, folder, cfg, self.kin)

    def authorize_from_launch(self, plan, gripper):
        # Operator authorization does not bypass shared fresh-state/path checks.
        policy = surface_fit_policy(plan['config'])
        require(policy['autonomous_descent_enabled'],
                'Experimental green descent requires operator authorization and confirmed '
                'physical clearance; autonomous descent disabled')
        return super().authorize_from_launch(plan, gripper)
