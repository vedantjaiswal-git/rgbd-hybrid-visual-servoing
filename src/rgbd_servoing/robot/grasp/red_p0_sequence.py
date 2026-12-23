"""Isolated red C2 protocol; shared grasp mechanics retain blue defaults."""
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
from rgbd_servoing.robot.grasp.live_hardware import LiveHardware, _StationaryVelocityError

# Validated green positioning settings are a reference, never red success evidence.
BASELINE = ROOT/'data/phase3_2026-11-02/green_C2_optimized_precision_depth35_trial04'
GOAL = ROOT/'data/phase3_2026-11-02/c2_endpoint_approach_30_35_40_50_v1/red_40mm_candidate.json'
GOAL_SHA = '7f054f30a604715129b4a2bfc459305b44c7127fd80c845944cb53054d352065'
PROFILE = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth35_v4.json'
CONFIRMATIONS = ('jaw_axis_and_50mm_closure', 'both_fingers_straddle_short_sides',
    'mounting_unchanged', 'optical_tip_offset_applicable', 'finger_table_clearance',
    'full_descent_lift_clearance', 'engagement_20mm_approved',
    'opening_140mm_verified')


def positioning_configuration(*, workspace_reference=False):
    from rgbd_servoing.robot.hybrid import c2_precision_pregrasp, real_c2, c2_optimized_execution
    from rgbd_servoing.robot.hybrid.real_io import load_goal
    profile = c2_precision_pregrasp.configuration()
    require(source(GOAL)['sha256'] == GOAL_SHA, 'Red goal hash changed')
    require(profile['approved_goals']['red'] == dict(path=str(GOAL.relative_to(ROOT)), sha256=GOAL_SHA), 'Red profile goal changed')
    goal, *_ = load_goal(GOAL)
    real_c2.validate_goal(goal, 'red')
    c2_optimized_execution.authorized_goal(GOAL, 'red', profile)
    require(goal['object_dimensions_m'] == [.15, .05, .04], 'Wrong red dimensions')
    require(profile['minimum_measured_depth_fraction'] == .35, 'Red depth floor changed')
    cfg = json.loads((BASELINE/'run_config.json').read_text())
    require(all(cfg.get(k) == v for k, v in profile['settings'].items()), 'Reference profile changed')
    cfg.update(c2_object='red', goal_json=str(GOAL), c2_execution_profile=profile['name'],
               mode='execute', autonomous_execute=True)
    if workspace_reference:
        cfg['red_workspace_reference'] = True
    return cfg


def positioning_command(output, *, workspace_reference=False):
    cfg = positioning_configuration(workspace_reference=workspace_reference)
    cmd = [sys.executable, '-B', str(RUNNER), '--mode', 'execute', '--output', str(output)]
    for key, value in json.loads(PROFILE.read_text())['settings'].items():
        if isinstance(value, bool):
            if value: cmd.append('--'+key.replace('_', '-'))
        else: cmd.extend(('--'+key.replace('_', '-'), str(value)))
    cmd.extend(('--c2-object', 'red', '--c2-execution-profile', cfg['c2_execution_profile'],
                '--goal-json', str(GOAL), '--autonomous-execute'))
    if workspace_reference:
        cmd.append('--red-workspace-reference')
    return cmd


def validate_precision(summary, config):
    workspace = config.get('red_workspace_reference') is True
    expected = positioning_configuration(workspace_reference=workspace)
    if workspace:
        from rgbd_servoing.robot.hybrid.red_workspace_c2 import policy_record
        require(summary.get('red_workspace_reference') is True
                and summary.get('active_depth_admission') == policy_record(), 'Wrong workspace precision policy')
    require(summary.get('stop_reason') == 'precision_pregrasp_converged'
            and summary.get('precision_operational_converged') is True
            and summary.get('experiment_success') is True, 'Red precision pre-grasp failed')
    diag = summary.get('precision_operational_diagnostics', {})
    require(diag.get('passed') is True and diag.get('checks') and all(diag['checks'].values()),
            'Red precision/validity checks failed')
    require(summary.get('goal', {}).get('sha256') == GOAL_SHA, 'Wrong red endpoint goal')
    for key in list(json.loads(PROFILE.read_text())['settings'])+['mode', 'c2_object', 'c2_execution_profile', 'autonomous_execute']:
        require(config.get(key) == expected[key], 'Red pre-grasp setting differs: '+key)
    require(Path(config['goal_json']).resolve() == GOAL, 'Wrong red endpoint goal path')


def configuration_errors(cfg):
    """Use green physical prerequisites with explicit red identity and conservative policy."""
    from rgbd_servoing.robot.grasp import green_p0_sequence as green
    # Reuse commissioned interface validation; replace green physical policy below.
    reference = copy.deepcopy(cfg)
    reference.update(experiment='green_P0_c2_grasp', object='green',
                     object_dimensions_m=[.12, .05, .04],
                     camera_optical_to_lowest_tip_vertical_m=.15416789791206797)
    errors = green.configuration_errors(reference)
    fixed = dict(experiment='red_P0_c2_grasp', object='red', object_dimensions_m=[.15, .05, .04],
                 surface_fit_p95_limit_m=.005, operator_authorized_experimental_descent=False)
    for key, expected in fixed.items():
        if type(cfg.get(key)) is not type(expected) or cfg.get(key) != expected:
            errors.append(key)
    if type(cfg.get('gripper', {}).get('lift_max_closing_change_counts')) is not int or cfg.get('gripper', {}).get('lift_max_closing_change_counts') != 1:
        errors.append('gripper.lift_max_closing_change_counts')
    offset = cfg.get('camera_optical_to_lowest_tip_vertical_m')
    if isinstance(offset, bool) or not isinstance(offset, (int, float)) or not np.isfinite(offset) or offset <= 0:
        errors.append('camera_optical_to_lowest_tip_vertical_m')
    for key in CONFIRMATIONS:
        if cfg.get('operator_confirmations', {}).get(key) is not True:
            errors.append('operator_confirmations.'+key)
    if cfg.get('surface_estimation', 'direct') not in ('direct', 'workspace-table'):
        errors.append('surface_estimation')
    if cfg.get('surface_estimation') == 'workspace-table' and cfg.get('workspace_physical_setup_confirmed') is not True:
        errors.append('workspace_physical_setup_confirmed (red flat on verified bench; height 40 mm)')
    return sorted(set(errors))


def grasp_geometry(observation, fitted, cfg):
    from rgbd_servoing.robot.scripts.diagnostics.grasp_geometry import transform, vector
    corners = np.asarray(fitted['corners_base_m'], float)
    require(corners.shape == (4, 3) and np.isfinite(corners).all(), 'Invalid red corners')
    edges = np.roll(corners, -1, axis=0)-corners
    lengths = np.linalg.norm(edges, axis=1)
    require(np.all(abs(np.sort(lengths)-[.05, .05, .15, .15]) <= .012),
            'Red footprint dimensions disagree')  # Existing perception metric tolerance.
    ee = transform(observation['base_T_ee'])
    jaw = ee[:3, :3] @ vector(cfg['jaw_axis_ee'])
    require(np.isclose(np.linalg.norm(jaw), 1.), 'Invalid jaw axis')
    short = edges[int(np.argmin(lengths))]
    angle = float(np.degrees(np.arccos(np.clip(abs(jaw @ short)/np.linalg.norm(short), 0., 1.))))
    require(angle <= ORIENTATION_ERROR_DEG, 'Jaw axis does not align with red short axis')
    span = float(np.ptp(corners @ jaw))
    require(span < cfg['gripper_opening_m'], 'Red footprint exceeds opening')
    require(all(cfg['operator_confirmations'].get(k) is True for k in
                ('both_fingers_straddle_short_sides', 'finger_table_clearance', 'full_descent_lift_clearance')),
            'Red swept-volume clearance unconfirmed')
    return dict(object_dimensions_m=cfg['object_dimensions_m'], short_axis_alignment_error_deg=angle,
                projected_jaw_span_m=span, jaw_axis_ee=cfg['jaw_axis_ee'],
                grasp_centre_convention='Green contract: accepted image goal and operator-confirmed finger placement; no calibrated jaw-centre translation',
                collision_scope='Operator-confirmed fingers, table, 150 mm body and full swept paths; no full collision model')


def surface_fit_policy(cfg):
    return dict(surface_fit_p95_limit_m=.005, experimental=False,
                status='ESTABLISHED_5MM_POLICY',
                autonomous_descent_enabled=not configuration_errors(cfg))


def measured_depth_support(folder):
    """Count original sensor pixels over the full completed mask, never filled depth."""
    import cv2
    folder = Path(folder)
    mask = cv2.imread(str(folder/'target_association/top_surface_mask.png'), 0)
    require(mask is not None and np.count_nonzero(mask) > 0, 'Missing red mask')
    raw = np.load(folder/'capture/depth.npy', allow_pickle=False)
    require(raw.shape == mask.shape, 'Red mask/depth shape mismatch')
    require(raw.dtype == np.uint16, 'Require original uint16 millimetre sensor depth')
    depth = raw.astype(float) * .001
    valid = (mask > 0) & np.isfinite(depth) & (depth > .05) & (depth < 5.)
    fraction = float(np.count_nonzero(valid)/np.count_nonzero(mask))
    require(fraction >= .35, 'Red measured depth below 35% floor')
    return fraction


def prepare_red_plan(observation, folder, cfg, kin):
    if cfg.get('surface_estimation') == 'workspace-table':
        from rgbd_servoing.robot.hybrid.red_workspace_c2 import surface_provider, NAME
        plan = prepare_plan(observation, folder, cfg, kin, perception_profile='C2',
                            config_validator=configuration_errors, geometry_validator=grasp_geometry,
                            surface_estimator=surface_provider)
        plan['depth_admission_policy'] = NAME
        plan['object_depth_35_requirement_applied'] = observation.get('workspace_surface', {}).get('selected_surface_source') == 'direct-object'
        return plan
    try:
        measured_depth_support(folder)
    except (ValueError, OSError, RuntimeError) as exc:
        return dict(ready=False, blockers=[str(exc)], config=cfg)
    plan = prepare_plan(observation, folder, cfg, kin, perception_profile='C2',
                        config_validator=configuration_errors, geometry_validator=grasp_geometry)
    plan['surface_fit_policy'] = surface_fit_policy(cfg)
    return plan


def preview_red_workspace_plan(observation, folder, cfg, kin):
    """Optional OFFLINE preview; never replaces direct-depth live admission."""
    from rgbd_servoing.robot.grasp.red_workspace_surface import estimate_workspace_surface
    plan = prepare_plan(observation, folder, cfg, kin, perception_profile='C2',
                        config_validator=configuration_errors, geometry_validator=grasp_geometry,
                        surface_estimator=estimate_workspace_surface)
    plan['workspace_preview_geometry_ready'] = plan['ready']
    plan['ready'] = False
    plan['execution_authorized'] = False
    plan['blockers'].append('Workspace reference is an offline preview; red positioning and supervised execution admission are not commissioned')
    return plan


class RedHardware(LiveHardware):
    def __init__(self, journal, cfg):
        from rgbd_servoing.robot.hybrid.real_io import RealIO, load_goal
        from rgbd_servoing.robot.hybrid.frozen_policy import make_stack
        from rgbd_servoing.robot.grasp.ur_safety import SafetyMonitor
        self.workspace_reference = cfg.get('surface_estimation') == 'workspace-table'
        positioning_configuration(workspace_reference=self.workspace_reference)
        goal, k, *_ = load_goal(GOAL)
        require(goal['object_dimensions_m'] == [.15, .05, .04], 'Wrong red goal dimensions')
        stack = make_stack(k, goal['object_dimensions_m'], 'C2')
        self.io = RealIO(stack, journal.folder/'fresh_observation', live=True,
            **({'red_workspace_reference': True} if self.workspace_reference else {}),
            perception_profile='C2', goal_path=GOAL, a6_prediction_mode='completed-c2-mask',
            camera_acquisition='persistent', validation_projection='batched')
        self.kin, self.journal = self.io.kin, journal
        self.pregrasp_run, self.run_pregrasp, self.pregrasp_observation = None, True, None
        self.safety = SafetyMonitor(cfg['robot_safety']['host'])

    def pregrasp(self):
        self.verify_at(self.io.home)
        self.pregrasp_run = self.journal.folder/'precision_pregrasp'
        cmd = positioning_command(self.pregrasp_run, workspace_reference=self.workspace_reference)
        self.journal.save('pregrasp_command.json', cmd)
        previous = sys.argv
        try:
            sys.argv = cmd[2:]
            runpy.run_path(cmd[2], run_name='__main__')
        finally:
            sys.argv = previous
        summary, cfg, _, observation = endpoint(self.pregrasp_run)
        require(bool(cfg.get('red_workspace_reference', False)) == self.workspace_reference,
                'Red positioning depth policy differs from grasp launch')
        validate_precision(summary, cfg)
        decision = json.loads((self.pregrasp_run/Path(summary['decision_file']).parent.name/'decision.json').read_text())
        require(0 <= time.time()-decision['decision_timestamp_unix'] <= 30., 'Red precision evidence expired')
        self.pregrasp_observation = observation
        return summary, cfg

    def prepare(self, observation, folder, cfg):
        return prepare_red_plan(observation, folder, cfg, self.kin)

    def verify_at(self, target, *, timeout_s=None, contact_position_only=False):
        settled = getattr(self, '_settled_state', None)
        if (settled is not None and settled.get('stage') == 'post_descent'
                and np.max(abs(np.asarray(target)-settled['target'])) <= 1e-3):
            # The completed two-second settling window establishes stationarity.
            # Reuse the existing closure contract instead of adding a stricter
            # single-sample velocity veto between settling and gripper closure.
            # The shared verifier still requires a current window, fresh state,
            # its position envelope, and healthy safety/controller state.
            contact_position_only = True
        try:
            return super().verify_at(target, timeout_s=timeout_s,
                                     contact_position_only=contact_position_only)
        except _StationaryVelocityError as exc:
            settled = getattr(self, '_settled_state', None)
            # Only the pre-dispatch check following a passed descent-start
            # settling window may retry. Position/safety faults are not caught.
            eligible = (not contact_position_only and settled is not None
                and settled.get('stage') == 'before_descent'
                and np.max(abs(np.asarray(target)-settled['target'])) <= 1e-3
                and getattr(self, '_red_pre_descent_monitor', None) is not None
                and not getattr(self, '_red_velocity_recheck_used', False))
            if not eligible:
                raise
            self._red_velocity_recheck_used = True
            self.journal.event('RED_PRE_DESCENT_VELOCITY_RECHECK',
                error=str(exc), joint_state=exc.state,
                velocity_limit_rad_s=.005, settling_window_s=2.,
                policy='one bounded existing settling procedure; no velocity-limit increase')
            self.settle_at(target, stage='red_before_descent_recheck',
                           monitor=self._red_pre_descent_monitor)
            return super().verify_at(target, timeout_s=timeout_s,
                                     contact_position_only=contact_position_only)

    def authorize_from_launch(self, plan, gripper):
        # Operator authorization does not bypass shared fresh-state/path checks.
        policy = surface_fit_policy(plan['config'])
        require(policy['autonomous_descent_enabled'],
                'Red measurements or physical clearance unresolved; autonomous descent disabled')
        self._red_velocity_recheck_used = False
        self._red_pre_descent_monitor = lambda: gripper.check_unchanged(gripper.read_status(), plan['initial_gripper'])
        return super().authorize_from_launch(plan, gripper)
