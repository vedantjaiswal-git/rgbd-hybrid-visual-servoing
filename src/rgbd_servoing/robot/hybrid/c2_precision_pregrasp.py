"""Explicit C2-only precision routing and separate measured-depth experiments."""
import copy
import json

import numpy as np

from rgbd_servoing.robot.hybrid.frozen_source import ROOT, SOURCES, source_record
from rgbd_servoing.robot.hybrid.guards import observation_guards
from rgbd_servoing.robot.hybrid.real_a8_convergence import precision_diagnostics

NAME = 'c2-d4-optimized-precision-depth35-v4'
CONFIG = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth35_v4.json'
NAME30 = 'c2-d4-optimized-precision-depth30-v5'
CONFIG30 = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth30_v5.json'
NAME25 = 'c2-d4-optimized-precision-depth25-v6'
CONFIG25 = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth25_v6.json'
NAME20 = 'c2-d4-optimized-precision-depth20-v7'
CONFIG20 = ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth20_v7.json'


def config_path(profile=None):
    if profile in (None, NAME):
        return CONFIG
    if profile == NAME30:
        return CONFIG30
    if profile == NAME25:
        return CONFIG25
    if profile == NAME20:
        return CONFIG20
    raise ValueError('Unknown C2 precision experiment')


def selected(args):
    return getattr(args, 'perception_profile', None) == 'C2' and getattr(args, 'c2_execution_profile', None) in (NAME, NAME30, NAME25, NAME20)


def configuration(profile=None):
    from rgbd_servoing.robot.hybrid import c2_optimized_execution as fast, real_c2
    path = config_path(profile)
    expected_name = NAME20 if path == CONFIG20 else NAME25 if path == CONFIG25 else NAME30 if path == CONFIG30 else NAME
    fraction = .20 if path == CONFIG20 else .25 if path == CONFIG25 else .30 if path == CONFIG30 else .35
    config = json.loads(path.read_text())
    base = fast.configuration()
    expected = dict(base['settings'], a8_min_measured_depth_pct=100*fraction, a8_min_depth_fraction_pct=100*fraction,
                    a8_experimental_depth_40=False)
    if (config['name'] != expected_name or config['source_execution_profile'] != source_record(fast.CONFIG)
            or config['settings'] != expected or config['minimum_measured_depth_fraction'] != fraction
            or config['precision_first'] is not True):
        raise ValueError('C2 precision configuration differs from its explicit experiment')
    for key in ('source_validated_D4_run', 'source_D4_result', 'source_D4_local_controller',
                'local_controller_maximum_updates', 'interaction_condition_max'):
        if config[key] != base[key]:
            raise ValueError('C2 precision35 cannot change optimized controller settings')
    for record in config['source_success_and_depth_evidence']:
        real_c2.checked_source(record)
    if expected_name in (NAME30, NAME25, NAME20):
        real_c2.checked_source(config['source_precision35_profile'])
    if expected_name in (NAME25, NAME20):
        real_c2.checked_source(config['source_precision30_profile'])
    if expected_name == NAME20:
        real_c2.checked_source(config['source_precision25_profile'])
    return config


def depth_policy(goal, *, profile=None):
    from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import depth_policy_for_goal
    config = configuration(profile)
    base = depth_policy_for_goal(goal)
    if base is None:
        raise ValueError('C2 precision requires a validated empirical C2 goal')
    return dict(base, name=config['name'], minimum_measured_depth_fraction=config['minimum_measured_depth_fraction'],
                experiment=source_record(config_path(profile)))


def reduced_depth_quality(report, observation, state, fraction):
    if fraction not in (.35, .30, .25, .20):
        raise ValueError('Only separately named C2 35%, 30%, 25% or 20% experiments are supported')
    report = copy.deepcopy(report)
    checks, metrics = report['checks'], report['metrics']
    # The shared D4 checker already independently counted the actual sensor
    # measurements over the FULL completed mask and checked fit provenance.
    # Replace only its coverage comparison; no reconstructed pixels are added.
    checks['measured_coverage_at_least_80_percent'] = metrics.get('measured_depth_fraction', 0.) >= fraction
    depth = np.asarray(observation['depth_m'])
    mask = np.asarray(observation['mask']) > 0
    valid = mask & np.isfinite(depth) & (depth > .05) & (depth < 5.)
    v, u = np.where(valid)
    k = observation['intrinsics']
    design = np.c_[(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], np.ones(len(u))]
    rank = int(np.linalg.matrix_rank(design, tol=1e-9)) if len(u) else 0
    checks['measured_support_spans_a_2d_plane'] = rank == 3
    tolerance = observation['perception']['plane_info']['ransac_distance_threshold']
    checks['measured_plane_within_recorded_tolerance'] = bool(tolerance == .006
        and metrics.get('recorded_plane_residual_median_m', float('inf')) <= tolerance)
    metrics['measured_plane_design_rank'] = rank
    report.update(passed=all(checks.values()), failed=[k for k, v in checks.items() if not v],
        min_measured_depth_pct=100*fraction, experimental_depth_40=False,
        c2_experimental_depth_policy=NAME20 if fraction == .20 else NAME25 if fraction == .25 else NAME30 if fraction == .30 else NAME,
        reconstructed_depth_counted_as_measured=False)
    return report


def entry_diagnostics(local, observation, state):
    """Same frozen Phase2 entry inputs; additionally recompute physical guards."""
    payload = dict(endpoint_arm_q_finite=bool(np.isfinite(local.endpoint).all()),
        endpoint_replay_max_abs_joint_error_rad=float(np.max(abs(np.asarray(state['actual_q'])-local.endpoint))),
        rgbd_extraction_valid=True, segmentation_mask_valid_nonempty=bool(state['moments']['mask_valid']),
        bbox_margin_px=state['bbox_margin_px'], valid_depth_fraction=state['depth_fit']['valid_fraction'],
        median_depth_m=state['depth_fit']['median_depth_m'],
        active_interaction_rank_full=state['interaction']['rank'] == int(np.sum(state['interaction']['active_feature_mask'])),
        active_interaction_condition=state['interaction']['condition_number'],
        all_required_values_finite=bool(np.isfinite(state['interaction_matrix']).all()
            and np.isfinite(state['current_feature_vector']).all() and np.isfinite(state['desired_feature_vector']).all()),
        symmetry_observable_valid=bool(state['interaction']['active_feature_mask'][3]), safety=state['safety'])
    report = local.s.routing.local_entry_diagnostics(payload, json.loads(SOURCES['deployment'].read_text()))
    physical = observation_guards(observation)
    report['current_physical_observation_guards'] = physical
    report['checks']['current_physical_observation_guards'] = physical['passed']
    report['failed_checks'].extend('physical_observation.'+key for key in physical['failed'])
    report['admitted'] = bool(report['admitted'] and physical['passed'])
    return report


def route_a6(decision, observation, local, *, fresh, current_guards):
    """Reclassify only the selected experiment's frozen coarse-success bypass.

    The actual A8 entry is still re-evaluated on a NEW endpoint capture by the
    existing runner. This probe observes only; it computes no control command.
    """
    if (decision.get('next_stage') or {}).get('branch') != 'pipeline_success_after_A6':
        return decision
    state = local.observe_state(observation)
    admission = entry_diagnostics(local, observation, state)
    report = precision_diagnostics(dict(state=state, entry_admitted=admission['admitted'],
        admission=admission, stop_reason=None), observation, local.desired, observation_is_fresh=fresh)
    from rgbd_servoing.robot.hybrid.c2_optimized_execution import label_c2_operational_reports
    label_c2_operational_reports(report)
    guards = current_guards() if report['passed'] else None
    report['checks']['current_hardware_guards'] = bool(guards and guards['passed'])
    report['passed'] = all(report['checks'].values())
    decision.update(c2_precision_first=dict(precision=report, admission=admission),
        precision_pregrasp=report, precision_operational_converged=report['passed'],
        active_operational_criterion='precision', operational_current_hardware_guards=guards)
    if report['passed']:
        decision['stop_reason'] = 'precision_pregrasp_converged'
    elif admission['admitted']:
        decision.update(stop_reason='coarse_geometry_converged_precision_pending',
            next_stage=dict(branch='evaluate_actual_A6_terminal_for_local_entry',
                            reason='c2_coarse_success_precision_not_met'))
    else:
        decision.update(stop_reason='phase2_local_entry_rejected',
            next_stage=dict(branch='pipeline_failure', reason='c2_actual_endpoint_local_entry_rejected'))
    return decision
