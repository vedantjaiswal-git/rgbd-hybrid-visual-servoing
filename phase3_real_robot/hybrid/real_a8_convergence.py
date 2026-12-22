"""Opt-in real A8 pre-grasp termination; frozen strict diagnostics are untouched."""
import math

CONVERGENCE_POLICIES = ('frozen-strict', 'operational-pregrasp')


def operational_diagnostics(decision, observation, desired, observation_is_fresh):
    state = decision.get('state') or {}
    area = float((state.get('moments') or {}).get('area_px', float('nan')))
    goal_area = float(desired.get('area_px', float('nan')))
    centroid = float(state.get('centroid_error_norm_px', float('nan')))
    angle = abs(float(state.get('wrapped_orientation_error_deg', float('nan'))))
    finite = all(math.isfinite(x) for x in (area, goal_area, centroid, angle)) and area > 0 and goal_area > 0
    admission = decision.get('admission')
    checks = dict(
        finite_features=finite,
        centroid_norm_at_most_10_px=finite and 0 <= centroid <= 10.,
        relative_area_error_at_most_10_percent=finite and .9*goal_area <= area <= 1.1*goal_area,
        d4_orientation_error_at_most_5_deg=finite and angle <= 5.,
        fresh_observation=bool(observation_is_fresh),
        stationary_capture=observation.get('stationary_capture') is True,
        physical_observation=bool((observation.get('physical_observation_guards') or {}).get('passed', False)),
        state_safety=bool((state.get('safety') or {}).get('safety_ok', False)),
        admitted=decision.get('entry_admitted') is True and (admission is None or admission.get('admitted') is True),
        frozen_failure_absent=decision.get('stop_reason') in (None, 'converged_five_consecutive_observations'))
    return dict(checks=checks, passed=all(checks.values()),
        centroid_error_norm_px=centroid, absolute_orientation_error_deg=angle,
        absolute_relative_area_error=abs(area-goal_area)/goal_area if finite else None,
        thresholds=dict(centroid_error_norm_px=10., absolute_relative_area_error=.1,
                        absolute_orientation_error_deg=5.))


def precision_diagnostics(decision, observation, desired, observation_is_fresh):
    """Same accepted-observation guards, stricter visual limits only."""
    report = operational_diagnostics(decision, observation, desired, observation_is_fresh)
    checks = report['checks']
    finite = checks['finite_features']
    area = float((decision.get('state') or {}).get('moments', {}).get('area_px', float('nan')))
    goal_area = float(desired.get('area_px', float('nan')))
    checks.pop('centroid_norm_at_most_10_px')
    checks.pop('relative_area_error_at_most_10_percent')
    checks['centroid_norm_at_most_5_px'] = finite and 0 <= report['centroid_error_norm_px'] <= 5.
    checks['relative_area_error_at_most_5_percent'] = finite and .95*goal_area <= area <= 1.05*goal_area
    report['thresholds'].update(centroid_error_norm_px=5., absolute_relative_area_error=.05)
    report['passed'] = all(checks.values())
    return report


def apply_operational_stop(decision, diagnostics, current_hardware_guards, precision=None):
    """No command on success; safety failures and strict results retain their meaning."""
    diagnostics['checks']['current_hardware_guards'] = bool(current_hardware_guards and current_hardware_guards.get('passed'))
    diagnostics['passed'] = all(diagnostics['checks'].values())
    decision['operational_pregrasp'] = diagnostics
    decision['original_operational_converged'] = diagnostics['passed']
    active = diagnostics
    reason = 'operational_pregrasp_converged'
    if precision is not None:
        precision['checks']['current_hardware_guards'] = diagnostics['checks']['current_hardware_guards']
        precision['passed'] = all(precision['checks'].values())
        decision['precision_pregrasp'] = precision
        decision['precision_operational_converged'] = precision['passed']
        active, reason = precision, 'precision_pregrasp_converged'
    decision['active_operational_criterion'] = 'precision' if precision is not None else 'original'
    # Legacy flag continues to describe ACTIVE termination, never a diagnostic
    # original pass that must continue in the precision experiment.
    decision['operational_pregrasp_converged'] = active['passed']
    if active['passed']:
        decision.update(command=None, mapping=None, stop_reason=reason)
