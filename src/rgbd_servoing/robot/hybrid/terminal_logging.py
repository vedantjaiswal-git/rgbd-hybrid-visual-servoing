"""Read-only terminal rendering of existing hybrid decisions; no predictions."""
import math

import numpy as np


def shown(value):
    if value is None:
        return 'N/A'
    if isinstance(value, (list, tuple, np.ndarray)):
        return '['+', '.join(shown(v) for v in value)+']'
    if isinstance(value, (float, np.floating)):
        return format(float(value), '.7g') if math.isfinite(value) else 'N/A'
    return str(value)


def difference(current, predicted):
    return None if current is None or predicted is None else current-predicted


def percent(value):
    return None if value is None else 100*value


def guard_status(record):
    if record is None:
        return 'N/A'
    passed = record.get('passed', record.get('admitted', record.get('safety_ok')))
    failed = record.get('failed', record.get('failed_checks'))
    if failed is None:
        failed = [key for key, value in record.items() if value is False and key != 'safety_ok']
    return ('PASS' if passed is True else 'FAIL' if passed is False else 'N/A') + (
        ' ('+', '.join(failed)+')' if failed else '')


def decision_text(index, decision, observation, desired, frozen_a8=None, mode=None, depth_profile='frozen-90'):
    """Render stored measurements/commands only; absent predictions stay N/A."""
    stage = decision.get('stage', 'N/A')
    directory = observation.get('metric_dir')
    observation_id = getattr(directory, 'name', None) or observation.get('label')
    tag = f'decision={index:03d} observation={shown(observation_id)} stage={stage}'
    status = 'N/A (shadow; no execution)' if mode == 'shadow' else 'N/A (not yet executed)'
    if decision.get('actual_final_joint_state'):
        status = 'VERIFIED'
    elif decision.get('delta_q_rad') is None:
        status = 'N/A (no target)'
    lines = [f'[{tag}]']
    coarse = observation.get('coarse_state') or {}
    if stage == 'A6':
        chosen = decision.get('selected') or {}
        predicted = chosen.get('predicted') or {}
        area, goal_area = coarse.get('area_px'), coarse.get('analytical_goal_area_px', desired.get('area_px'))
        deficit = difference(goal_area, area)
        lines.append('  centroid_px='+shown(coarse.get('moment_centroid_px'))+' desired='+shown(desired.get('centroid_px'))+
            ' error_px='+shown(coarse.get('generated_goal_centroid_error_uv_px'))+
            ' area_px='+shown(area)+' desired='+shown(goal_area)+' deficit_px2='+shown(deficit)+
            ' deficit_pct='+shown(None if not goal_area or deficit is None else 100*deficit/goal_area))
        depths = coarse.get('depth_statistics') or {}
        lines.append('  orientation_error_deg='+shown(coarse.get('signed_d4_goal_relative_orientation_error_deg',
            coarse.get('signed_c2_goal_relative_orientation_error_deg')))+' weighted_error='+shown(coarse.get('weighted_error_norm'))+
            ' median_depth_m='+shown(depths.get('median_m'))+' measured_depth_pct='+shown(percent(depths.get('valid_fraction'))))
        improvement = ', '.join(key+'='+shown(difference(coarse.get(source), predicted.get(source))) for key, source in
            (('centroid_px', 'generated_goal_centroid_error_px'), ('relative_area', 'absolute_relative_area_error'),
             ('orientation_deg', 'absolute_c2_error_deg'), ('weighted', 'weighted_error_norm')))
        lines.append('  selected='+shown(chosen.get('name'))+' predicted_error_reduction: '+improvement+
            ' requested_dq_rad='+shown(decision.get('delta_q_rad'))+' execution='+status)
        strict = decision.get('strict_success')
        strict = strict.get('strict_instantaneous_completion') if isinstance(strict, dict) else strict
        lines.append('  strict_success='+shown(strict)+' stop='+shown(decision.get('stop_reason')))
    elif stage.startswith('A8'):
        state = decision.get('state') or {}
        command, mapping = decision.get('command') or {}, decision.get('mapping') or {}
        cfg = frozen_a8 or {}
        parameters = state.get('real_a8_parameters') or {}
        proposed = None if not mapping or decision.get('stop_reason') else decision.get('updates', 0)+1
        lines.append('  observed_iteration='+shown(decision.get('observation'))+' updates_completed='+shown(decision.get('updates'))+
            ' proposed_update='+shown(proposed)+' centroid_error_px='+shown(state.get('centroid_error_px'))+
            ' scale_rho_error='+shown(state.get('inverse_sqrt_area_error'))+
            ' orientation_error_deg='+shown(state.get('wrapped_orientation_error_deg'))+' weighted_error='+shown(state.get('weighted_error_norm')))
        lines.append('  measured_depth_pct='+shown(percent((state.get('depth_fit') or {}).get('valid_fraction')))+
            ' required_measured_depth_pct='+shown(parameters.get('min_measured_depth_pct', 90. if depth_profile == 'frozen-90' else 80.))+
            ' required_depth_fraction_pct='+shown(parameters.get('min_depth_fraction_pct', parameters.get('min_measured_depth_pct', 90. if depth_profile == 'frozen-90' else 80.)))+
            ' joint_step_cap_rad='+shown(parameters.get('max_joint_step_rad', cfg.get('max_joint_step_rad')))+
            ' depth_profile='+depth_profile+' gain='+shown(command.get('gain', cfg.get('gain')))+
            ' damping='+shown(command.get('damping', cfg.get('damping')))+' joint_dq_rad='+shown(mapping.get('dq'))+
            ' max_step_rad='+shown(mapping.get('max_abs_dq'))+' norm_step_rad='+shown(mapping.get('norm_dq'))+
            ' predicted_improvement='+shown(decision.get('predicted_improvement')))
        lines.append('  state='+guard_status(state.get('safety'))+' admission='+guard_status(decision.get('admission'))+
            ' previously_admitted='+shown(decision.get('entry_admitted'))+
            ' physical_observation='+guard_status(decision.get('physical_observation_guards'))+
            ' trajectory='+guard_status(decision.get('hardware_guards'))+' execution='+status+' stop='+shown(decision.get('stop_reason')))
        if 'operational_pregrasp_converged' in decision:
            lines.append('  operational_pregrasp_converged='+shown(decision['operational_pregrasp_converged'])+
                ' operational_errors='+shown(decision.get('operational_pregrasp'))+
                ' active_operational_criterion='+shown(decision.get('active_operational_criterion'))+
                ' original_operational_converged='+shown(decision.get('original_operational_converged'))+
                ' precision_operational_converged='+shown(decision.get('precision_operational_converged'))+
                ' precision_errors='+shown(decision.get('precision_pregrasp'))+
                ' strict_native_converged='+shown(decision.get('native_converged'))+
                ' strict_instantaneous_pass='+shown(decision.get('terminal_pass')))
        if state.get('real_a8_depth_quality') is not None:
            quality = state['real_a8_depth_quality']
            lines.append('  independent_depth_quality='+guard_status(quality)+
                ' limits_status='+shown(quality.get('limits_status'))+' physical_execution_authorized=False')
            metrics = quality.get('metrics', {})
            lines.append('  depth_diagnostics_only quadrants='+shown(metrics.get('quadrant_valid_fractions'))+
                ' axial_residual_median_p95_m='+shown([metrics.get('axial_residual_median_m'), metrics.get('axial_residual_p95_m')])+
                ' recorded_plane_residual_median_p95_m='+shown([metrics.get('recorded_plane_residual_median_m'), metrics.get('recorded_plane_residual_p95_m')]))
    else:
        lines.append('  requested_dq_rad='+shown(decision.get('delta_q_rad'))+' execution='+status+
                     ' stop='+shown(decision.get('stop_reason')))
    return '\n'.join(lines)


def execution_text(index, decision, after=None, error=None, not_executed=None):
    tag = f'[EXECUTION decision={index:03d} stage={decision.get("stage", "N/A")}]'
    if error is not None:
        return tag+' FAILED/INTERRUPTED: '+str(error)+'; publication/result: consult existing trajectory_execution.json'
    if after is None:
        return tag+' '+(not_executed or 'N/A')
    q = decision.get('current_q_rad')
    actual = None if q is None else np.asarray(after['positions_rad'])-np.asarray(q)
    return tag+' VERIFIED actual_dq_rad='+shown(actual)+' final_q_rad='+shown(after.get('positions_rad'))


def handoff_text(reason, admission=None, pending=False):
    outcome = 'PENDING fresh endpoint observation' if pending else guard_status(admission)
    return '=== A6 -> A8 HANDOFF | reason='+shown(reason)+' | admission='+outcome+' ==='
