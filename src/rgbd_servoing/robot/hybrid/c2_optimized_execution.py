"""C2 compatibility for the successful Oct-30 P2 D4 runtime settings.

No actuator or ROS entry point. D4 implementations and experiment files remain
unchanged; only the geometry-specific feature/provenance checks differ.
"""
import copy
import json
from pathlib import Path

import numpy as np

from rgbd_servoing.robot.hybrid import real_c2
from rgbd_servoing.robot.hybrid.frozen_source import ROOT, source_record
from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import apply_depth_policy, depth_policy_for_goal
from rgbd_servoing.robot.hybrid.d4_completed_prediction import CompletedD4Prediction
from rgbd_servoing.robot.hybrid.real_a8_depth_quality import measured_quality
from rgbd_servoing.robot.hybrid.real_a8_gain import apply_gain_mode
from rgbd_servoing.simulation.cube.utils.analytical_moment_interaction_matrix import build_analytical_moment_interaction_matrix
from rgbd_servoing.simulation.cuboid.depth_geometry import ORIENTATION_ANISOTROPY_THRESHOLD

NAME = 'c2-d4-optimized-depth40-v3'
PRECISION_NAME = 'c2-d4-optimized-precision-depth35-v4'
PRECISION30_NAME = 'c2-d4-optimized-precision-depth30-v5'
PRECISION25_NAME = 'c2-d4-optimized-precision-depth25-v6'
PRECISION20_NAME = 'c2-d4-optimized-precision-depth20-v7'
CONFIG = ROOT/'src/rgbd_servoing/robot/config/real_c2_execution_optimized_d4_v3.json'
APPROACH_GOALS = ROOT/'src/rgbd_servoing/robot/config/real_c2_endpoint_approach_candidates_v1.json'


def selected(args):
    return getattr(args, 'perception_profile', None) == 'C2' and getattr(args, 'c2_execution_profile', None) in (NAME, PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME)


def configuration(profile=None):
    if profile in (PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME):
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import configuration as precision_config
        return precision_config(profile)
    config = json.loads(CONFIG.read_text())
    real_c2.checked_source(config['source_validated_D4_run'])
    real_c2.checked_source(config['source_D4_result'])
    real_c2.checked_source(config['source_D4_local_controller'])
    source = json.loads((ROOT/config['source_validated_D4_run']['path']).read_text())
    result = json.loads((ROOT/config['source_D4_result']['path']).read_text())
    if not result['precision_operational_converged'] or not result['experiment_success']:
        raise ValueError('Optimized C2 source must be a successful D4 precision run')
    expected = {key: source[key] for key in config['settings'] if key != 'perception_profile'}
    expected.update(perception_profile='C2', a6_prediction_mode='completed-c2-mask')
    if config['settings'] != expected or config['name'] != NAME:
        raise ValueError('C2 optimized settings differ from the declared D4 source')
    return config


def authorized_goal(path, color, config):
    """Keep v2 pins unchanged; bind endpoint revisions to a separate manifest."""
    record = source_record(path)
    if record == config['approved_goals'][color]:
        return record, None
    if config['name'] in (PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME):
        raise ValueError('This C2 precision experiment requires its exact pinned +20 mm green goal')
    if APPROACH_GOALS.exists():
        manifest = json.loads(APPROACH_GOALS.read_text())
        if (manifest.get('base_execution_profile') == source_record(CONFIG)
                and manifest.get('execution_settings_unchanged') is True
                and record == manifest.get('selected_candidates', {}).get(color)):
            real_c2.checked_source(manifest['generator'])
            return record, source_record(APPROACH_GOALS)
    if config['name'] == PRECISION_NAME and color == 'green':
        from rgbd_servoing.robot.hybrid.c2_trial04_closer import MANIFEST
        if MANIFEST.exists():
            manifest = json.loads(MANIFEST.read_text())
            if (record == manifest.get('selected_green_goal')
                    and manifest.get('execution_profile') == source_record(
                        ROOT/'src/rgbd_servoing/robot/config/real_c2_precision_depth35_v4.json')):
                real_c2.checked_source(manifest['generator'])
                return record, source_record(MANIFEST)
    raise ValueError('Optimized C2 goal path/hash/color differs from the pinned experimental candidates')


def validate_run(args):
    from rgbd_servoing.robot.hybrid.red_workspace_c2 import validate_args
    validate_args(args)
    profile = getattr(args, 'c2_execution_profile', None)
    config = configuration(profile)
    if not selected(args) or args.mode not in ('shadow', 'execute'):
        raise ValueError('Explicit optimized C2 execution profile required')
    for key, expected in config['settings'].items():
        if getattr(args, key, None) != expected:
            raise ValueError(f'Optimized C2 requires explicit {key}={expected}')
    if bool(getattr(args, 'autonomous_execute', False)) != (args.mode == 'execute'):
        raise ValueError('Optimized C2 requires autonomous execute, or non-actuating shadow')
    if getattr(args, 'endpoint_json', None) or args.mode == 'execute' and getattr(args, 'snapshot_dir', None):
        raise ValueError('Optimized C2 execution requires fresh HOME-start observations')
    color = getattr(args, 'c2_object', None)
    if color not in config['approved_goals'] or getattr(args, 'goal_json', None) is None:
        raise ValueError('Optimized C2 requires an explicit accepted red or green goal')
    path = Path(args.goal_json).expanduser().resolve()
    goal_record, revision_manifest = authorized_goal(path, color, config)
    goal = json.loads(path.read_text())
    real_c2.validate_goal(goal, color)
    if depth_policy_for_goal(goal) is None:
        raise ValueError('Optimized C2 requires the actual measured-depth 40% policy')
    from rgbd_servoing.robot.hybrid.trajectory import path_tolerance_configuration, validate_timing_profile
    validate_timing_profile(args.trajectory_timing_profile, args.runtime_optimization_profile)
    path_tolerance_configuration(args.trajectory_path_tolerance_profile, args.runtime_optimization_profile)
    config_path = CONFIG
    if profile in (PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME):
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import config_path as precision_config_path
        config_path = precision_config_path(profile)
    result = dict(real_c2_profile=source_record(config_path), c2_object=color,
        object_dimensions_m=real_c2.object_dimensions(color),
        physical_execution_enabled=args.mode == 'execute',
        c2_execution_authorization=dict(name=profile, profile=source_record(config_path), mode=args.mode,
            goal=goal_record, goal_revision_manifest=revision_manifest, object_color=color, maximum_physical_targets=0,
            autonomous_execution=args.mode == 'execute'),
        optimized_source_D4_run=config['source_validated_D4_run'])
    if getattr(args, 'red_workspace_reference', False):
        from rgbd_servoing.robot.hybrid.red_workspace_c2 import policy_record
        result.update(red_workspace_reference=True, active_depth_admission=policy_record(),
                      object_depth_35_requirement_applied='per_observation_when_direct_source_selected')
        result['c2_execution_authorization'].update(red_workspace_reference=True,
                                                   workspace_policy=policy_record())
    return result


def runtime_configuration(args):
    validate_run(args)
    config = configuration(args.c2_execution_profile)
    return dict(name=args.c2_execution_profile, source_D4_run=config['source_validated_D4_run'], settings=config['settings'],
        feature_damping=.01, adaptive_gain_range=[.06, .18],
        local_controller_maximum_updates=config['local_controller_maximum_updates'],
        physical_execution_authorized=False)


def check_execution_authorization(io, autonomous_execute):
    auth = io.c2_execution_authorization
    workspace = bool(getattr(io, 'red_workspace_reference', False))
    if workspace or auth.get('red_workspace_reference'):
        from rgbd_servoing.robot.hybrid.red_workspace_c2 import policy_record
        if (not workspace or auth.get('red_workspace_reference') is not True
                or auth.get('object_color') != 'red' or auth.get('workspace_policy') != policy_record()):
            raise RuntimeError('Red workspace actuator policy/source changed')
    real_c2.checked_source(auth['profile'])
    config = configuration(auth['name'])
    config_path = CONFIG
    if auth['name'] in (PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME):
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import config_path as precision_config_path
        config_path = precision_config_path(auth['name'])
    expected_goal, revision_manifest = authorized_goal(io.goal_path, auth['object_color'], config)
    if (auth['profile'] != source_record(config_path) or auth['name'] not in (NAME, PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME) or auth['mode'] != 'execute'
            or not autonomous_execute or auth['autonomous_execution'] is not True
            or auth['maximum_physical_targets'] != 0
            or source_record(io.goal_path) != auth['goal']
            or auth['goal'] != expected_goal
            or auth.get('goal_revision_manifest') != revision_manifest):
        raise RuntimeError('Optimized C2 actuator authorization differs from the accepted full-run profile')
    goal = json.loads(io.goal_path.read_text())
    real_c2.validate_goal(goal, auth['object_color'])
    if depth_policy_for_goal(goal) is None:
        raise RuntimeError('Optimized C2 actuator requires actual measured-depth 40%')


class CompletedC2Prediction(CompletedD4Prediction):
    """Reuse the unchanged arbitrary-mask planar projector with C2 metadata."""
    def predict(self, target, desired_angle_deg):
        mask, metrics = super().predict(target, desired_angle_deg)
        metrics.update(a6_prediction_mode='completed-c2-mask', orientation_task_symmetry='C2',
            orientation_equivalence_deg=180.)
        return mask, metrics


def c2_measured_quality(observation, state, stack, *, minimum_valid_fraction=.40):
    """Retain D4 measured-depth/provenance checks; replace only its D4 feature-row check."""
    report = measured_quality(observation, state, stack, minimum_valid_fraction=.40, experimental_depth_40=True)
    checks = report['checks']
    checks.pop('corner_depths_match_d4_interaction', None)
    interaction = build_analytical_moment_interaction_matrix(state['moments'],
        inverse_depth_plane=state['depth_fit']['inverse_depth_plane'], symmetry='c2',
        orientation_mode='anisotropy', orientation_anisotropy_threshold=ORIENTATION_ANISOTROPY_THRESHOLD)
    checks['c2_interaction_matches_measured_plane'] = bool(np.allclose(
        state['interaction_matrix'], interaction['interaction_matrix'], atol=1e-9, rtol=0))
    report.update(passed=all(checks.values()), failed=[k for k, v in checks.items() if not v],
        feature_family='C2_PCA_modulo_180', d4_edge_row_not_used=True)
    if minimum_valid_fraction != .40:
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import reduced_depth_quality
        report = reduced_depth_quality(report, observation, state, minimum_valid_fraction)
    return report


def configure_local(local, goal, *, profile=None, workspace_reference=False):
    """Apply the measured-depth, cap, gain and budget of the validated D4 bundle."""
    if not getattr(local, 'c2', False):
        raise ValueError('Optimized C2 local adapter cannot configure D4')
    config = configuration(profile)
    if workspace_reference:
        if goal.get('object_color') != 'red' or profile != PRECISION_NAME:
            raise ValueError('Workspace local controller is red precision only')
        from rgbd_servoing.robot.hybrid.red_workspace_c2 import configure_local as configure_workspace
        configure_workspace(local)
    elif profile in (PRECISION_NAME, PRECISION30_NAME, PRECISION25_NAME, PRECISION20_NAME):
        from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import depth_policy
        apply_depth_policy(local, goal, experimental_policy=depth_policy(goal, profile=profile))
    else:
        apply_depth_policy(local, goal)
    local.s.a8 = copy.copy(local.s.a8)
    local.s.a8.FROZEN = copy.deepcopy(local.s.a8.FROZEN)
    step = config['settings']['a8_max_joint_step_rad']
    local.s.a8.FROZEN.update(max_joint_step_rad=step,
        maximum_controller_updates=config['local_controller_maximum_updates'],
        maximum_observations=config['local_controller_maximum_updates']+1,
        interaction_condition_max=config['interaction_condition_max'])
    original_observe, original_decide = local.observe_state, local.decide

    def observe(observation):
        state = original_observe(observation)
        if workspace_reference:
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import quality as workspace_quality
            quality = workspace_quality(observation, state, local.s)
        else:
            quality = c2_measured_quality(observation, state, local.s,
                minimum_valid_fraction=config['minimum_measured_depth_fraction'])
        state['real_a8_depth_quality'] = quality
        state['real_a8_parameters'] = dict(min_measured_depth_pct=100*config['minimum_measured_depth_fraction'],
            min_depth_fraction_pct=100*config['minimum_measured_depth_fraction'],
            max_joint_step_rad=step, runtime_optimization_profile=config['name'])
        if workspace_reference:
            direct = observation['workspace_surface']['selected_surface_source'] == 'direct-object'
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import NAME
            state['real_a8_parameters'].update(min_measured_depth_pct=35. if direct else None,
                min_depth_fraction_pct=35. if direct else None, active_depth_policy=NAME)
        safety = state['safety']
        safety['real_a8_depth_quality_passed'] = quality['passed']
        safety['safety_ok'] = bool(all(v for k, v in safety.items() if k != 'safety_ok'))
        return state

    def decide(observation, map_delta, *args, **kwargs):
        def checked_mapping(camera, limit):
            mapping = map_delta(camera, limit)
            dq, target = np.asarray(mapping['dq'], float), np.asarray(mapping['q_target'], float)
            current = np.asarray(local.states[-1]['actual_q'], float)
            if (dq.shape != (6,) or not np.isfinite(dq).all() or np.max(abs(dq)) > np.nextafter(step, np.inf)
                    or target.shape != (6,) or not np.isfinite(target).all()
                    or not np.array_equal(target, current+dq)):
                raise ValueError('Optimized C2 mapped displacement exceeds the transferred D4 cap')
            return mapping
        decision = original_decide(observation, checked_mapping, *args, **kwargs)
        if decision['stop_reason'] == 'maximum_150_updates_reached':
            decision['stop_reason'] = f"maximum_{local.s.a8.FROZEN['maximum_controller_updates']}_updates_reached"
        return decision

    local.observe_state, local.decide = observe, decide
    apply_gain_mode(local, config['settings']['a8_gain_mode'])
    return local


def label_c2_operational_reports(*reports):
    """Numeric 5 px/5%/5 degree criteria are unchanged; angle is C2-relative."""
    for report in reports:
        if report is not None:
            report['checks']['c2_orientation_error_at_most_5_deg'] = report['checks'].pop('d4_orientation_error_at_most_5_deg')
            report['orientation_equivalence_deg'] = 180.
