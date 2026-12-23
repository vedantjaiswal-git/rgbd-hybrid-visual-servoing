#!/usr/bin/env python3
"""Shadow, interactive or explicitly autonomous execution of frozen A6/A7/A8 targets.

Default is shadow. One current actual observation produces one complete policy
decision; shadow does not invent post-motion observations or advance counters.
Execute recaptures after each complete full position target, using the exact
same policy code and hardware-guard computations.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

import numpy as np
from rgbd_servoing.robot.hybrid.frozen_source import verify_sources, write_json, serial, source_record
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack, CoarsePolicy, CornerPolicy, MomentPolicy
from rgbd_servoing.robot.hybrid.real_a8_gain import GAIN_MODES, validate_gain_mode, apply_gain_mode
from rgbd_servoing.robot.hybrid.runtime_profiles import PROFILE_NAMES, APPROVED_EXPANDED_PROFILE, validate_runtime_profile
from rgbd_servoing.robot.hybrid.d4_completed_prediction import PREDICTION_MODES
from rgbd_servoing.robot.hybrid.real_io import GOAL, load_goal, RealIO, perception_configuration, goal_configuration, prediction_configuration
from rgbd_servoing.robot.hybrid import c2_optimized_execution as optimized_c2
from rgbd_servoing.robot.hybrid import c2_precision_pregrasp as precision_c2
from rgbd_servoing.robot.hybrid.trajectory import (plan, execute, validate_speed_ceiling,
    PATH_TOLERANCE_PROFILES, path_tolerance_configuration, TIMING_PROFILES,
    validate_timing_profile, tracking_timing)
from rgbd_servoing.robot.hybrid.real_a8_depth_profile import DEPTH_PROFILES, validate_depth_profile, apply_depth_profile, validate_a8_parameters, validate_depth_fraction_pct, SUPERVISED_EXECUTION_PROTOCOL, AUTONOMOUS_EXECUTION_PROTOCOL
from rgbd_servoing.robot.hybrid.real_a8_convergence import CONVERGENCE_POLICIES, operational_diagnostics, precision_diagnostics, apply_operational_stop
from rgbd_servoing.robot.hybrid.terminal_logging import decision_text, execution_text, handoff_text


def summary_text(result):
    lines = [f"MODE: {result['mode']}; command_published: {result['command_published']}",
             f"autonomous_execute: {bool(result.get('autonomous_execute', False))}",
             f"stage: {result.get('stage')}", f"stop: {result.get('stop_reason')}"]
    for key in ("selected_candidate", "q_current", "q_target", "dq", "max_abs_dq", "norm_dq",
                "predicted_depth_m", "image_margin_px", "strict_success", "handoff", "next_action",
                "a8_experimental_depth_45", "a8_experimental_depth_40", "operational_pregrasp_converged", "original_operational_converged", "precision_operational_converged", "active_operational_criterion", "local_native_convergence", "local_terminal_instantaneous_pass", "experiment_success",
                "trajectory_duration_s", "home_max_abs_error_rad", "ready_for_first_physical_step", "reason"):
        lines.append(f"{key}: {serial(result.get(key))}")
    if result.get('c2_experimental_depth_policy'):
        lines.append('C2 actual measured-depth minimum: '+str(
            100*result['c2_experimental_depth_policy']['minimum_measured_depth_fraction'])+'%')
    return "\n".join(lines)+"\n"


def finish_corner(local, observation, io, output, result, target_budget, autonomous_execute=False,
                  trajectory_speed_ceiling=.018):
    """Frozen corner core:2543-2605 restores best online q and recaptures.

    This full restoration target has no frozen per-update .015 cap. Hardware
    path guards, target budget and explicit execution authorization still apply.
    """
    restoration = output / "A7_best_online_restoration"
    restoration.mkdir()
    trajectory = plan(observation["q"], local.best_q, io.kin.velocity, speed_ceiling=trajectory_speed_ceiling)
    guards = io.target_guards(observation, trajectory, "A7_best_online_restoration")
    record = dict(best_q=local.best_q, best_rmse=local.best_rmse,
                  best_observation=local.best_observation, trajectory=trajectory,
                  hardware_guards=guards, command_published=False, autonomous_execute=autonomous_execute)
    write_json(restoration / "decision.json", record)
    if target_budget > 0 and result["completed_physical_targets"] >= target_budget:
        result.update(stop_reason="hardware_test_target_budget_before_best_restoration",
                      reason="Frozen best restoration remains pending; hardware test cap reached")
        return
    after = execute(trajectory, io, restoration, guards, autonomous_execute=autonomous_execute)
    result["command_published"] = True
    result["completed_physical_targets"] += 1
    fresh = io.capture()
    quad = local.s.corner.extract_quad_from_mask_ibvs(fresh["mask"])
    _, rmse = local.s.corner.align_goal_quad_to_current_ibvs(quad, local.goal)
    record.update(command_published=True, actual_final_joint_state=after,
                  restored_corner_rmse=float(rmse),
                  fresh_observation=str(fresh["metric_dir"] / "observation.json"))
    write_json(restoration / "decision.json", record)
    result["best_restoration_completed"] = True
    result["restored_corner_rmse"] = float(rmse)


def validate_a6_min_trajectory_duration(value):
    duration = float(value)
    if not math.isfinite(duration) or duration < .5:
        raise ValueError('--a6-min-trajectory-duration-s must be finite and >= 0.5 seconds')
    return duration


def validate_supervised_run(args):
    """Restrict the reviewed 80% execution pathway to a fresh home-start D4 run."""
    from rgbd_servoing.robot.hybrid.red_workspace_c2 import validate_args as validate_workspace
    validate_workspace(args)
    from rgbd_servoing.robot.hybrid.real_c2 import validate_run
    validate_run(args)
    if optimized_c2.selected(args):
        return
    validate_a6_min_trajectory_duration(getattr(args, 'a6_min_trajectory_duration_s', .5))
    validate_runtime_profile(args)
    validate_timing_profile(getattr(args, 'trajectory_timing_profile', 'quintic-default'),
                            getattr(args, 'runtime_optimization_profile', None))
    path_tolerance_configuration(getattr(args, 'trajectory_path_tolerance_profile', 'standard-015'),
                                 getattr(args, 'runtime_optimization_profile', None))
    profile = getattr(args, 'a8_depth_profile', 'frozen-90')
    validate_depth_profile(profile, args.mode, getattr(args, 'autonomous_execute', False))
    measured_pct, _ = validate_a8_parameters(profile, getattr(args, 'a8_min_measured_depth_pct', None),
                           getattr(args, 'a8_max_joint_step_rad', .008), getattr(args, 'a8_experimental_depth_45', False), getattr(args, 'a8_experimental_depth_40', False),
                           runtime_optimization_profile=getattr(args,'runtime_optimization_profile',None))
    validate_depth_fraction_pct(profile, getattr(args, 'a8_min_depth_fraction_pct', None), measured_pct,
        getattr(args, 'a8_experimental_depth_45', False), getattr(args, 'a8_experimental_depth_40', False))
    if getattr(args, 'a8_experimental_depth_45', False) and getattr(args, 'a8_min_depth_fraction_pct', None) != 45.:
        raise ValueError('Experimental 45% depth requires both coverage arguments explicitly set to 45')
    if getattr(args, 'a8_experimental_depth_40', False) and (
            getattr(args, 'a8_min_depth_fraction_pct', None) not in (30., 40.)
            or args.a8_min_depth_fraction_pct != args.a8_min_measured_depth_pct):
        raise ValueError('Experimental depth requires both coverage arguments explicitly set to matching 30 or 40')
    convergence = getattr(args, 'a8_convergence_policy', 'frozen-strict')
    if getattr(args, 'a8_precision_pregrasp_5', False) and convergence != 'operational-pregrasp':
        raise ValueError('--a8-precision-pregrasp-5 requires --a8-convergence-policy operational-pregrasp')
    if convergence not in CONVERGENCE_POLICIES:
        raise ValueError('Unknown real A8 convergence policy')
    if convergence == 'operational-pregrasp' and (profile != 'real-80-supervised'
            or getattr(args, 'controller', None) not in ('phase2', 'A8')
            or getattr(args, 'perception_profile', None) != 'D4'):
        raise ValueError('operational-pregrasp requires real-80-supervised D4 Phase2 or A8')
    if getattr(args, 'a8_precision_pregrasp_5', False):
        selected = getattr(args, 'goal_json', None)
        approved = ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
        if selected is None or Path(selected).expanduser().resolve() != approved.resolve():
            raise ValueError('Precision experiment requires the explicit unchanged E04 corrected D4 goal')
    if profile != 'real-80-supervised' or args.mode != 'execute':
        return
    if not getattr(args, 'require_home', False) or getattr(args, 'controller', None) != 'phase2':
        raise ValueError('real-80-supervised execute requires --require-home --controller phase2; endpoint resume is not reviewed')
    if getattr(args, 'snapshot_dir', None) or getattr(args, 'endpoint_json', None):
        raise ValueError('real-80-supervised execute requires fresh live observations and fresh controller history')
    if (getattr(args, 'perception_profile', None) != 'D4'
            or getattr(args, 'a6_prediction_mode', None) != 'completed-d4-mask'):
        raise ValueError('real-80-supervised execute requires D4 perception and completed-d4-mask prediction')
    approved_goal = ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
    selected_goal = getattr(args, 'goal_json', None)
    if selected_goal is None or Path(selected_goal).expanduser().resolve() != approved_goal.resolve():
        raise ValueError('real-80-supervised execute requires the explicit corrected 35 mm D4 goal')


def runtime_measurements(output, started, finished):
    """Summarize measured intervals only; missing phase timings remain absent."""
    stages, captures, phase_values = {}, [], {}
    for path in output.glob('decision_*/trajectory_execution.json'):
        record = json.loads(path.read_text())
        stage = record['target'].get('stage', 'unknown')
        row = stages.setdefault(stage, dict(attempted=0, completed=0, planned_s=0., execution_intervals_s=0.))
        row['attempted'] += 1
        row['completed'] += int(bool(record.get('completed')))
        row['planned_s'] += record['target']['duration_s']
        if record.get('finished_monotonic') is not None:
            row['execution_intervals_s'] += record['finished_monotonic']-record['started_monotonic']
        phases = {}
        if record.get('action_result_received_monotonic') is not None:
            phases['dispatch_and_action_wait_s'] = record['action_result_received_monotonic']-record['started_monotonic']
        if record.get('target_verification_started_monotonic') is not None:
            phases['post_action_wait_s'] = record['target_verification_started_monotonic']-record['post_action_wait_started_monotonic']
        for source, key in (('physical_verification', 'target_settling_s'),
                            ('physical_stop_verification', 'abort_stop_verification_s')):
            if isinstance(record.get(source), dict) and record[source].get('elapsed_s') is not None:
                phases[key] = record[source]['elapsed_s']
        for key, value in phases.items():
            phase_values.setdefault(key, []).append(value)
    for path in output.glob('decision_*/decision.json'):
        record = json.loads(path.read_text())
        if record.get('decision_and_planning_duration_s') is not None:
            key = record['stage']+'_decision_and_planning_s'
            phase_values.setdefault(key, []).append(record['decision_and_planning_duration_s'])
    for path in (output/'observations').rglob('observation.json'):
        record = json.loads(path.read_text())
        if 'capture_started_monotonic' not in record or 'capture_finished_monotonic' not in record:
            continue
        captures.append(record)
        for key, value in record.get('capture_stage_timings', {}).items():
            phase_values.setdefault(key, []).append(value)
    return dict(run_wall_clock_to_cleanup_s=finished-started, stages=stages,
        capture_records=len(captures),
        capture_span_s=(max(c['capture_finished_monotonic'] for c in captures)-
                        min(c['capture_started_monotonic'] for c in captures)) if captures else None,
        capture_span_definition='first capture start to last capture finish; includes inter-capture work',
        measured_phases={key: dict(total_s=sum(values), records=len(values)) for key, values in phase_values.items()})


def run(args):
    run_started = time.monotonic()
    validate_supervised_run(args)
    timing_profile = getattr(args, 'trajectory_timing_profile', 'quintic-default')
    gain_mode=(args.a8_gain_mode if optimized_c2.selected(args) else validate_gain_mode(
        getattr(args,'a8_gain_mode','frozen'),getattr(args,'a8_depth_profile','frozen-90'),
        getattr(args,'perception_profile',None),args.controller))
    camera_acquisition = getattr(args, 'camera_acquisition', 'per-observation')
    if camera_acquisition not in ('per-observation', 'persistent'):
        raise ValueError('Unknown camera acquisition mode')
    if camera_acquisition == 'persistent' and args.snapshot_dir:
        raise ValueError('Persistent camera acquisition cannot consume saved observations')
    speed_ceiling = validate_speed_ceiling(getattr(args, 'trajectory_speed_ceiling', .018))
    a6_min_duration = validate_a6_min_trajectory_duration(getattr(args, 'a6_min_trajectory_duration_s', .5))
    path_config = path_tolerance_configuration(
        getattr(args, 'trajectory_path_tolerance_profile', 'standard-015'),
        getattr(args, 'runtime_optimization_profile', None))
    perception_config = perception_configuration(getattr(args, "perception_profile", None))
    prediction_config = prediction_configuration(getattr(args, "a6_prediction_mode", "valid-depth-hull"),
                                                 perception_config["perception_profile"])
    depth_profile = validate_depth_profile(getattr(args, "a8_depth_profile", "frozen-90"), args.mode)
    depth_pct, a8_step = ((float(args.a8_min_measured_depth_pct), .036) if precision_c2.selected(args) else validate_a8_parameters(depth_profile,
        getattr(args, 'a8_min_measured_depth_pct', None), getattr(args, 'a8_max_joint_step_rad', .008), getattr(args, 'a8_experimental_depth_45', False), getattr(args, 'a8_experimental_depth_40', False),
        runtime_optimization_profile=getattr(args,'runtime_optimization_profile',None)))
    a8_options = (dict(min_measured_depth_pct=depth_pct, max_joint_step_rad=a8_step)
        if depth_profile != 'frozen-90' and (depth_pct != 80. or a8_step != .008) else {})
    if getattr(args,'runtime_optimization_profile',None)==APPROVED_EXPANDED_PROFILE:
        a8_options['runtime_optimization_profile']=APPROVED_EXPANDED_PROFILE
    fraction_pct = (float(args.a8_min_depth_fraction_pct) if precision_c2.selected(args) else validate_depth_fraction_pct(depth_profile,
        getattr(args, 'a8_min_depth_fraction_pct', None), depth_pct,
        getattr(args, 'a8_experimental_depth_45', False), getattr(args, 'a8_experimental_depth_40', False)))
    if getattr(args, 'a8_min_depth_fraction_pct', None) is not None:
        a8_options['min_depth_fraction_pct'] = fraction_pct
    experimental_depth_45 = bool(getattr(args, 'a8_experimental_depth_45', False))
    if experimental_depth_45:
        a8_options['experimental_depth_45'] = True
    experimental_depth_40 = bool(getattr(args, 'a8_experimental_depth_40', False))
    if experimental_depth_40:
        a8_options['experimental_depth_40'] = True
    precision_pregrasp = bool(getattr(args, 'a8_precision_pregrasp_5', False))
    convergence_policy = getattr(args, 'a8_convergence_policy', 'frozen-strict')
    autonomous_execute = bool(getattr(args, "autonomous_execute", False))
    if autonomous_execute and args.mode != "execute":
        raise ValueError("--autonomous-execute requires --mode execute")
    manifest = verify_sources()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing existing run: {output}")
    if ROOT / "data" not in output.parents and Path("/tmp") not in output.parents:
        raise ValueError("Use a new repository data/ or /tmp diagnostic directory")
    if args.mode == "execute" and args.snapshot_dir:
        raise ValueError("Execute cannot consume saved observations")
    selected_goal = getattr(args, "goal_json", None)
    goal_path = Path(selected_goal or GOAL).expanduser().resolve()
    goal, k, _, _, _ = load_goal(goal_path)
    c2_configuration = {}
    if perception_config['perception_profile'] == 'C2':
        from rgbd_servoing.robot.hybrid.real_c2 import validate_goal, validate_run
        validate_goal(goal, getattr(args, 'c2_object', None))
        c2_configuration = validate_run(args)
    if goal.get("perception_profile", perception_config["perception_profile"]) != perception_config["perception_profile"]:
        raise ValueError("Selected real goal differs from the perception profile")
    goal_config = goal_configuration(goal_path, goal)
    stack = make_stack(k, goal["object_dimensions_m"],
        **({'perception_profile': 'C2'} if perception_config['perception_profile'] == 'C2' else {}))
    output.mkdir(parents=True)
    result = dict(mode=args.mode, controller=args.controller, command_published=False,
        trajectory_timing_profile=timing_profile,
        a6_min_trajectory_duration_s=a6_min_duration,
        **path_config,
        runtime_optimization_profile=getattr(args,'runtime_optimization_profile',None),
        a8_gain_mode=gain_mode,
        ready_for_first_physical_step=False, reason="No complete validated decision yet",
        source_manifest=manifest, completed_physical_targets=0, local_updates=0,
        autonomous_execute=autonomous_execute, a8_experimental_depth_45=experimental_depth_45, a8_experimental_depth_40=experimental_depth_40, a8_precision_pregrasp_5=precision_pregrasp, camera_acquisition=camera_acquisition,
        **perception_config, **prediction_config, **goal_config)
    run_config = dict(vars(args), frozen_source_manifest=manifest,
        runner_source=source_record(Path(__file__)),
        validation_projection=getattr(args, 'validation_projection', 'legacy'),
        projection_adapter_source=(source_record(ROOT / 'src/rgbd_servoing/robot/hybrid/batched_projection.py')
            if getattr(args, 'validation_projection', 'legacy') == 'batched' else None),
        trajectory_timing_profile=timing_profile,
        post_action_wait_s=0. if timing_profile == 'tracking-aware-p5' else .75,
        a6_min_trajectory_duration_s=a6_min_duration, planned_trajectory_durations=[],
        **path_config,
        runtime_profile_configuration=(optimized_c2.runtime_configuration(args)
            if optimized_c2.selected(args) else validate_runtime_profile(args)),
        trajectory_speed_ceiling_rad_s=speed_ceiling, camera_acquisition=camera_acquisition, a8_gain_mode=gain_mode,
        a8_min_measured_depth_pct=depth_pct, a8_min_depth_fraction_pct=fraction_pct,
        a8_experimental_depth_45=experimental_depth_45, a8_experimental_depth_40=experimental_depth_40, a8_precision_pregrasp_5=precision_pregrasp,
        a8_convergence_policy=convergence_policy, a8_max_joint_step_rad=a8_step,
        a8_operational_thresholds=dict(original=dict(centroid_px=10., relative_area=.1, orientation_deg=5.),
            precision=(dict(centroid_px=5., relative_area=.05, orientation_deg=5.) if precision_pregrasp else None),
            active='precision' if precision_pregrasp else 'original'),
        supervised_execution_protocol=((AUTONOMOUS_EXECUTION_PROTOCOL if autonomous_execute else SUPERVISED_EXECUTION_PROTOCOL)
            if depth_profile == 'real-80-supervised' and args.mode == 'execute' else None),
        full_targets_preserved=True, automatic_execution=autonomous_execute, autonomous_execute=autonomous_execute,
        enable_d4_top_surface_completion=perception_config["enable_d4_top_surface_completion"],
        enable_c2_top_surface_completion=perception_config["enable_c2_top_surface_completion"], **prediction_config, **goal_config)
    run_config.update(c2_configuration)
    if perception_config['perception_profile'] == 'C2':
        run_config.pop('a8_operational_thresholds', None)
        from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import depth_policy_for_goal
        selected_c2_depth = depth_policy_for_goal(goal)
        if precision_c2.selected(args):
            selected_c2_depth = precision_c2.depth_policy(goal, profile=args.c2_execution_profile)
        if selected_c2_depth is not None:
            result['c2_experimental_depth_policy'] = selected_c2_depth
            run_config.update(c2_experimental_depth_policy=selected_c2_depth,
                underlying_a8_cli_depth_profile=depth_profile,
                a8_min_measured_depth_pct=100*selected_c2_depth['minimum_measured_depth_fraction'],
                a8_min_depth_fraction_pct=100*selected_c2_depth['minimum_measured_depth_fraction'])
    else:
        run_config.pop('c2_object', None)
    result.update(c2_configuration)
    write_json(output / "run_config.json", run_config)
    io = None
    trajectory_rows = []
    try:
        io = RealIO(stack, output / "observations", live=args.snapshot_dir is None,
                    **({'red_workspace_reference': True} if getattr(args, 'red_workspace_reference', False) else {}),
                    validation_projection=getattr(args, 'validation_projection', 'legacy'),
                    **({'p2_blue_segmentation_v2': True} if getattr(args, 'p2_blue_segmentation_v2', False) else {}),
                    urdf=args.urdf, snapshot=args.snapshot_dir, perception_profile=perception_config["perception_profile"],
                    **({"a6_prediction_mode": prediction_config["a6_prediction_mode"]}
                       if prediction_config["a6_prediction_mode"] != "valid-depth-hull" else {}),
                    **({"goal_path": goal_path} if selected_goal is not None else {}),
                    **({"camera_acquisition": camera_acquisition} if camera_acquisition != "per-observation" else {}))
        if 'c2_execution_authorization' in c2_configuration:
            io.c2_execution_authorization = c2_configuration['c2_execution_authorization']
        validate_speed_ceiling(speed_ceiling, io.kin.velocity)
        observation = io.capture()
        endpoint = None
        if args.endpoint_json:
            if args.controller not in ("A7", "A8"):
                raise ValueError("An endpoint is only meaningful for A7/A8 endpoint refinement")
            endpoint_record = json.loads(args.endpoint_json.read_text())
            if endpoint_record.get("endpoint_selection_policy") not in (
                "actual_A6_terminal_state_only", "actual_terminal_state_only"):
                raise ValueError("Endpoint must be an actual A6 terminal, not a best/predicted state")
            endpoint = np.asarray(endpoint_record["actual_settled_arm_q_rad"], float)
            if endpoint.shape != (6,) or not np.isfinite(endpoint).all() or np.max(abs(endpoint-observation["q"])) > 1e-3:
                raise ValueError("Fresh current state does not match actual endpoint within 1e-3 rad; no replay motion")
        coarse = CoarsePolicy(stack, observation["q"], copy.deepcopy(io.desired), io.goal_quad, io.mount, io.kin)
        local = None
        if endpoint is not None:
            local = (CornerPolicy(stack, stack.corner.extract_quad_from_mask_ibvs(io.goal_mask))
                     if args.controller == "A7" else MomentPolicy(stack, copy.deepcopy(io.desired), io.goal_quad, endpoint))
        if isinstance(local, MomentPolicy):
            if optimized_c2.selected(args):
                optimized_c2.configure_local(local, goal,
                    **({'profile': args.c2_execution_profile} if precision_c2.selected(args) else {}),
                    **({'workspace_reference': True} if getattr(args, 'red_workspace_reference', False) else {}))
            else:
                apply_depth_profile(local, depth_profile, args.mode, **a8_options)
                if getattr(local, 'c2', False):
                    from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import apply_depth_policy
                    apply_depth_policy(local, goal)
                apply_gain_mode(local, gain_mode)
        capture_number = 0
        # Experimental endpoint shadow validates both existing Phase2 gates.
        # The default direct A8 protocol keeps its original entry behavior.
        require_entry = depth_profile != "frozen-90" and isinstance(local, MomentPolicy)
        pending_handoff_reason = None
        while True:
            decision_started = time.monotonic()
            iteration = output / f"decision_{capture_number:03d}"
            iteration.mkdir(exist_ok=False)
            candidate_output = iteration / "candidates"
            candidate_output.mkdir()
            # Keep the accepted D4 identity across the fresh A6 -> A8 capture.
            # This same measured-depth recovery must precede local features too.
            if local is None or isinstance(local, MomentPolicy):
                io.verify_a6_target_continuity(observation)
            if local is None:
                decision = coarse.decide(observation, candidate_output)
                if precision_c2.selected(args) and (decision.get('next_stage') or {}).get('branch') == 'pipeline_success_after_A6':
                    probe = MomentPolicy(stack, copy.deepcopy(io.desired), io.goal_quad, observation['q'])
                    optimized_c2.configure_local(probe, goal, profile=args.c2_execution_profile,
                        **({'workspace_reference': True} if getattr(args, 'red_workspace_reference', False) else {}))
                    def current_a6_guards():
                        stationary_plan = plan(observation['q'], observation['q'], io.kin.velocity,
                                               speed_ceiling=speed_ceiling)
                        return io.target_guards(observation, stationary_plan, 'A6')
                    age = time.monotonic()-observation.get('capture_finished_monotonic', float('-inf'))
                    precision_c2.route_a6(decision, observation, probe,
                        fresh=io.live and 0. <= age <= 30., current_guards=current_a6_guards)
                selected = decision["selected"]
                if selected is not None:
                    decision["same_state_recomputation"] = coarse.verify_selected(observation, decision, candidate_output)
                    q_target = np.asarray(selected["q_candidate_arm_rad"])
                else:
                    q_target = None
            else:
                mapping = lambda camera, limit: io.map_delta(observation, camera, limit)
                if isinstance(local, MomentPolicy):
                    decision = local.decide(observation, mapping, require_entry=require_entry)
                    require_entry = False
                    if convergence_policy == 'operational-pregrasp':
                        age = time.monotonic()-observation.get('capture_finished_monotonic', float('-inf'))
                        op = operational_diagnostics(decision, observation, io.desired,
                            observation_is_fresh=io.live and 0. <= age <= 30.)
                        precision = (precision_diagnostics(decision, observation, io.desired,
                            observation_is_fresh=io.live and 0. <= age <= 30.) if precision_pregrasp else None)
                        if optimized_c2.selected(args):
                            optimized_c2.label_c2_operational_reports(op, precision)
                        current_guards = None
                        if op['passed']:
                            # Reuse the physical path guards at the current position.
                            # This validates geometry/joints without publishing a target.
                            stationary_plan = plan(observation['q'], observation['q'], io.kin.velocity,
                                                   speed_ceiling=speed_ceiling)
                            current_guards = io.target_guards(observation, stationary_plan, decision['stage'])
                        op['checks']['fresh_observation'] = bool(io.live and
                            0. <= time.monotonic()-observation.get('capture_finished_monotonic', float('-inf')) <= 30.)
                        decision['operational_current_hardware_guards'] = current_guards
                        if precision is not None:
                            precision['checks']['fresh_observation'] = op['checks']['fresh_observation']
                        apply_operational_stop(decision, op, current_guards, precision=precision)
                else:
                    decision = local.decide(observation, mapping)
                selected = None
                q_target = (np.asarray(decision["mapping"]["q_target"])
                            if decision.get("mapping") is not None and decision["stop_reason"] is None else None)
            trajectory, guards = None, None
            try:
                if q_target is not None:
                    timing_options = ({'minimum_duration': a6_min_duration}
                                      if decision['stage'] == 'A6' else {})
                    timing = None
                    if timing_profile == 'tracking-aware-p5':
                        timing = tracking_timing(observation['q'], q_target,
                            a6_min_duration if decision['stage'] == 'A6' else .5, path_config)
                        timing_options = dict(minimum_duration=timing['minimum_duration_s'])
                    trajectory = plan(observation["q"], q_target, io.kin.velocity,
                                      speed_ceiling=speed_ceiling, **timing_options)
                    trajectory.update(stage=decision['stage'], trajectory_timing_profile=timing_profile,
                                      tracking_timing=timing)
                    if getattr(args,'runtime_optimization_profile',None) is not None:
                        trajectory['runtime_optimization_profile']=args.runtime_optimization_profile
                    trajectory.update(path_config)
                    guards = io.target_guards(observation, trajectory, decision["stage"])
            finally:
                decision.update(trajectory=trajectory, hardware_guards=guards,
                    trajectory_timing_profile=timing_profile,
                    decision_and_planning_duration_s=time.monotonic()-decision_started,
                    a6_min_trajectory_duration_s=a6_min_duration,
                    trajectory_duration_s=trajectory['duration_s'] if trajectory else None,
                    **path_config,
                    runtime_optimization_profile=getattr(args,'runtime_optimization_profile',None),
                    physical_observation_guards=observation["physical_observation_guards"],
                    observation_path=str(observation["metric_dir"] / "observation.json"),
                    decision_timestamp_unix=time.time(),
                    current_q_rad=np.asarray(observation["q"]),
                    target_q_rad=q_target,
                    delta_q_rad=(q_target-observation["q"] if q_target is not None else None),
                    actuation_interface=("/ur_driver/vel_based_pos_traj_controller/"
                        "follow_joint_trajectory" if q_target is not None else None),
                    transition_reason=(decision.get("next_stage") or {}).get("reason")
                        if isinstance(decision.get("next_stage"), dict) else None,
                    execution_enabled=args.mode == "execute", command_published=False, autonomous_execute=autonomous_execute,
                    a8_experimental_depth_40=experimental_depth_40,
                    **goal_config)
                print(decision_text(capture_number, decision, observation, io.desired,
                    getattr(getattr(stack, "a8", None), "FROZEN", None), args.mode, depth_profile), flush=True)
                if pending_handoff_reason is not None and decision["stage"].startswith("A8"):
                    print(handoff_text(pending_handoff_reason, decision.get("admission")), flush=True)
                    pending_handoff_reason = None
                if trajectory is not None:
                    run_config['planned_trajectory_durations'].append(dict(
                        decision_path=str(iteration / 'decision.json'), stage=decision['stage'],
                        trajectory_duration_s=trajectory['duration_s']))
                    write_json(output / 'run_config.json', run_config)
            write_json(iteration / "decision.json", decision)
            if decision["stage"] == "A6":
                from rgbd_servoing.robot.hybrid.frozen_source import load
                reporting = load("candidate", ["write_csv"])
                reporting.write_csv(iteration / "candidate_scores.csv", decision["candidate_rows"])
            actual_stage = decision["stage"]
            proposed = decision.get("proposed_candidate") or selected
            pred = proposed["predicted"] if proposed else None
            current_summary = dict(stage=actual_stage, stop_reason=decision["stop_reason"],
                selected_candidate=selected["name"] if selected else None,
                q_current=observation["q"], q_target=q_target,
                dq=q_target-observation["q"] if q_target is not None else None,
                max_abs_dq=trajectory["max_abs_dq"] if trajectory else None,
                norm_dq=trajectory["norm_dq"] if trajectory else None,
                predicted_depth_m=pred["minimum_depth_m"] if pred else None,
                image_margin_px=pred["visibility_margin_px"] if pred else observation["coarse_state"]["visibility_margin_px"],
                strict_success=bool(decision.get("strict_success", {}).get("strict_instantaneous_completion", False)),
                handoff=decision.get("next_stage"),
                next_action="full_position_target" if q_target is not None else decision.get("next_stage"),
                trajectory_duration_s=trajectory["duration_s"] if trajectory else None,
                home_max_abs_error_rad=observation["home_max_abs_error_rad"],
                decision_file=str(iteration / "decision.json"))
            result.update(current_summary)
            if precision_c2.selected(args) and local is None:
                passed = bool(decision.get('precision_operational_converged', False))
                result.update(experiment_success=passed, formal_success=passed,
                    precision_operational_converged=passed, active_operational_criterion='precision',
                    precision_operational_diagnostics=decision.get('precision_pregrasp'))
            # Final evaluator _record_local_result:168-179 accepts native OR
            # terminal instantaneous pass, only after actual entry admission.
            if local is not None:
                result.update(local_native_convergence=bool(decision["native_converged"]),
                              local_terminal_instantaneous_pass=bool(decision.get("terminal_pass", False)))
                if isinstance(local, MomentPolicy) and convergence_policy == 'operational-pregrasp':
                    result['operational_pregrasp_converged'] = bool(decision.get('operational_pregrasp_converged'))
                    result['original_operational_converged'] = bool(decision.get('original_operational_converged'))
                    result['original_operational_diagnostics'] = decision.get('operational_pregrasp')
                    result['active_operational_criterion'] = decision.get('active_operational_criterion')
                    if precision_pregrasp:
                        result['precision_operational_converged'] = bool(decision.get('precision_operational_converged'))
                        result['precision_operational_diagnostics'] = decision.get('precision_pregrasp')
                    result['experiment_success'] = (bool(result['precision_operational_converged']) if precision_pregrasp else
                        bool(result['operational_pregrasp_converged'] or decision['native_converged'] or decision.get('terminal_pass', False)))
                if args.controller == "phase2":
                    result["formal_success"] = bool(local.entry_admitted and
                        (decision["native_converged"] or decision.get("terminal_pass", False)))
                    if precision_c2.selected(args):
                        result['formal_success'] = bool(decision.get('precision_operational_converged', False))
            row = {"observation": capture_number, "stage": actual_stage,
                   "coarse_actions": coarse.actions, "local_updates": local.updates if local else 0,
                   "physical_targets": result["completed_physical_targets"],
                   "decision_file": str(iteration / "decision.json")}
            trajectory_rows.append(row)
            if args.mode == "shadow":
                result["stop_reason"] = "shadow_complete_no_command"
                result["ready_for_first_physical_step"] = False
                reasons = []
                if q_target is None:
                    reasons.append("Frozen policy produced no command at this observation")
                if guards is not None and not guards["passed"]:
                    reasons.append("Hardware interlocks failed: "+", ".join(guards["failed"]))
                if args.require_home and observation["home_max_abs_error_rad"] > 1e-3:
                    reasons.append("Actual robot is not at stored HOME")
                if io.live:
                    try:
                        io.verify_execution_contract()
                        result["trajectory_interface_contract"] = "verified already running"
                    except Exception as exc:
                        reasons.append(f"Trajectory interface not ready: {exc}")
                else:
                    reasons.append("Saved observation, not a current live authorization")
                # A shadow result is a reviewable plan, never automatic motion
                # approval. Retain required operator path assessment explicitly.
                reasons.append("Explicit autonomous execute authorization required; shadow sends no commands"
                    if optimized_c2.selected(args) else "Operator review and explicit terminal authorization still required")
                result["reason"] = "; ".join(reasons)
                break
            if args.require_home and capture_number == 0 and observation["home_max_abs_error_rad"] > 1e-3:
                raise RuntimeError("First execute observation is not at HOME; no automatic home move")
            if not observation["physical_observation_guards"]["passed"]:
                raise RuntimeError("Actual observation fails physical interlocks; no motion or success transition")
            if q_target is not None:
                if args.max_physical_targets > 0 and result["completed_physical_targets"] >= args.max_physical_targets:
                    result.update(stop_reason="hardware_test_target_budget", reason="Separate hardware test cap; not frozen success/handoff")
                    print(execution_text(capture_number, decision, not_executed="NOT EXECUTED: hardware_test_target_budget"), flush=True)
                    break
                if local is None:
                    # Reuse the exact original observation for recomputation;
                    # execution then verifies its named state again after review.
                    coarse.verify_selected(observation, decision, candidate_output)
                try:
                    after = execute(trajectory, io, iteration, guards, autonomous_execute=autonomous_execute)
                except BaseException as exc:
                    print(execution_text(capture_number, decision, error=exc), flush=True)
                    raise
                print(execution_text(capture_number, decision, after=after), flush=True)
                result["command_published"] = True
                result["completed_physical_targets"] += 1
                decision.update(command_published=True, actual_final_joint_state=after)
                if local is None:
                    coarse.completed()
                else:
                    local.completed()
                    result["local_updates"] = local.updates
                write_json(iteration / "decision.json", decision)
                observation = io.capture()
                if local is None:
                    expected_camera = selected["target_world_T_camera_optical"]
                    position_error = np.linalg.norm(observation["base_T_camera"][:3, 3]-expected_camera[:3, 3])
                    rotation_error = stack.initializer.rotation_error_deg(observation["base_T_camera"][:3, :3], expected_camera[:3, :3])
                    observation["coarse_state"]["safety_gates"]["actual_pose_ok"] = bool(
                        position_error <= stack.initializer.MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M
                        and rotation_error <= stack.initializer.MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG)
                    write_json(iteration / "post_motion_validation.json", dict(
                        actual_joint_state=after, actual_observation=str(observation["metric_dir"] / "observation.json"),
                        camera_target_position_residual_m=position_error,
                        camera_target_rotation_residual_deg=rotation_error,
                        actual_pose_ok=observation["coarse_state"]["safety_gates"]["actual_pose_ok"]))
                capture_number += 1
                if isinstance(local, CornerPolicy) and local.observations >= stack.a7.EXPECTED_CONFIG["max_iters"]:
                    result.update(stop_reason="max_iters_reached", reason="Frozen A7 60-observation horizon reached after final commanded update")
                    finish_corner(local, observation, io, output, result, args.max_physical_targets,
                                  autonomous_execute=autonomous_execute, trajectory_speed_ceiling=speed_ceiling)
                    break
                continue
            if local is not None or args.controller == "A6":
                result["reason"] = ("Precision pre-grasp convergence at accepted actual observed state"
                    if decision.get("precision_operational_converged") else "Operational pre-grasp convergence at accepted actual observed state"
                    if decision.get("operational_pregrasp_converged") else "Frozen stage terminated at actual observed state")
                if isinstance(local, CornerPolicy):
                    finish_corner(local, observation, io, output, result, args.max_physical_targets,
                                  autonomous_execute=autonomous_execute, trajectory_speed_ceiling=speed_ceiling)
                if isinstance(local, MomentPolicy):
                    write_json(output / "A8_best_online_diagnostics.json", dict(
                        best_state=({k: v for k, v in local.best_state.items() if k != "mask"}
                                    if local.best_state else None), terminal_decision=str(iteration / "decision.json"),
                        simulation_cleanup="best restoration then original sample restoration",
                        physical_cleanup="stop in terminal state; cleanup moves require separate review"))
                break
            # Phase-1 endpoint tests always try the chosen local stage. Phase-2
            # uses its own router, strict bypass, and fresh entry admission.
            route = decision["next_stage"]
            if args.controller == "phase2":
                if route["branch"] == "pipeline_success_after_A6":
                    if precision_c2.selected(args):
                        result.update(stop_reason='precision_pregrasp_converged',
                            reason='Precision actual C2 A6 success; IBVS bypassed')
                    else:
                        result.update(formal_success=True, reason="Strict actual A6 success; IBVS bypassed")
                    break
                if route["branch"] == "restore_S0_then_single_A3_recovery":
                    result.update(stop_reason="hardware_A3_recovery_requires_validated_search_adapter",
                        reason="Frozen A3 branch preserved in decision; physical exhaustive initializer search is not silently replaced with A6 or one-shot IK")
                    break
                if route["branch"] == "pipeline_failure":
                    result["reason"] = route["reason"]
                    break
            endpoint = observation["q"].copy()
            write_json(output / "A6_actual_terminal_endpoint.json", dict(
                actual_settled_arm_q_rad=endpoint, endpoint_selection_policy="actual_A6_terminal_state_only",
                source_decision=str(iteration / "decision.json")))
            if args.controller != "A7":
                pending_handoff_reason = route.get("reason") or decision.get("stop_reason")
                print(handoff_text(pending_handoff_reason, pending=True), flush=True)
            # Fresh actual RGB-D at endpoint; no best state, replay or reset.
            observation = io.capture()
            if np.max(abs(observation["q"]-endpoint)) > 1e-3:
                raise RuntimeError("Endpoint continuity failed before local refinement")
            local = (CornerPolicy(stack, stack.corner.extract_quad_from_mask_ibvs(io.goal_mask))
                     if args.controller == "A7" else MomentPolicy(stack, copy.deepcopy(io.desired), io.goal_quad, endpoint))
            if isinstance(local, MomentPolicy):
                if optimized_c2.selected(args):
                    optimized_c2.configure_local(local, goal,
                        **({'profile': args.c2_execution_profile} if precision_c2.selected(args) else {}),
                        **({'workspace_reference': True} if getattr(args, 'red_workspace_reference', False) else {}))
                else:
                    apply_depth_profile(local, depth_profile, args.mode, **a8_options)
                    if getattr(local, 'c2', False):
                        from rgbd_servoing.robot.hybrid.c2_d4_legacy_assumption import apply_depth_policy
                        apply_depth_policy(local, goal)
                    apply_gain_mode(local, gain_mode)
            require_entry = args.controller == "phase2"
            capture_number += 1
    except BaseException as exc:
        result.update(stop_reason="hardware_or_observation_interruption", ready_for_first_physical_step=False,
            formal_success=False,
            reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        write_json(output / "failure.json", result)
        raise
    finally:
        if io is not None and hasattr(io, 'close'):
            try:
                io.close()
            except Exception as exc:
                result['camera_cleanup_error'] = f'{type(exc).__name__}: {exc}'
        # An interrupted authorized action may have sent a goal before execute
        # raised; its durable actuator record is authoritative for this field.
        for execution_file in output.rglob("trajectory_execution.json"):
            if json.loads(execution_file.read_text()).get("command_published"):
                result["command_published"] = True
        try:
            result['runtime_measurements'] = runtime_measurements(output, run_started, time.monotonic())
        except Exception as exc:
            # Optional timing aggregation must not replace a controller/stop error.
            result['runtime_measurement_error'] = f'{type(exc).__name__}: {exc}'
        write_json(output / "summary.json", result)
        if trajectory_rows:
            with (output / "trajectory_index.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(trajectory_rows[0]))
                writer.writeheader(); writer.writerows(trajectory_rows)
        (output / "summary.txt").write_text(summary_text(result))
        print(summary_text(result), end="")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("shadow", "execute"), default="shadow")
    parser.add_argument("--controller", choices=("A6", "A7", "A8", "phase2"), default="phase2",
        help="A7/A8 are alternative endpoint protocols; phase2 uses strict bypass and conditional A8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument('--validation-projection', choices=('legacy', 'batched'), default='legacy',
        help='Explicit measured-point guard projector selection; legacy is the default. Does not authorize motion')
    parser.add_argument('--p2-blue-segmentation-v2', action='store_true',
        help='Explicit P2-only blue segmentation version; default preserves the existing pipeline and controller settings')
    parser.add_argument('--runtime-optimization-profile',choices=PROFILE_NAMES,
        help='Named experiment with explicit matching flags; approved-expanded-036 admits the lab-approved 0.036-rad/0.25-rad/s HOME protocol; large-step-speed-shadow remains offline-only')
    parser.add_argument("--perception-profile", choices=("D4", "C2"), required=True,
        help="Explicit frozen production completion profile for the physical object family; required in shadow and execute")
    parser.add_argument('--c2-object', choices=('red', 'green'),
        help='Explicit rectangular geometry for C2 shadow integration; requires an explicit C2 goal')
    parser.add_argument('--red-workspace-reference', action='store_true',
        help='Explicit red-only measured-workbench + 40 mm analytical geometry/admission; raw object depth remains unchanged')
    parser.add_argument('--c2-execution-profile', choices=('c2-d4-legacy-depth40-v2', optimized_c2.NAME, precision_c2.NAME, precision_c2.NAME30, precision_c2.NAME25, precision_c2.NAME20),
        help='Accepted-goal C2 execution: bounded v2, optimized v3, or precision-first depth35 v4 / depth30 v5 / depth25 v6 / depth20 v7')
    parser.add_argument("--a6-prediction-mode", choices=PREDICTION_MODES+('completed-c2-mask',), default="valid-depth-hull",
        help="Opt-in geometry-matched completed-mask/recorded-plane A6 prediction; measured-depth guards stay unchanged")
    parser.add_argument("--a8-depth-profile", choices=DEPTH_PROFILES, default="frozen-90",
        help="Default frozen 90%%; real-80-shadow-only cannot execute; real-80-supervised permits the reviewed home-start D4 Phase2 run, including explicit --autonomous-execute")
    parser.add_argument("--goal-json", type=Path,
        help="Explicit real desired goal artifact; default retains the original Oct-1 goal. No runtime goal shift is applied")
    parser.add_argument("--camera-acquisition", choices=("per-observation", "persistent"), default="per-observation",
        help="Opt-in single Kinect session with exposure-timestamp freshness; per-observation restores original start/warmup/stop behavior")
    parser.add_argument("--snapshot-dir", type=Path, help="Explicit saved actual observation; never executable")
    parser.add_argument("--urdf", type=Path, help="Required for saved-observation shadow")
    parser.add_argument("--endpoint-json", type=Path, help="Actual A6 terminal for direct A7/A8 fresh endpoint refinement")
    parser.add_argument("--require-home", action="store_true")
    parser.add_argument("--autonomous-execute", action="store_true",
        help="Explicit authorization for continuous guarded execution without per-target keyboard prompts; requires --mode execute")
    parser.add_argument("--max-physical-targets", type=int, default=1,
        help="Separate hardware test cap: 0 is unlimited, positive values are bounded (default: 1); never changes frozen stage horizons")
    parser.add_argument('--trajectory-speed-ceiling', type=float, default=.018,
        help='Positive finite quintic speed ceiling [rad/s], no greater than any joint velocity limit (default: 0.018)')
    parser.add_argument('--a6-min-trajectory-duration-s', type=float, default=.5,
        help='Finite A6-only minimum quintic duration >=0.5 seconds (default: 0.5); A8 timing is unchanged')
    parser.add_argument('--trajectory-timing-profile', choices=TIMING_PROFILES, default='quintic-default',
        help='Opt-in tracking-aware-p5 scales A6/A8 duration by displacement and existing joint tolerances, then starts fresh settling verification immediately; requires approved-expanded-036 and live P=5/I=0/D=0.1/velocity_ff=0. Defaults unchanged')
    parser.add_argument('--trajectory-path-tolerance-profile', choices=PATH_TOLERANCE_PROFILES,
        default='standard-015',
        help='Default standard-015 keeps every joint at 0.015 rad; experimental-elbow-020 requires approved-expanded-036 and changes only elbow to 0.020 rad')
    depth_experiment = parser.add_mutually_exclusive_group()
    depth_experiment.add_argument('--a8-experimental-depth-40', action='store_true',
        help='Explicit real-80-supervised experiment; requires BOTH coverage arguments exactly 40; all independent guards and HOME-only execution remain unchanged')
    depth_experiment.add_argument('--a8-experimental-depth-45', action='store_true',
        help='Explicit real-80-supervised experiment; requires BOTH coverage arguments exactly 45. Standard range/defaults and HOME-only execution remain unchanged')
    parser.add_argument('--a8-min-measured-depth-pct', type=float,
        help='Real A8 measured-depth requirement, 50--100 percent (default: 80 for real profiles; frozen-90 stays 90)')
    parser.add_argument('--a8-min-depth-fraction-pct', type=float,
        help='Independent real A8 state/Phase2 coverage requirement, 50--100 percent; defaults to the measured-depth requirement')
    parser.add_argument('--a8-precision-pregrasp-5', action='store_true',
        help='Active 5 px / 5%% / 5 deg stop for the reviewed D4 goal or optimized C2 profile; original criteria remain diagnostic')
    parser.add_argument('--a8-convergence-policy', choices=CONVERGENCE_POLICIES, default='frozen-strict',
        help='Opt-in real D4 operational-pregrasp stop: centroid <=10 px, area error <=10%%, orientation <=5 deg; strict diagnostics retained')
    parser.add_argument('--a8-max-joint-step-rad', type=float, default=.008,
        help='Real A8 step cap in (0, 0.015] rad, or exactly 0.036 only with approved-expanded-036 (default: 0.008)')
    parser.add_argument('--a8-gain-mode', choices=GAIN_MODES, default='frozen',
        help='Adaptive gain 0.06--0.18 for unsaturated D4 or optimized C2 commands; selected cap, damping and guards remain active')
    args = parser.parse_args()
    if args.p2_blue_segmentation_v2 and args.perception_profile != 'D4':
        parser.error('P2 blue segmentation v2 requires --perception-profile D4')
    if args.max_physical_targets < 0:
        parser.error("--max-physical-targets must be nonnegative (0 is unlimited)")
    if args.autonomous_execute and args.mode != "execute":
        parser.error("--autonomous-execute requires --mode execute")
    if args.a6_prediction_mode == "completed-d4-mask" and args.perception_profile != "D4":
        parser.error("--a6-prediction-mode completed-d4-mask requires --perception-profile D4")
    try:
        validate_speed_ceiling(args.trajectory_speed_ceiling)
        validate_supervised_run(args)
        if not optimized_c2.selected(args):
            validate_gain_mode(args.a8_gain_mode,args.a8_depth_profile,args.perception_profile,args.controller)
    except ValueError as exc:
        parser.error(str(exc))
    run(args)


if __name__ == "__main__":
    main()
