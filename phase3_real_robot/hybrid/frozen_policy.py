"""Frozen A6/A7/A8 policy with explicit observation and kinematics inputs.

September authority: A6 corrected D4 adapter; A7 actual-endpoint corner;
A8 actual-endpoint D4 moment; Phase-2 conditional deployment router.
No ROS publisher, action client, position setter or simulator import exists here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ibvs.dataset_A_v2.scripts.utils.moment_visual_features import (
    compute_moment_visual_features, wrap_orientation_error_deg,
)
from ibvs.dataset_A_v2.scripts.utils.analytical_moment_interaction_matrix import build_analytical_moment_interaction_matrix
from ibvs.dataset_A_v2.scripts.utils.moment_ibvs_controller import compute_moment_ibvs_command, moment_feature_error
from ibvs.dataset_A_v2.scripts.utils import d4_edge_moment_ibvs as d4
from ibvs.dataset_B_fixed_cuboid.scripts.validate_moment_ibvs_on_dataset_B_observations import (
    fit_inverse_depth_plane, ORIENTATION_ANISOTROPY_THRESHOLD, cosine_similarity, active_feature_vectors,
)
from phase3_real_robot.hybrid.frozen_source import ROOT, SOURCES, load, bind


def make_stack(intrinsics, dimensions, perception_profile="D4"):
    """Reuse exact candidate/projection/ranking/controller bodies, injecting I/O.

    The legacy saved-USD conversion is retained only inside the reused optical
    projection roundtrip. Real inputs/targets are standard base_T_optical.
    Camera intrinsics and object dimensions are observation/task inputs.
    """
    if perception_profile not in ('D4', 'C2'):
        raise ValueError('Unknown controller geometry family')
    initializer = load("initializer", [
        "invert_transform", "make_transform", "orthonormalize_rotation",
        "matrix_to_quat_wxyz", "quat_wxyz_to_matrix", "rotation_error_deg",
        "selected_camera_point_from_world", "selected_camera_delta_to_world",
        "backproject_masked_points", "build_corner_L", "order_points_clockwise",
        "handoff_ok", "transform_position_residual_m", "transform_rotation_residual_deg",
    ], overrides={"FX": intrinsics["fx"], "FY": intrinsics["fy"],
                  "CX0": intrinsics["cx"], "CY0": intrinsics["cy"]})
    corner = load("corner", ["extract_quad_from_mask_ibvs", "align_goal_quad_to_current_ibvs",
        "sample_depth_at_uv_ibvs", "build_corner_L_and_error_ibvs", "damped_pinv_ibvs"],
        overrides={"CAMERA_FX": intrinsics["fx"], "CAMERA_FY": intrinsics["fy"],
                   "CAMERA_CX": intrinsics["cx"], "CAMERA_CY": intrinsics["cy"],
                   "ANALYTICAL_CORNER_OBJECT_DIMENSIONS_M": tuple(dimensions)})
    shadow = load("shadow", ["bbox_margin"])
    bind(shadow, "cosine_similarity", cosine_similarity)
    geometry = load("geometry", ["predicted_mask_and_metrics", "rotation_about_z_deg",
        "pose_comparison_in_h0_camera", "world_camera_optical_to_saved_camera_prim_pose",
        "world_camera_optical_to_raw_camera_api_pose", "world_frame_to_raw_usd_api_pose",
        "depth_statistics", "reconstruct_h0_top_points_world"],
        injected={"initializer": initializer, "compute_moment_visual_features": compute_moment_visual_features,
                  "wrap_orientation_error_deg": wrap_orientation_error_deg},
        overrides={"INTRINSICS": dict(intrinsics), "IMAGE_WIDTH": intrinsics["width"],
                   "IMAGE_HEIGHT": intrinsics["height"]})
    core = load("candidate", ["evaluate_candidate", "reference_candidate",
        "predict_task_metrics", "candidate_csv_row", "pareto_analysis", "enrich_measured_state"],
        injected={"initializer": initializer, "h1diag": geometry})
    a6 = load("a6", ["_apply_d4_orientation_metric"])
    original = core.predict_task_metrics
    def prediction_with_d4(**kwargs):
        return a6._apply_d4_orientation_metric(original(**kwargs))
    if perception_profile == 'D4':
        bind(core, "predict_task_metrics", prediction_with_d4)
    cycle = load("cycle", ["make_history_record", "metric_snapshot", "detect_sustained_cycle",
        "detect_residual_stagnation", "cycle_pattern_continues", "normalize_action_label",
        "geometry_converged", "evaluate_controller_handoff_support"])
    supervisor = load("supervisor", ["strict_raw_completion_diagnostic",
        "evaluate_supervisory_transition", "enrich_raw_miss_diagnostic"])
    engine = load("engine", ["build_candidate_set", "select_raw_miss_temporary_view",
        "select_after_cycle_family_exclusion", "select_one_shot_hold_excursion",
        "canonical_candidate_action_family", "evaluate_handoff_support_for_supervisor"],
        injected={"core": core, "h1diag": geometry, "initializer": initializer, "v12sup": cycle})
    routing = load("routing", ["route_after_a6", "local_entry_diagnostics", "strict_a6_success"])
    one = load("one_step", ["individual_error_diagnostics", "plane_normal_from_inverse_depth"], injected={"shadow": shadow})
    five = load("five_step", ["classify_stop"], injected={"shadow": shadow, "one_step": one})
    diag = load("diagnostic30", [], injected={"shadow": shadow, "one_step": one, "five_step": five})
    moment = load("moment", ["convergence_diagnostics", "feature_signs_outside_convergence",
        "classify_stagnation"], injected={"shadow": shadow, "one_step": one,
        "five_step": five, "diagnostic30": diag})
    scale = load("joint_scale", ["scale_joint_step", "center_error_px"])
    a7 = load("a7", [], overrides={"REPO": ROOT})
    a8 = load("a8", ["_install_d4_runtime_adapter"], injected={"d4": d4})
    if perception_profile == 'C2':
        a8 = SimpleNamespace(FROZEN=json.loads(SOURCES['deployment'].read_text())['local_controllers']['C2'])
    return SimpleNamespace(initializer=initializer, corner=corner, shadow=shadow,
        geometry=geometry, core=core, a6=a6, cycle=cycle, supervisor=supervisor,
        engine=engine, routing=routing, one=one, five=five, moment=moment,
        scale=scale, a7=a7, a8=a8, perception_profile=perception_profile)


class CoarsePolicy:
    """Exact v13 orchestration from engine.run_live:4058-4550,5520-6016.

    All generation/gating/ranking/raw-miss/cycle/hold computations call the
    original frozen functions. Experimental overrides disabled by v13 stay off.
    Policy state advances only after verified completion of the full target.
    """
    def __init__(self, stack, initial_q, desired_moments, goal_quad, mount, ik):
        self.s = stack
        self.initial_q = np.asarray(initial_q, float).copy()
        self.desired = desired_moments
        self.goal_quad = goal_quad
        self.mount = mount
        self.ik = ik
        self.history = []
        self.residual_memory = None
        self.hold_consumed = False
        self.actions = 0
        self.pending = None
        self.policy = json.loads(SOURCES["deployment"].read_text())

    def decide(self, observation, output):
        s, e = self.s, self.s.engine
        measured = observation["coarse_state"]
        self.ik.set_seed(observation["q"])
        label = f"S{self.actions}"
        measured["label"] = label
        candidates, normal, selection, rows = e.build_candidate_set(
            state_label=label, measured=measured, camera_optical=observation["base_T_camera"],
            audit={"selected_camera_interpretation": "raw_R_is_frame_to_world",
                   "selected_ee_interpretation": "raw_R_is_frame_to_world"},
            mount=self.mount, top_points_world=observation["top_points_base"],
            desired_moments=self.desired, goal_quad=self.goal_quad, learned=s.corner,
            world_T_base=np.eye(4), ik_solver=self.ik, q_dataset_initial=self.initial_q,
            q_state=observation["q"], output_dir=Path(output),
            previous_residual_status=self.residual_memory)
        reference = e.renamed_reference(measured, label)
        completion = s.supervisor.strict_raw_completion_diagnostic(
            selection["residual_status"], supervisor_module=s.cycle)
        raw, raw_selection, activation, raw_pareto, raw_previous = e.select_raw_miss_temporary_view(
            candidates=candidates, reference=reference, normal_selection=selection, completion=completion)
        activation = s.supervisor.enrich_raw_miss_diagnostic(activation)
        selected = raw if activation["activated"] else normal
        control_selection = raw_selection if activation["activated"] else selection
        previous = raw_previous if activation["activated"] else self.residual_memory
        snapshot = s.cycle.metric_snapshot(measured)
        # A new physical state cannot inherit an actual validated v11 rollout.
        # Exact source evaluation with no fabricated sample/state support.
        support = e.evaluate_handoff_support_for_supervisor(
            sample_id=("real_c2" if getattr(s, 'perception_profile', 'D4') == 'C2' else "real_square80"), evidence_state_label=label, state=measured,
            action_history=self.history, empirical_rows=[],
            empirical_regions={"corner": None, "moment": None}, allow_frozen_exact_evidence=False)
        supervisor = s.supervisor.evaluate_supervisory_transition(
            sample_id=("real_c2" if getattr(s, 'perception_profile', 'D4') == 'C2' else "real_square80"), action_history=self.history, current_state=snapshot,
            residual_status_rows=selection["residual_status"],
            primary_residual=selection.get("primary_active_residual"),
            normal_selected_action=selected["name"] if selected else None,
            handoff_support=support, completion=completion, supervisor_module=s.cycle)
        terminal = not completion["strict_instantaneous_completion"] and selected is None
        escaped, escape, escape_rows = e.select_after_cycle_family_exclusion(
            candidates=candidates, reference=reference, previous_residual_status=previous,
            supervisor=supervisor, normal_selected=selected)
        recovery = False
        if escape.get("cycle_family_exclusion_recovery_attempted"):
            selected = escaped
            recovery = escaped is not None
            supervisor["recovery_activated"] = True
            supervisor["recovery_type"] = "exact_cycle_family_exclusion_recovery"
            supervisor["decision"] = ("EXACT_CYCLE_FAMILY_EXCLUSION_SELECTED" if recovery
                                      else "EXACT_CYCLE_FAMILY_EXCLUSION_NO_SAFE_CANDIDATE")
        if supervisor["decision"] == "HANDOFF_RECOMMENDED":
            selected = None
        selection["selected_candidate_name"] = selected["name"] if selected else None
        held, hold, hold_rows = e.select_one_shot_hold_excursion(
            candidates=candidates, reference=reference, normal_selection=selection,
            supervisor=supervisor, normal_terminal=terminal,
            one_shot_consumed=self.hold_consumed, existing_selected=selected)
        is_hold = held is not None
        if is_hold:
            selected = held
        stop = None
        if completion["strict_instantaneous_completion"]:
            stop = "strict_instantaneous_geometry_converged"
        elif supervisor["decision"] == "HANDOFF_RECOMMENDED":
            stop = "controller_handoff_recommended_by_supervisor"
        elif supervisor["recovery_activated"] and selected is None:
            stop = "no_safe_v12_recovery_candidate"
        elif selected is None:
            stop = "no_safe_bounded_candidate_satisfied_coarse_progress_rule"
        elif self.actions >= self.policy["a6"]["maximum_coarse_steps"]:
            stop = "max_coarse_steps_reached"
        if stop:
            selected_for_command = None
        else:
            selected_for_command = selected
        route = s.routing.route_after_a6({
            "strict_success": completion["strict_instantaneous_completion"],
            "coarse_actions_executed": self.actions, "stop_reason": stop}, self.policy) if stop else None
        self.pending = dict(snapshot=snapshot, selection=selection, control_selection=control_selection,
                            control_previous=previous,
                            raw=activation["activated"], recovery=recovery, hold=is_hold,
                            selected=selected_for_command)
        return dict(stage="A6", observation=self.actions, candidates=candidates,
            candidate_rows=rows, selection=selection, raw_miss=activation, raw_pareto=raw_pareto,
            supervisor=supervisor, cycle_escape=escape, cycle_escape_rows=escape_rows,
            hold_excursion=hold, hold_pareto=hold_rows, strict_success=completion,
            selected=selected_for_command, proposed_candidate=selected,
            stop_reason=stop, next_stage=route, coarse_actions=self.actions,
            frozen_limits={"max_abs_dq": self.s.geometry.EXTRA_MAX_DELTA_Q_MAX_ABS_RAD,
                           "norm_dq": self.s.geometry.EXTRA_MAX_DELTA_Q_NORM_RAD,
                           "cumulative_norm": self.s.geometry.INITIALIZER_MAX_DELTA_Q_NORM_RAD,
                           "max_actions": self.policy["a6"]["maximum_coarse_steps"]})

    def completed(self):
        if not self.pending or self.pending["selected"] is None:
            raise RuntimeError("No pending full A6 target")
        p = self.pending
        selected = p["selected"]
        history = self.s.cycle.make_history_record(state_index=self.actions,
            selected_action_label=selected["name"],
            candidate_family=self.s.engine.canonical_candidate_action_family(selected),
            primary_residual=(p["control_selection"] if p["raw"] else p["selection"]).get("primary_active_residual"),
            metrics=p["snapshot"], residual_status=p["selection"]["residual_status"])
        if p["recovery"]:
            self.history = []
        else:
            self.history.append(history)
        self.residual_memory = p["selection"]["residual_status"]
        self.hold_consumed |= p["hold"]
        self.actions += 1
        self.pending = None

    def verify_selected(self, observation, decision, output):
        """Same-state semantic recomputation, source engine.run_live:5620-5816."""
        selected = decision["selected"]
        if selected is None:
            return None
        s, e = self.s, self.s.engine
        self.ik.set_seed(observation["q"])
        recomputed = s.core.evaluate_candidate(name=selected["name"]+"_recomputed",
            family=selected["family"], rotation_deg=float(selected["requested_optical_z_rotation_deg"]),
            local_translation_m=tuple(selected["requested_local_camera_translation_m"]),
            h0=observation["coarse_state"], h0_camera_optical=observation["base_T_camera"],
            mount=self.mount, camera_interpretation="raw_R_is_frame_to_world",
            ee_interpretation="raw_R_is_frame_to_world", top_points_world=observation["top_points_base"],
            desired_angle_deg=float(self.desired["principal_angle_deg"]), desired_moments=self.desired,
            goal_quad=self.goal_quad, learned=s.corner, world_T_base=np.eye(4), ik_solver=self.ik,
            q_current=self.initial_q, q_h0=observation["q"], output_dir=Path(output))
        recomputed.update(e.coarse_motion_gate_result(recomputed))
        if not recomputed["coarse_motion_valid"] or not np.allclose(
            recomputed["q_candidate_arm_rad"], selected["q_candidate_arm_rad"], atol=1e-8):
            raise RuntimeError("Selected frozen full target failed same-state recomputation")
        reference = e.renamed_reference(observation["coarse_state"], f"S{self.actions}")
        if self.pending["recovery"]:
            excluded = decision["cycle_escape"]["excluded_family"]
            if e.canonical_candidate_action_family(recomputed) == excluded:
                raise RuntimeError("Cycle recovery recomputed into excluded family")
            admitted, _, _ = e.select_coarse_progress_candidate([recomputed], reference,
                self.pending["control_previous"])
            if admitted is None:
                raise RuntimeError("Recomputed cycle recovery fails frozen semantic selection")
        if self.pending["hold"]:
            _, normal, _ = e.select_coarse_progress_candidate([recomputed], reference,
                self.pending["selection"]["residual_status"])
            admitted, _, _ = e.select_one_shot_hold_excursion(candidates=[recomputed], reference=reference,
                normal_selection=normal, supervisor=decision["supervisor"], normal_terminal=True,
                one_shot_consumed=self.hold_consumed, existing_selected=None)
            if admitted is None:
                raise RuntimeError("Recomputed hold excursion fails frozen semantic selection")
        if self.pending["raw"]:
            _, normal, _ = e.select_coarse_progress_candidate([recomputed], reference,
                self.pending["selection"]["residual_status"])
            completion = s.supervisor.strict_raw_completion_diagnostic(normal["residual_status"], supervisor_module=s.cycle)
            admitted, _, _, _, _ = e.select_raw_miss_temporary_view(candidates=[recomputed], reference=reference,
                normal_selection=normal, completion=completion)
            if admitted is None:
                raise RuntimeError("Recomputed raw-miss target fails frozen semantic selection")
        return recomputed


class MomentPolicy:
    """A8 loop state and stop order from frozen moment.run_live_convergence.

    Guards/classifiers are exact frozen functions. The small bookkeeping below
    follows source lines 650-798 and 800-919; all numeric thresholds are read
    from that source or the authoritative A8 wrapper, never real commissioning.
    """
    def __init__(self, stack, desired, goal_quad, endpoint_q):
        self.s = stack
        self.c2 = getattr(stack, 'perception_profile', 'D4') == 'C2'
        self.desired = desired
        self.endpoint = np.asarray(endpoint_q).copy()
        self.states, self.rows = [], []
        self.streak = 0
        self.consecutive = 0
        self.previous_signs = None
        self.crossings = np.zeros(4, int)
        self.previous_command = None
        self.updates = 0
        self.pending = False
        self.entry_admitted = None
        self.best_state = None
        one = SimpleNamespace(cv2=cv2, compute_observation_state=lambda **k: None,
            compute_moment_visual_features=compute_moment_visual_features,
            fit_inverse_depth_plane=fit_inverse_depth_plane,
            build_analytical_moment_interaction_matrix=build_analytical_moment_interaction_matrix,
            plane_normal_from_inverse_depth=stack.one.plane_normal_from_inverse_depth,
            ORIENTATION_ANISOTROPY_THRESHOLD=ORIENTATION_ANISOTROPY_THRESHOLD,
            shadow=stack.shadow)
        convergence = SimpleNamespace(one_step=one, compute_moment_ibvs_command=compute_moment_ibvs_command,
            convergence_diagnostics=stack.moment.convergence_diagnostics)
        if self.c2:
            convergence.one_step = load('one_step', ['compute_observation_state'], injected=dict(
                compute_moment_visual_features=compute_moment_visual_features,
                fit_inverse_depth_plane=fit_inverse_depth_plane,
                build_analytical_moment_interaction_matrix=build_analytical_moment_interaction_matrix,
                active_feature_vectors=active_feature_vectors, moment_feature_error=moment_feature_error,
                ORIENTATION_ANISOTROPY_THRESHOLD=ORIENTATION_ANISOTROPY_THRESHOLD, shadow=stack.shadow))
            self.adapter = convergence
            return
        geometry = SimpleNamespace(learned=stack.corner,
            build_geometry_adaptive_goal_reference=lambda *a, **k: None,
            replay=SimpleNamespace(settle_to_joint_pose=lambda *a, **k: None))
        _, holder = stack.a8._install_d4_runtime_adapter(
            convergence, geometry, self.endpoint, continuous_handoff=True)
        holder["goal_quad"] = np.asarray(goal_quad)
        self.adapter = convergence

    def observe_state(self, observation):
        state = self.adapter.one_step.compute_observation_state(
            label=observation["label"], features={"mask_path": observation["mask_path"]},
            output_dir=observation["metric_dir"], desired_moments=self.desired,
            intrinsics=observation["intrinsics"])
        state["actual_q"] = np.asarray(observation["q"])
        state["convergence"] = self.adapter.convergence_diagnostics(state)
        return state

    def decide(self, observation, map_delta, require_entry=False):
        m = self.s.moment
        state = self.observe_state(observation)
        conv = state["convergence"]
        # Frozen moment.run_live_convergence:677-682 keeps only safe online best.
        if state["safety"]["safety_ok"] and (self.best_state is None or
                state["weighted_error_norm"] < self.best_state["weighted_error_norm"]):
            self.best_state = state
        self.consecutive = self.consecutive + 1 if state["safety"]["safety_ok"] and conv["all_pass"] else 0
        row = {"camera_command_norm": ""}
        self.states.append(state)
        self.rows.append(row)
        admission = None
        if require_entry:
            policy = json.loads(SOURCES["deployment"].read_text())
            admission = self.s.routing.local_entry_diagnostics({
                "endpoint_arm_q_finite": bool(np.isfinite(self.endpoint).all()),
                "endpoint_replay_max_abs_joint_error_rad": float(np.max(abs(state["actual_q"]-self.endpoint))),
                "rgbd_extraction_valid": True, "segmentation_mask_valid_nonempty": bool(state["moments"]["mask_valid"]),
                "bbox_margin_px": state["bbox_margin_px"],
                "valid_depth_fraction": state["depth_fit"]["valid_fraction"],
                "median_depth_m": state["depth_fit"]["median_depth_m"],
                "active_interaction_rank_full": state["interaction"]["rank"] == (
                    int(np.sum(state['interaction']['active_feature_mask'])) if self.c2 else 4),
                "active_interaction_condition": state["interaction"]["condition_number"],
                "all_required_values_finite": bool(np.isfinite(state["interaction_matrix"]).all()
                    and np.isfinite(state["current_feature_vector"]).all()
                    and np.isfinite(state["desired_feature_vector"]).all()),
                "symmetry_observable_valid": (bool(state['interaction']['active_feature_mask'][3]) if self.c2 else True),
                "safety": state["safety"]}, policy)
            self.entry_admitted = admission["admitted"]
        signs = m.feature_signs_outside_convergence(state)
        if self.previous_signs is not None:
            crossed = (self.previous_signs != 0) & (signs != 0) & (self.previous_signs != signs)
            self.crossings += crossed.astype(int)
            self.previous_signs = np.where(signs != 0, signs, self.previous_signs)
        else:
            self.previous_signs = signs.copy()
        oscillating = [m.FEATURE_NAMES[int(i)] for i in np.flatnonzero(self.crossings >= m.FEATURE_ZERO_CROSSING_LIMIT)]
        stop = None
        if admission is not None and not admission["admitted"]:
            stop = "phase2_local_entry_rejected"
        if len(self.states) > 1:
            self.streak = self.streak + 1 if state["weighted_error_norm"] > self.states[-2]["weighted_error_norm"] else 0
            individual = self.s.one.individual_error_diagnostics(self.states[-2], state)
            if not state["safety"]["safety_ok"]:
                stop = stop or "state_safety_failure"
            elif self.streak >= m.WEIGHTED_ERROR_INCREASE_LIMIT:
                stop = stop or "two_consecutive_weighted_error_increases"
            elif state["weighted_error_norm"] > m.IMMEDIATE_DIVERGENCE_FACTOR*self.states[0]["weighted_error_norm"]:
                stop = stop or "immediate_clear_divergence"
            elif individual["any_severe_worsening"]:
                stop = stop or "severe_individual_feature_worsening"
            elif oscillating:
                stop = stop or "repeated_feature_oscillation_" + oscillating[0]
        if not state["safety"]["safety_ok"]:
            stop = stop or "state_safety_failure"
        if self.consecutive >= m.REQUIRED_CONSECUTIVE_CONVERGED_OBSERVATIONS:
            stop = stop or "converged_five_consecutive_observations"
        stagnation = m.classify_stagnation(states=self.states, rows=self.rows,
            window=m.STAGNATION_WINDOW_DEFAULT,
            minimum_relative_improvement=m.STAGNATION_MIN_RELATIVE_IMPROVEMENT_DEFAULT,
            minimum_absolute_improvement=m.STAGNATION_MIN_ABSOLUTE_IMPROVEMENT_DEFAULT)
        if stagnation["stop"]:
            stop = stop or stagnation["type"]
        if self.updates >= self.s.a8.FROZEN["maximum_controller_updates"]:
            stop = stop or ("maximum_150_updates_reached" if self.c2 else "maximum_300_updates_reached")
        command, mapping = None, None
        if stop is None:
            command = self.adapter.compute_moment_ibvs_command(state["current_feature_vector"],
                state["desired_feature_vector"], state["interaction_matrix"],
                **(dict(symmetry='c2', orientation_enabled=bool(state['interaction']['active_feature_mask'][3]))
                   if self.c2 else dict(orientation_enabled=True)), orientation_reliability=1.0,
                gain=self.s.a8.FROZEN["gain"], damping=self.s.a8.FROZEN["damping"], embed_six_dof=True)
            camera = np.asarray(command["camera_velocity_vx_vy_vz_wz"])
            mapping = map_delta(command["camera_twist_vx_vy_vz_wx_wy_wz"], self.s.a8.FROZEN["max_joint_step_rad"])
            cosine = self.s.shadow.cosine_similarity(self.previous_command, camera) if self.previous_command is not None else math.nan
            row["camera_command_norm"] = float(np.linalg.norm(camera))
            stop = self.s.five.classify_stop(state=state, jacobian_rank=mapping["rank"],
                jacobian_condition=mapping["condition_number"], clipping_ratio=mapping["clipping_ratio"], command_cosine=cosine)
            self.pending_command = camera
        self.pending = stop is None
        return dict(stage="A8_C2" if self.c2 else "A8_D4", observation=len(self.states)-1, state=state,
            convergence=conv, convergence_streak=self.consecutive,
            native_converged=stop == "converged_five_consecutive_observations",
            terminal_pass=bool(state["safety"]["safety_ok"] and conv["all_pass"]),
            entry_admitted=self.entry_admitted,
            admission=admission, command=command, mapping=mapping, stop_reason=stop,
            crossings=self.crossings.copy(), stagnation=stagnation, updates=self.updates)

    def completed(self):
        if not self.pending:
            raise RuntimeError("No pending A8 update")
        self.updates += 1
        self.previous_command = self.pending_command.copy()
        self.pending = False


class CornerPolicy:
    """A7 corner mathematics and stop order from corner.run_analytical_corner_ibvs_from_alpha.

    Source:2071-2540. This is the frozen endpoint experiment, not a D4 moment
    replacement. Calibration/frame/J source are injected real observations.
    """
    def __init__(self, stack, goal_quad):
        self.s = stack
        self.goal = goal_quad
        self.previous_rmse = None
        self.bad_steps = 0
        self.observations = 0
        self.updates = 0
        self.pending = False
        self.best_rmse = None
        self.best_q = None
        self.best_observation = None

    def decide(self, observation, map_delta):
        core, cfg = self.s.corner, self.s.a7.EXPECTED_CONFIG
        quad = core.extract_quad_from_mask_ibvs(observation["mask"])
        aligned, rmse, alignment = core.align_goal_quad_to_current_ibvs(quad, self.goal, return_diagnostics=True)
        depths, depth_diagnostics = core.sample_depth_at_uv_ibvs(observation["depth_m"], quad, mask=observation["mask"])
        matrix, error = core.build_corner_L_and_error_ibvs(quad, aligned, depths)
        camera = -cfg["lambda"] * np.linalg.pinv(matrix) @ error
        mapping = map_delta(camera, cfg["max_joint_step_rad"])
        # Frozen corner.run_analytical_corner_ibvs_from_alpha:2333-2339.
        if self.best_rmse is None or rmse < self.best_rmse:
            self.best_rmse = float(rmse)
            self.best_q = np.asarray(observation["q"]).copy()
            self.best_observation = self.observations
        # Same branch ordering as the frozen core, including calculating dq
        # before the convergence/centre/area/bad-step predicates.
        stop = None
        if rmse <= cfg["stop_rmse"]:
            stop = "target_rmse_reached"
        elif self.s.scale.center_error_px(observation["perception"]["features"]) > core.ANALYTICAL_CORNER_MAX_CENTER_ERR_PX:
            stop = "center_error_limit_reached"
        elif observation["coarse_state"]["area_px"] < core.ANALYTICAL_CORNER_MIN_AREA_PX:
            stop = "minimum_area_limit_reached"
        if stop is None and self.previous_rmse is not None:
            self.bad_steps = self.bad_steps + 1 if self.previous_rmse-rmse < core.ANALYTICAL_CORNER_MIN_IMPROVEMENT else 0
            if self.bad_steps >= cfg["max_bad_steps"]:
                stop = stop or "bad_step_limit_reached"
        self.observations += 1
        self.pending_rmse = rmse
        self.pending = stop is None
        return dict(stage="A7_corner", observation=self.observations-1, quad=quad,
            aligned_goal=aligned, corner_rmse=rmse, alignment=alignment,
            corner_depths=depths, corner_depth_diagnostics=depth_diagnostics,
            interaction_matrix=matrix, feature_error=error, camera_twist=camera,
            mapping=mapping, bad_steps=self.bad_steps, stop_reason=stop,
            native_converged=stop == "target_rmse_reached", updates=self.updates,
            best_online_rmse=self.best_rmse, best_online_q=self.best_q,
            best_online_observation=self.best_observation,
            max_observations=cfg["max_iters"])

    def completed(self):
        if not self.pending:
            raise RuntimeError("No pending A7 update")
        self.previous_rmse = self.pending_rmse
        self.updates += 1
        self.pending = False
