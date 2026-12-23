"""Offline regressions only. No ROS init, command publisher or simulator jobs.

Pure policy/state-machine tests deliberately do not depend on a transient live
``/robot_description`` capture.  Active-robot kinematics are fail-closed in the
read-only live preflight; the committed historical HOME target remains a golden
actuation/planning regression.  Temporary outputs remain in /tmp.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import copy
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from rgbd_servoing.robot.hybrid.frozen_source import ROOT, SOURCES, load, verify_sources
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack, CoarsePolicy, CornerPolicy, MomentPolicy, d4
from rgbd_servoing.robot.hybrid.real_io import load_goal, match_measured_joint_stamp
from rgbd_servoing.robot.hybrid.guards import load_jacobian_artifact, validate_jacobian, observation_guards
from rgbd_servoing.robot.hybrid.trajectory import plan, samples, execute
from rgbd_servoing.robot.hybrid.real_kinematics import RealKinematics, ee_body_to_base_geometric
from rgbd_servoing.robot.scripts.hybrid import position as runner
from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER, named_vector
from rgbd_servoing.robot.adapters.transforms.real_camera_transform import load_ee_T_camera_optical, camera_twist_to_ee

EVIDENCE = ROOT / "thesis_current_2026-09-25/evidence_preservation/phase2_compact_authoritative"
HOME = ROOT / "src/rgbd_servoing/robot/config/ur10_home_pose.json"
EXTRINSIC = ROOT / "src/rgbd_servoing/robot/config/real_camera_extrinsic.json"
HOME_GOLDEN = ROOT / "data/phase3_2026-10-06/frozen_hybrid_final_readiness/home_shadow_reference.json"


class FrozenPortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="frozen_hybrid_regression_")
        cls.output = Path(cls.temporary.name)
        cls.goal, cls.k, cls.mask, cls.desired, cls.quad = load_goal()
        cls.stack = make_stack(cls.k, cls.goal["object_dimensions_m"])
        cls.q = np.asarray(json.loads(HOME.read_text())["positions_rad"], float)
        # A deterministic measured mask/depth observation exercises the exact
        # A7/A8 formulas.  It is not presented as a physical HOME capture.
        metric = cls.output / "synthetic_observation"
        metric.mkdir()
        shifted = np.roll(cls.mask, shift=(-12, 9), axis=(0, 1))
        cls.mask_path = metric / "synthetic_mask.png"
        cv2.imwrite(str(cls.mask_path), shifted)
        np.save(metric / "synthetic_depth.npy", np.full(shifted.shape, .40, np.float32))
        cls.mount = load_ee_T_camera_optical(EXTRINSIC)
        cls.observation = dict(label="synthetic", metric_dir=metric,
            mask_path=cls.mask_path, mask=shifted, depth_m=np.full(shifted.shape, .40),
            intrinsics=cls.k, q=cls.q.copy(), coarse_state={"area_px": 60516.},
            perception={"features": {"cx": 642., "cy": 574., "area": 60516.}})

        class PureMapping:
            def __init__(self, stack, mount, q):
                self.stack, self.mount, self.q = stack, mount, q
                self.kin = SimpleNamespace(velocity=np.ones(6))
            def map_delta(self, observation, camera, limit):
                raw = np.asarray(camera, float)
                dq = self.stack.scale.scale_joint_step(raw, limit)
                raw_max = float(np.max(abs(raw)))
                return dict(rank=6, condition_number=1., clipping_ratio=(float(np.max(abs(dq)))/raw_max if raw_max > 1e-12 else 1.),
                    raw_dq=raw, dq=dq, q_target=np.asarray(observation["q"])+dq,
                    max_abs_dq=float(np.max(abs(dq))), norm_dq=float(np.linalg.norm(dq)),
                    max_joint_step_rad=limit)
        cls.sensor = PureMapping(cls.stack, cls.mount, cls.q)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_frozen_source_hashes_and_no_simulator_imports(self):
        self.assertEqual(len(verify_sources()["sources"]), len(SOURCES))
        self.assertFalse(any(n.startswith(("omni", "isaacsim", "pandas", "rospy", "actionlib")) for n in sys.modules))

    def test_static_compile_every_new_python_file(self):
        paths = list((ROOT / "src/rgbd_servoing/robot/hybrid").rglob("*.py"))
        paths += list((ROOT / "src/rgbd_servoing/robot/scripts/hybrid").glob("*.py"))
        paths += [ROOT / "src/rgbd_servoing/robot/scripts/diagnostics" / name for name in
                  ("build_frozen_hybrid_port_manifest.py", "read_frozen_hybrid_live_context.py")]
        for path in paths:
            compile(path.read_text(), str(path), "exec")

    def test_original_frozen_controller_self_test(self):
        original = load("engine", ["self_test"], injected=dict(argparse=argparse,
            core=self.stack.core, h1diag=self.stack.geometry, initializer=self.stack.initializer,
            v12sup=load("cycle", ["evaluate_supervisory_transition", "detect_sustained_cycle",
                "make_history_record", "normalize_action_label", "evaluate_controller_handoff_support"]),
            pcsel=load("consistency", [])))
        with contextlib.redirect_stdout(io.StringIO()):
            original.self_test()

    def test_original_d4_derivative_and_symmetry_self_test(self):
        with contextlib.redirect_stdout(io.StringIO()):
            d4.self_test()

    def test_saved_frozen_states_selection_scoring_and_memory(self):
        replay = load("engine", ["offline_candidate_from_row", "select_coarse_progress_candidate"],
            injected={"core": self.stack.core, "h1diag": self.stack.geometry, "v12sup": self.stack.cycle})
        fixtures = [
            ("src/rgbd_servoing/simulation/generalisation/outputs/phase2_v5_continuous_full100_20260922/phase2_sample_0082/A6_primary/sample_0082/closed_loop/S6", None),
            ("ibvs/dataset_B_fixed_cuboid/outputs/v11_failure_case_acquisition/sample_0041/closed_loop/S19", "S19_translate_x_plus10mm"),
            ("ibvs/dataset_B_fixed_cuboid/outputs/v11_failure_case_acquisition/sample_0041/closed_loop/S45", None),
        ]
        for relative, expected in fixtures:
            with self.subTest(state=relative):
                directory = EVIDENCE / relative
                actual = json.loads((directory / "actual_state_metrics.json").read_text())
                golden = json.loads((directory / "selection.json").read_text())
                reference = dict(name=directory.name+"_actual_reference", is_h0_reference=True,
                    coarse_motion_valid=False, predicted={
                        "generated_goal_centroid_error_px": actual["generated_goal_centroid_error_px"],
                        "absolute_relative_area_error": actual["absolute_relative_area_error"],
                        "absolute_c2_error_deg": actual["absolute_c2_goal_relative_orientation_error_deg"],
                        "ordered_corner_rmse_px": actual["ordered_corner_rmse_px"],
                        "visibility_margin_px": actual["visibility_margin_px"]})
                with (directory / "candidate_sweep.csv").open(newline="") as handle:
                    candidates = [replay.offline_candidate_from_row(r) for r in csv.DictReader(handle)
                                  if r["is_h0_reference"].lower() != "true"]
                previous = {k: {"status": r["previous_status"]} for k, r in golden["residual_status"].items()}
                selected, decision, rows = self.stack.engine.select_coarse_progress_candidate(candidates, reference, previous)
                self.assertEqual(selected["name"] if selected else None, expected)
                for key in ("policy_mode", "primary_active_residual", "residual_status", "viable_candidate_names"):
                    self.assertEqual(decision.get(key), golden.get(key))
                original_selected, original_decision, original_rows = replay.select_coarse_progress_candidate(candidates, reference, previous)
                self.assertEqual(decision, original_decision)
                self.assertEqual(rows, original_rows)

    def test_historical_home_full_target_and_current_planner_reproduction(self):
        golden = json.loads(HOME_GOLDEN.read_text())
        q = np.asarray(golden["q_current_rad"])
        target = np.asarray(golden["q_target_rad"])
        trajectory = plan(q, target, np.ones(6))
        np.testing.assert_allclose(trajectory["dq"], golden["delta_q_rad"], atol=1e-15)
        self.assertAlmostEqual(trajectory["max_abs_dq"], golden["max_abs_delta_q_rad"], places=15)
        self.assertAlmostEqual(trajectory["norm_dq"], golden["norm_delta_q_rad"], places=15)
        self.assertAlmostEqual(trajectory["duration_s"], golden["trajectory_duration_s"], places=15)
        self.assertGreater(trajectory["max_abs_dq"], .008)
        self.assertTrue(trajectory["target_preserved"])

    def test_projection_frame_conversion_roundtrip(self):
        camera = np.array([[0., -1., 0., .3], [1., 0., 0., -.2], [0., 0., 1., .7], [0., 0., 0., 1.]])
        for point in ([.01, -.02, .4], [-.08, .03, .7], [.12, .11, 1.2]):
            world = camera[:3, 3] + self.stack.initializer.selected_camera_delta_to_world(camera, point)
            np.testing.assert_allclose(self.stack.initializer.selected_camera_point_from_world(camera, world), point, atol=1e-12)

    def test_measured_TF_sample_pairing_uses_only_epoch_precision(self):
        tf_ns = 1791284224719428062
        def message(ns, q):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda: ns)), position=q)
        matched = message(tf_ns+21, [1.]*6)
        other_sample = message(tf_ns-7988805, [2.]*6)
        found, tolerance = match_measured_joint_stamp([other_sample, matched], tf_ns, tf_ns/1e9)
        self.assertIs(found, matched)
        self.assertLess(tolerance, 1000)
        self.assertIsNone(match_measured_joint_stamp([other_sample], tf_ns, tf_ns/1e9)[0])
        with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
            match_measured_joint_stamp([matched, message(tf_ns+22, [3.]*6)], tf_ns, tf_ns/1e9)

    def test_robot_mapping_matches_exact_frozen_damped_inverse(self):
        increment = np.array([.01, -.02, .03, .004, -.005, .006])
        matrix = np.array([[1., .1, 0., 0., 0., 0.], [0., .9, .2, 0., 0., 0.],
                           [0., 0., 1.1, .1, 0., 0.], [0., 0., 0., .8, .1, 0.],
                           [0., 0., 0., 0., 1.2, .1], [.1, 0., 0., 0., 0., 1.]])
        base_T_ee = np.array([[0., -1., 0., .3], [1., 0., 0., -.2],
                              [0., 0., 1., .7], [0., 0., 0., 1.]])
        record = dict(matrix=matrix, base_T_ee_link=base_T_ee, rank=6,
                      condition_number=float(np.linalg.cond(matrix)))
        kin = RealKinematics.__new__(RealKinematics)
        kin.stack, kin.mount = self.stack, self.mount
        kin.record = lambda q: record
        camera_at_ee = camera_twist_to_ee(increment, self.mount)
        base_increment = ee_body_to_base_geometric(camera_at_ee, base_T_ee)
        expected_raw = self.stack.corner.damped_pinv_ibvs(matrix, damping=1e-4) @ base_increment
        mapped = kin.map_delta(self.observation["q"], increment, .008)
        np.testing.assert_allclose(mapped["raw_dq"], expected_raw, atol=1e-12)
        np.testing.assert_allclose(mapped["base_increment_at_ee_origin"], base_increment, atol=1e-12)
        np.testing.assert_allclose(mapped["dq"], self.stack.scale.scale_joint_step(expected_raw, .008), atol=1e-12)
        np.testing.assert_allclose(mapped["q_target"], self.observation["q"]+mapped["dq"])
        self.assertEqual(mapped["joint_order"], list(JOINT_ORDER))
        self.assertEqual(mapped["damping"], 1e-4)
        self.assertLessEqual(mapped["max_abs_dq"], .008+1e-15)

    def test_routing_strict_bypass_conditional_entry_and_A3(self):
        policy = json.loads(SOURCES["deployment"].read_text())
        router = self.stack.routing.route_after_a6
        self.assertEqual(router(dict(strict_success=True), policy)["branch"], "pipeline_success_after_A6")
        eligible = policy["a6"]["a3_recovery_eligible_stop_reasons"]
        for reason in eligible:
            self.assertEqual(router(dict(strict_success=False, coarse_actions_executed=0, stop_reason=reason), policy)["branch"], "restore_S0_then_single_A3_recovery")
            self.assertEqual(router(dict(strict_success=False, coarse_actions_executed=1, stop_reason=reason), policy)["branch"], "evaluate_actual_A6_terminal_for_local_entry")
        self.assertEqual(router(dict(strict_success=False, coarse_actions_executed=0, stop_reason="other"), policy)["branch"], "pipeline_failure")

    def test_A6_state_advances_only_after_completed_target(self):
        coarse = CoarsePolicy(self.stack, self.q, copy.deepcopy(self.desired), self.quad, self.mount, None)
        coarse.pending = dict(snapshot={}, selection={"residual_status": {}},
            control_selection={"primary_active_residual": "centroid"}, control_previous=None,
            raw=False, recovery=False, hold=False, selected={"name": "synthetic", "family": "translation"})
        with patch.object(self.stack.cycle, "make_history_record", return_value={"action": "synthetic"}), \
                patch.object(self.stack.engine, "canonical_candidate_action_family", return_value="translation"):
            self.assertEqual(coarse.actions, 0)
            coarse.completed()
        self.assertEqual(coarse.actions, 1)
        self.assertEqual(len(coarse.history), 1)
        with self.assertRaisesRegex(RuntimeError, "No pending"):
            coarse.completed()
        self.assertEqual(coarse.policy["a6"]["maximum_coarse_steps"], 100)

    def test_strict_raw_completion_does_not_accept_hold_band(self):
        reference = {"predicted": dict(generated_goal_centroid_error_px=15., absolute_relative_area_error=.15,
            absolute_c2_error_deg=7., ordered_corner_rmse_px=20., visibility_margin_px=10.)}
        previous = {k: {"status": "satisfied"} for k in ("centroid", "area", "c2")}
        rows = self.stack.engine.residual_status(reference, previous)
        self.assertTrue(all(r["status"] == "satisfied" for r in rows.values()))
        diagnostic = self.stack.supervisor.strict_raw_completion_diagnostic(rows, supervisor_module=self.stack.cycle)
        self.assertFalse(diagnostic["strict_instantaneous_completion"])

    def moment_state(self, error=None):
        error = np.asarray(error if error is not None else [0., 0., 0., 0.])
        state = dict(feature_error=error, current_feature_vector=error, desired_feature_vector=np.zeros(4),
            weighted_error_norm=float(np.linalg.norm(error)), wrapped_orientation_error_deg=float(np.degrees(error[3])),
            interaction={"active_feature_mask": [True]*4}, interaction_matrix=np.eye(4),
            safety={"safety_ok": True}, moments=dict(mask_valid=True, centroid_px=[100., 100.], area_px=500., principal_angle_deg=0.))
        state["convergence"] = self.stack.moment.convergence_diagnostics(state)
        return state

    def moment_mapping(self, camera, limit):
        return dict(rank=6, condition_number=2., clipping_ratio=1., dq=np.zeros(6), q_target=np.zeros(6))

    def test_A8_requires_five_actual_observations(self):
        policy = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad, self.observation["q"])
        with patch.object(policy, "observe_state", side_effect=lambda o: self.moment_state()):
            for index in range(5):
                decision = policy.decide({}, self.moment_mapping)
                self.assertEqual(decision["native_converged"], index == 4)
                if index < 4:
                    self.assertIsNone(decision["stop_reason"])
                    policy.completed()
        self.assertEqual(policy.updates, 4)
        self.assertEqual(decision["stop_reason"], "converged_five_consecutive_observations")

    def test_A8_two_increases_failure_order(self):
        policy = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad, self.observation["q"])
        with patch.object(policy, "observe_state", side_effect=[self.moment_state([.1, 0., 0., 0.]),
                self.moment_state([.101, 0., 0., 0.]), self.moment_state([.102, 0., 0., 0.])]):
            for index in range(3):
                decision = policy.decide({}, self.moment_mapping)
                if index < 2:
                    self.assertIsNone(decision["stop_reason"])
                    policy.completed()
        self.assertEqual(decision["stop_reason"], "two_consecutive_weighted_error_increases")

    def test_A8_max_updates_preserves_300(self):
        policy = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad, self.observation["q"])
        policy.updates = 300
        with patch.object(policy, "observe_state", return_value=self.moment_state([.1, 0., 0., 0.])):
            self.assertEqual(policy.decide({}, self.moment_mapping)["stop_reason"], "maximum_300_updates_reached")

    def test_A8_command_matches_frozen_controller_before_actuation(self):
        from rgbd_servoing.simulation.cube.utils.moment_ibvs_controller import compute_moment_ibvs_command
        policy = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad, self.observation["q"])
        state = self.moment_state([.01, -.02, .1, .04])
        with patch.object(policy, "observe_state", return_value=state):
            decision = policy.decide({}, self.moment_mapping)
        original = compute_moment_ibvs_command(state["current_feature_vector"], state["desired_feature_vector"],
            state["interaction_matrix"], symmetry="d4", orientation_enabled=True,
            orientation_reliability=1., gain=.06, damping=.01, embed_six_dof=True)
        self.assertIsNone(decision["stop_reason"])
        np.testing.assert_allclose(decision["command"]["camera_twist_vx_vy_vz_wx_wy_wz"],
                                   original["camera_twist_vx_vy_vz_wx_wy_wz"], atol=1e-15)

    def test_A8_frozen_precommand_guards(self):
        defaults = dict(state=self.moment_state(), jacobian_rank=6, jacobian_condition=200., clipping_ratio=.25, command_cosine=-.8)
        self.assertIsNone(self.stack.five.classify_stop(**defaults))
        for field, bad, expected in [("jacobian_rank", 5, "robot_jacobian_rank_loss"),
            ("jacobian_condition", 201., "robot_jacobian_condition_unacceptable"),
            ("clipping_ratio", .249, "excessive_joint_clipping"),
            ("command_cosine", -.801, "strong_command_sign_oscillation")]:
            with self.subTest(field=field):
                self.assertEqual(self.stack.five.classify_stop(**dict(defaults, **{field: bad})), expected)

    def test_A8_real_observation_and_command_match_original_D4_formulas(self):
        policy = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad, self.observation["q"])
        decision = policy.decide(self.observation, lambda c, limit: self.sensor.map_delta(self.observation, c, limit))
        state = decision["state"]
        original_current, original_desired, diagnostic = d4.a8_feature_vectors(state["moments"], policy.desired,
            self.stack.corner.extract_quad_from_mask_ibvs(self.observation["mask"]),
            self.stack.corner.align_goal_quad_to_current_ibvs(self.stack.corner.extract_quad_from_mask_ibvs(self.observation["mask"]), self.quad)[0])
        np.testing.assert_allclose(state["current_feature_vector"], original_current)
        np.testing.assert_allclose(state["desired_feature_vector"], original_desired)
        if decision["command"] is not None:
            from rgbd_servoing.simulation.cube.utils.moment_ibvs_controller import compute_moment_ibvs_command
            original = compute_moment_ibvs_command(original_current, original_desired, state["interaction_matrix"],
                symmetry="d4", orientation_enabled=True, orientation_reliability=1., gain=.06, damping=.01, embed_six_dof=True)
            np.testing.assert_allclose(decision["command"]["camera_twist_vx_vy_vz_wx_wy_wz"], original["camera_twist_vx_vy_vz_wx_wy_wz"])

    def test_A7_goal_is_raster_quad_and_frozen_gain(self):
        quad = self.stack.corner.extract_quad_from_mask_ibvs(self.mask)
        policy = CornerPolicy(self.stack, quad)
        decision = policy.decide(self.observation, lambda c, limit: self.sensor.map_delta(self.observation, c, limit))
        expected = -.06*np.linalg.pinv(decision["interaction_matrix"]) @ decision["feature_error"]
        np.testing.assert_allclose(decision["camera_twist"], expected)
        self.assertEqual(decision["max_observations"], 60)
        self.assertEqual(decision["mapping"]["max_joint_step_rad"], .015)
        np.testing.assert_equal(decision["best_online_q"], self.observation["q"])

    def test_A7_twelve_bad_updates_and_best_restoration_target(self):
        policy = CornerPolicy(self.stack, self.quad)
        observation = copy.deepcopy(self.observation)
        observation["coarse_state"]["area_px"] = 25000.
        observation["perception"]["features"].update(cx=629, cy=553)
        original_quad = self.stack.corner.extract_quad_from_mask_ibvs(observation["mask"])
        with patch.object(self.stack.corner, "align_goal_quad_to_current_ibvs", return_value=(original_quad, .1, {})):
            for index in range(13):
                decision = policy.decide(observation, self.moment_mapping)
                self.assertEqual(decision["bad_steps"], index)
                if index < 12:
                    self.assertIsNone(decision["stop_reason"])
                    policy.completed()
        self.assertEqual(decision["stop_reason"], "bad_step_limit_reached")
        self.assertEqual(policy.best_observation, 0)
        np.testing.assert_equal(policy.best_q, observation["q"])

    def test_old_wrapper_J_guard_does_not_skip_missing_evidence(self):
        from rgbd_servoing.robot.scripts.robot_setup.guarded_square import check_guards
        args = SimpleNamespace(min_z50=.18, min_z10=.16, max_jacobian_condition=15., min_image_margin=25.)
        row = dict(area=5000, z50_m=.6, z10_m=.59, bbox_x=300, bbox_y=300,
                   bbox_w=80, bbox_h=80, jacobian_rank=6, jacobian_condition=6.)
        self.assertEqual(check_guards(row, args), [])
        for field, bad in [("jacobian_rank", None), ("jacobian_rank", float("nan")),
                           ("jacobian_rank", 6.5), ("jacobian_condition", None),
                           ("jacobian_condition", float("nan"))]:
            self.assertTrue(check_guards(dict(row, **{field: bad}), args))

    def test_quintic_full_point35_target_is_preserved(self):
        target = np.array([.35, 0., 0., 0., 0., 0.])
        trajectory = plan(np.zeros(6), target, np.ones(6))
        np.testing.assert_equal(trajectory["q_target"], target)
        self.assertAlmostEqual(trajectory["duration_s"], 1.875*.35/.018)
        self.assertLessEqual(max(trajectory["peak_velocity_rad_s"]), .018+1e-15)
        self.assertLessEqual(max(trajectory["peak_acceleration_rad_s2"]), 1.)
        self.assertFalse(trajectory["subdivided"])
        np.testing.assert_allclose(samples(trajectory)[-1], target)
        np.testing.assert_allclose(samples(trajectory)[20], target/2)

    def test_actual_jacobian_artifact_fail_closed(self):
        directory = self.output / "jacobian_artifact"
        directory.mkdir()
        command = directory / "qdot.json"
        command.write_text(json.dumps({"jacobian_file": "jacobian.json"}))
        actual = dict(matrix=np.eye(6).tolist(), rank=6, condition_number=1.)
        (directory / "jacobian.json").write_text(json.dumps(actual))
        self.assertEqual(load_jacobian_artifact(command)["rank"], 6)
        for change in ({"rank": None}, {"rank": 5}, {"rank": 6.5}, {"condition_number": None}, {"condition_number": float("nan")}, {"condition_number": 2.}, {"matrix": np.zeros((6, 6)).tolist()}):
            with self.subTest(change=change):
                (directory / "jacobian.json").write_text(json.dumps(dict(actual, **change)))
                with self.assertRaises(ValueError):
                    load_jacobian_artifact(command)
        command.write_text("{}")
        with self.assertRaises(ValueError):
            load_jacobian_artifact(command)

    def test_current_observation_jacobian_guard_valid_threshold_and_invalid(self):
        base = dict(matrix=np.eye(6).tolist(), rank=6, condition_number=1.)
        self.assertEqual(validate_jacobian(base, 15.), (6, 1.))
        near = np.diag([1., 1., 1., 1., 1., 1/15.])
        self.assertEqual(validate_jacobian(dict(matrix=near.tolist(), rank=6, condition_number=15.), 15.), (6, 15.))
        for bad in (dict(matrix=np.diag([1., 1., 1., 1., 1., 1/15.01]).tolist(), rank=6, condition_number=15.01),
                    dict(matrix=np.zeros((6, 6)).tolist(), rank=0, condition_number=math.inf),
                    dict(matrix=[[math.nan]*6]*6, rank=6, condition_number=1.), {}):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError, np.linalg.LinAlgError)):
                    validate_jacobian(bad, 15.)

    def test_joint_order_home_and_named_state_are_canonical(self):
        home = json.loads(HOME.read_text())
        self.assertEqual(tuple(home["joint_names"]), JOINT_ORDER)
        incoming = list(reversed(JOINT_ORDER))
        values = np.arange(6.)[::-1]
        np.testing.assert_equal(named_vector(incoming, values), np.arange(6.))
        with self.assertRaises(ValueError):
            named_vector(incoming[:-1], values[:-1])

    def _fake_runner_dependencies(self, live):
        outer = self
        class FakeIO:
            def __init__(self, stack, root, live=True, urdf=None, snapshot=None, *, perception_profile):
                self.stack, self.root, self.live = stack, root, live
                self.desired, self.goal_quad, self.mount = copy.deepcopy(outer.desired), outer.quad, outer.mount
                self.kin = SimpleNamespace(velocity=np.ones(6))
            def capture(self):
                result = copy.deepcopy(outer.observation)
                result.update(metric_dir=outer.output, home_max_abs_error_rad=0.,
                    physical_observation_guards={"passed": True, "checks": {}, "failed": []})
                result["coarse_state"].update(visibility_margin_px=100.)
                return result
            def target_guards(self, observation, trajectory, stage):
                return {"passed": True, "checks": {"synthetic": True}, "failed": [], "stage": stage}
            def verify_execution_contract(self):
                return None
        class FakeCoarse:
            def __init__(self, *args): self.actions = 0
            def decide(self, observation, output):
                target = np.asarray(observation["q"])+np.array([.01, -.02, .03, 0., 0., 0.])
                selected = {"name": "synthetic_frozen_candidate", "q_candidate_arm_rad": target,
                            "predicted": {"minimum_depth_m": .4, "visibility_margin_px": 100.},
                            "target_world_T_camera_optical": np.eye(4)}
                return {"stage": "A6", "selected": selected, "proposed_candidate": selected,
                        "candidates": [selected], "candidate_rows": [{"name": selected["name"]}],
                        "strict_success": {"strict_instantaneous_completion": False},
                        "stop_reason": None, "next_stage": None}
            def verify_selected(self, observation, decision, output): return decision["selected"]
            def completed(self): self.actions += 1
        return FakeIO, FakeCoarse

    def test_shadow_never_calls_actuator_and_saves_all_candidates(self):
        args = SimpleNamespace(mode="shadow", controller="phase2", output=self.output / "runner_shadow",
            snapshot_dir=None, urdf=None, endpoint_json=None, require_home=True, max_physical_targets=1, perception_profile="D4")
        FakeIO, FakeCoarse = self._fake_runner_dependencies(live=True)
        with patch.object(runner, "RealIO", FakeIO), patch.object(runner, "CoarsePolicy", FakeCoarse), \
                patch.object(runner, "execute", side_effect=AssertionError("Shadow called actuator")), \
                contextlib.redirect_stdout(io.StringIO()):
            result = runner.run(args)
        self.assertFalse(result["command_published"])
        self.assertEqual(result["completed_physical_targets"], 0)
        decision = json.loads((args.output / "decision_000/decision.json").read_text())
        self.assertEqual(len(decision["candidates"]), 1)
        self.assertTrue(decision["hardware_guards"]["passed"])

    def test_shadow_and_execute_compute_identical_decision_before_actuation(self):
        FakeIO, FakeCoarse = self._fake_runner_dependencies(live=True)
        common = dict(controller="phase2", snapshot_dir=None, urdf=None, endpoint_json=None,
                      require_home=True, max_physical_targets=1, perception_profile="D4")
        shadow_args = SimpleNamespace(mode="shadow", output=self.output / "parity_shadow", **common)
        execute_args = SimpleNamespace(mode="execute", output=self.output / "parity_execute", **common)
        with patch.object(runner, "RealIO", FakeIO), patch.object(runner, "CoarsePolicy", FakeCoarse), \
                patch.object(runner, "execute", side_effect=RuntimeError("actuator boundary reached")), \
                contextlib.redirect_stdout(io.StringIO()):
            runner.run(shadow_args)
            with self.assertRaisesRegex(RuntimeError, "actuator boundary reached"):
                runner.run(execute_args)
        shadow = json.loads((shadow_args.output / "decision_000/decision.json").read_text())
        active = json.loads((execute_args.output / "decision_000/decision.json").read_text())
        for key in ("stage", "selected", "proposed_candidate", "trajectory", "hardware_guards",
                    "strict_success", "stop_reason", "next_stage"):
            self.assertEqual(shadow[key], active[key])
        self.assertFalse(shadow["execution_enabled"])
        self.assertTrue(active["execution_enabled"])
        self.assertFalse(shadow["command_published"])
        self.assertFalse(active["command_published"])

    def test_strict_A6_bypass_and_A3_route_are_fail_closed_before_actuation(self):
        FakeIO, _ = self._fake_runner_dependencies(live=True)
        class TerminalCoarse:
            branch = "pipeline_success_after_A6"
            def __init__(self, *args): self.actions = 0
            def decide(self, observation, output):
                strict = self.branch == "pipeline_success_after_A6"
                return {"stage": "A6", "selected": None, "proposed_candidate": None,
                    "candidates": [], "candidate_rows": [],
                    "strict_success": {"strict_instantaneous_completion": strict},
                    "stop_reason": ("strict_instantaneous_geometry_converged" if strict else
                                    "no_safe_bounded_candidate_satisfied_coarse_progress_rule"),
                    "next_stage": {"branch": self.branch, "reason": "test_route"}}
        for branch, expected in (("pipeline_success_after_A6", "strict_instantaneous_geometry_converged"),
                                 ("restore_S0_then_single_A3_recovery", "hardware_A3_recovery_requires_validated_search_adapter")):
            with self.subTest(branch=branch):
                TerminalCoarse.branch = branch
                args = SimpleNamespace(mode="execute", controller="phase2",
                    output=self.output / ("route_"+branch), snapshot_dir=None, urdf=None,
                    endpoint_json=None, require_home=True, max_physical_targets=1, perception_profile="D4")
                with patch.object(runner, "RealIO", FakeIO), patch.object(runner, "CoarsePolicy", TerminalCoarse), \
                        patch.object(runner, "execute", side_effect=AssertionError("terminal route actuated")), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = runner.run(args)
                self.assertFalse(result["command_published"])
                self.assertEqual(result["stop_reason"], expected)

    def test_saved_observations_cannot_execute(self):
        with self.assertRaisesRegex(RuntimeError, "Saved observations"):
            execute({}, SimpleNamespace(live=False), self.output, {"passed": True})
        args = SimpleNamespace(mode="execute", controller="phase2", output=self.output / "refused_execute",
            snapshot_dir=Path("/nonexistent/saved_observation"), urdf=Path("/nonexistent/robot.urdf"),
            endpoint_json=None, require_home=True, max_physical_targets=1, perception_profile="D4")
        with self.assertRaisesRegex(ValueError, "saved observations"):
            runner.run(args)
        self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
