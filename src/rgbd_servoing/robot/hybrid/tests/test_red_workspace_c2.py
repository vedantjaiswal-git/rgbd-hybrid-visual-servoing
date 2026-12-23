"""Real saved RGB-D replay plus mocked execution; no ROS, camera, gripper or Git."""
import contextlib
import copy
import io as textio
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rgbd_servoing.robot.grasp import blue_p0_sequence as common, red_p0_sequence as red
from rgbd_servoing.robot.hybrid import red_workspace_c2 as policy
from rgbd_servoing.robot.hybrid import c2_optimized_execution as c2
from rgbd_servoing.robot.hybrid.c2_precision_pregrasp import entry_diagnostics
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack, MomentPolicy, CoarsePolicy
from rgbd_servoing.robot.hybrid.guards import observation_guards
from rgbd_servoing.robot.hybrid.real_io import RealIO, load_goal
from rgbd_servoing.robot.hybrid.real_a8_convergence import precision_diagnostics
from rgbd_servoing.robot.hybrid.trajectory import plan as joint_plan
from rgbd_servoing.robot.hybrid.tests.test_red_p0_grasp_sequence import measured_fixture
from rgbd_servoing.robot.hybrid.tests.test_blue_p0_grasp_sequence import FakeHardware, FakeGripper


class RedWorkspaceC2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='red_workspace_c2_offline_')
        cls.trial = common.ROOT/'data/phase3_2026-11-11/R1_red_P0/precision_pregrasp'
        cls.goal, cls.k, _, cls.desired, cls.quad = load_goal(red.GOAL)
        cls.replays = {}
        for i in (0, 18, 33):
            snapshot = cls.trial/'observations'/('observation_%03d' % i)
            stack = make_stack(cls.k, cls.goal['object_dimensions_m'], 'C2')
            io = RealIO(stack, Path(cls.temp.name)/str(i), live=False,
                urdf=cls.trial/'observations/robot_description.urdf', snapshot=snapshot,
                perception_profile='C2', goal_path=red.GOAL, a6_prediction_mode='completed-c2-mask',
                validation_projection='batched', red_workspace_reference=True)
            state = json.loads((snapshot/'joint_state.json').read_text())
            io.joint_state = lambda state=state, **kwargs: state
            observation = io.capture()
            cls.replays[i] = io, observation
        cls.io, cls.obs = cls.replays[33]
        cls.cfg = measured_fixture()
        cls.cfg.update(surface_estimation='workspace-table', workspace_physical_setup_confirmed=True)
        cls.plan = red.prepare_red_plan(cls.obs, Path(cls.obs['metric_dir']), cls.cfg, cls.io.kin)

    @classmethod
    def tearDownClass(cls):
        for io, _ in cls.replays.values(): io.close()
        cls.temp.cleanup()

    def local(self, i=33):
        io, observation = self.replays[i]
        local = MomentPolicy(io.stack, copy.deepcopy(io.desired), io.goal_quad, observation['q'])
        c2.configure_local(local, self.goal, profile=c2.PRECISION_NAME, workspace_reference=True)
        return local

    def test_direct_first_and_same_capture_fallback_without_filled_pixels(self):
        self.assertEqual(self.replays[0][1]['workspace_surface']['selected_surface_source'], 'direct-object')
        self.assertIsNone(self.replays[0][1]['workspace_surface']['fallback_trigger'])
        r = policy.validate_observation(self.obs)
        self.assertEqual(r['selected_surface_source'], 'workspace-table')
        self.assertIn('35%', r['fallback_trigger'])
        self.assertLess(r['object_measured_depth_fraction'], .35)
        local = self.local(); state = local.observe_state(self.obs)
        self.assertTrue(state['real_a8_depth_quality']['passed'])
        self.assertLess(state['depth_fit']['valid_fraction'], .35)
        self.assertFalse(state['real_a8_depth_quality']['object_depth_35_requirement_applied'])
        self.assertFalse(state['real_a8_depth_quality']['reconstructed_depth_counted_as_measured'])
        self.assertTrue(entry_diagnostics(local, self.obs, state)['admitted'])

    def test_each_saved_capture_recomputes_geometry_and_pose(self):
        a = self.replays[18][1]['workspace_surface']; b = self.obs['workspace_surface']
        self.assertNotEqual(a['capture_folder'], b['capture_folder'])
        self.assertNotEqual(a['base_T_camera'], b['base_T_camera'])
        self.assertGreater(abs(np.array(a['point_base_m'])[0]-np.array(b['point_base_m'])[0]), .001)
        for _, obs in self.replays.values(): self.assertTrue(observation_guards(obs)['passed'])

    def test_bad_support_stale_pose_and_modified_depth_reject(self):
        for failure in ('support', 'residual', 'height', 'pose', 'depth', 'policy', 'mask', 'plane'):
            obs = copy.deepcopy(self.obs); report = obs['workspace_surface']
            if failure == 'support': report['table_measured_inliers'] = 0
            if failure == 'residual': report['orthogonal_residual_median_p95_m'][1] = .02
            if failure == 'height': report['object_height_m'] = .05
            if failure == 'pose': obs['base_T_camera'][0, 3] += .01
            if failure == 'depth': obs['depth_m'][0, 0] += .01
            if failure == 'policy': report['policy']['name'] = 'unapproved'
            if failure == 'mask': obs['mask'][0, 0] = 255
            if failure == 'plane': obs['perception']['plane_info']['plane_d'] += .01
            with self.subTest(failure=failure), self.assertRaises(common.NotReady):
                policy.validate_observation(obs)
        obs = copy.deepcopy(self.obs); obs['stationary_capture'] = False
        self.assertFalse(observation_guards(obs)['passed'])

    def test_historical_height_is_diagnostic_not_an_admission_gate(self):
        obs = copy.deepcopy(self.obs)
        obs['workspace_surface']['prior_table_height_difference_m'] = .02
        self.assertTrue(policy.validate_observation(obs)['workspace_acceptance_passed'])

    def test_both_depth_sources_fail_when_workspace_has_no_measurements(self):
        folder = Path(self.obs['metric_dir'])/'no_support'
        capture = self.trial/'observations/observation_033/capture'
        policy.extract_rgb(capture, folder/'target_association')
        with patch.object(policy.np, 'load', return_value=np.zeros((720, 1280), np.uint16)):
            with self.assertRaises(common.NotReady):
                policy.geometry(self.io, capture, folder/'target_association',
                    dict(intrinsics=self.k, base_T_camera=self.obs['base_T_camera']))

    def test_precision_is_still_5px_5percent_5degrees_and_fresh(self):
        state = self.local().observe_state(self.obs)
        def check(s, desired, fresh=True):
            return precision_diagnostics(dict(state=s, entry_admitted=True, admission=dict(admitted=True),
                stop_reason=None), self.obs, desired, observation_is_fresh=fresh)
        self.assertFalse(check(state, self.desired)['passed'])  # Actual R1 did not converge.
        state = copy.deepcopy(state)
        desired = dict(self.desired, area_px=state['moments']['area_px'])
        state['centroid_error_norm_px'] = 5.; state['wrapped_orientation_error_deg'] = 5.
        self.assertTrue(check(state, desired)['passed'])
        for key, value in [('centroid_error_norm_px', 5.001), ('wrapped_orientation_error_deg', 5.001)]:
            changed = copy.deepcopy(state); changed[key] = value
            self.assertFalse(check(changed, desired)['passed'])
        self.assertFalse(check(state, dict(desired, area_px=state['moments']['area_px']/1.051))['passed'])
        self.assertFalse(check(state, desired, fresh=False)['passed'])
        changed = copy.deepcopy(state); changed['safety']['safety_ok'] = False
        self.assertFalse(check(changed, desired)['passed'])

    def test_rgb_continuity_local_mapping_and_physical_projection_guards(self):
        self.io.verify_a6_target_continuity(self.obs)
        self.io.verify_a6_target_continuity(self.obs)
        self.assertTrue(self.obs['a6_target_continuity']['passed'])
        local = self.local()
        decision = local.decide(self.obs, lambda command, cap:self.io.map_delta(self.obs, command, cap), require_entry=True)
        self.assertTrue(decision['entry_admitted'])
        self.assertIsNone(decision['stop_reason'])
        self.assertLessEqual(np.max(abs(decision['mapping']['dq'])), .036+1e-12)
        stationary = joint_plan(self.obs['q'], self.obs['q'], self.io.kin.velocity, speed_ceiling=.25)
        self.assertTrue(self.io.target_guards(self.obs, stationary, 'A8_C2')['passed'])
        bad = copy.deepcopy(self.obs); bad['physical_observation_guards']['passed'] = False
        self.assertFalse(self.io.target_guards(bad, stationary, 'A8_C2')['passed'])

    def test_a6_coarse_decision_uses_the_accepted_geometry_provider(self):
        coarse = CoarsePolicy(self.io.stack, self.obs['q'], copy.deepcopy(self.io.desired),
                              self.io.goal_quad, self.io.mount, self.io.kin)
        with tempfile.TemporaryDirectory() as temp:
            decision = coarse.decide(self.obs, Path(temp))
        self.assertIsNotNone(decision['selected'])
        self.assertIsNone(decision.get('stop_reason'))
        self.assertEqual(self.io.current_perception['plane_info']['plane_source'], 'workspace-table')

    def test_red_only_explicit_launch_and_policy_authorization(self):
        from rgbd_servoing.robot.scripts.hybrid.position import validate_supervised_run
        cfg = red.positioning_configuration(workspace_reference=True)
        validate_supervised_run(SimpleNamespace(**cfg))
        record = c2.validate_run(SimpleNamespace(**cfg))
        fake = SimpleNamespace(goal_path=red.GOAL, red_workspace_reference=True,
                               c2_execution_authorization=record['c2_execution_authorization'])
        c2.check_execution_authorization(fake, True)
        fake.c2_execution_authorization['workspace_policy']['name'] = 'changed'
        with self.assertRaises(RuntimeError): c2.check_execution_authorization(fake, True)
        for key, value in [('c2_object', 'green'), ('perception_profile', 'D4'), ('require_home', False)]:
            changed = dict(cfg); changed[key] = value
            with self.subTest(key=key), self.assertRaises(common.NotReady):
                policy.validate_args(SimpleNamespace(**changed))

    def test_complete_grasp_plan_and_mocked_contact_lift_sequence(self):
        self.assertTrue(self.plan['ready'], self.plan['blockers'])
        self.assertLess(self.plan['calculated_descent_m'], .14)
        self.assertLessEqual(self.plan['descent']['peak_joint_speed_rad_s'], .018+1e-10)
        self.assertTrue(self.plan['lift']['reverses_descent'])
        # Explicit test doubles: this is not physical precision/convergence evidence.
        summary = dict(stop_reason='precision_pregrasp_converged', precision_operational_converged=True,
            experiment_success=True, goal=dict(sha256=red.GOAL_SHA), red_workspace_reference=True,
            active_depth_admission=policy.policy_record(),
            precision_operational_diagnostics=dict(passed=True, checks=dict(synthetic_fixture=True)))
        for contact in (True, False):
            hw = FakeHardware(); gripper = FakeGripper(); gripper.contact = contact
            hw.summary = summary; hw.config = red.positioning_configuration(workspace_reference=True)
            hw.q = self.plan['descent']['q_start']
            obs = dict(self.obs, current_live_capture=True, capture_finished_monotonic=100.)
            hw.capture_once = lambda:(obs, Path(self.obs['metric_dir']))
            plan = copy.deepcopy(self.plan); plan['capture_finished_monotonic'] = 100.
            hw.prepare = lambda *args:copy.deepcopy(plan)
            def execute(path, cfg, monitor, journal):
                hw.calls.append('descent' if path['direction'] == -1 else 'lift')
                monitor(); hw.q = path['q_end']
            hw.execute_path = execute
            with tempfile.TemporaryDirectory() as temp:
                result = common.run_sequence(hw, gripper, self.cfg, common.Journal(Path(temp)/'trial'),
                    lambda *args:True, execute=True, clock=lambda:100., precision_validator=red.validate_precision)
            self.assertEqual(result['lift_motion_completed'], contact, result)
            if not contact: self.assertNotIn('lift', hw.calls)

    def test_offline_cli_never_opens_hardware_and_records_policy_command(self):
        import sys
        from rgbd_servoing.robot.scripts.grasp import grasp_red as runner
        with tempfile.TemporaryDirectory() as temp, patch.object(runner, 'RedHardware') as hw, \
                patch.object(runner.subprocess, 'check_output', return_value='offline-test\n'), \
                patch.object(sys, 'argv', ['runner', '--mode', 'offline', '--red-workspace-reference',
                    '--confirm-red-physical-setup', '--output', str(Path(temp)/'trial')]):
            self.assertEqual(runner.main(), 0)
            result = json.loads((Path(temp)/'trial/result.json').read_text())
            self.assertTrue(result['configuration_ready'], result['blockers'])
            self.assertIn('--red-workspace-reference', result['positioning_command'])
            hw.assert_not_called()


if __name__ == '__main__': unittest.main()
