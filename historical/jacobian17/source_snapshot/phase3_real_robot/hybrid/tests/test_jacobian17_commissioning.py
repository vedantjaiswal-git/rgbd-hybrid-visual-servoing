"""Non-actuating commissioning-profile regressions with archived P3 geometry."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from phase3_real_robot.hybrid import real_io, trajectory
from phase3_real_robot.hybrid.frozen_policy import make_stack
from phase3_real_robot.hybrid.frozen_source import ROOT
from phase3_real_robot.hybrid.batched_projection import select_projection
from phase3_real_robot.hybrid.jacobian_guard_profile import (
    DEFAULT_PROFILE, EXPERIMENTAL_PROFILE, JacobianGuardProfile, validate_request, validate_execution_profile)
from phase3_real_robot.hybrid.real_kinematics import RealKinematics
from phase3_real_robot.hybrid.tests import test_real_hardware_target_budget as budget_tests
from phase3_real_robot.scripts.diagnostics.assess_p3_jacobian17_offline import ARCHIVE, archived_field
from phase3_real_robot.scripts.hybrid import run_real_frozen_A6_A7_A8 as runner
from phase3_real_robot.scripts.hybrid import preflight_real_frozen_A6_A7_A8 as preflight


class CommissioningProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observation = json.loads((ARCHIVE/'observations/observation_016/observation.json').read_text())
        cls.observation['mask'] = cv2.imread(cls.observation['mask_path'], 0)
        cls.observation['top_points_base'] = np.load(ARCHIVE/'observations/observation_016/top_points_base.npy')
        cls.saved = archived_field(ARCHIVE/'decision_012/decision.json', 'hardware_guards')
        saved_trajectory = archived_field(ARCHIVE/'decision_012/decision.json', 'trajectory')
        config = json.loads((ARCHIVE/'run_config.json').read_text())
        goal, intrinsics, _, desired, _ = real_io.load_goal(ROOT/config['goal_json'])
        cls.stack = make_stack(intrinsics, goal['object_dimensions_m'])
        cls.mount = real_io.load_ee_T_camera_optical(real_io.EXTRINSIC)
        cls.kin = RealKinematics((ARCHIVE/'observations/robot_description.urdf').read_text(), cls.stack, cls.mount)
        path_config = trajectory.path_tolerance_configuration(config['trajectory_path_tolerance_profile'],
                                                               config['runtime_optimization_profile'])
        duration = trajectory.tracking_timing(saved_trajectory['q_current'], saved_trajectory['q_target'], .5,
                                               path_config)['minimum_duration_s']
        cls.planned = trajectory.plan(saved_trajectory['q_current'], saved_trajectory['q_target'], cls.kin.velocity,
            minimum_duration=duration, speed_ceiling=config['trajectory_speed_ceiling'])
        cls.planned.update(stage='A6', trajectory_timing_profile='tracking-aware-p5', **path_config)
        np.testing.assert_array_equal(trajectory.samples(cls.planned), trajectory.samples(saved_trajectory))
        cls.results = {}
        # No RealIO construction/capture or motion: only pure saved-geometry guards.
        with patch.object(real_io.RealIO, '_init_ros', side_effect=AssertionError('No ROS')), \
                patch.object(real_io.RealIO, 'capture', side_effect=AssertionError('No capture')), \
                patch.object(trajectory, 'execute', side_effect=AssertionError('No motion')):
            for profile in (DEFAULT_PROFILE, EXPERIMENTAL_PROFILE):
                sensor = cls.sensor(profile)
                observation = copy.deepcopy(cls.observation)
                observation['physical_observation_guards'] = sensor._observation_guards(observation)
                planned = copy.deepcopy(cls.planned)
                guards = sensor.target_guards(observation, planned, 'A6')
                cls.results[profile] = sensor, observation, planned, guards

    @classmethod
    def sensor(cls, profile):
        sensor = object.__new__(real_io.RealIO)
        sensor.jacobian_guard_profile, sensor.p2_blue_segmentation_v2 = profile, False
        sensor.stack, sensor.mount, sensor.kin = cls.stack, cls.mount, cls.kin
        sensor.desired = real_io.load_goal(ROOT/json.loads((ARCHIVE/'run_config.json').read_text())['goal_json'])[3]
        sensor.measured_point_prediction = select_projection(cls.stack.geometry.predicted_mask_and_metrics, 'batched')
        return sensor

    def parsed_args(self, extra=()):
        text = (ROOT/'thesis_evaluation/2026-10-29_ur10_projection_live_readiness/run009_arguments.sh').read_text()
        flags = shlex.split(text.split('UR10_RUN009_ARGS=(', 1)[1].split(')', 1)[0])
        with patch.object(sys, 'argv', ['runner', '--output', '/tmp/not_run_jacobian17', *flags, *extra]), \
                patch.object(runner, 'run') as run:
            runner.main()
        return run.call_args.args[0]

    def test_default15_exact_archive_and_17_all41_samples(self):
        baseline = self.results[DEFAULT_PROFILE][3]
        alternative = self.results[EXPERIMENTAL_PROFILE][3]
        self.assertEqual(JacobianGuardProfile().condition_max, 15.)
        self.assertEqual(baseline['checks'], self.saved['checks'])
        self.assertEqual([r['jacobian_condition'] for r in baseline['swept']],
                         [r['jacobian_condition'] for r in self.saved['swept']])
        self.assertEqual(sum(not r['jacobian_guard'] for r in baseline['swept']), 18)
        self.assertFalse(baseline['passed'])
        self.assertEqual(len(alternative['swept']), 41)
        self.assertTrue(alternative['passed'])
        self.assertTrue(all(r['jacobian_rank'] == 6 for r in alternative['swept']))
        self.assertAlmostEqual(max(r['jacobian_condition'] for r in alternative['swept']), 16.161924323429073, places=12)
        sensor, _, planned, guards = self.results[EXPERIMENTAL_PROFILE]
        validate_execution_profile(sensor, planned, guards, False)

    def test_observation_profile_and_rank_depth_stationarity_guards(self):
        sensor = self.sensor(EXPERIMENTAL_PROFILE)
        observation = copy.deepcopy(self.observation)
        observation['jacobian'] = self.kin.record(self.planned['q_target'])
        self.assertTrue(sensor._observation_guards(observation)['passed'])
        self.assertFalse(self.sensor(DEFAULT_PROFILE)._observation_guards(observation)['passed'])
        for change in ('rank', 'depth', 'stationary'):
            bad = copy.deepcopy(self.observation)
            if change == 'rank':
                bad['jacobian'] = dict(matrix=np.diag([1, 1, 1, 1, 1, 0]).tolist(), rank=5, condition_number=None)
            elif change == 'depth': bad['perception']['selected_component']['z10_m'] = .159
            else: bad['stationary_capture'] = False
            self.assertFalse(sensor._observation_guards(bad)['passed'])

    def test_recovered_observation_uses17_and_retains_guard_failures(self):
        with tempfile.TemporaryDirectory(prefix='p3_j17_recovery_') as directory:
            sensor = self.sensor(EXPERIMENTAL_PROFILE)
            sensor.root = Path(directory)
            observation = copy.deepcopy(self.observation)
            observation['metric_dir'] = Path(directory)/'observation'
            observation['metric_dir'].mkdir()
            observation['jacobian'] = self.kin.record(self.planned['q_target'])
            rebuilt = dict(jacobian=observation['jacobian'], coarse_state=copy.deepcopy(observation['coarse_state']))
            previous = dict(mask=observation['mask'])
            with patch.object(sensor, '_extract_perception'), patch.object(sensor, 'from_capture', return_value=rebuilt):
                result = sensor._recover_a6_target(observation, previous)
            self.assertTrue(result['physical_observation_guards']['passed'])
            self.assertEqual(result['physical_observation_guards']['jacobian_condition_max'], 17.)

    def test_profile_provenance_and_cli_bounds(self):
        args = self.parsed_args(['--jacobian-guard-profile', EXPERIMENTAL_PROFILE])
        self.assertFalse(args.p2_blue_segmentation_v2)
        self.assertFalse(args.autonomous_execute)
        self.assertEqual(args.max_physical_targets, 1)
        self.assertEqual(validate_request(args).condition_max, 17.)
        autonomous = self.parsed_args(['--mode', 'execute', '--autonomous-execute', '--max-physical-targets', '0',
                                      '--jacobian-guard-profile', EXPERIMENTAL_PROFILE])
        self.assertEqual(validate_request(autonomous).condition_max, 17.)
        for key, value in [('p2_blue_segmentation_v2', True),
                           ('max_physical_targets', -1), ('require_home', False),
                           ('experimental_a6_physical_filter', True), ('endpoint_json', 'endpoint.json'),
                           ('controller', 'A8'), ('a8_precision_pregrasp_5', False)]:
            bad = copy.copy(args); setattr(bad, key, value)
            with self.subTest(key=key, value=value), self.assertRaises(ValueError): validate_request(bad)
        for name in ('17', 17., None, 'unknown'):
            with self.assertRaises(ValueError): JacobianGuardProfile(name)

    def test_preflight_uses_same_profile_and_never_grants_offline_readiness(self):
        jacobian = self.kin.record(self.planned['q_target'])
        with self.assertRaises(ValueError):preflight.validate_profile_jacobian(jacobian)
        self.assertEqual(preflight.validate_profile_jacobian(jacobian, EXPERIMENTAL_PROFILE)[0], 6)
        output = io.StringIO()
        with patch.object(sys, 'argv', ['preflight', '--jacobian-guard-profile', EXPERIMENTAL_PROFILE]), \
                patch.object(preflight, 'live_checks', side_effect=AssertionError('No live checks')), \
                contextlib.redirect_stdout(output):
            preflight.main()
        result = json.JSONDecoder().raw_decode(output.getvalue())[0]
        self.assertEqual(result['jacobian_condition_max'], 17.)
        self.assertFalse(result['ready_for_execution'])
        self.assertFalse(result['ready_for_shadow'])
        self.assertFalse(result['command_published'])

    def test_actuator_refuses_mixed_incomplete_or_failed_evidence(self):
        sensor, _, planned, guards = self.results[EXPERIMENTAL_PROFILE]
        for mutation in ('profile', 'limit', 'sample', 'rank', 'depth', 'projection', 'joint', 'current', 'future'):
            p, g = copy.deepcopy(planned), copy.deepcopy(guards)
            if mutation == 'profile':p.pop('jacobian_guard_profile')
            elif mutation == 'limit':g['jacobian_condition_max'] = 15.
            elif mutation == 'sample':g['swept'].pop()
            elif mutation == 'rank':g['swept'][0]['jacobian_rank'] = 5
            elif mutation == 'depth':g['swept'][0]['minimum_depth_m'] = .159
            elif mutation == 'projection':g['swept'][0]['projection_guard'] = False
            elif mutation == 'joint':g['swept'][0]['joint_limits'] = False
            elif mutation == 'current':g['checks']['current_observation'] = False
            else:g['checks']['future_guard'] = False
            with self.subTest(mutation=mutation), self.assertRaises(RuntimeError):
                validate_execution_profile(sensor, p, g, False)
        validate_execution_profile(sensor, planned, guards, True)
        with self.assertRaises(RuntimeError):validate_execution_profile(self.sensor(DEFAULT_PROFILE), planned, guards, False)

    def test_one_target_budget_and_runner_provenance_are_preserved(self):
        harness = budget_tests.HardwareTargetBudgetTests(); harness.setUp(); self.addCleanup(harness.doCleanups)
        args = self.parsed_args(['--mode', 'execute', '--jacobian-guard-profile', EXPERIMENTAL_PROFILE])
        args.output = harness.root/'profile_run'
        with harness.dependencies():
            result = runner.run(args)
            self.assertEqual(runner.RealIO.call_args.kwargs['jacobian_guard_profile'], EXPERIMENTAL_PROFILE)
        self.assertEqual(len(harness.completed), 1)
        self.assertEqual(result['stop_reason'], 'hardware_test_target_budget')
        config = json.loads((args.output/'run_config.json').read_text())
        self.assertEqual(config['jacobian_condition_max'], 17.)
        self.assertEqual(config['baseline_jacobian_condition_max'], 15.)
        self.assertIn('sha256', config['jacobian_profile_source'])
        self.assertFalse(config['p2_blue_segmentation_v2'])

    def test_autonomous_zero_cap_continues_beyond_one_with_profile_provenance(self):
        harness = budget_tests.HardwareTargetBudgetTests(); harness.setUp(); self.addCleanup(harness.doCleanups)
        args = self.parsed_args(['--mode', 'execute', '--autonomous-execute', '--max-physical-targets', '0',
                                 '--jacobian-guard-profile', EXPERIMENTAL_PROFILE])
        args.output = harness.root/'autonomous_profile_run'
        with harness.dependencies() as execute:
            result = runner.run(args)
        self.assertEqual(len(harness.completed), 6)
        self.assertTrue(all(c.kwargs['autonomous_execute'] for c in execute.call_args_list))
        self.assertEqual(result['jacobian_condition_max'], 17.)
        self.assertEqual(result['baseline_jacobian_condition_max'], 15.)
        self.assertNotEqual(result['stop_reason'], 'hardware_test_target_budget')

    def test_autonomous_profile_still_stops_on_failed_hardware_guard(self):
        harness = budget_tests.HardwareTargetBudgetTests(); harness.setUp(); self.addCleanup(harness.doCleanups)
        harness.hardware_guard_passed = False
        args = self.parsed_args(['--mode', 'execute', '--autonomous-execute', '--max-physical-targets', '0',
                                 '--jacobian-guard-profile', EXPERIMENTAL_PROFILE])
        args.output = harness.root/'autonomous_guard_failure'
        with harness.dependencies(), self.assertRaisesRegex(RuntimeError, 'Physical interlock failed'):
            runner.run(args)
        self.assertEqual(harness.completed, [])


if __name__ == '__main__':
    unittest.main()
