"""Focused archived/synthetic counterfactuals; production guards remain untouched."""
import contextlib
import copy
import inspect
import io
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

from phase3_real_robot.hybrid.guards import observation_guards, validate_jacobian
from phase3_real_robot.hybrid.real_io import RealIO
from phase3_real_robot.hybrid import trajectory as production_trajectory
from phase3_real_robot.scripts.hybrid import run_real_frozen_A6_A7_A8 as runner
from phase3_real_robot.scripts.diagnostics import assess_p3_jacobian17_offline as experiment


class IsolatedAssessmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These boundaries must never be reached by the offline entrypoint.
        with patch.object(RealIO, '__init__', side_effect=AssertionError('RealIO initialization forbidden')), \
                patch.object(RealIO, '_init_ros', side_effect=AssertionError('ROS forbidden')), \
                patch.object(RealIO, 'capture', side_effect=AssertionError('Capture forbidden')), \
                patch.object(runner, 'run', side_effect=AssertionError('Runner forbidden')), \
                patch.object(production_trajectory, 'execute', side_effect=AssertionError('Motion forbidden')):
            cls.guards, cls.jacobians, cls.trajectory, cls.provenance = experiment.reproduce_archive()

    def assess(self, limit=15.0, guards=None, jacobians=None):
        return experiment.assess_samples(self.guards if guards is None else guards,
            self.jacobians if jacobians is None else jacobians, self.trajectory, limit)

    def test_baseline_default_and_explicit_experimental_provenance(self):
        self.assertEqual(inspect.signature(observation_guards).parameters['condition_max'].default, 15.0)
        self.assertEqual(experiment.AssessmentConfiguration().condition_max, 15.0)
        baseline, alternative = self.assess(), self.assess(17.0)
        self.assertFalse(baseline['experimental_threshold_requested'])
        self.assertTrue(alternative['experimental_threshold_requested'])
        self.assertEqual(alternative['assessment_condition_max'], 17.0)
        self.assertEqual(alternative['production_condition_max'], 15.0)
        self.assertFalse(alternative['physical_execution_authorized'])
        self.assertFalse(alternative['production_guard_passed'])

    def test_exact_archived_rejection_at15_and_offline_pass_at17(self):
        a, b = self.assess(), self.assess(17.0)
        self.assertEqual(self.provenance['selected_candidate'], 'S12_adaptive_y_minus30mm')
        self.assertEqual(self.provenance['conditioning_sequence_max_difference'], 0.0)
        self.assertEqual(a['sample_count'], 41)
        self.assertAlmostEqual(a['maximum_condition'], 16.161924323429073, places=12)
        self.assertEqual(a['rejected_samples'], 18)
        self.assertEqual(a['first_rejected_sample'], 23)
        self.assertFalse(a['offline_checks_passed'])
        self.assertEqual(b['rejected_samples'], 0)
        self.assertTrue(b['sampled_conditioning_pass'])
        self.assertTrue(b['offline_checks_passed'])
        self.assertTrue(b['rank6_throughout'])
        self.assertAlmostEqual(b['minimum_singular_value'], .12982579039443617, places=12)

    def test_rank_deficient_or_inconsistent_jacobians_still_rejected(self):
        for bad in (dict(matrix=np.diag([1., 1., 1., 1., 1., 0.]).tolist(), rank=5, condition_number=None),
                    dict(matrix=np.eye(6).tolist(), rank=6, condition_number=2.)):
            jacobians = copy.deepcopy(self.jacobians)
            jacobians[20] = bad
            result = self.assess(17., jacobians=jacobians)
            self.assertFalse(result['offline_checks_passed'])
            self.assertEqual(result['first_rejected_sample'], 20)

    def test_every_other_guard_remains_blocking(self):
        for key in self.guards['checks']:
            if key == 'sampled_jacobian':
                continue
            guards = copy.deepcopy(self.guards)
            guards['checks'][key] = False
            with self.subTest(key=key):
                self.assertFalse(self.assess(17., guards=guards)['offline_checks_passed'])
        for key, value in [('joint_limits', False), ('projection_guard', False),
                           ('minimum_depth_m', .159), ('image_margin_px', -1.)]:
            guards = copy.deepcopy(self.guards)
            guards['swept'][20][key] = value
            with self.subTest(sample_check=key):
                self.assertFalse(self.assess(17., guards=guards)['offline_checks_passed'])

    def test_missing_or_different_samples_fail_closed(self):
        guards = copy.deepcopy(self.guards)
        guards['swept'].pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.assess(17., guards=guards)
        guards = copy.deepcopy(self.guards)
        guards['swept'][10]['q'][0] += .001
        with self.assertRaisesRegex(ValueError, 'samples differ'):
            self.assess(17., guards=guards)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.assess(17., jacobians=self.jacobians[:-1])

    def test_configuration_cannot_set_other_limits(self):
        for value in (True, 16., 18., float('nan'), float('inf'), '17'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                experiment.AssessmentConfiguration(value)

    def test_baseline_unaffected_after_experimental_assessment(self):
        original = (runner.RealIO, RealIO.target_guards, observation_guards, validate_jacobian)
        self.assess(17.)
        self.assertEqual(original, (runner.RealIO, RealIO.target_guards, observation_guards, validate_jacobian))
        with self.assertRaises(ValueError):
            validate_jacobian(self.jacobians[-1], 15.)
        baseline = self.assess()
        self.assertEqual(baseline['rejected_samples'], 18)
        self.assertFalse(self.provenance['physical_execution_authorized'])
        self.assertTrue(self.provenance['archived_p2_blue_segmentation_v2'])
        self.assertFalse(self.provenance['perception_reexecuted'])
        self.assertFalse(experiment.AssessmentConfiguration(17.).provenance()['intended_p2_blue_segmentation_v2'])

    def test_cli_is_offline_only_and_requires_explicit_17(self):
        with patch.object(experiment, 'reproduce_archive', return_value=(
                self.guards, self.jacobians, self.trajectory, self.provenance)):
            for flags, limit in (([], 15.), (['--experimental-jacobian-condition-max', '17'], 17.)):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    experiment.main(flags)
                result = json.loads(output.getvalue())['assessment']
                self.assertEqual(result['assessment_condition_max'], limit)
                self.assertFalse(result['physical_execution_authorized'])
            for flags in (['--mode', 'execute'], ['--autonomous-execute'], ['--p2-blue-segmentation-v2']):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    experiment.main(flags)

    def test_production_runner_does_not_accept_or_inherit_experimental_option(self):
        argv = ['runner', '--output', '/tmp/not_executed_jacobian17', '--perception-profile', 'D4']
        with patch.object(sys, 'argv', argv), patch.object(runner, 'run') as run:
            runner.main()
            args = run.call_args.args[0]
            self.assertFalse(args.p2_blue_segmentation_v2)
            self.assertFalse(hasattr(args, 'experimental_jacobian_condition_max'))
        with patch.object(sys, 'argv', argv + ['--experimental-jacobian-condition-max', '17']), \
                patch.object(runner, 'run') as run, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            runner.main()
        run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
