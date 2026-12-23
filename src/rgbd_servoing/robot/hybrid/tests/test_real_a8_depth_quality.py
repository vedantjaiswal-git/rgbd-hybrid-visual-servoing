"""Focused single-run quality-envelope and fail-closed adapter checks; no ROS."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from rgbd_servoing.robot.hybrid.frozen_source import ROOT, verify_sources
from rgbd_servoing.robot.hybrid.frozen_policy import MomentPolicy, make_stack
from rgbd_servoing.robot.hybrid.real_io import load_goal
from rgbd_servoing.robot.hybrid.real_a8_depth_profile import apply_depth_profile, validate_depth_profile
from rgbd_servoing.robot.hybrid.real_a8_depth_quality import measured_quality, PROPOSED_LIMITS, corner_depths_valid
from rgbd_servoing.robot.hybrid.terminal_logging import decision_text
from rgbd_servoing.robot.scripts.hybrid import position as runner
from rgbd_servoing.simulation.cube.utils import d4_edge_moment_ibvs as d4

RUN = ROOT/'data/phase3_2026-10-09/D4_completed_prediction_from_home_003'


def evidence(index):
    decision = json.loads((RUN/f'decision_{index:03d}/decision.json').read_text())
    state = copy.deepcopy(decision['state'])
    observation = json.loads(Path(decision['observation_path']).read_text())
    observation['mask'] = cv2.imread(state['mask_path'], 0)
    observation['depth_m'] = np.load(state['depth_path'], allow_pickle=False)
    state['mask'] = observation['mask'].copy()
    for key in ('actual_q', 'feature_error', 'interaction_matrix', 'current_feature_vector', 'desired_feature_vector'):
        state[key] = np.asarray(state[key])
    return decision, observation, state


class RealA8DepthQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decision, _, _ = evidence(54)
        cls.goal, cls.k, _, cls.desired, cls.quad = load_goal(ROOT/cls.decision['goal']['path'])
        cls.stack = make_stack(cls.k, cls.goal['object_dimensions_m'])

    def setUp(self):
        self.decision, self.observation, self.state = evidence(54)

    def quality(self):
        return measured_quality(self.observation, self.state, self.stack)

    def test_proposed_limits_are_exact_run003_empirical_extrema(self):
        metrics = []
        for index in range(25, 55):
            _, observation, state = evidence(index)
            result = measured_quality(observation, state, self.stack)
            self.assertTrue(result['passed'], (index, result['failed'], result['metrics']))
            metrics.append(result['metrics'])
        actual = dict(minimum_quadrant_valid_fraction=min(min(m['quadrant_valid_fractions']) for m in metrics),
            minimum_quadrant_valid_pixels=min(min(m['quadrant_valid_pixels']) for m in metrics),
            maximum_axial_residual_median_m=max(m['axial_residual_median_m'] for m in metrics),
            maximum_axial_residual_p95_m=max(m['axial_residual_p95_m'] for m in metrics),
            maximum_recorded_plane_residual_median_m=max(m['recorded_plane_residual_median_m'] for m in metrics),
            maximum_recorded_plane_residual_p95_m=max(m['recorded_plane_residual_p95_m'] for m in metrics))
        self.assertEqual(actual.keys(), PROPOSED_LIMITS.keys())
        for key, value in actual.items():
            self.assertAlmostEqual(value, PROPOSED_LIMITS[key], places=14)

    def test_final_measured_quality_pass_does_not_authorize_execution(self):
        result = self.quality()
        self.assertTrue(result['passed'])
        self.assertEqual(result['limits_status'], 'diagnostic_only_empirical_envelope')
        self.assertFalse(result['physical_execution_authorized'])
        self.assertFalse(result['reconstructed_depth_counted_as_measured'])
        self.assertAlmostEqual(result['metrics']['measured_depth_fraction'], .882597877418372)

    def test_independent_low_quadrant_support_is_diagnostic_only(self):
        run = ROOT/'data/phase3_2026-10-09/D4_35mm_left_autonomous_from_home_002'
        decision = json.loads((run/'decision_036/decision.json').read_text())
        self.state = decision['state']
        self.observation = json.loads(Path(decision['observation_path']).read_text())
        self.observation['mask'] = cv2.imread(self.state['mask_path'], 0)
        self.observation['depth_m'] = np.load(self.state['depth_path'], allow_pickle=False)
        self.state['mask'] = self.observation['mask'].copy()
        result = self.quality()
        self.assertFalse(result['diagnostics']['measured_depth_spatial_distribution'])
        self.assertNotIn('measured_depth_spatial_distribution', result['checks'])
        self.assertTrue(result['passed'])
        self.assertAlmostEqual(min(result['metrics']['quadrant_valid_fractions']), .5315768302493966)

    def test_empirical_plane_residuals_are_diagnostic_only(self):
        self.state['depth_fit']['inverse_depth_plane'][2] *= .8
        result = self.quality()
        self.assertFalse(result['diagnostics']['measured_plane_axial_residual'])
        self.assertNotIn('measured_plane_axial_residual', result['checks'])
        self.assertTrue(result['passed'])
        self.decision, self.observation, self.state = evidence(54)
        self.observation['perception']['plane_info']['plane_d'] += .02
        result = self.quality()
        self.assertFalse(result['diagnostics']['recorded_plane_measured_residual'])
        self.assertNotIn('recorded_plane_measured_residual', result['checks'])
        self.assertTrue(result['passed'])

    def test_invalid_rank_condition_or_nonfinite_actual_matrix_fails(self):
        for matrix in (np.zeros((4, 4)), np.diag([1., 1., 1., .001]), np.full((4, 4), np.nan)):
            self.state['interaction_matrix'] = matrix
            result = self.quality()
            self.assertFalse(result['checks']['finite_rank4_condition_below_frozen_limit'])
            self.assertFalse(result['passed'])

    def test_unmeasured_corner_cannot_claim_measured_depth(self):
        self.observation['coarse_state']['corner_depth_diagnostics'][0]['valid_pixel_count'] = 0
        self.assertFalse(self.quality()['checks']['corner_depth_provenance_valid'])

    def test_explicit_modeled_corner_is_verified_and_never_counts_as_measured(self):
        coarse = self.observation['coarse_state']; entry = coarse['corner_depth_diagnostics'][0]
        plane = self.observation['perception']['plane_info']
        normal = np.array([plane['plane_normal_'+a] for a in 'xyz']); offset = plane['plane_d']
        ray = np.array([(entry['sample_u']-self.k['cx'])/self.k['fx'],
                        (entry['sample_v']-self.k['cy'])/self.k['fy'], 1.])
        z = -offset/(ray @ normal)
        coarse['corner_depths_m'][0] = z
        entry.update(real_depth_recovery_method='recorded_top_surface_plane_ray_intersection',
            valid_pixel_count=0, plane_normal=normal.tolist(), plane_d=offset, raw_depth_m=z, final_depth_m=z)
        self.state['interaction_matrix'][-1] = np.asarray(d4.d4_orientation_interaction_row(
            np.array(coarse['current_ordered_corners_uv']), np.array(coarse['corner_depths_m']))).reshape(4)
        before = self.observation['depth_m'].copy()
        result = self.quality()
        self.assertTrue(result['checks']['corner_depth_provenance_valid'])
        self.assertTrue(result['checks']['corner_depths_match_d4_interaction'])
        self.assertEqual(result['metrics']['measured_depth_fraction'], self.state['depth_fit']['valid_fraction'])
        np.testing.assert_array_equal(before, self.observation['depth_m'])
        entry['plane_d'] += .01
        self.assertFalse(self.quality()['checks']['corner_depth_provenance_valid'])

    def test_corner_depth_and_d4_row_must_correspond(self):
        self.state['interaction_matrix'][-1, 0] += .001
        self.assertFalse(self.quality()['checks']['corner_depths_match_d4_interaction'])

    def test_missing_quality_inputs_fail_closed(self):
        del self.observation['depth_m']
        self.assertFalse(self.quality()['passed'])

    def local(self, mode='shadow'):
        local = MomentPolicy(self.stack, copy.deepcopy(self.desired), self.quad,
                             np.asarray(self.decision['current_q_rad']))
        local.observe_state = lambda observation: copy.deepcopy(self.state)
        apply_depth_profile(local, 'real-80-supervised', mode)
        return local

    def test_execute_profile_applies_80_to_both_gates(self):
        local = self.local(mode='execute')
        result = local.decide(self.observation, lambda *args: dict(q_target=np.asarray(self.decision['current_q_rad']),
            dq=np.zeros(6), max_abs_dq=0., rank=6, condition_number=5.8, clipping_ratio=1.), require_entry=True)
        self.assertGreater(result['state']['depth_fit']['valid_fraction'], .8)
        self.assertLess(result['state']['depth_fit']['valid_fraction'], .9)
        self.assertTrue(result['state']['safety']['depth_valid_fraction_at_least_0_90'])
        self.assertTrue(result['admission']['checks']['valid_depth_fraction'])
        self.assertTrue(result['admission']['admitted'])
        self.assertEqual(result['command']['gain'], .06)
        self.assertEqual(result['command']['damping'], .01)
        self.assertEqual(local.s.a8.FROZEN['max_joint_step_rad'], .008)

    def test_quality_failure_blocks_both_admission_and_command(self):
        self.state['interaction_matrix'] = np.zeros((4, 4))
        local = self.local()
        with patch.object(local.adapter, 'compute_moment_ibvs_command') as command:
            result = local.decide(self.observation, lambda *args: self.fail('Unsafe command mapped'), require_entry=True)
        self.assertFalse(result['state']['safety']['safety_ok'])
        self.assertFalse(result['admission']['admitted'])
        self.assertTrue(result['admission']['checks']['valid_depth_fraction'])
        self.assertEqual(result['stop_reason'], 'phase2_local_entry_rejected')
        command.assert_not_called()

    def test_quality_pass_preserves_other_gates_settings_and_terminal_logs(self):
        local = self.local()
        result = local.decide(self.observation, lambda *args: dict(q_target=np.asarray(self.decision['current_q_rad']),
            dq=np.zeros(6), max_abs_dq=0., rank=6, condition_number=5.8, clipping_ratio=1.), require_entry=True)
        self.assertTrue(result['admission']['admitted'])
        self.assertTrue(result['state']['real_a8_depth_quality']['passed'])
        self.assertEqual(result['command']['gain'], .06); self.assertEqual(result['command']['damping'], .01)
        self.assertEqual(local.s.a8.FROZEN['max_joint_step_rad'], .008)
        for key, value in self.decision['state']['safety'].items():
            if key not in ('depth_valid_fraction_at_least_0_90', 'safety_ok'):
                self.assertEqual(result['state']['safety'][key], value)
        text = decision_text(0, result, self.observation, self.desired, local.s.a8.FROZEN,
                             mode='shadow', depth_profile='real-80-supervised')
        self.assertIn('independent_depth_quality=PASS', text)
        self.assertIn('limits_status=diagnostic_only_empirical_envelope', text)
        self.assertIn('depth_diagnostics_only quadrants=', text)
        self.assertIn('physical_execution_authorized=False', text)

    def test_direct_runner_cannot_activate_reserved_profile_before_hardware_io(self):
        for autonomous in (False, True):
            args = SimpleNamespace(mode='execute', perception_profile='D4',
                a8_depth_profile='real-80-supervised', autonomous_execute=autonomous)
            with patch.object(runner, 'RealIO') as sensor, patch.object(runner, 'execute') as execute, \
                    patch.object(runner, 'verify_sources') as manifest:
                with self.assertRaises(ValueError):
                    runner.run(args)
                sensor.assert_not_called(); execute.assert_not_called(); manifest.assert_not_called()

    def test_reviewed_profile_allows_explicit_autonomy_only_in_execute_mode(self):
        self.assertTrue(self.quality()['passed'])
        self.assertEqual(validate_depth_profile('real-80-supervised', 'execute'), 'real-80-supervised')
        self.assertEqual(validate_depth_profile('real-80-supervised', 'execute', autonomous_execute=True), 'real-80-supervised')
        with self.assertRaisesRegex(ValueError, 'requires --mode execute'):
            validate_depth_profile('real-80-supervised', 'shadow', autonomous_execute=True)
        with self.assertRaisesRegex(ValueError, 'restricted to offline/shadow'):
            validate_depth_profile('real-80-shadow-only', 'execute')
        for autonomous in ([], ['--autonomous-execute']):
            with patch.object(sys, 'argv', ['runner', '--mode', 'execute', '--perception-profile', 'D4',
                '--output', '/tmp/unrun_real80_supervised', '--a8-depth-profile', 'real-80-supervised', *autonomous]), \
                    patch.object(runner, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit): runner.main()
                run.assert_not_called()
        verify_sources()


if __name__ == '__main__': unittest.main()
