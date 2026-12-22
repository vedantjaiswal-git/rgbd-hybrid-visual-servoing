"""Saved/synthetic red checks only; never construct physical hardware."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from phase3_real_robot.grasp import red_p0_sequence as red
from phase3_real_robot.grasp import blue_p0_sequence as blue


def measured_fixture():
    """Synthetic reviewed measurements; never evidence for a physical launch."""
    cfg = json.loads((red.ROOT/'phase3_real_robot/config/red_p0_grasp_measurements.json').read_text())
    cfg.update(camera_optical_to_lowest_tip_vertical_m=.15416789791206797,
               camera_optical_to_lowest_tip_source='Synthetic test only',
               operator_verified_vertical_finger_table_clearance=True)
    cfg['operator_confirmations'] = dict.fromkeys(red.CONFIRMATIONS, True)
    return cfg


def geometry_fixture():
    # Jaw EE -Y maps to base X; red long axis is base Y.
    ee = np.eye(4); ee[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    corners = [[-.025, -.075, 0.], [.025, -.075, 0.],
               [.025, .075, 0.], [-.025, .075, 0.]]
    return dict(base_T_ee=ee.tolist()), dict(corners_base_m=corners)


class RedProtocolTests(unittest.TestCase):
    def test_goal_and_profile_command_compatibility(self):
        from types import SimpleNamespace
        from phase3_real_robot.scripts.hybrid.run_real_frozen_A6_A7_A8 import validate_supervised_run
        cfg = red.positioning_configuration()
        validate_supervised_run(SimpleNamespace(**cfg))
        goal = json.loads(red.GOAL.read_text())
        self.assertEqual(goal['object_dimensions_m'], [.15, .05, .04])
        self.assertEqual(blue.source(red.GOAL)['sha256'], red.GOAL_SHA)
        cmd = red.positioning_command('/tmp/red_command_not_executed')
        for flag, value in [('--c2-object', 'red'), ('--a8-min-measured-depth-pct', '35.0'),
                            ('--a8-min-depth-fraction-pct', '35.0')]:
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        self.assertIn('--require-home', cmd)
        summary = dict(stop_reason='precision_pregrasp_converged', precision_operational_converged=True,
                       experiment_success=True, goal=dict(sha256=red.GOAL_SHA),
                       precision_operational_diagnostics=dict(passed=True, checks=dict(valid=True)))
        red.validate_precision(summary, cfg)
        for field, value in [('c2_object', 'green'), ('a8_min_measured_depth_pct', 20.),
                             ('goal_json', str(red.BASELINE/'wrong.json'))]:
            wrong = dict(cfg); wrong[field] = value
            with self.assertRaises(blue.NotReady): red.validate_precision(summary, wrong)

    def test_missing_measurements_and_each_confirmation_fail_closed(self):
        cfg = measured_fixture()
        self.assertEqual(red.configuration_errors(cfg), [])
        for key in red.CONFIRMATIONS:
            wrong = copy.deepcopy(cfg); wrong['operator_confirmations'][key] = False
            self.assertTrue(red.configuration_errors(wrong), key)
        for key, value in [('object', 'green'), ('object_dimensions_m', [.12, .05, .04]),
                           ('surface_fit_p95_limit_m', .006),
                           ('camera_optical_to_lowest_tip_vertical_m', None),
                           ('operator_authorized_experimental_descent', True)]:
            wrong = copy.deepcopy(cfg); wrong[key] = value
            self.assertIn(key, red.configuration_errors(wrong))
        cfg['gripper']['lift_max_closing_change_counts'] = 4
        self.assertIn('gripper.lift_max_closing_change_counts', red.configuration_errors(cfg))

    def test_short_axis_centred_aperture_and_physical_clearance(self):
        obs, fitted = geometry_fixture(); cfg = measured_fixture()
        result = red.grasp_geometry(obs, fitted, cfg)
        self.assertAlmostEqual(result['projected_jaw_span_m'], .05)
        self.assertNotIn('grasp_centre_lateral_error_m', result)
        # EE translation is not a calibrated grasp-centre measurement (green contract).
        moved = copy.deepcopy(obs); moved['base_T_ee'][0][3] = .02
        self.assertAlmostEqual(red.grasp_geometry(moved, fitted, cfg)['projected_jaw_span_m'], .05)
        for failure in ('long_axis', 'aperture', 'sweep', 'green_size'):
            o, f, c = copy.deepcopy(obs), copy.deepcopy(fitted), copy.deepcopy(cfg)
            if failure == 'long_axis': o['base_T_ee'] = np.eye(4).tolist()
            if failure == 'aperture': c['gripper_opening_m'] = .04
            if failure == 'sweep': c['operator_confirmations']['full_descent_lift_clearance'] = False
            if failure == 'green_size': f['corners_base_m'] = (np.array(f['corners_base_m'])*[1., .8, 1.]).tolist()
            with self.subTest(failure=failure), self.assertRaises(blue.NotReady):
                red.grasp_geometry(o, f, c)

    def test_saved_home_and_close_sensor_support_without_acquisition(self):
        archive = red.ROOT/'data/phase3_2026-10-07'
        for label, capture, extraction in [
            ('home', 'red_c2_home_baseline', 'red_c2_close_range/c2_production_validation/red_home'),
            ('close', 'red_c2_close_range', 'red_c2_close_range/c2_production_validation/red_close')]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder/'capture').mkdir(); (folder/'target_association').mkdir()
                shutil.copyfile(archive/capture/'capture/depth.npy', folder/'capture/depth.npy')
                shutil.copyfile(archive/extraction/'top_surface_mask.png', folder/'target_association/top_surface_mask.png')
                if label == 'home': self.assertEqual(red.measured_depth_support(folder), 1.)
                else:
                    with self.assertRaisesRegex(blue.NotReady, '35%'): red.measured_depth_support(folder)
                    with patch.object(red, 'prepare_plan') as shared:
                        plan = red.prepare_red_plan({}, folder, measured_fixture(), Mock())
                    self.assertFalse(plan['ready']); shared.assert_not_called()

    def test_shared_planner_is_used_without_core_duplication(self):
        with patch.object(red, 'measured_depth_support', return_value=1.), \
                patch.object(red, 'prepare_plan', return_value=dict(ready=True)) as shared:
            red.prepare_red_plan({}, Path('/unused'), measured_fixture(), Mock())
        self.assertEqual(shared.call_args.kwargs['perception_profile'], 'C2')
        self.assertIs(shared.call_args.kwargs['geometry_validator'], red.grasp_geometry)

    def test_synthetic_red_surface_uses_common_guarded_reverse_path(self):
        import cv2
        from phase3_real_robot.hybrid.tests.test_green_p0_grasp_sequence import green_observation
        from phase3_real_robot.hybrid.tests.test_blue_p0_grasp_sequence import FakeKin
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); obs = green_observation(folder, .22)
            mask = np.zeros((100, 100), np.uint8); mask[5:96, 35:66] = 255
            for name in ('top_surface_mask.png', 'selected_component_mask.png'):
                cv2.imwrite(str(folder/'target_association'/name), mask)
            np.save(folder/'capture/depth.npy', np.where(mask, 220, 0).astype(np.uint16))
            obs['coarse_state']['current_ordered_corners_uv'] = [[35, 5], [65, 5], [65, 95], [35, 95]]
            cfg = measured_fixture()
            plan = red.prepare_red_plan(obs, folder, cfg, FakeKin())
            self.assertTrue(plan['ready'], plan['blockers'])
            self.assertTrue(plan['lift']['reverses_descent'])
            self.assertEqual(plan['lift']['q_end'], plan['descent']['q_start'])
            self.assertAlmostEqual(plan['calculated_descent_m'], .22-.15416789791206797+.02)
            self.assertLessEqual(plan['descent']['peak_joint_speed_rad_s'], .018+1e-10)

    def test_cli_offline_ready_with_confirmation_and_execute_without_flag_blocks_hardware(self):
        from phase3_real_robot.scripts.grasp import run_red_p0_grasp as runner
        for mode in ('offline', 'execute-autonomous'):
            with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'RedHardware') as hw, \
                    patch.object(runner.subprocess, 'check_output', return_value='offline-test-provenance\n'):
                argv = ['runner', '--mode', mode, '--run-pregrasp', '--output', str(Path(tmp)/'trial')]
                if mode == 'offline': argv.append('--confirm-red-physical-setup')
                with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(runner.main(), 0 if mode == 'offline' else 2)
                result = json.loads((Path(tmp)/'trial/result.json').read_text())
                if mode == 'offline':
                    self.assertTrue(result['configuration_ready'], result['blockers'])
                    self.assertEqual(result['blockers'], [])
                hw.assert_not_called()


if __name__ == '__main__': unittest.main()
