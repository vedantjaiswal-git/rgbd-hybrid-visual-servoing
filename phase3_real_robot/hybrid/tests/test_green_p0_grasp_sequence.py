"""Green-only offline/synthetic tests; never construct live hardware."""
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from phase3_real_robot.grasp import blue_p0_sequence as blue
from phase3_real_robot.grasp import green_p0_sequence as green
from phase3_real_robot.hybrid.tests.test_blue_p0_grasp_sequence import (
    observation_fixture, FakeKin, FakeHardware, FakeGripper,
)


def confirmed_config():
    cfg = json.loads((green.ROOT/'phase3_real_robot/config/green_p0_grasp_measurements.json').read_text())
    cfg['operator_confirmations'] = dict.fromkeys(green.CONFIRMATIONS, True)
    cfg['operator_verified_vertical_finger_table_clearance'] = True
    return cfg


def green_observation(folder, depth):
    obs = observation_fixture(folder, depth)
    obs['perception_profile'] = 'C2'
    mask = np.zeros((100,100),np.uint8);mask[14:87,35:66] = 255
    cv2.imwrite(str(folder/'target_association/top_surface_mask.png'),mask)
    cv2.imwrite(str(folder/'target_association/selected_component_mask.png'),mask)
    np.save(folder/'capture/depth.npy',np.where(mask,round(depth*1000),0).astype(np.uint16))
    obs['coarse_state']['current_ordered_corners_uv'] = [[35,14],[65,14],[65,86],[35,86]]
    obs['intrinsics'].update(fx=600*depth,fy=600*depth)
    ee = np.array(obs['base_T_ee']);ee[:3,:3] = [[0,1,0],[0,0,-1],[-1,0,0]]
    obs['base_T_ee'] = ee.tolist()
    return obs


class GreenProtocolTests(unittest.TestCase):
    def test_G1_saved_fresh_frame_fails_same_shared_residual_guard_before_any_path(self):
        root=green.ROOT/'data/phase3_2026-11-10/G1_green_P0'
        folder=root/'fresh_observation/observation_000'
        obs=json.loads((folder/'observation.json').read_text())
        cfg=json.loads((root/'measurements_input.json').read_text())
        with patch.object(blue,'plan_vertical',side_effect=AssertionError('Invalid surface must not reach IK')) as planner:
            plan=green.prepare_green_plan(obs,folder,cfg,Mock())
            shared=blue.prepare_plan(obs,folder,cfg,Mock(),perception_profile='C2',
                                     config_validator=green.configuration_errors)
        planner.assert_not_called()
        for result in (plan,shared):
            self.assertFalse(result['ready'])
            self.assertEqual(result['blockers'],['Measured target-surface fit residual exceeds 5 mm software limit'])
            self.assertEqual(result['surface']['valid_pixels'],17315)
            self.assertAlmostEqual(result['surface']['orthogonal_residual_median_p95_m'][1],.005113534874253549)
        self.assertLess(plan['object_grasp_geometry']['short_axis_alignment_error_deg'],5.)
        self.assertEqual(plan['object_grasp_geometry']['object_dimensions_m'],[.12,.05,.04])

    def test_successful_blue_B1_B2_saved_geometry_and_descent_unchanged(self):
        from phase3_real_robot.scripts.grasp.run_blue_p0_grasp import OfflineHardware
        for name in ('B1_blue_P1_depth30_retry05','B2_blue_bottom_right_depth30'):
            root=green.ROOT/'data/phase3_2026-11-10'/name
            folder=root/'fresh_observation/observation_000'
            obs=json.loads((folder/'observation.json').read_text())
            cfg=json.loads((root/'measurements_input.json').read_text())
            saved=json.loads((root/'complete_plan.json').read_text())
            with self.subTest(run=name):
                plan=blue.prepare_plan(obs,folder,cfg,OfflineHardware(root/'precision_pregrasp').kin)
                self.assertTrue(plan['ready'],plan['blockers'])
                self.assertEqual(plan['surface']['valid_pixels'],saved['surface']['valid_pixels'])
                np.testing.assert_allclose(plan['surface']['orthogonal_residual_median_p95_m'],
                                           saved['surface']['orthogonal_residual_median_p95_m'],rtol=0,atol=1e-12)
                self.assertAlmostEqual(plan['calculated_descent_m'],saved['calculated_descent_m'])

    def test_shared_support_excludes_boundary_discontinuities_without_filling_depth(self):
        from phase3_real_robot.hybrid.tests.test_blue_p0_grasp_sequence import fixture_config
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);obs=observation_fixture(folder,.2)
            raw=np.load(folder/'capture/depth.npy')
            raw[20:23,20:80]=230;raw[77:80,20:80]=230
            raw[20:80,20:23]=230;raw[20:80,77:80]=230
            raw[::3,:]=0
            np.save(folder/'capture/depth.npy',raw)
            plan=blue.prepare_plan(obs,folder,fixture_config(),FakeKin())
            self.assertTrue(plan['ready'],plan['blockers'])
            self.assertLess(plan['surface']['valid_fraction'],.7)
            self.assertAlmostEqual(plan['surface']['median_optical_depth_m'],.2)

    def test_shared_guard_rejects_two_inconsistent_measured_surfaces(self):
        from phase3_real_robot.hybrid.tests.test_blue_p0_grasp_sequence import fixture_config
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);obs=observation_fixture(folder,.2)
            raw=np.load(folder/'capture/depth.npy');raw[20:80,20:80:2]=210
            obs['perception']['plane_info']['plane_d']=-.205
            np.save(folder/'capture/depth.npy',raw)
            plan=blue.prepare_plan(obs,folder,fixture_config(),FakeKin())
            self.assertFalse(plan['ready'])
            self.assertIn('fit residual',plan['blockers'][0])

    def test_green_hardware_selects_c2_and_green_dimensions_without_live_construction(self):
        from phase3_real_robot.hybrid import real_io, frozen_policy
        from phase3_real_robot.grasp import ur_safety
        with patch.object(real_io,'RealIO',return_value=SimpleNamespace(kin=Mock())) as io_constructor, \
                patch.object(frozen_policy,'make_stack',return_value=Mock()) as stack, \
                patch.object(ur_safety,'SafetyMonitor'):
            green.GreenHardware(SimpleNamespace(folder=Path('/tmp/mock_green_only')),confirmed_config())
        self.assertEqual(stack.call_args.args[1:],([.12,.05,.04],'C2'))
        self.assertEqual(io_constructor.call_args.kwargs['perception_profile'],'C2')
        self.assertEqual(io_constructor.call_args.kwargs['goal_path'],green.GOAL)
        self.assertEqual(io_constructor.call_args.kwargs['a6_prediction_mode'],'completed-c2-mask')

    def test_exact_trial04_profile_command_and_goal(self):
        from phase3_real_robot.scripts.hybrid.run_real_frozen_A6_A7_A8 import validate_supervised_run
        cfg = green.positioning_configuration()
        validate_supervised_run(SimpleNamespace(**cfg))
        green.validate_precision(json.loads((green.BASELINE/'summary.json').read_text()),cfg)
        cmd = green.positioning_command('/tmp/green_command_only')
        for key,value in [('--perception-profile','C2'),('--c2-object','green'),
                          ('--c2-execution-profile','c2-d4-optimized-precision-depth35-v4'),
                          ('--a8-min-measured-depth-pct','35.0'),('--a8-min-depth-fraction-pct','35.0')]:
            self.assertEqual(cmd[cmd.index(key)+1],value)
        self.assertNotIn('--a8-experimental-depth-40',cmd)
        self.assertIn('--require-home',cmd);self.assertIn('--autonomous-execute',cmd)
        self.assertEqual(blue.source(green.GOAL)['sha256'],green.GOAL_SHA)

    def test_wrong_green_goal_profile_depth_or_failed_precision_rejects(self):
        summary = json.loads((green.BASELINE/'summary.json').read_text())
        for field,value in [('perception_profile','D4'),('c2_object','red'),
                            ('a8_min_measured_depth_pct',30.),('a8_min_depth_fraction_pct',30.)]:
            cfg = green.positioning_configuration();cfg[field] = value
            with self.subTest(field=field),self.assertRaises(blue.NotReady):green.validate_precision(summary,cfg)
        summary['experiment_success'] = False
        with self.assertRaises(blue.NotReady):green.validate_precision(summary,green.positioning_configuration())

    def test_each_physical_prerequisite_and_green_dimensions_required(self):
        cfg = confirmed_config();self.assertEqual(green.configuration_errors(cfg),[])
        for key in green.CONFIRMATIONS:
            changed = copy.deepcopy(cfg);changed['operator_confirmations'][key] = False
            self.assertTrue(green.configuration_errors(changed))
        cfg['object_dimensions_m'] = [.08,.08,.04]
        self.assertIn('object_dimensions_m',green.configuration_errors(cfg))

    def test_fresh_depth_changes_descent_not_a_fixed_green_distance(self):
        distances=[]
        for depth in (.20,.22,.24):
            with tempfile.TemporaryDirectory() as tmp:
                obs=green_observation(Path(tmp),depth)
                plan=green.prepare_green_plan(obs,Path(tmp),confirmed_config(),FakeKin())
                self.assertTrue(plan['ready'],plan['blockers'])
                self.assertEqual(plan['object_grasp_geometry']['object_dimensions_m'],[.12,.05,.04])
                self.assertAlmostEqual(plan['object_grasp_geometry']['projected_jaw_span_m'],.05)
                self.assertAlmostEqual(plan['calculated_descent_m'],depth-.15416789791206797+.02)
                self.assertTrue(plan['lift']['reverses_descent'])
                distances.append(plan['calculated_descent_m'])
        self.assertAlmostEqual(distances[1]-distances[0],.02)

    def test_wrong_axis_bad_depth_and_missing_confirmation_cannot_plan(self):
        for failure in ('axis','depth','confirmation'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp);obs=green_observation(folder,.22);cfg=confirmed_config()
                if failure=='axis':
                    obs['base_T_ee']=np.eye(4).tolist()  # EE -Y now spans the long axis.
                elif failure=='depth':np.save(folder/'capture/depth.npy',np.zeros((100,100),np.uint16))
                else:cfg['operator_confirmations']['finger_table_clearance']=False
                plan=green.prepare_green_plan(obs,folder,cfg,FakeKin())
                self.assertFalse(plan['ready']);self.assertTrue(plan['blockers'])

    def test_saved_green_path_preview_uses_actual_c2_observation_and_existing_kinematics(self):
        from phase3_real_robot.scripts.grasp.run_blue_p0_grasp import OfflineHardware
        offline=OfflineHardware(green.BASELINE)
        plan=green.prepare_green_plan(offline.observation,offline.path.parent,confirmed_config(),offline.kin)
        self.assertTrue(plan['ready'],plan['blockers'])
        self.assertAlmostEqual(plan['calculated_descent_m'],.09137157796892924)
        self.assertLessEqual(plan['descent']['peak_joint_speed_rad_s'],.018+1e-10)
        self.assertLessEqual(plan['descent']['peak_jacobian_condition'],15.)
        self.assertFalse(plan.get('current_live_capture',False))

    def test_blue_default_protocol_remains_blue_and_accepts_successful_B1(self):
        p=green.ROOT/'data/phase3_2026-11-10/B1_blue_P1_depth30_retry05/precision_pregrasp'
        blue.validate_precision(json.loads((p/'summary.json').read_text()),json.loads((p/'run_config.json').read_text()))
        cmd=blue.baseline_command('/tmp/blue_command_only')
        self.assertEqual(cmd[cmd.index('--perception-profile')+1],'D4')
        self.assertEqual(cmd[cmd.index('--a8-min-measured-depth-pct')+1],'30.0')
        with tempfile.TemporaryDirectory() as tmp:
            obs=green_observation(Path(tmp),.22)
            plan=blue.prepare_plan(obs,Path(tmp),confirmed_config(),FakeKin())
            self.assertFalse(plan['ready'])

    def test_green_sequence_contact_required_and_failures_block_lift(self):
        for failure in (None,'capture','descent','contact'):
            hw=FakeHardware();g=FakeGripper()
            hw.summary=json.loads((green.BASELINE/'summary.json').read_text())
            hw.config=green.positioning_configuration()
            if failure=='capture':hw.capture_once=Mock(side_effect=blue.NotReady('invalid fresh capture'))
            if failure=='descent':hw.interrupt=True
            if failure=='contact':g.contact=False
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
                result=blue.run_sequence(hw,g,confirmed_config(),blue.Journal(Path(tmp)/'trial'),
                    lambda p,h,g:True,execute=True,clock=lambda:100.,precision_validator=green.validate_precision)
            self.assertEqual(result['lift_motion_completed'],failure is None)
            if failure is not None:self.assertNotIn('lift',hw.calls)
            if failure in ('capture','descent'):self.assertFalse(g.calls)

    def test_cli_without_confirmation_or_offline_never_constructs_hardware(self):
        from phase3_real_robot.scripts.grasp import run_green_p0_grasp as runner
        for mode in ('offline','execute-autonomous'):
            with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'GreenHardware') as hw, \
                    patch.object(sys,'argv',['runner','--mode',mode,'--run-pregrasp','--output',str(Path(tmp)/'trial')]), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(),0 if mode=='offline' else 2)
                hw.assert_not_called()


if __name__=='__main__':unittest.main()
