"""Offline synthetic/mock-only tests. Fixture measurements are not robot settings."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import time
import sys
import socket
import threading
from unittest.mock import Mock, patch
from types import SimpleNamespace
import unittest
import contextlib
import io

import cv2
import numpy as np

from rgbd_servoing.robot.grasp.blue_p0_sequence import (
    BASELINE, Journal, NotReady, baseline_command, prepare_plan, run_sequence, validate_precision,
)
from rgbd_servoing.robot.grasp.robotiq_rtu import RtuGripper, crc16, decode_status, packet
from rgbd_servoing.robot.grasp.ur_safety import SafetyMonitor, check_safety, robot_mode


def fixture_config(depth=.2):
    cfg=json.loads((BASELINE.parents[2]/'src/rgbd_servoing/robot/config/blue_p0_grasp_measurements.json').read_text())
    cfg.update(camera_optical_to_lowest_tip_vertical_m=.14,
               camera_optical_to_lowest_tip_source='SYNTHETIC UNIT TEST ONLY; not a physical calibration')
    return cfg


def observation_fixture(folder, depth):
    (folder/'capture').mkdir()
    (folder/'target_association').mkdir()
    mask = np.zeros((100, 100), np.uint8); mask[20:80, 20:80] = 255
    raw = np.zeros_like(mask, dtype=np.uint16); raw[20:80, 20:80] = round(depth*1000)
    cv2.imwrite(str(folder/'target_association/top_surface_mask.png'), mask)
    cv2.imwrite(str(folder/'target_association/selected_component_mask.png'), mask)
    np.save(folder/'capture/depth.npy', raw)
    ee = np.eye(4); ee[2, 3] = .44
    camera = np.diag([1., -1., -1., 1.]); camera[2, 3] = .3
    return dict(intrinsics=dict(fx=59*depth/.08, fy=59*depth/.08, cx=50., cy=50., width=100, height=100),
        base_T_ee=ee.tolist(), base_T_camera=camera.tolist(), q=[.44, 0, 0, 0, 0, 0],
        stationary_capture=True, physical_observation_guards=dict(passed=True), perception_profile='D4',
        current_live_capture=True, capture_finished_monotonic=100.,
        capture_metadata=dict(depth_saved_type='transformed_depth_to_color'),
        coarse_state=dict(current_ordered_corners_uv=[[20, 20], [79, 20], [79, 79], [20, 79]]),
        perception=dict(plane_info=dict(plane_normal_x=0., plane_normal_y=0., plane_normal_z=1., plane_d=-depth, ransac_distance_threshold=.006)))


class FakeKin:
    lower, upper, velocity = np.full(6, -2.), np.full(6, 2.), np.ones(6)
    stack = SimpleNamespace(initializer=SimpleNamespace(
        matrix_to_quat_wxyz=lambda r: [1., 0., 0., 0.], rotation_error_deg=lambda a, b: 0.))
    def set_seed(self, q):
        self.seed = np.array(q)
    def compute_inverse_kinematics(self, *, target_position, target_orientation):
        q = self.seed.copy(); q[0] = target_position[2]
        return SimpleNamespace(joint_positions=q), True
    def record(self, q):
        pose = np.eye(4); pose[2, 3] = q[0]
        return dict(matrix=np.eye(6).tolist(), rank=6, condition_number=1., base_T_ee_link=pose.tolist())


class FakeHardware:
    def __init__(self):
        self.calls, self.q = [], [0.]*6
        self.interrupt = False
        self.ready, self.live = True, True
        self.summary = json.loads((BASELINE/'summary.json').read_text())
        self.config = json.loads((BASELINE/'run_config.json').read_text())
    def pregrasp(self):
        self.calls.append('pregrasp'); return self.summary, self.config
    def verify_pregrasp_current(self):
        self.calls.append('verify_precision')
    def capture_once(self):
        self.calls.append('capture'); return dict(capture_finished_monotonic=100., current_live_capture=self.live), Path('/mock')
    def prepare(self, observation, folder, cfg):
        self.calls.append('calculate')
        return dict(ready=self.ready, blockers=[] if self.ready else ['invalid geometry'], q_start=[0.]*6,
                    capture_finished_monotonic=100., descent=dict(q_start=[0.]*6, q_end=[.1]*6),
                    lift=dict(q_start=[.1]*6, q_end=[.2]*6), config=cfg)
    def verify_at(self, q):
        if self.q != q: raise NotReady('unexpected movement')
    def verify_lift_start(self, q):
        return self.verify_at(q)
    def execute_path(self, path, cfg, monitor, journal):
        stage = 'descent' if path['q_end'][0] == .1 else 'lift'
        self.calls.append(stage); monitor()
        if self.interrupt and stage == 'descent': raise KeyboardInterrupt('mock descent interruption')
        self.q = path['q_end']


class FakeGripper:
    def __init__(self):
        self.calls, self.contact, self.communication, self.fault = [], True, True, False
    def read_status(self):
        if not self.communication: raise NotReady('no communication')
        if self.fault: raise NotReady('gripper fault')
        return dict(gPO=0)
    def check_ready(self, status, cfg): pass
    def check_unchanged(self, current, initial):
        if current != initial: raise NotReady('changed gripper')
    def close_authorized(self, cfg, monitor, journal, **kwargs):
        self.calls.append('close'); monitor(); return dict(contact_confirmed=self.contact)
    def check_holding(self, status, cfg):
        if not self.contact: raise NotReady('contact lost')


class SequenceTests(unittest.TestCase):
    def attempt(self, hw=None, grip=None, authorize=lambda p,h,g: True, clock=lambda:100., execute=True):
        hw, grip = hw or FakeHardware(), grip or FakeGripper()
        with tempfile.TemporaryDirectory(prefix='blue_p0_sequence_') as tmp:
            result = run_sequence(hw, grip, {}, Journal(Path(tmp)/'trial'), authorize, execute=execute, clock=clock)
        return result, hw, grip

    def test_automatic_descent_close_lift_with_exactly_one_authorization_and_capture(self):
        approvals=[]
        r,h,g=self.attempt(authorize=lambda p,h,g: approvals.append(p['sha256']) or True)
        self.assertEqual(len(approvals),1); self.assertEqual(r['authorization_count'],1)
        self.assertEqual(h.calls.count('capture'),1); self.assertEqual(h.calls.count('calculate'),1)
        self.assertEqual(h.calls[-2:],['descent','lift']); self.assertEqual(g.calls,['close'])
        self.assertTrue(r['lift_motion_completed']); self.assertIsNone(r['success'])
        self.assertIsNone(r['object_visibly_lifted'])

    def test_rejected_or_interrupted_precision_blocks_capture(self):
        for field,value in [('stop_reason','hardware_or_observation_interruption'),('precision_operational_converged',False),('experiment_success',False)]:
            h=FakeHardware(); h.summary[field]=value
            r,h,g=self.attempt(h)
            self.assertFalse(r['precision_pregrasp_success']); self.assertNotIn('capture',h.calls); self.assertFalse(g.calls)

    def test_wrong_pregrasp_configuration_rejects(self):
        h=FakeHardware(); h.config['a8_min_measured_depth_pct']=20.
        r,h,g=self.attempt(h); self.assertNotIn('capture',h.calls)

    def test_no_authorization_for_invalid_geometry_or_gripper_failure(self):
        for failure in ('geometry','communication','fault'):
            h,g=FakeHardware(),FakeGripper(); approvals=[]
            if failure=='geometry':h.ready=False
            if failure=='communication':g.communication=False
            if failure=='fault':g.fault=True
            r,h,g=self.attempt(h,g,authorize=lambda *a: approvals.append(1) or True)
            self.assertFalse(approvals); self.assertNotIn('descent',h.calls); self.assertFalse(g.calls)

    def test_rejected_raw_gripper_status_is_preserved_in_evidence(self):
        hw,grip=FakeHardware(),FakeGripper()
        grip.read_status=Mock(return_value={'gFLT':11,'gACT':1,'gSTA':3})
        grip.check_ready=Mock(side_effect=NotReady('fault 11'))
        with tempfile.TemporaryDirectory() as tmp:
            journal=Journal(Path(tmp)/'trial')
            result=run_sequence(hw,grip,{},journal,Mock(),execute=False)
            self.assertFalse(result['plan_ready'])
            self.assertEqual(json.loads((journal.folder/'gripper_post_pregrasp_status.json').read_text())['gFLT'],11)
            self.assertEqual(json.loads((journal.folder/'complete_plan.json').read_text())['initial_gripper']['gFLT'],11)
            self.assertFalse(grip.calls)

    def test_denied_or_expired_authorization_prevents_descent(self):
        for authorize,clock in [(lambda *a:False,lambda:100.),(lambda *a:True,lambda:131.)]:
            r,h,g=self.attempt(authorize=authorize,clock=clock)
            self.assertNotIn('descent',h.calls); self.assertFalse(g.calls)

    def test_changed_plan_or_state_revokes_authorization(self):
        def changed(p,h,g):p['descent']['q_end']=[.3]*6;return True
        def moved(p,h,g):h.q=[.7]*6;return True
        for callback in (changed,moved):
            r,h,g=self.attempt(authorize=callback)
            self.assertNotIn('descent',h.calls); self.assertFalse(g.calls)

    def test_interrupted_descent_blocks_closure_and_lift(self):
        h=FakeHardware();h.interrupt=True
        r,h,g=self.attempt(h)
        self.assertFalse(g.calls); self.assertNotIn('lift',h.calls);self.assertFalse(r['descent_completed'])

    def test_failed_closure_blocks_lift(self):
        g=FakeGripper();g.contact=False
        r,h,g=self.attempt(grip=g)
        self.assertTrue(r['descent_completed']);self.assertNotIn('lift',h.calls)

    def test_preview_and_saved_observation_cannot_actuate(self):
        r,h,g=self.attempt(execute=False)
        self.assertNotIn('descent',h.calls);self.assertFalse(g.calls)
        h=FakeHardware();h.live=False
        r,h,g=self.attempt(h)
        self.assertNotIn('descent',h.calls);self.assertFalse(g.calls)

    def test_baseline_command_contains_original_goal_and_precision_flags(self):
        c=baseline_command('/tmp/not_executed_blue_p0')
        self.assertIn('--a8-precision-pregrasp-5',c);self.assertIn('--autonomous-execute',c)
        self.assertIn('0.25',c);self.assertIn('40.0',c)


class ValidatedPerceptionIntegrationTests(unittest.TestCase):
    def test_p0_p1_p4_saved_policy_and_perception_are_the_same(self):
        names=('2026-10-29_P0_blue_D4_optimized_repeat02_video',
               '2026-10-29_P1_left_blue_D4_optimized_trial02',
               '2026-10-29_P4_down_blue_D4_original_segmentation_trial07')
        baseline=json.loads((BASELINE/'run_config.json').read_text())
        base_observation=json.loads((BASELINE/'observations/observation_000/target_association/summary.json').read_text())
        for name in names:
            trial=BASELINE.parent/name
            cfg=json.loads((trial/'run_config.json').read_text())
            validate_precision(json.loads((trial/'summary.json').read_text()),cfg)
            self.assertFalse(cfg.get('p2_blue_segmentation_v2',False))
            for key in ('a6','a8','routing','deployment'):
                self.assertEqual(cfg['frozen_source_manifest']['sources'][key],baseline['frozen_source_manifest']['sources'][key])
            observation=json.loads((trial/'observations/observation_000/target_association/summary.json').read_text())
            self.assertEqual(observation['target_hsv_ranges'],base_observation['target_hsv_ranges'])
            self.assertEqual(observation['association_policy'],base_observation['association_policy'])
            self.assertEqual(observation['frozen_geometry'],base_observation['frozen_geometry'])
            self.assertEqual(observation['frozen_geometry']['ransac_distance_threshold_m'],.006)

    def test_pregrasp_invocation_retains_original_p0_settings_without_v2(self):
        cfg=json.loads((BASELINE/'run_config.json').read_text())
        cmd=baseline_command('/tmp/not_executed_perception_test')
        self.assertNotIn('--p2-blue-segmentation-v2',cmd)
        for key in ('controller','perception_profile','a6_prediction_mode','camera_acquisition',
                    'validation_projection','runtime_optimization_profile','a8_depth_profile',
                    'a8_gain_mode','a8_min_measured_depth_pct','a8_min_depth_fraction_pct',
                    'trajectory_speed_ceiling','trajectory_path_tolerance_profile'):
            self.assertEqual(cmd[cmd.index('--'+key.replace('_','-'))+1],str(cfg[key]))
        self.assertEqual(Path(cmd[cmd.index('--goal-json')+1]).resolve(),(BASELINE.parents[2]/cfg['goal_json']).resolve())

    def test_fresh_depth_io_explicitly_selects_original_segmentation(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        with tempfile.TemporaryDirectory() as tmp, \
             patch('rgbd_servoing.robot.hybrid.real_io.RealIO') as real_io, \
             patch('rgbd_servoing.robot.hybrid.frozen_policy.make_stack'), \
             patch('rgbd_servoing.robot.grasp.ur_safety.SafetyMonitor'):
            LiveHardware(Journal(Path(tmp)/'trial'),fixture_config())
            self.assertIs(real_io.call_args.kwargs['p2_blue_segmentation_v2'],False)
            self.assertEqual(real_io.call_args.kwargs['perception_profile'],'D4')
            self.assertEqual(real_io.call_args.kwargs['a6_prediction_mode'],'completed-d4-mask')


class FreshDepthCaptureTests(unittest.TestCase):
    def test_accepted_precision_with_fresh_residual_drift_reaches_dynamic_planning(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        fields=('generated_goal_centroid_error_px', 'absolute_relative_area_error',
                'absolute_d4_goal_relative_orientation_error_deg')
        for field,value in zip(fields,(5.1,.051,5.1)):
            for depth in (.2,.22):
                with self.subTest(field=field,depth=depth), tempfile.TemporaryDirectory() as tmp:
                    folder=Path(tmp);obs=observation_fixture(folder,depth)
                    obs['metric_dir']=folder
                    obs['coarse_state'].update(dict(zip(fields,(4.,.04,4.))))
                    obs['coarse_state'][field]=value
                    adapter=LiveHardware.__new__(LiveHardware)
                    adapter.io=Mock()
                    before=adapter.io._wait_for_stationary_capture.return_value
                    adapter.io._capture_once.return_value=obs
                    hw=FakeHardware();hw.capture_once=adapter.capture_once
                    hw.prepare=Mock(side_effect=lambda o,p,c:prepare_plan(o,p,c,FakeKin()))
                    gripper=FakeGripper();authorize=Mock()
                    journal=Journal(folder/'trial')
                    result=run_sequence(hw,gripper,fixture_config(),journal,authorize,execute=False)
                    self.assertTrue(result['precision_pregrasp_success'])
                    self.assertTrue(result['plan_ready'],result)
                    plan=json.loads((journal.folder/'complete_plan.json').read_text())
                    self.assertAlmostEqual(plan['calculated_descent_m'],depth-.14+.02)
                    adapter.io._wait_for_stationary_capture.assert_called_once()
                    adapter.io._capture_once.assert_called_once_with(before,stationarity_attempt=1)
                    hw.prepare.assert_called_once()
                    authorize.assert_not_called();self.assertFalse(gripper.calls)
                    self.assertNotIn('descent',hw.calls)

    def test_invalid_fresh_capture_still_blocks_planning(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        with tempfile.TemporaryDirectory() as tmp:
            adapter=LiveHardware.__new__(LiveHardware);adapter.io=Mock()
            adapter.io._capture_once.return_value={'physical_observation_guards':{'passed':False}}
            hw=FakeHardware();hw.capture_once=adapter.capture_once;hw.prepare=Mock()
            gripper=FakeGripper()
            result=run_sequence(hw,gripper,fixture_config(),Journal(Path(tmp)/'trial'),Mock(),execute=False)
            self.assertTrue(result['precision_pregrasp_success'])
            self.assertIn('Single fresh observation failed guards',result['error'])
            hw.prepare.assert_not_called();self.assertFalse(gripper.calls)


class PlanningTests(unittest.TestCase):
    def plan(self, depth=.2, mutate=lambda o,c:None, kin=None):
        with tempfile.TemporaryDirectory(prefix='blue_dynamic_depth_') as tmp:
            obs=observation_fixture(Path(tmp),depth);cfg=fixture_config(depth)
            mutate(obs,cfg)
            return prepare_plan(obs,Path(tmp),cfg,kin or FakeKin())

    def test_three_fresh_depths_produce_three_different_descents(self):
        values=[]
        for depth in (.200,.220,.240):
            p=self.plan(depth)
            self.assertTrue(p['ready'],p['blockers']);values.append(p['calculated_descent_m'])
        np.testing.assert_allclose(values,[.080,.100,.120],atol=1e-9)

    def test_required_setup_depth_and_descent_bounds_fail_closed(self):
        def reference(o,c): c['ruler_reference']='calibrated'  # Must not mislabel the ruler.
        def invalid(o,c): o['physical_observation_guards']['passed']=False
        def opening(o,c): c['gripper_opening_m']=.07
        def clearance(o,c): c['operator_verified_vertical_finger_table_clearance']=False
        def engagement(o,c): c['engagement_m']=float('nan')
        for change in (reference,invalid,opening,clearance,engagement):
            p=self.plan(mutate=change); self.assertFalse(p['ready']); self.assertTrue(p['blockers'])
        for depth in (.1,.3):
            p=self.plan(depth=depth); self.assertFalse(p['ready'])

    def test_lift_exactly_retraces_descent_and_ruler_is_explicit(self):
        p=self.plan(); self.assertTrue(p['ready'],p['blockers'])
        self.assertEqual(p['lift']['q_end'],p['descent']['q_start'])
        self.assertEqual([k['q'] for k in p['lift']['knots']],
                         [k['q'] for k in reversed(p['descent']['knots'])])
        self.assertEqual(p['lift']['knots'][0]['time_s'],0.)
        self.assertAlmostEqual(p['lift']['duration_s'],p['descent']['duration_s'])
        self.assertIn('Measured optical-frame',p['descent_reference'])
        self.assertAlmostEqual(p['nominal_fingertip_table_separation_m'],.02)

    def test_sparse_depth_and_outliers_pass_but_unsupported_depth_fails(self):
        for case in ('sparse','one_sided','outliers','zero','unrelated_background'):
            with tempfile.TemporaryDirectory(prefix='blue_depth_support_') as tmp:
                folder=Path(tmp); obs=observation_fixture(folder,.2)
                raw=np.load(folder/'capture/depth.npy')
                if case=='sparse': raw[np.arange(raw.shape[0])%4 != 0,:]=0
                if case=='one_sided': raw[:,:55]=0
                if case=='outliers': raw[20:80:2,20:80]+=30
                if case=='zero': raw[:]=0
                if case=='unrelated_background': raw[raw>0]=300
                np.save(folder/'capture/depth.npy',raw)
                p=prepare_plan(obs,folder,fixture_config(),FakeKin())
                self.assertEqual(p['ready'],case in ('sparse','outliers'),p['blockers'])
                if case=='sparse': self.assertLess(p['surface']['valid_fraction'],.4)

    def test_trial05_saved_fresh_depth_accepts_measured_ransac_support(self):
        root=BASELINE.parents[2]/'data/phase3_2026-11-06/blue_P0_first_grasp_simplified_05'
        folder=root/'fresh_observation/observation_000'
        observation=json.loads((folder/'observation.json').read_text())
        cfg=json.loads((root/'measurements_input.json').read_text())
        cfg.update(camera_optical_to_lowest_tip_vertical_m=.14,
                   camera_optical_to_lowest_tip_source='SYNTHETIC depth-only replay; not physical calibration')
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import OfflineHardware
        kin=OfflineHardware(root/'precision_pregrasp').kin  # Saved URDF/FK/IK only; no hardware.
        plan=prepare_plan(observation,folder,cfg,kin)
        self.assertTrue(plan['ready'],plan['blockers'])
        fitted=plan['surface']
        self.assertEqual(fitted['valid_pixels'],23183)
        self.assertGreater(fitted['ransac_vs_inverse_fit_depth_difference_median_p95_m'][1],.005)
        self.assertLess(fitted['orthogonal_residual_median_p95_m'][1],.005)
        self.assertAlmostEqual(fitted['median_optical_depth_m'],.212)
        self.assertTrue(fitted['ransac_comparison_is_diagnostic_only'])
        self.assertGreater(plan['calculated_descent_m'],0.)

    def test_waypoint_failure_is_not_endpoint_success(self):
        class BadKin(FakeKin):
            def compute_inverse_kinematics(self,**kw):return SimpleNamespace(joint_positions=np.zeros(6)),False
        p=self.plan(kin=BadKin());self.assertFalse(p['ready']);self.assertIn('Waypoint IK failure',p['blockers'][0])

    def test_execution_modules_contain_no_saved_depth_or_descent_literal(self):
        import ast
        root=Path(__file__).resolve().parents[2]/'grasp'
        for path in root.glob('*.py'):
            tree=ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,(int,float)):
                    self.assertNotIn(node.value,(215,95,.215,.095),str(path))


class Trial08RegressionTests(unittest.TestCase):
    root=BASELINE.parents[2]/'data/phase3_2026-11-06/blue_P0_first_grasp_simplified_08'

    def test_trial08_ruler_only_geometry_is_not_motion_ready(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import missing_inputs
        folder=self.root/'fresh_observation/observation_000'
        obs=json.loads((folder/'observation.json').read_text())
        estimates=[]
        for ruler in (.14,.15):
            cfg=json.loads((self.root/'measurements_input.json').read_text())
            cfg['lens_to_fingertip_vertical_m']=ruler
            errors=missing_inputs(cfg)
            self.assertTrue(any(e.startswith('camera_optical_to_lowest_tip_vertical_m') for e in errors))
            self.assertIn('camera_optical_to_lowest_tip_source',errors)
            kin=Mock();result=prepare_plan(obs,folder,cfg,kin)
            self.assertFalse(result['ready']);kin.set_seed.assert_not_called()
            estimates.append(result['conditional_ruler_descent_m'])
        self.assertAlmostEqual(estimates[0]-estimates[1],.01)
        self.assertAlmostEqual(estimates[1],.08282148369110114)

    def test_trial08_continuous_candidate_preserves_duration_speed_and_path_bounds(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import OfflineHardware
        from rgbd_servoing.robot.grasp.blue_p0_sequence import continuous_waypoints
        plan=json.loads((self.root/'complete_plan.json').read_text())
        path=continuous_waypoints(copy.deepcopy(plan['descent']),OfflineHardware(self.root/'precision_pregrasp').kin)
        self.assertEqual(path['duration_s'],plan['descent']['duration_s'])
        self.assertEqual([k['q'] for k in path['knots']],[k['q'] for k in plan['descent']['knots']])
        self.assertGreater(np.max(abs(np.array([k['velocities_rad_s'] for k in path['knots'][1:-1]]))),0.)
        np.testing.assert_allclose(path['knots'][0]['velocities_rad_s'],0.)
        np.testing.assert_allclose(path['knots'][-1]['velocities_rad_s'],0.)
        self.assertLessEqual(path['peak_joint_speed_rad_s'],.018+1e-10)
        self.assertLessEqual(path['peak_joint_acceleration_rad_s2'],1.+1e-10)
        self.assertLessEqual(path['sampled_maximum_lateral_error_m'],.005)

    def test_trial08_hold_reference_stays_fixed_with_one_closing_count_allowance(self):
        reference=json.loads((self.root/'closure_result.json').read_text())['evidence']
        cfg=fixture_config();g=RtuGripper(cfg['gripper'],transport=Transport([]));g.closed_contact=reference
        self.assertEqual(reference['status']['gPO'],98)
        g.check_holding(reference['status'],cfg)
        g.check_holding(dict(reference['status'],gPO=99),cfg)
        self.assertEqual(g.closed_contact['status']['gPO'],98)
        for position in (97,100,101):
            with self.assertRaisesRegex(NotReady,'post-closure gPO=98'):
                g.check_holding(dict(reference['status'],gPO=position),cfg)
        for change in ({'gOBJ':3},{'gFLT':11},{'gGTO':0}):
            with self.assertRaises(NotReady):g.check_holding(dict(reference['status'],**change),cfg)


class Transport:
    def __init__(self,replies):self.replies=list(replies);self.buffer=b'';self.requests=[]
    def reset_input_buffer(self):self.buffer=b''
    def write(self,data):self.requests.append(data);self.buffer=self.replies.pop(0);return len(data)
    def read(self,n):result,self.buffer=self.buffer[:n],self.buffer[n:];return result
    def close(self):pass


def reply_status(obj=3,pr=0,po=3,fault=0):
    data=bytes([1+8+48+(obj<<6),0,fault,pr,po,0])
    return packet(bytes([9,3,6])+data)


class GripperAndSafetyTests(unittest.TestCase):
    def test_crc_and_read_only_request(self):
        self.assertEqual(crc16(bytes.fromhex('01 03 00 00 00 0A')),bytes.fromhex('C5 CD'))
        t=Transport([reply_status()]);g=RtuGripper({},transport=t)
        self.assertEqual(g.read_status()['gOBJ'],3)
        self.assertEqual(t.requests[0][1],3)
        with self.assertRaises(NotReady):g._write(True,10,10)
        self.assertEqual(len(t.requests),1)

    def test_raw_open_and_holding_feedback_without_gap_calibration(self):
        cfg=fixture_config(); g=RtuGripper(cfg['gripper'],transport=Transport([]))
        status=decode_status(reply_status()[3:9]); g.check_ready(status,cfg)
        for field,value in (('gPO',4),('gPR',255),('gFLT',11),('gACT',0)):
            changed=dict(status); changed[field]=value
            with self.assertRaises(NotReady): g.check_ready(changed,cfg)
        contact=decode_status(reply_status(obj=2,pr=255,po=109)[3:9])
        g.closed_contact=dict(status=contact); g.check_holding(contact,cfg)
        g.check_holding(dict(contact,gPO=110),cfg)
        for field,value in (('gPO',108),('gPO',111),('gOBJ',3),('gFLT',11),('gGTO',0)):
            changed=dict(contact); changed[field]=value
            with self.assertRaises(NotReady): g.check_holding(changed,cfg)
        self.assertNotIn('opening_calibration',cfg['gripper'])

    def test_contact_at_commissioned_empty_endpoint_is_rejected(self):
        cfg=fixture_config(); ack=packet(bytes.fromhex('09 10 03 E8 00 03'))
        t=Transport([reply_status(),ack,reply_status(obj=2,pr=255,po=227),ack])
        g=RtuGripper(cfg['gripper'],allow_writes=True,transport=t,sleep=lambda _:None)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotReady): g.close_authorized(cfg,lambda:None,Journal(Path(tmp)/'trial'))
        self.assertEqual(t.requests[-1][7],1)

    def test_crc_corruption_fault_and_malformed_status_are_rejected(self):
        t=Transport([reply_status()[:-2]+b'\x00\x00']);g=RtuGripper({},transport=t)
        with self.assertRaises(NotReady):g.read_status()
        with self.assertRaises(NotReady):decode_status(b'\x00')
        with self.assertRaises(NotReady):g.healthy(dict(gACT=1,gSTA=3,gFLT=11))

    def test_contact_confirmation_and_no_empty_close_success(self):
        for contact in (True,False):
            cfg=fixture_config()
            ack=packet(bytes.fromhex('09 10 03 E8 00 03'))
            feedback=reply_status(obj=2 if contact else 3,pr=255,po=109 if contact else 255)
            t=Transport([reply_status(),ack]+([feedback]*80 if contact else [feedback,ack]))
            timer=[0.]
            g=RtuGripper(cfg['gripper'],allow_writes=True,transport=t,clock=lambda:timer[0],
                         sleep=lambda dt:timer.__setitem__(0,timer[0]+dt))
            with tempfile.TemporaryDirectory(prefix='gripper_test_') as tmp:
                journal=Journal(Path(tmp)/'trial')
                if contact:self.assertTrue(g.close_authorized(cfg,lambda:None,journal)['contact_confirmed'])
                else:
                    with self.assertRaises(NotReady):g.close_authorized(cfg,lambda:None,journal)
                    self.assertEqual(t.requests[-1][7],1) # rGTO=0: stop, no opening/reset.

    def test_protective_stop_and_stale_safety_feedback_fail_closed(self):
        payload=struct.pack('>Q',123)+bytes([1,1,1,0,0,1,0])
        sub=struct.pack('>I',len(payload)+5)+b'\x00'+payload
        frame=struct.pack('>I',len(sub)+5)+b'\x10'+sub
        mode=robot_mode(frame);mode['received_monotonic']=10.
        check_safety(mode,10.1)
        with self.assertRaises(NotReady):check_safety(mode,11.1)
        mode['protective_stop']=True
        with self.assertRaises(NotReady):check_safety(mode,10.1)

    def test_passive_safety_monitor_waits_for_first_packet_and_never_sends(self):
        payload=struct.pack('>Q',1)+bytes([1,1,1,0,0,1,0])
        sub=struct.pack('>I',len(payload)+5)+b'\x00'+payload
        frame=struct.pack('>I',len(sub)+5)+b'\x10'+sub
        class ReadOnlySocket:
            closed=False
            data=frame
            send=Mock(side_effect=AssertionError('Safety monitor must not send'))
            def settimeout(self,value):pass
            def recv(self,count):
                if self.data:
                    result,self.data=self.data,b'';return result
                time.sleep(.005)
                if self.closed:raise OSError('closed')
                raise socket.timeout()
            def close(self):self.closed=True
        transport=ReadOnlySocket()
        with patch('socket.create_connection',return_value=transport):
            monitor=SafetyMonitor('mock-robot')
            self.assertTrue(monitor.healthy()['connected'])
            monitor.close()
        transport.send.assert_not_called()


class ManualGripperStartupTests(unittest.TestCase):
    def make(self,replies):
        cfg=fixture_config();timer=[0.];transport=Transport(replies)
        gripper=RtuGripper(cfg['gripper'],allow_writes=True,transport=transport,
            clock=lambda:timer[0],sleep=lambda dt:timer.__setitem__(0,timer[0]+dt))
        return cfg,gripper,transport,timer

    def test_open_waits_for_fault_free_held_status_before_single_open_command(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        held=reply_status(obj=2,pr=255,po=108)
        fault=reply_status(obj=2,pr=255,po=108,fault=9)
        ack=packet(bytes.fromhex('09 10 03 E8 00 03'))
        cfg,g,t,_=self.make([fault,held,held,held,ack,reply_status()])
        log=Mock();status=operate('open',g,cfg,log)
        self.assertEqual((status['gFLT'],status['gPO'],status['gPR']),(0,3,0))
        self.assertEqual([r[1] for r in t.requests],[3,3,3,3,16,3])
        write=t.requests[4]
        self.assertEqual(write[7],9)  # Active + go; no reset/deactivation.
        self.assertEqual(write[10:13],bytes([0,30,25]))
        self.assertEqual([c.kwargs['status']['gFLT'] for c in log.call_args_list if c.args[0]=='GRIPPER_STARTUP_STATUS'],[9,0,0])
        before=list(t.requests);g.disconnect();self.assertEqual(t.requests,before)

    def test_persistent_startup_fault_or_genuine_fault_never_sends_movement(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        for fault in (9,11):
            for operation in ('open','close','hold'):
                with self.subTest(fault=fault,operation=operation):
                    cfg,g,t,timer=self.make([reply_status(obj=2,pr=255,po=108,fault=fault)]*25)
                    with self.assertRaises(NotReady):operate(operation,g,cfg,Mock())
                    self.assertTrue(all(r[1]==3 for r in t.requests))
                    self.assertLessEqual(timer[0],2.1)

    def test_inactive_fault_free_feedback_does_not_trigger_automatic_activation(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        inactive=packet(bytes([9,3,6,0,0,0,255,108,0]))
        cfg,g,t,_=self.make([inactive,inactive])
        with self.assertRaises(NotReady):operate('open',g,cfg,Mock())
        self.assertTrue(all(r[1]==3 for r in t.requests))

    def test_hold_recovers_connection_startup_without_release_or_reset(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        held=reply_status(obj=2,pr=255,po=108)
        cfg,g,t,_=self.make([reply_status(obj=2,pr=255,po=108,fault=9),held,held])
        status=operate('hold',g,cfg,Mock())
        self.assertEqual((status['gOBJ'],status['gPO']),(2,108))
        self.assertTrue(all(r[1]==3 for r in t.requests))

    def test_fault_returning_after_startup_still_prevents_open_command(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        held=reply_status(obj=2,pr=255,po=108)
        cfg,g,t,_=self.make([held,held,reply_status(obj=2,pr=255,po=108,fault=9)])
        with self.assertRaises(NotReady):operate('open',g,cfg,Mock())
        self.assertTrue(all(r[1]==3 for r in t.requests))


class PostClosureSettlingTests(unittest.TestCase):
    def test_green_four_closing_counts_keep_fixed_reference_and_other_guards(self):
        g,cfg,timer,_=self.setup_gripper()
        reference=decode_status(reply_status(obj=2,pr=255,po=148)[3:9])
        g.closed_contact=dict(status=reference)
        # The established default still rejects +2.
        with self.assertRaises(NotReady):
            g.check_holding(dict(reference,gPO=150),cfg)
        cfg['gripper']['lift_max_closing_change_counts']=4
        for position in (148,149,150,151,152,152,152):
            g.check_holding(dict(reference,gPO=position),cfg)
        self.assertEqual(g.closed_contact['status']['gPO'],148)
        for change in ({'gPO':147},{'gPO':153},{'gOBJ':0},{'gOBJ':3},{'gPR':0},
                       {'gGTO':0},{'gFLT':11},{'gACT':0},{'gSTA':0}):
            with self.subTest(change=change),self.assertRaises(NotReady):
                g.check_holding(dict(reference,**change),cfg)
        for invalid in (True,0,5,4.0,'4',None):
            cfg['gripper']['lift_max_closing_change_counts']=invalid
            with self.subTest(allowance=invalid),self.assertRaises(NotReady):
                g.check_holding(reference,cfg)

    def test_saved_green_retry02_four_counts_accept_recorded_three(self):
        root=BASELINE.parents[2]/'data/phase3_2026-11-10/G1_green_P0_retry02'
        g,cfg,timer,_=self.setup_gripper()
        g.closed_contact=json.loads((root/'closure_result.json').read_text())['evidence']
        cfg['gripper']['lift_max_closing_change_counts']=4
        events=[json.loads(row) for row in (root/'events.jsonl').read_text().splitlines()]
        start=next(e['wall_time'] for e in events if e['state']=='EXECUTE_BOUNDED_LIFT')
        statuses=[e['status'] for e in events if e['wall_time']>=start
                  and e['state']=='GRIPPER_PERSISTENT_STATUS']
        self.assertEqual([s['gPO'] for s in statuses],[148,148,148,149,150,151,151,151])
        for status in statuses:
            g.check_holding(status,cfg)
        self.assertEqual(g.closed_contact['status']['gPO'],148)

    def test_retry04_one_count_closing_change_does_not_ratchet_reference(self):
        g,cfg,timer,_=self.setup_gripper()
        reference=decode_status(reply_status(obj=2,pr=255,po=107)[3:9])
        g.closed_contact=dict(status=reference)
        for position in (107,108,108,108,108):
            g.check_holding(dict(reference,gPO=position),cfg)
        self.assertEqual(g.closed_contact['status']['gPO'],107)
        for change in ({'gPO':106},{'gPO':109},{'gOBJ':0},{'gOBJ':3},{'gPR':0},
                       {'gGTO':0},{'gFLT':11},{'gACT':0},{'gSTA':0}):
            with self.subTest(change=change),self.assertRaises(NotReady):
                g.check_holding(dict(reference,**change),cfg)

    def test_close_and_contact_settling_use_position_monitor_only(self):
        g,cfg,timer,reference=self.setup_gripper();g.allow_writes=True
        g.read_status=Mock(side_effect=[decode_status(reply_status()[3:9]),reference,reference])
        g._write=Mock();normal=Mock();contact=Mock(return_value=True)
        def settle(status, monitor, journal, deadline):
            normal.assert_not_called()
            self.assertEqual(contact.call_count,3)
            self.assertTrue(monitor())
            self.assertEqual(contact.call_count,4)
            self.assertEqual(contact.call_args.args,(deadline,))
            return dict(contact_confirmed=True)
        g._settle_contact=Mock(side_effect=settle)
        self.assertTrue(g.close_authorized(cfg,normal,Mock(),contact_monitor=contact)['contact_confirmed'])

    def test_pending_arm_recheck_delays_contact_confirmation_without_skipping_gripper_checks(self):
        g,cfg,timer,reference=self.setup_gripper()
        g.read_status=Mock(return_value=reference)
        result=g._settle_contact(reference,lambda:not (1.9 <= timer[0] < 2.3),Mock(),5.)
        self.assertTrue(result['contact_confirmed'])
        self.assertGreaterEqual(timer[0],2.3)
        self.assertGreater(g.read_status.call_count,40)
        g,cfg,timer,reference=self.setup_gripper()
        g.read_status=Mock(return_value=dict(reference,gFLT=11))
        with self.assertRaises(NotReady):g._settle_contact(reference,lambda:False,Mock(),5.)
        g.read_status.assert_called_once()

    def test_pending_arm_cannot_confirm_contact_or_extend_closure_deadline(self):
        g,cfg,timer,reference=self.setup_gripper()
        g.read_status=Mock(return_value=reference)
        with self.assertRaisesRegex(NotReady,'existing closure timeout'):
            g._settle_contact(reference,lambda:False,Mock(),2.5)
        self.assertLessEqual(timer[0],2.55)

    def setup_gripper(self):
        cfg=fixture_config();timer=[0.]
        g=RtuGripper(cfg['gripper'],transport=Transport([]),clock=lambda:timer[0],
                     sleep=lambda dt:timer.__setitem__(0,timer[0]+dt))
        reference=decode_status(reply_status(obj=2,pr=255,po=98)[3:9])
        g.closed_contact={'status':dict(reference)}
        return g,cfg,timer,reference

    def test_trial08_saved_feedback_settles_before_lift_and_reference_then_stays_fixed(self):
        root=Trial08RegressionTests.root
        reference=json.loads((root/'closure_result.json').read_text())['evidence']['status']
        rows=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
        statuses=[r['status'] for r in rows if r['state']=='GRIPPER_PERSISTENT_STATUS'
                  and r['status']['received_monotonic']>reference['received_monotonic']]
        g,cfg,timer,_=self.setup_gripper();start=reference['received_monotonic'];timer[0]=start
        index=[0]
        def read():
            status=statuses[index[0]];index[0]+=1;timer[0]=status['received_monotonic'];return status
        g.read_status=Mock(side_effect=read);monitor=Mock();journal=Mock()
        result=g._settle_contact(reference,monitor,journal,start+3.)
        self.assertTrue(result['contact_confirmed'])
        self.assertEqual(g.closed_contact['initial_contact_status']['gPO'],98)
        self.assertEqual(g.closed_contact['status']['gPO'],101)
        self.assertGreaterEqual(g.closed_contact['settling_duration_s'],2.)
        self.assertLess(g.closed_contact['settling_duration_s'],3.)
        g.check_holding(g.closed_contact['status'],cfg)
        g.check_holding(dict(g.closed_contact['status'],gPO=102),cfg)
        with self.assertRaises(NotReady):g.check_holding(dict(g.closed_contact['status'],gPO=103),cfg)
        with self.assertRaises(NotReady):g.check_holding(dict(g.closed_contact['status'],gPO=100),cfg)
        self.assertEqual(g.closed_contact['status']['gPO'],101)
        self.assertFalse(g.transport.requests)  # Settling only reads; no activation/release.
        self.assertGreater(monitor.call_count,1)

    def test_opening_excessive_closing_fault_and_contact_loss_abort_settling(self):
        cases=({'gPO':97},{'gPO':102},{'gFLT':11},{'gOBJ':3},{'gOBJ':0},{'gPR':0},{'gGTO':0})
        for change in cases:
            with self.subTest(change=change):
                g,cfg,timer,reference=self.setup_gripper()
                g.read_status=Mock(return_value=dict(reference,**change))
                with self.assertRaises(NotReady):g._settle_contact(reference,Mock(),Mock(),5.)
                self.assertEqual(g.closed_contact['status']['gPO'],98)
        g,cfg,timer,reference=self.setup_gripper()
        g.read_status=Mock(side_effect=[dict(reference,gPO=100),dict(reference,gPO=99)])
        with self.assertRaises(NotReady):g._settle_contact(reference,Mock(),Mock(),5.)

    def test_settling_does_not_extend_remaining_closure_timeout(self):
        g,cfg,timer,reference=self.setup_gripper();g.read_status=Mock(return_value=reference)
        with self.assertRaisesRegex(NotReady,'existing closure timeout'):
            g._settle_contact(reference,Mock(),Mock(),1.)
        self.assertLessEqual(timer[0],1.05)
        self.assertEqual(g.closed_contact['status']['gPO'],98)

    def test_arm_monitor_fault_prevents_postclosure_settling(self):
        g,cfg,timer,reference=self.setup_gripper();g.read_status=Mock()
        with self.assertRaisesRegex(NotReady,'arm moved'):
            g._settle_contact(reference,Mock(side_effect=NotReady('arm moved')),Mock(),5.)
        g.read_status.assert_not_called()


class GripperLifecycleTests(unittest.TestCase):
    def model(self, *, active=True, fault=0):
        class Model(Transport):
            def __init__(self):
                super().__init__([])
                self.status=dict(gACT=int(active),gSTA=3 if active else 0,gGTO=1 if active else 0,
                                 gOBJ=3,gPR=0,gPO=3,gFLT=fault,gCU=0)
            def write(self,data):
                self.requests.append(data)
                if data[1] == 3:
                    r=self.status
                    body=bytes([r['gACT']+(r['gGTO']<<3)+(r['gSTA']<<4)+(r['gOBJ']<<6),0,r['gFLT'],r['gPR'],r['gPO'],0])
                    self.buffer=packet(bytes([9,3,6])+body)
                else:
                    action,position=data[7],data[10]
                    self.status.update(gACT=action&1,gSTA=3 if action&1 else 0,gGTO=(action>>3)&1,gPR=position,
                                       gPO=109 if position else 3,gOBJ=2 if position else 3)
                    self.buffer=packet(bytes.fromhex('09 10 03 E8 00 03'))
                return len(data)
        t=Model();cfg=fixture_config();timer=[0.]
        g=RtuGripper(cfg['gripper'],allow_writes=True,transport=t,
                     clock=lambda:timer[0],sleep=lambda dt:timer.__setitem__(0,timer[0]+dt))
        return g,t,cfg,timer

    def test_rst_activation_and_open_complete_before_pregrasp(self):
        g,t,cfg,timer=self.model(active=False)
        with tempfile.TemporaryDirectory() as tmp:
            status=g.prepare_for_pregrasp(cfg,Journal(Path(tmp)/'trial'))
        writes=[r for r in t.requests if r[1]==16]
        self.assertEqual([r[7] for r in writes],[0,1,9])
        self.assertEqual(writes[-1][10:13],bytes([0,30,25]))
        self.assertGreaterEqual(timer[0],3.)
        self.assertEqual((status['gACT'],status['gSTA'],status['gFLT'],status['gPO']),(1,3,0,3))

    def test_active_open_startup_does_not_reset_or_move_and_major_fault_prevents_initialization(self):
        for fault in (0,11):
            g,t,cfg,_=self.model(fault=fault)
            with tempfile.TemporaryDirectory() as tmp:
                journal=Journal(Path(tmp)/'trial')
                if fault:
                    with self.assertRaises(NotReady):g.prepare_for_pregrasp(cfg,journal)
                else:g.prepare_for_pregrasp(cfg,journal)
            self.assertFalse([r for r in t.requests if r[1]==16])

    def test_existing_contact_is_never_automatically_opened_or_reset(self):
        g,t,cfg,_=self.model();t.status.update(gOBJ=2,gPR=255,gPO=109)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotReady):g.prepare_for_pregrasp(cfg,Journal(Path(tmp)/'trial'))
        self.assertFalse([r for r in t.requests if r[1]==16])

    def test_persistent_status_polling_shares_connection_and_disconnect_never_actuates(self):
        g,t,cfg,_=self.model();received=threading.Event();logs=[]
        def log(event,**data):
            logs.append(event);received.set()
        failed=Mock();g.start_monitor(log,failed)
        try:
            self.assertTrue(received.wait(1.))
            for _ in range(5):g.read_status()
        finally:g.disconnect()
        self.assertIn('GRIPPER_PERSISTENT_STATUS',logs);failed.assert_not_called()
        self.assertTrue(all(r[1]==3 for r in t.requests))
        self.assertFalse(g._monitor_thread.is_alive())

    def test_persistent_fault_is_logged_latched_and_interrupts_supervision(self):
        g,t,cfg,_=self.model();failed=threading.Event();log=Mock()
        g.start_monitor(log,failed.set);t.status['gFLT']=11
        try:
            self.assertTrue(failed.wait(1.))
            self.assertIn("'gFLT': 11",g.monitor_error)
            with self.assertRaises(NotReady):g.read_status()
            self.assertEqual(log.call_args.kwargs['status']['gFLT'],11)
        finally:g.disconnect()
        self.assertTrue(all(r[1]==3 for r in t.requests))

    def test_manual_status_hold_activate_open_close_use_verified_adapter_without_release_on_disconnect(self):
        from rgbd_servoing.robot.scripts.grasp.control_gripper import operate
        for operation in ('status','hold','activate','open','close'):
            g,t,cfg,_=self.model();result=operate(operation,g,cfg,Mock())
            before=list(t.requests);g.disconnect();self.assertEqual(t.requests,before)
            writes=[r for r in t.requests if r[1]==16]
            if operation in ('status','hold','activate'):self.assertFalse(writes)
            else:
                self.assertEqual(len(writes),1)
                self.assertEqual(writes[0][7],9)
                self.assertEqual(writes[0][10:13],bytes([0 if operation=='open' else 255,30,25]))
            self.assertEqual(result['gFLT'],0)
        g,t,cfg,_=self.model(fault=11)
        self.assertEqual(operate('status',g,cfg,Mock())['gFLT'],11)
        self.assertFalse([r for r in t.requests if r[1]==16])

    def cli(self, *, startup_failure=False, lifted=False):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import main
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        order=[];hw=Mock();g=Mock();g.monitor_error=None
        g.prepare_for_pregrasp.side_effect=lambda *a:order.append('initialize_open')
        if startup_failure:g.prepare_for_pregrasp.side_effect=NotReady('mock startup failure')
        g.start_monitor.side_effect=lambda *a:order.append('start_status_monitor')
        g.disconnect.side_effect=lambda:order.append('disconnect_without_release')
        def sequence(h,grip,cfg,journal,authorize,execute):
            order.append('pregrasp_and_sequence')
            self.assertEqual(order[:2],['initialize_open','start_status_monitor'])
            if lifted:journal.save('complete_plan.json',{'lift':{'q_end':[.2]*6}})
            return dict(classification='FAILED_OR_INTERRUPTED' if not lifted else 'LIFT_MOTION_WITH_CONTACT_EVIDENCE_VIDEO_REVIEW_REQUIRED',
                        lift_motion_completed=lifted)
        if lifted:hw.verify_at.side_effect=[None,KeyboardInterrupt('operator stops hold monitor')]
        with tempfile.TemporaryDirectory() as tmp, \
             patch('rgbd_servoing.robot.grasp.live_hardware.LiveHardware',return_value=hw), \
             patch('rgbd_servoing.robot.grasp.robotiq_rtu.RtuGripper',return_value=g), \
             patch('rgbd_servoing.robot.scripts.grasp.grasp_blue.run_sequence',side_effect=sequence) as run, \
             patch.object(sys.stdin,'isatty',return_value=True), \
             patch.object(sys,'argv',['runner','--mode','execute','--run-pregrasp','--measurements',str(Path(tmp)/'synthetic_measurements.json'),'--output',str(Path(tmp)/'trial')]), \
             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            (Path(tmp)/'synthetic_measurements.json').write_text(json.dumps(fixture_config()))
            code=main()
            if startup_failure:run.assert_not_called()
        return code,order,g,hw

    def test_cli_initializes_before_pregrasp_and_failed_startup_prevents_sequence(self):
        code,order,g,hw=self.cli()
        self.assertEqual(order,['initialize_open','start_status_monitor','pregrasp_and_sequence','disconnect_without_release'])
        code,order,g,hw=self.cli(startup_failure=True)
        self.assertEqual(code,2);self.assertEqual(order,['disconnect_without_release'])
        g.start_monitor.assert_not_called()

    def test_lift_retained_until_deliberate_monitor_exit_without_open_reset_or_home(self):
        code,order,g,hw=self.cli(lifted=True)
        self.assertEqual(code,0)
        g.check_holding.assert_not_called()  # Ctrl-C at the first retained-pose check.
        self.assertEqual(hw.verify_at.call_args.args[0],[.2]*6)
        self.assertEqual([c[0] for c in g.method_calls],['prepare_for_pregrasp','start_monitor','disconnect'])
        hw.execute_path.assert_not_called()


class ContactPositionVerificationTests(unittest.TestCase):
    def test_pre_lift_skips_only_velocity_and_requires_new_feedback_and_position(self):
        hw,timer,check=self.hardware()
        self.assertTrue(check(.014956313))
        # The contact message cannot be reused as pre-lift evidence.
        with patch('time.monotonic',return_value=timer[0]):
            with self.assertRaisesRegex(NotReady,'Stale/repeated pre-lift'):hw.verify_lift_start(np.zeros(6))
            state=dict(stamp_ros_nanoseconds=100200000000,positions_rad=[0.]*6)
            hw.state=lambda:(state,np.zeros(6),np.array([0,0,0,.014956313,0,0]))
            hw.verify_lift_start(np.zeros(6))
            with self.assertRaisesRegex(NotReady,'limit 0.002'):hw.verify_at(np.zeros(6))
            with self.assertRaisesRegex(NotReady,'Stale/repeated pre-lift'):hw.verify_lift_start(np.zeros(6))
            hw._settled_state=None
            with self.assertRaisesRegex(NotReady,'passed post-descent settling'):hw.verify_lift_start(np.zeros(6))

    def hardware(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        hw=LiveHardware.__new__(LiveHardware);timer=[100.];stamp=[100000000000]
        hw.io=SimpleNamespace(home=np.ones(6),verify_execution_contract=Mock())
        hw.safety=Mock();hw.journal=Mock()
        hw._settled_state=dict(target=np.zeros(6),lower=np.zeros(6),upper=np.zeros(6),
                               finished_monotonic=100.,stage='post_descent')
        def check(speed, *, dt=.1, position=0., repeated=False):
            timer[0]+=dt
            if not repeated:stamp[0]+=int(dt*1e9)
            state=dict(stamp_ros_nanoseconds=stamp[0],positions_rad=[position]*6)
            hw.state=lambda **kwargs:(state,np.full(6,position),np.array([0,0,0,speed,0,0]))
            with patch('time.monotonic',side_effect=lambda:timer[0]):
                return hw.verify_contact_at(np.zeros(6),105.)
        return hw,timer,check

    def test_contact_has_no_velocity_veto_but_keeps_position_checks(self):
        hw,timer,check=self.hardware()
        self.assertTrue(check(.000118))
        self.assertTrue(check(-.006807040,position=.00006))
        self.assertTrue(check(.014956313,position=.00006))
        self.assertTrue(check(.0001,position=.00006))
        self.assertFalse(hw.journal.event.call_args.kwargs['instantaneous_velocity_check_applied'])

    def test_position_drift_rejects_even_with_zero_reported_velocity(self):
        hw,timer,check=self.hardware();self.assertTrue(check(0.,position=.0008))
        with self.assertRaises(NotReady):check(0.,position=.001001)

    def test_repeated_feedback_and_excessive_displacement_reject_immediately(self):
        for failure in ('repeat','displacement'):
            hw,timer,check=self.hardware();self.assertTrue(check(.006807040))
            with self.subTest(failure=failure),self.assertRaises(NotReady):
                check(.0001,repeated=failure=='repeat',position=.001001 if failure=='displacement' else 0.)

    def test_closure_deadline_and_failed_or_expired_settling_reject(self):
        hw,timer,check=self.hardware();self.assertTrue(check(.006807040))
        with self.assertRaisesRegex(NotReady,'deadline expired'):check(.0001,dt=5.)
        for invalid in (None,dict(target=np.zeros(6),stage='before_descent',finished_monotonic=100.),
                        dict(target=np.zeros(6),stage='post_descent',finished_monotonic=0.)):
            hw,timer,check=self.hardware();hw._settled_state=invalid
            with self.assertRaisesRegex(NotReady,'passed post-descent settling'):check(.0001)

    def test_state_and_safety_failures_are_not_retried(self):
        from rgbd_servoing.robot.hybrid.real_io import SettlingFreshnessError
        for failure in (SettlingFreshnessError('stale feedback'),NotReady('safety fault')):
            hw,timer,check=self.hardware()
            hw.verify_at=Mock(side_effect=failure)
            with self.assertRaises(type(failure)):check(.006807040)
            hw.verify_at.assert_called_once()

    def test_feedback_wait_cannot_extend_closure_deadline(self):
        hw,timer,check=self.hardware();self.assertTrue(check(.006807040))
        timer[0]=104.9
        hw.state=Mock(side_effect=NotReady('feedback unavailable'))
        with patch('time.monotonic',side_effect=lambda:timer[0]):
            with self.assertRaisesRegex(NotReady,'feedback unavailable'):
                hw.verify_contact_at(np.zeros(6),105.)
        self.assertAlmostEqual(hw.state.call_args.kwargs['timeout_s'],.1)


class SettlingAndAutonomousTests(unittest.TestCase):
    def test_post_descent_instantaneous_limit_is_two_milliradians_only_with_valid_window(self):
        hw,timer,sleep=self.window()
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            hw.settle_at(np.zeros(6),stage='post_descent')
            def feedback(speed):
                hw.state=lambda:({},np.zeros(6),np.array([0,0,0,0,speed,0]))
            feedback(.001533981);hw.verify_at(np.zeros(6))
            self.assertEqual(hw.journal.event.call_args.kwargs['velocity_tolerance_rad_s'],.002)
            feedback(.002);hw.verify_at(np.zeros(6))
            feedback(.002001)
            with self.assertRaisesRegex(NotReady,'limit 0.002'):hw.verify_at(np.zeros(6))
            hw._settled_state['stage']='before_descent'
            feedback(.003);hw.verify_at(np.zeros(6))
            self.assertEqual(hw.journal.event.call_args.kwargs['velocity_tolerance_rad_s'],.005)
            hw._settled_state=None;feedback(.001533981)
            with self.assertRaisesRegex(NotReady,'limit 0.001'):hw.verify_at(np.zeros(6))

    def window(self, case='noise'):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        hw=LiveHardware.__new__(LiveHardware)
        hw.io=SimpleNamespace(home=np.zeros(6),verify_execution_contract=Mock())
        hw.safety=Mock();hw.journal=Mock();timer=[100.];index=[0]
        def state(*, timeout_s=None):
            i=index[0];index[0]+=1
            q=np.zeros(6);q[4]=.00005*np.sin(i)
            velocity=np.zeros(6);velocity[4]=.002416020 if i==10 else .00002
            if case=='drift':q[4]=(timer[0]-100.)*.0008
            if case=='oscillation':q[4]=.0007 if i%2 else -.0007
            if case=='sustained_velocity':velocity[4]=.003
            if case=='fifty_millirad':velocity[4]=.05
            if case=='early_transient' and i==10:velocity[4]=.015819177
            if case=='late_transient' and i==39:velocity[4]=.015819177
            stamp=100000000000 if case=='stale' else int(timer[0]*1e9)
            return dict(stamp_ros_nanoseconds=stamp),q,velocity
        hw.state=state
        def sleep(dt):timer[0]+=dt
        return hw,timer,sleep

    def test_two_second_window_accepts_isolated_velocity_noise_and_unchanged_pose(self):
        hw,timer,sleep=self.window()
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            hw.settle_at(np.zeros(6),stage='test')
            self.assertGreaterEqual(timer[0]-100.,2.)
            # Reproduce the trial06 velocity spike after settling without changing pose.
            hw.state=lambda:({'stamp_ros_nanoseconds':int(timer[0]*1e9)},np.zeros(6),np.array([0,0,0,0,.002416020,0]))
            hw.verify_at(np.zeros(6))
            self.assertEqual(hw.journal.event.call_args.kwargs['velocity_tolerance_rad_s'],.005)
            self.assertTrue(hw.journal.event.call_args.kwargs['two_second_settling_supported'])

    def test_movement_sustained_velocity_stale_data_and_proposed_high_threshold_reject(self):
        for case in ('drift','oscillation','sustained_velocity','stale','fifty_millirad'):
            with self.subTest(case=case):
                hw,timer,sleep=self.window(case)
                with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
                    with self.assertRaises(NotReady):hw.settle_at(np.zeros(6),stage='test')
                self.assertIsNone(hw._settled_state)

    def test_transient_velocity_rolls_out_and_later_stationary_window_passes(self):
        for case in ('early_transient','late_transient'):
            hw,timer,sleep=self.window(case)
            with self.subTest(case=case),patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
                hw.settle_at(np.zeros(6),stage='test')
            report=hw.journal.save.call_args.args[1]
            self.assertTrue(report['passed'])
            self.assertGreater(report['peak_velocity_rad_s'],.005)
            self.assertLessEqual(report['last_window']['peak_velocity_rad_s'],.005)
            self.assertGreaterEqual(report['last_window']['encoder_interval_s'],2.)
            self.assertGreater(report['elapsed_s'],2.)
            self.assertLess(report['elapsed_s'],report['timeout_s'])

    def test_persistent_velocity_times_out_with_complete_measurements(self):
        hw,timer,sleep=self.window('fifty_millirad')
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            with self.assertRaisesRegex(NotReady,'timed out after 10 s'):
                hw.settle_at(np.zeros(6),stage='test')
        report=hw.journal.save.call_args.args[1]
        self.assertFalse(report['passed']);self.assertAlmostEqual(report['elapsed_s'],10.,places=6)
        self.assertEqual(report['peak_velocity_rad_s'],.05)
        self.assertIsNotNone(report['mean_absolute_velocity_rad_s'])
        self.assertIsNotNone(report['position_span_rad']);self.assertGreater(report['rejected_windows'],0)

    def test_fault_monitor_stops_wait_immediately(self):
        hw,timer,sleep=self.window()
        monitor=Mock(side_effect=NotReady('gripper fault'))
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            with self.assertRaisesRegex(NotReady,'gripper fault'):
                hw.settle_at(np.zeros(6),stage='test',monitor=monitor)
        self.assertEqual(timer[0],100.);self.assertIsNone(hw._settled_state)

    def test_final_read_timeout_does_not_hide_rejected_velocity_windows(self):
        from rgbd_servoing.robot.hybrid.real_io import SettlingFreshnessError
        hw,timer,sleep=self.window('fifty_millirad')
        original=hw.state
        def state(*, timeout_s=None):
            if timeout_s < .1:
                timer[0]+=timeout_s
                raise SettlingFreshnessError('joint-state read unavailable: timeout')
            return original(timeout_s=timeout_s)
        hw.state=state
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            with self.assertRaisesRegex(NotReady,'last window failed checks: peak_velocity, mean_velocity'):
                hw.settle_at(np.zeros(6),stage='post_pregrasp')
        report=hw.journal.save.call_args.args[1]
        self.assertFalse(report['passed']);self.assertIsNone(hw._settled_state)
        self.assertGreater(report['sample_count'],0)
        self.assertEqual(report['rejected_freshness_samples'],1)
        self.assertAlmostEqual(report['elapsed_s'],10.,places=6)

    def test_same_run_depth30_requires_settling_before_capture_and_motion(self):
        for failure in (None, 'fresh feedback unavailable', 'velocity window rejected'):
            hw=FakeHardware();gripper=FakeGripper()
            hw.config.update(a8_min_measured_depth_pct=30.,a8_min_depth_fraction_pct=30.)
            if failure:
                hw.verify_pregrasp_current=Mock(side_effect=NotReady(failure))
            with self.subTest(failure=failure),tempfile.TemporaryDirectory(prefix='blue_transition_') as tmp:
                result=run_sequence(hw,gripper,{},Journal(Path(tmp)/'trial'),
                                    lambda p,h,g:True,execute=True,clock=lambda:100.)
            self.assertTrue(result['precision_pregrasp_success'])
            if failure:
                self.assertNotIn('capture',hw.calls);self.assertNotIn('descent',hw.calls)
                self.assertFalse(gripper.calls);self.assertFalse(result['lift_motion_completed'])
            else:
                self.assertEqual(hw.calls,['pregrasp','verify_precision','capture','calculate','descent','lift'])
                self.assertTrue(result['lift_motion_completed'])

    def test_motion_after_settling_is_not_authorized_by_old_window(self):
        hw,timer,sleep=self.window()
        with patch('time.monotonic',side_effect=lambda:timer[0]),patch('time.sleep',side_effect=sleep):
            hw.settle_at(np.zeros(6),stage='test')
            hw.state=lambda:({},np.array([.002,0,0,0,0,0]),np.zeros(6))
            with self.assertRaises(NotReady):hw.verify_at(np.zeros(6))
            timer[0]+=31.
            hw.state=lambda:({},np.zeros(6),np.array([0,0,0,0,.002416020,0]))
            with self.assertRaises(NotReady):hw.verify_at(np.zeros(6))

    def test_post_pregrasp_wait_occurs_before_fresh_capture(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        hw=LiveHardware.__new__(LiveHardware);hw.pregrasp_observation={'q':[0.]*6}
        hw.settle_at=Mock()
        hw.verify_pregrasp_current()
        hw.settle_at.assert_called_once_with([0.]*6,stage='post_pregrasp')

    def test_launch_authorization_has_no_keyboard_input_and_keeps_readiness_and_freshness(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        hw=LiveHardware.__new__(LiveHardware)
        hw.verify_gripper_ownership=Mock();hw.settle_at=Mock();hw.verify_at=Mock();hw.journal=Mock()
        g=Mock();plan=dict(ready=True,capture_finished_monotonic=100.,q_start=[0.]*6,initial_gripper={},sha256='test-hash')
        with patch('time.monotonic',return_value=102.),patch.object(sys.stdin,'readline',side_effect=AssertionError('No input')) as read:
            self.assertTrue(hw.authorize_from_launch(plan,g));read.assert_not_called()
            self.assertEqual(hw.settle_at.call_args.kwargs['stage'],'before_descent')
            hw.settle_at.call_args.kwargs['monitor']();g.check_unchanged.assert_called_once()
            for mutation in ({'ready':False},{'capture_finished_monotonic':60.}):
                with self.assertRaises(NotReady):hw.authorize_from_launch(dict(plan,**mutation),g)

    def test_explicit_autonomous_cli_routes_without_interactive_authorization(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import main
        hw=Mock();g=Mock()
        hw.authorize.side_effect=AssertionError('Interactive authorization forbidden')
        def sequence(h,grip,cfg,journal,authorize,execute):
            self.assertTrue(execute);self.assertTrue(authorize({},h,grip))
            return dict(classification='FAILED_OR_INTERRUPTED',lift_motion_completed=False)
        with tempfile.TemporaryDirectory() as tmp, \
             patch('rgbd_servoing.robot.grasp.live_hardware.LiveHardware',return_value=hw), \
             patch('rgbd_servoing.robot.grasp.robotiq_rtu.RtuGripper',return_value=g), \
             patch('rgbd_servoing.robot.scripts.grasp.grasp_blue.run_sequence',side_effect=sequence), \
             patch.object(sys.stdin,'isatty',return_value=False), \
             patch.object(sys.stdin,'readline',side_effect=AssertionError('No keyboard input')) as read, \
             patch.object(sys,'argv',['runner','--mode','execute-autonomous','--run-pregrasp','--measurements',str(Path(tmp)/'synthetic_measurements.json'),'--output',str(Path(tmp)/'trial')]), \
             contextlib.redirect_stdout(io.StringIO()):
            (Path(tmp)/'synthetic_measurements.json').write_text(json.dumps(fixture_config()))
            self.assertEqual(main(),2)
            read.assert_not_called();hw.authorize.assert_not_called()
            hw.authorize_from_launch.assert_called_once()
            g.prepare_for_pregrasp.assert_called_once();g.start_monitor.assert_called_once()


class RequiredStateTests(unittest.TestCase):
    def verify(self, *, offset=0., velocity=0., age=.01):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        from rgbd_servoing.robot.hybrid.real_io import RealIO
        home=np.array(json.loads((BASELINE.parents[2]/'src/rgbd_servoing/robot/config/ur10_home_pose.json').read_text())['positions_rad'])
        class Stamp:
            def __init__(self,value): self.value=value
            def to_sec(self): return self.value
            def to_nsec(self): return int(self.value*1e9)
            def __sub__(self,other): return Stamp(self.value-other.value)
        q=home.copy(); q[2]+=offset
        msg=SimpleNamespace(header=SimpleNamespace(stamp=Stamp(100.-age)),
                            name=['shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint'],
                            position=q.tolist(),velocity=[velocity,0.,0.,0.,0.,0.])
        ros=SimpleNamespace(wait_for_message=Mock(return_value=msg),Time=SimpleNamespace(now=lambda:Stamp(100.)))
        modules={'rospy':ros,'sensor_msgs':SimpleNamespace(),'sensor_msgs.msg':SimpleNamespace(JointState=object)}
        io=RealIO.__new__(RealIO);io.live=True;io.home=home;io.verify_execution_contract=Mock()
        hw=LiveHardware.__new__(LiveHardware);hw.io=io;hw.safety=Mock();hw.journal=Mock()
        with patch.dict(sys.modules,modules):
            try:
                result=hw.verify_at(home)
            except Exception as exc:
                return exc,hw
        return result,hw

    def test_stationary_home_with_fresh_feedback_passes(self):
        result,hw=self.verify()
        self.assertIsInstance(result,dict)
        hw.io.verify_execution_contract.assert_called_once()
        self.assertEqual(hw.journal.event.call_args.kwargs['reference'],'stored_HOME')

    def test_fresh_small_encoder_difference_passes_unchanged_tolerance(self):
        result,hw=self.verify(offset=.0005,age=.1)
        self.assertIsInstance(result,dict)
        self.assertAlmostEqual(hw.journal.event.call_args.kwargs['max_position_error_rad'],.0005)
        self.assertEqual(hw.journal.event.call_args.kwargs['position_tolerance_rad'],.001)

    def test_stale_feedback_at_home_is_rejected(self):
        result,hw=self.verify(age=1.1)
        self.assertIsInstance(result,RuntimeError);self.assertIn('stale',str(result))
        hw.io.verify_execution_contract.assert_not_called()
        self.assertEqual(hw.journal.event.call_args.args[0],'ROBOT_STATE_READ_FAILED')

    def test_stationary_offset_is_reported_as_home_position_mismatch(self):
        result,hw=self.verify(offset=.0064)
        self.assertIsInstance(result,NotReady);self.assertIn('position differs from stored_HOME',str(result))
        report=hw.journal.event.call_args.kwargs
        self.assertAlmostEqual(report['max_position_error_rad'],.0064)
        self.assertEqual(report['max_abs_velocity_rad_s'],0.)
        hw.io.verify_execution_contract.assert_not_called()

    def test_actual_unexpected_motion_remains_rejected(self):
        result,hw=self.verify(velocity=.002)
        self.assertIsInstance(result,NotReady);self.assertIn('not stationary',str(result))
        hw.io.verify_execution_contract.assert_not_called()
        result,hw=self.verify(offset=.002,velocity=.002)
        self.assertIsInstance(result,NotReady)


class MotionAdapterTests(unittest.TestCase):
    def test_descent_settles_after_verified_stop_and_failure_blocks_completion(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        from rgbd_servoing.robot.hybrid import trajectory
        for reject in (False, True):
            client=Mock()
            client.wait_for_server.return_value=True
            client.wait_for_result.return_value=True
            client.get_state.return_value=3
            client.get_result.return_value=SimpleNamespace(error_code=0)
            recorder=Mock();recorder.snapshot.return_value=dict(sample_count=1,samples=[])
            def goal():
                return SimpleNamespace(trajectory=SimpleNamespace(header=SimpleNamespace(stamp=None),points=[]))
            modules={
                'actionlib':SimpleNamespace(SimpleActionClient=lambda *a:client),
                'rospy':SimpleNamespace(Duration=lambda s:s,Time=SimpleNamespace(now=lambda:0.)),
                'actionlib_msgs':SimpleNamespace(),
                'actionlib_msgs.msg':SimpleNamespace(GoalStatus=SimpleNamespace(SUCCEEDED=3)),
                'control_msgs':SimpleNamespace(),
                'control_msgs.msg':SimpleNamespace(FollowJointTrajectoryAction=object,FollowJointTrajectoryGoal=goal,
                                                   JointTolerance=lambda **k:SimpleNamespace(**k)),
                'trajectory_msgs':SimpleNamespace(),
                'trajectory_msgs.msg':SimpleNamespace(JointTrajectoryPoint=lambda:SimpleNamespace())}
            hw=LiveHardware.__new__(LiveHardware);order=[];journal=Mock();monitor=Mock()
            hw.io=SimpleNamespace(physical_stop_unverified=False,
                verify_stationary_at=lambda q:order.append('stationary'))
            hw.safety=Mock();hw.verify_gripper_ownership=Mock()
            hw.verify_at=lambda q:order.append('verify_at')
            def settle(q, *, stage, monitor):
                order.append(stage);monitor()
                if reject:raise NotReady('fresh stationary window unavailable')
            hw.settle_at=Mock(side_effect=settle)
            path=dict(direction=-1.,q_start=[0.]*6,q_end=[.1]*6,
                      knots=[dict(q=[0.]*6,time_s=0.),dict(q=[.1]*6,time_s=1.)],duration_s=1.)
            with self.subTest(reject=reject),patch.dict(sys.modules,modules), \
                    patch.object(trajectory,'_TrajectoryFeedbackRecorder',return_value=recorder), \
                    patch.object(trajectory,'verify_physical_stop',side_effect=lambda io:order.append('verified_stop')):
                if reject:
                    with self.assertRaisesRegex(NotReady,'fresh stationary window unavailable'):
                        hw.execute_path(path,{},monitor,journal)
                else:hw.execute_path(path,{},monitor,journal)
            hw.settle_at.assert_called_once_with(path['q_end'],stage='post_descent',monitor=monitor)
            self.assertEqual(order[2:5],['stationary','verified_stop','post_descent'])
            self.assertEqual(journal.event.call_args.kwargs['completed'],not reject)
            if reject:client.cancel_goal.assert_called_once()
            else:client.cancel_goal.assert_not_called();self.assertEqual(order[-1],'verify_at')

    def test_single_object_configuration_accepted_without_general_survey(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import missing_inputs
        cfg=fixture_config(); self.assertEqual(missing_inputs(cfg),[])
        self.assertNotIn('geometry',cfg); self.assertNotIn('depth_quality',cfg)
        cfg['engagement_m']=None; self.assertEqual(missing_inputs(cfg),['engagement_m'])

    def test_execute_cli_with_missing_measurements_never_constructs_hardware(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import main
        from rgbd_servoing.robot.grasp import live_hardware
        with tempfile.TemporaryDirectory(prefix='grasp_cli_guard_') as tmp, \
             patch.object(live_hardware,'LiveHardware') as constructor, \
             patch.object(sys,'argv',['runner','--mode','execute','--run-pregrasp','--measurements',str(BASELINE.parents[2]/'src/rgbd_servoing/robot/config/blue_p0_grasp_measurements_REQUIRED.json'),'--output',str(Path(tmp)/'trial')]), \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(),2)
            constructor.assert_not_called()

    def test_real_adapter_cancels_interruption_and_requires_verified_stop(self):
        from rgbd_servoing.robot.grasp.live_hardware import LiveHardware
        from rgbd_servoing.robot.hybrid import trajectory
        for verified in (True,False):
            client=Mock()
            client.wait_for_server.return_value=True
            client.wait_for_result.side_effect=[KeyboardInterrupt('mock interrupt after dispatch'),True]
            client.get_state.return_value=1
            def goal():
                return SimpleNamespace(trajectory=SimpleNamespace(header=SimpleNamespace(stamp=None),points=[]))
            recorder=Mock();recorder.snapshot.return_value=dict(sample_count=0,samples=[])
            modules={
                'actionlib':SimpleNamespace(SimpleActionClient=lambda *a:client),
                'rospy':SimpleNamespace(Duration=lambda s:s,Time=SimpleNamespace(now=lambda:0.)),
                'actionlib_msgs':SimpleNamespace(),
                'actionlib_msgs.msg':SimpleNamespace(GoalStatus=SimpleNamespace(SUCCEEDED=3)),
                'control_msgs':SimpleNamespace(),
                'control_msgs.msg':SimpleNamespace(FollowJointTrajectoryAction=object,FollowJointTrajectoryGoal=goal,
                                                   JointTolerance=lambda **k:SimpleNamespace(**k)),
                'trajectory_msgs':SimpleNamespace(),
                'trajectory_msgs.msg':SimpleNamespace(JointTrajectoryPoint=lambda:SimpleNamespace())}
            hw=LiveHardware.__new__(LiveHardware)
            hw.io=SimpleNamespace(physical_stop_unverified=False)
            hw.verify_at=lambda q:None;hw.verify_gripper_ownership=lambda:None
            hw.verify_lift_start=Mock()
            path=dict(direction=1.,q_start=[0.]*6,q_end=[.1]*6,knots=[dict(q=[0.]*6,time_s=0.),
                    dict(q=[.05]*6,time_s=.5,velocities_rad_s=[.01]*6,accelerations_rad_s2=[.001]*6),
                    dict(q=[.1]*6,time_s=1.)],duration_s=1.)
            stopper=Mock(side_effect=None if verified else NotReady('physical stop unverified'))
            with tempfile.TemporaryDirectory(prefix='motion_adapter_mock_') as tmp, \
                 patch.dict(sys.modules,modules), \
                 patch.object(trajectory,'_TrajectoryFeedbackRecorder',return_value=recorder), \
                 patch.object(trajectory,'verify_physical_stop',stopper):
                with self.assertRaises(KeyboardInterrupt if verified else NotReady):
                    hw.execute_path(path,{},lambda:None,Journal(Path(tmp)/'trial'))
            client.send_goal.assert_called_once()
            self.assertEqual(hw.verify_lift_start.call_count,2)
            sent=client.send_goal.call_args.args[0].trajectory.points
            self.assertEqual(sent[1].velocities,[.01]*6)
            self.assertEqual(sent[1].accelerations,[.001]*6)
            client.cancel_goal.assert_called_once()
            stopper.assert_called_once()
            self.assertEqual(hw.io.physical_stop_unverified,not verified)


class Trial09HeightCalibrationTests(unittest.TestCase):
    root=BASELINE.parents[2]/'data/phase3_2026-11-06/blue_P0_trial09_height_calibration_HOME_01'

    def test_fresh_table_depth_supports_optical_height_without_background(self):
        r=json.loads((self.root/'height_analysis.json').read_text())
        h=json.loads((self.root/'home_reference.json').read_text())
        depth=np.load(self.root/'capture/depth.npy');K=h['intrinsics'];T=np.array(h['base_T_camera'])
        y,x=np.mgrid[80:320,300:850];z=depth[80:320,300:850]*.001;valid=z>0
        points=np.c_[((x[valid]-K['cx'])/K['fx'])*z[valid],((y[valid]-K['cy'])/K['fy'])*z[valid],z[valid]]@T[:3,:3].T+T[:3,3]
        f=r['table_fit'];residual=abs((points-np.array(f['point_base']))@np.array(f['normal_base']))
        self.assertGreater(len(points),100000);self.assertLess(np.quantile(residual,.95),.003)
        self.assertLess(h['joint_position_span_rad'],1e-3)
        self.assertLess(r['home_to_trial08_vertical_projection_change_deg'],.5)
        self.assertGreater(r['independent_fits']['outer_table']['D_vertical_m'],1.)
        self.assertLess(f['D_vertical_m'],.66)  # Distant background must not enter table calibration.

    def test_config_uses_depth_minus_measured_lowest_tip_height_not_lens_difference(self):
        from rgbd_servoing.robot.grasp.blue_p0_sequence import configuration_errors
        cfg=json.loads((BASELINE.parents[2]/'src/rgbd_servoing/robot/config/blue_p0_grasp_measurements.json').read_text())
        r=json.loads((self.root/'height_analysis.json').read_text())
        self.assertEqual(configuration_errors(cfg),[])
        self.assertAlmostEqual(cfg['camera_optical_to_lowest_tip_vertical_m'],r['table_fit']['D_vertical_m']-.495)
        self.assertNotAlmostEqual(cfg['camera_optical_to_lowest_tip_vertical_m'],.145,places=3)
        self.assertNotAlmostEqual(cfg['camera_optical_to_lowest_tip_vertical_m'],.150,places=3)

    def test_trial08_replay_has_bounded_continuous_path_and_positive_table_margin(self):
        r=json.loads((self.root/'height_analysis.json').read_text())
        p=json.loads((self.root/'trial08_calibrated_replay_plan.json').read_text())
        self.assertTrue(p['ready']);self.assertEqual(p['blockers'],[])
        self.assertAlmostEqual(p['calculated_descent_m'],.07865358577903318)
        self.assertLess(p['descent']['peak_joint_speed_rad_s'],.018)
        self.assertEqual(p['engagement_m'],.020)
        self.assertAlmostEqual(r['trial08_predicted_tip_table_clearance_m'],.016419462000163823)
        self.assertGreater(r['trial08_predicted_tip_table_clearance_m']-.005,0)


if __name__=='__main__':unittest.main()
