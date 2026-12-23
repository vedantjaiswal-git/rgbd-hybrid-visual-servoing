"""E05 dual criteria: mocked runner and saved E04 endpoint; no hardware."""
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from rgbd_servoing.robot.hybrid.real_a8_convergence import operational_diagnostics, precision_diagnostics, apply_operational_stop
from rgbd_servoing.robot.hybrid.frozen_source import ROOT
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack, MomentPolicy
from rgbd_servoing.robot.hybrid.real_io import RealIO, load_goal
from rgbd_servoing.robot.hybrid.real_kinematics import RealKinematics
from rgbd_servoing.robot.hybrid.real_a8_depth_profile import apply_depth_profile
from rgbd_servoing.robot.hybrid.trajectory import plan
from rgbd_servoing.robot.hybrid.tests import test_real_hardware_target_budget as budget
from rgbd_servoing.robot.scripts.hybrid import position as runner

GOAL=ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
RUN=ROOT/'data/phase3_2026-10-15/D4_depth45_execute_001'


class DualCriteriaTests(unittest.TestCase):
    def decision(self, centroid=8., area=920., angle=1.):
        return dict(state=dict(moments={'area_px':area},centroid_error_norm_px=centroid,
            wrapped_orientation_error_deg=angle,safety={'safety_ok':True}),entry_admitted=True,
            admission={'admitted':True},stop_reason=None,command={'gain':.06},mapping={'q_target':[0.]*6},
            native_converged=False,terminal_pass=False)

    def evaluate(self, d, precision=True, fresh=True, hardware=True):
        o=dict(stationary_capture=True,physical_observation_guards={'passed':True});goal={'area_px':1000.}
        original=operational_diagnostics(d,o,goal,fresh)
        strict=precision_diagnostics(d,o,goal,fresh) if precision else None
        apply_operational_stop(d,original,{'passed':hardware},precision=strict)
        return d

    def test_original_only_pass_continues_and_default_still_stops(self):
        d=self.evaluate(self.decision())
        self.assertTrue(d['original_operational_converged']);self.assertFalse(d['precision_operational_converged'])
        self.assertFalse(d['operational_pregrasp_converged']);self.assertIsNone(d['stop_reason'])
        self.assertIsNotNone(d['mapping']);self.assertIsNotNone(d['command'])
        default=self.evaluate(self.decision(),precision=False)
        self.assertEqual(default['stop_reason'],'operational_pregrasp_converged')
        self.assertTrue(default['operational_pregrasp_converged']);self.assertIsNone(default['mapping'])

    def test_all_precision_boundaries_pass_both_and_preserve_strict_reporting(self):
        for area in (950.,1050.):
            d=self.evaluate(self.decision(5.,area,-5.))
            self.assertTrue(d['original_operational_converged']);self.assertTrue(d['precision_operational_converged'])
            self.assertEqual(d['stop_reason'],'precision_pregrasp_converged');self.assertIsNone(d['mapping'])
            self.assertFalse(d['native_converged']);self.assertFalse(d['terminal_pass'])

    def test_each_precision_boundary_outside_fails(self):
        for centroid,area,angle in ((5.00001,980,1),(4,949.999,1),(4,1050.001,1),(4,980,5.00001),(float('nan'),980,1)):
            d=self.evaluate(self.decision(centroid,area,angle));self.assertFalse(d['precision_operational_converged'])
            self.assertIsNone(d['stop_reason']);self.assertIsNotNone(d['mapping'])
        d=self.evaluate(self.decision(20.,800.,8.));self.assertFalse(d['original_operational_converged'])
        self.assertFalse(d['precision_operational_converged'])

    def test_safety_freshness_hardware_and_frozen_failures_cannot_be_replaced(self):
        for failure in ('depth','frozen','fresh','hardware'):
            d=self.decision(4.,980.,1.)
            if failure=='depth':d['state']['safety']['safety_ok']=False;d['stop_reason']='state_safety_failure'
            if failure=='frozen':d['stop_reason']='severe_individual_feature_worsening'
            reason=d['stop_reason'];self.evaluate(d,fresh=failure!='fresh',hardware=failure!='hardware')
            self.assertFalse(d['precision_operational_converged']);self.assertEqual(d['stop_reason'],reason)

    def test_invalid_cli_fails_before_runner_or_hardware(self):
        for flags in ([],['--a8-convergence-policy','operational-pregrasp']):
            with patch.object(sys,'argv',['runner','--output','/tmp/not_run_e05','--perception-profile','D4',
                '--a8-depth-profile','real-80-supervised','--a8-precision-pregrasp-5',*flags]),patch.object(runner,'run') as run, \
                contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):runner.main()
            run.assert_not_called()

    def test_runner_original_pass_executes_then_precision_pass_stops(self):
        h=budget.HardwareTargetBudgetTests();h.setUp()
        try:
            h.terminal_after=0;h.branch='evaluate_actual_A6_terminal_for_local_entry';h.sensor.desired={'area_px':1000.}
            capture=h.capture
            def fresh():
                o=capture();o.update(stationary_capture=True,capture_finished_monotonic=time.monotonic());return o
            h.sensor.capture.side_effect=fresh
            def decide(local,observation,mapping,require_entry=False):
                d=self.decision(8. if local.updates==0 else 4.,920. if local.updates==0 else 970.)
                d.update(stage='A8_D4',updates=local.updates,mapping={'q_target':observation['q']+.001})
                return d
            args=h.args(0);args.a8_depth_profile='real-80-supervised';args.a6_prediction_mode='completed-d4-mask'
            args.goal_json=GOAL;args.a8_convergence_policy='operational-pregrasp';args.a8_precision_pregrasp_5=True
            with h.dependencies() as execute,patch.object(h.Moment,'decide',decide),patch.object(runner,'apply_depth_profile'):
                result=runner.run(args)
            self.assertEqual(execute.call_count,1);self.assertTrue(result['precision_operational_converged'])
            self.assertTrue(result['original_operational_converged']);self.assertTrue(result['experiment_success'])
            self.assertFalse(result['formal_success']);self.assertEqual(result['stop_reason'],'precision_pregrasp_converged')
            first=json.loads((args.output/'decision_001/decision.json').read_text())
            self.assertTrue(first['original_operational_converged']);self.assertFalse(first['precision_operational_converged'])
            self.assertTrue(first['command_published'])
            config=json.loads((args.output/'run_config.json').read_text())
            self.assertTrue(config['a8_precision_pregrasp_5']);self.assertEqual(config['a8_operational_thresholds']['active'],'precision')
            self.assertEqual(result['original_operational_diagnostics']['thresholds']['centroid_error_norm_px'],10.)
            self.assertEqual(result['precision_operational_diagnostics']['thresholds']['centroid_error_norm_px'],5.)
        finally:h.doCleanups()


class E04EndpointReplayTests(unittest.TestCase):
    def test_saved_endpoint_original_true_precision_false_and_next_command_guards(self):
        recorded=json.loads((RUN/'decision_072/decision.json').read_text());state=recorded['state']
        observation=json.loads(Path(recorded['observation_path']).read_text())
        goal,k,_,desired,quad=load_goal(GOAL);stack=make_stack(k,goal['object_dimensions_m'])
        observation.update(q=np.asarray(observation['q']),mask=cv2.imread(state['mask_path'],0),depth_m=np.load(state['depth_path']),
            top_points_base=np.load(Path(observation['metric_dir'])/'top_points_base.npy'))
        state['mask']=observation['mask']
        for key in ('actual_q','feature_error','current_feature_vector','desired_feature_vector','interaction_matrix'):state[key]=np.asarray(state[key])
        mount=np.linalg.inv(np.asarray(observation['base_T_ee']))@np.asarray(observation['base_T_camera'])
        kin=RealKinematics((RUN/'observations/robot_description.urdf').read_text(),stack,mount)
        local=MomentPolicy(stack,desired,quad,observation['q']);local.observe_state=lambda o:copy.deepcopy(state)
        apply_depth_profile(local,'real-80-supervised','shadow',45.,.012,45.,experimental_depth_45=True)
        prev=json.loads((RUN/'decision_071/decision.json').read_text());local.previous_command=np.asarray(prev['command']['camera_velocity_vx_vy_vz_wz'])
        previous_state=prev['state'];previous_state['feature_error']=np.asarray(previous_state['feature_error'])
        self.assertFalse(stack.one.individual_error_diagnostics(previous_state,state)['any_severe_worsening'])
        decision=local.decide(observation,lambda camera,limit:kin.map_delta(observation['q'],camera,limit),require_entry=True)
        self.assertIsNone(decision['stop_reason']);self.assertTrue(decision['admission']['admitted'])
        original=operational_diagnostics(decision,observation,desired,True)
        precision=precision_diagnostics(decision,observation,desired,True)
        sensor=RealIO.__new__(RealIO);sensor.kin=kin;sensor.stack=stack;sensor.mount=mount;sensor.desired=desired
        sensor.measured_point_prediction=stack.geometry.predicted_mask_and_metrics
        zero=plan(observation['q'],observation['q'],kin.velocity,speed_ceiling=.06)
        guards=sensor.target_guards(observation,zero,'A8_D4')
        apply_operational_stop(decision,original,guards,precision)
        self.assertTrue(decision['original_operational_converged']);self.assertFalse(decision['precision_operational_converged'])
        self.assertIsNone(decision['stop_reason']);self.assertIsNotNone(decision['mapping'])
        trajectory=plan(observation['q'],decision['mapping']['q_target'],kin.velocity,speed_ceiling=.06)
        sampled=sensor.target_guards(observation,trajectory,'A8_D4');self.assertTrue(sampled['passed'])
        print('E04_PRECISION_REPLAY',json.dumps(dict(dq=decision['mapping']['dq'].tolist(),clipping_ratio=decision['mapping']['clipping_ratio'],
            command_cosine=stack.shadow.cosine_similarity(local.previous_command,decision['command']['camera_velocity_vx_vy_vz_wz']),
            minimum_depth_m=min(x['minimum_depth_m']for x in sampled['swept']),minimum_image_margin_px=min(x['image_margin_px']for x in sampled['swept']),
            peak_velocity_rad_s=float(max(trajectory['peak_velocity_rad_s'])),peak_acceleration_rad_s2=float(max(trajectory['peak_acceleration_rad_s2'])),
            original=decision['original_operational_converged'],precision=decision['precision_operational_converged'])))
        self.assertEqual(decision['command']['gain'],.06);self.assertEqual(decision['command']['damping'],.01)


if __name__=='__main__':unittest.main()
