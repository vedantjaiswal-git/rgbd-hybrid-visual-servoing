"""Bounded adaptive gain regression; no camera or motion APIs."""
from types import SimpleNamespace
import contextlib
import io
import sys
import json
import unittest
from unittest.mock import Mock, patch
import numpy as np
from phase3_real_robot.hybrid.real_a8_gain import adaptive_gain, apply_gain_mode, validate_gain_mode


class GainTests(unittest.TestCase):
    def test_default_is_exact_noop(self):
        local=SimpleNamespace()
        self.assertIs(apply_gain_mode(local,'frozen'),local)
        self.assertEqual(validate_gain_mode('frozen','frozen-90','C2','A6'),'frozen')

    def test_gain_only_increases_unsaturated_commands_up_to_threefold(self):
        self.assertEqual(adaptive_gain(.032,.012),.06)
        self.assertEqual(adaptive_gain(.012,.012),.06)
        self.assertAlmostEqual(adaptive_gain(.006,.012),.12)
        self.assertEqual(adaptive_gain(.001,.012),.18)
        self.assertEqual(adaptive_gain(0.,.012),.18)
        for raw in np.linspace(.0001,.012,100):
            self.assertLessEqual(raw*adaptive_gain(raw,.012)/.06,.012+1e-15)

    def test_invalid_inputs_and_profiles_fail_closed(self):
        for raw,cap in ((float('nan'),.012),(float('inf'),.012),(-1,.012),(.01,0)):
            with self.assertRaises(ValueError):adaptive_gain(raw,cap)
        for profile,perception,controller in (('frozen-90','D4','A8'),('real-80-shadow-only','D4','A8'),('real-80-supervised','C2','A8'),('real-80-supervised','D4','A6')):
            with self.assertRaises(ValueError):validate_gain_mode('adaptive-018',profile,perception,controller)

    def local(self):
        compute=Mock(side_effect=lambda *p,**kw:dict(camera_twist_vx_vy_vz_wx_wy_wz=np.ones(6)*kw['gain'],gain=kw['gain'],damping=kw['damping']))
        local=SimpleNamespace(s=SimpleNamespace(a8=SimpleNamespace(FROZEN=dict(gain=.06,damping=.01,max_joint_step_rad=.012))),adapter=SimpleNamespace(compute_moment_ibvs_command=compute))
        def decide(o,mapping,**kw):
            command=local.adapter.compute_moment_ibvs_command(gain=.06,damping=.01)
            result=mapping(command['camera_twist_vx_vy_vz_wx_wy_wz'],.012)
            return dict(command=command,mapping=result,stop_reason='unchanged_guard')
        local.decide=decide
        return local,compute

    def test_wrapper_preserves_damping_cap_guards_and_frozen_dictionary(self):
        local,compute=self.local();before=local.s.a8.FROZEN.copy()
        mapping=Mock(side_effect=lambda camera,cap:dict(raw_dq=np.asarray(camera)*.02))
        apply_gain_mode(local,'adaptive-018');d=local.decide({},mapping)
        self.assertEqual(d['command']['gain'],.18);self.assertEqual(d['command']['damping'],.01)
        self.assertEqual(d['stop_reason'],'unchanged_guard');self.assertEqual(local.s.a8.FROZEN,before)
        self.assertIs(local.adapter.compute_moment_ibvs_command,compute)
        self.assertEqual(mapping.call_count,2)
        self.assertTrue(all(c.args[1]==.012 for c in mapping.call_args_list))

    def test_saturated_command_is_identical(self):
        local,compute=self.local();mapping=lambda camera,cap:dict(raw_dq=np.asarray(camera))
        apply_gain_mode(local,'adaptive-018');d=local.decide({},mapping)
        self.assertEqual(d['command']['gain'],.06);compute.assert_called_once()

    def test_mapping_failure_restores_adapter_and_raises(self):
        local,compute=self.local();apply_gain_mode(local,'adaptive-018')
        with self.assertRaisesRegex(RuntimeError,'guard failed'):
            local.decide({},Mock(side_effect=RuntimeError('guard failed')))
        self.assertIs(local.adapter.compute_moment_ibvs_command,compute)

    def test_invalid_baseline_gain_damping_rejected(self):
        local,_=self.local();local.s.a8.FROZEN['damping']=.02
        with self.assertRaises(ValueError):apply_gain_mode(local,'adaptive-018')

    def test_runner_cli_and_both_policy_construction_paths(self):
        from phase3_real_robot.scripts.hybrid import run_real_frozen_A6_A7_A8 as runner
        from phase3_real_robot.hybrid.tests import test_real_hardware_target_budget as budget
        with patch.object(sys,'argv',['runner','--output','/tmp/not_run_gain','--perception-profile','D4','--a8-gain-mode','adaptive-018']),patch.object(runner,'run') as run,contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            runner.main()
        run.assert_not_called()
        for controller in ('phase2','A8'):
            h=budget.HardwareTargetBudgetTests();h.setUp()
            try:
                h.terminal_after=0;h.branch='evaluate_actual_A6_terminal_for_local_entry'
                args=h.args(1,controller);args.a8_depth_profile='real-80-supervised';args.a8_gain_mode='adaptive-018'
                args.a6_prediction_mode='completed-d4-mask'
                args.goal_json=runner.ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
                if controller=='A8':
                    args.mode='shadow';args.endpoint_json=h.root/'endpoint.json'
                    args.endpoint_json.write_text(json.dumps(dict(endpoint_selection_policy='actual_A6_terminal_state_only',actual_settled_arm_q_rad=[0.]*6)))
                with h.dependencies(),patch.object(runner,'apply_depth_profile'),patch.object(runner,'apply_gain_mode') as adapter:
                    result=runner.run(args)
                adapter.assert_called_once();self.assertEqual(adapter.call_args.args[1],'adaptive-018')
                self.assertEqual(result['a8_gain_mode'],'adaptive-018')
                self.assertEqual(json.loads((args.output/'run_config.json').read_text())['a8_gain_mode'],'adaptive-018')
            finally:h.doCleanups()


if __name__=='__main__':unittest.main()
