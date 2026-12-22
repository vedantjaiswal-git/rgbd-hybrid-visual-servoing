"""Offline runner-cap tests; camera observations and completed motion are mocked."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from phase3_real_robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER
from phase3_real_robot.hybrid import trajectory
from phase3_real_robot.scripts.hybrid import run_real_frozen_A6_A7_A8 as runner


class HardwareTargetBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="real_hardware_target_budget_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run_number = 0
        self.q = np.zeros(6)
        self.captures = 0
        self.completed = []
        self.terminal_after = 6
        self.terminal_reason = "strict_instantaneous_geometry_converged"
        self.branch = "pipeline_success_after_A6"
        self.observation_failure_at = None
        self.hardware_guard_passed = True
        self.use_real_executor = False
        self.abort_after = None
        self.local_entries = []
        self.sensor = SimpleNamespace(live=True, desired={}, goal_quad=np.zeros((4, 2)),
            goal_mask=np.ones((2, 2)), mount=np.eye(4), kin=SimpleNamespace(velocity=np.ones(6)),
            capture=Mock(side_effect=self.capture), target_guards=Mock(side_effect=self.target_guards),
            verify_a6_target_continuity=Mock(),
            verify_execution_contract=Mock(), joint_state=Mock(side_effect=self.joint_state))
        self.stack = SimpleNamespace(initializer=SimpleNamespace(rotation_error_deg=lambda *a: 0.,
            MAX_ACTUAL_CAMERA_TARGET_POSITION_RESIDUAL_M=.001,
            MAX_ACTUAL_CAMERA_TARGET_ROTATION_RESIDUAL_DEG=.1),
            corner=SimpleNamespace(extract_quad_from_mask_ibvs=lambda mask: np.zeros((4, 2)),
                align_goal_quad_to_current_ibvs=lambda quad, goal: (quad, 0.)))
        outer = self

        class Coarse:
            def __init__(self, *args): self.actions = 0
            def decide(self, observation, output):
                terminal = self.actions >= outer.terminal_after
                target = np.asarray(observation["q"])+.001
                selected = None if terminal else dict(name="synthetic_target",
                    q_candidate_arm_rad=target, target_world_T_camera_optical=np.eye(4),
                    predicted={"minimum_depth_m": .6, "visibility_margin_px": 100.})
                return dict(stage="A6", selected=selected, proposed_candidate=selected,
                    candidate_rows=[{"name": "synthetic_target"}],
                    strict_success={"strict_instantaneous_completion": terminal and
                        outer.branch == "pipeline_success_after_A6"},
                    stop_reason=outer.terminal_reason if terminal else None,
                    next_stage={"branch": outer.branch, "reason": "synthetic frozen route"} if terminal else None)
            def verify_selected(self, observation, decision, output): return decision["selected"]
            def completed(self): self.actions += 1

        class Moment:
            def __init__(self, *args):
                self.updates, self.entry_admitted, self.best_state = 0, True, None
            def decide(self, observation, mapping, require_entry=False):
                outer.local_entries.append(require_entry)
                terminal = self.updates >= 2
                return dict(stage="A8", stop_reason="converged_five_consecutive_observations" if terminal else None,
                    mapping=None if terminal else {"q_target": observation["q"]+.001},
                    native_converged=terminal, terminal_pass=terminal)
            def completed(self): self.updates += 1

        self.Coarse, self.Moment = Coarse, Moment

    def joint_state(self):
        return dict(joint_names=list(JOINT_ORDER), positions_rad=self.q.tolist(), velocities_rad_s=[0.]*6)

    def capture(self):
        self.captures += 1
        passed = self.captures != self.observation_failure_at
        return dict(q=self.q.copy(), metric_dir=self.root / f"capture_{self.captures}",
            mask=np.ones((2, 2)), base_T_camera=np.eye(4), home_max_abs_error_rad=0.,
            coarse_state={"visibility_margin_px": 100., "safety_gates": {"actual_pose_ok": True}},
            physical_observation_guards={"passed": passed, "failed": [] if passed else ["stationary_capture"]})

    def target_guards(self, observation, target, stage):
        return {"passed": self.hardware_guard_passed,
                "failed": [] if self.hardware_guard_passed else ["synthetic_hardware_guard"]}

    def execute(self, target, sensor, output, guards, autonomous_execute=False):
        if self.use_real_executor or not guards["passed"]:
            return trajectory.execute(target, sensor, output, guards, autonomous_execute=autonomous_execute)
        if self.abort_after is not None and len(self.completed) >= self.abort_after:
            raise RuntimeError("Terminal authorization declined; no goal sent")
        self.q = np.asarray(target["q_target"]).copy()
        self.completed.append(self.q.copy())
        return self.joint_state()

    @contextlib.contextmanager
    def dependencies(self):
        with patch.object(runner, "verify_sources", return_value={}), \
                patch.object(runner, "load_goal", return_value=({"object_dimensions_m": [.08]*3}, {}, None, None, None)), \
                patch.object(runner, "make_stack", return_value=self.stack), \
                patch.object(runner, "RealIO", return_value=self.sensor), \
                patch.object(runner, "CoarsePolicy", self.Coarse), patch.object(runner, "MomentPolicy", self.Moment), \
                patch.object(runner, "execute", side_effect=self.execute) as execute, \
                contextlib.redirect_stdout(io.StringIO()):
            yield execute

    def args(self, cap, controller="phase2"):
        self.run_number += 1
        return SimpleNamespace(mode="execute", controller=controller, output=self.root / f"run_{self.run_number}",
            snapshot_dir=None, urdf=None, endpoint_json=None, require_home=True, max_physical_targets=cap,
            perception_profile="D4")

    def parsed_args(self, extra=()):
        with patch.object(sys, "argv", ["runner", "--output", str(self.root / "cli"), "--perception-profile", "D4", *extra]), \
                patch.object(runner, "run") as run:
            runner.main()
        return run.call_args[0][0]

    def test_default_one_stops_after_one_physical_target(self):
        cap = self.parsed_args().max_physical_targets
        self.assertEqual(cap, 1)
        with self.dependencies() as execute:
            result = runner.run(self.args(cap))
        self.assertEqual(result["stop_reason"], "hardware_test_target_budget")
        self.assertEqual(result["completed_physical_targets"], 1)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(self.captures, 2)

    def test_explicit_five_stops_after_five_physical_targets(self):
        cap = self.parsed_args(["--max-physical-targets", "5"]).max_physical_targets
        with self.dependencies() as execute:
            result = runner.run(self.args(cap))
        self.assertEqual(result["stop_reason"], "hardware_test_target_budget")
        self.assertEqual(result["completed_physical_targets"], 5)
        self.assertEqual(execute.call_count, 5)
        self.assertEqual(self.captures, 6)

    def test_zero_reaches_A6_strict_success_beyond_positive_caps(self):
        cap = self.parsed_args(["--max-physical-targets", "0"]).max_physical_targets
        self.assertEqual(cap, 0)
        with self.dependencies() as execute:
            result = runner.run(self.args(cap))
        self.assertEqual(result["stop_reason"], self.terminal_reason)
        self.assertTrue(result["formal_success"])
        self.assertEqual(result["completed_physical_targets"], 6)
        self.assertEqual(execute.call_count, 6)
        self.assertEqual(self.captures, 7)

    def test_zero_preserves_A6_handoff_and_phase2_A8_completion(self):
        self.branch = "evaluate_actual_A6_terminal_for_local_entry"
        self.terminal_reason = "synthetic_A6_handoff"
        with self.dependencies() as execute:
            result = runner.run(self.args(0))
        self.assertEqual(result["stage"], "A8")
        self.assertEqual(result["stop_reason"], "converged_five_consecutive_observations")
        self.assertTrue(result["formal_success"])
        self.assertEqual(result["completed_physical_targets"], 8)
        self.assertEqual(execute.call_count, 8)
        self.assertEqual(self.captures, 10)  # Fresh endpoint capture before A8.
        self.assertEqual(self.local_entries, [True, False, False])

    def test_zero_preserves_A6_only_handoff_terminal(self):
        self.branch, self.terminal_reason = "evaluate_actual_A6_terminal_for_local_entry", "synthetic_A6_handoff"
        with self.dependencies():
            result = runner.run(self.args(0, controller="A6"))
        self.assertEqual(result["stage"], "A6")
        self.assertEqual(result["stop_reason"], self.terminal_reason)
        self.assertEqual(result["completed_physical_targets"], 6)

    def test_zero_stops_on_frozen_failure(self):
        self.branch = "pipeline_failure"
        self.terminal_reason = "no_safe_bounded_candidate_satisfied_coarse_progress_rule"
        with self.dependencies():
            result = runner.run(self.args(0))
        self.assertEqual(result["stop_reason"], self.terminal_reason)
        self.assertFalse(result.get("formal_success", False))
        self.assertEqual(result["completed_physical_targets"], 6)

    def test_zero_physical_observation_guard_still_fails_closed(self):
        self.observation_failure_at = 2
        args = self.args(0)
        with self.dependencies() as execute:
            with self.assertRaisesRegex(RuntimeError, "physical interlocks"):
                runner.run(args)
        self.assertEqual(execute.call_count, 1)
        failure = json.loads((args.output / "failure.json").read_text())
        self.assertEqual(failure["completed_physical_targets"], 1)
        self.assertFalse(failure["formal_success"])

    def test_zero_hardware_guard_still_fails_before_authorization(self):
        self.hardware_guard_passed = False
        args = self.args(0)
        with self.dependencies(), patch("builtins.input") as authorization:
            with self.assertRaisesRegex(RuntimeError, "Physical interlock failed"):
                runner.run(args)
        authorization.assert_not_called()
        failure = json.loads((args.output / "failure.json").read_text())
        self.assertFalse(failure["command_published"])

    def test_zero_still_requires_exact_operator_authorization(self):
        self.use_real_executor = True
        args = self.args(0)
        with self.dependencies(), patch.object(sys.stdin, "isatty", return_value=True), \
                patch("builtins.input", return_value="EXECUTE") as authorization:
            with self.assertRaisesRegex(RuntimeError, "Terminal authorization declined"):
                runner.run(args)
        self.assertIn("EXECUTE REVIEWED TARGET", authorization.call_args[0][0])
        self.sensor.verify_execution_contract.assert_called_once()
        failure = json.loads((args.output / "failure.json").read_text())
        self.assertFalse(failure["command_published"])

    def test_zero_stops_on_operator_abort_after_completed_targets(self):
        self.abort_after = 2
        args = self.args(0)
        with self.dependencies() as execute:
            with self.assertRaisesRegex(RuntimeError, "Terminal authorization declined"):
                runner.run(args)
        self.assertEqual(execute.call_count, 3)
        failure = json.loads((args.output / "failure.json").read_text())
        self.assertEqual(failure["completed_physical_targets"], 2)
        self.assertFalse(failure["formal_success"])

    def test_A7_best_restoration_zero_is_unlimited_and_positive_cap_is_preserved(self):
        local = SimpleNamespace(best_q=np.ones(6)*.001, best_rmse=0., best_observation=0,
                                s=self.stack, goal=np.zeros((4, 2)))
        for cap, expected in ((0, True), (1, False), (5, False)):
            with self.subTest(cap=cap):
                output = self.root / f"restoration_{cap}"
                output.mkdir()
                result = dict(completed_physical_targets=5, command_published=False, stop_reason="target_rmse_reached")
                with self.dependencies() as execute:
                    runner.finish_corner(local, self.capture(), self.sensor, output, result, cap)
                self.assertEqual(execute.call_count, int(expected))
                self.assertEqual(result.get("best_restoration_completed", False), expected)
                self.assertEqual(result["stop_reason"], "target_rmse_reached" if expected else
                                 "hardware_test_target_budget_before_best_restoration")
                self.assertEqual(result["completed_physical_targets"], 6 if expected else 5)

    def test_negative_budget_is_parser_error_before_run(self):
        with patch.object(sys, "argv", ["runner", "--output", str(self.root / "cli"), "--perception-profile", "D4", "--max-physical-targets", "-1"]), \
                patch.object(runner, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                runner.main()
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
