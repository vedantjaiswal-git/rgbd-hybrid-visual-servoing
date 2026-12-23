"""Opt-in ROS adapter for the separate open-loop grasp extension.

No ROS import, action client, camera or serial connection at module import.
The frozen pre-grasp runner/trajectory implementation are never patched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import select
import sys
import time

import numpy as np

from rgbd_servoing.robot.grasp.blue_p0_sequence import (
    BASELINE, GOAL, GOAL_SHA, NotReady, baseline_command, CARTESIAN_ERROR_M, ORIENTATION_ERROR_DEG, digest,
    endpoint, prepare_plan, require, source, vector,
)


class _StationaryVelocityError(NotReady):
    def __init__(self, message, state):
        super().__init__(message)
        self.state = state


class LiveHardware:
    def __init__(self, journal, cfg, *, pregrasp_run=None, run_pregrasp=False):
        from rgbd_servoing.robot.hybrid.real_io import RealIO, load_goal
        from rgbd_servoing.robot.hybrid.frozen_policy import make_stack
        goal, k, *_ = load_goal(GOAL)
        require(source(GOAL)['sha256'] == GOAL_SHA, 'Approved goal changed')
        stack = make_stack(k, goal['object_dimensions_m'], 'D4')
        self.io = RealIO(stack, journal.folder/'fresh_observation', live=True,
                         perception_profile='D4', goal_path=GOAL,
                         a6_prediction_mode='completed-d4-mask', camera_acquisition='persistent',
                         validation_projection='batched', p2_blue_segmentation_v2=False)
        self.kin = self.io.kin
        self.journal, self.pregrasp_run, self.run_pregrasp = journal, pregrasp_run, run_pregrasp
        self.pregrasp_observation = None
        from rgbd_servoing.robot.grasp.ur_safety import SafetyMonitor
        self.safety = SafetyMonitor(cfg['robot_safety']['host'])

    def state(self, *, timeout_s=None):
        from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import named_vector
        state = (self.io.joint_state() if timeout_s is None
                 else self.io._settling_joint_state(timeout_s=timeout_s))
        q = named_vector(state['joint_names'], state['positions_rad'])
        velocity = named_vector(state['joint_names'], state['velocities_rad_s'])
        return state, q, velocity

    def settle_at(self, target, *, stage, monitor=lambda: None):
        """Wait for a fresh stationary window within RealIO's existing safe timeout."""
        from rgbd_servoing.robot.hybrid.real_io import TARGET_SETTLING_TIMEOUT_S, SettlingFreshnessError
        target = vector(target, 6)
        started = time.monotonic()
        rows, window = [], []
        report = dict(stage=stage, passed=False, settling_period_s=2., timeout_s=TARGET_SETTLING_TIMEOUT_S,
                      target_positions_rad=target.tolist(), position_tolerance_rad=1e-3,
                      position_span_limit_rad=1e-3, peak_velocity_limit_rad_s=.005,
                      mean_absolute_velocity_limit_rad_s=1e-3, rejected_windows=0,
                      rejected_freshness_samples=0, last_rejection='waiting_for_two_seconds')
        self._settled_state = None
        def measurements(samples):
            if not samples:
                return dict(sample_count=0,encoder_interval_s=0.,position_span_rad=None,
                            peak_velocity_rad_s=None,mean_absolute_velocity_rad_s=None,
                            mean_signed_velocity_rad_s=None)
            q = np.array([r['positions_rad'] for r in samples])
            v = np.array([r['velocities_rad_s'] for r in samples])
            return dict(sample_count=len(samples),
                        encoder_interval_s=(samples[-1]['stamp_ros_nanoseconds']-samples[0]['stamp_ros_nanoseconds'])*1e-9,
                        position_span_rad=float(np.max(np.ptp(q,axis=0))),
                        peak_velocity_rad_s=float(np.max(abs(v))),
                        mean_absolute_velocity_rad_s=float(np.max(np.mean(abs(v),axis=0))),
                        mean_signed_velocity_rad_s=float(np.max(abs(np.mean(v,axis=0)))))
        previous_stamp = None
        try:
            while time.monotonic()-started < TARGET_SETTLING_TIMEOUT_S:
                self.safety.healthy(); self.io.verify_execution_contract(); monitor()
                remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-started)
                if remaining <= 0:
                    break
                try:
                    state, q, velocity = self.state(timeout_s=min(2.,remaining))
                except SettlingFreshnessError as exc:
                    report['rejected_freshness_samples'] += 1
                    report['last_rejection'] = str(exc)
                    window.clear()
                else:
                    stamp = state['stamp_ros_nanoseconds']
                    fresh = stamp > 0 and (previous_stamp is None or stamp > previous_stamp)
                    row = dict(stamp_ros_nanoseconds=stamp, elapsed_s=time.monotonic()-started,
                               positions_rad=q.tolist(),velocities_rad_s=velocity.tolist(),fresh=fresh)
                    rows.append(row)
                    if not fresh:
                        report['rejected_freshness_samples'] += 1
                        report['last_rejection'] = 'missing/stale/repeated settling timestamp'
                        window.clear()
                    else:
                        require(np.max(abs(q-target)) <= 1e-3, 'Robot position moved outside required settling target')
                        if previous_stamp is not None and stamp-previous_stamp > 1e9:
                            window.clear()
                            report['last_rejection'] = 'gap in settling feedback'
                        previous_stamp = stamp
                        window.append(row)
                        # Retain the shortest recent window covering at least two seconds.
                        while len(window) > 2 and window[1]['stamp_ros_nanoseconds'] <= stamp-2000000000:
                            window.pop(0)
                        stats = measurements(window)
                        checks = dict(two_seconds=stats['sample_count'] >= 3 and stats['encoder_interval_s'] >= 2.,
                                      stable_position=stats['position_span_rad'] <= 1e-3,
                                      peak_velocity=stats['peak_velocity_rad_s'] <= .005,
                                      mean_velocity=stats['mean_absolute_velocity_rad_s'] <= 1e-3)
                        report.update(last_window=stats,last_window_checks=checks)
                        if all(checks.values()) and time.monotonic()-started < TARGET_SETTLING_TIMEOUT_S:
                            report['passed'] = True
                            report['last_rejection'] = None
                            points = np.array([r['positions_rad'] for r in window])
                            self._settled_state = dict(target=target.copy(),lower=points.min(axis=0),
                                                       upper=points.max(axis=0),finished_monotonic=time.monotonic(),stage=stage)
                            return state
                        report['last_rejection'] = ', '.join(k for k,v in checks.items() if not v)
                        if checks['two_seconds']:
                            report['rejected_windows'] += 1
                remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-started)
                if remaining > 0:
                    time.sleep(min(.05,remaining))
            failed_window = ', '.join(k for k, passed in report.get('last_window_checks', {}).items() if not passed)
            raise NotReady(f"Settling timed out after {TARGET_SETTLING_TIMEOUT_S:g} s; "
                           f"received {len(rows)} samples; last window failed checks: {failed_window or 'no complete window'}; "
                           f"last window measurements: {report.get('last_window')}; "
                           f"last rejected checks: {report['last_rejection']}")
        except BaseException as exc:
            report['error'] = str(exc)
            raise
        finally:
            report.update(measurements(rows))
            report.update(elapsed_s=time.monotonic()-started,samples=rows)
            self.journal.save('grasp_settling_'+stage+'.json',report)
            self.journal.event('GRASP_SETTLING',**{k:v for k,v in report.items() if k!='samples'})

    def verify_at(self, target, *, timeout_s=None, contact_position_only=False):
        self.safety.healthy()
        target = vector(target, 6)
        reference = 'stored_HOME' if np.array_equal(target, self.io.home) else 'required_endpoint'
        try:
            # RealIO rejects missing/stale ROS stamps (>1 s).
            state, q, velocity = self.state() if timeout_s is None else self.state(timeout_s=timeout_s)
        except Exception as exc:
            self.journal.event('ROBOT_STATE_READ_FAILED', reference=reference, error=str(exc))
            raise
        difference = q-target
        position_error = float(np.max(abs(difference)))
        speed = float(np.max(abs(velocity)))
        settled = getattr(self,'_settled_state',None)
        supported = (settled is not None and 0 <= time.monotonic()-settled['finished_monotonic'] <= 30.
                     and np.max(abs(target-settled['target'])) <= 1e-3)
        if contact_position_only:
            require(supported and settled.get('stage') == 'post_descent',
                    'Position-only readiness requires current passed post-descent settling')
        velocity_limit = .005 if supported else 1e-3
        if supported and settled.get('stage') == 'post_descent':
            velocity_limit = .002  # Operator-authorized post-descent instantaneous limit.
        if supported:
            require(np.max(np.maximum(settled['upper'],q)-np.minimum(settled['lower'],q)) <= 1e-3,
                    'Robot position changed outside the verified settling envelope')
        self.journal.event('VERIFY_REQUIRED_ROBOT_STATE', reference=reference,
                           target_positions_rad=target.tolist(), joint_state=state,
                           difference_rad=difference.tolist(), max_position_error_rad=position_error,
                           max_abs_velocity_rad_s=speed, position_tolerance_rad=1e-3,
                           velocity_tolerance_rad_s=None if contact_position_only else velocity_limit,
                           instantaneous_velocity_check_applied=not contact_position_only,
                           two_second_settling_supported=bool(supported))
        require(position_error <= 1e-3,
                f'Robot position differs from {reference}: max joint error {position_error:.9f} rad '
                '(limit 0.001 rad); position mismatch does not establish motion')
        if not contact_position_only and speed > velocity_limit:
            raise _StationaryVelocityError(
                f'Robot not stationary: max joint velocity {speed:.9f} rad/s (limit {velocity_limit} rad/s)', state)
        self.io.verify_execution_contract()
        return state

    def verify_contact_at(self, target, deadline):
        """Closure/contact guard: fresh encoders and bounded position, no velocity veto."""
        settled = getattr(self, '_settled_state', None)
        require(settled is not None and settled.get('stage') == 'post_descent'
                and 0 <= time.monotonic()-settled['finished_monotonic'] <= 30.
                and np.max(abs(vector(target, 6)-settled['target'])) <= 1e-3,
                'Contact monitoring requires a current passed post-descent settling window')
        remaining = deadline-time.monotonic()
        require(remaining > 0, 'Contact closure deadline expired')
        state = self.verify_at(target, timeout_s=min(.5, remaining), contact_position_only=True)
        stamp = state['stamp_ros_nanoseconds']
        require(stamp > getattr(self, '_contact_stamp', 0), 'Stale/repeated contact joint-state feedback')
        self._contact_stamp = stamp
        q = np.asarray(state['positions_rad'], float)
        lower = np.minimum(getattr(self, '_contact_lower', settled['lower']), q)
        upper = np.maximum(getattr(self, '_contact_upper', settled['upper']), q)
        require(np.max(upper-lower) <= 1e-3, 'Contact joint-position span exceeds 0.001 rad')
        self._contact_lower, self._contact_upper = lower, upper
        now = time.monotonic()
        require(now < deadline, 'Contact monitoring exceeded existing closure deadline')
        self.journal.event('CONTACT_ARM_VERIFICATION', ready=True, instantaneous_velocity_check_applied=False,
                           joint_state=state, position_span_rad=float(np.max(upper-lower)))
        return True

    def verify_lift_start(self, target):
        """Pre-lift readiness uses fresh position feedback, not an instantaneous velocity veto."""
        state = self.verify_at(target, contact_position_only=True)
        stamp = state['stamp_ros_nanoseconds']
        require(stamp > max(getattr(self, '_contact_stamp', 0), getattr(self, '_lift_start_stamp', 0)),
                'Stale/repeated pre-lift joint-state feedback')
        q = np.asarray(state['positions_rad'], float)
        lower = np.minimum(getattr(self, '_contact_lower', self._settled_state['lower']), q)
        upper = np.maximum(getattr(self, '_contact_upper', self._settled_state['upper']), q)
        require(np.max(upper-lower) <= 1e-3, 'Pre-lift joint-position span exceeds 0.001 rad')
        self._lift_start_stamp = stamp
        return state

    def pregrasp(self):
        if self.run_pregrasp:
            self.verify_at(self.io.home)
            self.pregrasp_run = self.journal.folder/'precision_pregrasp'
            cmd = baseline_command(self.pregrasp_run)
            self.journal.save('pregrasp_command.json', cmd)
            old_argv = sys.argv
            try:
                # Same process: Ctrl-C reaches the existing runner's cancellation
                # and physical-stop finally blocks; no orphan motion subprocess.
                sys.argv = cmd[2:]
                runpy.run_path(cmd[2], run_name='__main__')
            finally:
                sys.argv = old_argv
        require(self.pregrasp_run is not None, 'A newly completed precision pre-grasp run is required')
        summary, config, op, observation = endpoint(self.pregrasp_run)
        decision = json.loads((Path(self.pregrasp_run)/Path(summary['decision_file']).parent.name/'decision.json').read_text())
        age = time.time()-float(decision['decision_timestamp_unix'])
        require(0 <= age <= 30., 'Precision evidence is old; historical P0 is a reference, not a live authorization')
        self.pregrasp_observation = observation
        return summary, config

    def verify_pregrasp_current(self):
        require(self.pregrasp_observation is not None, 'No accepted precision endpoint')
        return self.settle_at(self.pregrasp_observation['q'],stage='post_pregrasp')

    def capture_once(self):
        # Exactly one final accepted-observation attempt; no RealIO.capture retry loop.
        before = self.io._wait_for_stationary_capture()
        observation = self.io._capture_once(before, stationarity_attempt=1)
        observation['current_live_capture'] = True
        require(observation['physical_observation_guards']['passed'], 'Single fresh observation failed guards; abort, no recapture')
        # The frozen controller's accepted precision endpoint is authoritative.
        # This one fresh frame supplies grasp depth, not a second visual convergence test.
        return observation, Path(observation['metric_dir'])

    def prepare(self, observation, folder, cfg):
        return prepare_plan(observation, folder, cfg, self.kin)

    def verify_gripper_ownership(self):
        import rospy
        code, _, graph = rospy.get_master().getSystemState()
        require(code == 1, 'ROS command ownership unavailable')
        for topic, publishers in graph[0]:
            if topic in ('/CModelRobotOutput', '/ur_driver/gripper/follow_joint_trajectory/goal'):
                require(not publishers, 'Another ROS gripper command source exists')

    def authorize_from_launch(self, plan, gripper):
        """Explicit autonomous execution policy; no input or readiness bypass."""
        require(plan.get('ready') is True, 'Launch-authorized plan is not ready')
        require(0 <= time.monotonic()-plan['capture_finished_monotonic'] <= 30., 'Fresh plan expired')
        self.verify_gripper_ownership()
        self.settle_at(plan['q_start'],stage='before_descent',
                       monitor=lambda: gripper.check_unchanged(gripper.read_status(),plan['initial_gripper']))
        require(0 <= time.monotonic()-plan['capture_finished_monotonic'] <= 30., 'Fresh plan expired during settling')
        self.verify_at(plan['q_start'])
        self.journal.save('authorization.json',dict(mode='execute-autonomous',
            source='Deliberate supervised experiment launch',plan_sha256=plan['sha256'],
            authorized_unix=time.time(),keyboard_input_requested=False))
        return True

    def authorize(self, plan, gripper):
        self.settle_at(plan['q_start'],stage='before_review',
                       monitor=lambda: gripper.check_unchanged(gripper.read_status(),plan['initial_gripper']))
        require(sys.stdin.isatty(), 'Piped/noninteractive authorization refused')
        print(json.dumps({k: v for k, v in plan.items() if k not in ('surface', 'config')}, indent=2))
        phrase = 'AUTHORIZE COMPLETE GRASP '+plan['sha256'][:16]
        print('Review full descent, closure and lift, clearances and stopping access.')
        print('One authorization; no later prompts. Type: '+phrase, flush=True)
        deadline = plan['capture_finished_monotonic']+30.
        while time.monotonic() < deadline:
            self.verify_at(plan['q_start'])
            self.verify_gripper_ownership()
            gripper.check_unchanged(gripper.read_status(), plan['initial_gripper'])
            available, _, _ = select.select([sys.stdin], [], [], .05)
            if available:
                answer = sys.stdin.readline().strip()
                if answer == phrase:
                    self.journal.save('authorization.json', dict(plan_sha256=plan['sha256'],
                        phrase=answer, authorized_unix=time.time(), expires_before_start_monotonic=deadline))
                    return True
                return False
        raise NotReady('Single authorization expired; no automatic recapture or retry')

    def execute_path(self, path, cfg, monitor, journal):
        import actionlib
        import rospy
        from actionlib_msgs.msg import GoalStatus
        from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal, JointTolerance
        from trajectory_msgs.msg import JointTrajectoryPoint
        from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER, named_vector
        from rgbd_servoing.robot.hybrid.trajectory import (
            ACTION_SERVER, _TrajectoryFeedbackRecorder, path_tolerance_configuration, verify_physical_stop,
        )
        from rgbd_servoing.robot.hybrid.runtime_profiles import validate_physical_speed
        validate_physical_speed(.018)
        require(not getattr(self.io, 'physical_stop_unverified', False), 'Previous physical stop unverified')
        verify_start = self.verify_lift_start if path.get('direction') == 1. else self.verify_at
        verify_start(path['q_start'])
        self.verify_gripper_ownership()
        monitor()
        path_config = path_tolerance_configuration('standard-015')  # Existing default, never relaxed.
        tolerances = np.array([path_config['path_tolerances_rad_by_joint'][n] for n in JOINT_ORDER])
        client = actionlib.SimpleActionClient(ACTION_SERVER, FollowJointTrajectoryAction)
        require(client.wait_for_server(rospy.Duration(5)), 'Trajectory server unavailable')
        goal = FollowJointTrajectoryGoal()
        goal.trajectory.joint_names = list(JOINT_ORDER)
        for knot in path['knots']:
            point = JointTrajectoryPoint()
            point.positions = knot['q']
            point.velocities = knot.get('velocities_rad_s',[0.]*6)
            point.accelerations = knot.get('accelerations_rad_s2',[0.]*6)
            point.time_from_start = rospy.Duration(knot['time_s'])
            goal.trajectory.points.append(point)
        goal.trajectory.header.stamp = rospy.Time.now()+rospy.Duration(.2)
        goal.goal_time_tolerance = rospy.Duration(2.)
        goal.path_tolerance = [JointTolerance(name=n, position=path_config['path_tolerances_rad_by_joint'][n]) for n in JOINT_ORDER]
        goal.goal_tolerance = [JointTolerance(name=n, position=1e-3, velocity=1e-3) for n in JOINT_ORDER]
        recorder = _TrajectoryFeedbackRecorder(goal.trajectory.header.stamp)
        feedback_failure = []
        def feedback(msg):
            recorder(msg)
            try:
                error = named_vector(msg.joint_names, msg.error.positions)
                if np.any(abs(error) > tolerances):
                    feedback_failure.append('Action tracking error exceeds existing path tolerance')
            except BaseException as exc:
                feedback_failure.append('Malformed trajectory feedback: '+str(exc))
        published, complete = False, False
        started = time.monotonic()
        try:
            verify_start(path['q_start'])
            self.verify_gripper_ownership()
            monitor()
            if 'authorization_deadline_monotonic' in path:
                require(time.monotonic() <= path['authorization_deadline_monotonic'], 'Authorization expired before first goal dispatch')
            published = True  # Failed send does not prove delivery did not occur.
            client.send_goal(goal, feedback_cb=feedback)
            while not client.wait_for_result(rospy.Duration(.1)):
                journal.event('ROBOT_SAFETY_FEEDBACK', safety=self.safety.healthy())
                monitor()
                self.verify_gripper_ownership()
                self.io.verify_execution_contract()
                require(not feedback_failure, '; '.join(feedback_failure))
                snapshots = recorder.snapshot()['samples']
                require((time.monotonic()-started <= 1.) or (snapshots and time.monotonic()-snapshots[-1]['received_monotonic'] <= 1.),
                        'Commanded-versus-measured action feedback missing/stale')
                state, q, velocity = self.state()
                require(np.all(q >= self.kin.lower) and np.all(q <= self.kin.upper), 'Measured joint limit exceeded')
                require(np.all(abs(velocity) <= self.kin.velocity), 'Measured joint velocity exceeds URDF limit')
                pose = np.asarray(self.kin.record(q)['base_T_ee_link'])
                lateral = float(np.linalg.norm(pose[:2, 3]-np.array(path['start_position'])[:2]))
                require(lateral <= CARTESIAN_ERROR_M, 'Measured Cartesian lateral tracking error')
                rotation = self.kin.stack.initializer.rotation_error_deg(pose[:3, :3], path['fixed_rotation'])
                require(rotation <= ORIENTATION_ERROR_DEG, 'Measured orientation tracking error')
                travel = path['direction']*(pose[2, 3]-path['start_position'][2])
                require(-CARTESIAN_ERROR_M <= travel <= path['distance_m']+CARTESIAN_ERROR_M,
                        'Unexpected vertical displacement/overshoot')
                journal.event('ROBOT_FEEDBACK', joint_state=state, lateral_error_m=lateral)
                require(time.monotonic()-started <= path['duration_s']+5., 'Motion execution timeout')
            result = client.get_result()
            require(client.get_state() == GoalStatus.SUCCEEDED and result is not None and result.error_code == 0,
                    'Trajectory failed/protective stop/controller abort; no grasp continuation')
            require(not feedback_failure, '; '.join(feedback_failure))
            require(recorder.snapshot()['sample_count'] > 0, 'No achieved action feedback')
            monitor()
            self.safety.healthy()
            self.io.verify_stationary_at(path['q_end'])
            verify_physical_stop(self.io)
            if path.get('direction') == -1.:
                self.settle_at(path['q_end'], stage='post_descent', monitor=monitor)
            self.verify_at(path['q_end'])
            complete = True
        finally:
            stop_error = None
            if published and not complete:
                self.io.physical_stop_unverified = True
                try:
                    try:
                        client.cancel_goal()
                        client.wait_for_result(rospy.Duration(3))
                    finally:
                        verify_physical_stop(self.io)
                        self.io.physical_stop_unverified = False
                except BaseException as exc:
                    stop_error = str(exc)
            journal.event('TRAJECTORY_RESULT', completed=complete, duration_s=time.monotonic()-started,
                          action_state=client.get_state(), feedback=recorder.snapshot(close=True), stop_error=stop_error)
            require(stop_error is None, 'Physical stop/cancellation unverified: '+str(stop_error))

    def close(self):
        try:
            self.io.close()
        finally:
            self.safety.close()
