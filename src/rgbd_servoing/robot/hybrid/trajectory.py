"""Smooth full-position-target realization; shadow planning is entirely pure.

UR controller source: velocity_controllers/JointTrajectoryController configured
in catkin_ws/src/ur10/ur_modern_driver/config/ur10_controllers.yaml. A two-point
rest-to-rest quintic preserves the selected q_target; no step subdivision and
no conversion of the frozen displacement to a fixed-duration speed pulse.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER, named_vector

ACTION_SERVER = "/ur_driver/vel_based_pos_traj_controller/follow_joint_trajectory"
PATH_TOLERANCE_PROFILES = ('standard-015', 'experimental-elbow-020')
TIMING_PROFILES = ('quintic-default', 'tracking-aware-p5')


def validate_timing_profile(profile, runtime_optimization_profile=None):
    if profile not in TIMING_PROFILES:
        raise ValueError('Unknown trajectory timing profile')
    if profile == 'tracking-aware-p5':
        from rgbd_servoing.robot.hybrid.runtime_profiles import APPROVED_EXPANDED_PROFILE
        if runtime_optimization_profile != APPROVED_EXPANDED_PROFILE:
            raise ValueError('tracking-aware-p5 requires approved-expanded-036')
    return profile


def tracking_timing(q_current, q_target, minimum_duration, path_config):
    """Experimental rate-based time scaling, not a tracking-error guarantee.

    The lab velocity-controller YAML uses P=5/s, I=0, D=.1 and no velocity
    feedforward. A proportional servo has nominal response time 1/P=.2 s.
    Choose a quintic duration with peak desired rate <= P*path tolerance.
    Run 006's successful lift/elbow peak error/rate ratios were .17--.18 s.
    Actual encoders, action tolerances and all path guards remain authoritative.
    """
    q, target = np.asarray(q_current, float).reshape(6), np.asarray(q_target, float).reshape(6)
    if not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite tracking-timing endpoint')
    if not math.isfinite(minimum_duration) or minimum_duration < .5:
        raise ValueError('Tracking-timing minimum duration must be finite and >= 0.5 s')
    tolerances = np.array([path_config['path_tolerances_rad_by_joint'][n] for n in JOINT_ORDER])
    if not np.isfinite(tolerances).all() or np.any(tolerances <= 0):
        raise ValueError('Invalid tracking-timing path tolerances')
    rates = 5.*tolerances
    durations = 1.875*abs(target-q)/rates
    return dict(profile='tracking-aware-p5', heuristic_only=True,
                nominal_response_time_s=.2, controller_p_per_s=5.,
                requested_minimum_duration_s=minimum_duration,
                minimum_duration_s=max(minimum_duration, float(max(durations))),
                rate_based_duration_s=float(max(durations)),
                limiting_joint=JOINT_ORDER[int(np.argmax(durations))],
                planning_rates_rad_s=dict(zip(JOINT_ORDER, rates.tolist())))


def verify_tracking_controller(rospy):
    """Read, never change, live parameters required by the experimental model."""
    configuration = rospy.get_param('/ur_driver/vel_based_pos_traj_controller')
    actual = {}
    for name in JOINT_ORDER:
        gains = configuration.get('gains', {}).get(name, {})
        values = {key: gains.get(key) for key in ('p', 'i', 'd')}
        values['velocity_ff'] = configuration.get('velocity_ff', {}).get(name, 0.)
        if values != dict(p=5., i=0., d=.1, velocity_ff=0.):
            raise RuntimeError(f'tracking-aware-p5 controller model mismatch for {name}: {values}')
        actual[name] = values
    return actual


def path_tolerance_configuration(profile='standard-015', runtime_optimization_profile=None):
    """Fixed, explicit joint-specific candidates; no unrestricted numeric override."""
    if profile not in PATH_TOLERANCE_PROFILES:
        raise ValueError('Unknown trajectory path-tolerance profile')
    tolerances = dict.fromkeys(JOINT_ORDER, .015)
    if profile == 'experimental-elbow-020':
        from rgbd_servoing.robot.hybrid.runtime_profiles import APPROVED_EXPANDED_PROFILE
        if runtime_optimization_profile != APPROVED_EXPANDED_PROFILE:
            raise ValueError('experimental-elbow-020 requires approved-expanded-036')
        tolerances['elbow_joint'] = .020
    return dict(trajectory_path_tolerance_profile=profile,
                path_tolerances_rad_by_joint=tolerances)


def _ros_nanoseconds(stamp):
    # Keep integer ROS precision; numeric fallback also supports non-ROS tests.
    return stamp.to_nsec() if hasattr(stamp, 'to_nsec') else round(float(stamp)*1e9)


class _TrajectoryFeedbackRecorder:
    """Goal-specific action feedback; never infer errors from polled encoders."""

    def __init__(self, trajectory_start_stamp):
        self.start_stamp_ns = _ros_nanoseconds(trajectory_start_stamp)
        self._lock = threading.Lock()
        self._samples = []
        self._errors = []
        self._closed = False

    def __call__(self, feedback):
        received = time.monotonic()
        try:
            stamp_ns = _ros_nanoseconds(feedback.header.stamp)
            sample = dict(stamp_ros_nanoseconds=stamp_ns,
                          stamp_ros_seconds=stamp_ns/1e9,
                          header_seq=feedback.header.seq,
                          frame_id=feedback.header.frame_id,
                          received_monotonic=received,
                          joint_names=list(feedback.joint_names))
            for name in ('desired', 'actual', 'error'):
                point = getattr(feedback, name)
                offset_ns = _ros_nanoseconds(point.time_from_start)
                sample[name] = dict(positions_rad=list(point.positions),
                                    velocities_rad_s=list(point.velocities),
                                    accelerations_rad_s2=list(point.accelerations),
                                    time_from_start_nanoseconds=offset_ns,
                                    time_from_start_s=offset_ns/1e9)
            with self._lock:
                if not self._closed:
                    self._samples.append(sample)
        except Exception as exc:
            # Diagnostic parsing must not interrupt actionlib's feedback thread.
            with self._lock:
                if not self._closed:
                    self._errors.append(dict(received_monotonic=received,
                                             error=f'{type(exc).__name__}: {exc}'))

    def snapshot(self, close=False):
        with self._lock:
            if close:
                self._closed = True
            samples = list(self._samples)
            errors = list(self._errors)
        peaks = {}
        for field, unit in (('positions_rad', 'position_error_rad'),
                            ('velocities_rad_s', 'velocity_error_rad_s')):
            values = {}
            for sample in samples:
                names = sample['joint_names']
                for name in names:
                    values.setdefault(name, None)
                reported = sample['error'][field]
                if len(reported) != len(names):
                    continue  # Empty/unavailable arrays are not zero errors.
                for name, value in zip(names, reported):
                    if math.isfinite(value):
                        previous = values[name]
                        values[name] = abs(value) if previous is None else max(previous, abs(value))
            peaks[f'peak_abs_{unit}'] = values
        return dict(source='FollowJointTrajectory action feedback',
                    trajectory_start_stamp_ros_nanoseconds=self.start_stamp_ns,
                    trajectory_start_stamp_ros_seconds=self.start_stamp_ns/1e9,
                    sample_count=len(samples), samples=samples,
                    logging_errors=errors, **peaks)


def validate_speed_ceiling(speed_ceiling, velocity_limits=None):
    ceiling = float(speed_ceiling)
    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError('Trajectory speed ceiling must be finite and positive rad/s')
    if velocity_limits is not None:
        limits = np.asarray(velocity_limits, float).reshape(6)
        if not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError('Invalid hardware velocity limits')
        if ceiling > float(np.min(limits)):
            raise ValueError(f'Trajectory speed ceiling exceeds joint velocity limits: maximum {np.min(limits)} rad/s')
    return ceiling


def plan(q_current, q_target, velocity_limits, acceleration_limit=1.0,
         minimum_duration=.5, speed_ceiling=.018):
    q, target = np.asarray(q_current, float).reshape(6), np.asarray(q_target, float).reshape(6)
    speed_ceiling = validate_speed_ceiling(speed_ceiling, velocity_limits)
    hardware_velocities = np.asarray(velocity_limits, float).reshape(6)
    velocities = np.minimum(hardware_velocities, speed_ceiling)
    if not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError("Nonfinite trajectory endpoint")
    if not np.isfinite(velocities).all() or np.any(velocities <= 0):
        raise ValueError("Invalid hardware velocity limits")
    if not math.isfinite(acceleration_limit) or acceleration_limit <= 0:
        raise ValueError("Invalid hardware acceleration limit")
    delta = target-q
    # Rest-to-rest quintic h(u)=10u^3-15u^4+6u^5:
    # max h'=15/8, max |h''|=10/sqrt(3). These are interpolation
    # coefficients, not a new policy gain or target-displacement cap.
    duration = max(minimum_duration, float(np.max(1.875*abs(delta)/velocities)),
                   math.sqrt(float(np.max((10/math.sqrt(3))*abs(delta)/acceleration_limit))))
    peak_velocity = 1.875*abs(delta)/duration
    peak_acceleration = (10/math.sqrt(3))*abs(delta)/duration**2
    # One representable float accounts only for analytical roundoff at a bound.
    if (not math.isfinite(duration) or duration <= 0
            or not np.isfinite(peak_velocity).all() or not np.isfinite(peak_acceleration).all()
            or np.any(peak_velocity > np.nextafter(velocities, np.inf))
            or np.any(peak_acceleration > np.nextafter(acceleration_limit, np.inf))):
        raise ValueError('Quintic trajectory peak velocity/acceleration validation failed')
    return dict(joint_names=list(JOINT_ORDER), q_current=q, q_target=target,
        dq=delta, max_abs_dq=float(np.max(abs(delta))), norm_dq=float(np.linalg.norm(delta)),
        duration_s=duration, velocity_limits_rad_s=velocities,
        speed_ceiling_rad_s=speed_ceiling, hardware_velocity_limits_rad_s=hardware_velocities,
        acceleration_limit_rad_s2=acceleration_limit,
        interpolation="rest-to-rest quintic, velocities=accelerations=0 at both endpoints",
        peak_velocity_rad_s=peak_velocity,
        peak_acceleration_rad_s2=peak_acceleration,
        action_server=ACTION_SERVER, target_preserved=True, subdivided=False)


def samples(trajectory, count=41):
    u = np.linspace(0, 1, count)
    h = 10*u**3-15*u**4+6*u**5
    return np.asarray(trajectory["q_current"])[None, :]+h[:, None]*np.asarray(trajectory["dq"])[None, :]


def verify_physical_stop(io):
    """Require two stationary, position-consistent samples after this boundary."""
    from rgbd_servoing.robot.hybrid.real_io import TARGET_SETTLING_TIMEOUT_S
    import rospy
    start = time.monotonic()
    report = dict(passed=False, attempts=0, fresh_samples=0, elapsed_s=0.,
                  position_tolerance_rad=1e-3, velocity_tolerance_rad_s=1e-3,
                  max_abs_velocity_rad_s=None, max_position_drift_rad=None,
                  final_freshness_reason='no_sample_received')
    io.last_stop_verification = report
    boundary = rospy.Time.now().to_nsec()
    report['verification_start_stamp_nanoseconds'] = boundary
    previous = None
    while time.monotonic()-start < TARGET_SETTLING_TIMEOUT_S:
        report['attempts'] += 1
        remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-start)
        if remaining <= 0:
            break
        try:
            state = io._settling_joint_state(timeout_s=min(2., remaining))
            stamp = state['stamp_ros_nanoseconds']
            if stamp <= boundary:
                raise ValueError('sample_not_newer_than_stop_boundary_or_previous_sample')
            q = named_vector(state['joint_names'], state['positions_rad'])
            v = named_vector(state['joint_names'], state['velocities_rad_s'])
            boundary = stamp
            report.update(fresh_samples=report['fresh_samples']+1,
                          last_accepted_stamp_nanoseconds=stamp,
                          max_abs_velocity_rad_s=float(np.max(abs(v))),
                          final_freshness_reason='fresh_stop_sample')
            stationary = report['max_abs_velocity_rad_s'] <= 1e-3
            drift = float(np.max(abs(q-previous))) if previous is not None else None
            report.update(max_position_drift_rad=drift, elapsed_s=time.monotonic()-start)
            if (stationary and drift is not None and drift <= 1e-3
                    and report['elapsed_s'] < TARGET_SETTLING_TIMEOUT_S):
                report['passed'] = True
                return dict(state, stop_verification=report.copy())
            previous = q if stationary else None
        except Exception as exc:
            report['final_freshness_reason'] = f'{type(exc).__name__}: {exc}'
            previous = None
        remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-start)
        if remaining > 0:
            time.sleep(min(.05, remaining))
    report['elapsed_s'] = time.monotonic()-start
    raise RuntimeError(f"physical stop unverified: {report}")


def execute(trajectory, io, log_dir, preflight, autonomous_execute=False):
    """Actuator boundary: terminal review or explicit autonomous run opt-in.

    Imports actionlib lazily, after all guards and the required authorization.
    Shadow never calls this function. No controller switching or speed publish.
    """
    if getattr(io, 'perception_config', {}).get('perception_profile') == 'C2':
        from rgbd_servoing.robot.hybrid.real_c2 import check_execution_authorization
        check_execution_authorization(io, autonomous_execute)
    if getattr(io, 'physical_stop_unverified', False):
        raise RuntimeError('physical stop unverified; subsequent trajectory refused')
    if not preflight["passed"]:
        raise RuntimeError("Physical interlock failed; frozen candidate was not replaced")
    if not io.live:
        raise RuntimeError("Saved observations may never enable physical actuation")
    from rgbd_servoing.robot.hybrid.runtime_profiles import validate_physical_speed
    validate_physical_speed(trajectory['speed_ceiling_rad_s'],trajectory.get('runtime_optimization_profile'))
    timing_profile = validate_timing_profile(trajectory.get('trajectory_timing_profile', 'quintic-default'),
                                             trajectory.get('runtime_optimization_profile'))
    path_config = path_tolerance_configuration(
        trajectory.get('trajectory_path_tolerance_profile', 'standard-015'),
        trajectory.get('runtime_optimization_profile'))
    if ('path_tolerances_rad_by_joint' in trajectory and
            trajectory['path_tolerances_rad_by_joint'] != path_config['path_tolerances_rad_by_joint']):
        raise ValueError('Trajectory path tolerances do not match selected profile')
    if timing_profile == 'tracking-aware-p5':
        required = tracking_timing(trajectory['q_current'], trajectory['q_target'], .5, path_config)
        if trajectory['duration_s'] < np.nextafter(required['minimum_duration_s'], -np.inf):
            raise ValueError('Trajectory is shorter than the selected tracking-aware timing envelope')
    if not autonomous_execute and not __import__("sys").stdin.isatty():
        raise RuntimeError("Execute requires an interactive terminal; piped authorization refused")
    io.verify_execution_contract()
    before = io.joint_state()
    q_before = named_vector(before["joint_names"], before["positions_rad"])
    if np.max(abs(q_before-np.asarray(trajectory["q_current"]))) > 1e-3:
        raise RuntimeError("Joint state changed since frozen decision")
    print("FULL FROZEN TARGET (no subdivision):", trajectory["q_target"])
    print("Duration [s]:", trajectory["duration_s"])
    print("Sampled image/J/joint checks do not constitute a swept-volume collision model.")
    if not autonomous_execute:
        answer = input("Inspect the full arm/gripper/camera path. Type EXECUTE REVIEWED TARGET to authorize this one trajectory: ").strip()
        if answer != "EXECUTE REVIEWED TARGET":
            raise RuntimeError("Terminal authorization declined; no goal sent")
    # Repeat interlocks after the operator's pause; never authorize stale state.
    io.verify_execution_contract()
    io.verify_stationary_at(trajectory["q_current"])
    if time.monotonic()-io.last_capture_finished_monotonic > 30:
        raise RuntimeError("Reviewed RGB-D is older than 30 s; rerun for a fresh policy decision")
    import actionlib
    import rospy
    from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal, JointTolerance
    from trajectory_msgs.msg import JointTrajectoryPoint
    from actionlib_msgs.msg import GoalStatus
    from rgbd_servoing.robot.hybrid.frozen_source import write_json
    controller_timing_parameters = (verify_tracking_controller(rospy)
                                    if timing_profile == 'tracking-aware-p5' else None)
    client = actionlib.SimpleActionClient(ACTION_SERVER, FollowJointTrajectoryAction)
    if not client.wait_for_server(rospy.Duration(5)):
        raise RuntimeError("Trajectory action server unavailable")
    goal = FollowJointTrajectoryGoal()
    goal.trajectory.joint_names = list(JOINT_ORDER)
    for position, seconds in ((trajectory["q_current"], 0.), (trajectory["q_target"], trajectory["duration_s"])):
        point = JointTrajectoryPoint()
        point.positions = list(position)
        point.velocities = [0.]*6
        point.accelerations = [0.]*6
        point.time_from_start = rospy.Duration(seconds)
        goal.trajectory.points.append(point)
    goal.trajectory.header.stamp = rospy.Time.now()+rospy.Duration(.2)
    goal.goal_time_tolerance = rospy.Duration(2.)
    goal.goal_tolerance = [JointTolerance(name=n, position=1e-3, velocity=1e-3) for n in JOINT_ORDER]
    goal.path_tolerance = [JointTolerance(name=n, position=path_config['path_tolerances_rad_by_joint'][n])
                           for n in JOINT_ORDER]
    start = time.monotonic()
    record = dict(command_published=False, target=trajectory, started_monotonic=start,
                  trajectory_timing_profile=timing_profile,
                  controller_timing_parameters=controller_timing_parameters,
                  requested_post_action_wait_s=(0. if timing_profile == 'tracking-aware-p5' else .75),
                  # Preserve the legacy scalar only for uniform tolerances.
                  path_tolerance_rad=(.015 if path_config['trajectory_path_tolerance_profile'] == 'standard-015' else None),
                  **path_config, feedback_joint_states=[], autonomous_execute=bool(autonomous_execute),
                  action_state=None, action_error_code=None, action_error_string=None,
                  goal_tolerance_recovery_attempted=False, controller_goal_tolerance_recovered=False,
                  physically_verified=False, physical_verification=None,
                  final_max_abs_target_error_rad=None, final_max_abs_joint_velocity_rad_s=None,
                  verify_attempts=0, verify_elapsed_s=0.)
    feedback = _TrajectoryFeedbackRecorder(goal.trajectory.header.stamp)
    def save_record(final=False):
        feedback_record = feedback.snapshot(close=final)
        feedback_record.update(path_config)
        feedback_record['trajectory_timing_profile'] = timing_profile
        write_json(log_dir / 'trajectory_feedback.json', feedback_record)
        record.update(trajectory_feedback_file='trajectory_feedback.json',
            trajectory_start_stamp_ros_nanoseconds=feedback_record['trajectory_start_stamp_ros_nanoseconds'],
            trajectory_start_stamp_ros_seconds=feedback_record['trajectory_start_stamp_ros_seconds'],
            action_feedback_sample_count=feedback_record['sample_count'],
            peak_abs_position_error_rad=feedback_record['peak_abs_position_error_rad'],
            peak_abs_velocity_error_rad_s=feedback_record['peak_abs_velocity_error_rad_s'])
        write_json(log_dir / "trajectory_execution.json", record)
    save_record()
    sent = False
    try:
        if autonomous_execute:
            print("AUTONOMOUS EXECUTION: all existing guards passed; publishing frozen target", flush=True)
        # A transport exception cannot prove that the goal was never delivered.
        sent = True
        record['command_publication_attempted'] = True
        client.send_goal(goal, feedback_cb=feedback)
        record["command_published"] = True
        save_record()
        while not client.wait_for_result(rospy.Duration(.1)):
            io.verify_execution_contract()
            state = io.joint_state()
            record["feedback_joint_states"].append(state)
            actual = named_vector(state["joint_names"], state["positions_rad"])
            elapsed = time.monotonic()-start
            # Full path displacement may exceed commissioning 0.015; do not
            # incorrectly apply that speed-pulse cutoff to a full A6 target.
            if np.any(actual < io.kin.lower) or np.any(actual > io.kin.upper):
                raise RuntimeError("Hardware joint-limit violation during trajectory")
            if elapsed > trajectory["duration_s"]+5:
                raise RuntimeError("Trajectory action timeout")
        result = client.get_result()
        record['action_result_received_monotonic'] = time.monotonic()
        action_state = client.get_state()
        error_code = result.error_code if result is not None else None
        recover_goal_tolerance = action_state == GoalStatus.ABORTED and error_code == -5
        record.update(action_state=action_state, action_error_code=error_code,
            action_error_string=getattr(result, "error_string", None),
            goal_tolerance_recovery_attempted=recover_goal_tolerance)
        # Preserve the controller's actual result before independent verification;
        # ABORTED is never rewritten as action-server success.
        save_record()
        if not (action_state == GoalStatus.SUCCEEDED and error_code == 0) and not recover_goal_tolerance:
            raise RuntimeError(f"Trajectory action failed: {action_state}, {result}")
        if recover_goal_tolerance:
            print("Controller reported ABORTED / GOAL_TOLERANCE_VIOLATED (-5); "
                  "requiring bounded physical target/stationarity verification before continuing", flush=True)
        record['post_action_wait_started_monotonic'] = time.monotonic()
        # The opt-in experiment starts the SAME bounded fresh verifier now;
        # no command can follow until target position and velocity both pass.
        time.sleep(record['requested_post_action_wait_s'])
        record['target_verification_started_monotonic'] = time.monotonic()
        # Clear the pre-send report so an interrupted verification cannot log it
        # as evidence of settling at the final commanded target.
        io.last_settling_verification = None
        try:
            after = io.verify_stationary_at(trajectory["q_target"])
        finally:
            verification = io.last_settling_verification
            if isinstance(verification, dict):
                record.update(physical_verification=verification,
                    final_max_abs_target_error_rad=verification["max_position_error_rad"],
                    final_max_abs_joint_velocity_rad_s=verification["max_abs_velocity_rad_s"],
                    verify_attempts=verification["attempts"], verify_elapsed_s=verification["elapsed_s"])
        if recover_goal_tolerance:
            # ABORTED/-5 recovery keeps its existing target test and additionally
            # requires fresh stable encoders before another command is permitted.
            io.physical_stop_unverified = True
            try:
                stopped = verify_physical_stop(io)
                after = dict(stopped, settling_verification=after.get('settling_verification'))
            except BaseException:
                record['stop_verification_failed'] = True
                raise
            io.physical_stop_unverified = False
            record.update(physical_stop_verified=True,
                          physical_stop_verification=io.last_stop_verification)
            if np.max(abs(named_vector(after['joint_names'], after['positions_rad'])-
                          np.asarray(trajectory['q_target']))) > 1e-3:
                raise RuntimeError('Target not reached/stationary after abort stop verification')
        record.update(completed=True, physically_verified=True, final_joint_state=after,
            controller_goal_tolerance_recovered=recover_goal_tolerance,
            final_max_abs_target_error_rad=float(np.max(abs(named_vector(after["joint_names"], after["positions_rad"])-trajectory["q_target"]))),
            final_max_abs_joint_velocity_rad_s=float(np.max(abs(named_vector(after["joint_names"], after["velocities_rad_s"])))))
        return after
    except BaseException as exc:
        record.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if sent and not record.get("completed", False):
            io.physical_stop_unverified = True
            stop_failure = None
            try:
                if client.get_state() in (GoalStatus.PENDING, GoalStatus.ACTIVE):
                    record["goal_cancel_requested"] = True
                    client.cancel_goal()
                    record["cancel_acknowledged"] = client.wait_for_result(rospy.Duration(3))
            except BaseException as exc:
                record['cancellation_error'] = f'{type(exc).__name__}: {exc}'
            try:
                # Own boundary is established after cancellation or observed abort,
                # independently of the old RGB-D capture and final target.
                if record.get('stop_verification_failed'):
                    raise RuntimeError('physical stop unverified; settling timeout already exhausted')
                stopped = verify_physical_stop(io)
                record["interrupted_final_joint_state"] = stopped
                record["stationary_after_interruption"] = True
                io.physical_stop_unverified = False
            except BaseException as exc:
                stop_failure = exc
                record.update(stationary_after_interruption=False,
                              interrupted_joint_state_error=f'physical stop unverified: {exc}')
            record['physical_stop_verification'] = getattr(io, 'last_stop_verification', None)
            record['physical_stop_verified'] = not io.physical_stop_unverified
            record["finished_monotonic"] = time.monotonic()
            save_record(final=True)
            if stop_failure is not None:
                raise RuntimeError('physical stop unverified; experiment aborted') from stop_failure
        record["finished_monotonic"] = time.monotonic()
        save_record(final=True)
