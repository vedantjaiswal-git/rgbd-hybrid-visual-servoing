"""Fresh Azure RGB-D / named ROS state, or explicitly saved offline evidence.

No actuation is performed here. Collision assessment is a separately logged
operator interlock; image/Jacobian sampling is not a robot collision model.
"""
from __future__ import annotations

import hashlib
import inspect
from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from rgbd_servoing.simulation.cube.utils.moment_visual_features import compute_moment_visual_features
from rgbd_servoing.robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER, named_vector, fk
from rgbd_servoing.robot.adapters.transforms.real_camera_transform import load_ee_T_camera_optical
from rgbd_servoing.robot.hybrid.frozen_source import ROOT, write_json, bind, source_record
from rgbd_servoing.robot.hybrid.real_kinematics import RealKinematics
from rgbd_servoing.robot.hybrid.guards import observation_guards, validate_jacobian
from rgbd_servoing.robot.hybrid.trajectory import samples
from rgbd_servoing.robot.hybrid.d4_completed_prediction import CompletedD4Prediction, prediction_configuration

GOAL = ROOT / "data/phase3_2026-10-01/real_80mm_d4_goal_candidate/goal_candidate.json"
EXTRINSIC = ROOT / "src/rgbd_servoing/robot/config/real_camera_extrinsic.json"
HOME = ROOT / "src/rgbd_servoing/robot/config/ur10_home_pose.json"
STATIONARITY_CAPTURE_RETRIES = 3  # Three recaptures after the initial attempt.
# Observation-only allowance: controller goal time (2 s) plus the existing
# 5 s physical settling margin, with room for fresh ROS/TF reads.
STATIONARITY_WAIT_TIMEOUT_S = 10.0
STATIONARITY_POLL_INTERVAL_S = .05
TARGET_SETTLING_TIMEOUT_S = 10.0


class SettlingFreshnessError(RuntimeError):
    """No current settling sample yet; retry within the verification timeout."""


_d4_prediction_configuration = prediction_configuration


def prediction_configuration(mode, profile):
    if mode == 'completed-c2-mask':
        if profile != 'C2':
            raise ValueError('Completed C2 prediction requires C2 perception')
        return dict(a6_prediction_mode=mode)
    return _d4_prediction_configuration(mode, profile)


def perception_configuration(profile):
    """Explicit selection of existing frozen object-family completion flags."""
    if profile not in ("D4", "C2"):
        raise ValueError("--perception-profile must explicitly select D4 or C2")
    return dict(perception_profile=profile, enable_d4_top_surface_completion=profile == "D4",
                enable_c2_top_surface_completion=profile == "C2")


def match_measured_joint_stamp(messages, tf_stamp_ns, epoch_seconds):
    """Match one measured sample, allowing only epoch floating-time precision.

    TF's time conversion can round nanoseconds at contemporary epoch values.
    The measured diagnostic mismatch was 21 ns; adjacent samples are ~8 ms.
    No q interpolation or spatial FK tolerance relaxation is performed.
    """
    tolerance_ns = int(math.ceil(abs(np.spacing(float(epoch_seconds)))*1e9))
    matches = [m for m in messages if abs(m.header.stamp.to_nsec()-tf_stamp_ns) <= tolerance_ns]
    if len({m.header.stamp.to_nsec() for m in matches}) > 1:
        raise RuntimeError("Ambiguous measured samples at TF time representation precision")
    return (matches[-1] if matches else None), tolerance_ns


def load_goal(path=GOAL):
    goal = json.loads(Path(path).read_text())
    c2 = goal.get('perception_profile') == 'C2'
    if c2:
        from rgbd_servoing.robot.hybrid.real_c2 import validate_goal
        validate_goal(goal)
    k = dict(goal["intrinsics"], width=goal["image_size_px"][0], height=goal["image_size_px"][1])
    xy = np.asarray(goal["corners_normalized"], float)
    if xy.shape != (4, 2) or not np.isfinite(xy).all():
        raise ValueError("Desired goal requires four finite normalized corners")
    quad = xy*[k["fx"], k["fy"]]+[k["cx"], k["cy"]]
    if not np.all((quad >= [0, 0]) & (quad < [k["width"], k["height"]])):
        raise ValueError("Desired goal corners outside the image")
    if not np.allclose(quad, goal["solver"]["desired_ordered_corners_uv"], atol=1e-9, rtol=0):
        raise ValueError("Desired goal normalized and pixel corners disagree")
    vertices = np.asarray(goal["raster_polygon_vertices_rounded_px"], np.int32)
    if not np.array_equal(vertices, np.rint(quad).astype(np.int32)):
        raise ValueError("Desired goal raster vertices disagree with its corners")
    margin = float(np.min(np.column_stack([quad[:, 0], k["width"]-1-quad[:, 0],
                                           quad[:, 1], k["height"]-1-quad[:, 1]])))
    if margin < goal["policy"]["minimum_image_border_margin_px"]-1e-9:
        raise ValueError("Desired goal violates its required image border margin")
    mask = np.zeros((k["height"], k["width"]), np.uint8)
    cv2.fillConvexPoly(mask, vertices, 255)
    if goal.get('status') == 'offline_c2_trial04_measured_plane_approach_not_motion_approved':
        # The four auxiliary corners and the actual silhouette have distinct
        # purposes. Preserve the analytically transported measured raster.
        mask = cv2.imread(str(ROOT/goal['desired_mask']['path']), cv2.IMREAD_GRAYSCALE)
    desired = compute_moment_visual_features(mask, k)
    if c2:
        vector = np.array([*desired['centroid_normalized'], desired['inverse_sqrt_area'],
                           math.radians(desired['principal_angle_deg'])])
        saved = np.asarray(goal['desired_feature_vector_xg_yg_rho_theta_c2'], float)
        from rgbd_servoing.simulation.cube.utils.moment_visual_features import wrap_orientation_error_deg
        if (saved.shape != (4,) or not np.isfinite(saved).all()
                or not np.allclose(vector[:3], saved[:3], atol=1e-12, rtol=0)
                or abs(wrap_orientation_error_deg(math.degrees(saved[3]), desired['principal_angle_deg'], 'c2')) > 1e-8):
            raise ValueError('Stored C2 desired vector differs from exact raster/PCA features')
        from rgbd_servoing.robot.hybrid.real_c2 import IMAGE_GOAL_STATUS
        if goal.get('status') == IMAGE_GOAL_STATUS:
            image = goal['desired_image_features']
            actual = [*desired['centroid_px'], desired['area_px'], desired['area_normalized'], desired['inverse_sqrt_area']]
            recorded = np.asarray([*image['centroid_px'], image['area_px'], image['area_normalized'], image['rho']], float)
            try:
                image_theta = float(image['theta_c2_deg_mod_180'])
            except (TypeError, ValueError) as exc:
                raise ValueError('Image-only C2 orientation must be finite') from exc
            if (not math.isfinite(image_theta)
                    or not np.allclose(actual, recorded, atol=1e-10, rtol=0)
                    or abs(wrap_orientation_error_deg(image_theta, desired['principal_angle_deg'], 'c2')) > 1e-8
                    or abs(wrap_orientation_error_deg(desired['principal_angle_deg'], 90., 'c2')) > 1e-8):
                raise ValueError('Image-only C2 desired features differ from exact raster/vertical orientation')
    else:
        from rgbd_servoing.simulation.cube.utils import d4_edge_moment_ibvs as d4
        vector = np.array([*desired["centroid_normalized"], desired["inverse_sqrt_area"], d4.d4_edge_orientation_rad(quad)])
        if not np.allclose(vector, goal["desired_feature_vector_xg_yg_rho_theta_d4"], atol=1e-12, rtol=0):
            raise ValueError("Stored desired vector no longer matches its exact raster/quad")
    desired.update(xg=vector[0], yg=vector[1], rho=vector[2])
    return goal, k, mask, desired, quad


def goal_configuration(path, goal):
    """Record the selected artifact; corrections are already baked into its corners."""
    return dict(goal=source_record(path), goal_status=goal.get("status"),
        real_goal_correction=goal.get("real_goal_correction"),
        desired_goal_feature_vector=goal.get("desired_feature_vector_xg_yg_rho_theta_c2"
            if goal.get('perception_profile') == 'C2' else "desired_feature_vector_xg_yg_rho_theta_d4"))


class RealIO:
    def __init__(self, stack, root, live=True, urdf=None, snapshot=None, *, perception_profile, goal_path=GOAL,
                 a6_prediction_mode="valid-depth-hull", camera_acquisition="per-observation",
                 validation_projection="legacy", p2_blue_segmentation_v2=False,
                 red_workspace_reference=False):
        self.red_workspace_reference = bool(red_workspace_reference)
        if p2_blue_segmentation_v2 and perception_profile != 'D4':
            raise ValueError('P2 blue segmentation v2 is D4-only')
        self.p2_blue_segmentation_v2 = bool(p2_blue_segmentation_v2)
        if validation_projection not in ('legacy', 'batched'):
            raise ValueError('Unknown validation projection mode')
        if camera_acquisition not in ('per-observation', 'persistent'):
            raise ValueError('Unknown camera acquisition mode')
        if camera_acquisition == 'persistent' and not live:
            raise ValueError('Persistent camera acquisition requires live capture, not saved observations')
        self.camera_acquisition = camera_acquisition
        self.persistent_camera = None
        self.perception_config = perception_configuration(perception_profile)
        self.prediction_config = prediction_configuration(a6_prediction_mode, perception_profile)
        self.goal_path = Path(goal_path).expanduser().resolve()
        self.goal, self.intrinsics, self.goal_mask, self.desired, self.goal_quad = load_goal(self.goal_path)
        if self.red_workspace_reference:
            if (perception_profile != 'C2' or self.goal.get('object_color') != 'red'
                    or self.goal['object_dimensions_m'] != [.15, .05, .04]):
                raise ValueError('Workspace geometry is red C2 only')
        if self.goal.get("perception_profile", perception_profile) != perception_profile:
            raise ValueError("Selected real goal differs from the perception profile")
        self.goal_config = goal_configuration(self.goal_path, self.goal)
        self.stack, self.root, self.live = stack, Path(root), live
        self.measured_point_prediction = stack.geometry.predicted_mask_and_metrics
        projection_provenance = dict(validation_projection=validation_projection,
            validation_projection_source_sha256=hashlib.sha256(
                inspect.getsource(self.measured_point_prediction).encode()).hexdigest(),
            real_io_source=source_record(Path(__file__)),
            validation_projection_adapter=(source_record(Path(__file__).with_name('batched_projection.py'))
                if validation_projection == 'batched' else None))
        if self.p2_blue_segmentation_v2:
            from rgbd_servoing.robot.hybrid import p2_blue_segmentation
            projection_provenance.update(p2_blue_segmentation_v2=True,
                p2_segmentation_configuration=p2_blue_segmentation.CONFIG,
                p2_segmentation_source=source_record(Path(p2_blue_segmentation.__file__)))
        if validation_projection == 'batched':
            from rgbd_servoing.robot.hybrid.batched_projection import select_projection
            self.measured_point_prediction = select_projection(self.measured_point_prediction, 'batched')
        self.completed_prediction = None
        self.completed_prediction_input = None
        if a6_prediction_mode in ("completed-d4-mask", "completed-c2-mask"):
            def completed_prediction(points, pose, angle):
                if self.completed_prediction_input is None:
                    raise RuntimeError("No fresh completed D4 prediction geometry")
                if self.completed_prediction is None:
                    model = CompletedD4Prediction
                    if a6_prediction_mode == 'completed-c2-mask':
                        from rgbd_servoing.robot.hybrid.c2_optimized_execution import CompletedC2Prediction
                        model = CompletedC2Prediction
                    self.completed_prediction = model(**self.completed_prediction_input)
                return self.completed_prediction(points, pose, angle)
            bind(stack.geometry, "predicted_mask_and_metrics", completed_prediction)
        self.snapshot = Path(snapshot) if snapshot else None
        self.root.mkdir(parents=True, exist_ok=True)
        self.mount = load_ee_T_camera_optical(EXTRINSIC)
        if live:
            self._init_ros()
            import rospy
            self.xml = rospy.get_param("/robot_description")
        else:
            if urdf is None or self.snapshot is None:
                raise ValueError("Saved shadow needs explicit --urdf and --snapshot-dir")
            self.xml = Path(urdf).read_text()
        self.kin = RealKinematics(self.xml, stack, self.mount)
        (self.root / "robot_description.urdf").write_text(self.xml)
        self.home = np.asarray(json.loads(HOME.read_text())["positions_rad"])
        self.capture_index = 0
        # The accepted real depth recovery is sensor I/O only. It is attempted
        # after the exact frozen sampler raises its documented depth exception.
        from rgbd_servoing.robot.scripts.diagnostics import compare_square_derivative as real_depth
        original = stack.corner.sample_depth_at_uv_ibvs
        def hardware_depth(depth, quad, mask=None, **kwargs):
            return real_depth.sample_depth_at_uv_real_robust(depth, quad, mask,
                {**stack.corner._globals, "sample_depth_at_uv_ibvs": original},
                self.current_perception, self.intrinsics)
        if live or self.snapshot is not None:
            bind(stack.corner, "sample_depth_at_uv_ibvs", hardware_depth)
        write_json(self.root / "input_provenance.json", dict(
            live=live, saved_snapshot=str(self.snapshot) if self.snapshot else None,
            extrinsic=source_record(EXTRINSIC), home=source_record(HOME),
            urdf_sha256=hashlib.sha256(self.xml.encode()).hexdigest(),
            object_dimensions_m=self.goal["object_dimensions_m"],
            camera_frame="base_link_T_camera_3d_link_optical", base_frame="base_link",
            no_automatic_home=True, no_speed_commands=True, camera_acquisition=camera_acquisition,
            **self.perception_config, **self.prediction_config, **self.goal_config, **projection_provenance))

    def close(self):
        """Release only camera resources; never sends a robot command."""
        camera = getattr(self, 'persistent_camera', None)
        if camera is not None:
            try:
                camera.close()
            finally:
                write_json(self.root / 'camera_session.json', camera.stats)

    def _init_ros(self):
        os.environ.setdefault("ROS_LOG_DIR", "/tmp/frozen_A6_A7_A8_ros_logs")
        import rospy
        import tf2_ros
        if not rospy.core.is_initialized():
            rospy.init_node("real_frozen_hybrid_observer", anonymous=True, disable_rosout=True, disable_signals=True)
        from sensor_msgs.msg import JointState
        self.joint_history = deque(maxlen=512)
        self.joint_subscriber = rospy.Subscriber("/ur_driver/joint_states", JointState,
            lambda msg: self.joint_history.append(msg), queue_size=512)
        self.tf = tf2_ros.Buffer(cache_time=rospy.Duration(10), debug=False)
        self.listener = tf2_ros.TransformListener(self.tf)
        if not self.tf.can_transform("base_link", "ee_link", rospy.Time(0), rospy.Duration(5)):
            raise RuntimeError("Read-only FK/TF observation unavailable")

    def joint_state(self, synchronize_tf=False, newer_than_ros_nanoseconds=None):
        if not self.live:
            state = json.loads((self.snapshot / "joint_velocity_shadow/joint_state_used.json").read_text())
            return state
        import rospy
        from sensor_msgs.msg import JointState
        msg = rospy.wait_for_message("/ur_driver/joint_states", JointState, timeout=2)
        paired_tf_stamp_ns = None
        representation_tolerance_ns = None
        if synchronize_tf:
            # robot_state_publisher can throttle TF below the joint-state rate.
            # Evaluating interpolated TF at an arbitrary encoder-noise sample
            # need not equal that sample's FK. Use the exact measured message
            # whose timestamp generated the latest common dynamic TF instead.
            # Only epoch floating-time rounding is allowed; no fabricated q.
            deadline = time.monotonic()+2
            while True:
                stamp = self.tf.lookup_transform("base_link", "ee_link", rospy.Time(0), rospy.Duration(2)).header.stamp
                matched, representation_tolerance_ns = match_measured_joint_stamp(
                    tuple(self.joint_history), stamp.to_nsec(), stamp.to_sec())
                if matched is not None and (newer_than_ros_nanoseconds is None
                        or matched.header.stamp.to_nsec() > newer_than_ros_nanoseconds):
                    msg = matched
                    paired_tf_stamp_ns = stamp.to_nsec()
                    break
                if time.monotonic() >= deadline:
                    stamps = [m.header.stamp.to_nsec() for m in tuple(self.joint_history)]
                    nearest = sorted(stamps, key=lambda t: abs(t-stamp.to_nsec()))[:5]
                    write_json(self.root / "tf_pairing_failure.json", dict(
                        tf_stamp_nanoseconds=stamp.to_nsec(), nearest_joint_stamp_nanoseconds=nearest,
                        signed_difference_nanoseconds=[t-stamp.to_nsec() for t in nearest],
                        TF_frame="base_link to ee_link", joint_topic="/ur_driver/joint_states"))
                    raise RuntimeError("No fresh exact measured joint-state sample for latest dynamic TF timestamp; "
                                       f"nearest differences ns: {[t-stamp.to_nsec() for t in nearest]}")
                rospy.sleep(.01)
        if msg.header.stamp.to_sec() <= 0 or abs((rospy.Time.now()-msg.header.stamp).to_sec()) > 1:
            raise RuntimeError("Missing/stale joint-state timestamp")
        if newer_than_ros_nanoseconds is not None and msg.header.stamp.to_nsec() <= newer_than_ros_nanoseconds:
            raise RuntimeError("Joint state is not newer than the capture acquisition boundary")
        q = named_vector(msg.name, msg.position)
        velocity = named_vector(msg.name, msg.velocity)
        return dict(joint_names=list(JOINT_ORDER), positions_rad=q.tolist(),
            velocities_rad_s=velocity.tolist(), stamp_ros_seconds=msg.header.stamp.to_sec(),
            stamp_ros_nanoseconds=msg.header.stamp.to_nsec(), tf_timestamp_paired=synchronize_tf,
            paired_tf_stamp_nanoseconds=paired_tf_stamp_ns,
            epoch_time_representation_tolerance_ns=representation_tolerance_ns,
            observation_monotonic=time.monotonic(), source="read-only /ur_driver/joint_states", approximate=False)

    def _settling_joint_state(self, timeout_s):
        """Read current encoders without RGB-D acquisition or TF pairing rules."""
        if not self.live:
            raise RuntimeError("Physical settling verification requires live joint states")
        import rospy
        from sensor_msgs.msg import JointState
        try:
            msg = rospy.wait_for_message("/ur_driver/joint_states", JointState, timeout=timeout_s)
        except rospy.ROSInterruptException:
            raise
        except rospy.ROSException as exc:
            raise SettlingFreshnessError(f"Settling joint-state read unavailable: {exc}") from exc
        if msg.header.stamp.to_sec() <= 0 or abs((rospy.Time.now()-msg.header.stamp).to_sec()) > 1:
            raise SettlingFreshnessError("Missing/stale settling joint-state timestamp")
        q = named_vector(msg.name, msg.position)
        velocity = named_vector(msg.name, msg.velocity)
        return dict(joint_names=list(JOINT_ORDER), positions_rad=q.tolist(),
            velocities_rad_s=velocity.tolist(), stamp_ros_seconds=msg.header.stamp.to_sec(),
            stamp_ros_nanoseconds=msg.header.stamp.to_nsec(), tf_timestamp_paired=False,
            paired_tf_stamp_nanoseconds=None, epoch_time_representation_tolerance_ns=None,
            observation_monotonic=time.monotonic(), source="read-only /ur_driver/joint_states", approximate=False)

    def verify_stationary_at(self, q_target):
        """Poll strictly newer encoders within this verification's own deadline."""
        start = time.monotonic()
        report = dict(max_position_error_rad=None, max_abs_velocity_rad_s=None,
                      attempts=0, elapsed_s=0., position_tolerance_rad=1e-3,
                      velocity_tolerance_rad_s=1e-3, verification_start_stamp_nanoseconds=None,
                      last_accepted_stamp_nanoseconds=None, fresh_samples=0,
                      rejected_freshness_samples=0, final_freshness_reason="no_sample_received")
        failure = None
        try:
            target = np.asarray(q_target, float)
            if target.shape != (6,) or not np.isfinite(target).all():
                raise ValueError("Missing/nonfinite six-joint settling target")
            import rospy
            boundary = rospy.Time.now().to_nsec()
            report["verification_start_stamp_nanoseconds"] = boundary
            while time.monotonic()-start < TARGET_SETTLING_TIMEOUT_S:
                report["attempts"] += 1
                remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-start)
                if remaining <= 0:
                    break
                try:
                    state = self._settling_joint_state(timeout_s=min(2., remaining))
                    stamp = state["stamp_ros_nanoseconds"]
                    if stamp <= boundary:
                        reason = ("sample_not_newer_than_verification_start" if report["fresh_samples"] == 0
                                  else "sample_not_newer_than_previous_verification_sample")
                        raise SettlingFreshnessError(reason)
                except SettlingFreshnessError as exc:
                    report["rejected_freshness_samples"] += 1
                    report["final_freshness_reason"] = str(exc)
                else:
                    # Only accepted samples advance the watermark. A delayed
                    # message can be fresh even if it predates this poll call.
                    boundary = stamp
                    report.update(last_accepted_stamp_nanoseconds=stamp,
                                  fresh_samples=report["fresh_samples"]+1,
                                  final_freshness_reason="fresh_verification_sample")
                    q = named_vector(state["joint_names"], state["positions_rad"])
                    v = named_vector(state["joint_names"], state["velocities_rad_s"])
                    report.update(max_position_error_rad=float(np.max(abs(q-target))),
                                  max_abs_velocity_rad_s=float(np.max(abs(v))), elapsed_s=time.monotonic()-start)
                    if (report["elapsed_s"] < TARGET_SETTLING_TIMEOUT_S
                            and report["max_position_error_rad"] <= 1e-3
                            and report["max_abs_velocity_rad_s"] <= 1e-3):
                        report["passed"] = True
                        self.last_settling_verification = report.copy()
                        return dict(state, settling_verification=report.copy())
                remaining = TARGET_SETTLING_TIMEOUT_S-(time.monotonic()-start)
                if remaining > 0:
                    time.sleep(min(.05, remaining))
        except Exception as exc:
            # Malformed data and shutdown remain failures. Freshness transients
            # above wait through the full bounded physical settling interval.
            failure = exc
        report.update(passed=False, elapsed_s=time.monotonic()-start)
        self.last_settling_verification = report.copy()
        detail = "; "+str(failure) if failure is not None else ""
        raise RuntimeError("Target not reached/stationary to hardware 1e-3 rad/rad-s tolerance: "
            f"max_position_error_rad={report['max_position_error_rad']}, "
            f"max_abs_velocity_rad_s={report['max_abs_velocity_rad_s']}, "
            f"attempts={report['attempts']}, elapsed_s={report['elapsed_s']:.6f}, "
            f"final_freshness_reason={report['final_freshness_reason']}"+detail) from failure

    def verify_execution_contract(self):
        if not self.live:
            raise RuntimeError("Execution refused on offline evidence")
        import rospy
        from controller_manager_msgs.srv import ListControllers
        name = "/ur_driver/controller_manager/list_controllers"
        rospy.wait_for_service(name, timeout=2)
        states = rospy.ServiceProxy(name, ListControllers)().controller
        intended = [c for c in states if c.name == "vel_based_pos_traj_controller"]
        if len(intended) != 1 or intended[0].state != "running":
            raise RuntimeError("Required position-trajectory controller is not already running; no automatic switch")
        if intended[0].type != "velocity_controllers/JointTrajectoryController":
            raise RuntimeError("Running controller type differs from the reviewed quintic trajectory interface")
        resources = [r for group in intended[0].claimed_resources for r in group.resources]
        if set(resources) != set(JOINT_ORDER):
            raise RuntimeError("Trajectory controller does not claim exactly the six named arm joints")
        for c in states:
            if c.state == "running" and c.name != intended[0].name:
                resources = [r for group in c.claimed_resources for r in group.resources]
                if set(JOINT_ORDER).intersection(resources):
                    raise RuntimeError(f"Another running controller claims UR10 joints: {c.name}")
        code, _, system = rospy.get_master().getSystemState()
        if code != 1:
            raise RuntimeError("Cannot verify ROS command ownership")
        if any(nodes and topic in ("/ur_driver/joint_speed", "/ur_driver/URScript",
                                  "/ur_driver/vel_based_pos_traj_controller/command")
               for topic, nodes in system[0]):
            raise RuntimeError("Competing speed/URScript/trajectory-command publisher exists")
        for suffix in ("/goal", "/cancel"):
            topic = "/ur_driver/vel_based_pos_traj_controller/follow_joint_trajectory"+suffix
            if any(t == topic and any(n != rospy.get_name() for n in nodes) for t, nodes in system[0]):
                raise RuntimeError("Another trajectory action client owns a command channel")

    def _fresh_capture_joint_state(self):
        # TF pairing may otherwise choose a buffered pre-capture sample even
        # after wait_for_message receives a fresh encoder message. Require the
        # exact measured/TF sample to be newer than this read's ROS boundary.
        import rospy
        boundary = rospy.Time.now().to_nsec()
        return self.joint_state(synchronize_tf=True, newer_than_ros_nanoseconds=boundary)

    def _wait_for_stationary_capture(self):
        start = time.monotonic()
        report = dict(attempts=0, elapsed_s=0., max_observed_velocity_rad_s=None,
            final_max_abs_velocity_rad_s=None, timeout_s=STATIONARITY_WAIT_TIMEOUT_S,
            poll_interval_s=STATIONARITY_POLL_INTERVAL_S, velocity_tolerance_rad_s=1e-3,
            passed=False, timeout_reason=None, failure_reason=None)
        def record_wait():
            self.last_pre_capture_stationarity_wait = report.copy()
            write_json(self.root / f"pre_capture_stationarity_wait_{self.capture_index:03d}.json", report)
        try:
            while time.monotonic()-start < STATIONARITY_WAIT_TIMEOUT_S:
                report["attempts"] += 1
                state = self._fresh_capture_joint_state()
                velocity = named_vector(state["joint_names"], state["velocities_rad_s"])
                maximum = float(np.max(abs(velocity)))
                report.update(elapsed_s=time.monotonic()-start, final_max_abs_velocity_rad_s=maximum,
                    max_observed_velocity_rad_s=max(report["max_observed_velocity_rad_s"] or 0., maximum))
                if report["elapsed_s"] < STATIONARITY_WAIT_TIMEOUT_S and maximum <= 1e-3:
                    report["passed"] = True
                    record_wait()
                    return dict(state, pre_capture_stationarity_wait=report.copy())
                if report["elapsed_s"] >= STATIONARITY_WAIT_TIMEOUT_S:
                    break
                time.sleep(STATIONARITY_POLL_INTERVAL_S)
        except Exception as exc:
            # Stale/malformed/unavailable state is a guard failure, not settling.
            report.update(elapsed_s=time.monotonic()-start, failure_reason=f"{type(exc).__name__}: {exc}")
            record_wait()
            raise
        report.update(elapsed_s=time.monotonic()-start,
            timeout_reason=("fresh_sample_arrived_after_timeout" if report["final_max_abs_velocity_rad_s"] is not None
                and report["final_max_abs_velocity_rad_s"] <= 1e-3 else "velocity_did_not_settle_before_timeout"))
        record_wait()
        raise RuntimeError("Pre-capture stationary joint-state acquisition timed out; no RGB-D frame accepted; "
            f"attempts={report['attempts']}, elapsed_s={report['elapsed_s']:.6f}, "
            f"max_observed_velocity_rad_s={report['max_observed_velocity_rad_s']}, "
            f"final_max_abs_velocity_rad_s={report['final_max_abs_velocity_rad_s']}, "
            f"timeout_reason={report['timeout_reason']}")

    def capture(self):
        if not self.live:
            return self._capture_once()
        for attempt in range(1, STATIONARITY_CAPTURE_RETRIES+2):
            before = self._wait_for_stationary_capture()
            observation = self._capture_once(before, attempt)
            failed = observation["physical_observation_guards"]["failed"]
            if "stationary_capture" not in failed:
                return observation
            # Never return a moving observation to policy/target computation.
            # Other guard failures are not recoverable stationarity retries.
            if failed != ["stationary_capture"]:
                raise RuntimeError("Non-stationary capture also fails physical interlocks; no retry: "+", ".join(failed))
            if attempt == STATIONARITY_CAPTURE_RETRIES+1:
                raise RuntimeError("Capture stationarity retries exhausted; no observation accepted or target computed")
            print(f"Rejected non-stationary RGB-D capture {observation['metric_dir']}; "
                  f"waiting before recapture {attempt}/{STATIONARITY_CAPTURE_RETRIES}", flush=True)

    def _extract_perception(self, capture, perception, *, recovery_prior=None):
        """Use the same production extractor for live and saved RGB-D frames."""
        if getattr(self, 'red_workspace_reference', False):
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import extract_rgb
            extract_rgb(capture, perception)
            return
        config = self.perception_config
        flag = ("--enable-d4-top-surface-completion" if config["perception_profile"] == "D4"
                else "--enable-c2-top-surface-completion")
        cmd = [sys.executable, str(ROOT / "src/rgbd_servoing/robot/adapters/perception/real_target_association.py"),
               "--rgb", str(capture / "rgb.png"), "--depth", str(capture / "depth.npy"),
               "--out", str(perception), flag]
        if getattr(self, 'p2_blue_segmentation_v2', False):
            cmd.append('--p2-blue-segmentation-v2')
        if recovery_prior is not None:
            if config['perception_profile'] not in ('D4', 'C2'):
                raise ValueError('A6 association recovery requires D4 or C2')
            cmd.extend(['--a6-target-prior', str(recovery_prior)])
        subprocess.run(cmd, check=True, timeout=30)
        perception.mkdir(parents=True, exist_ok=True)
        write_json(perception / "perception_configuration.json", dict(self.perception_config,
            extractor_command=cmd, saved_frame_replay=not self.live))

    def _capture_once(self, before=None, stationarity_attempt=1):
        output = self.root / f"observation_{self.capture_index:03d}"
        output.mkdir(exist_ok=False)
        if before is None:
            before = self.joint_state(synchronize_tf=self.live)
        start = time.monotonic()
        if self.live:
            capture = output / "capture"
            if getattr(self, 'camera_acquisition', 'per-observation') == 'persistent':
                from rgbd_servoing.robot.hybrid.kinect_worker_session import KinectWorkerSession
                if self.persistent_camera is None:
                    self.persistent_camera = KinectWorkerSession()
                self.persistent_camera.capture_to(capture, timeout_s=30.)
                write_json(self.root / 'camera_session.json', self.persistent_camera.stats)
            else:
                subprocess.run([sys.executable, str(ROOT / "scripts/capture_azure_kinect_rgbd.py"),
                                "--out", str(capture), "--warmup", "10"], check=True, timeout=30)
        else:
            capture = self.snapshot / "capture"
        camera_finished = time.monotonic()
        perception = output / "target_association"
        perception_started = time.monotonic()
        self._extract_perception(capture, perception)
        perception_finished = time.monotonic()
        after = self._fresh_capture_joint_state() if self.live else self.joint_state()
        observation = self.from_capture(capture, perception, after, output)
        observation.update(self.perception_config)
        q0 = named_vector(before["joint_names"], before["positions_rad"])
        v0 = named_vector(before["joint_names"], before["velocities_rad_s"])
        v1 = named_vector(after["joint_names"], after["velocities_rad_s"])
        stationary = bool(np.max(abs(q0-observation["q"])) <= 1e-3
                          and max(np.max(abs(v0)), np.max(abs(v1))) <= 1e-3)
        observation.update(stationary_capture=stationary,
            home_max_abs_error_rad=float(np.max(abs(observation["q"]-self.home))),
            capture_before_joint_state=before, capture_after_joint_state=after,
            capture_started_monotonic=start, capture_finished_monotonic=time.monotonic(),
            camera_acquisition=getattr(self, 'camera_acquisition', 'per-observation'),
            capture_stage_timings=dict(camera_acquisition_and_save_s=camera_finished-start,
                perception_subprocess_s=perception_finished-perception_started))
        self.last_capture_finished_monotonic = observation["capture_finished_monotonic"]
        observation["physical_observation_guards"] = observation_guards(observation)
        if self.live:
            observation["stationarity_acquisition"] = dict(attempt=stationarity_attempt,
                retry_limit=STATIONARITY_CAPTURE_RETRIES, wait_timeout_s=STATIONARITY_WAIT_TIMEOUT_S,
                pre_capture_wait=before.get("pre_capture_stationarity_wait"),
                status="accepted" if stationary else "rejected")
        # Avoid duplicating full arrays in JSON; files preserve original pixels.
        write_json(output / "observation.json", {k: v for k, v in observation.items()
            if k not in ("mask", "depth_m", "top_points_base")})
        np.save(output / "top_points_base.npy", observation["top_points_base"])
        self.capture_index += 1
        return observation

    def from_capture(self, capture, perception, state, output):
        # Failed acquisition must not leave a previous frame's model usable.
        self.completed_prediction = None
        self.completed_prediction_input = None
        capture_metadata = json.loads((capture / "metadata.json").read_text())
        p = json.loads((perception / "summary.json").read_text())
        for key in ("d4", "c2"):
            enabled = bool(p.get(f"{key}_top_surface_completion", {}).get("enabled", False))
            if enabled != self.perception_config[f"enable_{key}_top_surface_completion"]:
                raise ValueError("Extractor completion configuration differs from explicit perception profile")
        p.update(self.perception_config)
        self.current_perception = p
        for key in ("rgb", "depth"):
            path = Path(p[key])
            if not path.is_absolute():
                path = ROOT / path
            if path.resolve() != (capture / ("rgb.png" if key == "rgb" else "depth.npy")).resolve():
                raise ValueError("Perception/capture provenance mismatch")
        mask_path = perception / "top_surface_mask.png"
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        depth_raw = np.load(capture / "depth.npy", allow_pickle=False)
        if raw_mask is None or raw_mask.shape != (720, 1280) or depth_raw.shape != raw_mask.shape:
            raise ValueError("RGB-D/mask resolution mismatch")
        if depth_raw.dtype != np.uint16 or p["depth_scale"] != .001 or p["depth_mode"] != "mm_to_m":
            raise ValueError("Azure aligned uint16 millimetre depth required")
        mask = (raw_mask > 0).astype(np.uint8)*255
        depth = depth_raw.astype(np.float32)*.001
        label = f"real_{self.capture_index:03d}"
        np.save(output / f"{label}_depth.npy", depth)
        q = named_vector(state["joint_names"], state["positions_rad"])
        jac = self.kin.record(q)
        write_json(output / "jacobian.json", jac)
        write_json(output / "joint_state.json", state)
        base_T_ee = np.asarray(jac["base_T_ee_link"])
        base_T_camera = base_T_ee @ self.mount
        fk_verified = jac["independent_check"]["passed"]
        tf_check = None
        if self.live:
            import rospy
            nanoseconds = state["paired_tf_stamp_nanoseconds"]
            stamp = rospy.Time(nanoseconds//1000000000, nanoseconds%1000000000)
            transform = self.tf.lookup_transform("base_link", "ee_link", stamp, rospy.Duration(2))
            t = transform.transform
            observed = np.eye(4)
            quaternion = np.array([t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z])
            if not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-8):
                raise ValueError("TF quaternion is not unit length")
            observed[:3, :3] = self.stack.initializer.quat_wxyz_to_matrix(quaternion)
            observed[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
            tf_check = dict(tf_matrix=observed, fk_matrix=base_T_ee,
                joint_stamp_nanoseconds=state["stamp_ros_nanoseconds"], tf_stamp_nanoseconds=transform.header.stamp.to_nsec(),
                measured_sample_timestamp_pairing=state["tf_timestamp_paired"],
                timestamp_difference_ns=state["stamp_ros_nanoseconds"]-transform.header.stamp.to_nsec(),
                epoch_time_representation_tolerance_ns=state["epoch_time_representation_tolerance_ns"],
                max_abs_matrix_residual=float(np.max(abs(base_T_ee-observed))),
                position_residual_m=float(np.linalg.norm(base_T_ee[:3, 3]-observed[:3, 3])),
                matrix_absolute_tolerance=1e-5, passed=bool(np.allclose(base_T_ee, observed, atol=1e-5, rtol=0)))
            fk_verified &= tf_check["passed"]
        s = self.stack
        moments = compute_moment_visual_features(mask, self.intrinsics)
        quad = s.corner.extract_quad_from_mask_ibvs(mask)
        aligned, rmse, alignment = s.corner.align_goal_quad_to_current_ibvs(quad, self.goal_quad, return_diagnostics=True)
        workspace = None
        if getattr(self, 'red_workspace_reference', False):
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import geometry, plane_depths
            workspace = geometry(self, capture, perception, dict(intrinsics=self.intrinsics,
                                                     base_T_camera=base_T_camera))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            from rgbd_servoing.robot.adapters.perception.real_target_association import FROZEN
            p['features'], _ = FROZEN.features_from_mask(mask)
            moments = compute_moment_visual_features(mask, self.intrinsics)
            quad = s.corner.extract_quad_from_mask_ibvs(mask)
            aligned, rmse, alignment = s.corner.align_goal_quad_to_current_ibvs(quad, self.goal_quad, return_diagnostics=True)
            n = workspace['top_plane_camera']['normal']
            p['plane_info'] = dict(**{'plane_normal_'+axis: n[i] for i, axis in enumerate('xyz')},
                plane_d=workspace['top_plane_camera']['d'], ransac_distance_threshold=.006,
                plane_source=workspace['selected_surface_source'],
                independent_table_measured_inliers=workspace.get('table_measured_inliers'))
            p['workspace_reference_policy'] = workspace['policy']
            write_json(perception/'workspace_surface.json', workspace)
            write_json(perception/'summary.json', p)
            depths, _ = plane_depths(workspace, quad, self.intrinsics)
            depth_info = [dict(corner_index=i, final_depth_m=float(z),
                real_depth_recovery_method='independent_measured_workspace_plus_known_height',
                model_depth_not_sensor_measurement=True) for i, z in enumerate(depths)]
        else:
            depths, depth_info = s.corner.sample_depth_at_uv_ibvs(depth, quad, mask=mask)
        matrix, error = s.corner.build_corner_L_and_error_ibvs(quad, aligned, depths)
        singular = np.linalg.svd(matrix, compute_uv=False)
        rank = int(np.linalg.matrix_rank(matrix, tol=1e-8))
        condition = float(singular[0]/singular[-1]) if singular[-1] > 1e-12 else math.inf
        f = p["features"]
        margin = min(f["bbox_x"], f["bbox_y"], 1280-(f["bbox_x"]+f["bbox_w"]), 720-(f["bbox_y"]+f["bbox_h"]))
        centroid_error = np.asarray(moments["centroid_px"])-self.desired["centroid_px"]
        coarse = dict(label=label, rgb_path=str(capture / "rgb.png"), depth_path=str(output / f"{label}_depth.npy"),
            mask_path=str(mask_path), moment_centroid_px=moments["centroid_px"],
            centroid_px=[f["cx"], f["cy"]], area_px=float(f["area"]),
            moment_area_px=moments["area_px"], raw_principal_theta_deg=moments["principal_angle_deg"],
            desired_goal_principal_theta_deg=self.desired["principal_angle_deg"],
            depth_statistics=s.geometry.depth_statistics(depth, mask), visibility_margin_px=float(margin),
            current_ordered_corners_uv=quad, aligned_goal_ordered_corners_uv=aligned,
            ordered_corner_errors_px=quad-aligned, ordered_corner_rmse_norm=float(rmse),
            ordered_corner_rmse_px=float(np.sqrt(np.mean(np.sum((quad-aligned)**2, axis=1)))),
            corner_alignment=alignment, corner_depths_m=depths, corner_depth_diagnostics=depth_info,
            generated_goal_centroid_error_uv_px=centroid_error,
            generated_goal_centroid_error_px=float(np.linalg.norm(centroid_error)),
            interaction_matrix_rank=rank, interaction_matrix_condition=condition,
            pose={"arm_joints_rad": q, "camera_T_world_convention_matrix": s.geometry.world_camera_optical_to_saved_camera_prim_pose(base_T_camera)},
            live_camera_convention_audit={"final_mount_consistency_pass": bool(fk_verified)},
            safety_gates=dict(mask_valid=bool(moments["mask_valid"]), corners_extractable=True,
                corner_depths_valid=bool(np.isfinite(depths).all()), interaction_rank_6=rank == 6,
                interaction_condition_below_100=condition < s.initializer.HANDOFF_MAX_L_COND,
                visibility_margin_above_10_px=margin > s.initializer.HANDOFF_MIN_BBOX_MARGIN_PX,
                area_in_handoff_range=s.initializer.HANDOFF_MIN_AREA_PX <= float(f["area"]) <= s.initializer.HANDOFF_MAX_AREA_PX,
                actual_pose_ok=bool(fk_verified), frozen_initializer_handoff_ok=False))
        if getattr(s, 'perception_profile', 'D4') != 'C2':
            s.a6._apply_d4_orientation_metric(coarse)
        else:
            from rgbd_servoing.robot.hybrid.real_c2 import orientation_metrics
            coarse.update(orientation_metrics(coarse))
        if workspace is not None:
            v, u = np.where(mask > 0)
            model_z, _ = plane_depths(workspace, np.c_[u, v], self.intrinsics)
            coarse['measured_object_depth_statistics'] = dict(coarse['depth_statistics'])
            coarse['depth_statistics'].update(minimum_m=float(model_z.min()), maximum_m=float(model_z.max()),
                median_m=float(np.median(model_z)), mean_m=float(model_z.mean()), standard_deviation_m=float(model_z.std()),
                metric_geometry_source='workspace_top_model_not_measured_object_depth')
        s.core.enrich_measured_state(coarse, self.desired)
        if workspace is None:
            points = s.initializer.backproject_masked_points(depth, mask,
                min_depth=s.initializer.CORNER_MIN_DEPTH, max_depth=s.initializer.CORNER_MAX_DEPTH, max_points=30000)
            points_base = points @ base_T_camera[:3, :3].T + base_T_camera[:3, 3]
        else:
            v, u = np.where(mask > 0)
            stride = max(1, int(np.ceil(len(u)/30000)))
            z, rays = plane_depths(workspace, np.c_[u[::stride], v[::stride]], self.intrinsics)
            points_base = (rays*z[:, None]) @ base_T_camera[:3, :3].T+base_T_camera[:3, 3]
        if self.prediction_config["a6_prediction_mode"] in ("completed-d4-mask", "completed-c2-mask"):
            # Validate/model lazily on the A6 prediction path only. A8 retains
            # its original measured-state admission without a new plane gate.
            self.completed_prediction_input = dict(mask=mask.copy(), camera=base_T_camera.copy(),
                plane=p.get("plane_info"), intrinsics=self.intrinsics, stack=s)
        return dict(label=label, metric_dir=output, mask_path=mask_path, mask=mask, depth_m=depth,
            intrinsics=self.intrinsics, q=q, joint_state=state, jacobian=jac,
            base_T_camera=base_T_camera, base_T_ee=base_T_ee, top_points_base=points_base,
            coarse_state=coarse, perception=p, capture_metadata=capture_metadata,
            tf_fk_check=tf_check,
            fk_verified=bool(fk_verified), live=self.live, **self.prediction_config, **self.goal_config,
            **(dict(red_workspace_reference=True, workspace_surface=workspace,
                    top_points_source='workspace_top_model_not_measured_object_depth')
               if workspace is not None else {}))

    def map_delta(self, observation, camera_increment, limit):
        return self.kin.map_delta(observation["q"], camera_increment, limit)

    def _recover_a6_target(self, observation, previous):
        """Reprocess alternatives from this exact RGB-D pair; never capture or move."""
        output = Path(observation['metric_dir']) / 'a6_target_recovery'
        output.mkdir(exist_ok=False)
        mask_path = output / 'previous_accepted_mask.png'
        if not cv2.imwrite(str(mask_path), previous['mask']):
            raise RuntimeError('Could not record accepted target prior')
        rgb = Path(observation['perception']['rgb'])
        capture = (rgb if rgb.is_absolute() else ROOT / rgb).resolve().parent
        prior_path = output / 'prior.json'
        identity = (dict(perception_profile='C2', object_color=self.goal['object_color'],
                         object_dimensions_m=self.goal['object_dimensions_m'])
                    if self.perception_config['perception_profile'] == 'C2' else {})
        write_json(prior_path, {**{k: v for k, v in previous.items() if k != 'mask'}, **identity,
            'mask_path': str(mask_path.resolve()),
            'current_base_T_camera': observation['base_T_camera'],
            'current_rgb': str((capture / 'rgb.png').resolve()),
            'current_depth': str((capture / 'depth.npy').resolve()),
            'current_joint_state': observation['joint_state']})
        perception = output / 'target_association'
        self._extract_perception(capture, perception, recovery_prior=prior_path)
        rebuilt = self.from_capture(capture, perception, observation['joint_state'], output)
        # Keep the capture's original stationarity/freshness evidence and index.
        candidate = dict(observation)
        candidate.update(rebuilt)
        candidate['metric_dir'] = observation['metric_dir']
        candidate['label'] = observation['label']
        candidate['coarse_state']['label'] = observation['coarse_state']['label']
        candidate['coarse_state']['safety_gates']['actual_pose_ok'] &= (
            observation['coarse_state']['safety_gates']['actual_pose_ok'])
        candidate['physical_observation_guards'] = observation_guards(candidate)
        if not candidate['physical_observation_guards']['passed']:
            raise RuntimeError(f'Recovered target fails observation guards: {candidate["physical_observation_guards"]}')
        return candidate

    def verify_a6_target_continuity(self, observation):
        """Reject identity loss before A6 ranking; never use a rejected frame as reference."""
        if getattr(self, 'red_workspace_reference', False):
            from rgbd_servoing.robot.hybrid.red_workspace_c2 import continuity, continuity_reference, validate_observation
            validate_observation(observation)
            previous = getattr(self, '_a6_target_reference', None)
            report = (continuity(previous, observation) if previous is not None
                      else dict(passed=True, status='initial_red_workspace_reference'))
            observation['a6_target_continuity'] = report
            guards = observation['physical_observation_guards']
            guards['checks']['a6_target_continuity'] = report['passed']
            if not report['passed']:
                guards['passed'] = False
                guards['failed'].append('a6_target_continuity')
                self.completed_prediction = self.completed_prediction_input = None
                raise RuntimeError('Red workspace target continuity failed: '+str(report))
            self._a6_target_reference = continuity_reference(observation)
            write_json(Path(observation['metric_dir'])/'observation.json',
                {k: v for k, v in observation.items() if k not in ('mask', 'depth_m', 'top_points_base')})
            return
        if (self.perception_config['perception_profile'] not in ('D4', 'C2')
                or not observation['physical_observation_guards']['passed']):
            return
        from rgbd_servoing.robot.hybrid import a6_target_continuity
        previous = getattr(self, '_a6_target_reference', None)
        try:
            report = (a6_target_continuity.check(previous, observation) if previous is not None
                      else dict(passed=True, status='initial_reference_no_temporal_identity_check'))
            if previous is not None and not report['passed']:
                recovery = dict(attempted=True, original_continuity=report,
                    original_mask_path=str(observation['mask_path']), same_rgbd_capture=True,
                    derived_directory=str(Path(observation['metric_dir']) / 'a6_target_recovery'))
                observation['a6_target_recovery'] = recovery
                try:
                    candidate = self._recover_a6_target(observation, previous)
                    # Independent final check on the completed, newly extracted
                    # mask. Association ranking cannot authorize its own output.
                    recovered_report = a6_target_continuity.check(previous, candidate)
                    recovery['final_continuity'] = recovered_report
                    recovery['accepted'] = recovered_report['passed']
                    if recovered_report['passed']:
                        observation.update(candidate)
                        report = recovered_report
                except Exception as exc:
                    recovery.update(accepted=False, error=f'{type(exc).__name__}: {exc}')
                write_json(Path(observation['metric_dir']) / 'a6_target_recovery.json', recovery)
            next_reference = a6_target_continuity.reference(observation) if report['passed'] else None
        except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
            report = dict(passed=False, reason=f'{type(exc).__name__}: {exc}')
            next_reference = None
        observation['a6_target_continuity'] = report
        if self.perception_config['perception_profile'] == 'C2':
            report['recovery_policy'] = 'C2_color_and_measured_plane_recovery_with_independent_final_continuity'
        guards = observation['physical_observation_guards']
        guards['checks']['a6_target_continuity'] = report['passed']
        if not report['passed']:
            guards['failed'].append('a6_target_continuity')
            guards['passed'] = False
        write_json(Path(observation['metric_dir']) / 'observation.json',
            {k: v for k, v in observation.items() if k not in ('mask', 'depth_m', 'top_points_base')})
        if not report['passed']:
            self.completed_prediction = self.completed_prediction_input = None
            raise RuntimeError(f'A6 target association lost; no target computed: {report}')
        self._a6_target_reference = next_reference

    def target_guards(self, observation, trajectory, stage):
        obs_guards = observation["physical_observation_guards"]
        checks = {"current_observation": obs_guards["passed"]}
        swept = []
        for index, q in enumerate(samples(trajectory)):
            row = {"index": index, "q": q}
            within = bool(np.all(q >= self.kin.lower) and np.all(q <= self.kin.upper))
            row["joint_limits"] = within
            jac = self.kin.record(q)
            try:
                validate_jacobian(jac, 15.)
                row["jacobian_guard"] = True
            except ValueError:
                row["jacobian_guard"] = False
            row["jacobian_condition"] = jac["condition_number"]
            camera = np.asarray(jac["base_T_ee_link"]) @ self.mount
            pose = self.stack.geometry.world_camera_optical_to_saved_camera_prim_pose(camera)
            try:
                _, predicted = self.measured_point_prediction(
                    observation["top_points_base"], pose, self.desired["principal_angle_deg"])
                row.update(minimum_depth_m=predicted["minimum_depth_m"],
                    image_margin_px=predicted["visibility_margin_px"], bbox_hull_uv=predicted["projected_hull_uv"])
                # Frozen current-state reference permits its own visibility;
                # A6 candidate endpoint >10 and local visibility >=0 remain
                # actual policy gates. Intermediate physical path stays in FOV.
                row["projection_guard"] = bool(predicted["positive_depth_count"] == predicted["total_point_count"]
                    and predicted["minimum_depth_m"] >= .16 and predicted["visibility_margin_px"] >= 0)
            except Exception as exc:
                row.update(projection_guard=False, error=f"{type(exc).__name__}: {exc}")
            swept.append(row)
        checks["sampled_joint_limits"] = all(r["joint_limits"] for r in swept)
        checks["sampled_jacobian"] = all(r["jacobian_guard"] for r in swept)
        checks["sampled_projection"] = all(r["projection_guard"] for r in swept)
        # Planning does not invent numerical collision clearance. Execution
        # requires explicit operator inspection of this exact complete target.
        return dict(passed=all(checks.values()), checks=checks, swept=swept,
            failed=[k for k, v in checks.items() if not v], stage=stage,
            collision_assessment="operator review required before every execute; samples are not a collision model",
            physical_interlocks_are_not_candidate_ranking=True)
