#!/usr/bin/env python3
"""Read-only preflight for the real frozen D4 A6/A7/A8 commissioning path.

Default operation is offline.  ``--live`` reads ROS state, controller state and
the active ``/robot_description`` but creates no publisher, action client or
service call that changes controller state.  This script never captures from
the camera and never commands the robot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

from phase3_real_robot.adapters.robot.ur10_jacobian_shadow import JOINT_ORDER, named_vector
from phase3_real_robot.adapters.transforms.real_camera_transform import load_ee_T_camera_optical
from phase3_real_robot.hybrid.frozen_source import SOURCES, verify_sources, write_json
from phase3_real_robot.hybrid.guards import validate_jacobian
from phase3_real_robot.hybrid.jacobian_guard_profile import (
    DEFAULT_PROFILE, PROFILES, EXPERIMENTAL_BRANCH, JacobianGuardProfile)
from phase3_real_robot.hybrid.real_kinematics import RealKinematics
from phase3_real_robot.hybrid.real_io import EXTRINSIC, GOAL, HOME, load_goal
from phase3_real_robot.hybrid.frozen_policy import make_stack
from phase3_real_robot.hybrid.trajectory import ACTION_SERVER


EXPECTED_INTRINSICS = {
    "width": 1280, "height": 720,
    "fx": 606.32611084, "fy": 606.06768799,
    "cx": 636.87774658, "cy": 366.11541748,
}
EXPECTED_MOUNT = np.array([
    [0., 0., 1., .129],
    [-1., 0., 0., -.0015],
    [0., -1., 0., .072],
    [0., 0., 0., 1.],
])
REQUIRED_STATIC = {
    "deployment_policy": ROOT / "ibvs/phase2_same_class_generalization/configs/phase2_frozen_policy_v1.json",
    "source_manifest": ROOT / "phase3_real_robot/config/frozen_A6_A7_A8_source_manifest.json",
    "parameter_inventory": ROOT / "phase3_real_robot/config/frozen_A6_A7_A8_parameters.json",
    "camera_extrinsic": EXTRINSIC,
    "home_pose": HOME,
    "real_goal": GOAL,
    "perception_adapter": ROOT / "phase3_real_robot/adapters/perception/real_target_association.py",
    "runner": ROOT / "phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py",
}


def check(name, passed, status, detail, *, execution_required=False):
    return {
        "name": name,
        "passed": bool(passed),
        "status": status,
        "detail": detail,
        "execution_required": bool(execution_required),
    }


def git_identity():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, check=True,
                              text=True, stdout=subprocess.PIPE).stdout.strip()
    return {"branch": run("branch", "--show-current"), "head": run("rev-parse", "HEAD")}


def static_checks(output: Path, jacobian_guard_profile=DEFAULT_PROFILE):
    rows = []
    identity = git_identity()
    profile = JacobianGuardProfile(jacobian_guard_profile)
    expected_branch = EXPERIMENTAL_BRANCH if profile.metadata else 'phase3-real-robot'
    rows.append(check("branch", identity["branch"] == expected_branch, "PASS" if identity["branch"] == expected_branch else "FAIL", identity))
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED_STATIC.values() if not p.is_file()]
    rows.append(check("required_static_files", not missing, "PASS" if not missing else "FAIL", {"missing": missing}))
    try:
        manifest = verify_sources()
        source_detail = {"manifest": str((ROOT / "phase3_real_robot/config/frozen_A6_A7_A8_source_manifest.json").relative_to(ROOT)),
                         "verified_sources": len(manifest["sources"])}
        rows.append(check("frozen_source_hashes", True, "PASS", source_detail))
    except Exception as exc:
        rows.append(check("frozen_source_hashes", False, "FAIL", f"{type(exc).__name__}: {exc}"))
    home = json.loads(HOME.read_text())
    joint_ok = tuple(home.get("joint_names", ())) == JOINT_ORDER and len(home.get("positions_rad", ())) == 6
    rows.append(check("joint_order_static", joint_ok, "PASS" if joint_ok else "FAIL",
                      {"canonical": list(JOINT_ORDER), "home": home.get("joint_names")}))
    mount = load_ee_T_camera_optical(EXTRINSIC)
    mount_ok = np.allclose(mount, EXPECTED_MOUNT, atol=0, rtol=0)
    rows.append(check("camera_extrinsic", mount_ok, "PASS" if mount_ok else "FAIL",
                      {"source": str(EXTRINSIC.relative_to(ROOT)), "matrix": mount.tolist(),
                       "stale_copy_not_used": "phase3_real_robot/config/real_camera_extrinsic_before_axis_fix_2026-10-05.json"}))
    goal, intrinsics, _, _, _ = load_goal()
    intrinsics_ok = all(intrinsics[k] == v for k, v in EXPECTED_INTRINSICS.items())
    rows.append(check("camera_intrinsics", intrinsics_ok, "PASS" if intrinsics_ok else "FAIL",
                      {"source": str(GOAL.relative_to(ROOT)), "actual": intrinsics, "expected": EXPECTED_INTRINSICS}))
    d = goal.get("object_dimensions_m")
    d4 = isinstance(d, list) and len(d) == 3 and abs(float(d[0])-float(d[1])) <= 1e-4
    rows.append(check("commissioning_goal_is_D4", d4, "PASS" if d4 else "FAIL",
                      {"dimensions_m": d, "goal_status": goal.get("status")}))
    goal_margin = float(goal["policy"]["minimum_image_border_margin_px"])
    rows.append(check("goal_margin_policy", goal_margin == 10., "PASS" if goal_margin == 10. else "FAIL",
                      {"stored_goal_margin_px": goal_margin, "frozen_A6_margin_px": 10.,
                       "commissioning_25px_guard_applies_to_legacy_speed_loop": False}))
    output_parent_ok = output == Path("-") or ROOT / "data" in output.resolve().parents or Path("/tmp") in output.resolve().parents
    rows.append(check("output_path", output_parent_ok, "PASS" if output_parent_ok else "FAIL", str(output)))
    rows.append(check("robot_description_runtime_source", True, "PASS",
                      {"live": "captured read-only from ROS /robot_description",
                       "offline": "not required by pure policy tests; no simulator URDF substitution",
                       "persistent_fixture": None}))
    return rows, identity


def validate_profile_jacobian(record, jacobian_guard_profile=DEFAULT_PROFILE):
    return validate_jacobian(record, JacobianGuardProfile(jacobian_guard_profile).condition_max)


def live_checks(jacobian_guard_profile=DEFAULT_PROFILE):
    rows = []
    try:
        os.environ.setdefault("ROS_LOG_DIR", "/tmp/frozen_A6_A7_A8_preflight_ros_logs")
        import rospy
        from controller_manager_msgs.srv import ListControllers
        from sensor_msgs.msg import JointState
        if not rospy.core.is_initialized():
            rospy.init_node("real_frozen_hybrid_preflight_read_only", anonymous=True,
                            disable_rosout=True, disable_signals=True)
        msg = rospy.wait_for_message("/ur_driver/joint_states", JointState, timeout=3)
        q = named_vector(msg.name, msg.position)
        v = named_vector(msg.name, msg.velocity)
        home = np.asarray(json.loads(HOME.read_text())["positions_rad"], float)
        state_detail = {"incoming_names": list(msg.name), "canonical_names": list(JOINT_ORDER),
                        "q_rad": q.tolist(), "max_abs_velocity_rad_s": float(np.max(abs(v))),
                        "home_max_abs_error_rad": float(np.max(abs(q-home))),
                        "age_s": float((rospy.Time.now()-msg.header.stamp).to_sec())}
        state_ok = np.isfinite(q).all() and np.isfinite(v).all() and state_detail["age_s"] <= 1.
        rows.append(check("live_joint_state", state_ok, "PASS" if state_ok else "FAIL", state_detail, execution_required=True))
        xml = rospy.get_param("/robot_description")
        goal, intrinsics, _, _, _ = load_goal()
        stack = make_stack(intrinsics, goal["object_dimensions_m"])
        kin = RealKinematics(xml, stack, load_ee_T_camera_optical(EXTRINSIC))
        record = kin.record(q)
        validate_profile_jacobian(record, jacobian_guard_profile)
        urdf_detail = {"source": "ROS /robot_description", "sha256": hashlib.sha256(xml.encode()).hexdigest(),
                       "active_chain_joint_names": [j.get("name") for j in kin.joints if j.get("type") != "fixed"],
                       "jacobian_rank": record["rank"], "jacobian_condition": record["condition_number"],
                       "independent_fk_check": record["independent_check"]["passed"]}
        urdf_ok = tuple(urdf_detail["active_chain_joint_names"]) == JOINT_ORDER and urdf_detail["independent_fk_check"]
        rows.append(check("live_robot_description_and_jacobian", urdf_ok, "PASS" if urdf_ok else "FAIL", urdf_detail, execution_required=True))
        service = "/ur_driver/controller_manager/list_controllers"
        rospy.wait_for_service(service, timeout=3)
        controllers = rospy.ServiceProxy(service, ListControllers)().controller
        controller_rows = []
        for c in controllers:
            resources = [r for claim in c.claimed_resources for r in claim.resources]
            controller_rows.append({"name": c.name, "state": c.state, "type": c.type, "resources": resources})
        intended = [c for c in controller_rows if c["name"] == "vel_based_pos_traj_controller"]
        controller_ok = len(intended) == 1 and intended[0]["state"] == "running" and set(intended[0]["resources"]) == set(JOINT_ORDER)
        rows.append(check("position_trajectory_controller", controller_ok, "PASS" if controller_ok else "FAIL",
                          {"required_action_server": ACTION_SERVER, "controllers": controller_rows}, execution_required=True))
        code, _, system = rospy.get_master().getSystemState()
        publishers = {topic: nodes for topic, nodes in system[0]} if code == 1 else {}
        competing = {t: publishers.get(t, []) for t in ("/ur_driver/joint_speed", "/ur_driver/URScript",
                    "/ur_driver/vel_based_pos_traj_controller/command") if publishers.get(t)}
        rows.append(check("exclusive_command_channels", not competing, "PASS" if not competing else "FAIL",
                          {"competing_publishers": competing}, execution_required=True))
        rows.append(check("azure_capture_and_perception", False, "NOT CHECKED - REQUIRES CONTROLLED CAPTURE",
                          "Preflight deliberately does not open the camera or create perception output.", execution_required=True))
    except Exception as exc:
        rows.append(check("live_ros_context", False, "FAIL", f"{type(exc).__name__}: {exc}", execution_required=True))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jacobian-guard-profile', choices=PROFILES, default=DEFAULT_PROFILE)
    parser.add_argument("--live", action="store_true", help="Read live ROS state; still never command or capture")
    parser.add_argument("--output", type=Path, default=Path("-"),
                        help="New JSON result path under repository data/ or /tmp; '-' prints only")
    args = parser.parse_args()
    rows, identity = static_checks(args.output, args.jacobian_guard_profile)
    if args.live:
        rows.extend(live_checks(args.jacobian_guard_profile))
    else:
        for name in ("live_joint_state", "live_robot_description_and_jacobian",
                     "position_trajectory_controller", "exclusive_command_channels",
                     "azure_capture_and_perception"):
            rows.append(check(name, False, "NOT CHECKED - REQUIRES ROBOT SESSION",
                              "Run with --live on the lab PC.", execution_required=True))
    static_failures = [r["name"] for r in rows if r["status"] == "FAIL" and not r["execution_required"]]
    live_failures = [r["name"] for r in rows if r["status"] == "FAIL" and r["execution_required"]]
    live_unchecked = [r["name"] for r in rows if r["status"].startswith("NOT CHECKED") and r["execution_required"]]
    ready_shadow = not static_failures and args.live and not live_failures and not any(
        r["name"] in ("live_joint_state", "live_robot_description_and_jacobian", "position_trajectory_controller", "exclusive_command_channels")
        and not r["passed"] for r in rows)
    result = {
        "schema": "real_frozen_A6_A7_A8_preflight_v1",
        "timestamp_unix": time.time(), "read_only": True, "command_published": False,
        "robot_motion": False, "git": identity, "live_requested": args.live,
        "checks": rows, "static_failures": static_failures,
        "live_failures": live_failures, "live_unchecked": live_unchecked,
        "ready_for_shadow": bool(ready_shadow),
        "ready_for_execution": False,
        "execution_reason": "A fresh full shadow result and per-target interactive authorization are always required after preflight.",
    }
    result.update(JacobianGuardProfile(args.jacobian_guard_profile).metadata)
    if args.output != Path("-"):
        path = args.output.expanduser().resolve()
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, result)
    print(json.dumps(result, indent=2))
    print(f"READY FOR SHADOW: {'YES' if result['ready_for_shadow'] else 'NO'}")
    print("READY FOR EXECUTION: NO")
    return 0 if not static_failures and not live_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
