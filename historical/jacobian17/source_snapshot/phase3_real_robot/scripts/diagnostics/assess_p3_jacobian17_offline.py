"""Isolated P3 conditioning counterfactual; no capture, ROS initialization or actuator.

Production defaults/checks are NOT patched. RealIO.target_guards still applies 15.
Only a separate offline assessment calls validate_jacobian with explicit 17.
The archived decision used V2; replaying its geometry is not a new HSV experiment.

Threshold inventory (all existing files remain unchanged):
  guards.py: validate_jacobian optional bound; observation_guards default 15.
  real_io.py: current/recovered observation guards and sampled path bound 15.
  preflight_real_frozen_A6_A7_A8.py: live model check at 15.
  frozen_A6_A7_A8_parameters.json / build_frozen_hybrid_port_manifest.py: 15.
  ur10_jacobian_shadow.py: records mixed-unit spectrum, rank and condition.
  trajectory.py / runner: consume failed guards and record decision/execution.
  run_real_d4_guarded_closed_loop.py: separate legacy direct-speed CLI, default 15;
    it is NOT a hybrid threshold override or permission to operate above 15.
  Frozen local robot bound 200 / interaction bound 100 are different checks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import mmap
from pathlib import Path
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np

from phase3_real_robot.hybrid.batched_projection import select_projection
from phase3_real_robot.hybrid.frozen_policy import make_stack
from phase3_real_robot.hybrid.frozen_source import ROOT, serial, source_record, verify_sources
from phase3_real_robot.hybrid.guards import observation_guards, validate_jacobian
from phase3_real_robot.hybrid.real_io import EXTRINSIC, RealIO, load_goal, load_ee_T_camera_optical
from phase3_real_robot.hybrid.real_kinematics import RealKinematics
from phase3_real_robot.hybrid.trajectory import (
    path_tolerance_configuration, plan, samples, tracking_timing,
)

BASELINE = '7ae82b5cdb4d95fb8d50c6d7ca3c9d7edddc5cac'
PRODUCTION_LIMIT = 15.0
ARCHIVE = ROOT / 'data/phase3_2026-10-29/2026-10-29_P3_up_blue_D4_segmentation_v2_trial04'
PRODUCTION_FILES = (
    'phase3_real_robot/hybrid/guards.py', 'phase3_real_robot/hybrid/real_io.py',
    'phase3_real_robot/hybrid/frozen_policy.py', 'phase3_real_robot/hybrid/trajectory.py',
    'phase3_real_robot/hybrid/real_kinematics.py',
    'phase3_real_robot/scripts/hybrid/run_real_frozen_A6_A7_A8.py',
    'phase3_real_robot/adapters/robot/ur10_jacobian_shadow.py',
    'phase3_real_robot/adapters/perception/real_target_association.py',
    'phase3_real_robot/hybrid/p2_blue_segmentation.py',
)


@dataclass(frozen=True)
class AssessmentConfiguration:
    condition_max: float = PRODUCTION_LIMIT

    def __post_init__(self):
        if isinstance(self.condition_max, bool) or self.condition_max not in (15.0, 17.0):
            raise ValueError('Offline assessment permits only commissioned 15.0 or explicit experimental 17.0')

    def provenance(self):
        return dict(variant='p3_jacobian17_isolated_offline_assessment',
            assessment_condition_max=float(self.condition_max),
            experimental_threshold_requested=self.condition_max == 17.0,
            production_condition_max=PRODUCTION_LIMIT, baseline_commit=BASELINE,
            intended_controller='original_A6_to_A8_D4', intended_p2_blue_segmentation_v2=False,
            physical_execution_authorized=False, offline_only=True)


def archived_field(path, key):
    """Read a top-level saved field without parsing large candidate arrays."""
    marker = ('\n  "' + key + '": ').encode()
    with Path(path).open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        index = data.find(marker)
        if index < 0:
            raise ValueError(f'Missing saved field: {key}')
        return json.JSONDecoder().raw_decode(data[index + len(marker):].decode())[0]


def assess_samples(guards, jacobians, trajectory, condition_max=PRODUCTION_LIMIT):
    """Counterfactual result only: it can never authorize or execute a target."""
    configuration = AssessmentConfiguration(condition_max)
    expected = samples(trajectory)
    rows = guards['swept']
    required = ('current_observation', 'sampled_joint_limits', 'sampled_jacobian', 'sampled_projection')
    if (len(rows) != len(expected) or len(jacobians) != len(rows) or len(rows) < 41
            or any(type(guards['checks'].get(k)) is not bool for k in required)
            or type(guards.get('passed')) is not bool):
        raise ValueError('Incomplete physical guard evidence; assessment refused')
    failures, conditions, singular_values = [], [], []
    for index, (row, jac, q) in enumerate(zip(rows, jacobians, expected)):
        if row['index'] != index or not np.array_equal(row['q'], q):
            raise ValueError('Guard samples differ from complete planned trajectory')
        # Validate diagnostics against their matrix even when the threshold fails.
        matrix = np.asarray(jac['matrix'], float)
        if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
            raise ValueError('Missing/nonfinite Jacobian matrix')
        singular = np.linalg.svd(matrix, compute_uv=False)
        singular_values.append(float(singular[-1]))
        try:
            _, condition = validate_jacobian(jac, configuration.condition_max)
        except ValueError:
            failures.append(index)
            condition = jac.get('condition_number')
        conditions.append(condition)
    # Retain all recorded non-Jacobian checks, including any future extra guard.
    checks = dict(guards['checks'])
    checks['sampled_jacobian'] = not failures
    checks['sampled_joint_limits'] &= all(r['joint_limits'] is True for r in rows)
    checks['sampled_projection'] &= all(r['projection_guard'] is True
        and np.isfinite(r['minimum_depth_m']) and r['minimum_depth_m'] >= .16
        and np.isfinite(r['image_margin_px']) and r['image_margin_px'] >= 0 for r in rows)
    finite = [float(c) for c in conditions if c is not None and np.isfinite(c)]
    return dict(**configuration.provenance(), sample_count=len(rows),
        sampled_conditioning_pass=not failures, offline_checks_passed=all(checks.values()),
        checks=checks, failed_checks=[k for k, v in checks.items() if not v],
        maximum_condition=max(finite) if len(finite) == len(rows) else None,
        minimum_singular_value=min(singular_values),
        rank6_throughout=all(np.linalg.matrix_rank(np.asarray(j['matrix']), tol=1e-9) == 6 for j in jacobians),
        rejected_samples=len(failures), first_rejected_sample=failures[0] if failures else None,
        production_guard_passed=guards['passed'])


def reproduce_archive(archive=ARCHIVE):
    """Reuse production planner, FK/Jacobian and full sampled path guard at 15."""
    archive = Path(archive).resolve()
    verify_sources()
    if subprocess.check_output(['git', 'rev-parse', 'phase3-real-robot'], cwd=ROOT, text=True).strip() != BASELINE:
        raise ValueError('Baseline branch reference differs from reviewed commit')
    subprocess.run(['git', 'diff', '--quiet', BASELINE, '--', *PRODUCTION_FILES], cwd=ROOT, check=True)
    config_file = archive / 'run_config.json'
    decision_file = archive / 'decision_012/decision.json'
    observation_file = archive / 'observations/observation_016/observation.json'
    points_file = observation_file.parent / 'top_points_base.npy'
    urdf_file = archive / 'observations/robot_description.urdf'
    config = json.loads(config_file.read_text())
    observation = json.loads(observation_file.read_text())
    observation['top_points_base'] = np.load(points_file, allow_pickle=False)
    mask_file = ROOT / observation['mask_path']
    observation['mask'] = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
    if observation['mask'] is None:
        raise ValueError('Saved effective target mask is missing or unreadable')
    saved = archived_field(decision_file, 'trajectory')
    selected = archived_field(decision_file, 'selected')
    saved_guards = archived_field(decision_file, 'hardware_guards')
    if not np.array_equal(observation['q'], saved['q_current']) or not np.array_equal(
            selected['q_candidate_arm_rad'], saved['q_target']):
        raise ValueError('Archived start or selected joint target differs')
    if not observation_guards(observation)['passed']:
        raise ValueError('Archived observation fails unchanged production observation guards')
    goal, intrinsics, _, desired, _ = load_goal(ROOT / config['goal_json'])
    stack = make_stack(intrinsics, goal['object_dimensions_m'])
    mount = load_ee_T_camera_optical(EXTRINSIC)
    kin = RealKinematics(urdf_file.read_text(), stack, mount)
    path_config = path_tolerance_configuration(config['trajectory_path_tolerance_profile'],
                                               config['runtime_optimization_profile'])
    minimum_duration = config['a6_min_trajectory_duration_s']
    if config['trajectory_timing_profile'] == 'tracking-aware-p5':
        minimum_duration = tracking_timing(observation['q'], selected['q_candidate_arm_rad'],
            minimum_duration, path_config)['minimum_duration_s']
    trajectory = plan(observation['q'], selected['q_candidate_arm_rad'], kin.velocity,
        minimum_duration=minimum_duration, speed_ceiling=config['trajectory_speed_ceiling'])
    trajectory.update(stage='A6', trajectory_timing_profile=config['trajectory_timing_profile'], **path_config)
    if abs(trajectory['duration_s'] - saved['duration_s']) > 1e-12 or not np.array_equal(samples(trajectory), samples(saved)):
        raise ValueError('Production trajectory reconstruction differs from archive')
    jacobians = []

    def record(q):
        jac = kin.record(q)
        jacobians.append(jac)
        return jac

    # No RealIO constructor: no directories, camera, ROS, or capture side effects.
    io = object.__new__(RealIO)
    io.kin = SimpleNamespace(lower=kin.lower, upper=kin.upper, record=record)
    io.stack, io.mount, io.desired = stack, mount, desired
    io.measured_point_prediction = select_projection(stack.geometry.predicted_mask_and_metrics,
                                                     config['validation_projection'])
    guards = io.target_guards(observation, trajectory, 'A6')
    differences = []
    for actual, previous in zip(guards['swept'], saved_guards['swept']):
        differences.append(abs(actual['jacobian_condition'] - previous['jacobian_condition']))
        for key in ('minimum_depth_m', 'image_margin_px'):
            if abs(actual[key] - previous[key]) > 1e-10:
                raise ValueError(f'Production {key} differs from saved evidence')
    if len(guards['swept']) != len(saved_guards['swept']) or guards['checks'] != saved_guards['checks'] or max(differences) > 1e-12:
        raise ValueError('Reproduced production guards differ from saved evidence')
    guards['checks']['trajectory_timing_velocity_acceleration'] = True  # production plan() validated these
    provenance = dict(selected_candidate=selected['name'], actual_start_q=observation['q'],
        selected_target_q=selected['q_candidate_arm_rad'], trajectory_duration_s=trajectory['duration_s'],
        archived_p2_blue_segmentation_v2=config.get('p2_blue_segmentation_v2', False),
        perception_reexecuted=False, conditioning_sequence_max_difference=max(differences),
        inputs=[source_record(p) for p in (config_file, decision_file, observation_file, points_file,
            mask_file, urdf_file, EXTRINSIC, ROOT / config['goal_json'])],
        reused_sources=[source_record(ROOT / p) for p in PRODUCTION_FILES],
        assessment_source=source_record(Path(__file__)),
        unresolved_checks=['continuous_path_and_uncertainty_bounds', 'arm_tool_camera_cable_clearance',
            'payload_and_dynamic_limits', 'live_tracking_and_verified_stopping', 'operator_supervisor_authorization'],
        physical_execution_authorized=False)
    return guards, jacobians, trajectory, provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--experimental-jacobian-condition-max', type=float, choices=(15.0, 17.0), default=15.0,
        help='Offline assessment only; default 15.0; explicit 17.0 never changes production guards')
    args = parser.parse_args(argv)
    guards, jacobians, trajectory, provenance = reproduce_archive(args.archive)
    assessment = assess_samples(guards, jacobians, trajectory, args.experimental_jacobian_condition_max)
    print(json.dumps(serial(dict(provenance=provenance, assessment=assessment)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
