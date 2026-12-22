"""Explicit experimental profile; never changes visual ranking or default 15."""
from dataclasses import dataclass

import numpy as np

DEFAULT_PROFILE = 'commissioned-15'
EXPERIMENTAL_PROFILE = 'experimental-17'
PROFILES = (DEFAULT_PROFILE, EXPERIMENTAL_PROFILE)
EXPERIMENTAL_BRANCH = 'experimental-p3-jacobian17-commissioning'


@dataclass(frozen=True)
class JacobianGuardProfile:
    name: str = DEFAULT_PROFILE

    def __post_init__(self):
        if self.name not in PROFILES:
            raise ValueError('Unknown Jacobian guard profile')

    @property
    def condition_max(self):
        return 17.0 if self.name == EXPERIMENTAL_PROFILE else 15.0

    @property
    def metadata(self):
        # Baseline evidence schema stays unchanged; absent metadata means 15.
        return (dict(jacobian_guard_profile=self.name, jacobian_condition_max=17.0,
                     baseline_jacobian_condition_max=15.0, jacobian_experimental_profile=True)
                if self.name == EXPERIMENTAL_PROFILE else {})


def validate_request(args):
    profile = JacobianGuardProfile(getattr(args, 'jacobian_guard_profile', DEFAULT_PROFILE))
    if profile.name == EXPERIMENTAL_PROFILE:
        expected = dict(controller='phase2', perception_profile='D4', require_home=True,
            a6_prediction_mode='completed-d4-mask',
            a8_precision_pregrasp_5=True, a8_convergence_policy='operational-pregrasp')
        if any(getattr(args, key, None) != value for key, value in expected.items()):
            raise ValueError('experimental-17 requires HOME, Phase2/D4, completed-D4 prediction and precision pregrasp')
        cap = getattr(args, 'max_physical_targets', 1)
        if type(cap) is not int or cap < 0:
            raise ValueError('Physical target cap must be nonnegative; 0 retains the original unlimited-target policy')
        if (getattr(args, 'p2_blue_segmentation_v2', False)
                or getattr(args, 'experimental_a6_physical_filter', False) or getattr(args, 'endpoint_json', None)):
            raise ValueError('experimental-17 forbids V2, candidate filtering and endpoint resume')
    return profile


def validate_execution_profile(io, trajectory, guards, autonomous_execute, expected_samples=None):
    """Refuse mixed/missing experimental evidence before importing ROS/actionlib."""
    profile = JacobianGuardProfile(getattr(io, 'jacobian_guard_profile', DEFAULT_PROFILE))
    for evidence in (trajectory, guards):
        if evidence.get('jacobian_guard_profile', DEFAULT_PROFILE) != profile.name:
            raise RuntimeError('Jacobian profile mismatch at actuator boundary')
    if profile.name == DEFAULT_PROFILE:
        if any(e.get('jacobian_condition_max', 15.0) != 15.0 for e in (trajectory, guards)):
            raise RuntimeError('Non-baseline threshold without experimental profile')
        return
    if getattr(io, 'p2_blue_segmentation_v2', False):
        raise RuntimeError('experimental-17 requires original HSV')
    if any(any(evidence.get(key) != value for key, value in profile.metadata.items())
           for evidence in (trajectory, guards)):
        raise RuntimeError('Incomplete experimental Jacobian provenance')
    required = ('current_observation', 'sampled_joint_limits', 'sampled_jacobian',
                'sampled_projection', 'jacobian_profile_consistent')
    if expected_samples is None:
        from phase3_real_robot.hybrid.trajectory import samples
        expected_samples = samples(trajectory)
    rows = guards.get('swept', [])
    if (guards.get('passed') is not True or any(guards.get('checks', {}).get(k) is not True for k in required)
            or not all(v is True for v in guards.get('checks', {}).values())
            or len(rows) != len(expected_samples) or len(rows) != 41):
        raise RuntimeError('Incomplete experimental trajectory guard evidence')
    for index, (row, q) in enumerate(zip(rows, expected_samples)):
        if (row.get('index') != index or not np.array_equal(row.get('q'), q)
                or row.get('jacobian_rank') != 6 or row.get('jacobian_guard') is not True
                or not np.isfinite(row.get('jacobian_condition', np.nan))
                or not 1.0 <= row['jacobian_condition'] <= profile.condition_max
                or row.get('joint_limits') is not True or row.get('projection_guard') is not True
                or not np.isfinite(row.get('minimum_depth_m', np.nan)) or row['minimum_depth_m'] < .16
                or not np.isfinite(row.get('image_margin_px', np.nan)) or row['image_margin_px'] < 0):
            raise RuntimeError('Experimental trajectory evidence failed verification')
