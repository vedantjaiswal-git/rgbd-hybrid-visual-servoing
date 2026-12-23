"""Explicit runtime bundles; selecting a bundle never authorizes actuation."""
import copy
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
GOAL=ROOT/'data/phase3_2026-10-08/real_D4_goal_35mm_left_001/goal_candidate.json'
REVIEWED_EXECUTION_SPEED_CEILING_RAD_S=.06
APPROVED_EXPANDED_PROFILE='approved-expanded-036'
PROFILE_NAMES=('existing-envelope','large-step-speed-shadow',APPROVED_EXPANDED_PROFILE)
COMMON=dict(controller='phase2',require_home=True,perception_profile='D4',
    a6_prediction_mode='completed-d4-mask',camera_acquisition='persistent',
    a8_gain_mode='adaptive-018',a8_depth_profile='real-80-supervised',
    a8_min_measured_depth_pct=40.,a8_min_depth_fraction_pct=40.,
    a8_experimental_depth_40=True,a8_experimental_depth_45=False,
    a8_precision_pregrasp_5=True,a8_convergence_policy='operational-pregrasp',goal_json=str(GOAL))


def profile_configuration(name):
    if name not in PROFILE_NAMES:raise ValueError('Unknown runtime optimization profile')
    return dict(name=name,offline_only=name=='large-step-speed-shadow',
        settings=dict(copy.deepcopy(COMMON),a8_max_joint_step_rad=.012 if name=='existing-envelope' else .036,
            trajectory_speed_ceiling=.06 if name=='existing-envelope' else .25),
        feature_damping=.01,adaptive_gain_range=[.06,.18],minimum_trajectory_duration_s=.5,
        acceleration_limit_rad_s2=1.,physical_execution_authorized=False,
        expanded_envelope_lab_approved=name==APPROVED_EXPANDED_PROFILE)


def validate_physical_speed(speed,runtime_optimization_profile=None):
    speed=float(speed)
    if not math.isfinite(speed) or speed<=0:raise ValueError('Trajectory speed ceiling must be finite and positive rad/s')
    if runtime_optimization_profile==APPROVED_EXPANDED_PROFILE:
        if speed!=.25:raise ValueError('approved-expanded-036 requires exactly 0.25 rad/s')
        return speed
    if runtime_optimization_profile not in (None,'existing-envelope'):
        raise ValueError('Profile is not authorized for physical trajectory execution')
    if speed>REVIEWED_EXECUTION_SPEED_CEILING_RAD_S:
        raise ValueError('Speeds above 0.06 rad/s are offline/shadow-only for this hybrid controller; '
            'expanded speed/displacement envelopes require separate lab review and a reviewed implementation change')
    return speed


def validate_runtime_profile(args):
    name=getattr(args,'runtime_optimization_profile',None)
    configuration=profile_configuration(name) if name else None
    if configuration and configuration['offline_only']:
        raise ValueError('large-step-speed-shadow is offline-only: use evaluate_combined_runtime_profile.py; '
            'the physical runner retains its 0.015-rad validator and cannot unlock this profile')
    if getattr(args,'mode',None)=='execute':validate_physical_speed(getattr(args,'trajectory_speed_ceiling',.018),name)
    if configuration:
        for key,expected in configuration['settings'].items():
            # Authorized blue D4 30% variant; all other bundle settings stay fixed.
            if key in ('a8_min_measured_depth_pct', 'a8_min_depth_fraction_pct') and (
                    getattr(args, 'a8_min_measured_depth_pct', None) == 30.
                    and getattr(args, 'a8_min_depth_fraction_pct', None) == 30.):
                expected = 30.
            actual=getattr(args,key,None)
            matches=(actual is not None and Path(actual).expanduser().resolve()==GOAL.resolve()) if key=='goal_json' else actual==expected
            if not matches:raise ValueError(f'Runtime profile {name} requires explicit {key}={expected}')
        if getattr(args,'snapshot_dir',None) or getattr(args,'endpoint_json',None):
            raise ValueError('Runtime execution profile is a fresh HOME-start experiment; saved/endpoint inputs are not this profile')
    return configuration
