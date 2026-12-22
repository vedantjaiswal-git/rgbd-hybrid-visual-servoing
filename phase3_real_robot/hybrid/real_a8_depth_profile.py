"""Real-only A8 depth/step parameters with reviewed home-start execution.

Frozen sources, measured depth, gains, and all other guards remain authoritative.
"""
import copy
import math
import numpy as np

from phase3_real_robot.hybrid.real_a8_depth_quality import measured_quality
from phase3_real_robot.hybrid.runtime_profiles import APPROVED_EXPANDED_PROFILE

DEPTH_PROFILES = ('frozen-90', 'real-80-shadow-only', 'real-80-supervised')

SUPERVISED_EXECUTION_PROTOCOL = 'operator_reviewed_each_trajectory_from_home'
AUTONOMOUS_EXECUTION_PROTOCOL = 'explicit_autonomous_authorization_from_home'
# Existing real commissioning displacement guard, not trajectory tracking error:
# scripts/robot_setup/run_real_d4_guarded_closed_loop.py --max-observed-delta.
REAL_A8_MAX_STEP_RAD = .015


def validate_a8_parameters(profile, min_measured_depth_pct=None, max_joint_step_rad=.008, experimental_depth_45=False, experimental_depth_40=False, *, runtime_optimization_profile=None):
    depth = (90. if profile == 'frozen-90' else 80.) if min_measured_depth_pct is None else float(min_measured_depth_pct)
    step = float(max_joint_step_rad)
    if experimental_depth_45 and experimental_depth_40:
        raise ValueError('Experimental 40% and 45% depth options are mutually exclusive')
    if experimental_depth_45 and (profile != 'real-80-supervised' or depth != 45.):
        raise ValueError('Experimental 45% depth requires real-80-supervised and exactly 45% measured coverage')
    # Retain the legacy flag for the explicitly authorized 30%/40% variants.
    if experimental_depth_40 and (profile != 'real-80-supervised' or depth not in (30., 40.)):
        raise ValueError('Experimental depth requires real-80-supervised and exactly 30% or 40% measured coverage')
    if not math.isfinite(depth) or not (50. <= depth <= 100. or experimental_depth_45 and depth == 45. or experimental_depth_40 and depth in (30., 40.)):
        raise ValueError('Real A8 measured-depth requirement must be finite and between 50 and 100 percent')
    expanded=runtime_optimization_profile==APPROVED_EXPANDED_PROFILE
    if runtime_optimization_profile not in (None,'existing-envelope',APPROVED_EXPANDED_PROFILE):
        raise ValueError('A8 execution limits require an admitted runtime profile')
    if expanded and (profile!='real-80-supervised' or step!=.036):
        raise ValueError('approved-expanded-036 requires real-80-supervised and exactly 0.036 rad')
    if not expanded and (not math.isfinite(step) or not 0. < step <= REAL_A8_MAX_STEP_RAD):
        raise ValueError('Real A8 joint-step cap must be finite and within (0, 0.015] rad, the existing commissioning displacement bound')
    if profile == 'frozen-90' and (depth != 90. or step != .008):
        raise ValueError('Custom A8 depth/step settings require a real-80 profile; frozen-90 remains unchanged')
    return depth, step


def validate_depth_fraction_pct(profile, requested_pct, measured_pct, experimental_depth_45=False, experimental_depth_40=False):
    """Separate state/Phase2 coverage gate; omitted value retains coupled behavior."""
    value = measured_pct if requested_pct is None else float(requested_pct)
    if experimental_depth_45 and experimental_depth_40:
        raise ValueError('Experimental 40% and 45% depth options are mutually exclusive')
    if experimental_depth_45 and (profile != 'real-80-supervised' or value != 45.):
        raise ValueError('Experimental 45% depth requires exactly 45% state/admission coverage')
    if experimental_depth_40 and (profile != 'real-80-supervised' or value not in (30., 40.) or value != measured_pct):
        raise ValueError('Experimental depth requires matching 30% or 40% state/admission coverage')
    if not math.isfinite(value) or not (50. <= value <= 100. or experimental_depth_45 and value == 45. or experimental_depth_40 and value in (30., 40.)):
        raise ValueError('A8 depth-fraction requirement must be finite and between 50 and 100 percent')
    if profile == 'frozen-90' and value != 90.:
        raise ValueError('Custom depth-fraction settings require a real-80 profile; frozen-90 remains unchanged')
    return value


def validate_depth_profile(profile, mode, autonomous_execute=False):
    if profile not in DEPTH_PROFILES:
        raise ValueError('Unknown real A8 depth profile')
    if profile == 'real-80-shadow-only' and mode != 'shadow':
        raise ValueError('real-80-shadow-only is restricted to offline/shadow validation; '
                         'physical depth-quality and hardware requirements are not established')
    if autonomous_execute and mode != 'execute':
        raise ValueError('--autonomous-execute requires --mode execute')
    return profile


def apply_depth_profile(local, profile, mode, min_measured_depth_pct=None, max_joint_step_rad=.008, min_depth_fraction_pct=None, experimental_depth_45=False, experimental_depth_40=False, *, runtime_optimization_profile=None):
    """Wrap only this real A8 instance; default is an exact no-op."""
    validate_depth_profile(profile, mode)
    depth_pct, step = validate_a8_parameters(profile, min_measured_depth_pct, max_joint_step_rad, experimental_depth_45, experimental_depth_40,
        runtime_optimization_profile=runtime_optimization_profile)
    fraction_pct = validate_depth_fraction_pct(profile, min_depth_fraction_pct, depth_pct, experimental_depth_45, experimental_depth_40)
    if profile == 'frozen-90':
        return local
    original_observe = local.observe_state
    original_admission = local.s.routing.local_entry_diagnostics

    def observe(observation):
        state = original_observe(observation)
        safety = state['safety']
        # Preserve the existing JSON schema/key. The selected real profile is
        # explicit in run_config and terminal output; frozen default is 90%.
        safety['depth_valid_fraction_at_least_0_90'] = state['depth_fit']['valid_fraction'] >= fraction_pct/100.
        state['real_a8_parameters'] = dict(min_measured_depth_pct=depth_pct, min_depth_fraction_pct=fraction_pct, max_joint_step_rad=step, experimental_depth_45=bool(experimental_depth_45), experimental_depth_40=bool(experimental_depth_40))
        if runtime_optimization_profile is not None:state['real_a8_parameters']['runtime_optimization_profile']=runtime_optimization_profile
        if profile == 'real-80-supervised':
            quality = measured_quality(observation, state, local.s, minimum_valid_fraction=depth_pct/100.,
                **({'experimental_depth_45': True} if experimental_depth_45 else {}),
                **({'experimental_depth_40': True} if experimental_depth_40 else {}))
            state['real_a8_depth_quality'] = quality
            safety['real_a8_depth_quality_passed'] = quality['passed']
        safety['safety_ok'] = bool(all(value for key, value in safety.items() if key != 'safety_ok'))
        return state

    def admission(observation, policy):
        selected = copy.deepcopy(policy)
        selected['local_entry']['required']['valid_depth_fraction_at_least'] = fraction_pct/100.
        return original_admission(observation, selected)

    # Isolate routing so an experimental instance cannot affect a default
    # instance, even when both were constructed using the same frozen stack.
    local.s = copy.copy(local.s)
    local.s.a8 = copy.copy(local.s.a8)
    local.s.a8.FROZEN = copy.deepcopy(local.s.a8.FROZEN)
    local.s.a8.FROZEN['max_joint_step_rad'] = step
    local.s.routing = copy.copy(local.s.routing)
    local.s.routing.local_entry_diagnostics = admission
    local.observe_state = observe
    original_decide = local.decide
    def decide(observation, map_delta, *args, **kwargs):
        def checked_mapping(camera, limit):
            mapping = map_delta(camera, limit)
            dq = np.asarray(mapping['dq'], float)
            current = np.asarray(local.states[-1]['actual_q'], float)
            target = np.asarray(mapping['q_target'], float)
            if (dq.shape != (6,) or not np.isfinite(dq).all()
                    or np.max(abs(dq)) > np.nextafter(step, np.inf)
                    or target.shape != (6,) or not np.isfinite(target).all()
                    or not np.array_equal(target, current+dq)):
                raise ValueError('Real A8 mapped joint displacement exceeds selected step cap')
            return mapping
        return original_decide(observation, checked_mapping, *args, **kwargs)
    local.decide = decide
    return local
