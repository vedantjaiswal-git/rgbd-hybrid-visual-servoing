"""Opt-in real D4 gain experiment; frozen sources and motion caps are unchanged."""
import math
import numpy as np

GAIN_MODES = ('frozen', 'adaptive-018')


def validate_gain_mode(mode, profile, perception, controller):
    if mode not in GAIN_MODES:
        raise ValueError('Unknown real A8 gain mode')
    if mode != 'frozen' and (profile != 'real-80-supervised' or perception != 'D4' or controller not in ('phase2','A8')):
        raise ValueError('Adaptive A8 gain requires real-80-supervised D4 Phase2 or A8')
    return mode


def adaptive_gain(raw_max, cap):
    if not math.isfinite(raw_max) or raw_max < 0 or not math.isfinite(cap) or cap <= 0:
        raise ValueError('Invalid mapped increment for adaptive A8 gain')
    # Saturated baseline commands stay EXACTLY frozen. Unsaturated commands
    # increase by at most 3x, stopping at the already selected joint-step cap.
    return .06 if raw_max >= cap else min(.18, .06*cap/max(raw_max,1e-12))


def apply_gain_mode(local, mode):
    if mode == 'frozen':
        return local
    if mode != 'adaptive-018':
        raise ValueError('Unknown real A8 gain mode')
    if local.s.a8.FROZEN['gain'] != .06 or local.s.a8.FROZEN['damping'] != .01:
        raise ValueError('Adaptive gain experiment requires unchanged baseline gain/damping')
    original_decide=local.decide
    original_compute=local.adapter.compute_moment_ibvs_command

    def decide(observation, map_delta, *args, **kwargs):
        def compute(*parameters, **options):
            baseline=original_compute(*parameters, **options)
            cap=local.s.a8.FROZEN['max_joint_step_rad']
            mapped=map_delta(baseline['camera_twist_vx_vy_vz_wx_wy_wz'],cap)
            raw=np.asarray(mapped['raw_dq'],float)
            if raw.shape != (6,) or not np.isfinite(raw).all():
                raise ValueError('Invalid baseline mapped joint increment')
            gain=adaptive_gain(float(max(abs(raw))),cap)
            command=baseline if gain == .06 else original_compute(*parameters,**dict(options,gain=gain))
            command['real_a8_gain_mode']=mode
            command['baseline_gain']=.06
            command['baseline_raw_max_joint_step_rad']=float(max(abs(raw)))
            return command
        local.adapter.compute_moment_ibvs_command=compute
        try:
            decision=original_decide(observation,map_delta,*args,**kwargs)
            decision['real_a8_gain_mode']=mode
            return decision
        finally:
            local.adapter.compute_moment_ibvs_command=original_compute
    local.decide=decide
    return local
