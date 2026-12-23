"""Independent measured-depth checks for a proposed real A8 profile.

These diagnostic limits are the exact observed envelope of Run 003 decisions
025--054, not admission criteria or calibrated safety limits. Execution
interlocks remain authoritative regardless of diagnostic results.
"""
import math

import numpy as np

PROPOSED_LIMITS = dict(
    minimum_quadrant_valid_fraction=0.6688652993919406,
    minimum_quadrant_valid_pixels=4885,
    maximum_axial_residual_median_m=0.0005103334585460362,
    maximum_axial_residual_p95_m=0.004606798345004687,
    maximum_recorded_plane_residual_median_m=0.0028396803553995984,
    maximum_recorded_plane_residual_p95_m=0.005089019881027599,
)
LIMIT_SOURCE = 'Run 003 A8 decisions 025--054: exact measured extrema; not reviewed'


def measured_quality(observation, state, stack, minimum_valid_fraction=.8, *, experimental_depth_45=False, experimental_depth_40=False):
    """Inspect actual aligned measurements, never replace missing sensor depth."""
    checks, metrics, diagnostics = {}, {}, {}
    try:
        if experimental_depth_45 and experimental_depth_40:
            raise ValueError('Experimental 40% and 45% depth options are mutually exclusive')
        if experimental_depth_40 and minimum_valid_fraction not in (.30, .40):
            raise ValueError('Experimental measured-depth requirement must be exactly 30 or 40 percent')
        if experimental_depth_45 and minimum_valid_fraction != .45:
            raise ValueError('Experimental measured-depth requirement must be exactly 45 percent')
        if not math.isfinite(minimum_valid_fraction) or not (
                .5 <= minimum_valid_fraction <= 1. or experimental_depth_45 and minimum_valid_fraction == .45
                or experimental_depth_40 and minimum_valid_fraction in (.30, .40)):
            raise ValueError('Invalid real measured-depth coverage requirement')
        mask = np.asarray(observation['mask']) > 0
        depth = np.asarray(observation['depth_m'], float)
        k = observation['intrinsics']
        checks['aligned_mask_depth'] = bool(mask.shape == depth.shape == (k['height'], k['width'])
            and np.array_equal(mask, np.asarray(state['mask']) > 0))
        if not checks['aligned_mask_depth']:
            raise ValueError('Depth and A8 segmentation support do not match')
        low, high = stack.corner.ANALYTICAL_CORNER_MIN_DEPTH, stack.corner.ANALYTICAL_CORNER_MAX_DEPTH
        valid = mask & np.isfinite(depth) & (depth > low) & (depth < high)
        count = int(valid.sum())
        if count < 20 or not np.any(mask):
            raise ValueError('Insufficient measured plane support')
        metrics['measured_depth_fraction'] = float(count/mask.sum())
        # Legacy evidence key retained; the actual requirement is explicit below.
        checks['measured_coverage_at_least_80_percent'] = metrics['measured_depth_fraction'] >= minimum_valid_fraction
        checks['coverage_matches_a8_fit'] = bool(count == state['depth_fit']['valid_pixel_count']
            and metrics['measured_depth_fraction'] == state['depth_fit']['valid_fraction'])
        v, u = np.indices(mask.shape)
        centroid = np.asarray(state['moments']['centroid_px'], float)
        if centroid.shape != (2,) or not np.isfinite(centroid).all():
            raise ValueError('Invalid quadrant boundary')
        cx, cy = centroid
        quadrants = [(u < cx) & (v < cy), (u >= cx) & (v < cy),
                     (u < cx) & (v >= cy), (u >= cx) & (v >= cy)]
        counts = [int((valid & quadrant).sum()) for quadrant in quadrants]
        totals = [int((mask & quadrant).sum()) for quadrant in quadrants]
        fractions = [count/total if total else 0. for count, total in zip(counts, totals)]
        metrics.update(quadrant_valid_pixels=counts, quadrant_mask_pixels=totals,
                       quadrant_valid_fractions=fractions)
        diagnostics['measured_depth_spatial_distribution'] = bool(
            min(counts) >= PROPOSED_LIMITS['minimum_quadrant_valid_pixels']
            and min(fractions) >= PROPOSED_LIMITS['minimum_quadrant_valid_fraction'])
        y, x = np.where(valid)
        rays = np.c_[(x-k['cx'])/k['fx'], (y-k['cy'])/k['fy'], np.ones(count)]
        coefficients = np.asarray(state['depth_fit']['inverse_depth_plane'], float)
        inverse = rays @ coefficients
        if coefficients.shape != (3,) or not np.isfinite(inverse).all() or np.any(inverse <= 0):
            raise ValueError('Invalid inverse-depth plane')
        axial = abs(depth[valid]-1/inverse)
        median, p95 = np.percentile(axial, [50, 95])
        metrics.update(axial_residual_median_m=float(median), axial_residual_p95_m=float(p95))
        diagnostics['measured_plane_axial_residual'] = bool(median <= PROPOSED_LIMITS['maximum_axial_residual_median_m']
            and p95 <= PROPOSED_LIMITS['maximum_axial_residual_p95_m'])
        plane = observation['perception']['plane_info']
        normal = np.array([plane['plane_normal_'+axis] for axis in 'xyz'], float)
        offset = float(plane['plane_d'])
        if not np.isfinite([*normal, offset]).all() or np.linalg.norm(normal) <= 0:
            raise ValueError('Invalid recorded top-surface plane')
        residual = abs((rays*depth[valid, None]) @ normal+offset)/np.linalg.norm(normal)
        median, p95 = np.percentile(residual, [50, 95])
        metrics.update(recorded_plane_residual_median_m=float(median), recorded_plane_residual_p95_m=float(p95))
        diagnostics['recorded_plane_measured_residual'] = bool(
            median <= PROPOSED_LIMITS['maximum_recorded_plane_residual_median_m']
            and p95 <= PROPOSED_LIMITS['maximum_recorded_plane_residual_p95_m'])
        matrix = np.asarray(state['interaction_matrix'], float)
        checks['finite_rank4_condition_below_frozen_limit'] = False
        if matrix.shape == (4, 4) and np.isfinite(matrix).all():
            singular = np.linalg.svd(matrix, compute_uv=False)
            rank = int(np.sum(singular > 1e-9))
            condition = float(singular[0]/singular[-1]) if rank == 4 else math.inf
            metrics.update(interaction_rank=rank, interaction_condition=condition)
            checks['finite_rank4_condition_below_frozen_limit'] = bool(
                rank == 4 and condition < stack.a8.FROZEN['interaction_condition_max'])
        checks['corner_depth_provenance_valid'] = corner_depths_valid(observation, stack, normal, offset)
        checks['corner_depths_match_d4_interaction'] = False
        if checks['corner_depth_provenance_valid'] and matrix.shape == (4, 4) and np.isfinite(matrix).all():
            from rgbd_servoing.simulation.cube.utils import d4_edge_moment_ibvs as d4
            coarse = observation['coarse_state']
            row = np.asarray(d4.d4_orientation_interaction_row(
                np.asarray(coarse['current_ordered_corners_uv']), np.asarray(coarse['corner_depths_m']))).reshape(4)
            checks['corner_depths_match_d4_interaction'] = bool(np.allclose(matrix[-1], row, atol=1e-9, rtol=0))
        checks['quality_inputs_valid'] = True
    except (KeyError, ValueError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        checks['quality_inputs_valid'] = False
        metrics['input_failure'] = str(exc)
    return dict(passed=all(checks.values()), checks=checks,
        failed=[key for key, passed in checks.items() if not passed], metrics=metrics,
        diagnostics=diagnostics, limits=PROPOSED_LIMITS.copy(),
        min_measured_depth_pct=100.*minimum_valid_fraction, experimental_depth_45=bool(experimental_depth_45), experimental_depth_40=bool(experimental_depth_40),
        limits_status='diagnostic_only_empirical_envelope', source=LIMIT_SOURCE,
        reconstructed_depth_counted_as_measured=False, physical_execution_authorized=False)


def corner_depths_valid(observation, stack, normal, offset):
    """Independently verify measured patches or explicit same-frame plane rays."""
    coarse = observation['coarse_state']
    depths = np.asarray(coarse['corner_depths_m'], float)
    info = coarse['corner_depth_diagnostics']
    if depths.shape != (4,) or len(info) != 4 or not np.isfinite(depths).all():
        return False
    core = stack.corner
    low, high = core.ANALYTICAL_CORNER_MIN_DEPTH, core.ANALYTICAL_CORNER_MAX_DEPTH
    if np.any(depths <= low) or np.any(depths >= high):
        return False
    depth, mask, k = np.asarray(observation['depth_m'], float), np.asarray(observation['mask']) > 0, observation['intrinsics']
    raw = []
    for index, entry in enumerate(info):
        if entry['corner_index'] != index:
            return False
        u, v = entry['sample_u'], entry['sample_v']
        if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
            return False
        method = entry.get('real_depth_recovery_method')
        if method == 'recorded_top_surface_plane_ray_intersection':
            if entry['valid_pixel_count'] != 0 or not np.array_equal(entry['plane_normal'], normal) or entry['plane_d'] != offset:
                return False
            ray = np.array([(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], 1.])
            denominator = ray @ normal
            if not math.isfinite(denominator) or abs(denominator) < 1e-9:
                return False
            value = -offset/denominator
        elif method in ('frozen_sampler', 'expanded_top_surface_masked_median'):
            radius = core.ANALYTICAL_CORNER_DEPTH_PATCH_RADIUS_PX if method == 'frozen_sampler' else entry['real_depth_recovery_radius_px']
            if not isinstance(radius, int) or radius < 0:
                return False
            patch = depth[max(0, v-radius):v+radius+1, max(0, u-radius):u+radius+1]
            allowed = mask[max(0, v-radius):v+radius+1, max(0, u-radius):u+radius+1]
            if method == 'frozen_sampler' and entry.get('fallback_used'):
                allowed = np.ones_like(allowed, dtype=bool)  # Existing frozen unmasked fallback.
            valid = allowed & np.isfinite(patch) & (patch > low) & (patch < high)
            if int(valid.sum()) != entry['valid_pixel_count'] or not np.any(valid):
                return False
            value = float(np.median(patch[valid]))
        else:
            return False
        # Numerical consistency only (1 nm); not a physical safety relaxation.
        if not math.isfinite(value) or not low < value < high or not math.isclose(value, entry['raw_depth_m'], abs_tol=1e-9, rel_tol=0):
            return False
        raw.append(value)
    median = float(np.median(raw))
    for index, value in enumerate(raw):
        expected = median if abs(value-median) > core.ANALYTICAL_CORNER_DEPTH_OUTLIER_THRESHOLD_M else value
        if not math.isclose(depths[index], expected, abs_tol=1e-9, rel_tol=0):
            return False
    return True
