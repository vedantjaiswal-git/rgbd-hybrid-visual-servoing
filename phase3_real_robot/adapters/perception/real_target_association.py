#!/usr/bin/env python3

"""
Phase-3 real-scene target-association adapter.

Purpose:
    Preserve the frozen RGB-D geometry pipeline while replacing only the
    frozen "largest HSV component = target" assumption that failed on the
    physical scene.

Association rule derived from 2026-09-29 real transfer evidence:
    1. Union validated blue/red/green HSV ranges with frozen morphology.
    2. Enumerate connected HSV components instead of keeping only the largest.
    3. Reject components without sufficient valid depth.
    4. Among plausible components, select the one with minimum median depth.
    5. Feed that selected mask into the unchanged frozen RANSAC + convex-hull
       geometry implementation.

Real D4 A6 recovery may supply an accepted target prior. In that case, require
one uniquely supported HSV component and use only measured plane-consistent
pixels for the same frozen RANSAC. RGB segmentation/completion stay unchanged.

Depth from Azure Kinect capture is uint16 millimetres and is converted to metres
before entering the frozen geometry code.
"""

from pathlib import Path
import argparse
import importlib.util
import json

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
FROZEN_PATH = (
    ROOT
    / "isaac"
    / "scripts"
    / "extract_top_surface_features_rgbd_finalised_sim.py"
)


def load_frozen_module():
    spec = importlib.util.spec_from_file_location(
        "frozen_rgbd_extractor",
        FROZEN_PATH,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FROZEN = load_frozen_module()

D4_TOP_SURFACE_COMPLETION_ADDED_FRACTION_THRESHOLD = 0.05

# Oct-7 eight-frame replay: competing HSV components have at most 590
# valid depth pixels; the two depth-sparse cube captures have 16080/18300.
REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS = 591

REAL_TARGET_HSV_RANGES = (
    ("blue", (70, 30, 30), (130, 255, 255)),
    ("red_low", (0, 66, 40), (10, 255, 255)),
    ("red_high", (170, 66, 40), (179, 255, 255)),
    ("green", (35, 40, 30), (85, 255, 255)),
)


def depth_to_metres(depth):
    depth = depth.astype(np.float32)

    valid = np.isfinite(depth) & (depth > 0)

    if not np.any(valid):
        return depth, 1.0, "no_valid_depth"

    # Azure Kinect capture depth.npy is uint16-like millimetres.
    if float(np.nanmax(depth[valid])) > 10.0:
        return depth * 0.001, 0.001, "mm_to_m"

    return depth, 1.0, "already_metres"


def frozen_hsv_mask_all_components(rgb, target_color=None):
    """
    Union real target colors using unchanged blur and frozen morphology,
    stopping before component selection.
    """
    blurred = cv2.GaussianBlur(rgb, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    if target_color not in (None, 'red', 'green'):
        raise ValueError('C2 recovery requires a red or green target identity')
    for name, lower, upper in REAL_TARGET_HSV_RANGES:
        if target_color is not None and not name.startswith(target_color):
            continue
        color_mask = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask, color_mask)

    kernel_open = np.ones((5, 5), np.uint8)
    kernel_close = np.ones((9, 9), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel_open,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel_close,
    )

    return mask


def enumerate_components(
    mask,
    depth_m,
    min_area=1000.0,
    min_depth_valid_fraction=0.50,
    min_valid_depth_pixel_count=REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS,
):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True,
    )

    records = []

    for rank, contour in enumerate(contours, start=1):
        area = float(cv2.contourArea(contour))

        component_mask = np.zeros_like(mask)
        cv2.drawContours(
            component_mask,
            [contour],
            -1,
            255,
            thickness=-1,
        )

        ys, xs = np.where(component_mask > 0)
        if len(xs) == 0:
            continue

        z = depth_m[ys, xs]
        valid = np.isfinite(z) & (z > 0)

        valid_fraction = float(np.mean(valid))
        valid_depth_pixel_count = int(np.count_nonzero(valid))

        if np.any(valid):
            zv = z[valid]
            z10 = float(np.percentile(zv, 10))
            z50 = float(np.percentile(zv, 50))
            z90 = float(np.percentile(zv, 90))
        else:
            z10 = z50 = z90 = None

        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            cx = cy = None

        plausible = (
            area >= min_area
            and (
                valid_fraction >= min_depth_valid_fraction
                or valid_depth_pixel_count >= min_valid_depth_pixel_count
            )
            and z50 is not None
        )

        records.append(
            {
                "rank_by_area": rank,
                "area": area,
                "centroid_x": cx,
                "centroid_y": cy,
                "depth_valid_fraction": valid_fraction,
                "valid_depth_pixel_count": valid_depth_pixel_count,
                "z10_m": z10,
                "z50_m": z50,
                "z90_m": z90,
                "plausible": plausible,
                "_contour": contour,
            }
        )

    return records


def select_nearest_plausible_component(records, shape):
    plausible = [r for r in records if r["plausible"]]

    if not plausible:
        raise RuntimeError(
            "No plausible HSV component with sufficient valid depth."
        )

    selected = min(plausible, key=lambda r: r["z50_m"])

    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(
        mask,
        [selected["_contour"]],
        -1,
        255,
        thickness=-1,
    )

    return selected, mask


def clean_record(record):
    return {
        k: v
        for k, v in record.items()
        if k != "_contour"
    }


def select_prior_supported_component(records, depth_m, prior):
    """Associate a static D4 surface using measured overlap, never median depth alone.

    The previous plane only identifies measured support for the unchanged
    RANSAC fit. It supplies no replacement depth measurements. More than one
    supported component is ambiguous, even when their ranking scores differ.
    """
    k = prior["intrinsics"]
    source = np.asarray(prior["base_T_camera"], float)
    target = np.asarray(prior["current_base_T_camera"], float)
    for pose in (source, target):
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-8, rtol=0)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-8, rtol=0)):
            raise ValueError("Invalid measured camera pose for target association")
    mask = np.asarray(prior["mask"])
    shape = (k["height"], k["width"])
    if mask.shape != shape or depth_m.shape != shape or not np.any(mask):
        raise ValueError("Target prior and registered depth dimensions disagree")
    if (not np.isfinite([k[key] for key in ('fx', 'fy', 'cx', 'cy')]).all()
            or k['fx'] <= 0 or k['fy'] <= 0):
        raise ValueError("Invalid target association intrinsics")
    actual_k = tuple(k[key] for key in ('fx', 'fy', 'cx', 'cy'))
    frozen_k = FROZEN.get_scaled_intrinsics(k['width'], k['height'])
    # C2 goals retain the physical calibration's full float precision; the
    # frozen extractor records the SAME calibration to eight decimal places.
    # Compare that representation only; project using the original physical K.
    same_k = (tuple(round(v, 8) for v in actual_k) == tuple(round(v, 8) for v in frozen_k)
              if prior.get('perception_profile') == 'C2' else actual_k == frozen_k)
    if not same_k:
        raise ValueError("Target prior intrinsics differ from production RGB-D calibration")
    plane = prior["plane"]
    normal = np.array([plane["plane_normal_"+axis] for axis in "xyz"], float)
    offset = float(plane["plane_d"])
    norm = np.linalg.norm(normal)
    if not np.isfinite([*normal, offset]).all() or norm <= 1e-12 or abs(offset) <= 1e-12:
        raise ValueError("Invalid accepted target plane")
    # Preserve the production measured-plane tolerance; no new depth threshold.
    tolerance = FROZEN.RANSAC_DISTANCE_THRESHOLD
    if plane["ransac_distance_threshold"] != tolerance:
        raise ValueError("Target prior plane tolerance differs from production")
    normal, offset = normal/norm, offset/norm
    rotation = target[:3, :3].T @ source[:3, :3]
    translation = target[:3, :3].T @ (source[:3, 3]-target[:3, 3])
    matrix = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.]])
    homography = matrix @ (rotation-np.outer(translation, normal)/offset) @ np.linalg.inv(matrix)
    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) <= 1e-12:
        raise ValueError("Invalid target association projection")
    projected = cv2.warpPerspective(mask, homography, (k['width'], k['height']),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    current_normal = rotation @ normal
    current_offset = offset-current_normal @ translation
    yy, xx = np.indices(shape)
    dot = ((xx-k['cx'])/k['fx']*current_normal[0]
           + (yy-k['cy'])/k['fy']*current_normal[1]+current_normal[2])
    residual = np.abs(depth_m*dot+current_offset)
    measured = np.isfinite(depth_m) & (depth_m > 0)
    compatible = measured & (residual < tolerance)
    candidates, diagnostics = [], []
    for record in records:
        if not record['plausible']:
            continue
        component = np.zeros(shape, np.uint8)
        cv2.drawContours(component, [record['_contour']], -1, 255, -1)
        overlap = (component > 0) & (projected > 0)
        supported = overlap & compatible
        count = int(np.count_nonzero(supported))
        eligible = count >= REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS
        values = residual[overlap & measured]
        diagnostics.append(dict(rank_by_area=record['rank_by_area'],
            projected_overlap_pixels=int(np.count_nonzero(overlap)),
            measured_consistent_overlap_pixels=count,
            median_overlap_plane_residual_m=float(np.median(values)) if len(values) else None,
            eligible=eligible))
        if eligible:
            candidates.append((record, component, component*compatible.astype(np.uint8)))
    diagnostics.sort(key=lambda row: -row['measured_consistent_overlap_pixels'])
    report = dict(method='unique projected-overlap and measured-plane-supported HSV component',
        reference_observation=prior['source'], candidates=diagnostics,
        minimum_measured_consistent_overlap_pixels=REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS,
        plane_residual_limit_m=tolerance, depth_reconstruction_used=False)
    if len(candidates) != 1:
        reason = 'ambiguous' if candidates else 'unsupported'
        raise RuntimeError(f'{reason} {prior.get("perception_profile", "D4")} target association: {json.dumps(report)}')
    selected, component, support = candidates[0]
    report.update(selected_rank_by_area=selected['rank_by_area'],
        measured_ransac_support_pixels=int(np.count_nonzero(support)))
    return selected, component, support, report


def retain_recovered_target_component(final_mask, measured_support):
    """Keep one completed region backed by the already associated measured plane.

    A merged HSV component can span the table. Completion's missing-depth
    allowance must not introduce disconnected background regions as target.
    Reuse the existing minimum measured support; ambiguity always rejects.
    """
    if final_mask.shape != measured_support.shape:
        raise ValueError('Recovered target mask/support dimensions disagree')
    count, labels = cv2.connectedComponents((final_mask > 0).astype(np.uint8), connectivity=8)
    supported = [label for label in range(1, count)
        if np.count_nonzero((labels == label) & (measured_support > 0))
        >= REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS]
    if len(supported) != 1:
        raise RuntimeError('Ambiguous or unsupported completed D4 target region')
    retained = (labels == supported[0]).astype(np.uint8) * 255
    return retained, dict(method='unique completed component with associated measured-plane support',
        minimum_measured_support_pixels=REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS,
        removed_pixels=int(np.count_nonzero(final_mask) - np.count_nonzero(retained)))


def apply_d4_top_surface_completion(
    old_hull_mask,
    plane_mask,
    selected_component_mask,
    *,
    depth_m,
    plane_info,
):
    """Complete HSV-supported D4 geometry and veto measured off-plane depth."""
    contour = FROZEN.largest_contour(plane_mask)
    if contour is None:
        raise RuntimeError(
            "D4 top-surface completion requires a measured plane contour."
        )

    rectangle = cv2.minAreaRect(contour)
    # Use the same plane-oriented, HSV-supported square for activation and
    # completion. A depth-truncated plane rectangle underestimates missing RGB
    # support and can otherwise switch completion off discontinuously.
    angle = np.deg2rad(rectangle[2])
    axes = np.array([[np.cos(angle), np.sin(angle)],
                     [-np.sin(angle), np.cos(angle)]])
    ys, xs = np.where(selected_component_mask > 0)
    if not len(xs):
        raise RuntimeError("D4 completion requires nonempty selected HSV support.")
    aligned = np.column_stack((xs, ys)) @ axes.T
    lower, upper = aligned.min(axis=0), aligned.max(axis=0)
    center = (lower + upper) / 2
    side = np.min(upper - lower)
    if not np.isfinite(side) or side <= 0:
        raise RuntimeError("D4 completion requires a finite, nondegenerate square proposal.")
    corners = (center + side / 2 * np.array(
        [[-1, -1], [1, -1], [1, 1], [-1, 1]])) @ axes
    rectangle_vertices = np.rint(corners).astype(np.int32)
    completion_rect_mask = np.zeros_like(old_hull_mask)
    cv2.fillConvexPoly(completion_rect_mask, rectangle_vertices, 255)

    union_before_hsv = cv2.bitwise_or(
        old_hull_mask,
        completion_rect_mask,
    )
    candidate_mask = cv2.bitwise_and(
        union_before_hsv,
        selected_component_mask,
    )
    potential_added_mask = cv2.bitwise_and(
        candidate_mask,
        cv2.bitwise_not(old_hull_mask),
    )

    old_hull_pixels = int(np.count_nonzero(old_hull_mask))
    if old_hull_pixels <= 0:
        raise RuntimeError(
            "D4 top-surface completion requires a nonempty old hull."
        )
    potential_added_pixels = int(np.count_nonzero(potential_added_mask))
    potential_added_fraction = (
        potential_added_pixels / old_hull_pixels
    )
    active = bool(
        potential_added_fraction
        > D4_TOP_SURFACE_COMPLETION_ADDED_FRACTION_THRESHOLD
    )
    if active:
        h, w = selected_component_mask.shape
        fx, fy, cx, cy = FROZEN.get_scaled_intrinsics(w, h)
        yy, xx = np.indices((h, w))
        normal = np.array([plane_info[f"plane_normal_{a}"] for a in "xyz"])
        dot = ((xx - cx) / fx * normal[0]
               + (yy - cy) / fy * normal[1] + normal[2])
        with np.errstate(divide="ignore", invalid="ignore"):
            predicted_depth = -plane_info["plane_d"] / dot
        measured_valid = np.isfinite(depth_m) & (depth_m > 0)
        compatible = (np.abs(depth_m * dot + plane_info["plane_d"])
                      < plane_info["ransac_distance_threshold"])
        accepted = (np.isfinite(predicted_depth) & (predicted_depth > 0)
                    & (~measured_valid | compatible))
        candidate_mask = candidate_mask * accepted.astype(np.uint8)
    final_mask = ((candidate_mask if active else old_hull_mask)
                  & selected_component_mask)

    added_mask = cv2.bitwise_and(
        final_mask,
        cv2.bitwise_not(old_hull_mask),
    )
    removed_mask = cv2.bitwise_and(
        old_hull_mask,
        cv2.bitwise_not(final_mask),
    )
    added_outside_selected = cv2.bitwise_and(
        added_mask,
        cv2.bitwise_not(selected_component_mask),
    )
    added_outside_selected_pixels = int(
        np.count_nonzero(added_outside_selected)
    )
    if added_outside_selected_pixels != 0:
        raise AssertionError(
            "D4 completion added pixels outside selected HSV support."
        )

    rejected_rect_mask = cv2.bitwise_and(
        completion_rect_mask,
        cv2.bitwise_not(selected_component_mask),
    )
    diagnostics = {
        "enabled": True,
        "method": (
            "plane-oriented HSV square OR old_hull, inside selected HSV; "
            "positive plane rays and observed-depth plane consistency"
        ),
        "activation_rule": (
            "potential_hsv_supported_added_pixels / old_hull_pixels > 0.05"
        ),
        "activation_threshold": (
            D4_TOP_SURFACE_COMPLETION_ADDED_FRACTION_THRESHOLD
        ),
        "potential_added_pixels": potential_added_pixels,
        "old_hull_pixels": old_hull_pixels,
        "potential_added_fraction_of_old": float(
            potential_added_fraction
        ),
        "active": active,
        "final_pixels": int(np.count_nonzero(final_mask)),
        "added_pixels": int(np.count_nonzero(added_mask)),
        "removed_pixels_total": int(np.count_nonzero(removed_mask)),
        "removed_pixels_by_strict_hsv_intersection": int(np.count_nonzero(
            (old_hull_mask > 0) & (selected_component_mask == 0))),
        "plane_ray_check_used": bool(active),
        "activation_geometry": "plane-oriented HSV-supported square",
        "observed_plane_distance_threshold_m": float(
            plane_info["ransac_distance_threshold"]),
        "added_pixels_outside_selected_hsv": (
            added_outside_selected_pixels
        ),
        "depth_reconstruction_used": False,
        "rectangle_vertices_rounded_px": rectangle_vertices.tolist(),
    }
    masks = {
        "completion_rect_mask": completion_rect_mask,
        "candidate_mask": candidate_mask,
        "added_mask": added_mask,
        "rejected_rect_mask": rejected_rect_mask,
    }
    return final_mask, diagnostics, masks


def apply_c2_top_surface_completion(
    old_hull_mask,
    selected_component_mask,
    *,
    depth_m,
    plane_info,
):
    """Complete a C2 rectangle only where missing depth requires reconstruction."""
    contour = FROZEN.largest_contour(selected_component_mask)
    if contour is None:
        raise RuntimeError("C2 completion requires selected HSV support.")
    vertices = np.rint(cv2.boxPoints(cv2.minAreaRect(contour))).astype(np.int32)
    rectangle_mask = np.zeros_like(selected_component_mask)
    cv2.fillConvexPoly(rectangle_mask, vertices, 255)
    support = rectangle_mask & selected_component_mask
    measured_valid = np.isfinite(depth_m) & (depth_m > 0)
    missing_pixels = int(np.count_nonzero((support > 0) & ~measured_valid))
    active = missing_pixels > 0
    veto_mask = np.zeros_like(support)
    if active:
        h, w = selected_component_mask.shape
        fx, fy, cx, cy = FROZEN.get_scaled_intrinsics(w, h)
        yy, xx = np.indices((h, w))
        normal = np.array([plane_info[f"plane_normal_{a}"] for a in "xyz"])
        dot = ((xx - cx) / fx * normal[0]
               + (yy - cy) / fy * normal[1] + normal[2])
        with np.errstate(divide="ignore", invalid="ignore"):
            predicted_depth = -plane_info["plane_d"] / dot
        compatible = (np.abs(depth_m * dot + plane_info["plane_d"])
                      < plane_info["ransac_distance_threshold"])
        accepted = (np.isfinite(predicted_depth) & (predicted_depth > 0)
                    & (~measured_valid | compatible))
        final_mask = support * accepted.astype(np.uint8)
        veto_mask = support * (measured_valid & ~compatible).astype(np.uint8)
    else:
        # Preserve healthy-depth extraction exactly, without a new hull or veto.
        final_mask = old_hull_mask.copy()
    added_outside = ((final_mask > 0) & (old_hull_mask == 0)
                     & (selected_component_mask == 0))
    if np.any(added_outside):
        raise AssertionError("C2 completion added pixels outside selected HSV.")
    diagnostics = {
        "enabled": True,
        "method": "HSV rectangle with positive plane rays and measured-depth veto",
        "activation_rule": "missing_depth_pixels_in_hsv_rectangle > 0",
        "active": bool(active),
        "missing_depth_pixels_in_hsv_rectangle": missing_pixels,
        "measured_depth_conflicts_removed": int(np.count_nonzero(veto_mask)),
        "observed_plane_distance_threshold_m": float(
            plane_info["ransac_distance_threshold"]),
        "added_pixels_outside_selected_hsv": int(np.count_nonzero(added_outside)),
        "final_pixels": int(np.count_nonzero(final_mask)),
    }
    return final_mask, diagnostics, {
        "rect_mask": rectangle_mask,
        "supported_rect_mask": support,
        "depth_veto_mask": veto_mask,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument('--p2-blue-segmentation-v2', action='store_true',
        help='Explicit P2 blue-D4 experiment; chromatic candidates, unique association and measured geometry; no HSV fallback')
    parser.add_argument("--a6-target-prior", type=Path,
        help="Internal D4/C2 A6 same-frame recovery from an accepted target; never reconstructed depth")
    completion = parser.add_mutually_exclusive_group()
    completion.add_argument(
        "--enable-d4-top-surface-completion",
        action="store_true",
        help=(
            "Enable the validated D4-only gated minAreaRect mask "
            "completion. This does not reconstruct depth."
        ),
    )
    completion.add_argument(
        "--enable-c2-top-surface-completion",
        action="store_true",
        help="Enable C2-only rectangular completion when HSV support has missing depth.",
    )
    args = parser.parse_args()
    if args.p2_blue_segmentation_v2 and not args.enable_d4_top_surface_completion:
        parser.error('P2 blue segmentation v2 requires D4 top-surface extraction')
    if args.a6_target_prior is not None and not (
            args.enable_d4_top_surface_completion or args.enable_c2_top_surface_completion):
        parser.error("--a6-target-prior requires D4 or C2 completion")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rgb = cv2.imread(args.rgb)
    depth = np.load(args.depth)

    if rgb is None:
        raise RuntimeError(f"Could not read RGB: {args.rgb}")

    if depth.shape[:2] != rgb.shape[:2]:
        if args.a6_target_prior is not None:
            raise ValueError('Prior association requires registered RGB-D dimensions without resizing')
        depth = cv2.resize(
            depth,
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    depth_m, depth_scale, depth_mode = depth_to_metres(depth)

    prior = None
    recovery_color = None
    if args.a6_target_prior is not None:
        prior = json.loads(args.a6_target_prior.read_text())
        if (Path(prior['current_rgb']).resolve() != Path(args.rgb).resolve()
                or Path(prior['current_depth']).resolve() != Path(args.depth).resolve()):
            raise ValueError("Target association prior belongs to another RGB-D capture")
        prior['mask'] = cv2.imread(prior['mask_path'], cv2.IMREAD_GRAYSCALE)
        if args.enable_c2_top_surface_completion:
            if prior.get('perception_profile') != 'C2' or prior.get('object_color') not in ('red', 'green'):
                raise ValueError('C2 recovery requires explicit profile and object color')
            recovery_color = prior['object_color']

    p2_diagnostics = None
    if args.p2_blue_segmentation_v2:
        import sys
        sys.path.insert(0, str(ROOT))
        from phase3_real_robot.hybrid import p2_blue_segmentation as p2_blue
        blue_range = next((lower, upper) for name, lower, upper in REAL_TARGET_HSV_RANGES if name == 'blue')
        all_hsv_mask, p2_diagnostics = p2_blue.blue_candidates(rgb, blue_range)
    else:
        all_hsv_mask = frozen_hsv_mask_all_components(rgb, recovery_color)

    records = enumerate_components(
        all_hsv_mask,
        depth_m,
    )

    association_recovery = None
    if args.a6_target_prior is not None:
        try:
            selected, selected_mask, ransac_support, association_recovery = select_prior_supported_component(
                records, depth_m, prior)
        except (ValueError, RuntimeError) as exc:
            (out / 'association_failure.json').write_text(json.dumps(dict(
                error=str(exc), prior=str(args.a6_target_prior)), indent=2)+'\n')
            raise
    else:
        if args.p2_blue_segmentation_v2 and len([r for r in records if r['plausible']]) != 1:
            raise ValueError('P2 blue target absent or ambiguous; no nearest-component fallback')
        selected, selected_mask = select_nearest_plausible_component(records, all_hsv_mask.shape)
        ransac_support = selected_mask

    h, w = rgb.shape[:2]
    fx, fy, cx0, cy0 = FROZEN.get_scaled_intrinsics(w, h)

    # IMPORTANT: unchanged frozen RANSAC implementation.
    plane_mask, plane_info = FROZEN.make_ransac_plane_mask(
        ransac_support,
        depth_m,
        fx,
        fy,
        cx0,
        cy0,
    )
    if args.p2_blue_segmentation_v2:
        p2_diagnostics.update(p2_blue.validate_blue_component(selected_mask, plane_info,
            dict(fx=fx, fy=fy, cx=cx0, cy=cy0), FROZEN.RANSAC_DISTANCE_THRESHOLD,
            plane_mask=plane_mask))

    # IMPORTANT: unchanged frozen convex-hull implementation.
    final_mask = FROZEN.make_convex_hull_mask(plane_mask)

    d4_completion = None
    d4_completion_masks = None
    if args.enable_d4_top_surface_completion:
        old_hull_mask = final_mask
        final_mask, d4_completion, d4_completion_masks = (
            apply_d4_top_surface_completion(
                final_mask,
                plane_mask,
                selected_mask,
                depth_m=depth_m,
                plane_info=plane_info,
            )
        )
        if association_recovery is not None or args.p2_blue_segmentation_v2:
            before_identity_filter = final_mask
            final_mask, identity_filter = retain_recovered_target_component(final_mask, ransac_support)
            if association_recovery is not None:
                association_recovery['completed_target_identity'] = identity_filter
            if p2_diagnostics is not None:
                p2_diagnostics['completed_target_identity'] = identity_filter
            d4_completion['final_pixels_before_identity_filter'] = d4_completion['final_pixels']
            d4_completion['final_pixels'] = int(np.count_nonzero(final_mask))
            added_mask = final_mask & cv2.bitwise_not(old_hull_mask)
            d4_completion['added_pixels'] = int(np.count_nonzero(added_mask))
            d4_completion['removed_pixels_total'] = int(np.count_nonzero(old_hull_mask & cv2.bitwise_not(final_mask)))
            d4_completion_masks['added_mask'] = added_mask
            d4_completion_masks['identity_removed_mask'] = before_identity_filter & cv2.bitwise_not(final_mask)

    c2_completion = None
    c2_completion_masks = None
    if args.enable_c2_top_surface_completion:
        final_mask, c2_completion, c2_completion_masks = (
            apply_c2_top_surface_completion(
                final_mask,
                selected_mask,
                depth_m=depth_m,
                plane_info=plane_info,
            )
        )
        if association_recovery is not None:
            # Same identity filter as D4; no square proposal or edge harmonic.
            before_identity_filter = final_mask
            final_mask, identity_filter = retain_recovered_target_component(final_mask, ransac_support)
            association_recovery['completed_target_identity'] = identity_filter
            association_recovery.update(perception_profile='C2', object_color=recovery_color,
                object_dimensions_m=prior['object_dimensions_m'], orientation_period_deg=180.)
            c2_completion['final_pixels_before_identity_filter'] = c2_completion['final_pixels']
            c2_completion['final_pixels'] = int(np.count_nonzero(final_mask))
            c2_completion_masks['identity_removed_mask'] = before_identity_filter & cv2.bitwise_not(final_mask)

    debug, features = FROZEN.draw_debug(
        rgb,
        final_mask,
        "phase3_depth_association_plus_frozen_geometry",
    )

    overlay = rgb.copy()

    for rec in records:
        contour = rec["_contour"]
        if rec is selected:
            color = (0, 255, 0)
            thickness = 3
        else:
            color = (0, 0, 255)
            thickness = 1

        cv2.drawContours(
            overlay,
            [contour],
            -1,
            color,
            thickness,
        )

        if rec["centroid_x"] is not None:
            label = (
                f"r{rec['rank_by_area']} "
                f"z50={rec['z50_m']:.3f}"
                if rec["z50_m"] is not None
                else f"r{rec['rank_by_area']} no-depth"
            )
            cv2.putText(
                overlay,
                label,
                (
                    int(rec["centroid_x"]),
                    int(rec["centroid_y"]),
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(out / "all_frozen_hsv_components.png"), all_hsv_mask)
    cv2.imwrite(str(out / "selected_component_mask.png"), selected_mask)
    if association_recovery is not None:
        cv2.imwrite(str(out / "association_measured_plane_support.png"), ransac_support)
    cv2.imwrite(str(out / "association_overlay.png"), overlay)
    cv2.imwrite(str(out / "frozen_ransac_plane_mask.png"), plane_mask)
    cv2.imwrite(str(out / "top_surface_mask.png"), final_mask)
    cv2.imwrite(str(out / "top_surface_debug.png"), debug)
    if d4_completion_masks is not None:
        cv2.imwrite(
            str(out / "d4_completion_rect_mask.png"),
            d4_completion_masks["completion_rect_mask"],
        )
        cv2.imwrite(
            str(out / "d4_completion_candidate_mask.png"),
            d4_completion_masks["candidate_mask"],
        )
        cv2.imwrite(
            str(out / "d4_completion_added_mask.png"),
            d4_completion_masks["added_mask"],
        )
        cv2.imwrite(
            str(out / "d4_completion_rejected_rect_mask.png"),
            d4_completion_masks["rejected_rect_mask"],
        )

    if c2_completion_masks is not None:
        for name, mask in c2_completion_masks.items():
            cv2.imwrite(str(out / f"c2_completion_{name}.png"), mask)

    summary = {
        "rgb": str(args.rgb),
        "depth": str(args.depth),
        "depth_scale": depth_scale,
        "depth_mode": depth_mode,
        "target_hsv_ranges": [
            {"branch": name, "lower": list(lower), "upper": list(upper)}
            for name, lower, upper in REAL_TARGET_HSV_RANGES
        ],
        "association_policy": (
            "nearest median depth among HSV components with "
            "area >= 1000 px, a valid median depth, and "
            "(depth_valid_fraction >= 0.50 OR "
            f"valid_depth_pixel_count >= {REAL_ASSOCIATION_MIN_VALID_DEPTH_PIXELS})"
        ),
        "frozen_geometry": {
            "extractor": str(FROZEN_PATH),
            "ransac_iterations": FROZEN.RANSAC_ITERATIONS,
            "ransac_distance_threshold_m":
                FROZEN.RANSAC_DISTANCE_THRESHOLD,
            "max_points_for_ransac":
                FROZEN.MAX_POINTS_FOR_RANSAC,
        },
        "selected_component": clean_record(selected),
        "components": [clean_record(r) for r in records],
        "plane_info": plane_info,
        "features": features,
    }
    if d4_completion is not None:
        summary["d4_top_surface_completion"] = d4_completion
    if p2_diagnostics is not None:
        import hashlib
        summary['target_hsv_ranges'] = [r for r in summary['target_hsv_ranges'] if r['branch'] == 'blue']
        summary['p2_blue_segmentation_v2'] = dict(configuration=p2_blue.CONFIG, diagnostics=p2_diagnostics,
            source_sha256=hashlib.sha256(Path(p2_blue.__file__).read_bytes()).hexdigest())
        summary['association_policy'] = p2_blue.VERSION
    if association_recovery is not None:
        summary['association_policy'] = association_recovery['method']
        summary['a6_association_recovery'] = association_recovery
        if recovery_color is not None:
            summary['target_hsv_ranges'] = [r for r in summary['target_hsv_ranges']
                if r['branch'].startswith(recovery_color)]
    if c2_completion is not None:
        summary["c2_top_surface_completion"] = c2_completion

    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Depth conversion:", depth_mode)
    print("HSV components:", len(records))
    print()
    print("Selected component:")
    print(json.dumps(clean_record(selected), indent=2))
    print()
    print("Frozen plane:")
    print(json.dumps(plane_info, indent=2))
    print()
    print("Final features:")
    print(json.dumps(features, indent=2))
    print()
    print("Saved:", out)


if __name__ == "__main__":
    main()
