"""Offline red-only table reference. No device imports and no execution approval.

Measured support belongs to the TABLE. Object features are plane intersections,
never reconstructed sensor depth. Limits reuse existing 6 mm RANSAC, 5 mm
surface/depth disagreement, 5 degree tilt and 12 mm footprint policies.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from phase3_real_robot.grasp.blue_p0_sequence import ROOT, require
from phase3_real_robot.scripts.diagnostics.diagnose_precision_pregrasp_grasp_geometry import (
    source, transform,
)

PRIOR = ROOT/'data/phase3_2026-11-06/blue_P0_trial09_height_calibration_HOME_01/height_analysis.json'


def offset_top_plane(normal, d, height=.04):
    """Unit upward n: table n.p+d=0; top n.p+d-height=0."""
    normal = np.asarray(normal, float)
    require(normal.shape == (3,) and np.isfinite(normal).all()
            and np.isclose(np.linalg.norm(normal), 1.), 'Require unit upward plane normal')
    require(height == .04, 'Red workspace reference requires known 40 mm height')
    return normal, float(d)-height


def _intersect_convex(subject, clip):
    """Float64 half-plane clipping; stable for coincident extrusion edges."""
    polygon = np.asarray(subject, float).reshape(-1, 2)
    clip = np.asarray(clip, float).reshape(-1, 2)
    signed_area = np.sum(clip[:, 0]*np.roll(clip[:, 1], -1)-clip[:, 1]*np.roll(clip[:, 0], -1))
    orientation = 1. if signed_area >= 0 else -1.
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        if not len(polygon):
            break
        edge = b-a
        def side(point):
            delta = point-a
            return orientation*(edge[0]*delta[1]-edge[1]*delta[0])
        result = []
        previous = polygon[-1]; previous_side = side(previous)
        for current in polygon:
            current_side = side(current)
            before, after = previous_side >= -1e-9, current_side >= -1e-9
            if before != after:
                fraction = previous_side/(previous_side-current_side)
                result.append(previous+np.clip(fraction, 0., 1.)*(current-previous))
            if after:
                result.append(current)
            previous, previous_side = current, current_side
        polygon = np.asarray(result, float).reshape(-1, 2)
    return polygon.astype(np.float32).reshape(-1, 1, 2)


def top_footprint_from_silhouette(contour, normal, top_d, intrinsics, height=.04):
    """Remove visible vertical-side extent using known extrusion height.

    On the top plane, a cuboid's silhouette is S=conv(T, s*T), measured
    relative to the camera's normal projection, with s=Dtop/Dtable. Hence
    its true top footprint is S intersect (S/s). Fit in metric plane
    coordinates, rather than treating an image rectangle as a top face.
    No expected length/width is used to force the reconstructed dimensions.
    """
    n = np.asarray(normal, float)
    k = intrinsics
    def intersect_rays(uv):
        uv = np.asarray(uv, float)
        rays = np.c_[(uv[:, 0]-k['cx'])/k['fx'], (uv[:, 1]-k['cy'])/k['fy'], np.ones(len(uv))]
        z = -top_d/(rays @ n)
        require(np.isfinite(z).all() and np.all(z > 0), 'Invalid red silhouette intersections')
        return rays*z[:, None]
    hull = cv2.convexHull(contour)[:, 0, :]
    points = intersect_rays(hull)
    origin = -top_d*n
    first = np.eye(3)[np.argmin(abs(n))]
    first -= n*(first @ n); first /= np.linalg.norm(first)
    basis = np.c_[first, np.cross(n, first)]
    # Millimetres avoid OpenCV 4.2 polygon-intersection precision loss for
    # polygons whose metric area is only ~0.0075 square metres.
    silhouette = cv2.convexHull(((points-origin) @ basis*1000).astype(np.float32))
    scale = top_d/(top_d+height)
    require(0 < scale < 1, 'Camera must be above red top and workbench')
    footprint = _intersect_convex(silhouette, np.asarray(silhouette, float)/scale)
    area = cv2.contourArea(footprint) if len(footprint) >= 3 else 0.
    require(np.isfinite(area) and area > 0, 'Invalid reconstructed top footprint')
    rect = cv2.minAreaRect(footprint)
    corners = origin+cv2.boxPoints(rect).astype(float)/1000 @ basis.T
    centre = origin+np.asarray(rect[0])/1000 @ basis.T
    features = np.vstack([centre, corners])
    uv = features[:, :2]/features[:, 2, None]*[k['fx'], k['fy']]+[k['cx'], k['cy']]
    old = intersect_rays(cv2.boxPoints(cv2.minAreaRect(contour)))
    return features, uv, dict(method='known_height_silhouette_extrusion_intersection',
        object_height_m=height, top_to_table_normal_distance_ratio=float(scale),
        original_rgb_rectangle_top_projection_edges_m=np.linalg.norm(np.roll(old, -1, axis=0)-old, axis=1).tolist())


def _fit(points):
    require(len(points) >= 591, 'Insufficient measured workspace support')
    rng = np.random.default_rng(42)
    sampled = points[rng.choice(len(points), min(12000, len(points)), replace=False)]
    best, count = None, -1
    for _ in range(400):
        p = sampled[rng.choice(len(sampled), 3, replace=False)]
        n = np.cross(p[1]-p[0], p[2]-p[0]); length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        n /= length; d = -float(n @ p[0])
        score = int(np.count_nonzero(abs(sampled @ n+d) < .006))
        if score > count:
            best, count = (n, d), score
    require(best is not None, 'Workspace RANSAC failed')
    n, d = best
    for _ in range(4):
        use = abs(points @ n+d) < .006
        require(use.sum() >= 591, 'Insufficient measured table inliers')
        centre = points[use].mean(axis=0)
        _, _, vh = np.linalg.svd(points[use]-centre, full_matrices=False)
        n = vh[-1]; d = -float(n @ centre)
    return n, d, abs(points @ n+d) < .006


def estimate_workspace_surface(observation, folder, *, ransac_inliers=True):
    """Shared-planner surface provider for explicitly NONEXECUTING previews."""
    from phase3_real_robot.adapters.perception import real_target_association as association
    folder = Path(folder)
    capture = folder/'capture' if (folder/'capture').is_dir() else folder
    rgb = cv2.imread(str(capture/'rgb.png'))
    raw = np.load(capture/'depth.npy', allow_pickle=False)
    k = observation['intrinsics']; camera = transform(observation['base_T_camera'])
    require(rgb is not None and raw.dtype == np.uint16 and raw.shape == rgb.shape[:2]
            and raw.shape == (720, 1280), 'Require original registered 720p uint16 depth')
    metadata = json.loads((capture/'metadata.json').read_text())
    require(metadata['depth_saved_type'] == 'transformed_depth_to_color', 'Depth is not registered')
    depth = raw.astype(float)*.001
    hsv_mask = association.frozen_hsv_mask_all_components(rgb, 'red')
    # RGB extent is independent of the corrupted red depth/plane admission.
    contour = association.FROZEN.largest_contour(hsv_mask)
    require(contour is not None and cv2.contourArea(contour) >= 1000, 'Missing red RGB component')
    object_mask = np.zeros(raw.shape, np.uint8)
    cv2.drawContours(object_mask, [contour], -1, 255, -1)
    h, w = raw.shape; yy, xx = np.indices(raw.shape)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    # Inspected views show a neutral paper-covered bench and black fingertips.
    # Exclude object plus 25 px (~10 mm), coloured objects, dark hardware,
    # image borders, invalid neighbours and >5 mm local discontinuities.
    excluded = cv2.dilate(object_mask, np.ones((51, 51), np.uint8)) > 0
    measured = (raw > 50) & (raw < 5000)
    interior = cv2.erode(measured.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    local_span = (cv2.dilate(raw, np.ones((3, 3), np.uint8)).astype(int)
                  - cv2.erode(raw, np.ones((3, 3), np.uint8)).astype(int))
    candidate = ((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 70) & ~excluded & interior
                 & (local_span <= 5) & (xx > 40) & (xx < 1200) & (yy > 30) & (yy < 710))
    v, u = np.where(candidate)
    rays = np.c_[(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], np.ones(len(u))]
    points = rays*depth[candidate, None]
    normal, d, use = _fit(points)
    if (camera[:3, :3] @ normal)[2] < 0:
        normal, d = -normal, -d
    normal_base = camera[:3, :3] @ normal
    d_base = d-float(normal_base @ camera[:3, 3])
    require(normal_base[2] >= np.cos(np.radians(5.)), 'Workspace plane is not horizontal')
    residual = np.percentile(abs(points[use] @ normal+d), [50, 95])
    require(residual[1] <= .005, 'Measured workspace residual exceeds 5 mm')
    _, top_d = offset_top_plane(normal, d)
    features_camera, uv, footprint_info = top_footprint_from_silhouette(contour, normal, top_d, k)
    centre_uv = uv[0]
    feature_rays = np.c_[(uv[:, 0]-k['cx'])/k['fx'], (uv[:, 1]-k['cy'])/k['fy'], np.ones(5)]
    features_base = features_camera @ camera[:3, :3].T+camera[:3, 3]
    corners = features_base[1:]
    edges = np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)
    require(np.all(abs(np.sort(edges)-[.05, .05, .15, .15]) <= .012), 'Reconstructed red dimensions disagree')
    support = np.c_[u[use], v[use]].astype(np.float32)
    hull = cv2.convexHull(support)
    distances = [float(cv2.pointPolygonTest(hull, tuple(map(float, p)), True)) for p in uv]
    require(min(distances) >= 0 and distances[0] > 0, 'Table support does not surround red features')
    condition = float(np.linalg.cond(rays[use]))
    require(np.isfinite(condition) and condition <= 1e4, 'Ill-conditioned table support')
    splits = []
    for side in (u < centre_uv[0]-25, u > centre_uv[0]+25,
                 v < centre_uv[1]-25, v > centre_uv[1]+25):
        subset = points[use & side]
        require(len(subset) >= 591, 'Missing independent measured table support on a side')
        mean = subset.mean(axis=0)
        _, _, vh = np.linalg.svd(subset-mean, full_matrices=False)
        ns = vh[-1]; ds = -float(ns @ mean)
        estimate = -ds/float(feature_rays[0] @ ns)
        require(np.isfinite(estimate) and estimate > 0, 'Invalid independent table fit')
        splits.append(float(estimate))
    require(np.ptp(splits) <= .005, 'Independent table fits disagree by more than 5 mm')
    prior = json.loads(PRIOR.read_text())['table_fit']
    pn, pp = np.array(prior['normal_base']), np.array(prior['point_base'])
    x = features_base[0]
    prior_z = pp[2]-(pn[0]*(x[0]-pp[0])+pn[1]*(x[1]-pp[1]))/pn[2]
    table_z = (-d_base-normal_base[0]*x[0]-normal_base[1]*x[1])/normal_base[2]
    # Historical global-plane agreement is diagnostic only. The grasp is
    # relative to this freshly measured local table, not the old base-height datum.
    actual_object_fraction = float(np.count_nonzero((object_mask > 0) & measured)/np.count_nonzero(object_mask))
    quadrant = (support[:, 0] >= centre_uv[0]).astype(int)+2*(support[:, 1] >= centre_uv[1]).astype(int)
    report = dict(
        surface_estimation='workspace_table_plus_known_40mm_height',
        workspace_acceptance_passed=True, execution_authorized=False,
        depth_source=source(capture/'depth.npy'), rgb_source=source(capture/'rgb.png'),
        metadata_source=source(capture/'metadata.json'), prior_calibration=source(PRIOR),
        intrinsics=k, base_T_camera=camera.tolist(),
        pose_provenance='Supplied measured camera pose; standalone swap requires operator-confirmed unchanged pose',
        measured_support_source='Original measured surrounding table pixels, not red-object measurements',
        object_height_m=.04, object_height_source='Operator: cuboid flat on bench, height 40 mm',
        table_candidate_pixels=len(points), table_measured_inliers=int(use.sum()),
        table_plane_camera=dict(normal=normal.tolist(), d=d),
        table_plane_base=dict(normal=normal_base.tolist(), d=d_base),
        top_plane_camera=dict(normal=normal.tolist(), d=top_d),
        table_z_at_object_base_m=float(table_z), prior_table_height_difference_m=float(table_z-prior_z),
        historical_reference_used_for_admission=False,
        independent_table_ray_depths_m=splits,
        table_measured_quadrant_pixels_tl_tr_bl_br=np.bincount(quadrant, minlength=4).tolist(),
        # Deliberately keep actual object coverage. Never turn table support into 35% object depth.
        valid_fraction=actual_object_fraction, object_measured_depth_fraction=actual_object_fraction,
        object_depth_35_passed=actual_object_fraction >= .35,
        reconstructed_depth_counted_as_measured=False,
        point_base_m=x.tolist(), normal_base=normal_base.tolist(),
        point_camera_m=features_camera[0].tolist(), normal_camera=normal.tolist(),
        corners_base_m=corners.tolist(), footprint_edges_m=edges.tolist(),
        footprint_reconstruction=footprint_info,
        centroid_extrapolated=False, centroid_support_signed_distance_px=distances[0],
        corners_support_signed_distance_px=distances[1:],
        measured_support_hull_area_px2=float(cv2.contourArea(hull)),
        measured_support_ray_design_condition=condition,
        orthogonal_residual_median_p95_m=residual.tolist(),
        residual_scope='Measured table residuals; inferred red top has additional height/calibration uncertainty',
        acceptance_policy='Fresh measured table support, four-side consistency, horizontal tilt and footprint checks; historical reference diagnostic only',
    )
    return report, x, normal_base
