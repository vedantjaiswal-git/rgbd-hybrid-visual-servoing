"""Fail closed on loss of a static D4 target between real A6 observations.

Transport the previous accepted mask/plane with measured camera poses. Plane
depth is a prediction only: residuals always use the NEW measured depth image.
This check neither selects a different component nor changes measured features.
"""
import cv2
import numpy as np

from rgbd_servoing.robot.hybrid.d4_completed_prediction import _pose


def reference(observation):
    return dict(mask=np.asarray(observation['mask']).copy(),
        base_T_camera=_pose(observation['base_T_camera']),
        intrinsics=dict(observation['intrinsics']),
        plane=dict(observation['perception']['plane_info']),
        source=str(observation['metric_dir']))


def check(previous, observation):
    k = previous['intrinsics']
    if k != observation['intrinsics']:
        raise ValueError('A6 target continuity requires unchanged camera intrinsics')
    source = _pose(previous['base_T_camera'])
    target = _pose(observation['base_T_camera'])
    plane = previous['plane']
    normal = np.array([plane['plane_normal_'+axis] for axis in 'xyz'], float)
    offset = float(plane['plane_d'])
    norm = np.linalg.norm(normal)
    tolerance = float(plane['ransac_distance_threshold'])
    if (not np.isfinite([*normal, offset, tolerance]).all() or norm <= 1e-12
            or abs(offset) <= 1e-12 or tolerance <= 0):
        raise ValueError('Invalid previous accepted target plane')
    normal, offset = normal/norm, offset/norm
    rotation = target[:3, :3].T @ source[:3, :3]
    translation = target[:3, :3].T @ (source[:3, 3]-target[:3, 3])
    matrix = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.]])
    homography = matrix @ (rotation-np.outer(translation, normal)/offset) @ np.linalg.inv(matrix)
    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) <= 1e-12:
        raise ValueError('Invalid target continuity projection')
    shape = (k['height'], k['width'])
    mask = np.asarray(observation['mask']) > 0
    depth = np.asarray(observation['depth_m'], float)
    if mask.shape != shape or depth.shape != shape or previous['mask'].shape != shape:
        raise ValueError('Target continuity image dimensions disagree')
    projected = cv2.warpPerspective(previous['mask'], homography, (k['width'], k['height']),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    overlap = int(np.count_nonzero(mask & (projected > 0)))
    v, u = np.where(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    points = np.c_[(u-k['cx'])*z/k['fx'], (v-k['cy'])*z/k['fy'], z]
    current_normal = rotation @ normal
    current_offset = offset-current_normal @ translation
    residual = np.abs(points @ current_normal+current_offset)
    median = float(np.median(residual)) if len(residual) else None
    checks = dict(projected_target_overlap=overlap > 0,
        measured_depth_matches_previous_target_plane=median is not None and median <= tolerance)
    return dict(passed=all(checks.values()), checks=checks,
        failed=[key for key, value in checks.items() if not value],
        reference_observation=previous['source'], overlap_pixels=overlap,
        measured_pixel_count=len(z), median_plane_residual_m=median,
        p95_plane_residual_m=float(np.percentile(residual, 95)) if len(residual) else None,
        plane_residual_limit_m=tolerance,
        limit_source='previous accepted target RANSAC distance threshold',
        depth_source='current measured depth only')
