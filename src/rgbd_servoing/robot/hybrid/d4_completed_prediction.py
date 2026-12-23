"""Opt-in real A6 planar prediction from the production D4 segmentation.

Plane-ray depths are model geometry only. No measured depth is supplied or
modified here; physical trajectory guards retain their measured-point model.
"""
import cv2
import numpy as np

from rgbd_servoing.simulation.cube.utils.moment_visual_features import (
    compute_moment_visual_features, wrap_orientation_error_deg,
)

PREDICTION_MODES = ("valid-depth-hull", "completed-d4-mask")


def prediction_configuration(mode, profile):
    if mode not in PREDICTION_MODES:
        raise ValueError("Unknown A6 prediction mode")
    if mode == "completed-d4-mask" and profile != "D4":
        raise ValueError("Completed-mask A6 prediction requires --perception-profile D4")
    return dict(a6_prediction_mode=mode)


def _pose(value):
    pose = np.asarray(value, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-10, rtol=0)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-8, rtol=0)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-8, rtol=0)):
        raise ValueError("Invalid completed-surface camera transform")
    return pose.copy()


class CompletedD4Prediction:
    def __init__(self, mask, camera, plane, intrinsics, stack):
        self.stack = stack
        self.camera = _pose(camera)
        self.k = dict(intrinsics)
        k = self.k
        if (not np.isfinite([k[x] for x in ('fx', 'fy', 'cx', 'cy')]).all()
                or k['fx'] <= 0 or k['fy'] <= 0):
            raise ValueError("Invalid completed-surface intrinsics")
        if (mask.shape != (k['height'], k['width']) or not np.isfinite(mask).all()
                or not np.any(mask > 0)):
            raise ValueError("Invalid completed D4 mask")
        self.mask = (mask > 0).astype(np.uint8)*255
        if not isinstance(plane, dict) or not all(
                key in plane for key in ('plane_normal_x', 'plane_normal_y', 'plane_normal_z', 'plane_d')):
            raise ValueError("Missing recorded D4 plane geometry")
        self.normal = np.array([plane['plane_normal_'+axis] for axis in 'xyz'], float)
        self.offset = float(plane['plane_d'])
        norm = np.linalg.norm(self.normal)
        if not np.isfinite([*self.normal, self.offset]).all() or norm <= 1e-12 or abs(self.offset) <= 1e-12:
            raise ValueError("Invalid recorded D4 plane geometry")
        # Normalize both coefficients, preserving the recorded plane exactly.
        self.normal /= norm
        self.offset /= norm
        self.K = np.array([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1.]])
        self.inv_K = np.linalg.inv(self.K)
        v, u = np.where(self.mask > 0)
        rays = np.c_[(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], np.ones(len(u))]
        self.points = rays*self._depths(rays, self.normal, self.offset)[:, None]

    def _depths(self, rays, normal, offset):
        denominator = rays @ normal
        if not np.isfinite(denominator).all() or np.any(abs(denominator) <= 1e-12):
            raise ValueError("Completed-surface ray parallel to recorded plane")
        depth = -offset/denominator
        init = self.stack.initializer
        if not np.all(np.isfinite(depth) & (depth > init.CORNER_MIN_DEPTH) & (depth < init.CORNER_MAX_DEPTH)):
            raise ValueError("Invalid completed-surface model depth")
        return depth

    def __call__(self, points_world, saved_camera_pose, desired_angle_deg):
        # Decode the existing frozen saved-USD convention; no extrinsic change.
        target = np.asarray(saved_camera_pose, float).copy()
        target[:3, :3] = target[:3, :3].T @ self.stack.initializer.SELECTED_CAMERA_FLIP
        return self.predict(target, desired_angle_deg)

    def predict(self, target, desired_angle_deg):
        target = _pose(target)
        k = self.k
        rotation = target[:3, :3].T @ self.camera[:3, :3]
        translation = target[:3, :3].T @ (self.camera[:3, 3]-target[:3, 3])
        points = self.points @ rotation.T + translation
        depth = points[:, 2]
        if not np.all(np.isfinite(points)) or np.any(depth <= 1e-6):
            raise ValueError("Invalid completed-surface projection depth")
        projected = np.c_[k['fx']*points[:, 0]/depth+k['cx'], k['fy']*points[:, 1]/depth+k['cy']]
        if not np.isfinite(projected).all():
            raise ValueError("Nonfinite completed-surface projection")
        margin = float(min(projected[:, 0].min(), projected[:, 1].min(),
                           k['width']-1-projected[:, 0].max(), k['height']-1-projected[:, 1].max()))
        homography = self.K @ (rotation-np.outer(translation, self.normal)/self.offset) @ self.inv_K
        if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) <= 1e-12:
            raise ValueError("Invalid completed-surface homography")
        mask = cv2.warpPerspective(self.mask, homography, (k['width'], k['height']),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        moments = compute_moment_visual_features(mask, k)
        if not moments['mask_valid']:
            raise ValueError("Invalid completed-surface rasterization")
        quad = self.stack.corner.extract_quad_from_mask_ibvs(mask)
        normal = rotation @ self.normal
        offset = self.offset-normal @ translation
        rays = np.c_[(quad[:, 0]-k['cx'])/k['fx'], (quad[:, 1]-k['cy'])/k['fy'], np.ones(4)]
        corner_depth = self._depths(rays, normal, offset)
        matrix = self.stack.initializer.build_corner_L(quad, corner_depth)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        area = float(cv2.contourArea(max(contours, key=cv2.contourArea)))
        theta = moments['principal_angle_deg']
        c2 = wrap_orientation_error_deg(theta, desired_angle_deg, 'rectangle_c2')
        # area_px matches the unchanged measured contour-area reference. Full
        # raster moments remain separately recorded, including the pixel area.
        # Unclipped margin is passed to the ORIGINAL frozen endpoint gates;
        # clipping cannot turn an unsafe candidate into an admitted candidate.
        return mask, dict(positive_depth_count=len(depth), total_point_count=len(depth),
            minimum_depth_m=float(depth.min()), median_depth_m=float(np.median(depth)), maximum_depth_m=float(depth.max()),
            centroid_px=moments['centroid_px'], area_px=area, moment_area_px=moments['area_px'],
            raster_moments=moments, area_normalized=moments['area_normalized'],
            inverse_sqrt_normalized_area=moments['inverse_sqrt_area'], raw_principal_theta_deg=theta,
            desired_goal_principal_theta_deg=desired_angle_deg,
            signed_c2_goal_relative_orientation_error_deg=c2, absolute_c2_goal_relative_orientation_error_deg=abs(c2),
            visibility_margin_px=margin, projected_hull_uv=cv2.convexHull(projected.astype(np.float32)).reshape(-1, 2),
            interaction_matrix_rank=int(np.linalg.matrix_rank(matrix, tol=1e-8)),
            interaction_matrix_condition=float(np.linalg.cond(matrix)), predicted_corner_depths_m=corner_depth,
            interaction_matrix_diagnostic_status='recorded_plane_model_not_measured_depth',
            a6_prediction_mode='completed-d4-mask', prediction_area_definition='largest_external_contour',
            prediction_depth_source='recorded_plane_model_only')
