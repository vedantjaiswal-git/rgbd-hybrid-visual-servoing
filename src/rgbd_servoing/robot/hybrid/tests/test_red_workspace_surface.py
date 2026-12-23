"""Saved-data and analytical regressions; no acquisition, Git or actuator I/O."""
import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from rgbd_servoing.robot.grasp import blue_p0_sequence as common
from rgbd_servoing.robot.grasp import red_p0_sequence as red
from rgbd_servoing.robot.grasp import red_workspace_surface as workspace
from rgbd_servoing.robot.hybrid.tests.test_red_p0_grasp_sequence import measured_fixture


class WorkspaceSurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = common.ROOT/'data/phase3_2026-11-11/R1_red_P0/precision_pregrasp'
        cls.original = cls.trial/'observations/observation_033'
        cls.aligned = common.ROOT/'data/phase3_2026-11-11/red_green_depth_comparison/red_aligned_with_green'
        cls.obs = json.loads((cls.original/'observation.json').read_text())
        cls.results = [workspace.estimate_workspace_surface(cls.obs, p)
                       for p in (cls.original, cls.aligned)]

    def test_height_offset_is_along_normal_not_camera_z(self):
        n = np.array([.3, .4, np.sqrt(.75)])
        _, dtop = workspace.offset_top_plane(n, -.3)
        point = n*.3
        self.assertAlmostEqual(n @ (point+.04*n)+dtop, 0.)
        self.assertGreater(abs(n @ (point+[0., 0., .04])+dtop), .005)
        with self.assertRaises(common.NotReady): workspace.offset_top_plane(n, -.3, .05)

    def test_both_red_frames_have_independent_measured_support_and_stable_planes(self):
        a, b = [result[0] for result in self.results]
        for r in (a, b):
            self.assertTrue(r['workspace_acceptance_passed'])
            self.assertFalse(r['execution_authorized'])
            self.assertFalse(r['object_depth_35_passed'])
            self.assertFalse(r['reconstructed_depth_counted_as_measured'])
            self.assertGreater(r['table_measured_inliers'], 390000)
            self.assertLess(r['orthogonal_residual_median_p95_m'][1], .002)
            self.assertLess(np.ptp(r['independent_table_ray_depths_m']), .002)
            self.assertLess(abs(r['prior_table_height_difference_m']), .003)
        na = np.array(a['table_plane_camera']['normal']); nb = np.array(b['table_plane_camera']['normal'])
        self.assertLess(np.degrees(np.arccos(np.clip(na @ nb, -1., 1.))), .02)
        self.assertLess(abs(a['table_plane_camera']['d']-b['table_plane_camera']['d']), .001)

    def test_green_measured_top_independently_agrees_with_offset_plane(self):
        from rgbd_servoing.robot.adapters.perception import real_target_association as association
        p = common.ROOT/'data/phase3_2026-11-11/red_green_depth_comparison/green_same_pose'
        rgb = cv2.imread(str(p/'rgb.png')); depth = np.load(p/'depth.npy')*.001
        mask = association.frozen_hsv_mask_all_components(rgb, 'green')
        _, mask = association.select_nearest_plausible_component(association.enumerate_components(mask, depth), mask.shape)
        k = self.obs['intrinsics']
        pm, pi = association.FROZEN.make_ransac_plane_mask(mask, depth, k['fx'], k['fy'], k['cx'], k['cy'])
        top, _, _ = association.apply_c2_top_surface_completion(association.FROZEN.make_convex_hull_mask(pm),
                                                              mask, depth_m=depth, plane_info=pi)
        valid = (top > 0) & (depth > .05)
        v, u = np.where(valid)
        points = np.c_[(u-k['cx'])/k['fx'], (v-k['cy'])/k['fy'], np.ones(len(u))]*depth[valid, None]
        r = self.results[0][0]; n = np.array(r['top_plane_camera']['normal']); d = r['top_plane_camera']['d']
        residual = abs(points @ n+d)
        self.assertLess(np.median(residual), .005)
        self.assertGreater(np.mean(residual < .005), .95)

    def test_invalid_pose_and_missing_support_reject(self):
        obs = copy.deepcopy(self.obs); obs['base_T_camera'] = np.eye(4).tolist()
        with self.assertRaises(common.NotReady): workspace.estimate_workspace_surface(obs, self.original)
        with self.assertRaises(common.NotReady): workspace._fit(np.zeros((100, 3)))

    def test_saved_pose_common_path_preview_preserves_limits_but_never_authorizes(self):
        from rgbd_servoing.robot.scripts.grasp.grasp_blue import OfflineHardware
        hardware = OfflineHardware(self.trial)
        # Cached surface only avoids repeating the exact same saved-data fit.
        with patch.object(workspace, 'estimate_workspace_surface', return_value=self.results[0]):
            plan = red.preview_red_workspace_plan(self.obs, self.original, measured_fixture(), hardware.kin)
        self.assertTrue(plan['workspace_preview_geometry_ready'], plan['blockers'])
        self.assertFalse(plan['ready'])
        self.assertFalse(plan['execution_authorized'])
        self.assertTrue(plan['lift']['reverses_descent'])
        self.assertAlmostEqual(plan['calculated_descent_m'], .11177083473473508)
        self.assertLessEqual(plan['descent']['peak_joint_speed_rad_s'], .018+1e-10)
        self.assertLessEqual(plan['descent']['peak_jacobian_condition'], 15.)

    def test_direct_red_35_percent_guard_remains_and_input_is_unchanged(self):
        path = self.original/'capture/depth.npy'
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        with patch.object(red, 'prepare_plan') as planner:
            result = red.prepare_red_plan(self.obs, self.original, measured_fixture(), None)
        self.assertFalse(result['ready']); planner.assert_not_called()
        self.assertIn('35%', result['blockers'][0])
        self.assertEqual(before, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__': unittest.main()
