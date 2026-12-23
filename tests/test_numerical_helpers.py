"""Actual retained geometry plus isolated original NumPy control-law function.

Numerical fixtures here are unit-test inputs, never experimental evidence. The AST
test exercises the original function without pretending its OpenCV module imported.
"""
import ast
import importlib.util
import math
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
HAS_NUMPY=importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    import numpy as np
    spec=importlib.util.spec_from_file_location('retained_goal',ROOT/'src/rgbd_servoing/simulation/cube/utils/geometry_adaptive_visual_goal.py')
    goal=importlib.util.module_from_spec(spec);spec.loader.exec_module(goal)
    source=ROOT/'src/rgbd_servoing/simulation/cube/utils/moment_ibvs_controller.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='damped_pseudoinverse')
    body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),function]
    module=ast.fix_missing_locations(ast.Module(body=body,type_ignores=[]))
    namespace={'np':np,'math':math};exec(compile(module,str(source),'exec'),namespace)
    damped=namespace['damped_pseudoinverse']

@unittest.skipUnless(HAS_NUMPY,'NumPy not installed; no substitute scientific implementation used')
class RetainedGeometryTests(unittest.TestCase):
    def test_rigid_inverse_roundtrip(self):
        rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        transform=goal.make_transform(rotation,np.array([.12,-.02,.4]))
        np.testing.assert_allclose(goal.invert_transform(transform)@transform,np.eye(4),atol=1e-12)

    def test_top_corners_preserve_dimensions(self):
        corners=goal.physical_top_corners(.12,.05)
        self.assertEqual(corners.shape,(4,3))
        np.testing.assert_allclose(np.ptp(corners,axis=0),[.12,.05,0.])

    def test_goal_projection_respects_constraints(self):
        row=goal.solve_visual_goal(.12,.05,np.diag([1.,-1.,-1.]),np.eye(4),{'fx':600.,'fy':600.,'cx':640.,'cy':360.},1280,720,min_tcp_height_m=.1,max_tcp_height_m=.6)
        self.assertTrue(row['success'])
        self.assertEqual(row['positive_depth_corner_count'],4)
        self.assertGreaterEqual(row['minimum_corner_depth_m'],.18-1e-9)
        self.assertGreaterEqual(row['minimum_image_margin_px'],20.-1e-8)
        self.assertLessEqual(row['projected_bbox_area_ratio'],.80+1e-9)

    def test_negative_dimension_is_rejected(self):
        with self.assertRaises(ValueError):
            goal.solve_visual_goal(-.12,.05,np.diag([1.,-1.,-1.]),np.eye(4),{'fx':600.,'fy':600.,'cx':640.,'cy':360.},1280,720)

    def test_nonrigid_mount_is_rejected(self):
        mount=np.eye(4);mount[0,0]=2.
        with self.assertRaises(ValueError):
            goal.solve_visual_goal(.12,.05,np.diag([1.,-1.,-1.]),mount,{'fx':600.,'fy':600.,'cx':640.,'cy':360.},1280,720)

    def test_unfeasible_goal_is_classified(self):
        row=goal.solve_visual_goal(20.,20.,np.diag([1.,-1.,-1.]),np.eye(4),{'fx':600.,'fy':600.,'cx':640.,'cy':360.},1280,720)
        self.assertFalse(row['success'])
        self.assertIsNone(row['selected_tcp_height_m'])

    def test_original_damped_svd_filter(self):
        actual,diagnostics=damped(np.diag([1.,2.,0.]),damping=.1)
        np.testing.assert_allclose(actual,np.diag([1/1.01,2/4.01,0.]),atol=1e-12)

    def test_original_undamped_rank_deficient_inverse(self):
        actual,diagnostics=damped(np.diag([2.,0.]),damping=0.)
        np.testing.assert_allclose(actual,np.diag([.5,0.]))

    def test_original_negative_damping_is_rejected(self):
        with self.assertRaises(ValueError):damped(np.eye(2),damping=-.1)

    def test_original_nonfinite_matrix_is_rejected(self):
        with self.assertRaises(ValueError):damped(np.array([[float('nan')]]),damping=.1)

class OptionalIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('cv2') is not None,'OpenCV unavailable: integrated feature/control import not tested')
    def test_feature_control_module_import(self):
        import sys
        sys.path.insert(0,str(ROOT))
        from rgbd_servoing.simulation.cube.utils import moment_ibvs_controller
        self.assertTrue(callable(moment_ibvs_controller.compute_moment_ibvs_command))

if __name__=='__main__':unittest.main()
