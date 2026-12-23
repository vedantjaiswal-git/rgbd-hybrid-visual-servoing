"""Pure saved-geometry/selection regressions; never initialize ROS or a camera."""
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from rgbd_servoing.robot.hybrid.batched_projection import select_projection
from rgbd_servoing.robot.hybrid.frozen_policy import make_stack


def unsupported_projection(points_world, camera_pose, desired_goal_angle_deg):
    selected_points = np.asarray(points_world)
    return selected_points


class BatchedProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=dict(fx=606.32611084,fy=606.06768799,cx=636.87774658,cy=366.11541748,width=1280,height=720)
        cls.stack=make_stack(cls.k,[.08,.08,.04])
        cls.original=staticmethod(cls.stack.geometry.predicted_mask_and_metrics)
        cls.optimized=select_projection(cls.original,'batched')
        cls.pose=cls.stack.geometry.world_camera_optical_to_saved_camera_prim_pose(np.eye(4))
        uv=np.array([[300.,200.],[400.,200.],[400.,300.],[300.,300.],[350.,250.]])
        cls.points=np.c_[(uv[:,0]-cls.k['cx'])*.25/cls.k['fx'],(uv[:,1]-cls.k['cy'])*.25/cls.k['fy'],np.full(len(uv),.25)]

    def test_default_is_the_original_callable(self):
        self.assertIs(select_projection(self.original),self.original)

    def test_downstream_ast_is_unchanged(self):
        self.assertEqual(self.optimized.original_tail_ast_sha256,self.optimized.batched_tail_ast_sha256)

    def test_full_mask_and_features_are_exact_for_regular_input(self):
        a,x=self.original(self.points,self.pose,0.)
        b,y=self.optimized(self.points,self.pose,0.)
        self.assertTrue(np.array_equal(a,b))
        for key,value in x.items():
            if isinstance(value,np.ndarray):self.assertTrue(np.array_equal(value,y[key]),key)
            else:self.assertEqual(value,y[key],key)

    def test_empty_and_malformed_inputs_retain_exception_type_and_text(self):
        for p in [[],np.empty((0,3)),np.ones(3),np.ones((5,4))]:
            errors=[]
            for fn in [self.original,self.optimized]:
                try:fn(p,self.pose,0.)
                except Exception as e:errors.append((type(e),str(e)))
            self.assertEqual(len(errors),2)
            self.assertEqual(errors[0],errors[1])

    def test_readonly_and_float32_inputs_are_preserved(self):
        for p in [self.points.astype(np.float32),self.points.copy()]:
            p.flags.writeable=False
            a,x=self.original(p,self.pose,0.);b,y=self.optimized(p,self.pose,0.)
            self.assertTrue(np.array_equal(a,b))
            self.assertEqual(x['minimum_depth_m'],y['minimum_depth_m'])

    def test_unknown_mode_and_unreviewed_source_fail_closed(self):
        with self.assertRaisesRegex(ValueError,'Unknown validation projection mode'):
            select_projection(self.original,'unknown')
        with self.assertRaisesRegex(ValueError,'Unsupported legacy projection source'):
            select_projection(unsupported_projection,'batched')

    def test_deleted_calibration_binding_cannot_reuse_an_old_value(self):
        namespace=self.original.__globals__
        old=namespace.pop('INTRINSICS')
        try:
            for fn in [self.original,self.optimized]:
                with self.assertRaisesRegex(NameError,"INTRINSICS"):
                    fn(self.points,self.pose,0.)
        finally:namespace['INTRINSICS']=old

    def test_live_selection_still_fails_closed_on_unreviewed_source_before_io(self):
        from rgbd_servoing.robot.hybrid.real_io import RealIO
        self.assertEqual(inspect.signature(RealIO).parameters['validation_projection'].default,'legacy')
        stack=SimpleNamespace(geometry=SimpleNamespace(predicted_mask_and_metrics=unsupported_projection))
        with self.assertRaisesRegex(ValueError,'Unsupported legacy projection source'):
            RealIO(stack,Path('/not/a/valid/output'),live=True,
                perception_profile='D4',validation_projection='batched')


if __name__=='__main__':unittest.main()
