"""Regression cases for locating and manipulating targets away from the table plane."""
import unittest

import mujoco as mj
import numpy as np

from entrainement import motion_plan
from entrainement import physics
from entrainement import wrist_vision


class SpatialVisionTests(unittest.TestCase):
    def setUp(self):
        self.layout = {'added': [['red_cube', .2325, -.0352]], 'moved': {'blue_cube': [.2811, .0543]}}
        self.model = physics.scene_model('solo', self.layout)
        self.rig = physics.Rig(self.model)
        self.data = mj.MjData(self.model)
        self.red = 'hangar_prop_1'
        self.blue = 'blue_cube'
        physics.reset(self.model, self.data, 'solo')

    def move_object(self, name, center):
        joint = self.model.body(name).jntadr[0]
        address = self.model.jnt_qposadr[joint]
        self.data.qpos[address:address + 3] = center
        mj.mj_forward(self.model, self.data)

    def test_occluded_center_can_be_localized_from_visible_faces(self):
        layout={'moved':{'blue_cube':[.20,-.04]}}
        model=physics.scene_model('solo',layout)
        rig=physics.Rig(model)
        data=mj.MjData(model)
        physics.reset(model,data,'solo')
        with mj.Renderer(model,height=wrist_vision.HEIGHT,width=wrist_vision.WIDTH) as camera:
            for pan in (0.,.04):
                data.qpos[rig.q]=[pan,*wrist_vision.VIEW_ANGLES,1.15]
                mj.mj_forward(model,data)
                image=wrist_vision.wrist_image(camera,data,rig.camera).copy()
                _,boxes=wrist_vision.color_bounds(image,'bleu')
                x,y,r,b=np.ceil(boxes[0]).astype(int)
                margin=max(2,(r-x)//4)
                image[y:y+int(.73*(b-y)),x+margin:r-margin]=0
                points=wrist_vision.locate(image,model,data,rig.camera,'bleu',camera)
                self.assertEqual(len(points),1)
                np.testing.assert_allclose(points[0],data.body('blue_cube').xpos,atol=.003)

    def test_inventory_recognizes_each_level(self):
        for top, bottom in ((self.red, self.blue), (self.blue, self.red)):
            with self.subTest(top=top):
                physics.reset(self.model, self.data, 'solo')
                self.move_object(top, self.data.body(bottom).xpos + [0, 0, .028])
                seen, _, crops, visible = wrist_vision.survey(
                    self.model, self.rig, self.data, True, catalog=motion_plan.objects(self.model))
                self.assertEqual(set(visible), {top, bottom})
                self.assertFalse(crops)
                for color, name in (('rouge', self.red), ('bleu', self.blue)):
                    self.assertEqual(len(seen[color]), 1)
                    np.testing.assert_allclose(seen[color][0], self.data.body(name).xpos, atol=.004)

    def test_elevated_cube_and_empty_view(self):
        for center, visible in (([.24, -.066, .17], True), ([2., 2., .17], False)):
            self.move_object(self.red, center)
            seen = wrist_vision.survey(self.model, self.rig, self.data)[0]
            self.assertEqual('rouge' in seen, visible)
            if visible:
                np.testing.assert_allclose(seen['rouge'][0], center, atol=.004)

    def test_reverse_stack_from_wrist_observations(self):
        self.move_object(self.red, self.data.body(self.blue).xpos + [0, 0, .028])
        state = {key: getattr(self.data, key).tolist() for key in ('qpos', 'qvel', 'ctrl')}
        steps = [dict(op=op, ref=ref, xyz=xyz, value=0) for op, ref, xyz in (
            ('pick', self.red, [0, 0, 0]), ('place', 'base', [22, -5, 0]),
            ('pick', self.blue, [0, 0, 0]), ('place', self.red, [0, 0, 0]))]
        lesson = motion_plan.definition(steps, [], 'Inverser la pile', motion_plan.objects(self.model))
        result, = physics.cpu_batch('solo', False, [motion_plan.DEFAULT], lesson,
                                    layout=self.layout, initial_state=state, trial_seconds=30, record=True)
        self.assertTrue(result['ok'], result['detail'])
        self.data.qpos[:] = result['trajectory'][-1][1]
        mj.mj_forward(self.model, self.data)
        delta = self.data.body(self.blue).xpos - self.data.body(self.red).xpos
        self.assertLess(np.linalg.norm(delta[:2]), .014)
        self.assertAlmostEqual(delta[2], .028, delta=.005)


if __name__ == '__main__':
    unittest.main()
