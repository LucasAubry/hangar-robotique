"""Offline regression for wrist-depth grasps. Fixtures alone know the object geometry."""
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from entrainement import lessons
from entrainement import motion_plan
from entrainement import physics


def task():
    return motion_plan.definition([dict(op='pick_unknown', ref='hand', xyz=[0,0,0], value=0)],
                                  [], 'Attrape un objet inconnu')


def novel_scene(shape, size, xy, yaw, color):
    spec = mj.MjSpec.from_file(str(physics.ASSETS/'solo.xml'))
    body = spec.body('blue_cube')
    body.name = 'test_piece'
    half_height = size[1] if shape == 'cylinder' else size[0] if shape == 'sphere' else size[2]
    body.pos = [*xy, half_height]
    body.quat = [np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
    geom = body.geoms[0]
    geom.name = 'test_surface'
    geom.type = getattr(mj.mjtGeom, 'mjGEOM_'+shape.upper())
    geom.size, geom.rgba = size, color
    return spec.compile(), half_height


class UnknownGraspTests(unittest.TestCase):
    def test_unseen_geometry(self):
        cases = [('cylinder', [.010,.018,0]), ('cylinder',[.020,.024,0]),
                 ('box',[.022,.013,.018]), ('ellipsoid',[.029,.013,.015]),
                 ('sphere',[.019,0,0])]
        rng = np.random.default_rng(5353)
        for shape, size in cases:
            for xy in ((.22,.045), (.24,-.05)):
                with self.subTest(shape=shape, size=size, xy=xy):
                    m, half_height = novel_scene(shape, size, xy, rng.uniform(-1,1), [*rng.random(3),1])
                    d = mj.MjData(m)
                    physics.reset(m, d, 'solo')
                    with patch.object(motion_plan.Episode, 'find', side_effect=AssertionError('catalog lookup')):
                        r = motion_plan.run(m, physics.Rig(m), d, task(), motion_plan.DEFAULT, None, None)
                    self.assertTrue(r['ok'], r['detail'])
                    self.assertGreater(d.body('test_piece').xpos[2] - half_height, .03)

    def test_any_red_cube(self):
        layout = {'added': [['red_cube', .23, .065], ['red_cube', .24, -.06],
                            ['red_cube', .28, .01]], 'moved': {'blue_cube': [.18, .0]}}
        m = physics.scene_model('solo', layout)
        d = mj.MjData(m)
        physics.reset(m, d, 'solo')
        lesson = motion_plan.definition([dict(op='pick_unknown', ref='red_cube', xyz=[0,0,0], value=0)],
                                        [], 'Attrape un cube rouge')
        result = motion_plan.run(m, physics.Rig(m), d, lesson, motion_plan.DEFAULT, None, None)
        self.assertTrue(result['ok'], result['detail'])
        red = [name for name, appearance in motion_plan.objects(m).items() if appearance['color']=='rouge']
        self.assertEqual(sum(d.body(name).xpos[2] > .05 for name in red), 1)
        self.assertLess(d.body('blue_cube').xpos[2], .025)
        result, = physics.cpu_batch('solo', False, [motion_plan.DEFAULT], lesson,
                                    layout={'added': [['ball', .20, .06]]})
        self.assertFalse(result['ok'])
        self.assertIn('Aucun cube rouge', result['detail'])

    def test_refusals(self):
        for layout, message in (({'removed':['blue_cube']}, 'Aucun objet'),
                                ({'added':[['pebble',.19,.08]]}, 'Plusieurs objets')):
            result, = physics.cpu_batch('solo',False,[motion_plan.DEFAULT],task(),layout=layout)
            self.assertFalse(result['ok'])
            self.assertIn(message,result['detail'])
        m, _ = novel_scene('cylinder',[.065,.021,0],[.24,.02],0,[.1,.1,.1,1])
        d = mj.MjData(m)
        physics.reset(m,d,'solo')
        r = motion_plan.run(m,physics.Rig(m),d,task(),motion_plan.DEFAULT,None,None)
        self.assertFalse(r['ok'])
        self.assertIn('trop large',r['detail'])

    def test_editor_and_timed_trial(self):
        lesson = task()
        lessons.validate(lesson)
        layout = {'removed':['blue_cube'], 'added':[['pebble',.22,.04]]}
        r, = physics.cpu_batch('solo',False,[motion_plan.DEFAULT],lesson,
                               layout=layout,trial_seconds=15,record=True)
        self.assertTrue(r['ok'],r['detail'])
        self.assertGreater(len(r['trajectory']),10)


if __name__ == '__main__':
    unittest.main()
