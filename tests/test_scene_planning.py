"""Rehearse protected grasps using the wrist-camera scene map."""
import unittest

import mujoco as mj
import numpy as np

from entrainement import motion_plan
from entrainement import physics


class ScenePlanningTests(unittest.TestCase):
    def setUp(self):
        layout = {'added': [['red_cube', .23, .065], ['red_cube', .30, -.08]],
                  'moved': {'blue_cube': [.20, -.04]}}
        self.model = physics.scene_model('solo', layout)
        self.rig = physics.Rig(self.model)
        self.data = mj.MjData(self.model)
        physics.reset(self.model, self.data, 'solo')
        self.task = motion_plan.definition([dict(op='pick', ref='blue_cube', value=0, xyz=[0,0,0])],
                                           ['red_cube'], 'Éviter le rouge', motion_plan.objects(self.model))

    def stack_red(self):
        body = self.model.body('hangar_prop_1')
        address = self.model.jnt_qposadr[body.jntadr[0]]
        self.data.qpos[address:address+3] = self.data.body('blue_cube').xpos + [0., 0., .028]
        mj.mj_forward(self.model, self.data)

    def simulate(self):
        return motion_plan.run(self.model, self.rig, self.data, self.task,
                               motion_plan.GRASP_START, None, None)

    def test_recognizes_blocked_lift_without_actuating(self):
        self.stack_red()
        before = self.data.qpos.copy()
        result = self.simulate()
        self.assertFalse(result['ok'])
        self.assertIn('Levée bloquée', result['detail'])
        self.assertEqual(result['obstacle_counts'], {'rouge': 2})
        np.testing.assert_array_equal(self.data.qpos, before)

    def test_free_approach_is_rehearsed_and_executed(self):
        result = self.simulate()
        self.assertTrue(result['ok'], result['detail'])
        self.assertGreater(result['plan_candidates'], 0)
        self.assertGreater(self.data.body('blue_cube').xpos[2], .055)

    def test_rechecks_after_an_obstacle_moves(self):
        episode = motion_plan.Episode(self.model, self.rig, self.data, self.task,
                                      motion_plan.GRASP_START, None, None)
        episode.observe_obstacles()
        check = episode.check_passage
        def moved(ref, point, **kwargs):
            self.stack_red()
            return check(ref, point, **kwargs)
        episode.check_passage = moved
        with self.assertRaisesRegex(motion_plan.Miss, 'Levée bloquée'):
            episode.execute(self.task['steps'][0])
        self.assertLess(self.data.body('blue_cube').xpos[2], .025)


if __name__ == '__main__':
    unittest.main()
