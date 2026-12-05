"""The task outcome selects the grip, including off-centre grips."""
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from application_mac.cluster import Coordinator
from entrainement import motion_plan
from entrainement import physics
from application_mac.trial_history import History


class GraspTrainingTests(unittest.TestCase):
    def setUp(self):
        self.layout = {'moved': {'blue_cube': [.20, -.04]}, 'added': [['red_cube', .20, .055]]}
        self.model = physics.scene_model('solo', self.layout)
        data = mj.MjData(self.model)
        physics.reset(self.model, data, 'solo')
        self.state = {key: getattr(data, key).tolist() for key in ('qpos', 'qvel', 'ctrl')}
        self.steps = [dict(op=op, ref=ref, value=0, xyz=[0, 0, 0])
                      for op, ref in [('pick', 'blue_cube'), ('place', 'red_cube')]]

    def lesson(self, sweep=None):
        return motion_plan.definition(self.steps, [], 'Empiler les cubes',
                                      motion_plan.objects(self.model), angle_sweep=sweep)

    def test_free_grip_can_succeed_off_center(self):
        # A previously discovered grasp with a lateral offset of 15 mm.
        grip = [-.02337, .00438, .01215, .01508, .65768, 2.1808]
        result, = physics.cpu_batch('solo', False, [grip], self.lesson(), layout=self.layout,
                                    initial_state=self.state, record=True)
        self.assertTrue(result['ok'], result['detail'])
        data = mj.MjData(self.model)
        data.qpos[:] = result['trajectory'][-1][1]
        mj.mj_forward(self.model, data)
        separation = data.body('blue_cube').xpos - data.body('hangar_prop_1').xpos
        self.assertAlmostEqual(separation[2], .028, delta=.005)
        self.assertLess(np.linalg.norm(separation[:2]), .020)

    def test_out_of_order_angles_resume_at_missing_trials(self):
        task = self.lesson(dict(advance='trial', min=0, max=3, step=1))
        with tempfile.TemporaryDirectory() as folder:
            def trainer():
                history = History(Path(folder)/'tests.sqlite', {})
                coordinator = Coordinator(history)
                coordinator.start('solo', False, {'local'}, 8, False, task, action=task['id'],
                                  item=task, layout=self.layout, parallel=4)
                return coordinator

            def claim(coordinator, lanes):
                return [coordinator.pulse('local', 'Mac', 'CPU', lane=i) for i in range(lanes)]

            coordinator = trainer()
            jobs = claim(coordinator, 4)
            self.assertEqual([job['lesson']['trial_angle'] for job in jobs], [0, 1, 2, 3])
            for index in (3, 1):
                coordinator.finish('local', jobs[index]['id'], [dict(ok=False, score=0.)])
            coordinator.stop()

            coordinator = trainer()
            remaining = claim(coordinator, 2)
            self.assertEqual([job['lesson']['trial_angle'] for job in remaining], [0, 2])
            for job in reversed(remaining):
                coordinator.finish('local', job['id'], [dict(ok=False, score=0.)])
            self.assertFalse(coordinator.run['active'])
            self.assertEqual(coordinator.run['angle_index'], 4)

    def test_retry_and_resume_use_the_angle_and_task(self):
        task = self.lesson(dict(advance='success', min=0, max=1, step=1))
        with tempfile.TemporaryDirectory() as folder:
            def trainer():
                history = History(Path(folder)/'tests.sqlite', {})
                coordinator = Coordinator(history)
                coordinator.rng.seed(21)
                coordinator.start('solo', False, {'local'}, 10, True, task, action=task['id'],
                                  item=task, layout=self.layout, initial_state=self.state)
                return coordinator

            coordinator = trainer()
            def attempt(ok):
                job = coordinator.pulse('local', 'Mac', 'CPU')
                angle = job['lesson']['trial_angle']
                coordinator.finish('local', job['id'], [dict(ok=ok, score=float(ok), measured_angle=angle)])
                return angle, job['params'][0]

            first_angle, failed = attempt(False)
            next_angle, learned = attempt(True)
            self.assertEqual((first_angle, next_angle), (0, 0))
            self.assertNotEqual(failed, learned)
            coordinator.stop()
            coordinator = trainer()
            self.assertEqual(attempt(True), (1, learned))
            self.assertFalse(coordinator.run['active'])


if __name__ == '__main__':
    unittest.main()
