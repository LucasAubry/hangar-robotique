"""Neural policy, supervised corrections and online learning in the real trial loop."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from entrainement import grasp_network as net
from application_mac.brain_library import BrainLibrary
from application_mac.cluster import Coordinator
from tests.test_unknown_grasp import task
from entrainement import physics
from entrainement import motion_plan


class NeuralGraspTests(unittest.TestCase):
    def setUp(self):
        cache=tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.path=Path(cache.name)/'actions.json'
        self.brains=BrainLibrary(self.path, False)
        self.addCleanup(self.brains.close)

    def simulate(self, testing, notes='', count=1, key='original', layout=None):
        coordinator=Coordinator()
        layout=layout or {'removed':['blue_cube'],'added':[['pebble',.22,.04]]}
        coordinator.start('solo',False,{'local'},count,False,lesson=task(),seed=motion_plan.DEFAULT,
                          testing=testing,parallel=1,layout=layout,notes=notes,
                          grasp_policy=self.brains.grasp_policy(key),
                          learn_grasp=lambda e:self.brains.learn_grasp(key,e))
        observations=[]
        while coordinator.run['active']:
            job=coordinator.pulse('local','Mac','CPU')
            self.assertTrue(job, coordinator.run['error'])
            result=physics.cpu_batch('solo',False,job['params'],job['lesson'],layout=layout)
            coordinator.finish('local',job['id'],result)
            observations.append(result[0])
        self.assertFalse(coordinator.run['error'])
        return observations

    def test_trial_and_correction_persist(self):
        baseline,=self.simulate(True)
        self.assertTrue(baseline['ok'])
        first=self.brains.grasp_policy('original')
        self.assertEqual(first['count'],0)
        series=self.simulate(False,'prends-la un peu plus bas et serre moins',3)
        after=self.brains.grasp_policy('original')
        self.assertFalse(np.allclose(first['w'],after['w']))
        self.assertEqual([o['measurements']['neural_trials'] for o in series],[0,1,2])
        self.brains=BrainLibrary(self.path,False)
        self.addCleanup(self.brains.close)
        other=self.brains.create('Neuf')
        self.assertEqual(self.brains.grasp_policy(other),first)
        restored,=self.simulate(True)
        self.assertTrue(restored['ok'],restored['detail'])
        self.assertEqual(restored['measurements']['neural_trials'],3)
        before,now=(o['measurements'] for o in (baseline,restored))
        self.assertLess(now['contact_height_mm'],before['contact_height_mm']-2)
        self.assertGreater(now['closing_rad'],before['closing_rad']+.03)
        self.assertEqual(self.brains.grasp_policy('original'),after)
        print('Contact mm / fermeture rad',[(m['contact_height_mm'],m['closing_rad']) for m in (before,now)])

    def test_outcome_signal_and_no_target(self):
        x=[0.,0.,0.,0.,0.,1.]
        model=net.blank()
        initial=net.choose(model,x,[0,0],False)
        for _ in range(10):
            model=net.learn(model,dict(observation=x,action=initial,ok=False,labels=[0,0]))
        self.assertNotEqual(initial,net.choose(model,x,[0,0],False))
        observations=self.simulate(False,layout={'removed':['blue_cube']})
        self.assertFalse(observations[0]['ok'])
        self.assertEqual(self.brains.grasp_policy('original')['count'],0)

    def test_supported_notes(self):
        self.assertEqual(net.correction('Attrape-la plus haut, serre plus fort'),[1,1])
        with self.assertRaises(ValueError):net.correction('plus bas et plus haut')
        with self.assertRaises(ValueError):net.correction('déplace le cube')

if __name__=='__main__':
    unittest.main()
