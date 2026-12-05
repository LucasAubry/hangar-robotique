"""Sensor-driven anticipation, local persistence and closed-loop action selection."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from application_mac.brain_library import BrainLibrary
from application_mac.cluster import Coordinator
from entrainement import motion_plan
from entrainement import physics
from entrainement import world_model


def task(op='world_forecast',side=0):
    return motion_plan.definition([dict(op=op,ref='hand',xyz=[0,side,0],value=0)],[],'Monde')


def layout(kind,xy):
    return {'removed':['blue_cube'],'added':[[kind,*xy]]}


class WorldTests(unittest.TestCase):
    def test_forecast_and_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'actions.json'
            library=BrainLibrary(path,False)
            # Vary object, position and contact side. No scene pose or simulator
            # velocity is passed to the predictor, including at evaluation.
            for i in range(12):
                props=layout(('ball','blue_cube','pebble','cylinder')[(i+i//4)%4],(.22,.025))
                session=Coordinator()
                session.start('solo',False,{'local'},1,False,lesson=task(),layout=props,
                              world_policy=library.world_policy('original'),
                              learn_world=lambda rows:library.learn_world('original',rows))
                job=session.pulse('local','Mac','CPU')
                result=physics.cpu_batch('solo',False,job['params'],job['lesson'],layout=props)
                session.finish('local',job['id'],result)
                self.assertFalse(session.run['error'])
            model=library.world_policy('original')
            self.assertGreater(model['samples'],80)
            self.assertGreater(np.linalg.norm(model['weights']),.01)
            library.close()
            reopened=BrainLibrary(path,False)
            self.assertEqual(model,reopened.world_policy('original'))
            self.assertEqual(reopened.world_policy(reopened.create('Autre'))['samples'],0)
            for side in (-1,1):
                for kind in ('blue_cube','cylinder'):
                    props=layout(kind,(.213,-.012))
                    lesson=dict(task('world_push',side),world_model=model)
                    r,=physics.cpu_batch('solo',False,[motion_plan.DEFAULT],lesson,layout=props)
                    rep=r['world_report']
                    print('Poussée',kind,side,rep,flush=True)
                    self.assertTrue(r['ok'],r['detail'])
                    self.assertGreater(rep['advance_mm'],15)
                    self.assertLess(rep['error_mm'],rep['stationary_mm'])
                    self.assertNotIn('world_rows',r)
            # A rolling ball among a stationary cube, starting on a held-out
            # trajectory. Only the test fixture reads the initial free joint.
            props={'added':[['ball',.24,-.06]],'moved':{'blue_cube':[.175,.105]}}
            m=physics.scene_model('solo',props)
            d=mj.MjData(m)
            physics.reset(m,d,'solo')
            dof=m.body_dofadr[m.body('ball').id]
            d.qvel[dof:dof+2]=[.016,.113]
            mj.mj_forward(m,d)
            initial={k:getattr(d,k).tolist() for k in ('qpos','qvel','ctrl')}
            lesson=dict(task(),world_model=model)
            r,=physics.cpu_batch('solo',False,[motion_plan.DEFAULT],lesson,layout=props,initial_state=initial)
            self.assertTrue(r['ok'],r['detail'])
            report=r['world_report']
            print('Balle en mouvement',report,flush=True)
            self.assertGreaterEqual(report['samples'],8)
            self.assertLess(report['error_mm'],4)
            self.assertLess(report['error_mm'],report['stationary_mm']/2)
            self.assertEqual(model,reopened.world_policy('original'))
            reopened.close()

    def test_missing_and_ambiguous(self):
        for props in ({'removed':['blue_cube']},{'added':[['ball',.22,.11]]}):
            r,=physics.cpu_batch('solo',False,[motion_plan.DEFAULT],task(),layout=props)
            self.assertFalse(r['ok'])
            self.assertNotIn('world_rows',r)

    def test_time_horizon(self):
        m=physics.load('solo')
        d=mj.MjData(m)
        physics.reset(m,d,'solo')
        times=[]
        see=world_model.TableCamera.observe
        def stamped(sensor):
            times.append(sensor.ep.d.time)
            return see(sensor)
        with patch.object(world_model.TableCamera,'observe',stamped):
            r,=physics.cpu_batch('solo',False,[motion_plan.DEFAULT],dict(task(),world_training=True),
                                 trial_seconds=10)
        self.assertIn('world_rows',r)
        np.testing.assert_allclose(np.diff(times[-15:]),world_model.HORIZON,atol=1e-8)


if __name__=='__main__':
    unittest.main()
