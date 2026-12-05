"""Collision-driven exploration, persisted policy transfer and independent brains."""
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from entrainement import approach_network
from application_mac.brain_library import BrainLibrary
from application_mac.cluster import Coordinator
from entrainement import motion_plan
from entrainement import physics


def lesson(ref):
    step=dict(op='pick',ref=ref,xyz=[0,0,0],value=0)
    return motion_plan.definition([step],[],'Soulever',{},gripper_only=ref)


class ApproachTests(unittest.TestCase):
    def test_learn_after_contact_then_transfer(self):
        layout={'added':[['red_cube',.20,-.041]],'moved':{'blue_cube':[.225,-.025]}}
        with tempfile.TemporaryDirectory() as folder:
            store=Path(folder)/'actions.json'
            brains=BrainLibrary(store,False)
            def simulate(ref,layout,training):
                m=physics.scene_model('solo',layout)
                d=mj.MjData(m)
                physics.reset(m,d,'solo')
                policy=brains.approach_policy('original')
                task=dict(lesson(ref),approach_policy=policy,approach_training=training)
                signals=[]
                result=motion_plan.run(m,physics.Rig(m),d,task,motion_plan.GRASP_START,None,None,
                                       lambda s,key:signals.append((s,key)))
                sample,=result['approach_rows']
                signal,key=signals[0]
                self.assertEqual(key,'approach_activity')
                self.assertEqual(sample['action'],signal['action'])
                w,b,v,c=approach_network.parameters(policy)
                x,h,y=map(np.asarray,signal['layers'])
                np.testing.assert_allclose(h,np.tanh(x@w+b))
                np.testing.assert_allclose(y,1/(1+np.exp(-(h@v+c))))
                if training:brains.learn_approach('original',[sample])
                return sample,result['ok']
            tried=[]
            for _ in range(5):
                row,lifted=simulate('blue_cube',layout,True)
                if not tried:self.assertEqual(row['outcome'],'collision')
                self.assertNotIn(row['action'],tried)
                tried.append(row['action'])
                if lifted:break
            self.assertTrue(lifted)
            brains.close()
            brains=BrainLibrary(store,False)
            self.addCleanup(brains.close)
            learned=brains.approach_policy('original')
            self.assertFalse(np.allclose(learned['w'],approach_network.blank()['w']))
            row,lifted=simulate('red_cube',{'added':[['red_cube',.23,-.025]],'moved':{'blue_cube':[.19,.12]}},False)
            self.assertTrue(lifted)
            self.assertEqual(row['action'],tried[-1])
            self.assertEqual(brains.approach_policy('original'),learned)
            self.assertEqual(brains.approach_policy(brains.create('Autre')),approach_network.blank())

    def test_waypoint_exploration_and_reuse(self):
        policy=approach_network.blank()
        x=[.5]*8
        policy=approach_network.learn(policy,[dict(x=x,action=1,outcome='collision',adjust=[0.,0.])])
        adjusted=approach_network.waypoint_adjustment(policy,x,1,True)
        self.assertNotEqual(adjusted,[0.,0.])
        policy=approach_network.learn(policy,[dict(x=x,action=1,outcome='lifted',adjust=adjusted)])
        self.assertEqual(approach_network.waypoint_adjustment(policy,[.51]*8,1,False),adjusted)

    def test_collision_survives_variant_group(self):
        c=Coordinator()
        m=physics.scene_model('solo')
        d=mj.MjData(m)
        physics.reset(m,d,'solo')
        initial={k:getattr(d,k).tolist() for k in ('qpos','qvel','ctrl')}
        model=approach_network.blank()
        c.start('solo',False,{'local'},3,False,lesson=lesson('blue_cube'),parallel=1,
                approach_policy=model,learn_approach=lambda rows:approach_network.learn(model,rows),
                varied=True,initial_state=initial)
        job=c.pulse('local','Mac','CPU')
        row=dict(x=[.4]*8,action=0,outcome='collision')
        c.finish('local',job['id'],[dict(score=0.,ok=False,detail='Contact',approach_rows=[row])])
        next_job=c.pulse('local','Mac','CPU')
        self.assertEqual(next_job['lesson']['blocked_routes'],[0])
        self.assertEqual(next_job['lesson']['approach_policy']['count'],1)
        self.assertNotEqual(approach_network.choose(next_job['lesson']['approach_policy'],row['x'],True,[0])['action'],0)
