import unittest
import numpy as np
from entrainement import motor_policy as motor

class MotorPolicyTests(unittest.TestCase):
    def test_update_transfer_and_collision_recovery(self):
        x=[.5]*8
        rng=np.random.default_rng(11)
        output=rng.uniform(-.9,.9,motor.N)
        row=dict(x=x,output=output.tolist(),score=3.5,ok=True)
        model=motor.learn(motor.blank(),row)
        actual,signal=motor.choose(model,x,False)
        np.testing.assert_allclose(actual,output)
        self.assertEqual(len(signal['layers'][1]),24)
        np.testing.assert_allclose(signal['layers'][2],actual)
        updated=motor.learn(model,dict(row,ok=False,score=-.8))
        other,_=motor.choose(updated,x,True)
        self.assertFalse(np.allclose(actual,other))
        np.testing.assert_allclose(motor.choose(updated,x,False)[0],output)
        self.assertTrue(np.all(np.isfinite(motor.choose(model,[.6]*8,False)[0])))

    def test_scope_and_search_bounds(self):
        goal=dict(steps=[dict(op='pick',ref='object')],gripper_only='object')
        self.assertTrue(motor.enabled(goal))
        self.assertFalse(motor.enabled(dict(goal,angle_sweep={'advance':'trial'})))
        self.assertFalse(motor.enabled(dict(goal,steps=[dict(op='open'),*goal['steps']])))
        self.assertFalse(motor.enabled(dict(goal,avoid=['other'])))
        model=motor.blank()
        for i in range(70):
            y,_=motor.choose(model,[.3]*8,True)
            self.assertTrue(np.all(np.abs(y)<=1))
            model=motor.learn(model,dict(x=[.3]*8,output=y.tolist(),score=i/100,ok=False))
        self.assertEqual(model['count'],70)
