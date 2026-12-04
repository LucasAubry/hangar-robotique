"""Generate nearby, repeatable arrangements of the loose objects in a user's room."""
import math
import random

import mujoco as mj
import numpy as np


class PracticeRoom:
    def __init__(self,model,state):
        self.state={k:np.asarray(v,dtype=float).copy() for k,v in state.items()}
        self.objects=[]
        footprint={}
        for joint in range(model.njnt):
            if model.jnt_type[joint]!=mj.mjtJoint.mjJNT_FREE:continue
            body=model.body(int(model.jnt_bodyid[joint]))
            first=int(model.body_geomadr[body.id])
            stop=first+int(model.body_geomnum[body.id])
            footprint[body.name]=max((np.linalg.norm(model.geom_pos[g,:2])+model.geom_rbound[g]
                                      for g in range(first,stop)),default=0.)
            self.objects.append((body.name,int(model.jnt_qposadr[joint])))
        self.center=np.mean([self.state['qpos'][q:q+2] for _,q in self.objects],axis=0) if self.objects else np.zeros(2)

        self.jitter={}
        for name,q in self.objects:
            pos=self.state['qpos'][q:q+2]
            gaps=(np.linalg.norm(pos-self.state['qpos'][other_q:other_q+2])-footprint[name]-footprint[other]
                  for other,other_q in self.objects if other!=name)
            # Objects resting on each other stay together. Separated objects can move independently.
            self.jitter[name]=max(0.,min(.012,min(gaps,default=0.)*.2))

    def variant(self,seed,index):
        rng=random.Random(seed)
        direction=rng.uniform(-math.pi,math.pi)+index*2*math.pi/3
        shift=rng.uniform(.009,.021)*np.array([math.cos(direction),math.sin(direction)])
        yaw=rng.uniform(-.14,.14)*(index-1)
        rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        twist=np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)])
        state={k:v.copy() for k,v in self.state.items()}
        scale=(.96,1.,1.04)[(index+seed%3)%3]
        places={}
        for name,q in self.objects:
            pos=state['qpos'][q:q+2]
            pos[:]=self.center+scale*(rotation@(pos-self.center))+shift
            angle=rng.uniform(-math.pi,math.pi)
            pos+=self.jitter[name]*rng.random()*np.array([math.cos(angle),math.sin(angle)])
            state['qpos'][q+2]*=scale
            quat=state['qpos'][q+3:q+7]
            mj.mju_mulQuat(quat,twist,quat.copy())
            places[name]=pos.tolist()
        return {k:v.tolist() for k,v in state.items()},places,scale
