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


ZONE_LIMITS=(10,90)


def occupied_boxes(model,state,ignore=()):
    """Floor footprints of collision geometry at the pose used for this trial."""
    data=mj.MjData(model)
    data.qpos[:]=state['qpos']
    mj.mj_fwdPosition(model,data)
    boxes=[]
    for g in range(model.ngeom):
        if model.geom_type[g]==mj.mjtGeom.mjGEOM_PLANE or not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
        if model.body_rootid[model.geom_bodyid[g]] in ignore:continue
        center,extent=model.geom_aabb[g].reshape(2,3)
        axes=data.geom_xmat[g].reshape(3,3)
        center=data.geom_xpos[g]+axes@center
        extent=np.abs(axes)@extent
        if center[2]-extent[2]>.125:continue
        boxes.append((center[:2]-extent[:2],center[:2]+extent[:2]))
    return boxes


class RectangleRoom:
    """Place each loose object entirely inside its own floor rectangle."""
    def __init__(self,model,state,zones,scale=1.):
        self.scale=scale
        self.state={key:np.asarray(value).copy() for key,value in state.items()}
        pose=mj.MjData(model)
        pose.qpos[:]=state['qpos']
        mj.mj_fwdPosition(model,pose)
        self.objects=[]
        movable=set()
        for joint in range(model.njnt):
            if model.jnt_type[joint]!=mj.mjtJoint.mjJNT_FREE:continue
            body=model.body(int(model.jnt_bodyid[joint]))
            if not body.name or not body.geomnum[0]:continue
            zone=zones.get(body.name,dict(center=pose.xpos[body.id,:2],span=34))
            width=zone['span']
            depth=zone.get('depth',width)
            center=np.asarray(zone['center'],dtype=float)
            if (any(type(n) is not int or not ZONE_LIMITS[0]<=n<=ZONE_LIMITS[1] for n in (width,depth))
                    or center.shape!=(2,) or not np.isfinite(center).all() or np.any(abs(center)>5)):
                raise ValueError('Zone de placement invalide pour cet objet.')
            extent=np.zeros(2)
            floor=pose.xpos[body.id,2]
            for g in np.flatnonzero(model.body_rootid[model.geom_bodyid]==body.id):
                if not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
                origin,size=model.geom_aabb[g].reshape(2,3)
                axes=pose.geom_xmat[g].reshape(3,3)
                offset=pose.geom_xpos[g]+axes@origin
                bound=abs(axes)@size
                extent=np.maximum(extent,abs(offset[:2]-pose.xpos[body.id,:2])+bound[:2])
                floor=min(floor,offset[2]-bound[2])
            half=np.array([width,depth])*.005
            lo=np.maximum(center-half,-5.)+extent
            hi=np.minimum(center+half,5.)-extent
            if np.any(lo>hi):raise ValueError(f'Zone trop petite pour {body.name}.')
            self.objects.append((body.name,model.jnt_qposadr[joint],model.jnt_dofadr[joint],lo,hi,extent,floor))
            movable.add(body.id)
        self.obstacles=occupied_boxes(model,state,movable)

    def variant(self,seed,index):
        rng=random.Random((seed<<2)+index)
        state={key:value.copy() for key,value in self.state.items()}
        boxes=self.obstacles.copy()
        places={}
        for name,q,v,lo,hi,extent,floor in self.objects:
            for _ in range(320):
                point=np.array([rng.uniform(a,b) for a,b in zip(lo,hi)])
                if all(np.any(np.maximum(low-point-extent,point-high-extent)>=.01) for low,high in boxes):
                    break
            else:
                raise ValueError('Pas assez de place. Agrandis ou déplace la zone.')
            state['qpos'][q:q+2]=point
            state['qpos'][q+2]+=.0001-floor
            state['qvel'][v:v+6]=0
            boxes.append((point-extent,point+extent))
            places[name]=point.tolist()
        return {k:v.tolist() for k,v in state.items()},places,self.scale
