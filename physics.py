"""Common MuJoCo scenes and grasp experiment, also used by remote agents."""
from pathlib import Path
from functools import lru_cache
import os
import time
import coaching
import scene_objects
import lessons
import spatial_goal
import free_grasp
import ball_grasp
import wrist_vision
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from mujoco import rollout

ASSETS=Path(__file__).resolve().parent/'assets'
SCENES={'solo':'Un SO-101','duo':'Deux SO-101','mixed':'SO-101 et pousseur','objects':'Cube et balle'}
JOINTS=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
HOME=np.array([0.,-.85,.95,.95,0.,1.15])
TIMES=(90,110,110,130,260)
HOLD=250
VERSION=15

@lru_cache(maxsize=4)
def load(scene):
    if scene not in SCENES: raise ValueError('Scène inconnue')
    return mj.MjModel.from_xml_path(str(ASSETS/(scene+'.xml')))

def scene_model(scene,layout=None):
    if scene not in SCENES:raise ValueError('Scène inconnue')
    edits=scene_objects.freeze(layout)
    if not any(edits):return load(scene)
    return scene_objects.compile_scene(str(ASSETS/(scene+'.xml')),*edits)


class Rig:
    def __init__(self,m,second=False):
        self.m=m
        self.coaching={}
        self.prefix='b_' if second else ''
        self.a=np.array([m.actuator(self.prefix+j).id for j in JOINTS])
        self.q=np.array([m.jnt_qposadr[m.joint(self.prefix+j).id] for j in JOINTS])
        self.site=m.site(self.prefix+'gripperframe').id
        self.camera=self.prefix+'wrist_view'
        self.base=m.body(self.prefix+'base').pos.copy()
        self.sign=-1 if second else 1
        self.probe=mj.MjData(m)

    def xy(self,world):
        return (world[:2]-self.base[:2])*self.sign

    def position(self,angles):
        self.probe.qpos[self.q]=angles
        mj.mj_kinematics(self.m,self.probe)
        return self.probe.site_xpos[self.site].copy()

    def solve(self,angles,target_x,z,pitch):
        """Two planar joint deltas with fixed total pitch; pan handled separately."""
        q=angles.copy()
        def fk(u):
            q[1:4]=[u[0],u[1],pitch-u.sum()]
            p=self.position(q)
            xy=self.xy(p)-[.0388353,0]
            return np.array([xy@[np.cos(q[0]),-np.sin(q[0])]+.0388353,p[2]])
        u=q[1:3].copy()
        for _ in range(25):
            p=fk(u);residual=[target_x,z]-p
            if np.linalg.norm(residual)<.00015:break
            jac=np.column_stack([(fk(u+v*.0001)-p)/.0001 for v in np.eye(2)])
            u+=np.clip(np.linalg.lstsq(jac,residual,rcond=1e-5)[0],-.25,.25)
        fk(u)
        limits=self.m.actuator_ctrlrange[self.a]
        return np.clip(q,limits[:,0],limits[:,1])

def reset(m,d,scene):
    mj.mj_resetData(m,d)
    for second in ([False,True] if scene=='duo' else [False]):
        rig=Rig(m,second); d.qpos[rig.q]=HOME; d.ctrl[rig.a]=HOME
    mj.mj_forward(m,d)

def controls(m,rig,d,params,cube=None):
    if cube is None:cube=d.body('blue_cube').xpos.copy()
    offset,depth=params
    axis=rig.xy(cube)-[.0388353,0]
    reach=np.linalg.norm(axis)+.0388353+offset
    q=d.ctrl[rig.a].copy();q[0]=-np.arctan2(axis[1],axis[0])
    def goal(z,g):
        t=rig.solve(q,reach,z,np.pi/2);t[5]=g;return t
    low=goal(depth,1.15);closed=low.copy();closed[5]=-.11
    high=goal(.078,-.11)
    goals=[goal(.074,1.15),low,closed,high,high]
    ctrl=np.broadcast_to(d.ctrl,(sum(TIMES),m.nu)).copy()
    i=0;prev=d.ctrl[rig.a].copy()
    for target,n in zip(goals,TIMES):
        weight=np.minimum(1,np.arange(1,n+1)*1.35/n)[:,None]
        ctrl[i:i+n,rig.a]=prev+(target-prev)*weight
        i+=n;prev=target
    return ctrl

def place_cube(model,data,xy):
    joint=model.body('blue_cube').jntadr[0]
    q=model.jnt_qposadr[joint]
    v=model.jnt_dofadr[joint]
    data.qpos[q:q+7]=[*xy,.0141,1,0,0,0]
    data.qvel[v:v+6]=0
    mj.mj_forward(model,data)


@dataclass
class Trial:
    model: object
    rig: Rig
    initial: object
    world: object
    scan: np.ndarray
    commands: np.ndarray
    detected: bool


def plan_trial(scene,second,params,lesson=None,live=None,record=None,layout=None,adjustments=None):
    m=scene_model(scene,layout);rig=Rig(m,second)
    rig.coaching=coaching.validate(adjustments)
    d=mj.MjData(m);reset(m,d,scene)
    # A passive partner is parked away from the test cube.
    if scene=='duo':
        idle=Rig(m,not second);d.ctrl[idle.a[0]]=1.15;d.qpos[idle.q[0]]=1.15
    mj.mj_forward(m,d)
    if ball_grasp.matches(lesson):
        if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'ball_surface')<0:raise ValueError('Ajoute une balle orange à la scène.')
        if 'placement' in lesson:place_cube(m,d,lesson['placement'])
        if 'ball_xy' in lesson:
            joint=m.body('ball').jntadr[0]
            address=m.jnt_qposadr[joint]
            d.qpos[address:address+2]=lesson['ball_xy']
            mj.mj_forward(m,d)
        if lesson.get('avoid_red') and 'rouge' in wrist_vision.survey(m,rig,d)[0]:
            raise ValueError('Cube rouge repéré. Évitement non validé.')
        return Trial(m,rig,d,d,np.empty((0,m.nu)),np.empty((len(params),0,m.nu)),True)
    visual_example=lesson is None and adjustments is not None
    if free_grasp.matches(lesson) or visual_example:
        if lesson and 'placement' in lesson:place_cube(m,d,lesson['placement'])
        if lesson and lesson.get('avoid_red'):
            seen,_=wrist_vision.survey(m,rig,d)
            if 'rouge' in seen:raise ValueError('Cube rouge repéré par la caméra. Son évitement reste à configurer.')
        initial=mj.MjData(m)
        mj.mj_copyData(initial,m,d)
        grasp_steps=sum(TIMES) if visual_example else free_grasp.BLOCKS*free_grasp.BLOCK_STEPS+free_grasp.HOLD
        def search_frame(step,q,stage):
            if record is not None:
                record.append((step,q.copy()))
                return True
            return live(step,wrist_vision.MAX_SCAN+grasp_steps,np.tile(q,(len(params),1)),stage)
        target,scan=wrist_vision.scan(m,rig,d,search_frame if live or record is not None else None,pace=live is not None)
        commands=np.empty((len(params),0,m.nu))
        if target is not None:
            paths=([controls(m,rig,d,p,target) for p in params] if visual_example else
                   [free_grasp.command_path(m,rig,d,p,target,lesson["goal"]) for p in params])
            commands=np.stack([coaching.commands(path,rig,d.ctrl) for path in paths])
        return Trial(m,rig,initial,d,scan,commands,target is not None)
    if lesson:
        commands=[lessons.command_path(m,rig,d,lesson,p) for p in params]
    else:
        commands=[controls(m,rig,d,p) for p in params]
    return Trial(m,rig,d,d,np.empty((0,m.nu)),np.stack([coaching.commands(path,rig,d.ctrl) for path in commands]),True)


def prepare(scene,second,params,lesson=None,layout=None,adjustments=None):
    trial=plan_trial(scene,second,params,lesson,layout=layout,adjustments=adjustments)
    if ball_grasp.matches(lesson):
        _,commands=ball_grasp.episode(trial.model,trial.rig,trial.initial,params[0],replay=True)
        return trial.model,trial.rig,trial.initial,np.asarray(commands)[None,:,:]
    prefix=np.broadcast_to(trial.scan,(len(params),*trial.scan.shape))
    return trial.model,trial.rig,trial.initial,np.concatenate([prefix,trial.commands],axis=1)


def motion_frames(trial,live,lesson):
    if live is None or not len(trial.scan):return live
    offset=len(trial.scan)
    ordered=trial.rig.coaching.get('procedure')=='visual_grasp' or (lesson and lesson.get('goal')==free_grasp.HEIGHT_GOAL)
    def notify(step,total,q):
        stage='grasp'
        if ordered:
            stage=('approach','align','close_jaw','lift_cube','hold_cube')[min(4,(step-1)//free_grasp.BLOCK_STEPS)]
        return live(offset+step,offset+total,q,stage)
    return notify


def evaluate(m,rig,qposes):
    """Cube clear of the table and inside the jaw region during the last second."""
    address=m.jnt_qposadr[m.body('blue_cube').jntadr[0]]
    out=[]
    for path in qposes:
        scores=[]
        for q in path:
            cube=q[address:address+3]; jaw=rig.position(q[rig.q])
            scores.append(min(cube[2]-.044,.052-np.linalg.norm(cube-jaw)))
        s=float(min(scores))
        if not np.isfinite(s):raise ValueError('Physique instable')
        out.append({'ok':s>=0,'score':round(s,6)})
    return out

def score_batch(m,rig,lesson,goals,hold):
    if spatial_goal.matches(lesson):return spatial_goal.evaluate(lesson,m,rig,hold)
    if lesson and lesson['goal']==free_grasp.DISPLACE_GOAL:
        origin=lesson.get('placement',m.body('blue_cube').pos[:2])
        return free_grasp.evaluate_displacement(m,rig,hold,origin)
    if free_grasp.matches(lesson):return free_grasp.evaluate(m,rig,hold,lesson["goal"]==free_grasp.HEIGHT_GOAL)
    grasp=evaluate(m,rig,hold) if not lesson or lesson['goal']=='lift' else None
    if lesson:return lessons.score_poses(lesson,goals,grasp)
    return grasp

def live_cpu(m,rig,d,ctrl,lesson,notify):
    worlds=[mj.MjData(m) for _ in ctrl]
    for world in worlds:
        mj.mj_copyData(world,m,d)
    hold=[];goals=[];steps=ctrl.shape[1];start=time.monotonic()
    for i in range(steps):
        for world,commands in zip(worlds,ctrl):
            world.ctrl[:]=commands[i];mj.mj_step(m,world)
        phase=lesson and i<lessons.PHASE*len(lesson.get('poses', ())) and (i+1)%lessons.PHASE==0
        tail=(i+1)%free_grasp.SAMPLE==0 if free_grasp.matches(lesson) else i>=steps-HOLD and (i-steps+HOLD)%5==0
        frame=i%16==0 or i==steps-1
        if phase or tail or frame:
            positions=np.stack([world.qpos for world in worlds])
            if phase:goals.append(positions[:,rig.q])
            if tail:hold.append(positions)
            if frame:
                if not notify(i+1,steps,positions):raise InterruptedError('Essai arrêté')
                time.sleep(max(0,start+(i+1)*m.opt.timestep-time.monotonic()))
    return score_batch(m,rig,lesson,np.stack(goals,axis=1) if goals else None,np.stack(hold,axis=1))

def start_batch(scene,second,params,lesson,live,record,layout,adjustments):
    scan=[] if record else None
    trial=plan_trial(scene,second,params,lesson,live,scan,layout,adjustments)
    paths=[[ [step,q.round(7).tolist()] for step,q in scan] for _ in params] if record else None
    return trial,paths


def attach_paths(results,paths):
    if paths is not None:
        for result,path in zip(results,paths):result['trajectory']=path
    return results


def cpu_batch(scene,second,params,lesson=None,live=None,record=False,layout=None,adjustments=None):
    trial,paths=start_batch(scene,second,params,lesson,live,record,layout,adjustments)
    if not trial.detected:return attach_paths([dict(ok=False,score=-1.,measured=False) for _ in params],paths)
    m,rig,d,ctrl=trial.model,trial.rig,trial.world,trial.commands
    live=motion_frames(trial,live,lesson)
    if ball_grasp.matches(lesson):
        results=[ball_grasp.episode(m,rig,d,p,live,record=paths[i] if paths is not None else None)[0] for i,p in enumerate(params)]
        return attach_paths(results,paths)
    if live:return live_cpu(m,rig,d,ctrl,lesson,live)
    flags=mj.mjtState.mjSTATE_FULLPHYSICS
    initial=np.zeros(mj.mj_stateSize(m,flags));mj.mj_getState(m,d,initial,flags)
    scratch=[mj.MjData(m) for _ in range(min(len(params),4,os.cpu_count() or 1))]
    states,_=rollout.rollout(m,scratch,initial[None,:],ctrl)
    poses=states[:,:,1:1+m.nq]
    if record:
        indices=sorted(set(range(0,ctrl.shape[1],16))|{ctrl.shape[1]-1})
        for i,path in enumerate(paths):
            path.extend([len(trial.scan)+j+1,poses[i,j].round(7).tolist()] for j in indices)
    if free_grasp.matches(lesson):
        results=score_batch(m,rig,lesson,None,poses[:,free_grasp.SAMPLE-1::free_grasp.SAMPLE,:])
    else:
        goals=poses[:,lessons.PHASE-1:lessons.PHASE*len(lesson.get('poses', ())):lessons.PHASE,:][:,:,rig.q] if lesson else None
        results=score_batch(m,rig,lesson,goals,poses[:,-HOLD::5,:])
    return attach_paths(results,paths)

def gpu_batch(scene,second,params,lesson=None,live=None,record=False,layout=None,adjustments=None):
    if ball_grasp.matches(lesson):return cpu_batch(scene,second,params,lesson,live,record,layout,adjustments)
    import warp as wp
    import mujoco_warp as mw
    if not wp.is_cuda_available():raise RuntimeError('Aucun GPU NVIDIA CUDA disponible')
    trial,paths=start_batch(scene,second,params,lesson,live,record,layout,adjustments)
    if not trial.detected:return attach_paths([dict(ok=False,score=-1.,measured=False) for _ in params],paths)
    m,rig,d,ctrl=trial.model,trial.rig,trial.world,trial.commands
    live=motion_frames(trial,live,lesson)
    with wp.ScopedDevice('cuda:0'):
        gm=gpu_model(m)
        gd=mw.put_data(m,d,nworld=len(params),nconmax=192,njmax=768)
        cmds=wp.array(ctrl.transpose(1,0,2).copy(),dtype=wp.float32)
        # Capture one warmed physics step, replay for each set of motor targets.
        mw.step(gm,gd)
        gd=mw.put_data(m,d,nworld=len(params),nconmax=192,njmax=768)
        with wp.ScopedCapture() as capture:mw.step(gm,gd)
        samples=[];goals=[];start=time.monotonic()
        for i in range(ctrl.shape[1]):
            wp.copy(gd.ctrl,cmds[i])
            wp.capture_launch(capture.graph)
            steps=ctrl.shape[1]
            phase=lesson and i<lessons.PHASE*len(lesson.get('poses', ())) and (i+1)%lessons.PHASE==0
            tail=(i+1)%free_grasp.SAMPLE==0 if free_grasp.matches(lesson) else i>=steps-HOLD and (i-steps+HOLD)%5==0
            frame=(live or record) and (i%16==0 or i==steps-1)
            if phase or tail or frame:
                positions=gd.qpos.numpy()
                if phase:goals.append(positions[:,rig.q])
                if tail:samples.append(positions)
                if frame and record:
                    for path,q in zip(paths,positions):path.append([len(trial.scan)+i+1,q.round(7).tolist()])
                if frame and live:
                    if not live(i+1,steps,positions):raise InterruptedError('Essai arrêté')
                    time.sleep(max(0,start+(i+1)*m.opt.timestep-time.monotonic()))
        return attach_paths(score_batch(m,rig,lesson,np.stack(goals,axis=1) if goals else None,np.stack(samples,axis=1)),paths)

@lru_cache(maxsize=4)
def gpu_model(model):
    import mujoco_warp as mw
    return mw.put_model(model)
