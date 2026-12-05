"""Common MuJoCo scenes and grasp experiment, also used by remote agents."""
from pathlib import Path
from functools import lru_cache
import os
import time
from entrainement import coaching
from entrainement import scene_objects
from entrainement import motion_plan
from entrainement import lessons
from entrainement import spatial_goal
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import wrist_vision
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from mujoco import rollout

ASSETS=Path(__file__).resolve().parents[1]/'assets'
SCENES={'solo':'Un SO-101','duo':'Deux SO-101','mixed':'SO-101 et pousseur','objects':'Cube et balle'}
JOINTS=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
HOME=np.array([0.,-.85,.95,.95,0.,1.15])
TIMES=(90,110,110,130,260)
HOLD=250
VERSION=41

def training_camera_buffers(model):
    # The world camera has the largest training image. Spectator views resize
    # their own MjrContext when the viewport is larger.
    from entrainement import world_model
    model.vis.global_.offwidth = max(wrist_vision.WIDTH, world_model.WIDTH)
    model.vis.global_.offheight = max(wrist_vision.HEIGHT, world_model.HEIGHT)
    model.vis.quality.offsamples = 0
    return model


@lru_cache(maxsize=4)
def load(scene):
    if scene not in SCENES: raise ValueError('Scène inconnue')
    return training_camera_buffers(mj.MjModel.from_xml_path(str(ASSETS/(scene+'.xml'))))

def scene_model(scene,layout=None):
    if scene not in SCENES:raise ValueError('Scène inconnue')
    edits=scene_objects.freeze(layout)
    scale=(layout or {}).get("scale",1.)
    if not any(edits) and scale==1.:return load(scene)
    return training_camera_buffers(scene_objects.compile_scene(str(ASSETS/(scene+'.xml')),*edits,scale))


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
        self.base_rotation=np.empty((3,3))
        mj.mju_quat2Mat(self.base_rotation.ravel(),m.body(self.prefix+'base').quat)
        self.probe=mj.MjData(m)

    def xy(self,world):
        return self.base_rotation[:2,:2].T@(world[:2]-self.base[:2])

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
        if mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'b_base' if second else 'base')<0:continue
        rig=Rig(m,second); d.qpos[rig.q]=HOME; d.ctrl[rig.a]=HOME
    mj.mj_forward(m,d)

def controls(m,rig,d,params,cube=None):
    if cube is None:
        sensor=mj.MjData(m)
        mj.mj_copyData(sensor,m,d)
        cube,_=wrist_vision.scan(m,rig,sensor,pace=False)
        if cube is None:raise ValueError('Centre du cube non confirmé par la caméra à la pince.')
    offset,depth=params
    axis=rig.xy(cube)-[.0388353,0]
    reach=np.linalg.norm(axis)+.0388353+offset
    q=d.ctrl[rig.a].copy();q[0]=-np.arctan2(axis[1],axis[0])
    def goal(z,g):
        t=rig.solve(q,reach,z+cube[2]-.014,np.pi/2);t[5]=g;return t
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
    data.qpos[q:q+7]=model.qpos0[q:q+7]
    data.qpos[q:q+2]=xy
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


def plan_trial(scene,second,params,lesson=None,live=None,record=None,layout=None,adjustments=None,initial_state=None,clock=None):
    m=scene_model(scene,layout);rig=Rig(m,second)
    rig.clock=clock
    rig.coaching=coaching.validate(adjustments)
    rig.predictive_model=(lesson or {}).get('predictive_model')
    if rig.predictive_model and lesson.get('collect_predictive'):rig.predictive_transitions=clock.transitions if clock else []
    d=mj.MjData(m);reset(m,d,scene)
    # A passive partner is parked away from the test cube.
    if scene=='duo' and mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'base' if second else 'b_base')>=0:
        idle=Rig(m,not second);d.ctrl[idle.a[0]]=1.15;d.qpos[idle.q[0]]=1.15
    if initial_state is not None:
        for field in ('qpos','qvel','ctrl'):
            values=np.asarray(initial_state[field],dtype=float)
            dest=getattr(d,field)
            if dest.shape!=values.shape or not np.isfinite(values).all():raise ValueError('État de scène incompatible.')
            dest[:]=values
    if initial_state is None and (free_grasp.matches(lesson) or ball_grasp.matches(lesson)):
        if 'placement' in lesson:place_cube(m,d,lesson['placement'])
        if ball_grasp.matches(lesson) and 'ball_xy' in lesson and mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'ball')>=0:
            joint=m.body('ball').jntadr[0]
            address=m.jnt_qposadr[joint]
            d.qpos[address:address+2]=lesson['ball_xy']
    mj.mj_forward(m,d)
    # Publish the actual variant, before a camera search or a motor command can move it.
    if clock is None or (not clock.retries and clock.step==0):
        first_live=clock.live if clock else live
        if first_live and not first_live(0,clock.limit if clock else 1,np.tile(d.qpos,(len(params),1)),''):
            raise InterruptedError('Essai arrêté')
        if clock:
            clock.started=time.monotonic()
            if clock.path is not None:clock.path.append([0,d.qpos.round(7).tolist()])
        elif record is not None:record.append((0,d.qpos.copy()))
    if motion_plan.matches(lesson):return Trial(m,rig,d,d,np.empty((0,m.nu)),np.empty((len(params),0,m.nu)),True)
    if ball_grasp.matches(lesson):
        if lesson.get('avoid_red') and 'rouge' in wrist_vision.survey(m,rig,d)[0]:
            raise ValueError('Cube rouge repéré. Évitement non validé.')
        return Trial(m,rig,d,d,np.empty((0,m.nu)),np.empty((len(params),0,m.nu)),True)
    visual_example=lesson is None
    if free_grasp.matches(lesson) or visual_example:
        if lesson and lesson.get('avoid_red'):
            seen,_=wrist_vision.survey(m,rig,d)
            if 'rouge' in seen:raise ValueError('Cube rouge repéré par la caméra. Son évitement reste à configurer.')
        initial=mj.MjData(m)
        mj.mj_copyData(initial,m,d)
        grasp_steps=sum(TIMES) if visual_example else free_grasp.BLOCKS*free_grasp.BLOCK_STEPS+round(lesson.get('hold_seconds',1)/m.opt.timestep)
        def search_frame(step,q,stage):
            if clock:
                clock.set_stage('look_blue' if stage=='search' else stage)
                return True
            if record is not None:
                record.append((step,q.copy()))
                return True
            return live(step,wrist_vision.MAX_SCAN+grasp_steps,np.tile(q,(len(params),1)),'look_blue' if stage=='search' else stage)
        calibration=(lesson or {}).get('vision_model')
        target,scan=wrist_vision.scan(m,rig,d,search_frame if clock or live or record is not None else None,pace=live is not None,calibration=calibration,advance=(lambda:clock.advance(m,d)) if clock else None)
        commands=np.empty((len(params),0,m.nu))
        if target is not None:
            paths=([controls(m,rig,d,p,target) for p in params] if visual_example else
                   [free_grasp.command_path(m,rig,d,p,target,lesson["goal"],lesson.get("explore_grip",False),round(lesson.get("hold_seconds",1)/m.opt.timestep)) for p in params])
            commands=np.stack([coaching.commands(path,rig,d.ctrl) for path in paths])
            if lesson and lesson['goal'] in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL):
                # Simulation-only diagnostics, after the motor targets have been chosen.
                rig.camera_error_mm=float(np.linalg.norm(target[:2]-d.body('blue_cube').xpos[:2])*1000.)
                rig.calibrated=calibration is not None
                block_end=np.arange(1,free_grasp.BLOCKS+1)*free_grasp.BLOCK_STEPS-1
                jaw=commands[:,block_end,rig.a[5]]
                changes=np.diff(jaw,axis=1,prepend=np.full((len(params),1),d.ctrl[rig.a[5]]))
                rig.close_blocks=[int(np.argmin(delta)) if np.min(delta)<-.1 else None for delta in changes]
                rig.sample_stride=1 if lesson.get('hold_seconds') else free_grasp.SAMPLE
        return Trial(m,rig,initial,d,scan,commands,target is not None)
    commands=[lessons.command_path(m,rig,d,lesson,p) for p in params]
    return Trial(m,rig,d,d,np.empty((0,m.nu)),np.stack([coaching.commands(path,rig,d.ctrl) for path in commands]),True)


def prepare(scene,second,params,lesson=None,layout=None,adjustments=None):
    trial=plan_trial(scene,second,params,lesson,layout=layout,adjustments=adjustments)
    if ball_grasp.matches(lesson):
        _,commands=ball_grasp.episode(trial.model,trial.rig,trial.initial,params[0],replay=True,hold_seconds=lesson.get("hold_seconds",0))
        return trial.model,trial.rig,trial.initial,np.asarray(commands)[None,:,:]
    prefix=np.broadcast_to(trial.scan,(len(params),*trial.scan.shape))
    return trial.model,trial.rig,trial.initial,np.concatenate([prefix,trial.commands],axis=1)


EXAMPLE_ENDS=tuple(np.cumsum(TIMES[:-1]))


def motion_stage(rig,lesson,step):
    phases=('approach','align','close_jaw','lift_cube','hold_cube')
    if lesson is None:
        return phases[sum(step>end for end in EXAMPLE_ENDS)]
    if free_grasp.matches(lesson):
        block=(step-1)//free_grasp.BLOCK_STEPS
        if block>=free_grasp.BLOCKS:return 'hold_pose'
        ordered=rig.coaching.get('procedure')=='visual_grasp' or (lesson['goal']==free_grasp.HEIGHT_GOAL and not lesson.get('explore_grip'))
        return phases[block] if ordered else 'grasp'
    return 'follow_pose' if step<=lessons.PHASE*len(lesson.get('poses',())) else 'hold_pose'


def motion_frames(trial,live,lesson):
    if live is None or ball_grasp.matches(lesson) or motion_plan.matches(lesson):return live
    offset=len(trial.scan)
    def notify(step,total,q):
        return live(offset+step,offset+total,q,motion_stage(trial.rig,lesson,step))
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
    if spatial_goal.matches(lesson) or lesson and lesson['goal']==free_grasp.DISPLACE_GOAL:
        if spatial_goal.matches(lesson):results=spatial_goal.evaluate(lesson,m,rig,hold)
        else:
            origin=lesson.get('placement',m.body('blue_cube').pos[:2])
            results=free_grasp.evaluate_displacement(m,rig,hold,origin)
        return [free_grasp.add_visual_fix(result,rig.last_visual_fix) for result in results]
    if free_grasp.matches(lesson):
        samples=round(lesson['hold_seconds']/m.opt.timestep) if lesson.get('hold_seconds') else free_grasp.HOLD//free_grasp.SAMPLE
        return free_grasp.evaluate(m,rig,hold,lesson["goal"]==free_grasp.HEIGHT_GOAL,lesson.get("explore_grip",False),samples)
    grasp=evaluate(m,rig,hold) if not lesson or lesson['goal']=='lift' else None
    if lesson:return lessons.score_poses(lesson,goals,grasp)
    return grasp

def live_cpu(m,rig,d,ctrl,lesson,notify):
    worlds=[mj.MjData(m) for _ in ctrl]
    for world in worlds:
        mj.mj_copyData(world,m,d)
    hold=[];goals=[];steps=ctrl.shape[1];start=time.monotonic()
    clock=getattr(rig,'clock',None)
    boundaries=set()
    if clock:
        if free_grasp.matches(lesson):boundaries=set(range(free_grasp.BLOCK_STEPS,free_grasp.BLOCK_STEPS*(free_grasp.BLOCKS+1),free_grasp.BLOCK_STEPS))
        elif lesson:boundaries=set(range(lessons.PHASE,lessons.PHASE*(len(lesson['poses'])+1),lessons.PHASE))
        else:boundaries=set(np.cumsum(TIMES[:-1]))
    for i in range(steps):
        for world,commands in zip(worlds,ctrl):
            world.ctrl[:]=commands[i]
            if clock:
                clock.stage=motion_stage(rig,lesson,i+1)
                clock.advance(m,world)
                if i+1 in boundaries:clock.finish_motion(rig,world,lambda:clock.advance(m,world))
            else:mj.mj_step(m,world)
        phase=lesson and i<lessons.PHASE*len(lesson.get('poses', ())) and (i+1)%lessons.PHASE==0
        tail=(lesson.get('hold_seconds') or (i+1)%free_grasp.SAMPLE==0) if free_grasp.matches(lesson) else i>=steps-HOLD and (i-steps+HOLD)%5==0
        frame=i%16==0 or i==steps-1
        if phase or tail or frame:
            positions=np.stack([world.qpos for world in worlds])
            if phase:goals.append(positions[:,rig.q])
            if tail:hold.append(positions)
            if frame and notify:
                if not notify(i+1,steps,positions):raise InterruptedError('Essai arrêté')
                time.sleep(max(0,start+(i+1)*m.opt.timestep-time.monotonic()))
    return score_batch(m,rig,lesson,np.stack(goals,axis=1) if goals else None,np.stack(hold,axis=1))

def start_batch(scene,second,params,lesson,live,record,layout,adjustments,initial_state):
    scan=[] if record else None
    trial=plan_trial(scene,second,params,lesson,live,scan,layout,adjustments,initial_state)
    paths=[[ [step,q.round(7).tolist()] for step,q in scan] for _ in params] if record else None
    return trial,paths


def attach_paths(results,paths,rig):
    # One physical search is shared by the worlds in a batch.
    transitions=getattr(rig,'predictive_transitions',None)
    if transitions and results:results[0]['predictive_transitions']=transitions[:24]
    if paths is not None:
        for result,path in zip(results,paths):result['trajectory']=path
    return results

def unconfirmed_results(trial,params,paths):
    fix=trial.rig.last_visual_fix
    results=[free_grasp.add_visual_fix(dict(ok=False,score=-1.,measured=False),fix) for _ in params]
    return attach_paths(results,paths,trial.rig)


def cpu_batch(scene,second,params,lesson=None,live=None,record=False,layout=None,adjustments=None,initial_state=None,trial_seconds=0,cancelled=None,on_decision=None):
    if trial_seconds:
        return timed_trial(scene,second,params,lesson,live,record,layout,adjustments,initial_state,trial_seconds,cancelled,on_decision)
    trial,paths=start_batch(scene,second,params,lesson,live,record,layout,adjustments,initial_state)
    if not trial.detected:return unconfirmed_results(trial,params,paths)
    m,rig,d,ctrl=trial.model,trial.rig,trial.world,trial.commands
    live=motion_frames(trial,live,lesson)
    if motion_plan.matches(lesson):
        assert len(params)==1
        result=motion_plan.run(m,rig,d,lesson,params[0],live,paths[0] if paths else None,on_decision)
        return attach_paths([result],paths,rig)
    if ball_grasp.matches(lesson):
        results=[ball_grasp.episode(m,rig,d,p,live,record=paths[i] if paths is not None else None,hold_seconds=lesson.get('hold_seconds',0),retry=not lesson.get('test_only'))[0] for i,p in enumerate(params)]
        return attach_paths(results,paths,rig)
    if live:return attach_paths(live_cpu(m,rig,d,ctrl,lesson,live),paths,rig)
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
        stride=1 if lesson.get('hold_seconds') else free_grasp.SAMPLE
        results=score_batch(m,rig,lesson,None,poses[:,stride-1::stride,:])
    else:
        goals=poses[:,lessons.PHASE-1:lessons.PHASE*len(lesson.get('poses', ())):lessons.PHASE,:][:,:,rig.q] if lesson else None
        results=score_batch(m,rig,lesson,goals,poses[:,-HOLD::5,:])
    return attach_paths(results,paths,rig)

def gpu_batch(scene,second,params,lesson=None,live=None,record=False,layout=None,adjustments=None,initial_state=None,trial_seconds=0,cancelled=None):
    if trial_seconds:
        return timed_trial(scene,second,params,lesson,live,record,layout,adjustments,initial_state,trial_seconds,cancelled)
    if ball_grasp.matches(lesson) or motion_plan.matches(lesson):return cpu_batch(scene,second,params,lesson,live,record,layout,adjustments,initial_state)
    import warp as wp
    import mujoco_warp as mw
    if not wp.is_cuda_available():raise RuntimeError('Aucun GPU NVIDIA CUDA disponible')
    trial,paths=start_batch(scene,second,params,lesson,live,record,layout,adjustments,initial_state)
    if not trial.detected:return unconfirmed_results(trial,params,paths)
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
            tail=(lesson.get('hold_seconds') or (i+1)%free_grasp.SAMPLE==0) if free_grasp.matches(lesson) else i>=steps-HOLD and (i-steps+HOLD)%5==0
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
        return attach_paths(score_batch(m,rig,lesson,np.stack(goals,axis=1) if goals else None,np.stack(samples,axis=1)),paths,rig)

@lru_cache(maxsize=4)
def gpu_model(model):
    import mujoco_warp as mw
    return mw.put_model(model)


def timed_trial(scene,second,params,lesson,live,record,layout,adjustments,initial_state,seconds,cancelled,on_decision=None):
    """Continue in the same simulated scene until completion or the chosen deadline."""
    import random
    from entrainement.trial_clock import TrialClock, TimeUp
    if type(seconds) is not int or not 1<=seconds<=300 or len(params)!=1:
        raise ValueError('Durée ou nombre de simulations incorrect.')
    clock=TrialClock(seconds,scene_model(scene,layout),live,record,cancelled)
    current=list(params[0])
    clock.rng=random.Random(repr(current))
    state=initial_state
    try:
        while True:
            clock.stage='search' if not clock.retries else 'retry_action'
            trial=plan_trial(scene,second,[current],lesson,layout=layout,adjustments=adjustments,
                             initial_state=state,clock=clock)
            m,rig,d=trial.model,trial.rig,trial.world
            if motion_plan.matches(lesson):
                result=motion_plan.run(m,rig,d,lesson,current,None,None,on_decision)
                break
            if ball_grasp.matches(lesson):
                result,_=ball_grasp.episode(m,rig,d,current,hold_seconds=lesson.get('hold_seconds',0))
                break
            if trial.detected:
                clock.stage='grasp'
                result=live_cpu(m,rig,d,trial.commands,lesson,None)[0]
                if result['ok'] or spatial_goal.matches(lesson):
                    break
                if lesson:
                    current=lessons.candidate(clock.rng,lesson,(result['score'],current),result.get('correction'))
                else:
                    current=[clock.rng.uniform(-.041,.039),clock.rng.uniform(.009,.036)]
            clock.retries+=1
            state={key:getattr(clock.data,key).copy() for key in ('qpos','qvel','ctrl')}
    except TimeUp:
        result=dict(ok=False,score=-1.,measured=False,detail='Durée maximale atteinte',timed_out=True)
        motion_plan.attach_routes(result,getattr(clock,'approach_rows',[]))
        if getattr(clock,'motor_sample',None):
            result.update(motor_sample=clock.motor_sample,score=clock.motor_sample['score'])
        if ball_grasp.matches(lesson):
            result.update(verdict='ball_timeout',used=current,physical=False,events=[],held_height=0.)
        elif lesson and 'poses' in lesson:
            result['correction']=[0.]*(6*len(lesson['poses']))
    clock.frame()
    result.update(duration_s=clock.step*clock.dt,retries=clock.retries)
    if record:result['trajectory']=clock.path or [[1,d.qpos.round(7).tolist()]]
    if clock.transitions:result['predictive_transitions']=clock.transitions[:24]
    return [result]
