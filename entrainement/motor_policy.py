"""Visually referenced continuous grasp policy; trajectory parameters are learned in simulation."""
from functools import lru_cache
import numpy as np
import mujoco as mj
from entrainement.approach_network import axes

# Bounds of the search space in metres and radians, relative to the wrist observation.
# Entry and lift are free Cartesian displacements, with independent wrist orientations.
LOW=np.array([-.12,-.12,-.06,-.6,-2.5,.20, -.025,-.025,-.018,-.6,-2.5,.28, -.16, -.09,-.10,.015,-.6,-2.5])
HIGH=np.array([.12,.12,.17,2.1,2.5,1.3, .025,.025,.018,2.1,2.5,1.25, .15, .09,.10,.12,2.1,2.5])
N=len(LOW)
HOLD=100

class Controller:
    def __init__(self,m,rig):
        self.m,self.rig=m,rig
        self.probe=mj.MjData(m)
        self.pads=[m.geom(rig.prefix+n).id for n in ('gripper_pad','moving_jaw_so101_v1_pad')]
        self.dofs=np.array([m.jnt_dofadr[m.joint(rig.prefix+n).id] for n in
                            ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex')])
        self.limits=m.actuator_ctrlrange[rig.a].T
        self.jac=np.zeros((3,m.nv))

    def pose(self,seed,point,pitch,roll,jaw):
        m,d,rig=self.m,self.probe,self.rig
        q=np.clip(seed,*self.limits).copy()
        q[4:]=[roll,jaw]
        for _ in range(32):
            d.qpos[rig.q]=q
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            pads=d.geom_xpos[self.pads]
            middle=pads.mean(axis=0)
            err=np.r_[point-middle,.035*(pitch-q[1:4].sum())]
            if np.linalg.norm(err)<.00015:break
            mj.mj_jac(m,d,self.jac,None,pads[0],m.geom_bodyid[self.pads[0]])
            jac=self.jac[:,self.dofs].copy()
            mj.mj_jac(m,d,self.jac,None,pads[1],m.geom_bodyid[self.pads[1]])
            jac=(jac+self.jac[:,self.dofs])*.5
            J=np.vstack([jac,[0,.035,.035,.035]])
            delta=J.T@np.linalg.solve(J@J.T+np.eye(4)*.000025,err)
            update=np.clip(q[:4]+np.clip(delta,-.32,.32),self.limits[0,:4],self.limits[1,:4])
            if np.max(abs(update-q[:4]))<1e-5:break
            q[:4]=update
        return q

    def goals(self,ctrl,point,output):
        p=LOW+(np.clip(output,-1,1)+1)*.5*(HIGH-LOW)
        frame=axes(self.rig.base,point)
        def local(v):
            return point+np.r_[v[:2]@frame,v[2]]
        entry=self.pose(ctrl,local(p[:3]),*p[3:6])
        target=local(p[6:9])
        open_pose=self.pose(entry,target,*p[9:12])
        closed=self.pose(open_pose,target,p[9],p[10],p[12])
        lift=self.pose(closed,local(p[13:16]),p[16],p[17],p[12])
        return (entry,open_pose,closed,lift)

    def controls(self,start,point,output):
        prev=start
        commands=[]
        for goal,duration in zip(self.goals(start,point,output),(95,85,70,100)):
            t=np.linspace(0,1,duration)[:,None]
            commands.append(prev+(goal-prev)*t*t*(3-2*t))
            prev=goal
        return np.vstack([*commands,np.tile(prev,(HOLD,1))])

LABELS=('Entrée radiale','Entrée latérale','Hauteur d’entrée','Inclinaison d’entrée',
        'Rotation d’entrée','Ouverture à l’entrée','Position radiale de prise','Position latérale de prise',
        'Hauteur de prise','Inclinaison de prise','Rotation de prise','Ouverture avant contact','Serrage',
        'Levée radiale','Levée latérale','Hauteur de levée','Inclinaison de levée','Rotation de levée')
POPULATION=64


def enabled(lesson):
    steps=(lesson or {}).get('steps',[])
    return (len(steps)==1 and steps[0]['op']=='pick' and steps[0]['ref']==lesson.get('gripper_only')
            and not any(lesson.get(k) for k in ('angle_sweep','criteria','avoid')))


def blank():
    rng=np.random.default_rng(905)
    return dict(count=0,w=rng.normal(0,.65,(8,24)).tolist(),b=rng.normal(0,.20,24).tolist(),
                v=np.zeros((24,N)).tolist(),c=[0.]*N,contexts=[])


def parameters(model):
    return [np.asarray(model[k],dtype=float) for k in ('w','b','v','c')]


def forward(model,x):
    w,b,v,c=parameters(model)
    hidden=np.tanh(np.asarray(x)@w+b)
    return hidden,np.clip(hidden@v+c,-1,1)


def context_index(model,x):
    distances=[np.mean((np.asarray(x)-ctx['x'])**2) for ctx in model['contexts']]
    if distances and min(distances)<.03:return int(np.argmin(distances))
    return None


@lru_cache(maxsize=32)
def population_noise(seed,generation):
    # Reconstruct a bounded stream deterministically across saved sessions.
    epoch,position=divmod(generation,24)
    rng=np.random.default_rng(seed+epoch*1009)
    for step in range(position+1):
        noise=rng.normal(size=(POPULATION,N))
        if epoch or step:noise[-8:]=rng.normal(size=(8,N))
    return noise


def choose(model,x,training):
    hidden,prediction=forward(model,x)
    signal=dict(layers=(list(x),hidden.tolist(),prediction.tolist()),action=None,exploring=False)
    if not training:return prediction,signal
    index=context_index(model,x)
    ctx=model['contexts'][index] if index is not None else {}
    n=ctx.get('n',0)
    if index is None and any(c.get('ok') for c in model['contexts']):return prediction,signal
    if ctx.get('ok'):
        if ctx.get('last_ok',True) and n%12:return prediction,signal
        noise=np.random.default_rng(413+n).normal(size=N)
        signal['exploring']=True
        return np.clip(prediction+.08*noise,-1,1),signal
    generation,slot=divmod(n,POPULATION)
    noise=population_noise(42+104729*(index or 0),generation)[slot]
    mean=np.asarray(ctx.get('mean',prediction))
    spread=np.asarray(ctx.get('spread',[.65]*N))
    if generation and slot>=POPULATION-8 and 'best' in ctx:
        mean=np.asarray(ctx['best'])
        spread=.10
    signal['exploring']=True
    return np.clip(mean+spread*noise,-1,1),signal


def learn(model,row):
    import copy
    x=np.asarray(row['x'],dtype=float)
    y=np.asarray(row['output'],dtype=float)
    score=float(row['score'])
    if (x.shape!=(8,) or y.shape!=(N,) or not np.isfinite(x).all() or not np.isfinite(y).all()
        or np.max(np.abs(y))>1.00001 or not np.isfinite(score) or type(row['ok']) is not bool):
        raise ValueError('Essai moteur invalide.')
    result=copy.deepcopy(model)
    index=context_index(result,x)
    if index is None:
        ctx=dict(x=x.tolist(),n=0,batch=[],mean=forward(result,x)[1].tolist(),spread=[.65]*N)
        if len(result['contexts'])>=32:result['contexts'].pop(0)
        result['contexts'].append(ctx)
    else:ctx=result['contexts'][index]
    ctx['last_ok']=row['ok']
    ctx['n']+=1
    result['count']+=1
    ctx['batch'].append([score,y.tolist()])
    if (row['ok'],score)>(ctx.get('ok',False),ctx.get('score',-float('inf'))):
        ctx.update(x=x.tolist(),ok=row['ok'],score=score,best=y.tolist())
        # Fit the neural readout to elite motor outputs across visual contexts.
        # The input is a wrist observation; there is no scene identifier.
        w,b,_,_=parameters(result)
        anchors=[c for c in result['contexts'] if 'best' in c]
        h=np.tanh(np.asarray([c['x'] for c in anchors])@w+b)
        design=np.column_stack([h,np.ones(len(h))])
        matrix=np.linalg.lstsq(design,np.asarray([c['best'] for c in anchors]),rcond=1e-6)[0]
        result.update(v=matrix[:-1].tolist(),c=matrix[-1].tolist())
    if ctx['n']%POPULATION==0:
        top=np.asarray([sample for _,sample in sorted(ctx['batch'],key=lambda pair:-pair[0])[:10]])
        ctx['mean']=top.mean(axis=0).tolist()
        ctx['spread']=np.maximum(.075,.35*np.asarray(ctx['spread'])+.65*top.std(axis=0)).tolist()
        ctx['batch']=[]
        if ctx['n']%(24*POPULATION)==0 and not ctx.get('ok'):
            ctx.update(mean=[0.]*N,spread=[.65]*N)
    return result


class Feedback:
    """The simulator only supplies object state and contacts to the outcome evaluator."""
    def __init__(self,episode,ref):
        self.geom=episode.geom(ref)
        self.pads=list(episode.pads)
        self.start_z=float(episode.d.geom_xpos[self.geom,2])
        self.best=self.lift=0.
        self.hold_min=float('inf')
        self.held_ticks=self.count=0
        self.last_touch=0

    def observe(self,d,holding,collision=False):
        self.count+=1
        touch=set()
        for contact in d.contact:
            if contact.dist<=0 and self.geom in contact.geom:
                a,b=contact.geom
                touch.add(b if a==self.geom else a)
        fingers=sum(p in touch for p in self.pads)
        self.last_touch=fingers
        pos=d.geom_xpos[self.geom]
        rise=float(pos[2])-self.start_z
        if self.count%4==1 or fingers or collision:
            distance=np.linalg.norm(d.geom_xpos[self.pads]-pos,axis=1).mean()
            self.best=max(self.best,float(np.exp(-distance/.03))+.19*fingers)
        if fingers==2:self.lift=max(self.lift,min(.08,rise))
        if holding:
            self.hold_min=min(self.hold_min,rise)
            self.held_ticks+=int(fingers==2)

    def result(self,completed):
        ok=bool(completed and self.held_ticks==HOLD and self.hold_min>=.012)
        if ok:score=3+10*self.hold_min
        elif completed:score=self.best+.08+8*self.lift+.10*self.last_touch
        else:score=self.best-1+min(self.count,350)*.0007+8*self.lift
        return float(score),ok


def execute(episode,ref,point):
    from entrainement import approach_network
    from entrainement import depth_grasp
    from entrainement import wrist_vision
    from entrainement.motion_plan import Miss
    from entrainement.trial_clock import TimeUp
    m,d,rig=episode.m,episode.d,episode.rig
    with episode.planning_time():
        with mj.Renderer(m,height=wrist_vision.HEIGHT,width=wrist_vision.WIDTH) as camera:
            cloud=depth_grasp.surface_points(camera,m,d,rig,list(episode.arm))
        x=approach_network.features(rig.base,point,episode.half_height(ref),cloud)
        output,signal=choose(episode.lesson['motor_policy'],x,episode.lesson['motor_training'])
        commands=Controller(m,rig).controls(d.ctrl[rig.a],point,output)
    if episode.on_decision:episode.on_decision(signal,'motor_activity')
    feedback=Feedback(episode,ref)
    score=None
    try:
        for i,command in enumerate(commands):
            d.ctrl[rig.a]=command
            if i==len(commands)-HOLD:episode.stage='hold_object'
            episode.advance()
            feedback.observe(d,i>=len(commands)-HOLD)
        score,ok=feedback.result(True)
    except Miss:
        feedback.observe(d,False,collision=True)
        score,ok=feedback.result(False)
        raise
    except TimeUp:
        score,ok=feedback.result(False)
        raise
    finally:
        if score is not None:
            episode.motor_sample=dict(x=x,output=output.tolist(),score=score,ok=ok)
            clock=getattr(rig,'clock',None)
            if clock is not None:clock.motor_sample=episode.motor_sample
            if np.isfinite(feedback.hold_min):
                episode.depth_measurements['held_rise_cm']=feedback.hold_min*100
    if not ok:raise Miss('Levée et maintien entre les deux doigts non confirmés')
    episode.carried=ref
