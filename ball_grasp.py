"""Visually guided grasp of the orange tabletop ball."""
import numpy as np
import coaching
import mujoco as mj
from mujoco import rollout
import wrist_vision as vision

GOAL='hold_ball'
ID='instruction:tenir-balle:v1'
NAME='Attraper la balle'
RADIUS=.019
BOUNDS=np.array([[-.028,.012],[.012,.042],[-.16,.52]])
DURATIONS=(95,125,110,155,250)


def path(m,rig,d,target,params):
    offset,height,grip=params
    axis=rig.xy(target)-[.0388353,0]
    reach=np.linalg.norm(axis)+.0388353+offset
    q=d.ctrl[rig.a].copy()
    q[0]=-np.arctan2(axis[1],axis[0])
    def at(z,g):
        t=rig.solve(q,reach,z,np.pi/2)
        t[5]=g
        return t
    approach=at(.088,1.3)
    descend=at(height,1.3)
    close=descend.copy();close[5]=grip
    lift=at(.092,grip)
    previous=d.ctrl[rig.a].copy()
    commands=[]
    for end,n in zip((approach,descend,close,lift,lift),DURATIONS):
        weight=np.minimum(1,np.arange(1,n+1)/(.75*n))[:,None]
        block=np.tile(d.ctrl,(n,1))
        block[:,rig.a]=previous+(end-previous)*weight
        commands.append(block);previous=end
    return coaching.commands(np.concatenate(commands),rig,d.ctrl)


def trajectories(m,d,commands):
    flags=mj.mjtState.mjSTATE_FULLPHYSICS
    initial=np.zeros(mj.mj_stateSize(m,flags))
    mj.mj_getState(m,d,initial,flags)
    states,_=rollout.rollout(m,[mj.MjData(m) for _ in range(min(4,len(commands)))],initial[None,:],np.stack(commands))
    return states[:,:,1:1+m.nq]


def outcome(m,rig,samples):
    ball=m.geom('ball_surface').id
    pads={m.geom(rig.prefix+n).id for n in ('gripper_pad','moving_jaw_so101_v1_pad')}
    probe=rig.probe
    held=[]
    for q in samples[-250::10]:
        probe.qpos[:]=q
        mj.mj_fwdPosition(m,probe)
        contacts={b if a==ball else a for a,b in probe.contact.geom if ball in (a,b)}
        held.append(pads<=contacts and probe.geom_xpos[ball,2]>.049)
    joint=m.body('ball').jntadr[0]
    heights=samples[:,m.jnt_qposadr[joint]+2]
    score=float(np.mean(held))+float(np.clip(np.max(heights)-RADIUS,0,.09))
    return bool(all(held)),score


def visible_ball(rgb,m,d,rig,table_only=False):
    """Estimate a sphere center from its colored silhouette and known diameter."""
    red,green,blue=rgb.astype(np.int16).transpose(2,0,1)
    mask=(red>45)&(red>2*green)&(red>3*blue)&(green>1.25*blue+2)
    cam=m.camera(rig.camera)
    focal=vision.HEIGHT/(2*np.tan(np.deg2rad(cam.fovy[0])/2))
    rotation=d.cam_xmat[cam.id].reshape(3,3)
    origin=d.cam_xpos[cam.id]
    points=[]
    for box in vision.component_boxes(mask):
        left,top,right,bottom=(box+[.5,.5,-.5,-.5]).astype(int)
        yy,xx=np.nonzero(mask[top:bottom+1,left:right+1])
        if len(xx)<30:continue
        rays=np.column_stack(((xx+left-(vision.WIDTH-1)/2)/focal,((vision.HEIGHT-1)/2-yy-top)/focal,-np.ones(len(xx))))
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        axis=rays.mean(axis=0);axis/=np.linalg.norm(axis)
        ex=np.cross(axis,[0.,1.,0.]);ex/=np.linalg.norm(ex)
        ey=np.cross(ex,axis)
        uv=np.column_stack((rays@ex,rays@ey))/(rays@axis)[:,None]
        low,high=uv.min(axis=0),uv.max(axis=0)
        span=high-low
        if span.min()<.72*span.max():continue
        area=len(xx)*abs(axis[2])**3/focal**2
        fill=area/np.prod(span+1/focal)
        if not .63<fill<.88:continue
        mid=(low+high)/2
        direction=axis+mid[0]*ex+mid[1]*ey;direction/=np.linalg.norm(direction)
        angular_radius=(span.mean()+1/focal)/2
        center=origin+rotation@direction*(RADIUS*np.sqrt(1+angular_radius**2)/angular_radius)
        if table_only:
            if abs(center[2]-RADIUS)>.008 or (rotation@direction)[2]>=-.03:continue
            ray=rotation@direction
            center=origin+ray*((RADIUS-origin[2])/ray[2])
        points.append(center)
    return points[0] if len(points)==1 else None


def candidate(rng,best):
    if best is not None:
        return np.clip([v+rng.gauss(0,s) for v,s in zip(best[1],(.003,.002,.04))],*BOUNDS.T).tolist()
    return [rng.uniform(-.02,-.005),rng.uniform(.016,.03),rng.uniform(-.10,.32)]


def compare(m,rig,d,target,previous):
    """Compare counterfactual grips under different ball/pad friction values."""
    import copy
    proposals=np.array([[previous[0]+shift,z,g] for shift in (-.004,.003)
                        for z in (RADIUS*.82,RADIUS*1.1,RADIUS*1.4)
                        for g in (-.08,.04,.12,.20)])
    proposals=np.clip(proposals,*BOUNDS.T)
    commands=[path(m,rig,d,target,p) for p in proposals]
    grades=[]
    for friction in (.55,1.1):
        variant=copy.copy(m)
        for name in ('ball_surface',rig.prefix+'gripper_pad',rig.prefix+'moving_jaw_so101_v1_pad'):
            variant.geom(name).friction[0]=friction
        # The counterfactual starts from the observed position on the table.
        state=mj.MjData(variant)
        state.qpos[:]=d.qpos;state.ctrl[:]=d.ctrl;state.qvel[:]=d.qvel
        joint=variant.body('ball').jntadr[0]
        address=variant.jnt_qposadr[joint]
        state.qpos[address:address+3]=target
        state.qvel[variant.jnt_dofadr[joint]:variant.jnt_dofadr[joint]+6]=0
        mj.mj_forward(variant,state)
        simulated=trajectories(variant,state,commands)
        trial_rig=type(rig)(variant,bool(rig.prefix))
        grades.append([outcome(variant,trial_rig,q)[1] for q in simulated])
    grades=np.asarray(grades)
    utility=grades.min(axis=0)+.25*grades.mean(axis=0)
    return proposals[int(np.argmax(utility))].tolist()


class Watch:
    def __init__(self):
        self.raised=False
        self.far=0
        self.slipped=False
        self.tail=[]

    def observe(self,point,tcp,in_tail):
        close=point is not None and np.linalg.norm(point-tcp)<.035
        if close and point[2]>.039:self.raised=True
        if point is None:
            self.far=0
        elif self.raised and not close:
            self.far+=1
            if self.far>=2:self.slipped=True
        else:self.far=0
        if in_tail:self.tail.append(None if point is None else bool(close and point[2]>.049))

    def verdict(self):
        if self.slipped:return 'ball_slip'
        if not self.tail or self.tail[-1] is None or sum(v is not None for v in self.tail)<.7*len(self.tail):
            return 'ball_uncertain'
        return 'ball_hold' if all(v is not False for v in self.tail) else 'ball_missed'


def episode(model,rig,initial,params,notify=None,replay=False,record=None):
    """One visible run, including one autonomous retry from the actual fallen position."""
    import time
    d=mj.MjData(model);mj.mj_copyData(d,model,initial)
    used=list(params)
    commands=[]
    step=0
    history=[]
    best_score=-1.
    started=time.monotonic()
    limit=2*(vision.MAX_SCAN+24+sum(DURATIONS))+160
    def frame(stage):
        if record is not None:
            sample=[max(1,step),d.qpos.round(7).tolist()]
            if record and record[-1][0]==sample[0]:record[-1]=sample
            else:record.append(sample)
        if notify:
            if not notify(max(1,step),limit,d.qpos[None,:].copy(),stage):raise InterruptedError('Essai arrêté')
            time.sleep(max(0,started+step*model.opt.timestep-time.monotonic()))
    def advance(ctrl):
        nonlocal step
        d.ctrl[:]=ctrl
        mj.mj_step(model,d)
        step+=1
        if replay:commands.append(d.ctrl.copy())
    def observe(renderer,table):
        mj.mj_forward(model,d);renderer.update_scene(d,camera=rig.camera)
        return visible_ball(renderer.render(),model,d,rig,table)
    stage='ball_missing'
    physical=False
    with mj.Renderer(model,height=vision.HEIGHT,width=vision.WIDTH) as renderer:
        for attempt in range(2):
            last=None;target=None
            for angle,n in ((d.ctrl[rig.a[0]],24),*vision.sweep(rig)):
                pan=rig.a[0];initial_pan=d.ctrl[pan]
                for i in range(n):
                    ctrl=d.ctrl.copy();ctrl[pan]=initial_pan+(angle-initial_pan)*(i+1)/n
                    advance(ctrl)
                    if i%8==7:
                        point=observe(renderer,True)
                        if point is not None and last is not None and np.linalg.norm(point-last)<.003:
                            target=(point+last)/2;break
                        last=point
                    if i%16==0:frame('ball_search')
                if target is not None:break
            if target is None:
                stage='ball_missing';frame(stage);break
            if attempt:
                frame('ball_compare')
                used=compare(model,rig,d,target,used)
                started=time.monotonic()-step*model.opt.timestep
            trace=[];watch=Watch()
            for i,ctrl in enumerate(path(model,rig,d,target,used)):
                advance(ctrl);trace.append(d.qpos.copy())
                if (i+1)%10==0 and i>=sum(DURATIONS[:3]):
                    point=observe(renderer,False)
                    watch.observe(point,d.site_xpos[rig.site],i>=sum(DURATIONS[:-1]))
                if i%16==0:frame('ball_slip' if watch.slipped else 'ball_retry' if attempt else 'grasp')
            physical,score=outcome(model,rig,np.asarray(trace))
            stage=watch.verdict()
            if stage=='ball_hold' and not physical:stage='ball_unconfirmed'
            best_score=score
            history.append(stage)
            frame(stage)
            if stage not in ('ball_slip','ball_missed') or attempt:break
            # Open and withdraw before seeking the ball again. Preserve its motion.
            begin=d.ctrl[rig.a].copy()
            home=begin.copy();home[5]=1.3
            for i in range(160):
                ctrl=d.ctrl.copy();ctrl[rig.a]=begin+(home-begin)*min(1,(i+1)/140)
                advance(ctrl)
                if i%16==0:frame(stage)
    result={'ok':stage=='ball_hold','score':float(best_score),'used':used,'events':history,'verdict':stage,'physical':bool(physical)}
    return result,commands


def matches(lesson):
    return lesson is not None and lesson.get('goal')==GOAL


def valid_params(values):
    p=np.asarray(values,dtype=float)
    return p.shape==(3,) and bool(np.all((p>=BOUNDS[:,0])&(p<=BOUNDS[:,1])))


LABELS={'ball_search':'Recherche de la balle','ball_missing':'Balle non retrouvée',
        'ball_slip':'Glissement observé','ball_compare':'Comparaison des prises dans MuJoCo',
        'ball_retry':'Nouvelle prise ajustée','ball_hold':'Balle tenue une seconde',
        'ball_uncertain':'Vue masquée · tenue à vérifier','ball_missed':'Balle non soulevée',
        'ball_confirmed':'Tenue confirmée à l’écran','ball_unconfirmed':'Tenue non confirmée'}
