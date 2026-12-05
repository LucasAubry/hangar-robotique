"""Visually guided grasp of the orange tabletop ball."""
import numpy as np
from entrainement import coaching
import mujoco as mj
from mujoco import rollout
from entrainement import wrist_vision as vision

GOAL='hold_ball'
ID='instruction:tenir-balle:v1'
NAME='Attraper la balle'
HEIGHT_GOAL='maximize_held_ball_height'
HEIGHT_ID='instruction:hauteur-balle:v1'
OBJECTIVES={GOAL:(ID,NAME),HEIGHT_GOAL:(HEIGHT_ID,'Lever la balle le plus haut possible')}
LIFT_RANGE=(.065,.225)
RADIUS=.019
BOUNDS=np.array([[-.028,.012],[.012,.042],[-.16,.52]])
DURATIONS=(95,125,110,155,250)


def path(m,rig,d,target,params,hold_steps=DURATIONS[-1]):
    offset,height,grip=params[:3]
    axis=rig.xy(target)-[.0388353,0]
    reach=np.linalg.norm(axis)+.0388353+offset
    q=d.ctrl[rig.a].copy()
    q[0]=-np.arctan2(axis[1],axis[0])
    def at(z,g):
        t=rig.solve(q,reach,z+target[2]-RADIUS,np.pi/2)
        t[5]=g
        return t
    approach=at(.088,1.3)
    descend=at(height,1.3)
    close=descend.copy();close[5]=grip
    lift=at(params[3] if len(params)==4 else .092,grip)
    previous=d.ctrl[rig.a].copy()
    commands=[]
    for end,n in zip((approach,descend,close,lift,lift),(*DURATIONS[:-1],hold_steps)):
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


def outcome(m,rig,samples,hold_steps=DURATIONS[-1],stride=10):
    ball=m.geom('ball_surface').id
    pads={m.geom(rig.prefix+n).id for n in ('gripper_pad','moving_jaw_so101_v1_pad')}
    probe=rig.probe
    held=[]
    for q in samples[-hold_steps::stride]:
        probe.qpos[:]=q
        mj.mj_fwdPosition(m,probe)
        contacts={b if a==ball else a for a,b in probe.contact.geom if ball in (a,b)}
        held.append(pads<=contacts and probe.geom_xpos[ball,2]>.049)
    joint=m.body('ball').jntadr[0]
    heights=samples[:,m.jnt_qposadr[joint]+2]
    score=float(np.mean(held))+float(np.clip(np.max(heights)-RADIUS,0,.09))
    return bool(all(held)),score


def visible_ball(rgb,m,d,rig):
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
        points.append(center)
    return points[0] if len(points)==1 else None


def height_candidate(rng,best):
    grip=candidate(rng,(best[0],best[1][:3]) if best else None)
    if best and rng.random()<.7:
        lift=float(np.clip(best[1][3]+rng.gauss(0,.022),*LIFT_RANGE))
    else:
        lift=rng.uniform(*LIFT_RANGE)
    return [*grip,lift]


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
    if len(previous)==4:proposals=np.column_stack((proposals,np.full(len(proposals),previous[3])))
    # This private prediction contains the robot, its known work surface and
    # the ball located by wrist RGB. Unobserved obstacles cannot score a grasp.
    variant=copy.copy(m)
    root=variant.body_rootid[variant.body(rig.prefix+'base').id]
    include=variant.body_rootid[variant.geom_bodyid]==root
    include[[variant.geom('table').id,variant.geom('ball_surface').id]]=True
    variant.geom_contype[~include]=0
    variant.geom_conaffinity[~include]=0
    state=mj.MjData(variant)
    dofs=variant.jnt_dofadr[variant.actuator_trnid[rig.a,0]]
    state.qpos[rig.q]=d.qpos[rig.q]
    state.qvel[dofs]=d.qvel[dofs]
    state.ctrl[rig.a]=d.ctrl[rig.a]
    address=variant.jnt_qposadr[variant.body('ball').jntadr[0]]
    state.qpos[address:address+3]=target
    mj.mj_forward(variant,state)
    trial_rig=type(rig)(variant,bool(rig.prefix))
    trial_rig.coaching=rig.coaching
    commands=[path(variant,trial_rig,state,target,p) for p in proposals]
    grades=[]
    for friction in (.55,1.1):
        for name in ('ball_surface',rig.prefix+'gripper_pad',rig.prefix+'moving_jaw_so101_v1_pad'):
            variant.geom(name).friction[0]=friction
        simulated=trajectories(variant,state,commands)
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


def episode(model,rig,initial,params,notify=None,replay=False,record=None,hold_seconds=0,retry=True):
    """One visible run, including one autonomous retry from the actual fallen position."""
    import time
    d=mj.MjData(model);mj.mj_copyData(d,model,initial)
    used=list(params)
    commands=[]
    step=0
    history=[]
    best_score=-1.
    held_height=0.
    started=time.monotonic()
    hold_steps=round(hold_seconds/model.opt.timestep) if hold_seconds else DURATIONS[-1]
    learned_view=getattr(rig,'predictive_model',None) is not None
    beliefs={}
    search_limit=vision.MAX_SCAN
    limit=2*(search_limit+sum(DURATIONS[:-1])+hold_steps)+160
    clock=getattr(rig,"clock",None)
    def frame(stage):
        if clock:clock.set_stage(stage)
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
        if clock:clock.advance(model,d)
        else:mj.mj_step(model,d)
        step+=1
        if replay:commands.append(d.ctrl.copy())
    def observe(renderer):
        mj.mj_forward(model,d);renderer.update_scene(d,camera=rig.camera)
        rgb=renderer.render()
        if 'balle' in beliefs:
            from entrainement import visual_dynamics
            pixels=visual_dynamics.observe(rgb,'balle')
            beliefs['balle'].update(pixels,d.qpos[rig.q],round(d.time/model.opt.timestep))
        return visible_ball(rgb,model,d,rig)
    def scan_frame(_,q,stage):
        frame('ball_search' if stage=='search' else stage)
        return True
    stage='ball_missing'
    physical=False
    with mj.Renderer(model,height=vision.HEIGHT,width=vision.WIDTH) as renderer:
        for attempt in range(clock.limit if clock else 2):
            if attempt and clock:clock.retries+=1
            target,_=vision.scan(model,rig,d,scan_frame,pace=False,kind='balle',
                                 advance=lambda:advance(d.ctrl),beliefs=beliefs)
            if target is None:
                stage='ball_missing';frame(stage)
                if clock:continue
                break
            if mj.mj_name2id(model,mj.mjtObj.mjOBJ_GEOM,'ball_surface')<0:
                stage='ball_unconfirmed';frame(stage);break
            if attempt:
                frame('ball_compare')
                used=compare(model,rig,d,target,used)
                started=time.monotonic()-step*model.opt.timestep
            phase_ends=np.cumsum(DURATIONS[:-1])
            boundaries=set(phase_ends) if clock else set()
            trace=[];watch=Watch()
            for i,ctrl in enumerate(path(model,rig,d,target,used,hold_steps)):
                advance(ctrl)
                if i+1 in boundaries:clock.finish_motion(rig,d,lambda:advance(ctrl))
                trace.append(d.qpos.copy())
                if (i+1)%10==0 and i>=sum(DURATIONS[:3]):
                    point=observe(renderer)
                    watch.observe(point,d.site_xpos[rig.site],i>=sum(DURATIONS[:-1]))
                if i%16==0:
                    phase=sum(i>=end for end in phase_ends)
                    frame('ball_slip' if watch.slipped else ('ball_approach','ball_align','close_jaw','ball_raise','ball_holding')[phase])
            positions=np.asarray(trace)
            physical,score=outcome(model,rig,positions,hold_steps,1 if hold_seconds else 10)
            if len(params)==4 and physical:
                address=model.jnt_qposadr[model.body('ball').jntadr[0]]
                held_height=float(np.min(positions[-hold_steps:,address+2]))
            stage=watch.verdict()
            if stage=='ball_hold' and not physical:stage='ball_unconfirmed'
            best_score=score
            history.append(stage)
            frame(stage)
            if clock:
                if stage=='ball_hold':break
            elif stage not in ('ball_slip','ball_missed') or attempt or not retry:break
            # Open and withdraw before seeking the ball again. Preserve its motion.
            begin=d.ctrl[rig.a].copy()
            home=begin.copy();home[5]=1.3
            for i in range(160):
                ctrl=d.ctrl.copy();ctrl[rig.a]=begin+(home-begin)*min(1,(i+1)/140)
                advance(ctrl)
                if i%16==0:frame('ball_retry')
    result={'ok':stage=='ball_hold','score':float(best_score),'used':used,'events':history,'verdict':stage,'physical':bool(physical)}
    if learned_view:
        from entrainement.free_grasp import add_visual_fix
        add_visual_fix(result,rig.last_visual_fix)
    if len(params)==4:
        result.update(held_height=held_height,score=held_height if result['ok'] else 0.,
                      progress=max(0.,best_score),measured=bool(history) or stage!='ball_missing')
    return result,commands


def matches(lesson):
    return lesson is not None and lesson.get('goal') in OBJECTIVES


def valid_params(values,goal=GOAL):
    p=np.asarray(values,dtype=float)
    bounds=np.vstack((BOUNDS,LIFT_RANGE)) if goal==HEIGHT_GOAL else BOUNDS
    return p.shape==(len(bounds),) and bool(np.all((p>=bounds[:,0])&(p<=bounds[:,1])))


LABELS={'ball_timeout':'Durée maximale atteinte','ball_holding':'Maintien de la balle','ball_search':'Recherche de la balle','ball_missing':'Balle non retrouvée',
        'ball_slip':'Glissement observé','ball_compare':'Comparaison des prises dans MuJoCo',
        'ball_retry':'Nouvelle prise ajustée','ball_hold':'Balle tenue une seconde',
        'ball_uncertain':'Vue masquée · tenue à vérifier','ball_missed':'Balle non soulevée',
        'ball_confirmed':'Tenue confirmée à l’écran','ball_unconfirmed':'Tenue non confirmée'}
