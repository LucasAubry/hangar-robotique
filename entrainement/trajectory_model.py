"""Learn short-horizon image motion from consecutive wrist-camera centroids."""
import mujoco as mj
import numpy as np

INTERVAL=8
SAMPLES=22
BODIES=(('blue_cube','bleu'),('ball','balle'),('practice_red','rouge'),('practice_cylinder','cylindre'))


def weights(memory):
    state=(memory or {}).get('trajectory',{})
    value=np.asarray(state.get('weights',[]),dtype=float)
    return value if value.shape==(2,) and np.isfinite(value).all() else None


def fit(memory,examples):
    if not examples:return memory
    state=memory.get('trajectory',{})
    gram=np.array(state.get('gram',np.zeros((2,2))),dtype=float)
    cross=np.array(state.get('cross',[0.,0.]),dtype=float)
    for x,y in examples:
        gram+=x.T@x
        cross+=x.T@y
    gains=np.linalg.solve(gram+.6*np.eye(2),cross)
    return dict(memory,trajectory=dict(gram=gram.tolist(),cross=cross.tolist(),weights=gains.tolist(),
                                      samples=state.get('samples',0)+len(examples)))


def sequence(model,rig,data,renderer,observe,seed,number,gains,notify=None,offset=0,cancelled=None,room=None):
    """The fixture moves the object. Only measured RGB silhouettes enter the predictor."""
    from entrainement.physics import reset
    rng=np.random.default_rng(seed)
    if room is None:
        reset(model,data,'solo')
        bodies=[(model.body(name).jntadr[0],kind) for name,kind in BODIES
                if mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,name)>=0]
    else:
        state,bodies=room
        for key,value in state.items():getattr(data,key)[:]=value
    joint,kind=bodies[number%len(bodies)]
    addr=model.jnt_qposadr[joint]
    if room is None:
        for other,_ in bodies:
            if other!=joint:data.qpos[model.jnt_qposadr[other]+1]=.9
        base=np.array([rng.uniform(.19,.235),rng.uniform(-.022,.022)])
    else:base=data.qpos[addr:addr+2].copy()
    angle=rng.uniform(-np.pi,np.pi)
    axes=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    amp=rng.uniform(.010,.026,2)
    phase=rng.uniform(-np.pi,np.pi,2)
    freq=rng.uniform(.075,.20,2)
    profile=(number+number//len(bodies))%5
    height=data.qpos[addr+2]
    history=[];rows=[];errors=[];baseline=[]
    total=SAMPLES*INTERVAL
    for step in range(1,total+1):
        if cancelled and cancelled():raise InterruptedError('Prévision arrêtée')
        t=step/INTERVAL
        motion=np.sin(freq*t+phase)
        if profile==1:motion[1]=0.
        if profile==2:motion=np.sin(freq*min(t,SAMPLES*.65)+phase)
        if profile in (3,4):
            data.qpos[addr+2]=height+.016*(1.-np.cos(.19*t))
            if profile==3:motion[:]=0.
        data.qpos[addr:addr+2]=base+axes@(amp*motion)
        mj.mj_forward(model,data)
        if step%INTERVAL:continue
        renderer.update_scene(data,camera=rig.camera)
        obs=observe(renderer.render(),kind)
        stage={}
        if obs is None:
            history.clear()
        else:
            if len(history)>=3:
                x=np.column_stack((history[-1]-history[-2],history[-2]-history[-3]))
                y=obs[:2]-history[-1]
                rows.append((x,y))
                if gains is not None:
                    errors.append(np.linalg.norm(y-x@gains));baseline.append(np.linalg.norm(y))
            history.append(obs[:2].copy())
            if gains is not None and len(history)>=3:
                future=history[-1]+gains[0]*(history[-1]-history[-2])+gains[1]*(history[-2]-history[-3])
                stage=dict(predicted_center_px=future.tolist(),kind=kind)
        if notify and not notify(offset+step,offset+total,data.qpos[None,:].copy(),stage):
            raise InterruptedError('Prévision arrêtée')
    return rows,errors,baseline

class RoomForecast:
    """Apply the shared motion exercise to a private copy of the user's scene."""
    def __init__(self,model,rig,state):
        from entrainement import motion_plan
        from entrainement import wrist_vision
        from entrainement import visual_dynamics
        self.blank=visual_dynamics.blank
        self.rig=rig
        bodies=[]
        for name,attributes in motion_plan.objects(model).items():
            kind=wrist_vision.catalog_kind(attributes)
            if kind:bodies.append((model.body(name).jntadr[0],kind))
        if not bodies:raise ValueError('Ajoute un objet visible dans cette scène.')
        self.room=(state,bodies)
        self.observe=visual_dynamics.observe

    def ready(self,memory):
        return weights(memory) is not None

    def explore(self,m,rig,d,memory,notify=None,renderer=None):
        n=memory.get('room_trials',0)
        rows,_,_=sequence(m,rig,d,renderer,self.observe,[6321,n],n,weights(memory),notify,room=self.room)
        updated=fit(memory,rows)
        updated=dict(updated,room_trials=n+1,trials=memory['trials']+1)
        return updated,dict(measurements=dict(samples=len(rows)))

    def evaluate(self,memory,m,renderer=None,cancelled=None):
        errors=[];baseline=[]
        d=mj.MjData(m)
        for i in range(2*len(self.room[1])):
            _,e,b=sequence(m,self.rig,d,renderer,self.observe,[83191,i],i,weights(memory),cancelled=cancelled,room=self.room)
            errors.extend(e);baseline.extend(b)
        return dict(samples=len(errors),motion_error=np.mean(errors) if errors else None,
                    motion_baseline=np.mean(baseline) if baseline else None)
