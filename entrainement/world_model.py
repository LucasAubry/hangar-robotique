"""Action-conditioned, short-horizon tabletop dynamics from measured depth and arm encoders."""
import math
import mujoco as mj
import numpy as np

from entrainement.depth_grasp import clusters


HORIZON = .12
HEIGHT, WIDTH = 216, 288
# Fixed nonlinear hidden features. Only the output layer needs to be fitted
# online, with the same coefficients for the two horizontal coordinate axes.
HIDDEN = np.random.default_rng(132).normal(0, .55, (8, 10))
DIM = 3 * (1 + HIDDEN.shape[1])
SCALE = .02


def enabled(lesson):
    steps = (lesson or {}).get('steps', ())
    return len(steps) == 1 and steps[0]['op'] in ('world_forecast','world_push')


def blank():
    return dict(trials=0, samples=0, gram=np.zeros((DIM,DIM)).tolist(),
                cross=np.zeros(DIM).tolist(), weights=np.zeros(DIM).tolist())


def snapshot(memory):
    return {k:memory[k] for k in ('trials','samples','weights')}


def learn(memory, rows):
    pairs=np.asarray(rows, dtype=float)
    if pairs.ndim!=3 or pairs.shape[1:]!=(2,DIM+1) or not 1<=len(rows)<=60 or not np.isfinite(pairs).all():
        raise ValueError('Observations du mouvement invalides.')
    x,y=pairs.reshape(-1,DIM+1)[:,:-1],pairs[:,:,-1].ravel()
    gram=np.asarray(memory['gram'])+x.T@x
    cross=np.asarray(memory['cross'])+x.T@y
    weights=np.linalg.solve(gram+.25*np.eye(DIM),cross)
    return dict(trials=memory['trials']+1,samples=memory['samples']+len(rows),
                gram=gram.tolist(),cross=cross.tolist(),weights=weights.tolist())


def design(obs, velocity, hand, command):
    # velocity is the measured displacement over the preceding horizon.
    offset=obs['center'][:2]-hand[:2]
    reach=np.linalg.norm(offset)
    width,height=obs['width'],obs['height']
    delta=(command-hand)[:2]
    travel=np.linalg.norm(delta)
    along=delta/max(travel,1e-8)
    distance=np.linalg.norm(offset-along*np.clip(offset@along,0,travel))
    lateral=max(0.,distance-width*.5-.008)
    vertical=max(0.,min(command[2],hand[2])-height-.008)
    near=math.exp(-.5*((lateral/.012)**2+(vertical/.012)**2))
    velocity=np.clip(velocity,-.08,.08)
    state=np.clip([1.,width/.04,height/.04,obs['aspect']-1,np.linalg.norm(velocity)/SCALE,
                   reach/.05,near,travel/.04],-4,4)
    h=np.r_[1.,np.tanh(state@HIDDEN)]
    # Coasting, transport by the jaws, and the outward contact normal.
    normal=offset/max(reach,.001)
    impulse=normal*max(0.,delta@normal)
    vectors=(velocity,near*delta,near*impulse)
    return np.concatenate([vector[:,None]*h/SCALE for vector in vectors],axis=1)


def predict(memory,obs,velocity,hand,command):
    x=design(obs,velocity,hand,command)
    change=SCALE*(x@memory['weights'])
    # Outside contact the object can coast or decelerate. Bound corrections
    # to the observed direction to avoid sideways drift from contact examples.
    out_of_contact=(hand[2]>obs['height']+.015 or
                    np.linalg.norm(hand[:2]-obs['center'][:2])>obs['width']+.02)
    if np.linalg.norm(command-hand)<.001 and out_of_contact:
        speed2=velocity@velocity
        change=velocity*np.clip((change@velocity)/max(speed2,1e-10),-.08,.02)
    displacement=velocity+change
    return obs['center'][:2]+np.clip(displacement,-.10,.10),x


class TableCamera:
    """Two calibrated views of the table. Instance IDs are used only for the robot self-mask."""
    def __init__(self,episode):
        self.ep=episode
        self.camera=mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.camera.lookat[:]=episode.rig.base+episode.rig.base_rotation@np.array([.20,0.,0.])
        self.camera.lookat[2]=0.
        self.camera.distance=.56
        self.camera.azimuth=180
        self.camera.elevation=-47
        self.renderer=mj.Renderer(episode.m,height=HEIGHT,width=WIDTH)
        roots=[episode.m.body_rootid[i] for i in range(1,episode.m.nbody)
               if episode.m.body(i).name in ('base','b_base')]
        self.arm=np.flatnonzero(np.isin(episode.m.body_rootid[episode.m.geom_bodyid],roots))
        yaw=math.degrees(math.atan2(episode.rig.base_rotation[1,0],episode.rig.base_rotation[0,0]))
        self.views=(yaw+145,yaw+215)

    def close(self):
        self.renderer.close()

    def surface(self,azimuth):
        self.camera.azimuth=azimuth
        r=self.renderer
        r.update_scene(self.ep.d,camera=self.camera)
        r.enable_depth_rendering()
        depth=r.render()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        labels=r.render()
        r.disable_segmentation_rendering()
        mask=np.isin(labels[:,:,0],self.arm)&(labels[:,:,1]==mj.mjtObj.mjOBJ_GEOM)
        row,col=np.where(~mask & (depth<.8))
        z=depth[row,col]
        left,right=r.scene.camera
        origin=(left.pos+right.pos)*.5
        focal=HEIGHT*left.frustum_near/(left.frustum_top-left.frustum_bottom)
        rays=(left.forward+(col[:,None]+.5-WIDTH/2)*np.cross(left.forward,left.up)/focal
              +(HEIGHT/2-row[:,None]-.5)*left.up/focal)
        points=origin+z[:,None]*rays
        return points[(points[:,2]>.004)&(points[:,2]<.20)]

    def observe(self):
        points=np.concatenate([self.surface(angle) for angle in self.views])
        found=[]
        for cloud in clusters(points):
            if len(cloud)<12:continue
            lo,hi=np.percentile(cloud,[2,98],axis=0)
            span=hi-lo
            # Principal axes keep the shape measurement independent of its yaw.
            eig=np.linalg.eigvalsh(np.cov(cloud[:,:2].T))
            width=max(.006,math.sqrt(max(0,eig[0]))*3.5)
            found.append(dict(center=np.r_[(lo[:2]+hi[:2])/2,hi[2]*.5],
                              width=width,height=hi[2],aspect=min(4.,math.sqrt(eig[1]/max(eig[0],1e-7)))))
        return found


def nearby(seen, previous):
    ranked=sorted((np.linalg.norm(obs['center'][:2]-previous),i) for i,obs in enumerate(seen))
    if not ranked or ranked[0][0]>.09:return None
    if len(ranked)>1 and ranked[1][0]-ranked[0][0]<.012:return None
    return seen[ranked[0][1]]


def initial_pair(before,after,mode):
    if len(before)==1 and len(after)==1:
        target=nearby(after,before[0]['center'][:2])
        if target is not None:return before[0],target
    if mode=='world_forecast':
        moving=[]
        for obj in before:
            target=nearby(after,obj['center'][:2])
            if target is not None and nearby(before,target['center'][:2]) is obj:
                if np.linalg.norm(target['center'][:2]-obj['center'][:2])>.003:
                    moving.append((obj,target))
        if len(moving)==1:return moving[0]
    raise ValueError('Isole un objet sur la table ou présente un seul objet en mouvement.')


def run(ep, mode, direction):
    memory=ep.lesson.get('world_model') or snapshot(blank())
    training=ep.lesson.get('world_training',False)
    frames=max(1,round(HORIZON/ep.m.opt.timestep))
    camera=TableCamera(ep)
    rows,errors,static,coast=[],[],[],[]
    last=None
    velocity=np.zeros(2)
    report=ep.world_report={}
    try:
        before=camera.observe()
        if not before:raise ValueError('Aucun objet visible sur la table.')
        arm=ep.rig
        for _ in range(frames):ep.advance()
        last,current=initial_pair(before,camera.observe(),mode)
        initial=current['center'].copy()
        anchor=initial[:2].copy()
        velocity=current['center'][:2]-last['center'][:2]
        moving=np.linalg.norm(velocity)>.002
        active=mode=='world_push' or (training and not moving)
        if active:
            if mode=='world_push' and not memory['samples']:
                raise ValueError('Entraîne d’abord le modèle du monde sur cette scène.')
            options=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])@arm.base_rotation[:2,:2].T
            radius=current['width']/2+.014
            def sweep(vector):
                start=initial.copy()
                start[:2]-=radius*vector
                start[2]=max(.012,initial[2])
                return start
            if mode=='world_push':
                goal=arm.base_rotation[:2,:2]@np.asarray(direction[:2],dtype=float)
                if np.linalg.norm(goal)<1.e-6:raise ValueError('Direction de poussée absente.')
                goal/=np.linalg.norm(goal)
                def progress(vector):
                    start=sweep(vector)
                    end=start+np.r_[.026*vector,0.]
                    forecast,_=predict(memory,current,velocity,start,end)
                    return (forecast-initial[:2])@goal
                scores=[progress(v) for v in options]
                if max(scores)<.001:raise ValueError('Le modèle ne prévoit pas encore de poussée dans ce sens.')
                vec=options[int(np.argmax(scores))]
            else:
                vec=options[ep.lesson.get('world_exploration',memory['trials'])%len(options)]
            start=sweep(vec)
            ep.stage='world_approach'
            ep.drive(ep.grasp_angles(start+[0,0,.065],.0),100)
            ep.drive(ep.grasp_angles(start,.0),100)
            current=nearby(camera.observe(),anchor)
            last=None
            velocity=np.zeros(2)
        for i in range(14):
            hand=ep.pad_center(ep.d).copy()
            command=hand.copy()
            pushing=active and i in (2,3,4)
            if pushing:command[:2]+=.018*vec
            forecast=x=None
            if current is not None and last is not None:
                forecast,x=predict(memory,current,velocity,hand,command)
            ep.stage='world_push' if pushing else 'world_watch'
            if forecast is not None:
                marker=[*forecast.tolist(),float(current['height'])+.012]
                ep.stage={'phase':ep.stage,'forecast':marker}
            ep.frame()
            if pushing:
                initial_angles=ep.d.ctrl[arm.a].copy()
                target=ep.grasp_angles(command,.0)
                for step in range(frames):
                    ep.d.ctrl[arm.a]=initial_angles+(target-initial_angles)*min(1.,(step+1)/(.72*frames))
                    ep.advance()
            else:
                # Equal simulation-time windows, including with a trial clock.
                for _ in range(frames):ep.advance()
            measured=nearby(camera.observe(),anchor)
            if measured is not None:anchor=measured['center'][:2]
            if measured is not None and current is not None:
                actual=measured['center'][:2]
                delta=actual-current['center'][:2]
                if forecast is not None:
                    rows.append(np.column_stack((x,(delta-velocity)/SCALE)).tolist())
                    error=float(np.linalg.norm(actual-forecast))
                    errors.append(error)
                    static.append(float(np.linalg.norm(delta)))
                    coast.append(float(np.linalg.norm(delta-velocity)))
                    report['last_forecast_xy_mm']=(forecast*1000).round(2).tolist()
                    report['last_observed_xy_mm']=(actual*1000).round(2).tolist()
                velocity=delta
            else:
                velocity=np.zeros(2)
            last=current
            current=measured
        ep.stage='world_watch'
        if not rows:raise ValueError('Objet masqué pendant les fenêtres de prévision.')
        report.update(samples=len(rows),horizon_ms=round(frames*ep.m.opt.timestep*1000),
                      error_mm=float(np.mean(errors)*1000),stationary_mm=float(np.mean(static)*1000),
                      inertia_mm=float(np.mean(coast)*1000),trained_samples=memory['samples'])
        if training:ep.world_rows=rows
        if mode=='world_push':
            if current is None:raise ValueError('La cible a quitté le champ de la caméra.')
            report['advance_mm']=float((current['center'][:2]-initial[:2])@goal*1000)
            if report['advance_mm']<5:raise ValueError('Déplacement dans le sens demandé inférieur à 5 mm.')
    finally:
        camera.close()
