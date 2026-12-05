"""Fit wrist-camera residuals from RGB observations of an upright, 28 mm tabletop cube."""
from contextlib import nullcontext

import mujoco as mj
import numpy as np

from entrainement import wrist_vision


VERSION = 1
STEPS = 160
MIN_SAMPLES = 4  # independent calibration trials that produced observations
TOLERANCE_MM = 2.
PARAMS = 6
# (table x, table y, camera pan offset, cube yaw in degrees).
# Selection and final assessment use disjoint targets, excluded from fitting.
CHECKS = (
    (.168,-.063,.16,0), (.188,.049,.10,-19), (.202,-.022,.18,12),
    (.215,.067,.06,37), (.225,-.066,.12,-30), (.235,.017,.19,7),
    (.248,-.041,.03,22), (.259,.065,-.02,-40),
)
SELECTION = (
    (.174,.031,.17,4), (.191,-.052,.09,15), (.199,.007,.13,31),
    (.211,-.074,.12,-8), (.221,.035,.15,-24), (.238,-.018,.10,40),
    (.251,.049,.08,-37), (.255,-.071,.11,20),
)


def blank():
    return dict(version=VERSION,trials=0,observed=0,samples=0,
                gram=np.zeros((PARAMS,PARAMS)).tolist(),
                cross=np.zeros((PARAMS,3)).tolist(),weights=[])


def _coefficients(memory):
    if not isinstance(memory,dict) or memory.get('version')!=VERSION:
        return None
    if type(memory.get('observed')) is not int or memory['observed'] < MIN_SAMPLES:
        return None
    try:
        weights=np.asarray(memory.get('weights'),dtype=float)
        if weights.shape==(PARAMS,3) and np.isfinite(weights).all():
            return weights
    except (ValueError,TypeError):
        pass
    return None


def ready(memory):
    return _coefficients(memory) is not None


def snapshot(memory):
    if not ready(memory):
        return None
    return {k:memory[k] for k in ('version','observed','weights')}


def _hull_center(pixels):
    # The perspective silhouette of a convex cube is its projected convex hull.
    points=sorted(map(tuple,pixels))
    def half(seq):
        chain=[]
        for p in seq:
            while len(chain)>=2:
                a,b=chain[-2:]
                if (b[0]-a[0])*(p[1]-a[1])>(b[1]-a[1])*(p[0]-a[0]):break
                chain.pop()
            chain.append(p)
        return chain[:-1]
    hull=np.array(half(points)+half(reversed(points)))
    nxt=np.roll(hull,-1,axis=0)
    cross=hull[:,0]*nxt[:,1]-nxt[:,0]*hull[:,1]
    return np.sum((hull+nxt)*cross[:,None],axis=0)/(3*cross.sum())


def _feature(m,d,camera,point,centroid,yaw):
    cam=m.camera(camera).id
    rot=d.cam_xmat[cam].reshape(3,3)
    # Work in the camera frame so the calibration transfers when the base moves.
    local=(point-d.cam_xpos[cam])@rot
    depth=-local[2]
    if not .035<depth<.50:
        return None
    corners=wrist_vision.CORNERS@wrist_vision.yaw_rotation(yaw).T+point-[0.,0.,.014]
    view=(corners-d.cam_xpos[cam])@rot
    if np.min(-view[:,2])<.005:return None
    h,w=wrist_vision.HEIGHT,wrist_vision.WIDTH
    focal=h/(2*np.tan(np.deg2rad(m.cam_fovy[cam])/2))
    projected=view[:,:2]*[focal,-focal]/-view[:,2,None]+[(w-1)/2,(h-1)/2]
    error=centroid-_hull_center(projected)
    features=np.array([1.,local[0]/depth,local[1]/depth,(depth-.14)/.10,*error])
    return features,rot


def correct(memory,m,d,camera,point,centroid,yaw):
    weights=_coefficients(memory)
    feature=_feature(m,d,camera,point,centroid,yaw)
    if weights is None or feature is None:
        return None
    x,rot=feature
    delta=rot@(x@weights)
    # A large correction indicates an unsupported viewing geometry.
    if not np.isfinite(delta).all() or np.linalg.norm(delta)>.004:
        return None
    return point+delta


def _errors(target,point,origin):
    delta=target-point
    return np.array([np.linalg.norm(delta[:2]),abs(delta[2]),
                     abs(np.linalg.norm(target-origin)-np.linalg.norm(point-origin)),
                     np.linalg.norm(delta)])*1000.


def _renderer(m,renderer):
    if renderer is not None:
        return nullcontext(renderer)
    return mj.Renderer(m,height=wrist_vision.HEIGHT,width=wrist_vision.WIDTH)


def _cube_free(m,d):
    geom=m.body_geomadr[m.body('blue_cube').id]
    table=m.geom('table').id
    return not any(geom in (a,b) and table not in (a,b) for a,b in d.contact.geom)


def _training_point(rng):
    # A separate sampling area around every check guarantees target separation.
    points=np.array(CHECKS+SELECTION)[:,:2]
    while True:
        xy=rng.uniform([.17,-.082],[.26,.082])
        if np.min(np.linalg.norm(points-xy,axis=1))>.009:
            return xy


def _place_target(m,d,xy,yaw_degrees):
    from entrainement.physics import place_cube
    place_cube(m,d,xy)
    cube_joint=m.body('blue_cube').jntadr[0]
    address=int(m.jnt_qposadr[cube_joint])+3
    half_angle=np.deg2rad(yaw_degrees)*.5
    d.qpos[address:address+4]=[np.cos(half_angle),0.,0.,np.sin(half_angle)]
    mj.mj_forward(m,d)


def explore(m,rig,d,memory,notify=None,renderer=None):
    """One independent distance trial. The open jaws never receive a grasp command."""
    from entrainement.physics import HOME,reset
    if not isinstance(memory,dict) or memory.get('version')!=VERSION:
        raise ValueError('Mémoire de calibration visuelle incompatible.')
    rng=np.random.default_rng(np.random.SeedSequence([7209,memory['trials']]))
    reset(m,d,'solo')
    xy=_training_point(rng)
    _place_target(m,d,xy,rng.uniform(-45.,45.))
    # The fixture knows the landmark only while collecting labelled observations.
    pan=-np.arctan2(xy[1],xy[0]-.0388)
    pitch=rng.uniform(-.12,.07)
    q=HOME.copy()
    q[0]=pan+rng.uniform(-.24,-.12)
    q[1]+=pitch
    q[2]-=pitch
    d.qpos[rig.q]=q
    d.ctrl[rig.a]=q
    mj.mj_forward(m,d)
    goal=q.copy()
    goal[0]=pan+rng.uniform(.16,.32)
    gram=np.array(memory['gram'],dtype=float)
    cross=np.array(memory['cross'],dtype=float)
    samples=0
    errors=[]
    ranges=[]
    with _renderer(m,renderer) as rr:
        for i in range(1,STEPS+1):
            t=i/STEPS
            d.ctrl[rig.a]=q+(goal-q)*t*t*(3.-2.*t)
            mj.mj_step(m,d)
            if i%10:continue
            mj.mj_forward(m,d)
            if notify and not notify(i,STEPS,d.qpos[None,:].copy(),''):
                raise InterruptedError('Calibration arrêtée')
            if i%20 or not _cube_free(m,d):continue
            obs=wrist_vision.blue_observation(rr,m,d,rig.camera)
            if obs is None:continue
            base,centroid,yaw=obs
            feature=_feature(m,d,rig.camera,base,centroid,yaw)
            if feature is None:continue
            x,rot=feature
            truth=d.body('blue_cube').xpos.copy()
            point=correct(memory,m,d,rig.camera,base,centroid,yaw) if ready(memory) else base
            if point is None:continue
            origin=d.cam_xpos[m.camera(rig.camera).id]
            errors.append(_errors(truth,point,origin))
            ranges.append([1000*np.linalg.norm(item-origin) for item in (truth,point)])
            gram+=np.outer(x,x)
            cross+=np.outer(x,(truth-base)@rot)
            samples+=1
    updated=dict(version=VERSION,trials=memory['trials']+1,
                 observed=memory['observed']+int(samples>0),samples=memory['samples']+samples,
                 gram=gram.tolist(),cross=cross.tolist(),weights=memory['weights'])
    # Persist a separately qualified inference snapshot. Seeing the landmark four
    # times alone is insufficient to replace a working geometric estimator.
    if samples and updated['observed']>=MIN_SAMPLES:
        candidate=dict(updated,weights=np.linalg.solve(gram+.05*np.eye(PARAMS),cross).tolist())
        report=evaluate(candidate,m,renderer=renderer,checks=SELECTION)
        metrics=('max_xy_mm','max_z_mm','max_range_mm','max_position_mm')
        qualifies=(report['ready'] and all(report[k]<=report['baseline_'+k] for k in metrics)
                   and report['max_xy_mm']<.98*report['baseline_max_xy_mm'])
        if qualifies:
            updated['weights']=candidate['weights']
    updated['validated']=ready(updated)
    metrics=np.mean(errors,axis=0).tolist() if errors else [None]*4
    means=np.mean(ranges,axis=0).tolist() if ranges else [None,None]
    return updated,dict(ok=bool(samples),measurements=dict(zip(('xy_mm','z_mm','range_mm','position_mm'),metrics),seen=bool(samples),
                      true_range_mm=means[0],estimated_range_mm=means[1]))


def evaluate(memory,m=None,renderer=None,*,checks=CHECKS):
    """Compare the original and calibrated estimates on the exact same held-out RGB frames."""
    from entrainement.physics import HOME,Rig,load,reset
    if m is None:m=load('solo')
    rig=Rig(m)
    d=mj.MjData(m)
    result=dict(passed=0,total=len(checks),missing=0,ready=False,tolerance_mm=TOLERANCE_MM)
    before,after=[],[]
    cam=m.camera(rig.camera).id
    with _renderer(m,renderer) as rr:
        for i,(x,y,offset,yaw_degrees) in enumerate(checks):
            reset(m,d,'solo')
            _place_target(m,d,[x,y],yaw_degrees)
            q=HOME.copy()
            q[0]=-np.arctan2(y,x-.0388)+offset
            tilt=(-.09,.025,-.04,.06)[i%4]
            q[1]+=tilt
            q[2]-=tilt
            d.qpos[rig.q]=q
            d.ctrl[rig.a]=q
            for _ in range(18):mj.mj_step(m,d)
            mj.mj_forward(m,d)
            obs=wrist_vision.blue_observation(rr,m,d,rig.camera)
            if obs is None or not _cube_free(m,d):
                result['missing']+=1
                continue
            base,centroid,yaw=obs
            truth=d.body('blue_cube').xpos.copy()
            before.append(_errors(truth,base,d.cam_xpos[cam]))
            if not ready(memory):
                continue
            point=correct(memory,m,d,rig.camera,base,centroid,yaw)
            if point is None:
                result['missing']+=1
                continue
            errors=_errors(truth,point,d.cam_xpos[cam])
            after.append(errors)
            result['passed']+=int(max(errors)<=TOLERANCE_MM)
    for prefix,values in (('baseline_',before),('',after)):
        metrics=np.max(values,axis=0).tolist() if values else [None]*4
        for key,v in zip(('max_xy_mm','max_z_mm','max_range_mm','max_position_mm'),metrics):
            result[prefix+key]=v
    result['ready']=result['passed']==len(checks)
    return result
