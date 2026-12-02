"""Goals are joint postures. Actions are explored and evaluated in the simulator."""
import numpy as np
import free_grasp
import ball_grasp
import spatial_goal

START=[0.,-.85,.95,.95,0.,1.15]
PHASE=150
LIMITS=np.array([[-1.92,1.92],[-1.746,1.746],[-1.691,1.691],[-1.659,1.659],[-2.745,2.842],[-.175,1.746]])
def validate(lesson):
    if lesson is None:return
    if ball_grasp.matches(lesson):
        if lesson.get('id')!=ball_grasp.ID:raise ValueError('Objectif balle inconnu')
        for field in ('placement','ball_xy'):
            xy=np.asarray(lesson.get(field,[0.,0.]),dtype=float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or np.max(np.abs(xy))>2:raise ValueError('Position invalide')
        return
    if free_grasp.matches(lesson):
        expected = (spatial_goal.make(lesson.get('objective'))['id'] if spatial_goal.matches(lesson)
                    else free_grasp.OBJECTIVES[lesson['goal']][0])
        if lesson.get('id') != expected:raise ValueError('Objectif inconnu')
        xy=np.asarray(lesson.get('placement',[0.,0.]),dtype=float)
        if xy.shape!=(2,) or not np.isfinite(xy).all() or np.max(np.abs(xy))>2:
            raise ValueError('Position du cube invalide')
        return
    poses=np.asarray(lesson['poses'],dtype=float)
    if poses.ndim!=2 or poses.shape[1]!=6 or not 1<=len(poses)<=6 or not np.isfinite(poses).all() or np.max(np.abs(poses))>3.5:
        raise ValueError('Poses invalides')
    if lesson.get('goal') not in ('pose','lift'):raise ValueError('Objectif inconnu')

def candidate(rng,lesson,best,correction):
    if ball_grasp.matches(lesson):return ball_grasp.candidate(rng,best)
    if free_grasp.matches(lesson):return free_grasp.candidate(rng,best,lesson["goal"])
    dims=len(lesson['poses'])*6
    centres=(best[1] if best else START*len(lesson['poses']))
    explore=rng.random()<.20
    angles=[]
    for i in range(dims):
        delta=correction[i] if correction else 0
        centre=centres[i]+delta*rng.uniform(.25,.95)
        low,high=LIMITS[i%6]
        noise=.14 if not best or explore else .012
        angles.append(float(np.clip(centre+rng.gauss(0,noise),low,high)))
    return angles

def command_path(model,rig,data,lesson,params):
    targets=np.asarray(params).reshape(len(lesson['poses']),6)
    count=PHASE*len(targets)+(250 if lesson['goal']=='lift' else 0)
    ctrl=np.broadcast_to(data.ctrl,(count,model.nu)).copy()
    previous=data.ctrl[rig.a].copy()
    weights=np.minimum(1,np.arange(1,PHASE+1)/85.)[:,None]
    for i,target in enumerate(targets):
        ctrl[i*PHASE:(i+1)*PHASE,rig.a]=previous+(target-previous)*weights
        previous=target
    ctrl[PHASE*len(targets):,rig.a]=previous
    return ctrl

def score_poses(lesson,measured,grasp=None):
    target=np.asarray(lesson['poses'])
    results=[]
    for i,path in enumerate(measured):
        error=target-path
        worst=float(np.max(np.abs(error)))
        margin=.035-worst
        score=margin-.20*float(np.mean(np.abs(error)))
        ok=margin>=0
        if grasp is not None:
            ok=ok and grasp[i]['ok']
            score+=min(0.,grasp[i]['score'])*8
        results.append({'ok':bool(ok),'score':round(score,6),'correction':error.ravel().clip(-1,1).round(6).tolist()})
    return results
