"""Goals are joint postures. Actions are explored and evaluated in the simulator."""
import numpy as np
from entrainement import body_model
from entrainement import motion_plan
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import spatial_goal

START=[0.,-.85,.95,.95,0.,1.15]
PHASE=150
LIMITS=np.array([[-1.92,1.92],[-1.746,1.746],[-1.691,1.691],[-1.659,1.659],[-2.745,2.842],[-.175,1.746]])
MAX_HOLD_SECONDS=60


def check_hold(seconds):
    if type(seconds) is not int or not 0<=seconds<=MAX_HOLD_SECONDS:
        raise ValueError('Choisis une durée de maintien de 1 à 60 secondes entières.')
    return seconds


def grip_definition(goal,seconds=0):
    check_hold(seconds)
    objectives=ball_grasp.OBJECTIVES if goal in ball_grasp.OBJECTIVES else free_grasp.OBJECTIVES
    identifier,name=objectives[goal]
    task=dict(id=identifier,goal=goal,name=name,learned={})
    if seconds:
        task.update(id=f'{identifier}/hold-{seconds}',name=f'{name} · tenir {seconds} s',hold_seconds=seconds)
    return task

def uses_predictive_vision(lesson):
    return (free_grasp.matches(lesson) or ball_grasp.matches(lesson) or
            motion_plan.matches(lesson) and any(motion_plan.uses_object_camera(s) for s in lesson['steps']))


def validate(lesson):
    if lesson is None:return
    if 'predictive_model' in lesson:
        from entrainement import visual_dynamics
        if not visual_dynamics.ready(lesson['predictive_model']):
            raise ValueError('Modèle de prédiction visuelle incompatible.')
    if 'vision_model' in lesson:
        from entrainement.vision_calibration import ready
        if not ready(lesson['vision_model']):
            raise ValueError('Calibrage de la caméra incompatible avec cette simulation.')
    if motion_plan.matches(lesson):
        if 'motor_model' in lesson and not body_model.ready(lesson['motor_model']):
            raise ValueError('Modèle moteur incompatible avec cette simulation.')
        task=motion_plan.definition(lesson['steps'],lesson['avoid'],'',lesson.get('bindings') or None,lesson.get('criteria',[]),lesson.get('angle_sweep'),lesson.get('gripper_only'))
        if 'trial_angle' in lesson and (not lesson.get('angle_sweep') or type(lesson['trial_angle']) is not int or not -360<=lesson['trial_angle']<=360):
            raise ValueError('Angle d’essai invalide.')
        if lesson.get('revision',lesson['id'])!=task['id']:raise ValueError('Identifiant de séquence incorrect.')
        return
    seconds=check_hold(lesson.get('hold_seconds',0))
    if seconds and lesson['goal'] not in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL,*ball_grasp.OBJECTIVES):
        raise ValueError('Le maintien nécessite une prise.')
    if ball_grasp.matches(lesson):
        if lesson.get('id')!=grip_definition(lesson['goal'],seconds)['id']:raise ValueError('Objectif balle inconnu')
        for field in ('placement','ball_xy'):
            xy=np.asarray(lesson.get(field,[0.,0.]),dtype=float)
            if xy.shape!=(2,) or not np.isfinite(xy).all() or np.max(np.abs(xy))>2:raise ValueError('Position invalide')
        return
    if free_grasp.matches(lesson):
        expected = (spatial_goal.make(lesson.get('objective'))['id'] if spatial_goal.matches(lesson)
                    else grip_definition(lesson['goal'],seconds)['id'])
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
    if motion_plan.matches(lesson):return motion_plan.candidate(rng,best,bool(lesson.get('criteria')),motion_plan.learns_grasp(lesson))
    if lesson.get('goal')==ball_grasp.HEIGHT_GOAL:return ball_grasp.height_candidate(rng,best)
    if ball_grasp.matches(lesson):return ball_grasp.candidate(rng,best)
    if free_grasp.matches(lesson):return free_grasp.candidate(rng,best,lesson["goal"],lesson.get("explore_grip",False))
    if lesson['id'].startswith('avis/'):
        center=np.asarray(best[1]).reshape(-1,6) if best else np.tile(START,(len(lesson['poses']),1))
        spread=.50 if best is None or rng.random()<.30 else .15
        noise=np.array([[rng.gauss(0,spread) for _ in range(6)] for pose in center])
        return np.clip(center+noise,LIMITS[:,0],LIMITS[:,1]).ravel().tolist()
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
    if lesson['id'].startswith('avis/'):
        return [dict(ok=False,score=0.,correction=[0.]*(len(lesson['poses'])*6)) for path in measured]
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
