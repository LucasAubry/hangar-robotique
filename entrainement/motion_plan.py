"""Compose motor and object-relative commands and measure them in MuJoCo."""
from contextlib import contextmanager
import hashlib
import json
import math
import time

from entrainement import depth_grasp
from entrainement import grasp_network
from entrainement import approach_network
from entrainement import motor_policy
from entrainement import world_model
from entrainement import body_model
from entrainement import free_grasp
from entrainement import scene_objects
from entrainement import wrist_vision
import mujoco as mj
import numpy as np
from entrainement import coaching

GOAL='motion_plan'
OPS=('world_forecast','world_push','pick_unknown','move','joint','turn','open','close','find','pick','raise_to','place','hold','wait','reach_extreme','optimize_pose')
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
DEFAULT=[-.017,.003,-.08]
BOUNDS=np.array([[-.030,.012],[-.008,.015],[-.16,.30]])
# Additional grasp parameters: lateral displacement, approach aperture and wrist roll.
GRASP_BOUNDS=np.vstack((BOUNDS,[[-.018,.018],[.34,1.20],[-2.74,2.84]]))
GRASP_START=DEFAULT+[0.,.50,0.]
FIELDS={'op','ref','xyz','value'}
EDITOR_SHAPES={'bleu':'blue_cube','rouge':'red_cube','balle':'ball','cylindre':'cylinder'}
SEARCHABLE={'blue_cube':dict(shape='box',color='bleu'),'red_cube':dict(shape='box',color='rouge'),
            'ball':dict(shape='sphere',color='rouge'),'cylinder':dict(shape='cylinder',color='vert')}


def matches(lesson):
    return bool(lesson and lesson.get('goal')==GOAL)


TRANSLATIONS={'up':[0.,0.,1.5], 'down':[0.,0.,-1.5], 'out':[1.5,0.,0.],
              'back':[-1.5,0.,0.], 'left':[0.,1.5,0.], 'right':[0.,-1.5,0.]}


def translation(skill):
    return dict(op='move',ref='hand',xyz=TRANSLATIONS[skill].copy(),value=0.,seconds=0.)


def can_use_body(lesson):
    return matches(lesson) and any(step['op']=='move' for step in lesson['steps'])


def uses_object_camera(step):
    return step['ref'] not in ('hand','base','start') and step['op'] in ('move','find','pick','place','optimize_pose')


def can_use_vision(lesson):
    return matches(lesson) and any(uses_object_camera(step) and step['ref']=='blue_cube' for step in lesson['steps'])


def objects(m):
    result={}
    for i in range(m.nbody):
        j=m.body_jntadr[i]
        if j<0 or m.jnt_type[j]!=mj.mjtJoint.mjJNT_FREE or m.body_geomnum[i]!=1:continue
        g=m.body_geomadr[i]
        shape=mj.mjtGeom(int(m.geom_type[g])).name.removeprefix('mjGEOM_').lower()
        color=('rouge','vert','bleu')[np.argmax(m.geom_rgba[g,:3])]
        result[m.body(i).name]=dict(shape=shape,color=color)
    return result


# Labels, units and resolution used for comparing observed trajectories.
METRICS = {
    'drop_cm': ('Descente maximale', 'cm', 0.6),
    'rise_cm': ('Montée maximale', 'cm', 0.6),
    'end_z_cm': ('Hauteur finale', 'cm', 0.6),
    'travel_cm': ('Trajet de la pince', 'cm', 1.0),
    'speed_cm_s': ('Vitesse en mouvement', 'cm/s', 0.8),
    'duration_s': ('Durée du geste', 's', 0.3),
    'joint_speed_deg_s': ('Vitesse articulaire en mouvement', '°/s', 4.0),
}


def compares_reach(lesson):
    if not matches(lesson):return False
    moves=[step for step in lesson['steps'] if step['op']!='wait']
    return len(moves)==1 and moves[0]['op'] in ('reach_extreme','optimize_pose') and not lesson.get('criteria')


def reach_step(lesson):
    return next(s for s in lesson['steps'] if s['op'] in ('reach_extreme','optimize_pose'))


def reach_sign(lesson):
    return -1 if reach_step(lesson).get('objective',{}).get('direction')=='min' else 1


def reach_label(lesson):
    step=reach_step(lesson)
    metric=step.get('objective',{}).get('metric','projection')
    ref=step['ref']
    bound=lesson.get('bindings',{}).get(ref,{})
    shape={'box':'cube','sphere':'balle','cylinder':'cylindre'}.get(bound.get('shape'),'objet')
    reference={'base':'base du robot','hand':'base du robot','start':'départ de la pince'}.get(ref,shape+' '+bound.get('color',''))
    if metric.startswith('distance'):
        label='Distance 3D' if metric=='distance_3d' else 'Distance horizontale'
        return f'{label} pince – {reference}'
    vector=step['xyz']
    if vector[2]>0 and vector[:2]==[0,0] and ref in ('hand','base'):
        return 'Hauteur tenue de la pince'
    axes={(1,0,0):'avant',(-1,0,0):'arrière',(0,1,0):'gauche',(0,-1,0):'droite',(0,0,1):'haut',(0,0,-1):'bas'}
    direction=axes.get(tuple(np.sign(vector)),'direction demandée')
    return f'Portée de la pince · {direction} · {reference}'


def criteria_text(criteria, measured=None):
    parts=[]
    for rule in criteria:
        key=rule['metric']
        label,unit,_=METRICS[key]
        target=f"{rule['target']:.1f}"
        value=target if measured is None else f"{measured[key]:.1f} / {target}"
        parts.append(f"{label} {value} {unit}")
    return ' · '.join(parts).replace('.',',')


def validate_sweep(sweep):
    if not isinstance(sweep,dict) or set(sweep)!={'advance','step','min','max'} or sweep['advance'] not in ('success','trial'):
        raise ValueError('Règle de parcours angulaire invalide.')
    if type(sweep['step']) is not int or not 1<=sweep['step']<=360:
        raise ValueError('Le pas angulaire doit être compris entre 1° et 360°.')
    for field in ('min','max'):
        if sweep[field] is not None and type(sweep[field]) is not int:
            raise ValueError('Indique les angles en degrés entiers.')


def angle_grid(model,second,sweep):
    validate_sweep(sweep)
    name=('b_' if second else '')+'wrist_roll'
    joint=np.rad2deg(model.jnt_range[model.joint(name).id])
    motor=np.rad2deg(model.actuator_ctrlrange[model.actuator(name).id])
    lower=math.ceil(max(joint[0],motor[0]))
    upper=math.floor(min(joint[1],motor[1]))
    low=lower if sweep['min'] is None else sweep['min']
    high=upper if sweep['max'] is None else sweep['max']
    if not lower<=low<=high<=upper:
        raise ValueError(f'La plage du poignet va de {lower}° à {upper}°.')
    step=sweep['step']
    if sweep['min'] is None and sweep['max'] is None and low<0<high:
        return list(dict.fromkeys([*range(0,high+1,step),high,*range(-step,low-1,-step),low]))
    return list(dict.fromkeys([*range(low,high+1,step),high]))


def sweep_status(run):
    angles=run.get('angles')
    if not angles:return ''
    i=run['angle_index']
    completed=f"{i}/{len(angles)} angles parcourus"
    return completed if i==len(angles) else f"Angle de prise {angles[i]}° · {completed}"


def definition(steps,avoid,name,catalog=None,criteria=(),angle_sweep=None,gripper_only=None):
    if not isinstance(steps,list) or not steps or not isinstance(avoid,list) or not all(isinstance(s,str) for s in avoid):
        raise ValueError('Le plan doit contenir des mouvements et des objets identifiables.')
    steps=[{k:v for k,v in step.items() if k!='objective' or v is not None} if isinstance(step,dict) else step for step in steps]
    for s in steps:
        fields=FIELDS|{'objective'} if isinstance(s,dict) and s.get('op')=='optimize_pose' else FIELDS
        if not isinstance(s,dict) or set(s) not in (fields,fields|{'seconds'}) or s['op'] not in OPS or not isinstance(s['ref'],str):
            raise ValueError('Étape de mouvement illisible.')
        if not isinstance(s['xyz'],list) or len(s['xyz'])!=3 or not all(type(v) in (float,int) and math.isfinite(v) for v in [s['value'],*s['xyz']]):
            raise ValueError('Mesure de mouvement invalide.')
        if s['op']=='pick_unknown' and s['ref'] not in ('hand','red_cube','blue_cube','any_cube'):
            raise ValueError('Cible de prise visuelle inconnue.')
        seconds=s.get('seconds',0)
        if type(seconds) not in (float,int) or not math.isfinite(seconds) or seconds<0:
            raise ValueError('Durée de transition invalide.')
        if seconds and s['op'] not in ('move','joint','turn','open','close','reach_extreme','optimize_pose'):
            raise ValueError('Cette durée de transition demande un mouvement de la pince ou d’une articulation.')
        if s['op']=='optimize_pose':
            objective=s['objective']
            if (not isinstance(objective,dict) or set(objective)!={'metric','direction'}
                    or objective['metric'] not in ('projection','distance_xy','distance_3d')
                    or objective['direction'] not in ('min','max')):
                raise ValueError('Précise la grandeur spatiale et le sens de comparaison.')
            if s['ref'] in ('','hand') or not s['ref'].strip():
                raise ValueError('La mesure de la pince nécessite un repère distinct.')
            if objective['metric']=='projection':
                if not .001<=np.linalg.norm(s['xyz'])<=1000:raise ValueError('La projection nécessite une direction.')
            elif any(s['xyz']):raise ValueError('Une distance entre deux points se mesure sans direction imposée.')
        if s['op']=='reach_extreme' and (s['ref']!='hand' or not .001<=np.linalg.norm(s['xyz'])<=1000):
            raise ValueError('Précise la direction à maximiser pour la pince.')
        if s['op'] in ('wait','hold') and s['value']<0:raise ValueError('Durée de maintien négative.')
    steps=[dict(op=s['op'],ref=s['ref'],xyz=list(map(float,s['xyz'])),value=float(s['value']),seconds=float(s.get('seconds',0)),**({'objective':s['objective']} if 'objective' in s else {})) for s in steps]
    names=set(avoid)
    for s in steps:
        if s['op']=='optimize_pose' and s['ref'] not in ('base','start'):names.add(s['ref'])
        if s['op'] in ('pick','find','hold','raise_to','place','move') and s['ref'] not in ('base','hand','observed_object'):
            names.add(s['ref'])
    bindings={}
    if catalog is not None:
        for name_ref in names:
            appearance=catalog.get(name_ref,SEARCHABLE.get(name_ref))
            if appearance is None:raise ValueError('Objet absent de la scène · '+name_ref)
            bindings[name_ref]=appearance
    seen=set()
    for c in criteria:
        if not isinstance(c,dict) or set(c)!={'metric','target'} or c['metric'] not in METRICS or c['metric'] in seen:
            raise ValueError('Critère de mouvement inconnu ou répété.')
        if type(c['target']) not in (int,float) or not math.isfinite(c['target']) or c['target']<0:
            raise ValueError('Cible de mouvement invalide.')
        seen.add(c['metric'])
    forbidden=sorted(set(avoid))
    sweep_fields={}
    if angle_sweep is not None:
        validate_sweep(angle_sweep)
        if not any(step['op']=='pick' for step in steps):
            raise ValueError('Un parcours angulaire nécessite une étape de prise.')
        sweep_fields['angle_sweep']=angle_sweep
    if gripper_only is not None:
        if not isinstance(gripper_only,str) or not any(s['op']=='pick' and s['ref']==gripper_only for s in steps):
            raise ValueError('Précise l’objet que la pince doit saisir et peut toucher.')
        if gripper_only in forbidden:
            raise ValueError('La cible de la pince figure aussi dans les contacts interdits.')
        sweep_fields['gripper_only']=gripper_only
    payload=json.dumps([steps,forbidden,bindings]+([criteria] if criteria else [])+([sweep_fields] if sweep_fields else []),sort_keys=True,separators=(',',':'),allow_nan=False)
    return dict(id='plan:'+hashlib.sha256(payload.encode()).hexdigest(),goal=GOAL,name=name,criteria=list(criteria),steps=steps,avoid=forbidden,bindings=bindings,learned={},**sweep_fields)


MAX_VISUAL_TARGETS=6


def budget(lesson):
    total=len(lesson.get('avoid',[]))*wrist_vision.MAX_SCAN
    tempo=1.55 if lesson.get('criteria') else 1.
    for step in lesson['steps']:
        if step['op']=='pick_unknown' and step['ref']!='hand':
            total+=MAX_VISUAL_TARGETS*2200
        elif step['op'] in ('hold','wait'):
            total+=max(1,math.ceil(step['value']*250))
        else:
            settle=96 if step['op'] in ('optimize_pose','reach_extreme') else 0
            total+=max(1500,math.ceil(step.get('seconds',0)*250*tempo)+settle)
            if uses_object_camera(step):total+=wrist_vision.MAX_SCAN
    return total


def learns_grasp(lesson):
    return matches(lesson) and any(step['op']=='pick' for step in lesson['steps'])


def candidate(rng,best,expressive=False,grasp=False):
    parent=best[1] if best else None
    if grasp:
        # Keep exploring even when several candidates earn the same partial score.
        explore=parent is None or rng.random()<.18
        if explore:center=GRASP_START
        elif len(parent) in (6,8):center=parent[:6]
        else:center=list(parent[:3])+GRASP_START[3:]
        noise=(.009,.006,.09,.008,.18,1.45) if explore else (.003,.002,.035,.003,.065,.16)
        proposal=np.clip([rng.gauss(v,s) for v,s in zip(center,noise)],*GRASP_BOUNDS.T).tolist()
    elif expressive and parent is None:
        proposal=candidate(rng,(0.,DEFAULT))
    elif parent is None:
        proposal=[rng.uniform(a,b) for a,b in BOUNDS]
    else:
        proposal=np.clip([rng.gauss(v,s) for v,s in zip(parent[:3],(.004,.003,.055))],*BOUNDS.T).tolist()
    if expressive:
        amplitude,tempo=parent[-2:] if parent is not None and len(parent) in (5,8) else (1.,1.)
        proposal.extend([float(np.clip(rng.gauss(amplitude,.12),.65,1.35)),
                         float(np.clip(rng.gauss(tempo,.16),.65,1.55))])
    return proposal


def valid_params(p):
    a=np.asarray(p,dtype=float)
    if a.shape not in ((3,),(5,),(6,),(8,)):return False
    bounds=GRASP_BOUNDS if len(a) in (6,8) else BOUNDS
    motor=a[:len(bounds)]
    return bool(np.all((motor>=bounds[:,0])&(motor<=bounds[:,1]))) and (
        len(a)==len(bounds) or .65<=a[-2]<=1.35 and .65<=a[-1]<=1.55)


class Miss(Exception):
    """The live world did not meet the requested condition."""


class RetryableMiss(Miss):
    """A fresh observation or motor adjustment can resolve this failure."""


class SceneChanged(Miss):
    """The visual map changed after the approach was rehearsed."""


class Episode:
    def __init__(self,m,rig,d,lesson,params,notify,record):
        self.m,self.rig,self.d=m,rig,d
        self.lesson=lesson
        self.params=params
        self.grip_angle=lesson.get('trial_angle')
        self.step_progress=0.
        self.measured_grip=None
        self.depth_measurements={}
        self.neural_grasp=None
        self.motor_sample=None
        self.route=None
        self.route_ref=None
        self.route_target_geom=None
        self.route_last_seen=None
        self.route_action=0
        self.route_adjust=[0.,0.]
        self.approach_rows=[]
        self.upcoming_pick=None
        self.route_blocked=list(lesson.get('blocked_routes',()))
        self.approach_target_refs={s['ref'] for s in lesson['steps'] if s['op']=='pick'}
        self.world_rows=[]
        self.world_report={}
        self.unknown_geom=None
        self.targets_tried=0
        self.pick_roll=None
        self.commanded_roll=None
        depth_only=all(step['op']=='pick_unknown' for step in lesson['steps']) and not lesson['avoid']
        self.objects={} if depth_only else objects(m)
        self.motion_errors=[]
        self.motor_model=lesson.get('motor_model')
        self.vision_model=lesson.get('vision_model')
        self.visual_fixes=0
        self.visual_beliefs={}
        self.calibrated_fix=False
        self.scanning=False
        self.stage="move_hand"
        self.last_visual_move_error_mm=None
        self.learned_moves=0
        self.fallback_moves=0
        self.extents=[]
        self.amplitude,self.tempo=params[-2:] if lesson.get('criteria') and len(params) in (5,8) else (1.,1.)
        self.last_hand=d.site_xpos[rig.site].copy()*100
        self.last_angles=np.rad2deg(d.qpos[rig.q].copy())
        self.start_hand=d.site_xpos[rig.site].copy()
        self.start_z=self.low_z=self.high_z=self.last_hand[2]
        self.sample_step=0
        self.travel=self.active_travel=self.active_s=self.angular_travel=self.angular_s=0.
        self.bindings=lesson.get('bindings',{})
        self.aliases={}
        for name,expected in self.bindings.items():
            if name in self.objects and self.objects[name]!=expected:
                raise Miss('La cible a changé dans cette scène · '+name)
            if name not in self.objects and name in SEARCHABLE:
                matches=[body for body,attrs in self.objects.items() if attrs==expected]
                if len(matches)==1:self.aliases[name]=matches[0]
        self.step=0
        self.on_decision=None
        self.total=budget(lesson)
        self.interval=max(16,math.ceil(self.total/900))
        self.start=time.monotonic()
        self.notify,self.record=notify,record
        self.carried=None
        self.grasp_offset=None
        self.lost_contact_steps=0
        self.obstacle_kinds=[]
        self.avoid=set()
        for name in lesson['avoid']:
            appearance=self.bindings.get(name,self.objects.get(name,SEARCHABLE.get(name,{})))
            kind=wrist_vision.catalog_kind(appearance)
            if kind is None:raise Miss('Aspect de l’objet à éviter non reconnu')
            if kind not in self.obstacle_kinds:self.obstacle_kinds.append(kind)
            # Body IDs are only used by the contact evaluator, never to aim.
            self.avoid.update(self.geom(body) for body,attrs in self.objects.items() if attrs==appearance)
        rig.predictive_avoid_kinds=tuple(self.obstacle_kinds)
        self.obstacle_observations={}
        self.scene_map=None
        self.map_step=-1
        self.plan_candidates=0
        self.picking=None
        self.pads={m.geom(rig.prefix+n).id for n in ('gripper_pad','moving_jaw_so101_v1_pad')}
        root=m.body_rootid[m.body(rig.prefix+'base').id]
        self.arm=set(np.flatnonzero(m.body_rootid[m.geom_bodyid]==root))

        self.contact_target=None
        if lesson.get('gripper_only') is not None:
            self.contact_target=self.geom(lesson['gripper_only'])
        if self.contact_target is not None or 'approach_policy' in lesson:
            jaw_bodies=[m.body(rig.prefix+n).id for n in ('gripper','moving_jaw_so101_v1')]
            self.jaw_geoms=set(np.flatnonzero(np.isin(m.geom_bodyid,jaw_bodies)))
        if self.contact_target is not None:self.check_gripper_contacts()

    def begin_route(self,ref,point,renderer=None):
        model=self.lesson.get('approach_policy')
        if model is None or (self.route is not None and self.route_ref==ref):return
        with self.planning_time():
            if renderer is None:
                with mj.Renderer(self.m,height=wrist_vision.HEIGHT,width=wrist_vision.WIDTH) as camera:
                    cloud=depth_grasp.surface_points(camera,self.m,self.d,self.rig,list(self.arm))
            else:
                cloud=depth_grasp.surface_points(renderer,self.m,self.d,self.rig,list(self.arm))
            x=approach_network.features(self.rig.base,point,self.half_height(ref),cloud)
            signal=approach_network.choose(model,x,self.lesson['approach_training'],self.route_blocked)
        self.route_action=signal['action']
        self.route_ref=ref
        self.route_target_geom=None if ref=='observed_object' else self.geom(ref)
        self.route_adjust=approach_network.waypoint_adjustment(model,x,self.route_action,self.lesson['approach_training'])
        self.route=dict(x=x,action=self.route_action,adjust=self.route_adjust,outcome='pending')
        self.approach_rows.append(self.route)
        if self.on_decision:self.on_decision(signal,'approach_activity')

    def end_route(self,outcome):
        if self.route is None:return
        if self.route['outcome']!='collision':self.route['outcome']=outcome
        if self.route['outcome']!='lifted':self.route_blocked.append(self.route_action)
        else:self.route_blocked.clear()
        self.route=None
        self.route_ref=None
        self.route_last_seen=None
        self.route_action=0
        self.route_adjust=[0.,0.]

    def route_waypoint(self,point,offset,height):
        pos=point.copy()
        direction=approach_network.DIRECTIONS[self.route_action]@approach_network.axes(self.rig.base,point)
        pos[:2]+=offset*direction
        pos[2]+=height
        return pos

    def check_gripper_contacts(self):
        for contact in self.d.contact:
            if contact.dist>0:continue
            a,b=contact.geom
            if (a in self.jaw_geoms)==(b in self.jaw_geoms):continue
            other=b if a in self.jaw_geoms else a
            if self.route is not None and other!=self.route_target_geom:
                # The generic depth grasp has no object identity before closure.
                # Only classify unambiguous contacts from the simulated jaw sensors.
                if (self.m.geom_type[other]==mj.mjtGeom.mjGEOM_PLANE or
                    (self.route_target_geom is not None and other not in self.arm and
                     self.m.body_dofnum[self.m.geom_bodyid[other]]==6)):
                    self.route['outcome']='collision'
            if self.contact_target is None or other==self.contact_target:continue
            surface='la table' if self.m.geom_type[other]==mj.mjtGeom.mjGEOM_PLANE else 'un autre objet'
            raise Miss('La pince a touché '+surface+'.')

    def sample(self):
        elapsed=(self.step-self.sample_step)*self.m.opt.timestep
        if elapsed<=0:return
        hand=self.d.site_xpos[self.rig.site]*100
        angles=np.rad2deg(self.d.qpos[self.rig.q])
        distance=float(np.linalg.norm(hand-self.last_hand))
        rotation=float(np.max(np.abs(angles-self.last_angles)))
        self.travel+=distance
        if distance/elapsed>.2:
            self.active_travel+=distance
            self.active_s+=elapsed
        if rotation/elapsed>1.:
            self.angular_travel+=rotation
            self.angular_s+=elapsed
        self.low_z=min(self.low_z,hand[2])
        self.high_z=max(self.high_z,hand[2])
        self.last_angles,self.last_hand=angles.copy(),hand.copy()
        self.sample_step=self.step

    def measurements(self):
        self.sample()
        return dict(drop_cm=float(self.start_z-self.low_z),rise_cm=float(self.high_z-self.start_z),
                    end_z_cm=float(self.last_hand[2]),duration_s=self.step*self.m.opt.timestep,
                    speed_cm_s=self.active_travel/max(.001,self.active_s),travel_cm=self.travel,
                    joint_speed_deg_s=self.angular_travel/max(.001,self.angular_s))

    def geom(self,name):
        if name=='observed_object':
            if self.unknown_geom is None:
                raise RetryableMiss('Les deux doigts ne touchent pas le même objet.')
            return self.unknown_geom
        name=self.aliases.get(name,name)
        if name not in self.objects:raise Miss(f'Objet absent de cette scène · {name}')
        return self.m.body_geomadr[self.m.body(name).id]

    def position(self,name):
        """Ground truth reserved for scoring contacts, holds and completed motions."""
        return self.d.geom_xpos[self.geom(name)].copy()

    def carried_center(self):
        # Propagate the last visually estimated grasp point using joint encoders.
        # A grasp already present at the start has only the jaw midpoint as a prior.
        if self.grasp_offset is None:return self.pad_center(self.d)
        rotation=self.d.site_xmat[self.rig.site].reshape(3,3)
        return self.d.site_xpos[self.rig.site]+rotation@self.grasp_offset

    def grasp_angles(self,center,opening,grasp_offset=None):
        """Aim the pad midpoint or a held object using forward kinematics."""
        probe=self.rig.probe
        site_target=center.copy()
        for _ in range(8):
            angles=self.approach_angles(site_target)
            angles[5]=opening
            site=self.rig.position(angles)
            predicted=(self.pad_center(probe) if grasp_offset is None else
                       site+probe.site_xmat[self.rig.site].reshape(3,3)@grasp_offset)
            residual=center-predicted
            if np.linalg.norm(residual)<.00025:break
            site_target+=residual
        return angles

    def approach_carried(self,center):
        opening=self.d.ctrl[self.rig.a[5]]
        self.drive(self.grasp_angles(center,opening,self.grasp_offset),130)

    def frame(self,stage=''):
        stage=stage or self.stage
        if getattr(self.rig,'clock',None):self.rig.clock.set_stage(stage)
        if self.record is not None:
            sample=[max(1,self.step),self.d.qpos.round(7).tolist()]
            if self.record and self.record[-1][0]==sample[0]:self.record[-1]=sample
            else:self.record.append(sample)
        if self.notify:
            if not self.notify(max(1,self.step),self.total,self.d.qpos[None,:].copy(),stage):raise InterruptedError('Essai arrêté')
            time.sleep(max(0,self.start+self.step*self.m.opt.timestep-time.monotonic()))

    def in_fingers(self,name):
        geom=self.geom(name)
        touching={b if a==geom else a for a,b in self.d.contact.geom if geom in (a,b)}
        return self.pads<=touching

    def held(self,name):
        required_lift=.03 if name=='observed_object' else .003
        return self.in_fingers(name) and self.position(name)[2]>self.half_height(name)+required_lift

    def half_height(self,name):
        if name=='observed_object':return self.depth_measurements['height_mm']*.0005
        kind=wrist_vision.catalog_kind(self.bindings.get(name,self.objects.get(name,{})))
        if kind not in EDITOR_SHAPES:raise Miss('Dimensions de la cible inconnues')
        sizes=scene_objects.KINDS[EDITOR_SHAPES[kind]][2]
        return sizes[1] if kind=='cylindre' else sizes[0]

    def advance(self,hold=None):
        if getattr(self.rig,"clock",None):self.rig.clock.advance(self.m,self.d)
        else:mj.mj_step(self.m,self.d)
        self.step+=1
        if self.contact_target is not None or self.route is not None:self.check_gripper_contacts()
        if self.step%10==0:self.sample()
        if self.avoid:
            load=self.carried or self.picking
            monitored=self.arm | ({self.geom(load)} if load else set())
            if any((a in self.avoid and b in monitored) or (b in self.avoid and a in monitored) for a,b in self.d.contact.geom):
                if self.route is not None:self.route['outcome']='collision'
                raise Miss('Contact avec un objet à éviter')
        if hold and not self.held(hold):raise Miss('La pince a perdu la prise')
        if self.scanning and self.carried:
            self.lost_contact_steps=0 if self.in_fingers(self.carried) else self.lost_contact_steps+1
            if self.lost_contact_steps>=8:raise Miss('La pince a perdu la prise pendant la recherche')
        if self.step%self.interval==0 and not self.scanning:self.frame()

    def drive(self,angles,n,hold=None):
        if self.scene_map is not None and self.stage!='pick_object':
            if self.map_step!=self.step:self.observe_obstacles()
            self.planning_frame()
            target=self.carried_center() if self.carried else self.rig.position(angles)
            with self.planning_time():
                trial=self.predicted_episode(.003,target)
                try:trial.drive(angles,n,hold)
                except Miss as error:raise Miss('Trajet écarté avant mouvement · '+str(error)) from error
        if getattr(self.rig,"clock",None):self.rig.clock.set_stage(self.stage)
        initial=self.d.ctrl[self.rig.a].copy()
        ramp=np.clip(.72+(self.params[0]-DEFAULT[0])*5,.56,.88)
        for i in range(n):
            self.d.ctrl[self.rig.a]=initial+(angles-initial)*min(1,(i+1)/max(1,ramp*n))
            self.advance(hold)
        clock=getattr(self.rig,"clock",None)
        if clock and hold is None and np.max(np.abs(initial[:5]-angles[:5]))>.025:
            clock.finish_motion(self.rig,self.d,self.advance)
        mj.mj_forward(self.m,self.d)

    def approach_angles(self,point,offset=0.):
        axis=self.rig.xy(point)-[.0388353,0]
        q=self.d.ctrl[self.rig.a].copy()
        q[0]=-np.arctan2(axis[1],axis[0])
        if self.grip_angle is not None and self.stage in ('pick_object','place_object'):
            q[4]=math.radians(self.grip_angle)
        elif self.stage=='pick_object' and self.pick_roll is not None:
            q[4]=self.pick_roll
        elif self.route_action and self.stage=='move_hand' and self.commanded_roll is None:
            q[4]=(0.,1.45,-1.45,1.45,-.75)[self.route_action]
        reach=np.linalg.norm(axis)+.0388353+offset
        # At the outer reach, a vertical wrist can hit its joint limit and
        # sweep the lower finger through the stack. Compare feasible pitches
        # using forward kinematics before committing to the approach.
        target=point.copy()
        target[:2]+=(self.rig.base_rotation[:2,:2]@axis)*offset/max(np.linalg.norm(axis),1e-8)
        best=None
        preferred=(np.pi/2,1.30,1.45,1.45,1.15)[self.route_action] if self.stage=='pick_object' else np.pi/2
        pitches=preferred-.10*np.arange(7)
        for pitch in pitches:
            angles=self.rig.solve(q,reach,point[2],pitch)
            error=np.linalg.norm(self.rig.position(angles)-target)
            cost=error+.002*abs(angles[1:4].sum()-preferred)
            if best is None or cost<best[0]:best=(cost,angles)
            if cost<.0002:break
        return best[1]

    def move_angles(self,site_target,use_motor=True):
        if use_motor and self.motor_model is not None:
            for retain_pitch in (True,False):
                q=body_model.inverse(self.motor_model,self.m,self.rig,self.d,site_target,keep_pitch=retain_pitch)
                if q is not None:return q,True
        return self.approach_angles(site_target),False

    def pad_center(self,data):
        return data.geom_xpos[list(self.pads)].mean(axis=0)

    def gripper_angles(self,target,center_jaws,use_motor=True):
        site_target=target.copy()
        for _ in range(6 if center_jaws else 1):
            angles,learned=self.move_angles(site_target,use_motor)
            if not center_jaws:break
            # The body model predicts the fixed wrist site. At wide openings the
            # center between the two contact pads can lie several cm away.
            site=self.rig.position(angles)
            offset=self.pad_center(self.rig.probe)-site
            revised=target-offset
            if np.linalg.norm(revised-site_target)<.0002:break
            site_target=revised
        return angles,learned

    def position_gripper(self,target,steps,center_jaws):
        angles,learned=self.gripper_angles(target,center_jaws)
        if center_jaws and learned:
            # A learned pitch that places a finger through the table cannot
            # reach the requested midpoint. Try the downward approach instead.
            probe=self.rig.probe
            table_z=self.d.geom_xpos[self.m.geom('table').id,2]
            for pad in self.pads:
                vertical=probe.geom_xmat[pad].reshape(3,3)[2]
                bottom=probe.geom_xpos[pad,2]-abs(vertical)@self.m.geom_size[pad]
                if bottom<table_z+.001:
                    angles,learned=self.gripper_angles(target,True,use_motor=False)
                    break
        trim=min(64,steps//3) if center_jaws and learned else 0
        self.drive(angles,steps-trim)
        if trim:
            residual=target-self.pad_center(self.d)
            if np.linalg.norm(residual)>.001:
                # Close the loop from the measured joint pose, within the original transition time.
                angles,closed_loop_learned=self.move_angles(self.d.site_xpos[self.rig.site]+residual)
                learned=learned and closed_loop_learned
            self.drive(angles,trim)
        if self.route_action and center_jaws:
            # Compensate measured tracking error on the way to an explicit waypoint.
            corrected=target.copy()
            for _ in range(3):
                residual=target-self.pad_center(self.d)
                if np.linalg.norm(residual)<=.003:break
                corrected+=np.clip(residual,-.008,.008)
                angles,_=self.gripper_angles(corrected,True,use_motor=False)
                self.drive(angles,36)
        self.learned_moves+=int(learned)
        self.fallback_moves+=int(not learned and self.motor_model is not None)
        position=self.pad_center(self.d) if center_jaws else self.d.site_xpos[self.rig.site]
        return float(np.linalg.norm(target-position)),learned

    @contextmanager
    def planning_time(self):
        # The real scene stays paused during forecasts. Resume live playback at
        # its usual speed instead of rushing to catch up with computation time.
        start=time.monotonic()
        try:yield
        finally:
            elapsed=time.monotonic()-start
            self.start+=elapsed
            clock=getattr(self.rig,'clock',None)
            if clock:clock.started+=elapsed

    def planning_frame(self):
        clock=getattr(self.rig,'clock',None)
        if clock:
            if clock.cancelled and clock.cancelled():raise InterruptedError('Essai arrêté')
            clock.set_stage('plan_grasp')
            if clock.live and not clock.live(max(1,clock.step),clock.limit,self.d.qpos[None,:].copy(),'plan_grasp'):
                raise InterruptedError('Essai arrêté')
        else:self.frame('plan_grasp')

    def observe_obstacles(self):
        if not self.obstacle_kinds:return
        # The same wrist-camera survey as the editor, repeated in each world
        # after its training variant has been placed. Tracks have no object ID.
        last=0.
        def checkpoint():
            nonlocal last
            if time.monotonic()-last>.30:
                self.planning_frame()
                last=time.monotonic()
        with self.planning_time():
            seen,_,_=wrist_vision.survey(self.m,self.rig,self.d,catalog=self.objects,checkpoint=checkpoint)
        self.scene_map=seen
        self.map_step=self.step
        for kind in self.obstacle_kinds:
            expected=sum(wrist_vision.catalog_kind(obj)==kind for obj in self.objects.values())
            count=len(seen.get(kind,[]))
            self.obstacle_observations[kind]=count
            if count!=expected:
                raise Miss(f'Observation incomplète · obstacles {kind} localisés : {count} sur {expected}')

    def preview_world(self,inset,target):
        # Reconstruct free bodies from RGB tracks. Robot joints and controls
        # come from encoders; no measured object pose is used as a planning input.
        preview=mj.MjData(self.m)
        mj.mj_copyData(preview,self.m,self.d)
        groups={kind:list(points) for kind,points in self.scene_map.items()}
        for joint in range(self.m.njnt):
            if self.m.jnt_type[joint]!=mj.mjtJoint.mjJNT_FREE:continue
            body=self.m.body(int(self.m.jnt_bodyid[joint])).name
            kind=wrist_vision.catalog_kind(self.objects.get(body,{}))
            points=groups.get(kind)
            if points:position=points.pop().copy()
            elif self.carried and self.aliases.get(self.carried,self.carried)==body:position=self.carried_center()
            else:position=np.array([3.+joint,3.,.1])
            if kind in self.obstacle_kinds and inset:
                delta=target[:2]-position[:2]
                position[:2]+=delta*min(1.,inset/max(1e-8,np.linalg.norm(delta)))
            q=self.m.jnt_qposadr[joint]
            v=self.m.jnt_dofadr[joint]
            preview.qpos[q:q+3]=position
            preview.qpos[q+3:q+7]=[1.,0.,0.,0.]
            preview.qvel[v:v+6]=0.
        preview.qacc_warmstart[:]=0.
        mj.mj_forward(self.m,preview)
        return preview

    def predicted_episode(self,inset,target):
        data=self.preview_world(inset,target)
        trial=Episode(self.m,type(self.rig)(self.m,self.rig.prefix=='b_'),data,
                      self.lesson,self.params,None,None)
        trial.route_action=self.route_action
        trial.route_adjust=self.route_adjust
        trial.commanded_roll=self.commanded_roll
        trial.stage=self.stage
        trial.carried=self.carried
        return trial

    def grasp_proposals(self,ref,point):
        grip=list(self.params[:6]) if len(self.params) in (6,8) else list(self.params[:3])+[0.,.50,None]
        yield grip
        obstacles=[p for kind in self.obstacle_kinds for p in self.scene_map.get(kind,[])]
        if not obstacles:return
        nearest=min(obstacles,key=lambda p:np.linalg.norm(point-p))
        away=point[:2]-nearest[:2]
        radial=point[:2]-self.rig.base[:2]
        radial=radial/max(np.linalg.norm(radial),1e-8)
        tangent=np.array([-radial[1],radial[0]])
        # Sample a grip on the exposed side and one across it; the physical
        # rehearsal determines which can actually lift the observed object.
        for direction in (away,np.array([-away[1],away[0]])):
            offset=direction*(.28*self.half_height(ref)/max(np.linalg.norm(direction),1e-8))
            yield [DEFAULT[0]+offset@radial,DEFAULT[1],min(grip[2],.03),
                   offset@tangent,.52,grip[5]]

    def choose_approach(self,ref,point):
        target_half=self.half_height(ref)
        for kind in self.obstacle_kinds:
            size=scene_objects.KINDS[EDITOR_SHAPES[kind]][2]
            height=size[1] if kind=='cylindre' else size[0]
            for obstacle in self.scene_map.get(kind,[]):
                delta=obstacle-point
                if (abs(delta[2]-height-target_half)<.008
                        and np.linalg.norm(delta[:2])<target_half+size[0]-.005):
                    obstacle_label=scene_objects.KINDS[EDITOR_SHAPES[kind]][0]
                    target_kind=wrist_vision.catalog_kind(self.bindings.get(ref,self.objects.get(ref,{})))
                    target_label=scene_objects.KINDS[EDITOR_SHAPES[target_kind]][0].lower()
                    raise Miss(f'Levée bloquée · {obstacle_label} au-dessus de la cible ({target_label})')
        # Try the learned grip first, then higher transits and alternative wrist
        # orientations. Explicit wrist commands and the angle curriculum take priority.
        rolls=[0.] if self.grip_angle is not None or self.commanded_roll is not None else [0.,math.pi/2,-math.pi/2,math.pi]
        for grip in self.grasp_proposals(ref,point):
            for extra_roll in rolls:
                for clearance in (.0,.045):
                    self.planning_frame()
                    self.plan_candidates+=1
                    for inset in (0.,.003):
                        trial=self.predicted_episode(inset,point)
                        try:
                            trial.take_object(ref,point,grip,extra_roll,clearance)
                            trial.drive(trial.d.ctrl[trial.rig.a].copy(),20,ref)
                        except Miss:break
                    else:return grip,extra_roll,clearance
        raise Miss('Aucune prise avec levée sans contact trouvée depuis cette position')

    def check_passage(self,ref,point,*,holding=False):
        previous=self.scene_map
        self.observe_obstacles()
        changed=not holding and np.linalg.norm(self.find(ref)-point)>.008
        for kind in self.obstacle_kinds:
            for current in self.scene_map.get(kind,[]):
                if min(np.linalg.norm(current-old) for old in previous[kind])>.008:
                    changed=True
        if changed:
            if holding:raise Miss('Levée suspendue · un obstacle a bougé pendant la prise')
            raise SceneChanged('La scène a bougé · approche à recalculer')

    def find(self,name):
        kind=wrist_vision.catalog_kind(self.bindings.get(name,self.objects.get(name,SEARCHABLE.get(name,{}))))
        if kind is None:raise Miss('Aspect de la cible inconnu pour la caméra de la pince')
        if sum(wrist_vision.catalog_kind(obj)==kind for obj in self.objects.values())>1:
            raise Miss('La caméra de la pince ne peut pas identifier cette cible de façon unique')
        if self.scene_map is not None:
            if self.map_step!=self.step:self.observe_obstacles()
            points=self.scene_map.get(kind,[])
            if len(points)!=1:raise Miss('Cible non localisée avec certitude par la caméra')
            return points[0].copy()
        if self.route_action and self.route_ref==name and self.route_last_seen is not None:
            # Back away before rotating the wrist for a new view beside a stack.
            vantage=self.route_last_seen.copy()
            radial=approach_network.axes(self.rig.base,vantage)[0]
            vantage[:2]-=(.11+.025*self.route_adjust[0])*radial
            vantage[2]+=.10+.025*self.route_adjust[1]
            self.drive(self.gripper_angles(vantage,True,use_motor=False)[0],120)
        def search_frame(step,q,stage):
            self.frame(coaching.SEARCH_STAGES[kind] if stage=='search' else stage)
            return True
        self.scanning=True
        self.lost_contact_steps=0
        try:
            model=self.vision_model if kind=='bleu' else None
            def route_view(renderer,point):
                self.begin_route(name,point,renderer)
                return self.route_action
            choosing=('approach_policy' in self.lesson and not self.carried and
                      (self.stage=='pick_object' or name==self.upcoming_pick))
            point,_=wrist_vision.scan(self.m,self.rig,self.d,search_frame,pace=False,kind=kind,
                                      calibration=model,advance=self.advance,holding=bool(self.carried),beliefs=self.visual_beliefs,route_view=route_view if choosing else None)
        finally:self.scanning=False
        if point is None:
            label=scene_objects.KINDS[EDITOR_SHAPES[kind]][0]
            raise RetryableMiss(f'{label} · position de prise incertaine')
        if self.route_ref==name:self.route_last_seen=point.copy()
        self.visual_fixes+=1
        self.calibrated_fix|=model is not None
        return point

    def optimize_pose(self,step):
        # The same scalar objective selects a pose and scores the observed trajectory.
        spec=step.get('objective',{'metric':'projection','direction':'max'})
        metric=spec['metric']
        sign=1 if spec['direction']=='max' else -1
        ref=step['ref']
        if ref in ('hand','base'):reference_point=self.rig.base
        elif ref=='start':reference_point=self.start_hand
        else:reference_point=self.find(ref)
        if metric=='projection':
            axis=self.rig.base_rotation@np.array(step['xyz'])
            axis=axis/np.linalg.norm(axis)
            def measure(delta):return float(delta@axis)
        elif metric=='distance_xy':
            def measure(delta):return float(np.linalg.norm(delta[:2]))
        else:
            def measure(delta):return float(np.linalg.norm(delta))
        initial=self.d.ctrl[self.rig.a].copy()
        limits=self.m.actuator_ctrlrange[self.rig.a]
        def extent(angles):return sign*measure(self.rig.position(angles)-reference_point)
        best=initial.copy()
        for start in (initial, np.r_[initial[0],0.,0.,0.,initial[4:]]):
            q=start.copy()
            for increment in (.55,.22,.08,.025,.008):
                for _ in range(24):
                    moved=False
                    for j in range(5):
                        best_at=q[j]
                        top=extent(q)
                        origin=q[j]
                        for delta in (-increment,increment):
                            q[j]=np.clip(origin+delta,*limits[j])
                            value=extent(q)
                            if value>top+1e-8:top,best_at=value,q[j]
                        q[j]=best_at
                        moved=moved or abs(best_at-origin)>1e-8
                    if not moved:break
            if extent(q)>extent(best):best=q.copy()
        seconds=step.get('seconds',0)
        self.drive(best,max(1,round(self.tempo*(seconds/self.m.opt.timestep if seconds else 375))))
        held=[]
        for _ in range(8):
            self.drive(best,12)
            # Physical validation after the pose has been selected and executed.
            actual_ref=self.position(ref) if ref in self.objects else reference_point
            held.append(sign*measure(self.d.site_xpos[self.rig.site]-actual_ref))
        self.extents.append(min(held)*100)

    def take_object(self,ref,point,grip=None,extra_roll=0.,clearance=0.):
        self.picking=ref
        if point[2]>self.half_height(ref)+.010:
            # Withdraw upward before sweeping sideways over an elevated target.
            clear=self.d.ctrl[self.rig.a].copy()
            clear[1]=max(self.m.actuator_ctrlrange[self.rig.a[1],0],clear[1]-.9)
            clear[5]=1.25
            self.drive(clear,100)
        # The camera provides an object reference. The candidate selects the
        # contact location, insertion depth, opening and closing setpoint.
        if grip is None:
            grip=self.params[:6] if len(self.params) in (6,8) else list(self.params[:3])+[0.,.50,None]
        reach,depth,closing,lateral,opening,roll=grip
        self.pick_roll=self.commanded_roll if self.commanded_roll is not None else roll
        if self.route_action and self.commanded_roll is None and self.grip_angle is None and not extra_roll:
            extra_roll=(0.,0.,1.4,-1.4,.7)[self.route_action]
        if extra_roll:
            current=roll if roll is not None else self.d.ctrl[self.rig.a[4]]
            wrapped=(current+extra_roll+math.pi)%(2*math.pi)-math.pi
            self.pick_roll=float(np.clip(wrapped,*self.m.actuator_ctrlrange[self.rig.a[4]]))
        radial=point[:2]-self.rig.base[:2]
        radial=radial/max(np.linalg.norm(radial),1e-8)
        target_point=point.copy()
        target_point[:2]+=radial*(reach-DEFAULT[0])+np.array([-radial[1],radial[0]])*lateral
        target_point[2]+=depth-DEFAULT[1]
        above=target_point.copy()
        above[2]=max(.075,target_point[2]+.045)+clearance
        span,rise=self.route_adjust
        above[2]+=.022*rise
        if self.route_action:
            # Transit clear of the target, then insert from the selected side.
            entry=self.route_waypoint(target_point,.039+.022*span,.025+.018*rise)
            transit=entry.copy()
            transit[2]=above[2]
            self.drive(self.grasp_angles(transit,opening),130)
            self.drive(self.grasp_angles(entry,opening),100)
        else:
            if span:
                above[:2]+=.025*span*radial
            self.drive(self.grasp_angles(above,opening),130)
        if self.scene_map is not None:self.check_passage(ref,point)
        self.drive(self.grasp_angles(target_point,opening),130)
        # Track the chosen grasp point throughout the moving jaw’s arc.
        for aperture in np.linspace(opening,closing,6)[1:]:
            self.drive(self.grasp_angles(target_point,aperture),36)
        if self.grip_angle is not None:
            self.measured_grip=math.degrees(self.d.qpos[self.rig.q[4]])
            if abs(self.measured_grip-self.grip_angle)>1.:
                raise RetryableMiss('Angle de prise non atteint à la fermeture')
        rotation=self.d.site_xmat[self.rig.site].reshape(3,3)
        if ref=='observed_object':
            # Bind a contact sensor only after closing the jaws.
            contacts=self.d.contact.geom
            touching=[]
            for pad in self.pads:
                touching.append({int(b if a==pad else a) for a,b in contacts if pad in (a,b)})
            common=touching[0] & touching[1]
            free=[g for g in common if self.m.body_dofnum[self.m.geom_bodyid[g]]==6]
            self.unknown_geom=free[0] if len(free)==1 else None
        estimate=point.copy()
        if self.in_fingers(ref):
            self.step_progress=.4
            # The jaws can push the object as they close. Opposed contacts
            # locate its center along the closing axis, using finger encoders.
            a,b=self.d.geom_xpos[list(self.pads)]
            axis=(b-a)/max(1e-8,np.linalg.norm(b-a))
            estimate+=axis*(((a+b)*.5-estimate)@axis)
        self.grasp_offset=rotation.T@(estimate-self.d.site_xpos[self.rig.site])
        target=estimate.copy();target[2]=max(.087,target_point[2]+.055)
        if self.scene_map is not None:self.check_passage(ref,point,holding=True)
        guarded_lift=self.contact_target is not None and self.contact_target==self.geom(ref)
        lift_start_z=self.position(ref)[2] if guarded_lift else None
        self.approach_carried(target)
        if not self.held(ref):raise RetryableMiss('Objet non tenu après la levée')
        if guarded_lift and self.position(ref)[2]<=lift_start_z+.003:
            raise RetryableMiss('L’objet saisi n’a pas été soulevé.')
        self.carried=ref
        self.picking=None

    def pick_visible(self,ref):
        if self.carried:raise Miss('La pince tient déjà un objet')
        if self.avoid:raise Miss('La prise générique demande une cible isolée.')
        selector={'blue_cube':'bleu','red_cube':'rouge','any_cube':'any_cube'}.get(ref)
        skipped=[]
        last_failure=None
        while True:
            if self.on_decision is not None:self.on_decision(None)
            self.stage='search'
            self.unknown_geom=None
            try:
                cloud=depth_grasp.observe(self,selector,skipped=skipped)
            except ValueError as error:
                if last_failure:
                    raise Miss(f'{last_failure} · Aucune autre cible correspondante repérée.') from error
                raise Miss(str(error)) from error
            self.stage='pick_object'
            self.targets_tried+=1
            try:
                self.take_visible(cloud,selector)
                return
            except RetryableMiss as error:
                if selector is None or self.carried:raise
                if len(skipped)+1>=MAX_VISUAL_TARGETS:
                    raise Miss(f'{error} · Aucune prise réussie sur les cibles essayées.') from error
                clock=getattr(self.rig,'clock',None)
                if clock:clock.retries+=1
                last_failure=str(error)
                skipped.append(depth_grasp.footprint_center(cloud))
                self.end_route('miss')
                self.picking=None
                self.grasp_offset=None
                self.pick_roll=None
                self.unknown_geom=None
                self.stage='retry_action'
                q=self.d.ctrl[self.rig.a].copy()
                q[5]=1.25
                self.drive(q,55)

    def take_visible(self,cloud,selector):
        try:
            center,width,opening,closing,roll,height=depth_grasp.proposal(self,cloud)
        except ValueError as error:
            if selector is None:raise Miss(str(error)) from error
            raise RetryableMiss(str(error)) from error
        self.depth_measurements=dict(width_mm=width*1000,height_mm=height*1000,
                                     opening_rad=opening,roll_rad=roll)
        self.begin_route('observed_object',center)
        if 'grasp_policy' in self.lesson:
            policy=self.lesson['grasp_policy']
            features=grasp_network.features(width,height,center,roll,self.rig)
            labels=self.lesson['grasp_labels']
            action=grasp_network.choose(policy,features,labels,self.lesson['grasp_training'],self.on_decision)
            lift,squeeze=grasp_network.ACTIONS[action]
            center[2]=np.clip(center[2]+lift*min(.005,.15*height),.008,max(.008,.8*height))
            limits=self.m.actuator_ctrlrange[self.rig.a[5]]
            closing=float(np.clip(closing-.055*squeeze,limits[0],min(opening,limits[1])))
            self.neural_grasp=dict(observation=features,action=action,labels=labels,ok=False)
            self.depth_measurements.update(contact_height_mm=float(center[2]*1000),closing_rad=closing,
                                          neural_trials=policy['count'])
        self.visual_fixes+=1
        # Evaluation after contact compares the lifted body's original location
        # to the observed target, including when two objects have the same color.
        starts=self.d.geom_xpos.copy()
        self.take_object('observed_object',center,[DEFAULT[0],DEFAULT[1],closing,0.,opening,roll])
        geom=self.geom('observed_object')
        if selector in ('bleu','rouge'):
            channel=int(np.argmax(self.m.geom_rgba[geom,:3]))
            if self.m.geom_type[geom]!=mj.mjtGeom.mjGEOM_BOX or ('rouge','vert','bleu')[channel]!=selector:
                raise RetryableMiss(f'La pince ne tient pas un cube {selector}.')
        elif selector:
            low,high=np.percentile(cloud,[1,99],axis=0)
            if np.any(starts[geom]<low-.006) or np.any(starts[geom]>high+.006):
                raise RetryableMiss('La pince a saisi un autre objet.')
        self.stage='hold_object'
        self.drive(self.d.ctrl[self.rig.a].copy(),math.ceil(1/self.m.opt.timestep),'observed_object')
        if self.neural_grasp:self.neural_grasp['ok']=True
        self.end_route('lifted')

    def execute(self,s):
        self.step_progress=0.
        op,ref,value=s['op'],s['ref'],s['value']
        self.stage={'world_forecast':'world_watch','world_push':'world_approach','pick_unknown':'search','find':'search','open':'open_jaw','close':'close_jaw','joint':'joint_move',
                    'turn':'joint_move','move':'move_hand','pick':'pick_object','raise_to':'raise_object',
                    'place':'place_object','wait':'wait_action','hold':'hold_object',
                    'reach_extreme':'goal_pose','optimize_pose':'goal_pose'}[op]
        self.frame()
        transition=max(1,round(self.tempo*(s.get('seconds',0)/self.m.opt.timestep or (130 if op=='move' else 120))))
        q=self.d.ctrl[self.rig.a].copy()
        delta=self.rig.base_rotation@(np.array(s['xyz'],dtype=float)*.01)
        if op in ('reach_extreme','optimize_pose'):
            self.optimize_pose(s)
        elif op=='find':
            self.find(ref)
        elif op in ('open','close','joint','turn'):
            if op in ('open','close'):
                i=5;q[i]=1.25 if op=='open' else self.params[2]
            else:
                if ref not in JOINTS:raise Miss('Articulation inconnue · '+ref)
                i=JOINTS.index(ref)
                q[i]=(q[i]+np.deg2rad(value)*self.amplitude if op=='turn' else np.deg2rad(value))
            lo,hi=self.m.actuator_ctrlrange[self.rig.a[i]]
            if not lo<=q[i]<=hi:raise Miss('Angle hors de la course du moteur · '+ref)
            self.drive(q,transition or 120)
            if i==4:self.commanded_roll=q[4]
            if op=='open':
                self.carried=None
                self.grasp_offset=None
            if op in ('joint','turn'):
                error=abs(self.d.qpos[self.rig.q[i]]-q[i])
                self.motion_errors.append(error/.12)
                if error>.12:raise RetryableMiss('Angle demandé non atteint')
        elif op=='move':
            if ref=='base':origin=self.rig.base
            elif ref=='hand':origin=self.d.site_xpos[self.rig.site]
            else:origin=self.find(ref)
            point=origin+delta*(self.amplitude if ref=='hand' else 1.)
            visual=uses_object_camera(s)
            if visual and ref==self.upcoming_pick and not self.carried:
                self.begin_route(ref,origin)
                if self.route_action:
                    via=self.route_waypoint(point,.040+.024*self.route_adjust[0],.045+.025*self.route_adjust[1])
                    self.drive(self.gripper_angles(via,True)[0],100)
            error,learned=self.position_gripper(point,transition,visual)
            tolerance=.005 if visual else .025
            if visual:self.last_visual_move_error_mm=1000.*error
            if learned and ref=='hand':
                # For small learned displacements the old 2.5 cm margin can exceed the whole request.
                tolerance=float(np.clip(.25*np.linalg.norm(delta)*self.amplitude,.002,.025))
            self.motion_errors.append(error/tolerance)
            if error>tolerance:raise Miss('Position de pince non atteinte')
        elif op in ('world_forecast','world_push'):
            try:world_model.run(self,op,s['xyz'])
            except ValueError as error:raise Miss(str(error)) from error
        elif op=='pick_unknown':
            self.pick_visible(ref)
        elif op=='pick':
            if self.carried:raise Miss('La pince tient déjà un objet')
            if 'motor_policy' in self.lesson:
                motor_policy.execute(self,ref,self.find(ref))
                return
            if self.scene_map is None:
                if self.grip_angle is not None and not self.route_action:
                    q[4]=math.radians(self.grip_angle)
                    self.drive(q,100)
                point=self.find(ref)
                self.begin_route(ref,point)
                self.take_object(ref,point)
            else:
                for attempt in range(2):
                    point=self.find(ref)
                    self.begin_route(ref,point)
                    with self.planning_time():
                        grip,roll,clearance=self.choose_approach(ref,point)
                    try:
                        self.take_object(ref,point,grip,roll,clearance)
                        break
                    except SceneChanged:
                        self.picking=None
                        if attempt:raise
            self.end_route('lifted')
        elif op=='raise_to':
            if not self.held(ref):raise Miss('La pince doit déjà tenir cet objet')
            point=self.carried_center()
            point[2]=value*.01
            self.approach_carried(point)
            if not self.held(ref) or abs(self.position(ref)[2]-value*.01)>.015:raise Miss('Hauteur tenue non atteinte')
            self.carried=ref
        elif op=='place':
            if not self.carried or not self.held(self.carried):raise Miss('Aucun objet tenu à déposer')
            dest=(self.rig.base.copy() if ref=='base' else self.find(ref))+delta
            if ref!='base':dest[2]+=self.half_height(ref)
            dest[2]+=self.half_height(self.carried)
            above=dest.copy();above[2]+=.045
            self.approach_carried(above);self.approach_carried(dest)
            name=self.carried
            if np.linalg.norm(dest-self.position(name))>.035:raise Miss('Destination de dépôt non atteinte')
            self.step_progress=.5
            q=self.d.ctrl[self.rig.a].copy();q[5]=1.25;self.drive(q,100);self.carried=None
            self.grasp_offset=None
            if np.linalg.norm(dest-self.position(name))>.035:raise Miss('Objet tombé hors de la destination')
            if ref!='base' and np.linalg.norm(delta)<1e-8:
                # After opening, withdraw the hand and verify sustained support.
                q=self.grasp_angles(self.pad_center(self.d)+[0.,0.,.045],1.25)
                self.drive(q,100)
                top,support=self.geom(name),self.geom(ref)
                for _ in range(25):
                    self.advance()
                    contacts=self.d.contact.geom
                    supported=any({a,b}=={top,support} for a,b in contacts)
                    touching_hand=any(top in (a,b) and (a in self.pads or b in self.pads) for a,b in contacts)
                    if not supported or touching_hand or self.position(name)[2]<=self.position(ref)[2]:
                        raise Miss('Objet déposé sans appui stable sur la cible')
        elif op in ('wait','hold'):
            n=max(1,math.ceil(value/self.m.opt.timestep))
            if op=='hold':
                self.geom(ref)
                if not self.held(ref):raise Miss('Objet non tenu au début du maintien')
                self.carried=ref
            self.drive(q,n,ref if op=='hold' else None)


def attach_routes(result,rows):
    finished=[r for r in rows if r['outcome']!='pending']
    if finished:
        result['approach_rows']=finished
        name=approach_network.NAMES[finished[-1]['action']]
        result['detail']=' · '.join(filter(None,(result.get('detail'),f'Approche · {name}')))


def run(m,rig,d,lesson,params,notify,record,on_decision=None):
    done=0
    reason=''
    episode=None
    try:
        episode=Episode(m,rig,d,lesson,params,notify,record)
        episode.on_decision=on_decision
        episode.observe_obstacles()
        clock=getattr(rig,'clock',None)
        if clock is not None:clock.approach_rows=episode.approach_rows
        for index,step in enumerate(lesson['steps']):
            if step['op']=='move' and step['ref'] in episode.approach_target_refs:
                episode.upcoming_pick=next((s['ref'] for s in lesson['steps'][index+1:] if s['op']=='pick'),None)
            while True:
                try:
                    episode.execute(step)
                    break
                except RetryableMiss:
                    episode.end_route('miss')
                    clock=getattr(rig,'clock',None)
                    if clock is None or (step['op']=='pick' and len(episode.params) in (6,8)):raise
                    clock.retries+=1
                    clock.stage='retry_action'
                    if step['op']=='pick':
                        episode.params=candidate(clock.rng,(0,episode.params[:3]))

            done+=1
    except Miss as error:
        reason=str(error)
    if episode:
        episode.end_route('miss')
        episode.frame()
    else:
        if record is not None:record.append([1,d.qpos.round(7).tolist()])
        if notify and not notify(1,budget(lesson),d.qpos[None,:].copy(),''):raise InterruptedError('Essai arrêté')
    progress=(done+(episode.step_progress if episode and reason else 0.))/len(lesson['steps'])
    if done and episode.motion_errors:
        progress-=min(.1,.05*float(np.mean(episode.motion_errors)))
    observed=episode.measurements() if episode else {}
    if episode:observed.update(episode.depth_measurements)
    if episode and episode.targets_tried:observed['grasp_targets_tried']=episode.targets_tried
    criteria=lesson.get('criteria',[])
    if criteria and observed:
        errors=[abs(observed[c['metric']]-c['target'])/max(METRICS[c['metric']][2],.12*c['target']) for c in criteria]
        quality=float(np.mean([1/(1+e) for e in errors]))
        progress=.35*progress+.65*quality
        if not reason and max(errors)>1:reason='Critères à ajuster'
        detail=' · '.join(filter(None,(reason,criteria_text(criteria,observed))))
    else:detail=reason
    if episode and episode.extents:
        extent=float(np.mean(episode.extents))
        observed['reach_cm']=extent
        if compares_reach(lesson):
            progress=extent
            observed['reach_cm']=extent*reach_sign(lesson)
            detail=f"{reach_label(lesson)} {observed['reach_cm']:.2f} cm".replace('.',',')
        else:
            progress+=.1*np.tanh(extent/30)
    result=dict(ok=not reason,score=float(progress),detail=detail,measurements=observed)
    if episode and episode.world_report.get('samples'):
        report=episode.world_report
        result['world_report']=report
        detail=f"Prévision à {report['horizon_ms']} ms · erreur moyenne {report['error_mm']:.1f} mm"
        if 'advance_mm' in report:detail+=f" · déplacement {report['advance_mm']:.1f} mm"
        result['detail']=' · '.join(filter(None,(result['detail'],detail)))
    if episode and episode.targets_tried>1:
        result['detail']=' · '.join(filter(None,[result['detail'],f'{episode.targets_tried} cibles essayées']))
    if episode and episode.motor_sample:
        result['motor_sample']=episode.motor_sample
        result['score']=episode.motor_sample['score']
        if result['ok']:
            rise=observed['held_rise_cm']
            result['detail']=f'Objet tenu · levée de {rise:.1f} cm pendant {motor_policy.HOLD*m.opt.timestep:.1f} s'
    if episode and episode.world_rows:result['world_rows']=episode.world_rows
    if episode:attach_routes(result,episode.approach_rows)
    if episode and episode.neural_grasp:result['neural_grasp']=episode.neural_grasp
    if episode and episode.measured_grip is not None:result['measured_angle']=round(episode.measured_grip,2)
    if episode and episode.obstacle_observations:
        result['obstacles_seen']={kind:bool(n) for kind,n in episode.obstacle_observations.items()}
        result['obstacle_counts']=episode.obstacle_observations
        result['plan_candidates']=episode.plan_candidates
        if episode.plan_candidates and not reason:
            result['detail']=' · '.join(filter(None,[result['detail'],'Approche vérifiée en simulation']))
    if episode and getattr(rig,'last_visual_fix',None):
        result['visual_fixes']=episode.visual_fixes
        result['vision_calibrated']=episode.calibrated_fix
        if result['vision_calibrated']:
            result['detail']=' · '.join(filter(None,[result['detail'],'Distances calibrées par la caméra']))
        if episode.last_visual_move_error_mm is not None:
            error=episode.last_visual_move_error_mm
            observed['last_visual_move_error_mm']=error
            label=f'Écart pince–cible visée {error:.1f} mm'.replace('.',',')
            result['detail']=' · '.join(filter(None,[result['detail'],label]))
        free_grasp.add_visual_fix(result, getattr(rig, 'last_visual_fix', None))
    if episode and episode.motor_model is not None:
        result['learned_moves']=episode.learned_moves
        result['fallback_moves']=episode.fallback_moves
        labels=[result['detail']]
        if episode.learned_moves:labels.append('Modèle du corps utilisé')
        if episode.fallback_moves:labels.append('Hors couverture du modèle · commande classique')
        result['detail']=' · '.join(filter(None,labels))
    if compares_reach(lesson):result['measured']=not reason and bool(episode and episode.extents)
    return result
