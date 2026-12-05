"""An action-conditioned forward model of image features in the SO-101 wrist camera."""
from contextlib import nullcontext
import math
from entrainement import trajectory_model as trajectory

import mujoco as mj
import numpy as np

from entrainement.wrist_vision import HEIGHT, WIDTH, component_boxes


VERSION = 1
HORIZON = 32
RAMP = 12
LOOK_AWAY_MOVES = 5
AXES = (0, 1, 3)  # pan, shoulder lift, wrist flexion
INPUTS = 4 + len(AXES) * 7
MAX_DELTA = .17
MAX_HIDDEN_STEPS = 640
# Five camera-moving joints × (constant, horizontal location, vertical location).
GAP_INPUTS = 15
GAP_RIDGE = 2.
# Different regions furnish fitting, qualification, and independent reporting data.
CHECK_XY = ((.179, -.049), (.213, .062), (.247, -.023), (.231, -.067),
            (.172, .039), (.206, -.017), (.24, .047), (.259, -.041))
SELECT_XY = ((.183, .024), (.216, -.048), (.234, .069), (.254, -.008))


def blank():
    return dict(version=VERSION, trials=0, samples=0, directions=[0]*6,
                gram=np.zeros((INPUTS, INPUTS)).tolist(), cross=np.zeros((INPUTS, 3)).tolist(),
                checks=[], weights=[], bounds=[], support=[], qualified_px=None)


def _weights(memory):
    if not isinstance(memory,dict) or memory.get('version') != VERSION:
        return None
    try:
        weights=np.asarray(memory.get('weights'), dtype=float)
        bounds=np.asarray(memory.get('support'), dtype=float)
    except (ValueError,TypeError):
        return None
    if (weights.shape==(INPUTS,3) and np.isfinite(weights).all() and bounds.shape==(2,5)
            and np.isfinite(bounds).all() and np.all(bounds[0]<=bounds[1])):
        return weights
    return None


def ready(memory):
    return _weights(memory) is not None


def snapshot(memory):
    visual = ready(memory)
    gap = _gap_stats(memory)
    gains=trajectory.weights(memory)
    if not visual and gap is None and gains is None:
        return None
    result = {'version': VERSION}
    if gains is not None:result['trajectory']={'weights':gains.tolist()}
    if visual:
        result.update({k: np.asarray(memory[k]).tolist() for k in ('weights', 'support')})
    if gap is not None:
        gram, cross, count, squared_error = gap
        result['gap'] = dict(gram=gram.tolist(), cross=cross.tolist(), samples=count,
                             squared_error=squared_error)
    return result


def observe(rgb,kind,*,clipped=False):
    """Return the visible silhouette centroid and square root of its area, in pixels."""
    red,green,blue=np.asarray(rgb,dtype=np.int16).transpose(2,0,1)
    if kind=='bleu':
        mask=(blue>45)&(10*blue>16*red)&(10*blue>14*green)
    elif kind=='balle':
        mask=(red>45)&(red>2*green)&(red>3*blue)&(green>1.25*blue+2)
    elif kind=='rouge':
        mask=(red>45)&(red>2*green)&(red>2*blue)&(green<=1.25*blue+2)
    elif kind=='cylindre':
        mask=(green>45)&(green>1.5*red)&(green>1.5*blue)
    else:
        return None
    boxes=component_boxes(mask,clipped=clipped)
    if len(boxes)!=1:return None
    l,t,r,b=np.floor(boxes[0]+.5).astype(int)
    y,x=np.nonzero(mask[t:b,l:r]);area=len(x)
    if area<24:return None
    if clipped:
        i=np.argmin((x-x.mean())**2+(y-y.mean())**2)
        return np.array([l+x[i],t+y[i],math.sqrt(area)])
    return np.array([l+x.mean(),t+y.mean(),math.sqrt(area)])


def _features(obs,q,delta):
    # A local visual Jacobian depends on the landmark's image location and the
    # arm posture. Its coefficients, direction and magnitude are learned together.
    u=(obs[0]-(WIDTH-1)/2)/(WIDTH/2)
    v=(obs[1]-(HEIGHT-1)/2)/(HEIGHT/2)
    size=obs[2]/24.-1.
    features=np.array([1.,u,v,size,q[1]+.85,q[2]-.95,q[3]-.95])
    return np.r_[features[:4],np.outer(delta[list(AXES)]/.10,features).ravel()]


def _valid_observation(obs):
    return (obs.shape==(3,) and np.isfinite(obs).all() and 0<=obs[0]<WIDTH and
            0<=obs[1]<HEIGHT and 0<obs[2]<=math.sqrt(WIDTH*HEIGHT))


def _valid_action(q,delta):
    return (q.shape==(6,) and delta.shape==(6,) and np.isfinite(q).all() and
            np.isfinite(delta).all() and np.max(np.abs(q))<4 and
            np.max(np.abs(delta))<=MAX_DELTA and np.max(np.abs(delta[[2,4,5]]))<1e-5)


def predict(memory,observation,q,delta):
    weights=_weights(memory)
    if weights is None or observation is None:return None
    obs,q,delta=map(lambda a:np.asarray(a,dtype=float),(observation,q,delta))
    if not _valid_observation(obs) or not _valid_action(q,delta):return None
    bounds=np.asarray(memory['support'])
    pose_and_size=np.r_[q[1:5],obs[2]]
    margin=np.array([.18,.18,.18,.18,max(3.,.20*bounds[1,4])])
    if np.any(pose_and_size<bounds[0]-margin) or np.any(pose_and_size>bounds[1]+margin):return None
    return obs+_features(obs,q,delta)@weights


def _gap_stats(memory):
    """Optional extension to v1 brains. Old brains start with no reappearances."""
    if not isinstance(memory, dict) or memory.get('version') != VERSION:
        return None
    state = memory.get('gap')
    if not isinstance(state, dict):
        return None
    try:
        gram = np.asarray(state['gram'], dtype=float)
        cross = np.asarray(state['cross'], dtype=float)
        count = int(state['samples'])
        squared_error = float(state['squared_error'])
    except (TypeError, ValueError, OverflowError, KeyError):
        return None
    if (gram.shape != (GAP_INPUTS, GAP_INPUTS) or cross.shape != (GAP_INPUTS, 2)
            or not np.isfinite(gram).all() or not np.isfinite(cross).all()
            or count <= 0 or not math.isfinite(squared_error) or squared_error < 0):
        return None
    return gram, cross, count, squared_error


def _gap_features(obs, start_q, end_q):
    location = [1., (2 * obs[0] + 1) / WIDTH - 1., (2 * obs[1] + 1) / HEIGHT - 1.]
    return np.outer((end_q[:5] - start_q[:5]) / .15, location).ravel()


def _encoder_pose(q):
    return q.shape == (6,) and np.isfinite(q).all() and np.max(np.abs(q)) < 4.


class TargetBelief:
    """Working memory for ONE target in ONE scene, in wrist-image coordinates.

    The last sighting is the sole anchor. Never feed an imagined pixel back as an
    observation. Encoder displacement accounts for the camera's own movement.
    No simulation object pose, depth, contact or spectator image is used.
    """

    def __init__(self, memory):
        self.memory = memory
        self.visual_weights = _weights(memory)
        self.source = 'visual' if self.visual_weights is not None else 'last_seen'
        self.gap_weights = None
        self.prior_gain = np.eye(GAP_INPUTS)
        self.rms = 0.
        stats = _gap_stats(memory)
        if stats is not None:
            gram, cross, count, squared_error = stats
            # Use the visible model as a prior only in directions for which
            # there is little independent evidence from actual reappearances.
            solution = np.linalg.solve(gram + GAP_RIDGE * np.eye(GAP_INPUTS),
                                       np.column_stack((cross, GAP_RIDGE * np.eye(GAP_INPUTS))))
            self.gap_weights = solution[:, :2]
            self.prior_gain = solution[:, 2:]
            self.rms = math.sqrt(squared_error / count)
            self.source = 'gap'
        self.last_observation = self.last_q = self.last_step = None
        self.gains=trajectory.weights(memory)
        self.velocities=[]
        self._time = None
        self._missing = False
        self._radius = 0.
        self._prior = np.zeros((GAP_INPUTS, 2))
        self._visual_supported = False

    def _anchor(self, obs, q, step):
        self.last_observation, self.last_q, self.last_step = obs.copy(), q.copy(), step
        self._prior.fill(0.)
        # A visible model predicts short camera motions on three axes. Use its
        # local derivatives, excluding the intercept (no drift for a static camera).
        self._visual_supported = self.visual_weights is not None and predict(self.memory, obs, q, np.zeros(6)) is not None
        if self._visual_supported:
            neutral = _features(obs, q, np.zeros(6))
            for axis in AXES:
                delta = np.zeros(6)
                delta[axis] = .15
                self._prior[3 * axis] = ((_features(obs, q, delta) - neutral) @ self.visual_weights)[:2]
        self._missing = False
        self._radius = 0.

    def drift(self, elapsed):
        if len(self.velocities)<2 or self.gains is None:return np.zeros(2)
        speed=self.gains[0]*self.velocities[-1]+self.gains[1]*self.velocities[-2]
        return speed*min(max(0,elapsed),4*trajectory.INTERVAL)

    def estimate(self, q, step):
        """Return (approximate xy, search radius in pixels); xy may be off-screen."""
        if self.last_step is None or not 0 <= step - self.last_step <= MAX_HIDDEN_STEPS:
            return None, None
        q = np.asarray(q, dtype=float)
        if not _encoder_pose(q):
            return None, None
        x = _gap_features(self.last_observation, self.last_q, q)
        prior_x = x @ self.prior_gain
        center = self.last_observation[:2] + prior_x @ self._prior
        if self.gap_weights is not None:
            center += x @ self.gap_weights
        # This is a search radius, not a probability bound. Unseen motion,
        # unfamiliar camera movements and observed return errors widen the search.
        unfamiliar = math.sqrt(max(0., float(prior_x @ x)))
        unsupported = x.copy()
        if self._visual_supported:
            unsupported.reshape(5, 3)[list(AXES)] = 0.
        unknown_motion = math.sqrt(max(0., float(unsupported @ self.prior_gain @ unsupported)))
        age = step - self.last_step
        radius = max(self._radius, 2. + self.rms + .07 * age + 3. * unfamiliar + 14. * unknown_motion)
        return center+self.drift(age), radius

    def update(self, observation, q, step):
        """Record one wrist reading and optionally return a real gap training row."""
        q = np.asarray(q, dtype=float)
        obs = None if observation is None else np.asarray(observation, dtype=float)
        if self._time is not None and step < self._time:
            raise ValueError('Les vues de la pince doivent être dans l’ordre chronologique.')
        self._time = step
        xy, radius = self.estimate(q, step)
        age = int(step - self.last_step) if self.last_step is not None else 0
        event = dict(predicted_center_px=None if xy is None else xy.tolist(),
                     uncertainty_px=radius, hidden_steps=age if self._missing else 0)
        if obs is None or not _valid_observation(obs) or not _encoder_pose(q):
            self._missing = self.last_step is not None
            event['hidden_steps'] = age
            if radius is not None:
                self._radius = radius
            return event
        if self._missing and xy is not None and age > 0:
            error = float(np.linalg.norm(obs[:2] - xy))
            event.update(gap_error_px=error,
                         gap_baseline_px=float(np.linalg.norm(obs[:2] - self.last_observation[:2])),
                         gap_row=dict(kind='reappearance', before=self.last_observation.tolist(),
                                      start_q=self.last_q.tolist(), end_q=q.tolist(),
                                      after=obs.tolist(), steps=age, predicted=xy.tolist()))
        if self._missing or age>4*trajectory.INTERVAL:
            self.velocities.clear()
        elif xy is not None and age>0:
            # Remove estimated camera motion before attributing motion to the object.
            camera_only=xy-self.drift(age)
            velocity=(obs[:2]-camera_only)/age
            if np.linalg.norm(velocity)<1.6:
                self.velocities=(self.velocities+[velocity])[-2:]
            else:self.velocities.clear()
        self._anchor(obs, q, step)
        return event


def _learn_gaps(memory, transitions):
    previous = _gap_stats(memory)
    if previous is None:
        gram, cross = np.zeros((GAP_INPUTS, GAP_INPUTS)), np.zeros((GAP_INPUTS, 2))
        count, squared_error = 0, 0.
    else:
        gram, cross, count, squared_error = previous
        gram, cross = gram.copy(), cross.copy()
    initial = count
    coverage = None
    if initial >= 6:
        coverage = np.linalg.solve(gram + GAP_RIDGE * np.eye(GAP_INPUTS), GAP_RIDGE * np.eye(GAP_INPUTS))
        tolerance = max(8., min(24., 2. * math.sqrt(squared_error / count)))
    for row in transitions:
        if not isinstance(row, dict) or row.get('kind') != 'reappearance':
            continue
        try:
            before, start_q, end_q, after, predicted = (
                np.asarray(row[k], dtype=float) for k in ('before', 'start_q', 'end_q', 'after', 'predicted'))
            steps = int(row['steps'])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (not _valid_observation(before) or not _valid_observation(after)
                or not _encoder_pose(start_q) or not _encoder_pose(end_q)
                or predicted.shape != (2,) or not np.isfinite(predicted).all()
                or not 0 < steps <= MAX_HIDDEN_STEPS):
            continue
        x = _gap_features(before, start_q, end_q)
        error = min(float(np.linalg.norm(after[:2] - predicted)), math.hypot(WIDTH, HEIGHT))
        weight = 1.
        if coverage is not None and error > tolerance and x @ coverage @ x < .5 * (x @ x):
            # A user can move the object off-camera. The observation remains the
            # new anchor; cap its influence on well-practised camera kinematics.
            weight = tolerance / error
        gram += weight * np.outer(x, x)
        cross += weight * np.outer(x, after[:2] - before[:2])
        squared_error += error ** 2
        count += 1
    if count > initial:
        return dict(gram=gram.tolist(), cross=cross.tolist(), samples=count, squared_error=squared_error)
    return None


def goal_cost(observation,goal):
    diff=np.asarray(observation)-np.asarray(goal)
    return float(np.linalg.norm(diff[np.isfinite(goal)]))


def _overlap(a,b):
    # Equivalent disks in image space. A cost for overlap does not determine contact.
    return max(0.,(a[2]+b[2])/math.sqrt(math.pi)-np.linalg.norm(a[:2]-b[:2]))


def choose(memory,observation,q,deltas,goal,obstacles=(),drift=None):
    """Score alternative motor commands using their learned visual consequences."""
    if observation is None:return None
    obs=np.asarray(observation,dtype=float);goal=np.asarray(goal,dtype=float)
    if goal.shape!=(3,) or not np.isfinite(goal).any():return None
    best=None
    for command in deltas:
        delta=np.asarray(command,dtype=float)
        point=predict(memory,obs,q,delta)
        if point is not None and drift is not None:point[:2]+=drift
        if point is None or not _valid_observation(point):continue
        cost=goal_cost(point,goal)
        for other in obstacles:
            if other is None:continue
            predicted_other=predict(memory,other,q,delta)
            if predicted_other is not None:
                cost+=2.*max(0.,_overlap(point,predicted_other)-_overlap(obs,other))
        if best is None or cost<best[0]:best=(cost,delta.copy(),point)
    if best is None or best[0]>=goal_cost(obs,goal)-.15:return None
    return best[1:]


def _examples(transitions):
    for row in transitions:
        if isinstance(row, dict):
            continue
        try:
            obs,q,delta,after=(np.asarray(a,dtype=float) for a in row)
        except (ValueError,TypeError):continue
        if not (_valid_observation(obs) and _valid_observation(after) and _valid_action(q,delta)):continue
        yield obs,q,delta,after


def _errors(transitions,weights):
    errors=[]
    for obs,q,delta,after in _examples(transitions):
        change=after-obs
        residual=change-_features(obs,q,delta)@weights
        errors.append([np.linalg.norm(residual[:2]),np.linalg.norm(change[:2]),abs(residual[2]),abs(change[2])])
    return np.asarray(errors).reshape(-1,4)


def update_transitions(memory,transitions):
    """Accumulate real before/action/after samples. Gate any replacement weights on unseen poses."""
    if not isinstance(memory,dict) or memory.get('version')!=VERSION:
        raise ValueError('Mémoire prédictive incompatible.')
    transitions = list(transitions)
    gap = _learn_gaps(memory, transitions)
    gram=np.array(memory['gram'],dtype=float);cross=np.array(memory['cross'],dtype=float)
    counts=np.array(memory['directions'],dtype=int);n=0
    bounds=np.array(memory['bounds'],dtype=float)
    for obs,q,delta,after in _examples(transitions):
        x=_features(obs,q,delta)
        gram+=np.outer(x,x)
        cross+=np.outer(x,after-obs)
        active=delta[list(AXES)]
        counts[0::2]+=active<-.035
        counts[1::2]+=active>.035
        point=np.r_[q[1:5],obs[2]]
        if not bounds.size:bounds=np.stack((point,point))
        else:
            bounds[0]=np.minimum(bounds[0],point)
            bounds[1]=np.maximum(bounds[1],point)
        n+=1
    if n==0:return dict(memory,gap=gap) if gap is not None else None
    updated=dict(memory,gram=gram.tolist(),cross=cross.tolist(),samples=memory['samples']+n,
                 directions=counts.tolist(),bounds=bounds.tolist())
    if gap is not None:
        updated['gap'] = gap
    if updated['samples']>=24 and np.min(counts)>=2 and len(memory['checks'])>=12:
        weights=np.linalg.solve(gram+.08*np.eye(INPUTS),cross)
        errors=_errors(memory['checks'],weights)
        if len(errors)>=12:
            center,baseline,scale,static_scale=errors.mean(axis=0)
            previous=memory.get('qualified_px')
            if center<.80*baseline and scale<max(static_scale,.55) and (previous is None or center<=previous):
                updated.update(weights=weights.tolist(),qualified_px=float(center),support=bounds.tolist())
    return updated


def _renderer(m,renderer):
    return nullcontext(renderer) if renderer is not None else mj.Renderer(m,height=HEIGHT,width=WIDTH)


def _observations(rr,d,rig,kinds):
    rr.update_scene(d,camera=rig.camera)
    image=rr.render()
    return {kind:observe(image,kind) for kind in kinds}


def _move(m,rig,d,q,delta,notify=None,offset=0,total=HORIZON,stage=''):
    for step in range(1,HORIZON+1):
        d.ctrl[rig.a]=q+delta*min(1.,step/RAMP)
        mj.mj_step(m,d)
        if step%8==0 and notify and not notify(offset+step,total,d.qpos[None,:].copy(),stage):
            raise InterruptedError('Apprentissage prédictif arrêté')
    mj.mj_forward(m,d)


def _fixture(m,rig,d,xy,rng,tilt):
    """Position the training landmarks. Only the renderer consumes their resulting positions."""
    from entrainement.physics import HOME,place_cube,reset
    reset(m,d,'solo')
    ball=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'ball')
    # Keep both targets separated on the table and generally inside the initial FOV.
    angle=-math.atan2(xy[1],xy[0]-.039)
    q=HOME.copy();q[0]=angle+rng.uniform(-.17,.17)
    q[1]+=tilt;q[2]-=tilt*.5;q[3]+=rng.uniform(-.13,.13)
    d.ctrl[rig.a]=q;d.qpos[rig.q]=q
    place_cube(m,d,xy)
    cube_addr=m.jnt_qposadr[m.body('blue_cube').jntadr[0]]
    yaw=rng.uniform(-.78,.78)*.5
    d.qpos[cube_addr+3:cube_addr+7]=[math.cos(yaw),0.,0.,math.sin(yaw)]
    kinds=['bleu']
    if ball>=0:
        addr=m.jnt_qposadr[m.body_jntadr[ball]]
        side=rng.choice((-1.,1.))
        d.qpos[addr:addr+2]=xy+np.array([.008,side*.046])
        kinds.append('balle')
    for _ in range(30):mj.mj_step(m,d)
    mj.mj_forward(m,d)
    return kinds


def _actions(distance):
    result=[]
    for axis in AXES:
        for sign in (-1,1):
            action=np.zeros(6);action[axis]=sign*distance;result.append(action)
    return result


def _checks(m,rig,rr,positions,seed,cancelled):
    d=mj.MjData(m);branch=mj.MjData(m)
    rng=np.random.default_rng(seed)
    rows=[];scenes=[];attempts=0
    for index,xy in enumerate(positions):
        kinds=_fixture(m,rig,d,np.array(xy),rng,(-.10,.03,.095,-.025)[index%4])
        before=_observations(rr,d,rig,kinds);q=d.qpos[rig.q].copy()
        by_object={kind:[] for kind in kinds}
        for delta in _actions(.09):
            if cancelled and cancelled():raise InterruptedError('Évaluation arrêtée')
            mj.mj_copyData(branch,m,d)
            _move(m,rig,branch,q,delta)
            after=_observations(rr,branch,rig,kinds)
            for kind in kinds:
                attempts+=1
                if before[kind] is not None and after[kind] is not None:
                    row=[a.tolist() for a in (before[kind],q,delta,after[kind])]
                    rows.append(row)
                if before[kind] is not None:by_object[kind].append((delta,after[kind]))
        scenes.extend((before[kind],q,by_object[kind]) for kind in kinds if by_object[kind])
    return rows,scenes,attempts


def _look_away(m,rig,d,rr,kinds,memory,rng,offset=0,notify=None,cancelled=None):
    """Turn a real wrist-camera view away and back. Only RGB and encoders enter each belief."""
    origin=d.qpos[rig.q].copy()
    limits=m.actuator_ctrlrange[rig.a]
    sign=rng.choice((-1,1))
    angle=rng.uniform(1.05,1.4)
    if not limits[0,0]<origin[0]+sign*angle<limits[0,1]:sign=-sign
    away=origin.copy()
    away[0]+=sign*angle
    returning=origin.copy()
    returning[0]+=rng.uniform(-.13,.13)
    returning[1]+=rng.uniform(-.09,.09)
    waypoints=(origin+.55*(away-origin),away,away,
               returning+rng.uniform(.22,.48)*(away-returning),returning)
    total=offset+len(waypoints)*HORIZON
    interval=int(rng.choice((16,32)))
    beliefs={kind:TargetBelief(memory) for kind in kinds}
    for kind,observation in _observations(rr,d,rig,kinds).items():
        beliefs[kind].update(observation,origin,offset)
    gaps=[];errors=[];stage={}

    def sample(step,total_steps,positions,unused):
        nonlocal stage
        if cancelled and cancelled():raise InterruptedError('Évaluation arrêtée')
        if (step-offset)%interval==0:
            observations=_observations(rr,d,rig,kinds)
            q=d.qpos[rig.q].copy()
            stage={}
            for kind,belief in beliefs.items():
                observation=observations[kind]
                event=belief.update(observation,q,step)
                if event.get('gap_row') is not None:
                    gaps.append(event['gap_row'])
                    if event.get('gap_error_px') is not None:
                        errors.append((event['gap_error_px'],event['gap_baseline_px']))
                if observation is None and event.get('hidden_steps',0)>0:
                    if not stage:
                        stage=dict(kind=kind,hidden=True,predicted_center_px=event.get('predicted_center_px'),
                                   uncertainty_px=event.get('uncertainty_px'))
        return notify(step,total_steps,positions,stage) if notify else True

    for i,waypoint in enumerate(waypoints):
        q=d.qpos[rig.q].copy()
        _move(m,rig,d,q,np.clip(waypoint,limits[:,0],limits[:,1])-q,
              sample,offset+i*HORIZON,total)
    return gaps,errors


def explore(m,rig,d,memory,notify=None,renderer=None):
    episode=memory['trials'];rng=np.random.default_rng([14781,episode]);excluded=np.array(CHECK_XY+SELECT_XY)
    while True:
        xy=rng.uniform((.159,-.095),(.263,.095))
        if np.min(np.linalg.norm(excluded-xy,axis=1))>.009:break
    actions=_actions(rng.uniform(.065,.14));rng.shuffle(actions)
    actions.extend((rng.uniform(-.08,.08,6)*[1,1,0,1,0,0],np.zeros(6)))
    rows=[];last={}
    with _renderer(m,renderer) as rr:
        if not memory['checks']:
            checks,_,_=_checks(m,rig,rr,SELECT_XY,9021,None)
            memory=dict(memory,checks=checks)
        kinds=_fixture(m,rig,d,xy,rng,rng.uniform(-.14,.12));before=_observations(rr,d,rig,kinds)
        for i,delta in enumerate(actions):
            q=d.qpos[rig.q].copy()
            estimates={kind:predict(memory,before[kind],q,delta) for kind in kinds}
            watched=next((kind for kind in kinds if estimates[kind] is not None), None)
            stage=''
            if watched:
                p=estimates[watched]
                stage=dict(predicted_center_px=p[:2].tolist(),predicted_size_px=float(p[2]),kind=watched)
            _move(m,rig,d,q,delta,notify,i*HORIZON,(len(actions)+LOOK_AWAY_MOVES)*HORIZON,stage)
            after=_observations(rr,d,rig,kinds)
            for kind in kinds:
                if before[kind] is None or after[kind] is None:continue
                row=[obs.tolist() for obs in (before[kind],q,delta,after[kind])];rows.append(row)
                if kind==watched:
                    estimate=estimates[kind]
                    last=dict(predicted_center_px=estimate[:2].tolist(),observed_center_px=after[kind][:2].tolist(),
                              predicted_size_px=float(estimate[2]),observed_size_px=float(after[kind][2]),kind=kind)
            before=after
        gaps,gap_errors=_look_away(m,rig,d,rr,kinds,memory,rng,len(actions)*HORIZON,notify)
        offset=(len(actions)+LOOK_AWAY_MOVES)*HORIZON
        movement,_,_=trajectory.sequence(m,rig,d,rr,observe,[2711,episode],episode,trajectory.weights(memory),notify,offset)

    old=_weights(memory)
    errors=_errors(rows,old) if old is not None else np.empty((0,4))
    updated=update_transitions(memory,rows+gaps) or dict(memory);updated=trajectory.fit(updated,movement);updated['trials']=episode+1
    baseline=np.mean([np.linalg.norm(np.array(r[3][:2])-r[0][:2]) for r in rows]) if rows else None
    return updated,dict(ok=bool(rows or gaps),measurements=dict(samples=len(rows),baseline_px=baseline,
                       reappearances=len(gaps),gap_error_px=gap_errors[-1][0] if gap_errors else None,
                       prediction_px=float(errors[:,0].mean()) if len(errors) else None,**last))


def evaluate(memory,m=None,renderer=None,cancelled=None):
    from entrainement.physics import load,Rig
    if m is None:m=load('objects')
    rig=Rig(m)
    with _renderer(m,renderer) as rr:
        rows,scenes,attempts=_checks(m,rig,rr,CHECK_XY,14807,cancelled)
        rng=np.random.default_rng(31241);d=mj.MjData(m)
        gap_errors=[];reappearances=0
        for xy in CHECK_XY:
            kinds=_fixture(m,rig,d,np.array(xy),rng,rng.uniform(-.1,.1))
            gaps,errors=_look_away(m,rig,d,rr,kinds,memory,rng,cancelled=cancelled)
            gap_errors.extend(errors);reappearances+=len(gaps)
        motion_errors=[];static_errors=[]
        for i in range(8):
            _,errors,baseline=trajectory.sequence(m,rig,d,rr,observe,[98011,i],i,trajectory.weights(memory),cancelled=cancelled)
            motion_errors.extend(errors);static_errors.extend(baseline)
    weights=_weights(memory)
    if weights is not None:
        rows=[row for row in rows if predict(memory,row[0],row[1],row[2]) is not None]
    base=np.array([np.linalg.norm(np.array(row[3][:2])-row[0][:2]) for row in rows])
    result=dict(samples=len(rows),total=attempts,prediction_px=None,baseline_px=float(base.mean()) if len(base) else None,
                scale_error_px=None,decisions=0,improved=0,abstained=0,ready=False,
                motion_error=float(np.mean(motion_errors)) if motion_errors else None,
                motion_baseline=float(np.mean(static_errors)) if static_errors else None,
                reappearances=reappearances,gap_predictions=len(gap_errors),
                gap_error_px=float(np.mean([e[0] for e in gap_errors])) if gap_errors else None,
                gap_baseline_px=float(np.mean([e[1] for e in gap_errors])) if gap_errors else None)
    if weights is None or not rows:return result
    errors=_errors(rows,weights)
    result.update(prediction_px=float(errors[:,0].mean()),scale_error_px=float(errors[:,2].mean()),
                  ready=bool(errors[:,0].mean()<errors[:,1].mean()))
    goal=np.array([(WIDTH-1)/2,(HEIGHT-1)/2,np.nan])
    for before,q,options in scenes:
        choice=choose(memory,before,q,[delta for delta,_ in options],goal)
        result['decisions']+=1
        if choice is None:
            result['abstained']+=1
            continue
        after=next(after for delta,after in options if np.array_equal(delta,choice[0]))
        if after is not None and goal_cost(after,goal)<goal_cost(before,goal):result['improved']+=1
    return result
