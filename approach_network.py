"""Contextual neural policy for the gripper's approach in object-relative coordinates."""
import numpy as np

NAMES = ('Par le haut', 'Depuis la base', 'Par la gauche', 'Par la droite', 'Depuis le côté opposé')
INPUTS = ('Distance à la base', 'Hauteur de la cible', 'Taille de la cible', 'Encombrement au-dessus',
          'Côté base', 'Côté gauche', 'Côté droit', 'Côté opposé')
# Radial/lateral unit vectors in the local frame of the observed target.
DIRECTIONS = np.array([[0,0],[-1,0],[0,1],[0,-1],[1,0]], dtype=float)


def enabled(lesson):
    return any(s['op'] in ('pick','pick_unknown') for s in (lesson or {}).get('steps',()))


def axes(base, point):
    radial=point[:2]-base[:2]
    radial=radial/max(np.linalg.norm(radial),1e-8)
    return np.array([radial,[-radial[1],radial[0]]])


def features(base, point, half, cloud):
    relative=cloud-point
    local=relative[:,:2]@axes(base,point).T
    dist=np.linalg.norm(local,axis=1)
    above=(dist<half*1.25) & (relative[:,2]>half+.004)
    overhead=float(np.clip(np.sum(above)/18,0,1))
    near=(dist>half*1.35+.002) & (dist<.095) & (relative[:,2]>-half+.001)
    sides=[]
    for direction in DIRECTIONS[1:]:
        sector=near & (local@direction>.71*dist)
        sides.append(float(np.max(1-dist[sector]/.10)) if np.any(sector) else 0.)
    return np.clip([np.linalg.norm(point[:2]-base[:2])/.32,point[2]/.12,half/.04,
                    overhead,*sides],0,1.5).tolist()


def blank():
    rng=np.random.default_rng(8149)
    return dict(count=0,w=rng.normal(0,.45,(len(INPUTS),24)).tolist(),b=[0.]*24,
                v=np.zeros((24,len(NAMES))).tolist(),c=[0.]*len(NAMES),examples=[])


def parameters(model):
    return [np.asarray(model[k],dtype=float) for k in ('w','b','v','c')]


def choose(model,x,training,blocked=()):
    w,b,v,c=parameters(model)
    hidden=np.tanh(np.asarray(x)@w+b)
    predictions=1/(1+np.exp(-np.clip(hidden@v+c,-40,40)))
    score=predictions.copy()
    if training:
        # Explore routes with little evidence in this geometry. Across restarts,
        # avoid routes that recently collided in a similar wrist observation.
        visits=np.zeros(len(NAMES))
        unsuccessful=[]
        for row in model['examples']:
            distance=np.mean((np.asarray(row['x'])-x)**2)
            visits[row['action']]+=np.exp(-24*distance)
            if distance<.025:
                if row['outcome']!='lifted':unsuccessful.append(row['action'])
                elif row['outcome']=='lifted':unsuccessful.clear()
        score+=.14/np.sqrt(1+visits)
        # Keep the most recent exclusions when every route has been tried.
        recent=list(dict.fromkeys(reversed([*unsuccessful,*blocked])))[:len(NAMES)-1]
        score[recent]=-np.inf
    action=int(np.argmax(score))
    return dict(action=action,layers=(list(x),hidden.tolist(),predictions.tolist()))


def waypoint_adjustment(model,x,action,training):
    # Reuse a successful waypoint nearby. If a direction failed before,
    # explore the clearance and stand-off within that family of paths.
    nearby=[]
    for row in model['examples']:
        if row['action']==action:
            distance=float(np.mean((np.asarray(row['x'])-x)**2))
            if distance<.05:nearby.append((distance,row))
    successes=[(distance,row) for distance,row in nearby if row['outcome']=='lifted']
    best=min(successes,key=lambda pair:pair[0])[1].get('adjust',[0.,0.]) if successes else [0.,0.]
    if not training or not nearby or nearby[-1][1]['outcome']=='lifted':return list(best)
    n=len(nearby)
    # Low-discrepancy samples cover the local two-dimensional search space.
    shift=[2*((n*f)%1)-1 for f in (.61803398875,.41421356237)]
    return np.clip(np.asarray(best)+shift,-1.,1.).tolist()


def learn(model,rows):
    for row in rows:
        x=np.asarray(row['x'])
        if (x.shape!=(len(INPUTS),) or not np.isfinite(x).all() or type(row['action']) is not int
            or not 0<=row['action']<len(NAMES) or row['outcome'] not in ('lifted','collision','miss')):
            raise ValueError('Observation de trajet invalide.')
    history=(model['examples']+rows)[-128:]
    batch=history+rows*min(8,len(history))
    x=np.array([r['x'] for r in batch])
    a=np.array([r['action'] for r in batch])
    reward=np.array([{'lifted':1.,'collision':0.,'miss':.25}[r['outcome']] for r in batch])
    w,b,v,c=parameters(model)
    for _ in range(14):
        h=np.tanh(x@w+b)
        estimated=1/(1+np.exp(-np.clip(h@v+c,-40,40)))
        gradient=np.zeros_like(estimated)
        gradient[np.arange(len(x)),a]=(estimated[np.arange(len(x)),a]-reward)/len(x)
        back=(gradient@v.T)*(1-h*h)
        v-=.15*h.T@gradient
        c-=.15*gradient.sum(axis=0)
        w-=.15*x.T@back
        b-=.15*back.sum(axis=0)
    return dict(count=model['count']+len(rows),examples=history,w=w.tolist(),b=b.tolist(),v=v.tolist(),c=c.tolist())
