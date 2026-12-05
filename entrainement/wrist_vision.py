"""Localize known objects in 3D from calibrated RGB wrist-camera views."""
from itertools import product
import time

import mujoco as mj
import numpy as np

HEIGHT, WIDTH = 144, 192
# The known cube is 28 mm tall. Its visible silhouette includes the top and sides.
CORNERS = np.asarray(list(product((-.014,.014),(-.014,.014),(0.,.028))))
# Pan targets and travel times in simulation steps, independent of cube placement.
SWEEP = ((0., 32), (.65, 90), (1.55, 110), (-1.55, 360))
VIEW_ANGLES = np.array([-.85,.95,.95,0.])
VIEW_STEPS = 112
HIGH_VIEW = np.array([-1.65,.90,.95,0.])
WIDE_PAN_STEPS = 400
PAN_STEPS = sum(steps for _,steps in SWEEP) + VIEW_STEPS + WIDE_PAN_STEPS
CONFIRM_STEPS = 64
CONFIRM_OFFSETS = ((.24,.05),(-.24,-.05),(.12,.17),(-.12,-.17),(.35,-.10),(-.35,.10))
PREDICTIVE_MOVES = 5
RECALL_MOVES = 3
# Leave enough room to sweep again and confirm a fresh fix after a disappearance.
MAX_SCAN = 2*(VIEW_STEPS + PAN_STEPS + len(CONFIRM_OFFSETS)*CONFIRM_STEPS) + (PREDICTIVE_MOVES+RECALL_MOVES)*32
MIN_BASELINE = .012
MIN_ANGLE = 7.
MAX_DISAGREEMENT = .0025


def color_bounds(rgb, color, *, clipped=False):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    channel, a, b = (blue,red,green) if color=='bleu' else (red,blue,green)
    mask = (channel > 45) & (10*channel > 16*a) & (10*channel > 14*b)
    if color=='rouge':mask &= green<=1.25*blue+2
    return mask,component_boxes(mask,clipped=clipped)


def component_boxes(mask, *, clipped=False):
    # Label contiguous runs row by row. Disconnected robot parts of the same
    # color must not enlarge the bounding box of an object on the table.
    parent = []
    boxes = []
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prior = []
    for y in np.flatnonzero(mask.any(axis=1)):
        if not prior or y != prior_y+1:prior = []
        edges = np.flatnonzero(np.diff(mask[y].astype(np.int8),prepend=0,append=0))
        runs = []
        for lo, end in edges.reshape(-1,2):
            hi = end-1
            idx = len(parent)
            parent.append(idx)
            boxes.append((lo,y,hi,y,end-lo))
            for a,b,neighbor in prior:
                if a <= hi+1 and b >= lo-1:
                    parent[root(neighbor)] = idx
            runs.append((lo,hi,idx))
        prior,prior_y = runs,y
    components = {}
    for idx,(left,top,right,bottom,area) in enumerate(boxes):
        key = root(idx)
        if key in components:
            x,y,r,b,n = components[key]
            components[key] = (min(x,left),min(y,top),max(r,right),max(b,bottom),area+n)
        else:components[key] = (left,top,right,bottom,area)
    h,w = mask.shape
    return [np.array([x-.5,y-.5,r+.5,b+.5]) for x,y,r,b,n in components.values()
            if n>=22 and (clipped or (x>1 and y>1 and r<w-2 and b<h-2))]


def wrist_image(renderer,data,camera):
    renderer.update_scene(data,camera=camera)
    return renderer.render()


def estimate(renderer, model, data, camera, calibration=None, rgb=None):
    if rgb is None:rgb=wrist_image(renderer,data,camera)
    if calibration is not None:
        from entrainement.vision_calibration import correct
        observation=blue_observation(renderer,model,data,camera,rgb)
        if observation is not None:
            adjusted=correct(calibration,model,data,camera,*observation)
            return observation[0] if adjusted is None else adjusted
    targets=locate(rgb,model,data,camera,'bleu',renderer)
    return targets[0] if len(targets)==1 else None


def blue_observation(renderer,model,data,camera,rgb=None):
    """Same geometric detector as locate, with the RGB silhouette's measured centroid."""
    if rgb is None:rgb=wrist_image(renderer,data,camera)
    mask,boxes=color_bounds(rgb,'bleu')
    other=color_bounds(rgb,'rouge')
    matches=[]
    for box in boxes:
        fit=cube_component_pose(rgb,box,mask,other,model,data,camera)
        if fit is None:continue
        point,yaw=fit
        x,y,r,b=np.floor(box+.5).astype(int)
        yy,xx=np.nonzero(mask[y:b,x:r])
        if xx.size:matches.append((point,np.array((x+xx.mean(),y+yy.mean())),yaw))
    return matches[0] if len(matches)==1 else None


def occluding_colors(rgb,mask,box):
    channels=rgb.astype(np.int16)
    colored=(channels.max(axis=2)>45)&(np.ptp(channels,axis=2)>40)&~mask
    x,y,r,b=np.floor(box).astype(int)
    return colored if colored[max(0,y-1):b+3,max(0,x-1):r+3].any() else None


def cube_component_pose(rgb,box,mask,other,model,data,camera):
    stack=stacked_cube_pose(box,mask,other,model,data,camera)
    if stack is not None:return stack
    return fit_cube_pose(box,mask,model,data,camera,occluding_colors(rgb,mask,box))


def depth_image(renderer):
    renderer.enable_depth_rendering()
    try:return renderer.render()
    finally:renderer.disable_depth_rendering()


def cube_from_faces(box,mask,depth,model,data,camera):
    """Fit the known upright cube from visible face planes, including clipped faces."""
    x,y,r,b=np.floor(box+.5).astype(int)
    patch=mask[y:b,x:r]
    if min(patch.shape)<3:return None
    cam=model.camera(camera)
    focal=HEIGHT/(2*np.tan(np.deg2rad(cam.fovy[0])/2))
    yy,xx=np.indices(patch.shape)
    rays=np.stack(((xx+x-(WIDTH-1)/2)/focal,((HEIGHT-1)/2-yy-y)/focal,-np.ones_like(xx)),axis=-1)
    origin=data.cam_xpos[cam.id]
    points=(rays*depth[y:b,x:r,None])@data.cam_xmat[cam.id].reshape(3,3).T+origin
    interior=patch[1:-1,1:-1]&patch[:-2,1:-1]&patch[2:,1:-1]&patch[1:-1,:-2]&patch[1:-1,2:]
    if interior.sum()<12:return None
    normals=np.cross(points[1:-1,2:]-points[1:-1,:-2],points[2:,1:-1]-points[:-2,1:-1])[interior]
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    sides=normals[np.abs(normals[:,2])<.10]
    if len(sides)<6:return None
    angles=np.arctan2(sides[:,1],sides[:,0])
    direction=np.mean(np.exp(4j*angles))
    if abs(direction)<.95:return None
    axes=yaw_rotation(np.angle(direction)/4)
    flat=points[patch]@axes
    samples=points[1:-1,1:-1][interior]@axes
    normals=normals@axes
    estimate=[]
    for axis in range(3):
        face=np.abs(normals[:,axis])>.995
        lo,hi=np.percentile(flat[:,axis],[1,99])
        if hi-lo>.030:return None
        if face.sum()>=6:
            values=samples[face,axis]
            plane=np.median(values)
            if np.percentile(np.abs(values-plane),90)>.0015:return None
            estimate.append(plane-.014*np.sign((origin@axes)[axis]-plane))
        elif hi-lo>=.025:
            estimate.append((lo+hi)*.5)
        else:return None
    if np.percentile(np.max(np.abs(flat-estimate),axis=1),95)>.0155:return None
    return np.asarray(estimate)@axes.T


def locate(rgb,model,data,camera,color,renderer=None):
    mask,boxes=color_bounds(rgb,color,clipped=renderer is not None)
    other=color_bounds(rgb,'rouge' if color=='bleu' else 'bleu')
    points=[]
    depth=None
    for box in boxes:
        x,y,r,b=box
        if x>1 and y>1 and r<WIDTH-2 and b<HEIGHT-2:
            fit=cube_component_pose(rgb,box,mask,other,model,data,camera)
            if fit is not None:
                points.append(fit[0])
                continue
        if renderer is not None:
            if depth is None:depth=depth_image(renderer)
            point=cube_from_faces(box,mask,depth,model,data,camera)
            if point is not None:points.append(point)
    return points


def yaw_rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


# A silhouette edge defines a plane through the optical centre. At a tangent,
# the support of the known shape in that plane gives a linear equation for
# the object's translation. All three translation coordinates are unknown.
_OUTLINE_ANGLES = np.arange(24) * (2*np.pi/24)
_OUTLINE_DIRS = np.column_stack((np.cos(_OUTLINE_ANGLES),np.sin(_OUTLINE_ANGLES)))
_CUBE = CORNERS - [0.,0.,.014]
_YAWS = np.deg2rad([0.,-7.5,7.5,-15.,15.,-22.5,22.5,-30.,30.,-37.5,37.5,45.])
_CIRCLE = np.arange(48) * (2*np.pi/48)
_CYLINDER = np.column_stack((np.tile(.015*np.cos(_CIRCLE),2),
                             np.tile(.015*np.sin(_CIRCLE),2),np.repeat([-.022,.022],48)))


class Silhouette:
    def __init__(self,box,mask,model,data,camera):
        self.left,self.top,right,bottom = (box+[.5,.5,.5,.5]).astype(int)
        self.mask = mask[self.top:bottom,self.left:right]
        yy,xx=np.indices(self.mask.shape)
        cam=model.camera(camera)
        self.origin=data.cam_xpos[cam.id]
        self.rotation=data.cam_xmat[cam.id].reshape(3,3)
        self.focal=HEIGHT/(2*np.tan(np.deg2rad(cam.fovy[0])/2))
        u=xx+self.left-(WIDTH-1)/2
        v=yy+self.top-(HEIGHT-1)/2
        self.rays=np.stack((u/self.focal,-v/self.focal,-np.ones_like(u)),axis=-1)@self.rotation.T
        self.eye_direction=-self.rays[self.mask].mean(axis=0)
        uv=np.column_stack((u[self.mask],v[self.mask]))
        self.edges=(uv@_OUTLINE_DIRS.T).max(axis=0)+.45
        self.planes=np.column_stack((_OUTLINE_DIRS[:,0]*self.focal,-_OUTLINE_DIRS[:,1]*self.focal,self.edges))@self.rotation.T
        self.inverse=np.linalg.pinv(self.planes)

    def locate(self,vertices):
        support=(vertices@self.planes.T).max(axis=0)
        relative=-self.inverse@support
        camera_points=(vertices+relative)@self.rotation
        depth=-camera_points[:,2]
        if depth.min()<=.005:return None
        uv=camera_points[:,:2]*[self.focal,-self.focal]/depth[:,None]
        predicted_edges=(uv@_OUTLINE_DIRS.T).max(axis=0)
        error=np.sqrt(np.mean((predicted_edges-self.edges)**2))
        if error>.95:return None
        return relative,error,predicted_edges


def ray_box_entry(origin,directions,half_size):
    with np.errstate(divide='ignore',invalid='ignore'):
        a=(-half_size-origin)/directions
        b=(half_size-origin)/directions
    near=np.minimum(a,b)
    entry=near.max(axis=-1)
    hit=np.maximum(a,b).min(axis=-1)>=np.maximum(0.,entry)
    return np.where(hit,entry,np.inf),near.argmax(axis=-1)


def offset_stack_pose(observed,box,mask,neighbour,other_mask,model,data,camera):
    # The upper cube supplies its own visual height. Match the lower cube in
    # the horizontal contact plane, allowing the two cube centres to differ.
    y,x=observed.top,observed.left
    h,w=observed.mask.shape
    best=None
    for target_on_top in (True,False):
        top_box,top_mask=(box,mask) if target_on_top else (neighbour,other_mask)
        fit=fit_cube_pose(top_box,top_mask,model,data,camera)
        if fit is None:continue
        upper,yaw=fit
        axes=yaw_rotation(yaw)
        rays=observed.rays@axes
        eye=(observed.origin-upper)@axes
        upper_entry,_=ray_box_entry(eye,rays,.014)
        top=top_mask[y:y+h,x:x+w]
        bottom=(other_mask if target_on_top else mask)[y:y+h,x:x+w]
        shift=np.zeros(2)
        score=0.
        for spacing in (.005,.0025,.00125):
            previous=shift.copy()
            for dx,dy in product((-spacing,0.,spacing),repeat=2):
                offset=previous+[dx,dy]
                local=eye-np.r_[offset,-.028]@axes
                lower_entry,_=ray_box_entry(local,rays,.014)
                a,b=upper_entry<lower_entry,lower_entry<upper_entry
                match=min(np.count_nonzero(a&top)/max(1,np.count_nonzero(a|top)),
                          np.count_nonzero(b&bottom)/max(1,np.count_nonzero(b|bottom)))
                if match>score:score,shift=match,offset
        if score>=.83 and (best is None or score>best[0]):
            center=upper if target_on_top else upper+np.r_[shift,-.028]
            best=(score,center,yaw)
    return best


def stacked_cube_pose(box,mask,other,model,data,camera):
    # Test the joint outline only where two coloured components actually meet.
    # Both visible colour regions must agree with the predicted front surfaces.
    other_mask,boxes=other
    for neighbour in boxes:
        if np.any(np.maximum(box[:2],neighbour[:2])-np.minimum(box[2:],neighbour[2:])>2):continue
        region=np.r_[np.minimum(box[:2],neighbour[:2]),np.maximum(box[2:],neighbour[2:])]
        observed=Silhouette(region,mask|other_mask,model,data,camera)
        y,x=observed.top,observed.left
        h,w=observed.mask.shape
        target=mask[y:y+h,x:x+w]
        other_pixels=other_mask[y:y+h,x:x+w]
        best=None
        for yaw in _YAWS:
            axes=yaw_rotation(yaw)
            fit=observed.locate((_CUBE*[1,1,2])@axes.T)
            if fit is None:continue
            relative,error,_=fit
            rays=observed.rays@axes
            origin=-relative@axes
            lower,_=ray_box_entry(origin+[0,0,.014],rays,.014)
            upper,_=ray_box_entry(origin-[0,0,.014],rays,.014)
            for predicted,second,z in ((lower<upper,upper<lower,-.014),(upper<lower,lower<upper,.014)):
                overlap=min(np.count_nonzero(predicted&target)/max(1,np.count_nonzero(predicted|target)),
                            np.count_nonzero(second&other_pixels)/max(1,np.count_nonzero(second|other_pixels)))
                if overlap<.80:continue
                cost=error+2*(1-overlap)
                if best is None or cost<best[0]:best=(cost,observed.origin+relative+[0,0,z],yaw,overlap)
        if best is not None and best[3]>=.94:return best[1:3]
        shifted=offset_stack_pose(observed,box,mask,neighbour,other_mask,model,data,camera)
        if shifted is not None and (best is None or shifted[0]>best[3]+.025):return shifted[1:]
        if best is not None:return best[1:3]
    return None


def fit_cube_pose(bounds,mask,model,data,camera,occluder=None):
    observed=Silhouette(bounds,mask,model,data,camera)
    best=None
    for yaw in _YAWS:
        axes=yaw_rotation(yaw)
        vertices=_CUBE@axes.T
        eye=observed.eye_direction@axes
        facing=np.any(_CUBE[:,:2]*eye[:2]>0,axis=1)
        for covered in ((False,True) if occluder is not None else (False,)):
            fit=observed.locate(vertices[facing] if covered else vertices)
            if fit is None:continue
            relative,error,_=fit
            origin=-relative@axes
            directions=observed.rays@axes
            entry,face=ray_box_entry(origin,directions,.014)
            shape=np.isfinite(entry)
            if covered:
                shape &= face!=2
                # Require the missing face to be explained by another object.
                top_vertices=vertices[_CUBE[:,2]>0]
                view=(relative+top_vertices)@observed.rotation
                uv=(view[:,:2]*[observed.focal,-observed.focal]/-view[:,2,None]).mean(axis=0)
                x,y=np.rint(uv+[(WIDTH-1)/2,(HEIGHT-1)/2]).astype(int)
                if not (0<=x<WIDTH and 0<=y<HEIGHT and occluder[y,x]):continue
            union=np.count_nonzero(shape|observed.mask)
            overlap=np.count_nonzero(shape&observed.mask)/max(1,union)
            if overlap<.86:continue
            cost=error+2*(1-overlap)
            if best is None or cost<best[0]:best=(cost,observed.origin+relative,yaw)
    return best[1:] if best is not None else None


def sweep(rig):
    direction=rig.coaching.get('search')
    if direction=='left':return tuple((-angle,n) for angle,n in SWEEP)
    if direction=='front':return ((0.,96),(.65,74),(1.55,94),(-1.55,328))
    if rig.coaching.get('procedure') and not direction:return ((.32,32),*SWEEP[1:])
    return SWEEP


def combine_views(observations):
    """Fuse distinct wrist-camera viewpoints on a stationary tabletop target (metres)."""
    report=dict(views=0,angle_deg=None,baseline_mm=None,spread_mm=None,
                observations=len(observations),confirmed=False,disagreement=False)
    if not observations:return None,report
    origins,points=np.asarray(observations,dtype=float).transpose(1,0,2)
    rays=points-origins
    distances=np.linalg.norm(rays,axis=1)
    if not np.isfinite(rays).all() or np.any(distances<.001):return None,report
    rays=rays/distances[:,None]
    angles=np.rad2deg(np.arccos(np.clip(rays@rays.T,-1.,1.)))
    baselines=np.linalg.norm(origins[:,None]-origins[None,:],axis=2)
    gaps=np.linalg.norm(points[:,None]-points[None,:],axis=2)
    independent=(baselines>=.006)&(angles>=2.5)
    groups={}
    for seed in range(len(points)):
        # Complete-link consensus: every selected estimate must agree with
        # every other one. A chain of incompatible observations cannot vote.
        nearby=[seed]
        for i in np.argsort(gaps[seed]):
            if gaps[seed,i]>MAX_DISAGREEMENT:break
            if i!=seed and np.all(gaps[i,nearby]<=MAX_DISAGREEMENT):nearby.append(i)
        indices=np.asarray(nearby)
        area=np.ix_(indices,indices)
        scores=np.where(independent[area],angles[area],-1.)
        a,b=np.unravel_index(np.argmax(scores),scores.shape)
        selected=[int(indices[a]),int(indices[b])] if scores[a,b]>=0 else [seed]
        # Even 100 frames from one fixed camera contribute only one vote.
        for _ in nearby:
            candidates=[i for i in nearby if np.all(independent[i,selected])]
            if not candidates:break
            selected.append(max(candidates,key=lambda i:angles[i,selected].min()))
        key=tuple(sorted(selected))
        if key in groups:continue
        region=np.ix_(selected,selected)
        wide_enough=baselines[region]>=MIN_BASELINE
        widest=np.where(wide_enough,angles[region],-1.) if wide_enough.any() else angles[region]
        ai,bi=np.unravel_index(np.argmax(widest),widest.shape)
        angle=float(widest[ai,bi])
        baseline=float(baselines[selected[ai],selected[bi]])
        center=np.median(points[selected],axis=0)
        groups[key]=(len(selected),angle,baseline,float(gaps[region].max()),center)
    ranked=sorted(groups.values(),key=lambda g:(g[0],g[1],-g[3]),reverse=True)
    count,angle,baseline,spread,center=ranked[0]
    tied=any(n==count and np.linalg.norm(other-center)>MAX_DISAGREEMENT
             for n,_,_,_,other in ranked[1:])
    confirmed=count>=2 and baseline>=MIN_BASELINE and angle>=MIN_ANGLE and not tied
    if count>=2:
        report.update(angle_deg=angle,baseline_mm=1000.*baseline,spread_mm=1000.*spread)
    report.update(views=count,confirmed=confirmed,disagreement=bool(tied and independent.any()))
    return (center if confirmed else None),report


def camera_path(data,segments):
    for motors,goal,duration in segments:
        initial=data.ctrl[motors].copy()
        for i in range(1,duration+1):
            data.ctrl[motors]=initial+(goal-initial)*i/duration
            yield True


def confirmation_path(model,rig,data,point,holding=False,route=0):
    # Re-aim around the *observed* location from the other side, then change
    # height if the cube falls behind a finger or the estimates disagree.
    xy=rig.xy(point)-[.0388353,0.]
    pan=-np.arctan2(xy[1],xy[0])
    side=1. if data.qpos[rig.q[0]]<=pan else -1.
    motors=rig.a[:5]
    low,high=model.actuator_ctrlrange[motors].T
    observation_angles=data.ctrl[motors[1:]].copy()
    if route in (2,3):side=1. if route==2 else -1.
    for offset,tilt in CONFIRM_OFFSETS:
        if route:tilt+=(0.,-.12,-.06,-.06,.08)[route]
        angles=np.r_[pan+side*offset,observation_angles]
        if holding:tilt*=.25
        angles[1]+=tilt
        angles[2]-=tilt
        yield motors,np.clip(angles,low,high),CONFIRM_STEPS


def predictive_path(renderer,model,rig,data,kind,report,belief=None):
    """Choose and execute one visual action at a time; each next choice uses fresh pixels."""
    from entrainement import visual_dynamics as dynamics
    memory=rig.predictive_model
    low,high=model.actuator_ctrlrange[rig.a].T
    alternatives=[]
    for axis in dynamics.AXES:
        for size in (-.11,-.055,.055,.11):
            delta=np.zeros(len(rig.a))
            delta[axis]=size
            alternatives.append(delta)
    # Coupled commands can bring the wrist closer while preserving its view.
    for pair in ((0,1),(0,3),(1,3)):
        for signs in product((-.07,.07),repeat=2):
            delta=np.zeros(len(rig.a))
            delta[list(pair)]=signs
            alternatives.append(delta)
    alternatives=np.asarray(alternatives)
    error_sum=0.
    goal=None
    for _ in range(PREDICTIVE_MOVES):
        renderer.update_scene(data,camera=rig.camera)
        rgb=renderer.render()
        obs=dynamics.observe(rgb,kind)
        if obs is None:
            report['fallback']='Cible non isolée dans l’image'
            return
        if goal is None:
            # Centre the object and enlarge its apparent size for a closer view.
            goal=np.array([(WIDTH-1)*.5,(HEIGHT-1)*.5,min(HEIGHT*.48,obs[2]*1.3)])
            report['initial_goal_px']=float(dynamics.goal_cost(obs,goal))
            report['goal']=goal.tolist()
            report['first_observation']=obs.tolist()
        current_cost=float(dynamics.goal_cost(obs,goal))
        report['final_goal_px']=current_cost
        if current_cost<=3.:return
        q=data.qpos[rig.q].copy()
        candidates=alternatives[np.all((q+alternatives>=low)&(q+alternatives<=high),axis=1)]
        obstacles=[]
        for other in getattr(rig,'predictive_avoid_kinds',()):
            if other==kind:continue
            seen=dynamics.observe(rgb,other)
            if seen is not None:obstacles.append(seen)
        choice=dynamics.choose(memory,obs,q,candidates,goal,obstacles=obstacles,
                               drift=belief.drift(dynamics.HORIZON) if belief is not None else None)
        if choice is None:
            report['fallback']='Aucun mouvement prédit utile dans la zone apprise'
            return
        delta,predicted=map(np.asarray,choice)
        if dynamics.goal_cost(predicted,goal)>=current_cost-.15:
            return
        if np.max(np.abs(delta))<1e-6:return
        report['decisions']+=1
        report['actions'].append(delta.tolist())
        report['visible_obstacles']=max(report['visible_obstacles'],len(obstacles))
        for i in range(dynamics.HORIZON):
            data.ctrl[rig.a]=q+delta*min(1.,(i+1)/dynamics.RAMP)
            yield True
        mj.mj_forward(model,data)
        renderer.update_scene(data,camera=rig.camera)
        actual=dynamics.observe(renderer.render(),kind)
        if actual is None:
            report['fallback']='Cible perdue après le déplacement'
            return
        report['reobservations']+=1
        error=float(np.linalg.norm(actual[:2]-predicted[:2]))
        error_sum+=error
        report['mean_error_px']=error_sum/report['reobservations']
        report['final_goal_px']=float(dynamics.goal_cost(actual,goal))
        report['last_observation']=actual.tolist()
        if error>max(9.,.5*np.linalg.norm(predicted[:2]-obs[:2])+4.):
            # An independently moved target is a new observation, not a training
            # label for the preceding motor command. Let the next choice replan.
            report['surprises']+=1
            if report['surprises']>=2:
                report['fallback']='Observations trop éloignées des prédictions'
                return
            continue
        transitions=getattr(rig,'predictive_transitions',None)
        if transitions is not None and len(transitions)<24:
            transitions.append([obs.tolist(),q.tolist(),delta.tolist(),actual.tolist()])


def search_path(model,rig,data,holding):
    segments=[]
    angles=VIEW_ANGLES
    retry=getattr(getattr(rig,'clock',None),'retries',0)
    if retry:
        angles=VIEW_ANGLES.copy()
        tilt=(.20,-.20,.32,-.32)[(retry-1)%4]
        angles[0]+=tilt
        angles[1]-=tilt*.5
    if not holding and np.max(np.abs(data.qpos[rig.q[1:5]]-angles))>(.08 if retry else .18):
        segments.append((rig.a[1:5],angles,VIEW_STEPS))
    pan=data.ctrl[rig.a[0]]
    for angle,n in sweep(rig):
        if holding:n=max(n,int(np.ceil(abs(angle-pan)/.012)))
        segments.append(([rig.a[0]],np.array([angle]),n))
        pan=angle
    if not holding:
        # Keep searching above the normal work surface when the first pass misses.
        low,high=model.actuator_ctrlrange[rig.a[0]]
        first,last=(low,high) if pan<0 else (high,low)
        segments.append((rig.a[:5],np.r_[first,HIGH_VIEW],VIEW_STEPS))
        segments.append(([rig.a[0]],np.array([last]),WIDE_PAN_STEPS))
    yield from camera_path(data,segments)


def memory_path(model,rig,data,belief,holding,report):
    """Aim the camera using the estimated image position, then widen the search."""
    from entrainement.visual_dynamics import AXES,HORIZON,MAX_HIDDEN_STEPS
    axes=(0,) if holding else AXES
    motors=rig.a[list(axes)]
    low,high=model.actuator_ctrlrange[motors].T
    center=np.array([(WIDTH-1)*.5,(HEIGHT-1)*.5])
    for _ in range(RECALL_MOVES):
        q=data.qpos[rig.q].copy()
        tick=round(data.time/model.opt.timestep)
        if tick+HORIZON-belief.last_step>MAX_HIDDEN_STEPS:break
        target=belief.last_q[list(axes)]
        back=np.clip(target-q[list(axes)],-.13,.13)
        offsets=[back]
        for axis in range(len(axes)):
            for sign in (-1,1):
                turn=np.zeros(len(axes))
                turn[axis]=sign*.11
                offsets.append(turn)
        best=None
        for offset in offsets:
            trial=q.copy()
            trial[list(axes)]=np.clip(q[list(axes)]+offset,low,high)
            image,radius=belief.estimate(trial,tick+HORIZON)
            if image is None or radius>=min(WIDTH,HEIGHT)*.45:continue
            cost=np.linalg.norm(np.asarray(image)[:2]-center)+radius
            if best is None or cost<best[0]:best=(cost,trial[list(axes)])
        if best is None:
            # An old or imprecise memory can suggest a viewpoint, never a grasp.
            if max(abs(back))<.015:break
            aim=np.clip(q[list(axes)]+back,low,high)
        else:
            aim=best[1]
            report['predicted_moves']+=1
        yield from camera_path(data,[(motors,aim,HORIZON)])
    yield from search_path(model,rig,data,holding)


def track_pixels(rig,belief,pixels,q,tick):
    event=belief.update(pixels,q,tick)
    rows=getattr(rig,'predictive_transitions',None)
    if event.get('gap_row') is not None and rows is not None and len(rows)<24:
        rows.append(event['gap_row'])
    return event


def surface_view_path(renderer,model,rig,data,pixels,holding):
    """Use a visible surface only to choose a viewpoint, never as the grasp pose."""
    u,v=pixels[:2]
    depth=depth_image(renderer)
    cam=model.camera(rig.camera)
    focal=HEIGHT/(2*np.tan(np.deg2rad(cam.fovy[0])/2))
    z=depth[round(v),round(u)]
    if .015<z<.65:
        ray=np.array([(u-(WIDTH-1)/2)/focal,((HEIGHT-1)/2-v)/focal,-1.])
        surface=data.cam_xpos[cam.id]+data.cam_xmat[cam.id].reshape(3,3)@(ray*z)
        if not holding:
            # Give an occluded stack clearance before sweeping the wrist sideways.
            motors=rig.a[1:5]
            yield from camera_path(data,[(motors,HIGH_VIEW,VIEW_STEPS)])
        yield from camera_path(data,confirmation_path(model,rig,data,surface,holding))
    yield from search_path(model,rig,data,holding)


def scan(model, rig, data, observe=None, pace=True, calibration=None, advance=None,kind='bleu',holding=False,beliefs=None,route_view=None):
    """Acquire a tabletop object, then move the wrist camera to confirm its center."""
    from entrainement import visual_dynamics as dynamics
    commands=[]
    start=time.monotonic()
    path=search_path(model,rig,data,holding)
    belief=None
    if getattr(rig,'predictive_model',None) is not None:
        if beliefs is None:beliefs={}
        if kind not in beliefs:beliefs[kind]=dynamics.TargetBelief(rig.predictive_model)
        belief=beliefs[kind]
    recall=dict(searches=0,predicted_moves=0,reacquisitions=0)
    remembering=False
    unseen_frames=0
    views=[]
    point,rig.last_visual_fix=combine_views(views)
    rig.last_visual_fix['kind']=kind
    first_step=None
    last_seen=-1
    cam=model.camera(rig.camera).id
    prediction=None
    predicting=False
    last_target=None
    surface_seen=False
    checked_surface=False
    route=0

    def follow_target():
        nonlocal predicting
        if predicting:
            yield from predictive_path(renderer,model,rig,data,kind,prediction,belief)
            predicting=False
        yield from camera_path(data,confirmation_path(model,rig,data,last_target,holding,route))

    def frame(stage):
        if observe:
            if not observe(len(commands),data.qpos.copy(),stage):
                raise InterruptedError('Recherche arrêtée')
            if pace:time.sleep(max(0,start+len(commands)*model.opt.timestep-time.monotonic()))

    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        # Read the current view before the first motor command.
        for step in range(MAX_SCAN+1):
            if step:
                if not next(path,False):break
                commands.append(data.ctrl.copy())
                if advance is None:mj.mj_step(model,data)
                else:advance()
            if step%8:continue
            mj.mj_forward(model,data)
            rgb=wrist_image(renderer,data,rig.camera)
            target=estimate_kind(renderer,model,data,rig,kind,calibration,rgb)
            if target is None:
                pixels=dynamics.observe(rgb,kind,clipped=True)
                if pixels is not None:
                    surface_seen=True
                    rig.last_visual_fix['surface_seen']=True
                    if not checked_surface and first_step is None and not remembering:
                        checked_surface=True
                        path=surface_view_path(renderer,model,rig,data,pixels,holding)
            if belief is not None:
                pixels=dynamics.observe(rgb,kind)
                event=track_pixels(rig,belief,pixels,data.qpos[rig.q],round(data.time/model.opt.timestep))
                unseen_frames=unseen_frames+1 if pixels is None else 0
                if event.get('gap_error_px') is not None:
                    recall['last_error_px']=float(event['gap_error_px'])
                if pixels is None and belief.last_q is not None:
                    recall['estimated_center_px']=event['predicted_center_px']
                    recall['uncertainty_px']=event['uncertainty_px']
                    if (event['predicted_center_px'] is not None and not remembering
                            and unseen_frames>=2 and recall['searches']<2):
                        remembering=True
                        predicting=False
                        first_step=None
                        last_seen=-1
                        point=None
                        views.clear()
                        rig.last_visual_fix=combine_views(views)[1]
                        rig.last_visual_fix['kind']=kind
                        recall['searches']+=1
                        path=memory_path(model,rig,data,belief,holding,recall)
            if target is not None:
                # If an object has moved since the last sighting, collect support
                # for its new position instead of voting with obsolete frames.
                if last_target is not None and np.linalg.norm(target-last_target)>.009:
                    views.clear()
                    last_seen=-1
                last_target=target
                views.append((data.cam_xpos[cam].copy(),target))
                point,rig.last_visual_fix=combine_views(views)
                rig.last_visual_fix['kind']=kind
                if point is not None and np.linalg.norm(target-point)<=MAX_DISAGREEMENT:
                    last_seen=step
                if first_step is None:
                    if route_view:route=route_view(renderer,target)
                    first_step=step
                    if remembering:
                        remembering=False
                        recall['reacquisitions']+=1
                    elif belief is not None:
                        predicting=not holding
                        prediction=dict(decisions=0,reobservations=0,actions=[],visible_obstacles=0,surprises=0,
                                        fallback='Objet déjà tenu' if holding else '')
                    path=follow_target()
                if recall['searches']:rig.last_visual_fix['recall']=recall
                if prediction is not None:rig.last_visual_fix['prediction']=prediction
                elapsed=step-first_step
                if not predicting and point is not None and last_seen==step and elapsed>=CONFIRM_STEPS:
                    if rig.last_visual_fix['views']>=3 or elapsed>=3*CONFIRM_STEPS:
                        frame('found')
                        return point,np.asarray(commands)
            if step and step%16==0:
                frame('recall_target' if remembering else 'predict_move' if predicting else 'confirm_view' if first_step is not None else 'search')
    # A formerly visible target may have left or moved. Never grasp a stale fix.
    if point is not None and last_seen==len(commands):
        frame('found')
        return point,np.asarray(commands)
    rig.last_visual_fix['surface_seen']=surface_seen
    rig.last_visual_fix['confirmed']=False
    if recall['searches']:rig.last_visual_fix['recall']=recall
    frame('missing')
    return None,np.asarray(commands)

def tabletop_crops(frames,camera_poses,model,rig,seen,checkpoint=None):
    """Match unexplained image regions by parallax across wrist views."""
    background=np.median(frames,axis=0).astype(np.int16)
    focal=HEIGHT/(2*np.tan(np.deg2rad(model.camera(rig.camera).fovy[0])/2))
    known=[point for group in seen.values() for point in group]
    features=[]
    for index,(frame,(origin,rotation)) in enumerate(zip(frames,camera_poses)):
        if checkpoint and index%4==0:checkpoint()
        difference=frame.astype(np.int16)-background
        mask=(np.ptp(difference,axis=2)>48)|(np.max(np.abs(difference),axis=2)>90)
        for bounds in component_boxes(mask):
            x,y,r,b=(bounds+[.5,.5,-.5,-.5]).astype(int)
            width,height=r-x+1,b-y+1
            if min(width,height)<5 or max(width,height)>72 or min(width,height)/max(width,height)<.30:continue
            u,v=(x+r)/2,(y+b)/2
            ray=rotation@[(u-(WIDTH-1)/2)/focal,((HEIGHT-1)/2-v)/focal,-1.]
            ray/=np.linalg.norm(ray)
            # A known silhouette can dominate the same region from some views.
            if any((p-origin)@ray>0 and np.linalg.norm(np.cross(p-origin,ray))<.025 for p in known):continue
            crop=frame[max(0,y-4):b+5,max(0,x-4):r+5].copy()
            color=np.median(frame[y:b+1,x:r+1][mask[y:b+1,x:r+1]],axis=0)
            features.append((index,origin,ray,color,crop))
    if len(features)<4:return []
    indices=np.array([row[0] for row in features])
    origins=np.array([row[1] for row in features])
    rays=np.array([row[2] for row in features])
    colors=np.array([row[3] for row in features])
    used=set()
    crops=[]
    for i,(_,origin,ray,color,_) in enumerate(features):
        if checkpoint and i%8==0:checkpoint()
        if i in used:continue
        similar=np.linalg.norm(colors-color,axis=1)<65
        angles=rays@ray
        candidates=np.flatnonzero(similar & (indices>indices[i]+2) & (angles<.99) & (angles>.5))
        best=[]
        for j in candidates:
            offset=origins[j]-origin
            distance=(offset@ray-angles[j]*(offset@rays[j]))/(1-angles[j]**2)
            if distance<=0:continue
            world=origin+distance*ray
            delta=world-origins
            along=np.sum(delta*rays,axis=1)
            residual=np.linalg.norm(delta-along[:,None]*rays,axis=1)
            matches=np.flatnonzero(similar & (along>0) & (residual<along*4/focal))
            if len(np.unique(indices[matches]))<4 or j not in matches:continue
            if any(np.linalg.norm(world-p)<.03 for p in known):continue
            if not used.intersection(matches) and len(matches)>len(best):best=matches
        if len(best):
            used.update(best)
            crop=max((features[j][-1] for j in best),key=lambda c:min(c.shape[:2]))
            crops.append(crop)
    return crops


def survey_cylinders(rgb,model,data,camera):
    """Fit the editor cylinder to green RGB components in three dimensions."""
    red,green,blue=rgb.astype(np.int16).transpose(2,0,1)
    mask=(green>45)&(green>1.5*red)&(green>1.5*blue)
    boxes=component_boxes(mask)
    if not boxes:return []
    found=[]
    for box in boxes:
        observed=Silhouette(box,mask,model,data,camera)
        fit=observed.locate(_CYLINDER)
        if fit is None:continue
        relative,_,edges=fit
        yy,xx=np.indices(observed.mask.shape)
        uv=np.stack((xx+observed.left-(WIDTH-1)/2,yy+observed.top-(HEIGHT-1)/2),axis=-1)
        shape=np.all(uv@_OUTLINE_DIRS.T<=edges,axis=-1)
        if np.count_nonzero(shape&observed.mask)>=.90*np.count_nonzero(shape|observed.mask):
            found.append(observed.origin+relative)
    return found


def catalog_kind(attributes):
    kinds={('box','bleu'):'bleu',('box','rouge'):'rouge',
           ('sphere','rouge'):'balle',('cylinder','vert'):'cylindre'}
    return kinds.get((attributes.get('shape'),attributes.get('color')))


def estimate_kind(renderer,model,data,rig,kind,calibration=None,rgb=None):
    """Localize a uniquely recognized object using only this wrist RGB image."""
    if kind=='bleu':
        return estimate(renderer,model,data,rig.camera,calibration,rgb)
    if rgb is None:rgb=wrist_image(renderer,data,rig.camera)
    if kind=='balle':
        from entrainement.ball_grasp import visible_ball
        return visible_ball(rgb,model,data,rig)
    if kind=='rouge':
        matches=locate(rgb,model,data,rig.camera,'rouge',renderer)
    elif kind=='cylindre':
        matches=survey_cylinders(rgb,model,data,rig.camera)
    else:
        raise ValueError('Forme ou couleur non reconnue par la caméra à la pince.')
    return matches[0] if len(matches)==1 else None


def survey(model, rig, source, include_crops=False,*,catalog=None,checkpoint=None):
    """Photograph the current scene from calibrated wrist poses in a sensor copy.
    Object poses stay fixed at the command-time snapshot throughout the scan.
    """
    from entrainement.ball_grasp import visible_ball
    data = mj.MjData(model)
    mj.mj_copyData(data, model, source)
    previous = {}
    tracks={}
    images = []
    frames,camera_poses=[],[]
    cam=model.camera(rig.camera).id
    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        low,high=model.actuator_ctrlrange[rig.a[0]]
        views=[(pan,VIEW_ANGLES) for pan in np.linspace(-1.5,1.5,43)]
        views.extend((pan,HIGH_VIEW) for pan in np.linspace(low,high,43))
        for index,(pan,angles) in enumerate(views):
            if checkpoint:checkpoint()
            data.qpos[rig.q] = [pan,*angles,1.15]
            mj.mj_forward(model,data)
            renderer.update_scene(data,camera=rig.camera)
            rgb=renderer.render()
            if index in (2,10,26,34,41):
                images.append(rgb.copy())
            if index == 21:
                images.insert(0,rgb.copy())
            if include_crops:
                frames.append(rgb.copy())
                camera_poses.append((data.cam_xpos[cam].copy(),data.cam_xmat[cam].reshape(3,3).copy()))
            ball=visible_ball(rgb,model,data,rig)
            detections={color:locate(rgb,model,data,rig.camera,color,renderer) for color in ('bleu','rouge')}
            detections['balle']=[] if ball is None else [ball]
            if catalog is not None:detections['cylindre']=survey_cylinders(rgb,model,data,rig.camera)
            for color,points in detections.items():
                for target in points:
                    if any(np.linalg.norm(target-prior)<.006 for prior in previous.get(color,())):
                        groups=tracks.setdefault(color,[])
                        group=next((group for group in groups if np.linalg.norm(target-np.median(group,axis=0))<.022),None)
                        if group is None:groups.append([target])
                        else:group.append(target)
                previous[color]=points
    seen={color:[np.median(group,axis=0) for group in groups] for color,groups in tracks.items()}
    sheet=np.concatenate([np.concatenate(images[:3],axis=1),np.concatenate(images[3:6],axis=1)],axis=0)
    result=(seen,sheet)
    if include_crops:result+=(tabletop_crops(frames,camera_poses,model,rig,seen,checkpoint),)
    if catalog is not None:
        visible={}
        for kind,tracks in seen.items():
            matches={name:obj for name,obj in catalog.items() if catalog_kind(obj)==kind}
            # The RGB silhouette has no simulator ID. Only bind an execution
            # name for a unique visual class; identical props stay anonymous.
            if len(tracks)==1 and len(matches)==1:visible.update(matches)
        result+=(visible,)
    return result
