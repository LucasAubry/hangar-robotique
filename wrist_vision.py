"""Find a blue tabletop cube from the RGB wrist camera and robot calibration."""
from itertools import product
import time

import mujoco as mj
import numpy as np

HEIGHT, WIDTH = 144, 192
# The known cube is 28 mm tall. Its visible silhouette includes the top and sides.
SILHOUETTE_HEIGHT = .018
CORNERS = np.asarray(list(product((-.014,.014),(-.014,.014),(0.,.028))))
# Pan targets and travel times in simulation steps, independent of cube placement.
SWEEP = ((0., 32), (.65, 90), (1.55, 110), (-1.55, 360))
MAX_SCAN = sum(steps for _, steps in SWEEP)


def color_bounds(rgb, color):
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    channel, a, b = (blue,red,green) if color=='bleu' else (red,blue,green)
    mask = (channel > 45) & (10*channel > 16*a) & (10*channel > 14*b)
    return mask,component_boxes(mask)


def component_boxes(mask):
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
            if n>=22 and x>1 and y>1 and r<w-2 and b<h-2]


def estimate(renderer, model, data, camera):
    renderer.update_scene(data, camera=camera)
    targets = locate(renderer.render(), model, data, camera, 'bleu')
    return targets[0] if len(targets)==1 else None


def locate(rgb, model, data, camera, color):
    mask,boxes = color_bounds(rgb,color)
    return [point for bounds in boxes if (point:=fit_cube(bounds,mask,model,data,camera)) is not None]


def fit_cube(bounds,mask,model,data,camera):
    x, y = (bounds[:2]+bounds[2:])/2
    cam = model.camera(camera)
    focal = HEIGHT / (2 * np.tan(np.deg2rad(cam.fovy[0]) / 2))
    rotation = data.cam_xmat[cam.id].reshape(3, 3)
    ray = rotation @ [
        (x - (WIDTH-1)/2) / focal, ((HEIGHT-1)/2 - y) / focal, -1]
    origin = data.cam_xpos[cam.id]
    if ray[2] >= -.02 or origin[2] <= SILHOUETTE_HEIGHT:
        return None
    xy = (origin + ray * ((SILHOUETTE_HEIGHT - origin[2]) / ray[2]))[:2]

    # Fit the outline of the known tabletop cube. Partial glimpses through the
    # gripper can be blue but predict a premature, badly displaced grasp.
    def outline(center):
        camera_points = (CORNERS + [*center, 0] - origin) @ rotation
        depth = -camera_points[:,2]
        if np.min(depth) <= .005:return None
        pixels = camera_points[:,:2] * [focal,-focal] / depth[:,None]
        return np.r_[pixels.min(axis=0), pixels.max(axis=0)] + np.tile([(WIDTH-1)/2,(HEIGHT-1)/2],2)

    for _ in range(3):
        predicted = outline(xy)
        shifted = [outline(xy + delta) for delta in np.eye(2)*.0001]
        if predicted is None or any(value is None for value in shifted):return None
        jacobian = (np.stack(shifted,axis=1)-predicted[:,None])/.0001
        xy += np.linalg.lstsq(jacobian,bounds-predicted,rcond=None)[0].clip(-.025,.025)
    fitted = outline(xy)
    if fitted is None or np.max(np.abs(fitted-bounds)) > 2.2:return None
    # Compare every pixel of the projected solid, not only its bounding box:
    # a similarly sized ball can have almost the same width and height.
    yy,xx=np.mgrid[int(bounds[1]+.5):int(bounds[3]+.5),int(bounds[0]+.5):int(bounds[2]+.5)]
    directions=np.stack(((xx-(WIDTH-1)/2)/focal,((HEIGHT-1)/2-yy)/focal,-np.ones_like(xx)),axis=-1) @ rotation.T
    low,high=np.r_[xy-.014,0],np.r_[xy+.014,.028]
    with np.errstate(divide='ignore',invalid='ignore'):
        near=(low-origin)/directions
        far=(high-origin)/directions
    silhouette=np.min(np.maximum(near,far),axis=-1)>=np.maximum(0,np.max(np.minimum(near,far),axis=-1))
    pixels=mask[yy,xx]
    if np.count_nonzero(silhouette & pixels)<.89*np.count_nonzero(silhouette | pixels):
        return None
    return np.r_[xy,.014]


def sweep(rig):
    direction=rig.coaching.get('search')
    if direction=='left':return tuple((-angle,n) for angle,n in SWEEP)
    if direction=='front':return ((0.,96),(.65,74),(1.55,94),(-1.55,328))
    if rig.coaching.get('procedure') and not direction:return ((.32,32),*SWEEP[1:])
    return SWEEP


def scan(model, rig, data, observe=None, pace=True):
    """Advance the same physics world that will perform the grasp."""
    commands = []
    previous = None
    start = time.monotonic()
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        for angle, duration in sweep(rig):
            pan = rig.a[0]
            initial = data.ctrl[pan]
            for i in range(duration):
                data.ctrl[pan] = initial + (angle-initial)*(i+1)/duration
                commands.append(data.ctrl.copy())
                mj.mj_step(model, data)
                step = len(commands)
                if step % 8:
                    continue
                mj.mj_forward(model, data)
                target = estimate(renderer, model, data, rig.camera)
                found = target is not None and previous is not None and np.linalg.norm(target-previous) < .004
                if observe and (found or step % 16 == 0):
                    stage = 'found' if found else 'missing' if step == MAX_SCAN else 'search'
                    if not observe(step, data.qpos.copy(), stage):
                        raise InterruptedError('Recherche arrêtée')
                    if pace:time.sleep(max(0, start + step*model.opt.timestep - time.monotonic()))
                if found:
                    return (target+previous)/2, np.asarray(commands)
                previous = target
    return None, np.asarray(commands)

def tabletop_crops(frames, camera_poses, model, rig, seen):
    """Remove features fixed in wrist-camera pixels; associate tabletop features
    in world coordinates across views before asking the visual model to name them."""
    background=np.median(frames,axis=0).astype(np.int16)
    tracks=[]
    focal=HEIGHT/(2*np.tan(np.deg2rad(model.camera(rig.camera).fovy[0])/2))
    for index,(frame,(origin,rotation)) in enumerate(zip(frames,camera_poses)):
        rgb=frame.astype(np.int16)
        difference=rgb-background
        chroma=np.ptp(difference,axis=2)
        mask=(chroma>48)|(np.max(np.abs(difference),axis=2)>90)
        for bounds in component_boxes(mask):
            x,y,r,b=(bounds+[.5,.5,-.5,-.5]).astype(int)
            width,height=r-x+1,b-y+1
            if min(width,height)<5 or max(width,height)>72 or min(width,height)/max(width,height)<.30:continue
            u,v=(x+r)/2,(y+b)/2
            direction=rotation@[(u-(WIDTH-1)/2)/focal,((HEIGHT-1)/2-v)/focal,-1.]
            if direction[2]>=-.05:continue
            world=origin+direction*((SILHOUETTE_HEIGHT-origin[2])/direction[2])
            distance=np.linalg.norm(rig.xy(world)-[.0388353,0])
            if not .09<distance<.32:continue
            near=next((t for t in tracks if np.linalg.norm(t['xy']-world[:2])<.018),None)
            if near is None:
                near=dict(xy=world[:2].copy(),indices=set(),quality=0)
                tracks.append(near)
            near['indices'].add(index)
            quality=min(width,height,24)/(1+16*((u-WIDTH/2)/WIDTH)**2+16*((v-HEIGHT/2)/HEIGHT)**2)
            if quality>near['quality']:
                margin=4
                near.update(quality=quality, crop=frame[max(0,y-margin):b+margin+1,max(0,x-margin):r+margin+1].copy())
    known=[point[:2] for group in seen.values() for point in group]
    crops=[]
    for track in sorted(tracks,key=lambda t:-len(t['indices'])):
        if len(track['indices'])<4 or max(track['indices'])-min(track['indices'])<4:continue
        if any(np.linalg.norm(track['xy']-point)<.031 for point in known):continue
        known.append(track['xy'])
        crops.append(track['crop'])
    return crops


def survey(model, rig, source, include_crops=False):
    """Photograph the current scene from calibrated wrist poses in a sensor copy.
    Object poses stay fixed at the command-time snapshot throughout the scan.
    """
    from ball_grasp import visible_ball
    data = mj.MjData(model)
    mj.mj_copyData(data, model, source)
    previous = {}
    seen = {}
    images = []
    frames,camera_poses=[],[]
    cam=model.camera(rig.camera).id
    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        for index, pan in enumerate(np.linspace(-1.5,1.5,43)):
            data.qpos[rig.q] = [pan,-.85,.95,.95,0.,1.15]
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
            ball=visible_ball(rgb,model,data,rig,table_only=True)
            detections={color:locate(rgb,model,data,rig.camera,color) for color in ('bleu','rouge')}
            detections['balle']=[] if ball is None else [ball]
            for color,points in detections.items():
                for target in points:
                    if any(np.linalg.norm(target-prior)<.006 for prior in previous.get(color,())):
                        known=seen.setdefault(color,[])
                        if all(np.linalg.norm(target-other)>.022 for other in known):
                            known.append(target)
                previous[color]=points
    sheet=np.concatenate([np.concatenate(images[:3],axis=1),np.concatenate(images[3:6],axis=1)],axis=0)
    if include_crops:return seen,sheet,tabletop_crops(frames,camera_poses,model,rig,seen)
    return seen,sheet
