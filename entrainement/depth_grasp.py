"""Model-free tabletop grasp observations from a calibrated wrist depth camera."""
from contextvars import ContextVar
from functools import lru_cache
import threading
import numpy as np
import mujoco as mj

from entrainement.wrist_vision import HEIGHT, WIDTH, VIEW_ANGLES, color_bounds, cube_component_pose, cube_from_faces


# Set by a simulation worker for the duration of a camera-guided trial.
depth_processor = ContextVar('depth_processor', default=None)
_kernel_lock = threading.Lock()


@lru_cache(maxsize=None)
def _load_depth_kernels(device):
    import warp as wp

    @wp.kernel
    def project_depth(depth: wp.array2d(dtype=wp.float32), mask: wp.array2d(dtype=wp.uint8),
                      focal: wp.float64, rotation: wp.mat33d, origin: wp.vec3d, base: wp.vec3d,
                      points: wp.array2d(dtype=wp.vec3d)):
        row,col = wp.tid()
        if mask[row,col] == wp.uint8(0):
            return
        z = wp.float64(depth[row,col])
        x = (wp.float64(col) + wp.float64(.5) - wp.float64(depth.shape[1]) / wp.float64(2.)) / focal
        y = (wp.float64(depth.shape[0]) / wp.float64(2.) - wp.float64(row) - wp.float64(.5)) / focal
        world = rotation * wp.vec3d(x*z,y*z,-z) + origin
        dx = world[0]-base[0]
        dy = world[1]-base[1]
        radius = wp.sqrt(dx*dx+dy*dy)
        if world[2]>wp.float64(.003) and world[2]<wp.float64(.24) and radius>wp.float64(.08) and radius<wp.float64(.38):
            points[row,col] = world

    @wp.kernel
    def bin_points(xy: wp.array(dtype=wp.vec2d), cell: wp.float64, x0: int, y0: int,
                   stride: int, ids: wp.array(dtype=int), counts: wp.array(dtype=int)):
        i = wp.tid()
        x = int(wp.floor(xy[i][0]/cell)) - x0
        y = int(wp.floor(xy[i][1]/cell)) - y0
        x = wp.clamp(x,0,counts.shape[0]//stride-1)
        y = wp.clamp(y,0,stride-1)
        key = x*stride + y
        ids[i] = key
        wp.atomic_add(counts,key,1)

    wp.load_module(module=project_depth.module, device=device)
    return project_depth,bin_points


class WarpDepth:
    def __init__(self, device, on_used):
        import warp as wp
        self.wp = wp
        self.device = wp.get_device(device)
        self.on_used = on_used
        self.views = 0
        with _kernel_lock:
            self.project_kernel,self.bin_kernel = _load_depth_kernels(str(self.device))

    def project(self, depth, mask, focal, rotation, origin, base):
        wp = self.wp
        points = wp.zeros(depth.shape,dtype=wp.vec3d,device=self.device)
        wp.launch(self.project_kernel,dim=depth.shape,device=self.device,inputs=[
            wp.array(depth,dtype=wp.float32,device=self.device),
            wp.array(mask,dtype=wp.uint8,device=self.device),focal,
            wp.mat33d(*rotation.ravel()),wp.vec3d(*origin),wp.vec3d(*base[:3])],outputs=[points])
        world = points.numpy()
        row,col = np.nonzero(world[:,:,2])
        self.views += 1
        if self.on_used is not None:
            self.on_used()
            self.on_used = None
        return row,col,world[row,col]

    def footprint(self, points, cell):
        wp = self.wp
        xy = np.ascontiguousarray(points[:,:2],dtype=np.float64)
        low = np.floor(xy.min(axis=0)/cell).astype(int)
        high = np.floor(xy.max(axis=0)/cell).astype(int)
        shape = high-low+1
        # The observed workspace is bounded by the arm's reach.
        counts = wp.zeros(int(shape.prod()),dtype=wp.int32,device=self.device)
        ids = wp.empty(len(xy),dtype=wp.int32,device=self.device)
        wp.launch(self.bin_kernel,dim=len(xy),device=self.device,inputs=[
            wp.array(xy,dtype=wp.vec2d,device=self.device),cell,int(low[0]),int(low[1]),int(shape[1])],
            outputs=[ids,counts])
        occupied = np.flatnonzero(counts.numpy()>=2)
        cells = np.column_stack(np.divmod(occupied,shape[1]))+low
        return {tuple(cell):int(key) for cell,key in zip(cells,occupied)},ids.numpy()


def surface_points(renderer, model, data, rig, arm_geoms, cube_color=None):
    camera = model.camera(rig.camera)
    renderer.update_scene(data, camera=rig.camera)
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.disable_depth_rendering()
    # Robot self-mask. No object label, geometry or pose enters the estimate.
    renderer.enable_segmentation_rendering()
    labels = renderer.render()
    renderer.disable_segmentation_rendering()
    robot = (labels[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) & np.isin(labels[:, :, 0], arm_geoms)
    visible = ~robot & (depth > .015) & (depth < .65)
    if cube_color:
        rgb = renderer.render()
        mask, boxes = color_bounds(rgb, cube_color, clipped=True)
        other = color_bounds(rgb, 'bleu' if cube_color == 'rouge' else 'rouge')
        cubes = np.zeros_like(visible)
        for box in boxes:
            left, top, right, bottom = np.ceil(box).astype(int)
            complete = left>1 and top>1 and right<WIDTH-1 and bottom<HEIGHT-1
            if not (complete and cube_component_pose(rgb,box,mask,other,model,data,rig.camera) is not None):
                if cube_from_faces(box,mask,depth,model,data,rig.camera) is None:continue
            cubes[top:bottom, left:right] |= mask[top:bottom, left:right]
        visible &= cubes
    focal = HEIGHT / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
    processor = depth_processor.get()
    if processor is not None:
        _,_,points = processor.project(depth,visible,focal,data.cam_xmat[camera.id].reshape(3,3),
                                       data.cam_xpos[camera.id],rig.base)
        return points
    row, col = np.where(visible)
    z = depth[row, col]
    rays = np.column_stack(((col + .5 - WIDTH / 2) / focal, (HEIGHT / 2 - row - .5) / focal, -np.ones_like(z)))
    world = (rays * z[:, None]) @ data.cam_xmat[camera.id].reshape(3, 3).T + data.cam_xpos[camera.id]
    radius = np.linalg.norm(world[:, :2] - rig.base[:2], axis=1)
    return world[(world[:, 2] > .003) & (world[:, 2] < .24) & (radius > .08) & (radius < .38)]


def clusters(points,cell_size=.004):
    # Connect occupied 4-mm cells in the footprint. This leaves distinct
    # tabletop objects separate when projecting the wrist views together.
    if not len(points):return
    processor=depth_processor.get()
    if processor is not None:
        occupied,ids=processor.footprint(points,cell_size)
    else:
        cells,ids,counts=np.unique(np.floor(points[:,:2]/cell_size).astype(int),axis=0,return_inverse=True,return_counts=True)
        occupied={tuple(cell):i for i,cell in enumerate(cells) if counts[i]>=2}
    while occupied:
        cell,index=occupied.popitem()
        stack=[cell]
        group=[index]
        while stack:
            x,y=stack.pop()
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    neighbor=(x+dx,y+dy)
                    if neighbor in occupied:
                        group.append(occupied.pop(neighbor))
                        stack.append(neighbor)
        if len(group)>=5:yield points[np.isin(ids,group)]


def measured_shape(cloud):
    # Fit the outline in the table plane. Flat tops and rounded caps separate
    # extruded shapes from balls and pebbles even when they have the same hue.
    xyz = cloud[::max(1,len(cloud)//900),:3]
    height = np.percentile(xyz[:,2],99)
    if height < .006 or height > .13:return None
    xy = xyz[:,:2]-np.median(xyz[:,:2],axis=0)
    best = None
    for theta in np.linspace(0,np.pi/2,19,endpoint=False):
        c,s = np.cos(theta),np.sin(theta)
        plane = xy @ np.array([[c,-s],[s,c]])
        low,high = np.percentile(plane,[.5,99.5],axis=0)
        size = high-low
        area = size.prod()
        if best is None or area<best[0]:
            best=(area,plane-(high+low)/2,size)
    _,plane,size=best
    if min(size)<.006 or max(size)>.13:return None
    radius = np.maximum(size/2,.001)
    uv = plane/radius
    z = (xyz[:,2]-height/2)/(height/2)
    flat = np.mean(xyz[:,2]>height-max(.0008,.025*height))
    if flat < .26:
        if np.percentile(np.abs(np.sqrt((uv**2).sum(axis=1)+z*z)-1),65)>.22:return None
        return 'balle' if max(*size,height)/min(*size,height)<1.32 else 'galet'
    # Points on a circular top remain inside its inscribed ellipse. Corners
    # outside that ellipse occur repeatedly across views of a square top.
    top = uv[xyz[:,2]>height-max(.001,.04*height)]
    corners = np.mean((top**2).sum(axis=1)>1.09)
    if corners < .07 and max(size)/min(size)<1.35:return 'cylindre'
    if max(*size,height)/min(*size,height)<1.32 and corners>=.07:return 'cube'
    return None


def footprint_center(cloud):
    low,high=np.percentile(cloud[:,:2],[1,99],axis=0)
    return (low+high)*.5


def target_order(clouds,base,skipped,obstacles):
    """Rank observed footprints by finger clearance, then distance to the arm."""
    ranked=[]
    for cloud in clouds:
        low,high=np.percentile(cloud[:,:2],[1,99],axis=0)
        center=(low+high)*.5
        if any(np.linalg.norm(center-previous)<.026 for previous in skipped):
            continue
        cluttered=False
        for other in obstacles:
            if other is cloud:continue
            # A few isolated depth pixels are insufficient evidence of an obstacle.
            nearby=np.all((other[:,:2]>low-.024)&(other[:,:2]<high+.024),axis=1)
            if np.count_nonzero(nearby & (other[:,2]>.008))>=8:
                cluttered=True
                break
        ranked.append(((cluttered,np.linalg.norm(center-base[:2]),*center),cloud))
    return [cloud for _,cloud in sorted(ranked,key=lambda pair:pair[0])]


def observe(episode, cube_color=None, *, skipped=()):
    m, d, rig = episode.m, episode.d, episode.rig
    frames = []
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for pan in (0., -.65, .65, -1.25, 1.25):
            episode.drive(np.r_[pan, VIEW_ANGLES, 1.15], 85)
            frames.append(surface_points(renderer, m, d, rig, list(episode.arm), None if cube_color=='any_cube' else cube_color))
    clouds = list(clusters(np.concatenate(frames)))
    if cube_color:
        for cloud in target_order(clouds,rig.base,skipped,clouds):
            if cube_color!='any_cube' or measured_shape(cloud)=='cube':
                return cloud
        label='cube' if cube_color=='any_cube' else f'cube {cube_color}'
        raise ValueError(f'Aucun {label} repéré à portée de la pince.')
    if not clouds:
        raise ValueError('Aucun objet isolé repéré sur la table.')
    if len(clouds) > 1:
        raise ValueError('Plusieurs objets visibles. Isole la cible sur la table.')
    return clouds[0]


def proposal(episode, cloud):
    low, high = np.percentile(cloud, [1, 99], axis=0)
    center = (low + high) / 2
    center[2] = max(.009, high[2] * .53)
    # Compare observed widths along the real jaw axis for feasible wrist rolls.
    candidates = []
    pad_ids = sorted(episode.pads)
    for roll in np.linspace(-1.5, 1.5, 13):
        episode.pick_roll = roll
        angles = episode.approach_angles(center)
        angles[5] = .45
        episode.rig.position(angles)
        pads = episode.rig.probe.geom_xpos[pad_ids]
        axis = pads[1, :2] - pads[0, :2]
        axis /= max(np.linalg.norm(axis), 1e-8)
        extent = np.percentile(cloud[:, :2] @ axis, [1, 99])
        width = extent[1] - extent[0]
        candidates.append((width + .002 * abs(roll), width, roll, angles))
    _, width, roll, angles = min(candidates, key=lambda c: c[0])
    # Convert measured width to jaw commands using the arm's own kinematics.
    # Pad-center gaps include the pads. Allow approach clearance, then apply
    # a small closing preload so rounded objects are not squeezed out.
    closing = float(episode.m.actuator_ctrlrange[episode.rig.a[5], 0])
    for angle in np.linspace(closing, 1.4, 80):
        angles[5] = angle
        episode.rig.position(angles)
        a, b = episode.rig.probe.geom_xpos[pad_ids]
        gap = np.linalg.norm(b - a)
        if gap <= width - .004:
            closing = float(angle)
        if gap >= width + .022:
            return center, float(width), float(angle), closing, float(roll), float(high[2])
    raise ValueError('Objet trop large pour la pince.')
