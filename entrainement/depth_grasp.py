"""Model-free tabletop grasp observations from a calibrated wrist depth camera."""
import numpy as np
import mujoco as mj

from entrainement.wrist_vision import HEIGHT, WIDTH, VIEW_ANGLES, color_bounds, cube_component_pose, cube_from_faces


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
    row, col = np.where(visible)
    z = depth[row, col]
    focal = HEIGHT / (2 * np.tan(np.deg2rad(camera.fovy[0]) / 2))
    rays = np.column_stack(((col + .5 - WIDTH / 2) / focal, (HEIGHT / 2 - row - .5) / focal, -np.ones_like(z)))
    world = (rays * z[:, None]) @ data.cam_xmat[camera.id].reshape(3, 3).T + data.cam_xpos[camera.id]
    radius = np.linalg.norm(world[:, :2] - rig.base[:2], axis=1)
    return world[(world[:, 2] > .003) & (world[:, 2] < .24) & (radius > .08) & (radius < .38)]


def clusters(points):
    # Connect occupied 4-mm cells in the footprint. This leaves distinct
    # tabletop objects separate when projecting the wrist views together.
    cell, counts = np.unique(np.floor(points[:, :2] / .004).astype(int), axis=0, return_counts=True)
    occupied = {tuple(x) for x in cell[counts >= 2]}
    while occupied:
        stack = [occupied.pop()]
        group = set(stack)
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbor = (x + dx, y + dy)
                    if neighbor in occupied:
                        occupied.remove(neighbor)
                        stack.append(neighbor)
                        group.add(neighbor)
        if len(group) >= 5:
            yield points[[tuple(x) in group for x in np.floor(points[:, :2] / .004).astype(int)]]


def observe(episode, cube_color=None):
    m, d, rig = episode.m, episode.d, episode.rig
    frames = []
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for pan in (0., -.65, .65, -1.25, 1.25):
            episode.drive(np.r_[pan, VIEW_ANGLES, 1.15], 85)
            frames.append(surface_points(renderer, m, d, rig, list(episode.arm), cube_color))
    clouds = list(clusters(np.concatenate(frames)))
    if cube_color:
        if not clouds:
            raise ValueError(f'Aucun cube {cube_color} repéré à portée de la pince.')
        return min(clouds, key=lambda cloud: np.linalg.norm(np.median(cloud[:, :2], axis=0) - rig.base[:2]))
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
