"""Generate selector thumbnails from the models installed on this computer."""
import mujoco as mj
import numpy as np
from PySide6.QtGui import QIcon,QImage,QPixmap


def thumbnail(model,data,renderer,root=None,azimuth=110):
    ids=np.arange(model.ngeom)
    if root is not None:
        ids=ids[model.body_rootid[model.geom_bodyid]==root]
    ids=ids[(model.geom_type[ids]!=mj.mjtGeom.mjGEOM_PLANE) & (model.geom_rbound[ids]>0)]
    if not len(ids):return QIcon()
    centres=data.geom_xpos[ids]
    radii=model.geom_rbound[ids,None]
    lower=(centres-radii).min(axis=0)
    upper=(centres+radii).max(axis=0)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=(lower+upper)/2
    cam.distance=max(.02,float(max(upper-lower))*1.6)
    cam.azimuth=azimuth
    cam.elevation=-18
    renderer.update_scene(data,camera=cam)
    if root is not None:
        for geom in renderer.scene.geoms[:renderer.scene.ngeom]:
            if geom.objtype==mj.mjtObj.mjOBJ_GEOM and model.body_rootid[model.geom_bodyid[geom.objid]] not in (0,root):
                geom.rgba[3]=0
    rgb=renderer.render()
    image=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format_RGB888).copy()
    return QIcon(QPixmap.fromImage(image))
