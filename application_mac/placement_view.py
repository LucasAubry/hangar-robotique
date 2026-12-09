"""Top-down editor for the placement region of a simulated training room."""
import math
from copy import deepcopy

import mujoco as mj
import numpy as np
from PySide6.QtCore import QPointF,QRectF,QSize,Qt,Signal
from PySide6.QtGui import QColor,QImage,QPainter,QPen
from PySide6.QtWidgets import QWidget

from application_mac.display_renderer import DisplayRenderer
from application_mac.scene_practice import ZONE_LIMITS


class PlacementView(QWidget):
    zone_selected=Signal(str)
    zone_resized=Signal(int,int)

    def __init__(self,model,data,items,zones,parent):
        super().__init__(parent)
        self.setAccessibleName('Zone de placement sur le terrain')
        self.setMinimumSize(260,260)
        self.model=model
        self.data=mj.MjData(model)
        mj.mj_copyData(self.data,model,data)
        mj.mj_forward(model,self.data)
        self.zone_items=dict(items)
        self.zones={}
        for key in self.zone_items:
            center=self.data.body(key).xpos[:2].tolist()
            saved=zones.get(key,dict(center=center,span=34))
            self.zones[key]=dict(deepcopy(saved),depth=saved.get('depth',saved['span']))
        self.selected_object=next(iter(self.zone_items),None)
        self.active=bool(self.zone_items)
        self.resize_drag=None
        self.setMouseTracking(True)
        self.grab=None
        self.renderer=DisplayRenderer(model)
        self.camera=mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.camera.azimuth=90.
        self.camera.elevation=-90.
        landmarks=[np.zeros(2)]
        for body in range(1,model.nbody):
            if model.body_parentid[body]==0:
                landmarks.append(self.data.xpos[body,:2])
        for zone in self.zones.values():
            half=np.array([zone['span'],zone['depth']])*.005
            landmarks.extend([zone['center']-half,zone['center']+half])
        low,high=np.min(landmarks,axis=0),np.max(landmarks,axis=0)
        self.focus=(low+high)*.5
        self.span=max(.72,float(max(high-low))+.35)
        self.image=QImage()
        self.setCursor(Qt.OpenHandCursor)

    def select_object(self,key):
        self.selected_object=key
        self.update()

    def zone_rect(self,zone):
        center=np.asarray(zone['center'])
        half=np.array([zone['span'],zone['depth']])*.005
        return QRectF(self.screen_point(center-half),self.screen_point(center+half)).normalized()

    def handles(self,zone):
        center=np.asarray(zone['center'])
        half=np.array([zone['span'],zone['depth']])*.005
        for direction in ((-1,-1),(1,-1),(-1,1),(1,1),(-1,0),(1,0),(0,-1),(0,1)):
            yield direction,self.screen_point(center+half*direction)

    def handle_at(self,pos):
        zone=self.zones[self.selected_object]
        # An object's centre stays available even when zoomed far out.
        if (pos-self.screen_point(np.asarray(zone['center']))).manhattanLength()<=7:return None
        distance,direction=min(((pos-point).manhattanLength(),d) for d,point in self.handles(zone))
        return direction if distance<=11 else None

    def handle_cursor(self,direction):
        x,y=self.axes@direction
        if abs(x)<.1:return Qt.SizeVerCursor
        if abs(y)<.1:return Qt.SizeHorCursor
        return Qt.SizeFDiagCursor if x*y>0 else Qt.SizeBDiagCursor

    def resize_to(self,pos):
        direction,center,dimensions,start=self.resize_drag
        delta=self.ground_point(pos)-start
        new=np.clip(np.rint(dimensions+direction*delta*100),*ZONE_LIMITS).astype(int)
        # Keep the opposite edge fixed as the moving edge snaps to centimetres.
        center=center+direction*(new-dimensions)*.005
        zone=self.zones[self.selected_object]
        zone.update(center=np.clip(center,-5.,5.).round(6).tolist(),span=int(new[0]),depth=int(new[1]))
        self.zone_resized.emit(zone['span'],zone['depth'])
        self.update()

    def draw_objects(self,painter):
        order=[key for key in self.zone_items if key!=self.selected_object]
        if self.selected_object in self.zone_items:order.append(self.selected_object)
        for key in order:
            label,color=self.zone_items[key]
            zone=self.zones[key]
            point=self.screen_point(np.asarray(zone['center']))
            rect=self.zone_rect(zone)
            active=key==self.selected_object
            fill=QColor(color)
            fill.setAlpha(63 if active else 28)
            painter.setBrush(fill)
            painter.setPen(QPen(color,3 if active else 2,Qt.SolidLine if active else Qt.DashLine))
            painter.drawRect(rect)
            painter.setBrush(color)
            painter.setPen(QPen(Qt.white if active else Qt.black,2))
            painter.drawEllipse(point,6,6)
            if active:
                metrics=painter.fontMetrics()
                box=QRectF(rect.left()+2,rect.top()+2,metrics.horizontalAdvance(label)+12,metrics.height()+4)
                painter.fillRect(box,QColor(22,28,38,215))
                painter.setPen(Qt.white)
                painter.drawText(box,Qt.AlignCenter,label)

                painter.setBrush(color)
                painter.setPen(QPen(Qt.white,1.5))
                for _,handle in self.handles(zone):
                    painter.drawRect(QRectF(handle.x()-4,handle.y()-4,8,8))

    def release_renderer(self):
        self.renderer.close()

    def centre(self):
        return np.asarray(self.zones[self.selected_object]['center'])

    def bounds(self):
        side=min(self.width(),self.height())
        return QRectF((self.width()-side)/2,(self.height()-side)/2,side,side)

    def capture(self):
        self.camera.lookat[:]=[*self.focus,0.]
        fovy=math.radians(self.model.vis.global_.fovy)
        self.camera.distance=self.span/(2*math.tan(fovy/2))
        self.renderer.update_scene(self.data,self.camera)
        left,right=self.renderer.scene.camera
        origin=(left.pos+right.pos)*.5
        self.ground=(origin-origin[2]*left.forward/left.forward[2])[:2]
        self.axes=np.array([np.cross(left.forward,left.up)[:2],-left.up[:2]],dtype=float)
        self.scale=float(origin[2]*(left.frustum_top-left.frustum_bottom)/left.frustum_near)
        pixels=self.renderer.render(QSize(768,768))
        self.image=QImage(pixels.data,768,768,pixels.strides[0],QImage.Format_RGB888).copy()

    def screen_point(self,xy):
        box=self.bounds()
        delta=self.axes@(xy-self.ground)*box.width()/self.scale
        return box.center()+QPointF(*delta)

    def ground_point(self,pos):
        box=self.bounds()
        delta=pos-box.center()
        return self.ground+self.axes.T@np.array([delta.x(),delta.y()])*self.scale/box.width()

    def paintEvent(self,event):
        if self.image.isNull():self.capture()
        painter=QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(),QColor('#151d27'))
        box=self.bounds()
        painter.drawImage(box,self.image)
        if not getattr(self,'active',False):return
        painter.setClipRect(box)
        painter.setRenderHint(QPainter.Antialiasing)
        self.draw_objects(painter)

    def set_centre(self,xy):
        self.zones[self.selected_object]['center']=np.clip(xy,-5.,5.).round(6).tolist()
        self.update()

    def mousePressEvent(self,event):
        pos=event.position()
        if event.button()!=Qt.LeftButton or not self.active or not self.bounds().contains(pos):return
        xy=self.ground_point(pos)
        direction=self.handle_at(pos)
        if direction is not None:
            zone=self.zones[self.selected_object]
            self.resize_drag=(np.array(direction),self.centre(),np.array([zone['span'],zone['depth']]),xy)
            self.setCursor(self.handle_cursor(direction))
            return
        candidates=[]
        for key in self.zone_items:
            zone=self.zones[key]
            distance=(pos-self.screen_point(np.asarray(zone['center']))).manhattanLength()
            if distance<=10 or self.zone_rect(zone).contains(pos):
                candidates.append((distance>10,key!=self.selected_object,distance,key))
        if candidates:
            key=min(candidates)[-1]
            if key!=self.selected_object:self.zone_selected.emit(key)
        inside=bool(candidates)
        delta=xy-self.centre()
        self.grab=delta if inside else np.zeros(2)
        if not inside:self.set_centre(xy)
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self,event):
        if self.resize_drag is not None:
            self.resize_to(event.position())
        elif self.grab is None and self.active:
            direction=self.handle_at(event.position())
            self.setCursor(self.handle_cursor(direction) if direction else Qt.OpenHandCursor)
        elif self.grab is not None:self.set_centre(self.ground_point(event.position())-self.grab)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.LeftButton and self.resize_drag is not None:
            self.resize_to(event.position())
            self.resize_drag=None
            self.setCursor(Qt.OpenHandCursor)
        elif event.button()==Qt.LeftButton and self.grab is not None:
            self.set_centre(self.ground_point(event.position())-self.grab)
            self.grab=None
            self.setCursor(Qt.OpenHandCursor)

    def wheelEvent(self,event):
        if not self.bounds().contains(event.position()) or not event.angleDelta().y():return
        fixed=self.ground_point(event.position())
        span=float(np.clip(self.span*1.2**(-event.angleDelta().y()/120),.18,12.))
        self.focus=fixed+(self.focus-fixed)*(span/self.span)
        self.span=span
        self.image=QImage()
        self.update()
        event.accept()
