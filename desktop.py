import sys
import language

if __name__=='__main__' and sys.argv[1:]==['--interpret']:
    sys.exit(language.main())

import copy
import json
import sqlite3
import os, shutil, tempfile, threading, time
from pathlib import Path
import numpy as np
import mujoco as mj
from PySide6.QtCore import Qt,QTimer,QPoint,QSize,QStandardPaths,Signal,QProcess,QUrl
from PySide6.QtGui import QImage,QPixmap,QDesktopServices
from PySide6.QtWidgets import (QApplication,QPlainTextEdit,QMenu,QWidget,QLabel,QLineEdit,QPushButton,QComboBox,QVBoxLayout,QHBoxLayout,QGridLayout,QStackedWidget,QDialog,QCheckBox,QSpinBox,QFileDialog,QInputDialog,QMessageBox,QFrame,QSizePolicy,QListWidget,QListWidgetItem)
from physics import SCENES,Rig,HOME,load,reset,prepare,cpu_batch,ASSETS,place_cube,scene_model
import scene_objects
import coaching
import free_grasp
import spatial_goal
import ball_grasp
from wrist_vision import survey
from cluster import Coordinator,MAX_PARALLEL
from lesson_store import LessonStore
from trial_history import History,action_key,result_text,BUILTIN_NAME
from history_view import TrialBrowser
from live_view import LiveView
from metal_screen import MetalScreen
from previews import thumbnail
from display_renderer import DisplayRenderer
from theme import STYLE,apply_theme

def button(text,callback):
    b=QPushButton(text);b.clicked.connect(callback);return b
def row(*items):
    layout=QHBoxLayout()
    for item in items:layout.addWidget(item)
    return layout
def title(text):
    l=QLabel(text);l.setObjectName('heading');return l

class View(QLabel):
    pointer=Signal(str,float,float)
    def __init__(self,orbit=None):
        super().__init__();self.orbit=orbit;self.placing=False;self.source=None
        self.setMinimumSize(120,115);self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Expanding)
        self.setStyleSheet('background:#10151a;border:1px solid #36424d;border-radius:2px')
    def send_pointer(self,phase,pos):
        pix=self.pixmap()
        if pix is None or pix.isNull():return
        size=pix.deviceIndependentSize()
        x=(pos.x()-(self.width()-size.width())/2)/size.width()
        y=(pos.y()-(self.height()-size.height())/2)/size.height()
        self.pointer.emit(phase,x,y)
    def mousePressEvent(self,e):
        self.prev=e.position()
        if self.placing and e.button()==Qt.LeftButton:self.send_pointer('press',e.position())
    def mouseReleaseEvent(self,e):
        if self.placing and e.button()==Qt.LeftButton:self.send_pointer('release',e.position())
    def mouseMoveEvent(self,e):
        if self.placing and e.buttons()&Qt.LeftButton:
            self.send_pointer('drag',e.position())
        elif self.orbit and e.buttons()&(Qt.RightButton if self.placing else Qt.LeftButton):
            delta=e.position()-self.prev;self.prev=e.position();self.orbit.azimuth-=delta.x()*.45
            self.orbit.elevation=np.clip(self.orbit.elevation+delta.y()*.36,-85,0)
    def wheelEvent(self,e):
        if self.orbit:self.orbit.distance=float(np.clip(self.orbit.distance*1.12**(-e.angleDelta().y()/120),.12,3))
    def pixel_bounds(self):
        rect=self.contentsRect()
        ratio=self.devicePixelRatioF()
        return QSize(max(1,round(rect.width()*ratio)),max(1,round(rect.height()*ratio)))

    def render_size(self,aspect):
        size=aspect.scaled(self.pixel_bounds(),Qt.KeepAspectRatio)
        if max(size.width(),size.height())>4096:size.scale(4096,4096,Qt.KeepAspectRatio)
        return size.expandedTo(QSize(1,1))

    def picture(self,a):
        h,w=a.shape[:2]
        image=QImage(a.data,w,h,a.strides[0],QImage.Format_RGB888)
        self.source=QPixmap.fromImage(image.copy())
        self.fit_picture()

    def fit_picture(self):
        if self.source is None:return
        target=self.source.size().scaled(self.pixel_bounds(),Qt.KeepAspectRatio)
        pix=self.source.scaled(target,Qt.IgnoreAspectRatio,Qt.SmoothTransformation)
        pix.setDevicePixelRatio(self.devicePixelRatioF())
        self.setPixmap(pix)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.fit_picture()

class App(QWidget):
    def __init__(self,library=None):
        super().__init__();self.setWindowTitle('Hangar Robotique');self.resize(1210,750)
        self.metal=MetalScreen();self.exiting=threading.Event();self.tmp=tempfile.TemporaryDirectory()
        self.packs={k:v for k,v in SCENES.items() if (ASSETS/(k+'.xml')).is_file()}
        location=Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation))/('Atelier robotique' if self.packs else 'Hangar Robotique')/'actions.json'
        self.store=LessonStore(library or location);self.draft=None;self.saved_session=None
        self.history=History(self.store.path.with_suffix('.sqlite3'),self.store.items,include_builtin=bool(self.packs))
        self.manager=Coordinator(self.history)
        self.selected=None
        self.summary_version=None
        self.trace_play=None
        self.replay_source=None
        self.replay_room=None
        self.pending_launch=None
        self.account_process=None
        self.reader=None
        self.read_timeout=QTimer(self)
        self.read_timeout.setSingleShot(True)
        self.read_timeout.timeout.connect(self.cancel_read)
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.live=None;self.play=None;self.custom_path=None;self.peers={};self.first_done=None
        outer=QHBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(0)
        sidebar=QFrame()
        sidebar.setObjectName('sidebar')
        sidebar.setFixedWidth(238)
        navigation=QVBoxLayout(sidebar)
        navigation.setContentsMargins(12,18,12,16)
        navigation.addWidget(title('Consignes'))
        self.compose=button('Nouvelle consigne',lambda:self.select_action(None))
        navigation.addWidget(self.compose)
        self.action_list=QListWidget()
        self.action_list.setAccessibleName('Consignes enregistrées')
        self.action_list.setTextElideMode(Qt.ElideRight)
        self.action_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        navigation.addWidget(self.action_list,1)
        outer.addWidget(sidebar)
        root=QVBoxLayout()
        outer.addLayout(root,1)
        root.setContentsMargins(24,18,24,18)
        root.setSpacing(12)
        head=QHBoxLayout()
        heading=title('Hangar Robotique')
        head.addWidget(heading,1)
        self.scenes=QComboBox()
        self.scenes.setAccessibleName('Scène')
        self.custom_models={}
        self.preview_icons={}
        self.scenes.setIconSize(QSize(64,42))
        for key,label in self.packs.items():
            self.scenes.addItem(label,key)
            self.add_previews(key,load(key),self.scenes.count()-1)
        if not self.packs:self.scenes.addItem('Scène vide','empty')
        self.bots=QComboBox()
        self.bots.setAccessibleName('Robot actif')
        self.bots.setIconSize(QSize(58,38))
        head.addWidget(self.scenes)
        head.addWidget(self.bots)
        self.edit_scene=QPushButton('Modifier la scène')
        self.edit_scene.setCheckable(True)
        head.addWidget(self.edit_scene)
        self.tools_button=QPushButton('Outils')
        self.tools_button.setCheckable(True)
        head.addWidget(self.tools_button)
        self.settings=QDialog(self)
        self.settings.setWindowTitle('Machines et réglages')
        self.settings.setMinimumWidth(420)
        head.addWidget(button('Machines et réglages',self.show_settings))
        root.addLayout(head)

        card=QFrame()
        card.setObjectName('commandCard')
        command=QVBoxLayout(card)
        command.setContentsMargins(16,12,16,14)
        self.action_title=QLabel('Nouvelle consigne')
        self.action_title.setObjectName('request')
        self.action_title.setWordWrap(True)
        bar=QHBoxLayout()
        bar.addWidget(self.action_title,1)
        bar.addStretch()
        self.maximum=QSpinBox()
        self.maximum.setRange(1,100000)
        self.maximum.setValue(64)
        self.maximum.setAccessibleName('Maximum d’essais')
        self.limit_label=QLabel('Maximum d’essais')
        bar.addWidget(self.limit_label)
        bar.addWidget(self.maximum)
        self.parallel=QSpinBox()
        self.parallel.setRange(1,MAX_PARALLEL)
        self.parallel.setValue(4)
        self.parallel.setAccessibleName('Essais simultanés')
        bar.addWidget(QLabel('Essais simultanés'))
        bar.addWidget(self.parallel)
        self.views=QSpinBox()
        self.views.setRange(1,4)
        self.views.setValue(2)
        self.views.setAccessibleName('Simulations visibles')
        bar.addWidget(QLabel('Vues en direct'))
        bar.addWidget(self.views)
        command.addLayout(bar)
        self.instruction=QLineEdit()
        self.instruction.setAccessibleName('Consigne au robot')
        self.instruction.setPlaceholderText('Que doit faire le robot ?')
        self.instruction.setMaxLength(200)
        self.try_instruction=button('Lancer les essais',self.start_series)
        self.try_instruction.setObjectName('primary')
        self.begin=self.try_instruction
        self.instruction.returnPressed.connect(self.start_instruction)
        self.end=button('Arrêter',self.manager.stop)
        self.replay=button('Revoir le meilleur essai',self.show_best)
        line=QHBoxLayout()
        line.addWidget(self.instruction,1)
        self.active_request=QLabel()
        self.active_request.setWordWrap(True)
        self.active_request.setObjectName('request')
        line.addWidget(self.active_request,1)
        line.addWidget(self.try_instruction)
        line.addWidget(self.end)
        line.addWidget(self.replay)
        command.addLayout(line)
        self.notes=QPlainTextEdit()
        self.notes.setAccessibleName('Indications pour le robot')
        self.notes.setPlaceholderText('Indications pour le robot (facultatif)')
        self.notes.setFixedHeight(58)
        self.notes.setTabChangesFocus(True)
        command.addWidget(self.notes)
        self.execute_here=button('Exécuter ici',lambda:self.start_series(single=True))
        self.details=QWidget()
        self.details.setObjectName('details')
        details_layout=QHBoxLayout(self.details)
        details_layout.setContentsMargins(0,0,0,0)
        self.record_label=QLabel()
        self.record_label.setWordWrap(True)
        details_layout.addWidget(self.record_label,1)
        details_layout.addWidget(self.execute_here)
        self.history_button=button('Historique',self.browse_history)
        self.delete_button=button('Supprimer…',self.delete_action)
        details_layout.addWidget(self.history_button)
        details_layout.addWidget(self.delete_button)
        command.addWidget(self.details)
        root.addWidget(card)

        self.tabs=QStackedWidget()
        root.addWidget(self.tabs,1)
        scene=QWidget()
        layout=QVBoxLayout(scene)
        layout.setContentsMargins(0,0,0,0)
        views=QHBoxLayout()
        self.exterior=View(self.cam)
        self.wrist=View()
        for caption,view,weight in [('Scène',self.exterior,2),('Caméra à la pince',self.wrist,1)]:
            panel=QWidget()
            column=QVBoxLayout(panel)
            column.setContentsMargins(0,0,0,0)
            column.addWidget(QLabel(caption))
            column.addWidget(view,1)
            views.addWidget(panel,weight)
            if view==self.wrist:self.wrist_panel=panel
        layout.addLayout(views,1)
        self.exterior.pointer.connect(self.edit_pointer)
        self.tabs.addWidget(scene)
        self.direct=LiveView(View,self.cam,self.manager.confirm_ball)
        self.tabs.addWidget(self.direct)

        self.toolbox=QWidget()
        tools=QVBoxLayout(self.toolbox)
        tools.setContentsMargins(0,0,0,0)
        self.importer=button('Importer un robot…',self.import_scene)
        self.reset_button=button('Réinitialiser la scène',self.restart)
        self.pending_kind=None
        self.object_picker=QComboBox()
        self.object_picker.setAccessibleName('Objet à déplacer')
        self.drag_origin=None
        self.preview_delta=None
        self.press_xy=None
        self.object_picker.setPlaceholderText('Sélectionner un élément')
        self.add_object=QPushButton('Ajouter un objet')
        self.object_menu=QMenu(self.add_object)
        self.add_object.setMenu(self.object_menu)
        self.kind_actions={}
        for kind,entry in scene_objects.KINDS.items():
            action=self.object_menu.addAction(entry[0])
            action.triggered.connect(lambda _,k=kind:self.begin_add(k))
            self.kind_actions[kind]=action
        self.object_menu.addSeparator()
        self.remove_object=self.object_menu.addAction('Retirer l’objet sélectionné')
        self.remove_object.triggered.connect(self.remove_selected_object)
        self.object_menu.aboutToShow.connect(self.update_object_menu)
        self.new_action=button('Nouvelle action…',self.new_lesson)
        self.example_button=button('Prise fournie',self.select_example)
        self.example_button.setVisible(bool(self.packs))
        tools.addLayout(row(self.importer,self.reset_button,self.new_action,self.example_button))
        self.edit_bar=QWidget()
        controls=row(self.object_picker,self.add_object)
        controls.setContentsMargins(0,0,0,0)
        self.edit_bar.setLayout(controls)
        layout.insertWidget(0,self.edit_bar)
        self.edit_bar.hide()
        self.edit_scene.toggled.connect(self.toggle_editor)
        self.object_picker.activated.connect(self.select_for_placement)
        self.manual=QWidget()
        pad=QGridLayout(self.manual)
        pad.setContentsMargins(0,0,0,0)
        self.actions={}
        for i,(label,cmd) in enumerate([('Monter','up'),('Descendre','down'),('Avancer','out'),('Reculer','back'),('Base à gauche','left'),('Base à droite','right'),('Poignet +','roll+'),('Poignet −','roll-'),('Ouvrir','open'),('Fermer','close')]):
            b=button(label,lambda _,k=cmd:self.move(k))
            pad.addWidget(b,i//5,i%5)
            self.actions[cmd]=b
        tools.addWidget(self.manual)
        self.add_pose=button('Mémoriser cette pose',self.capture_pose)
        self.finish_lesson=button('Enregistrer l’action',self.save_lesson)
        self.cancel_lesson=button('Annuler la leçon',self.cancel_draft)
        self.goal=QComboBox()
        self.goal.addItem('Atteindre les poses','pose')
        self.goal.addItem('Poses puis cube soulevé','lift')
        tools.addLayout(row(self.goal,self.add_pose,self.finish_lesson,self.cancel_lesson))
        root.addWidget(self.toolbox)
        self.toolbox.hide()
        self.tools_button.toggled.connect(self.toggle_tools)
        footer=QHBoxLayout()
        self.state=QLabel()
        self.state.setWordWrap(True)
        footer.addWidget(self.state,1)
        self.switch_view=button('Voir la scène',self.switch_stage)
        footer.addWidget(self.switch_view)
        root.addLayout(footer)

        v=QVBoxLayout(self.settings)
        v.addWidget(title('Compte ChatGPT'))
        self.account_status=QLabel()
        self.account_status.setWordWrap(True)
        v.addWidget(self.account_status)
        self.signin=button('Continuer avec ChatGPT',lambda:self.account_command('login'))
        self.signout=button('Se déconnecter',lambda:self.account_command('logout'))
        self.usage=button('Gérer mon utilisation',lambda:QDesktopServices.openUrl(QUrl('https://chatgpt.com/settings/usage')))
        v.addLayout(row(self.signin,self.signout,self.usage))
        self.signout.hide()
        v.addWidget(title('Machines de calcul'))
        self.targets=QVBoxLayout()
        v.addLayout(self.targets)
        self.mac=QCheckBox('Ce Mac · physique MuJoCo')
        self.mac.setChecked(True)
        self.targets.addWidget(self.mac)
        v.addLayout(row(button('Connecter un ordinateur…',self.pair),button('Exporter l’agent Windows…',self.export)))
        self.network=QLabel()
        self.network.setWordWrap(True)
        v.addWidget(self.network)
        self.until=QCheckBox('Arrêter à la première réussite')
        self.watch=QCheckBox('Voir les essais en direct')
        self.watch.setChecked(True)
        self.ball_training=QCheckBox('Mémoriser la prise de balle validée')
        for w in [self.until,self.watch,self.ball_training]:v.addWidget(w)
        self.run_request=QLabel()
        self.run_request.setWordWrap(True)
        v.addWidget(self.run_request)
        self.count=QLabel()
        self.count.setWordWrap(True)
        self.breakdown=QLabel()
        self.breakdown.setWordWrap(True)
        v.addWidget(self.count)
        v.addWidget(self.breakdown)
        self.views.valueChanged.connect(self.change_views)
        self.parallel.valueChanged.connect(self.change_parallel)
        self.reload_sidebar()
        self.action_list.currentItemChanged.connect(
            lambda item,_:self.select_action(item.data(Qt.UserRole)) if item else None)
        self.scenes.currentIndexChanged.connect(self.change);self.bots.currentIndexChanged.connect(self.select_bot)
        self.change()
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(40)
        self.panel=QTimer(self);self.panel.timeout.connect(self.refresh);self.panel.start(350)
        for lane in range(4):
            threading.Thread(target=self.local_loop,args=(lane,),daemon=True).start()
        self.refresh()

    def change_parallel(self,value):
        with self.manager.lock:
            if self.manager.run:self.manager.run['parallel']=value

    def toggle_editor(self,opened):
        self.edit_bar.setVisible(opened)
        self.exterior.placing=opened
        self.exterior.setCursor(Qt.CrossCursor if opened else Qt.ArrowCursor)
        self.edit_scene.setText('Terminer la modification' if opened else 'Modifier la scène')
        self.clear_gesture()
        if opened:
            self.tools_button.setChecked(False)
            self.stop_archive()
            self.tabs.setCurrentIndex(0)
            self.object_picker.setCurrentIndex(-1)
            self.state.setProperty('series',None)
            self.state.setText('Clique sur un élément puis sur la table, ou fais-le glisser.')
        else:self.state.clear()

    def select_for_placement(self,_):
        self.clear_gesture()
        self.place_selected=True
        self.state.setText(self.object_picker.currentText()+' · Clique sur la table.')

    def clear_gesture(self):
        self.place_selected=False
        self.pending_kind=None
        self.drag_origin=None
        self.preview_delta=None
        self.press_xy=None

    def change_views(self,value):
        self.direct.limit=value
        with self.manager.lock:
            if self.manager.run:self.manager.run['views']=value
        if self.tabs.currentWidget()==self.direct:self.direct.display(self.manager)

    def toggle_tools(self,opened):
        self.toolbox.setVisible(opened)
        if opened:
            self.edit_scene.setChecked(False)
            self.stop_archive();self.tabs.setCurrentIndex(0)
        self.refresh()

    def switch_stage(self):
        if self.tabs.currentWidget()==self.direct:self.tabs.setCurrentIndex(0)
        else:
            self.tools_button.setChecked(False)
            self.edit_scene.setChecked(False)
            self.tabs.setCurrentWidget(self.direct)
        self.refresh()

    def new_lesson(self):
        if not self.rig:return
        self.restart();self.draft=[]
        self.goal.setCurrentIndex(0)
        self.state.setText('Déplace le bras, puis clique sur « Mémoriser cette pose ».')
        self.refresh()

    def capture_pose(self):
        if self.draft is None or len(self.draft)>=6:return
        self.draft.append(self.d.qpos[self.rig.q].round(6).tolist())
        self.state.setText(f'{len(self.draft)} pose(s) mémorisée(s) sur 6')
        self.refresh()

    def cancel_draft(self):
        self.draft=None;self.state.setText('Leçon annulée');self.refresh()

    def save_lesson(self):
        if not self.draft:return
        name,ok=QInputDialog.getText(self,'Enregistrer l’action','Nom de l’action')
        if not ok or not name.strip():return
        try:item=self.store.add(name.strip(),self.draft,self.goal.currentData())
        except OSError as e:QMessageBox.warning(self,'Enregistrement impossible',str(e));return
        self.history.register(item);self.reload_sidebar(item['id']);self.select_action(item['id'])
        self.draft=None;self.state.setText('Action enregistrée');self.tools_button.setChecked(False);self.refresh()

    def add_previews(self,key,model,index):
        data=mj.MjData(model)
        if key in self.packs:reset(model,data,key)
        else:mj.mj_forward(model,data)
        with mj.Renderer(model,height=min(96,model.vis.global_.offheight),width=min(144,model.vis.global_.offwidth)) as renderer:
            icon=thumbnail(model,data,renderer)
            self.scenes.setItemIcon(index,icon)
            if key in self.packs:
                for body,bot,yaw in [('base','arm',110),('b_base','second',-70),('push_base','push',-80)]:
                    root_id=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,body)
                    if root_id>=0:self.preview_icons[key,bot]=thumbnail(model,data,renderer,model.body_rootid[root_id],yaw)
            else:
                roots={}
                for i in range(model.nu):
                    if model.actuator_trntype[i] in (mj.mjtTrn.mjTRN_JOINT,mj.mjtTrn.mjTRN_JOINTINPARENT):
                        root=int(model.body_rootid[model.jnt_bodyid[model.actuator_trnid[i,0]]])
                        if root not in roots:roots[root]=thumbnail(model,data,renderer,root)
                        self.preview_icons[key,i]=roots[root]
                    else:self.preview_icons[key,i]=icon

    def model_for_layout(self,key,layout):
        if key in self.packs:return scene_model(key,layout)
        edits=scene_objects.freeze(layout)
        if key in self.custom_models and not any(edits):return self.custom_models[key]
        return scene_objects.compile_scene('' if key=='empty' else key,*edits)

    def change(self,*_,layout=None):
        self.clear_gesture()
        self.tabs.setCurrentIndex(0)
        key=self.scenes.currentData()
        try:
            if layout is None:layout=self.history.layout(key)
            model=self.model_for_layout(key,layout)
            renderer=DisplayRenderer(model)
        except Exception as e:
            QMessageBox.warning(self,'Scène illisible',str(e));self.scenes.blockSignals(True);self.scenes.setCurrentIndex(self.scenes.findData(getattr(self,'key','solo')));self.scenes.blockSignals(False);return
        if self.live:self.live.close()
        self.layout_state=layout;self.key=key;self.m=model;self.live=renderer;self.d=mj.MjData(model)
        self.bots.blockSignals(True);self.bots.clear()
        if key not in self.packs:
            for i in range(self.m.nu):self.bots.addItem(self.m.actuator(i).name or f'Moteur {i+1}',i)
        else:
            self.bots.addItem('SO-101 gauche' if key=='duo' else 'SO-101','arm')
            if key=='duo':self.bots.addItem('SO-101 droit','second')
            if key=='mixed':self.bots.addItem('Pousseur','push')
        for i in range(self.bots.count()):
            icon=self.preview_icons.get((key,self.bots.itemData(i)))
            if icon:self.bots.setItemIcon(i,icon)
        self.bots.blockSignals(False)
        self.cam.azimuth=115;self.cam.elevation=-22;self.cam.distance=.74 if key=='solo' else .94
        self.cam.lookat[:]=[.13 if key=='solo' else .24,0,.13]
        if key not in self.packs:self.cam.lookat[:]=model.stat.center;self.cam.distance=max(.2,2*model.stat.extent)
        self.reload_objects()
        self.restart();self.select_bot()
    def select_bot(self,*_):
        self.clear_gesture()
        self.play=None;bot=self.bots.currentData()
        self.rig=Rig(self.m,bot=='second') if self.key in self.packs and bot!='push' else None
        for cmd,b in self.actions.items():
            b.setVisible(bool(self.rig) or cmd in ('left','right'))
        generic=self.key not in self.packs;self.actions['left'].setText('Diminuer' if generic else 'Base à gauche');self.actions['right'].setText('Augmenter' if generic else 'Base à droite')
        self.wrist_panel.setVisible(bool(self.rig));self.bots.setVisible(self.bots.count()>1)
        self.refresh()
    def import_scene(self):
        path,_=QFileDialog.getOpenFileName(self,'Ouvrir une scène MuJoCo','','Robot (*.xml *.urdf)')
        if not path:return
        try:model=mj.MjModel.from_xml_path(path)
        except Exception as e:QMessageBox.warning(self,'Modèle illisible',str(e));return
        key=str(Path(path).resolve())
        self.custom_models[key]=model
        i=self.scenes.findData(key)
        if i<0:self.scenes.addItem(Path(path).stem,key);i=self.scenes.count()-1
        self.add_previews(key,model,i)
        if self.scenes.currentIndex()==i:self.change()
        else:self.scenes.setCurrentIndex(i)
    def reload_objects(self,selected=None):
        self.object_picker.clear()
        labels={'blue_cube':'Cube bleu','ball':'Balle orange','base':'SO-101 gauche' if self.key=='duo' else 'SO-101','b_base':'SO-101 droit','push_base':'Pousseur'} if self.key in self.packs else {}
        counts={}
        for index,(kind,*_) in enumerate(self.layout_state.get('added',[])):
            counts[kind]=counts.get(kind,0)+1
            label=scene_objects.KINDS[kind][0]
            labels[scene_objects.added_name(kind,index)]=label if counts[kind]==1 else f'{label} {counts[kind]}'
        for i in range(1,self.m.nbody):
            if scene_objects.movable(self.m,i):
                name=self.m.body(i).name
                self.object_picker.addItem(labels.get(name,name),name)
        if selected:self.object_picker.setCurrentIndex(self.object_picker.findData(selected))
        for kind,action in self.kind_actions.items():
            preferred=scene_objects.KINDS[kind][5]
            exists=preferred and mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,preferred)>=0
            action.setEnabled(not exists and len(self.layout_state.get('added',[]))<scene_objects.LIMIT)

    def selected_addition(self):
        for index,(kind,*_) in enumerate(self.layout_state.get('added',[])):
            if scene_objects.added_name(kind,index)==self.object_picker.currentData():return index
        return None

    def update_object_menu(self):
        self.remove_object.setEnabled(self.selected_addition() is not None)

    def remove_selected_object(self):
        index=self.selected_addition()
        if index is None:return
        layout=copy.deepcopy(self.layout_state)
        layout['added'].pop(index)
        bot=self.bots.currentIndex()
        camera=(self.cam.azimuth,self.cam.elevation,self.cam.distance,self.cam.lookat.copy())
        try:
            self.model_for_layout(self.key,layout)
            self.history.save_layout(self.key,layout)
        except (ValueError,RuntimeError,sqlite3.Error) as error:
            self.state.setText(str(error))
            return
        self.change(layout=layout)
        self.bots.setCurrentIndex(bot)
        self.cam.azimuth,self.cam.elevation,self.cam.distance,self.cam.lookat[:]=camera
        self.state.setProperty('series',None)
        self.state.setText('Objet retiré')

    def begin_add(self,kind):
        self.clear_gesture()
        self.pending_kind=kind
        self.state.setText(f'{scene_objects.KINDS[kind][0]} · Clique sur la table pour l’ajouter.')

    def edit_object(self,xy):
        layout=copy.deepcopy(self.layout_state)
        coords=list(scene_objects.coordinates(xy))
        added=layout.setdefault('added',[])
        if self.pending_kind:
            name=scene_objects.added_name(self.pending_kind,len(added))
            added.append([self.pending_kind,*coords])
        else:
            name=self.object_picker.currentData()
            if not name:return
            for index,entry in enumerate(added):
                if scene_objects.added_name(entry[0],index)==name:
                    added[index]=[entry[0],*coords]
                    break
            else:layout.setdefault('moved',{})[name]=coords
        model=self.model_for_layout(self.key,layout)
        data=mj.MjData(model)
        # New primitives append a free joint. Preserve the running scene except for
        # the edited object, which starts upright and at rest at the chosen point.
        data.qpos[:self.m.nq]=self.d.qpos
        data.qvel[:self.m.nv]=self.d.qvel
        data.ctrl[:]=self.d.ctrl
        joint=model.body(name).jntadr[0]
        if joint>=0 and model.jnt_type[joint]==mj.mjtJoint.mjJNT_FREE:
            q=model.jnt_qposadr[joint]
            v=model.jnt_dofadr[joint]
            data.qpos[q:q+7]=model.qpos0[q:q+7]
            data.qvel[v:v+6]=0
        mj.mj_forward(model,data)
        renderer=DisplayRenderer(model)
        try:self.history.save_layout(self.key,layout)
        except Exception:
            renderer.close()
            raise
        self.live.close()
        self.layout_state=layout
        self.m,self.d,self.live=model,data,renderer
        if self.rig:self.rig=Rig(model,self.bots.currentData()=='second')
        self.reload_objects(name)
        self.clear_gesture()
        self.state.setText(self.object_picker.currentText()+' en place')
        self.refresh()

    def table_point(self,x,y):
        left,right=self.live.scene.camera
        origin=(left.pos+right.pos)*.5
        forward=left.forward
        up=left.up
        side=np.cross(forward,up)
        scale=(left.frustum_top-left.frustum_bottom)/left.frustum_near
        ray=forward + up*((.5-y)*scale) + side*((x-.5)*scale*self.exterior.source.width()/self.exterior.source.height())
        if ray[2]<-.001:return (origin-origin[2]*ray/ray[2])[:2]

    def edit_pointer(self,phase,x,y):
        if not self.edit_scene.isChecked() or self.exterior.source is None:return
        if not (0<=x<=1 and 0<=y<=1):
            if phase=='release':self.clear_gesture()
            return
        self.live.update_scene(self.d,camera=self.cam)
        point=self.table_point(x,y)
        if phase=='press':
            self.preview_delta=None
            self.drag_origin=None
            self.press_xy=(x,y)
            if self.pending_kind or self.place_selected:return
            ids=np.full(3,-1,np.int32)
            aspect=self.exterior.source.width()/self.exterior.source.height()
            body=mj.mjv_select(self.m,self.d,self.live.options,aspect,x,1-y,self.live.scene,
                               np.zeros(3),ids[:1],ids[1:2],ids[2:])
            if body>0:
                root=self.m.body(int(self.m.body_rootid[body])).name
                index=self.object_picker.findData(root)
                self.object_picker.setCurrentIndex(index)
                if index>=0 and point is not None:self.drag_origin=point
            return
        if self.press_xy is None:return
        if point is None:
            if phase=='release':self.clear_gesture()
            return
        if self.drag_origin is not None:
            start=np.array(self.press_xy)
            pixels=(np.array([x,y])-start)*[self.exterior.width(),self.exterior.height()]
            if np.linalg.norm(pixels)<QApplication.startDragDistance():
                self.preview_delta=None
                if phase=='release':self.clear_gesture()
                return
            self.preview_delta=point-self.drag_origin
            point=self.d.body(self.object_picker.currentData()).xpos[:2]+self.preview_delta
        if phase=='release':
            try:self.edit_object(point.tolist())
            except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))
            finally:self.clear_gesture()

    def restart(self):
        self.stop_archive()
        self.clear_gesture()
        self.play=None
        if self.key not in self.packs:mj.mj_resetData(self.m,self.d);mj.mj_forward(self.m,self.d)
        else:reset(self.m,self.d,self.key)
        self.state.setText('Importe un robot depuis Outils.' if self.key=='empty' else 'Position de départ')
    def move(self,cmd):
        self.stop_archive()
        self.play=None
        if not self.rig:
            if self.m.nu==0:return
            a=self.m.actuator('rotation').id if self.key=='mixed' else self.bots.currentData()
            low,high=self.m.actuator_ctrlrange[a] if self.m.actuator_ctrllimited[a] else (-10,10)
            self.d.ctrl[a]=np.clip(self.d.ctrl[a]+(.15 if cmd=='right' else -.15),low,high)
            self.state.setText(self.bots.currentText());return
        rig=self.rig;q=self.d.ctrl[rig.a].copy()
        if cmd in ('up','down','out','back'):
            p=rig.position(q);xy=rig.xy(p)-[.0388353,0]
            x=np.linalg.norm(xy)+.0388353+.015*((cmd=='out')-(cmd=='back'))
            z=p[2]+.015*((cmd=='up')-(cmd=='down'));res=rig.solve(q,x,max(.012,z),sum(q[1:4]))
            if abs(rig.position(res)[2]-z)>.005:self.state.setText('Limite de déplacement atteinte');return
            q=res
        elif cmd in ('left','right'):q[0]+=.14 if cmd=='right' else -.14
        elif cmd in ('open','close'):q[5]=1.20 if cmd=='open' else -.12
        else:q[4]+=.2 if cmd=='roll+' else -.2
        bounds=self.m.actuator_ctrlrange[rig.a];self.d.ctrl[rig.a]=np.clip(q,bounds[:,0],bounds[:,1]);self.state.setText(self.actions[cmd].text())
    def tick(self):
        try:
            if self.tabs.currentWidget()==self.direct:
                self.direct.display(self.manager);return
            if self.tabs.currentIndex()!=0 or self.reader is not None:return
            if self.edit_scene.isChecked():
                self.render_scene();return
            if self.trace_play:
                steps,states,start=self.trace_play
                step=steps[0]+(time.monotonic()-start)/self.m.opt.timestep
                index=max(0,min(len(steps)-1,int(np.searchsorted(steps,step,side='right'))-1))
                self.d.qpos[:]=states[index]
                mj.mj_forward(self.m,self.d)
                if step>=steps[-1]:self.state.setText('Relecture terminée')
                self.render_scene()
                return
            steps=max(1,round(.04/self.m.opt.timestep))
            for _ in range(min(steps,120)):
                if self.play is not None:
                    ctrl,idx=self.play
                    if idx==len(ctrl):
                        self.play=None;self.state.setText('Relecture terminée')
                    else:self.d.ctrl[:]=ctrl[idx];self.play=(ctrl,idx+1)
                mj.mj_step(self.m,self.d)
            self.render_scene()
        except Exception as e:
            self.timer.stop();self.state.setText('Simulation interrompue · '+str(e))
    def render_scene(self):
        for view,cam in [(self.exterior,self.cam),(self.wrist,self.rig.camera if self.rig else None)]:
            if cam is not None and view.isVisible():
                self.live.update_scene(self.d,camera=cam)
                if view==self.exterior and self.edit_scene.isChecked() and self.object_picker.currentData():
                    root=self.m.body(self.object_picker.currentData()).id
                    for geom in self.live.scene.geoms[:self.live.scene.ngeom]:
                        if geom.objtype==mj.mjtObj.mjOBJ_GEOM and self.m.body_rootid[self.m.geom_bodyid[geom.objid]]==root:
                            geom.rgba[:3]=geom.rgba[:3]*.68+np.array([.32,.25,.04])
                            if self.preview_delta is not None:geom.pos[:2]+=self.preview_delta
                view.picture(self.live.render(view.render_size(QSize(640,400))))
    def pair(self):
        try:link=self.manager.serve(self.tmp.name)
        except Exception as e:QMessageBox.warning(self,'Réseau indisponible',str(e));return
        QApplication.clipboard().setText(link);self.network.setText('Invitation copiée · colle-la dans l’agent du PC sur le même réseau.')
    def export(self):
        src=ASSETS.parent/'Agent_Windows.zip';dest,_=QFileDialog.getSaveFileName(self,'Exporter l’agent Windows',str(Path.home()/'Downloads'/'Agent_Windows.zip'),'ZIP (*.zip)')
        if dest:
            try:shutil.copyfile(src,dest);self.network.setText('Agent exporté. Sur le PC, extrais le ZIP puis ouvre « Connecter.cmd ».')
            except OSError as e:QMessageBox.warning(self,'Export impossible',str(e))
    def start_instruction(self,text=None,single=False):
        if self.draft is not None or not self.rig or self.reader is not None:return
        if self.manager.run and self.manager.run['active']:return
        text=self.instruction.text().strip() if text is None else text
        if not text:
            self.state.setText('Écris une consigne ou une question sur la scène.')
            return
        self.state.setProperty('series',None)
        self.edit_scene.setChecked(False)
        self.play=None
        try:
            self.seen,picture,crops=survey(self.m,self.rig,self.d,include_crops=True)
            self.balls=self.seen.pop('balle',[])
            image_paths=[]
            self.other_objects=len(crops)
            for i,crop in enumerate(crops):
                height,width=crop.shape[:2]
                path=str(Path(self.tmp.name)/f'objet-{i}.png')
                image=QImage(crop.data,width,height,crop.strides[0],QImage.Format_RGB888)
                if not image.scaled(224,224,Qt.KeepAspectRatio,Qt.SmoothTransformation).save(path):
                    raise OSError('Enregistrement de la vue impossible.')
                image_paths.append(path)
            self.wrist.picture(picture)
        except Exception as error:
            self.state.setText('Lecture de la caméra impossible · '+str(error))
            return
        payload={'text':text,'images':image_paths,'cubes':['cube '+c for c,points in self.seen.items() for _ in points]+['balle ou boule']*len(self.balls),
                 'lessons':[x['name'] for x in self.store.items.values() if not free_grasp.matches(x) and not ball_grasp.matches(x)]}
        self.pending_launch=None
        self.read_request(payload,single)

    def show_settings(self):
        self.settings.show()
        self.account_command('status')

    def account_command(self,action):
        if self.account_process:return
        try:node,bridge=language.runtime()
        except ValueError as error:
            self.account_status.setText(str(error));return
        child=QProcess(self)
        self.account_process=child
        self.signin.setEnabled(False);self.signout.setEnabled(False)
        self.account_status.setText('Autorise Hangar Robotique dans ton navigateur.' if action=='login' else 'Vérification du compte…')
        def finished(code):
            if self.account_process is not child:return
            self.account_process=None
            self.signin.setEnabled(True);self.signout.setEnabled(True)
            try:
                if code:raise ValueError(bytes(child.readAllStandardError()).decode(errors='replace')[:350] or 'Connexion ChatGPT indisponible.')
                session=json.loads(bytes(child.readAllStandardOutput()))
                sharing=session['sharing']
                self.account_status.setText('Abonnement ChatGPT connecté' if sharing else 'Autorise l’utilisation de ton abonnement.' if session['status']=='connected' else 'Compte ChatGPT à connecter')
                self.signin.setVisible(not sharing)
                self.signout.setVisible(session['status']=='connected')
            except (ValueError,KeyError) as error:self.account_status.setText(str(error))
            child.deleteLater()
        child.finished.connect(lambda code,_:finished(code))
        child.errorOccurred.connect(lambda error:finished(1) if error==QProcess.FailedToStart else None)
        child.start(node,[bridge,action])

    def read_request(self,payload,single=False):
        notes=self.notes.toPlainText().strip()
        if len(notes)>1500:
            self.state.setText('Les indications sont limitées à 1 500 caractères.');return
        payload['notes']=notes
        self.request_context=(payload['text'],single)
        reader=QProcess(self)
        self.reader=reader
        reader.finished.connect(lambda code,status:self.read_finished(reader,code))
        reader.errorOccurred.connect(lambda _:self.reader_error(reader))
        self.state.setProperty('series',None)
        self.state.setText('Interprétation de la consigne par ChatGPT…')
        self.refresh()
        folder=Path(self.tmp.name)/'interpretation'
        folder.mkdir(exist_ok=True)
        reader.setWorkingDirectory(str(folder))
        args=[] if getattr(sys,'frozen',False) else [str(Path(__file__).resolve())]
        reader.start(sys.executable,[*args,'--interpret'])
        reader.write(json.dumps(payload).encode())
        reader.closeWriteChannel()
        self.read_timeout.start(150000)

    def cancel_read(self):
        reader=self.reader
        if reader is not None:
            self.reader=None
            reader.kill()
            self.state.setText('ChatGPT n’a pas répondu à temps. Tu peux réessayer.')
            self.refresh()

    def reader_error(self,reader):
        if self.reader is reader and reader.error()==QProcess.FailedToStart:
            self.reader=None
            self.read_timeout.stop()
            self.state.setText('L’interpréteur ChatGPT ne peut pas démarrer · '+reader.errorString())
            reader.deleteLater()
            self.refresh()

    def read_finished(self,reader,code):
        reader.deleteLater()
        if self.reader is not reader:return
        self.read_timeout.stop()
        self.reader=None
        self.refresh()
        try:
            if code:
                message=bytes(reader.readAllStandardError()).decode(errors='replace').strip()
                if len(message)>800:
                    limited=any(word in message.lower() for word in ('usage limit','quota','rate limit'))
                    message='Limite d’utilisation de ChatGPT atteinte.' if limited else 'ChatGPT n’a pas pu interpréter la consigne. Vérifie la connexion à ChatGPT.'
                raise ValueError(message or 'La connexion à ChatGPT est indisponible.')
            plan=language.decode(bytes(reader.readAllStandardOutput()))
            if plan['skill']=='unsupported':raise ValueError(plan['clarification'] or 'Cette consigne dépasse les gestes disponibles.')
            self.last_model=plan.get('model','')
            adjustments=coaching.validate(plan.get('adjustments'))
            if self.pending_launch:
                item,avoid,title,single=self.pending_launch
                self.pending_launch=None
                self.launch(item,self.watch.isChecked() or single,avoid,request=title,adjustments=adjustments,single=single)
            else:self.apply_plan(plan,*self.request_context)
        except (ValueError,TypeError,KeyError) as error:
            self.state.setText(str(error))

    def apply_plan(self,plan,request=None,single=False):
        skill,target,avoid=plan['skill'],plan['target'],plan['avoid']
        observation=plan['observation'].strip()
        colors={'blue_cube':'bleu','red_cube':'rouge'}
        if plan.get('adjustments') and skill not in ('grasp','liftHighest','displace','optimize','lesson','unsupported'):
            raise ValueError('Ces indications s’appliquent aux essais d’entraînement.')
        if skill=='inspect':
            if target in colors:
                color=colors[target]
                self.state.setText('Cube '+color+(' repéré par la caméra.' if color in self.seen else ' non confirmé dans les vues de la caméra.')+' '+observation)
            else:self.state.setText('Caméra · '+observation)
            return
        if skill=='unsupported':
            raise ValueError(plan['clarification'] or 'Précise le geste souhaité.')
        if avoid!='none':
            if avoid!='red_cube':raise ValueError('Je ne sais pas encore respecter cette contrainte de contact.')
            if 'rouge' in self.seen:raise ValueError('Cube rouge repéré par la caméra. Son évitement reste à configurer.')
        motions={'rollLeft':'roll-','rollRight':'roll+',**{k:k for k in self.actions}}
        if skill in motions:
            if target!='none':raise ValueError('Précise le mouvement du bras ou de la pince.')
            self.tabs.setCurrentIndex(0)
            self.move(motions[skill])
            return
        if skill=='lesson':
            items=[v for v in self.store.items.values() if v['name']==plan['lesson']]
            if len(items)!=1:raise ValueError('Précise le nom de la leçon à lancer.')
            item=items[0]
        elif skill=='grasp' and target=='ball':
            if len(self.balls)!=1 or not self.has_ball():
                raise ValueError('La caméra doit repérer une balle orange pour lancer cette prise.')
            item=self.store.items.get(ball_grasp.ID) or {'id':ball_grasp.ID,'goal':ball_grasp.GOAL,'name':ball_grasp.NAME,'learned':{}}
        elif skill in ('grasp','liftHighest','displace','optimize'):
            if target=='any_cube' and sum(map(len,self.seen.values()))==1:
                target=next(k for k,c in colors.items() if c in self.seen)
            if target not in colors:raise ValueError('Précise une cible que la caméra peut localiser pour la pince.')
            color=colors[target]
            if color not in self.seen:raise ValueError('Cube '+color+' non confirmé dans les vues de la caméra.')
            if len(self.seen[color])!=1:raise ValueError('Plusieurs cubes de cette couleur sont visibles. La cible est ambiguë.')
            if color!='bleu':raise ValueError('La caméra repère le cube rouge. Les essais de manipulation disponibles concernent le cube bleu.')
            if skill=='optimize':
                item=spatial_goal.make(plan.get('objective'))
                item=self.store.items.get(item['id'],item)
            else:
                goal={'grasp':free_grasp.GOAL,'liftHighest':free_grasp.HEIGHT_GOAL,'displace':free_grasp.DISPLACE_GOAL}[skill]
                identifier,name=free_grasp.OBJECTIVES[goal]
                item=self.store.items.get(identifier) or {'id':identifier,'goal':goal,'name':name,'learned':{}}
        else:raise ValueError('Ce mouvement demande une nouvelle compétence.')
        if self.launch(item,self.watch.isChecked() or single,avoid=='red_cube',observation,request or self.instruction.text().strip(),adjustments=plan.get('adjustments'),single=single):
            if ball_grasp.matches(item):return
            if item['id'] not in self.store.items:
                self.store.items[item['id']]=item
                self.store.write()

    def has_ball(self):
        return mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_GEOM,'ball_surface')>=0

    def start_series(self,checked=False,*,single=False):
        if self.selected is None:self.start_instruction();return
        title,item=self.history.action(self.selected)
        if self.replay_room:
            key,bot=self.replay_room
            self.show_layout(key,self.history.layout(key))
            self.bots.setCurrentIndex(bot)
            self.restart()
        avoid=self.selected.endswith('/avoid-red')
        notes=self.notes.toPlainText().strip()
        context=self.history.context(self.selected)
        saved=json.loads(context['coaching']) if context else {}
        changed=notes!=saved.get('notes','') or saved.get('interpreter')!=language.REVISION
        self.last_model=saved.get('model','')
        if changed and (free_grasp.matches(item) or ball_grasp.matches(item)):
            self.start_instruction(text=title,single=single)
            return
        if changed and notes:
            self.edit_scene.setChecked(False)
            self.pending_launch=(item,avoid,title,single)
            self.read_request(dict(text=title,images=[],cubes=[],lessons=[],notesOnly=True))
            return
        self.launch(item,self.watch.isChecked() or single,avoid,request=title,single=single,
                    adjustments=saved.get('adjustments') if notes else None)

    def launch(self,item,live,avoid_red=False,observation='',request='',adjustments=None,single=False):
        if not self.rig:return
        enabled={key for key,box in self.peers.items() if box.isChecked() and box.isEnabled()}
        if self.mac.isChecked():enabled.add('local')
        lesson={k:item[k] for k in ('id','poses','goal','objective') if k in item} if item else None
        if avoid_red and lesson:lesson['avoid_red']=True
        if ball_grasp.matches(lesson):
            if not self.has_ball():
                self.state.setText('Ajoute une balle orange à la scène.');return False
            lesson['ball_xy']=self.d.body('ball').xpos[:2].tolist()
            lesson['training']=self.ball_training.isChecked()
        if free_grasp.matches(lesson) or ball_grasp.matches(lesson):
            lesson['placement']=self.d.body('blue_cube').xpos[:2].tolist()
        slot=self.key+':'+self.rig.prefix
        seed=item['learned'].get(slot,{}).get('params') if item else None
        key=action_key(item,avoid_red)
        prior=self.history.best(key,self.key,self.rig.prefix=='b_')
        learned=item['learned'].get(slot,{}) if item and not avoid_red else {}
        if prior is None and item and item.get('goal')==free_grasp.GOAL:prior=self.history.best(key)
        if avoid_red:seed=None
        if prior and (not seed or (prior['ok'],prior['score']) >= (learned.get('ok',False),learned.get('score',-float('inf')))):
            result=json.loads(prior['result'])
            seed=result.get('used') or json.loads(prior['params'])
        if item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL):
            current_xy=self.rig.xy(self.d.body('blue_cube').xpos)
            lesson['relative_xy']=current_xy.tolist()
            transfer=self.history.transferable_grasp(key,current_xy,adjustments)
            legacy_seed=seed if not prior and learned.get('ok') else None
            seed=transfer or legacy_seed or free_grasp.grasp_proposal()
        procedure=(adjustments or {}).get('procedure')
        if procedure=='visual_grasp' and not (item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL) or item is None):
            self.state.setText('La séquence de prise visuelle demande une consigne de prise du cube.');return False
        if item and item.get('poses') and ((adjustments or {}).get('search') or procedure):
            self.state.setText('Une leçon de poses ne recherche pas de cible. Choisis une consigne de prise pour guider la recherche.')
            return False
        layout=copy.deepcopy(self.layout_state)
        for obj in ('blue_cube','ball'):
            if mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,obj)<0:continue
            xy=self.d.body(obj).xpos[:2].tolist()
            for index,entry in enumerate(layout.get('added',[])):
                if scene_objects.added_name(entry[0],index)==obj:
                    layout['added'][index]=[entry[0],*xy]
                    break
            else:layout.setdefault('moved',{})[obj]=xy
        try:
            self.manager.start(self.key,self.rig.prefix=='b_',enabled,1 if single else self.maximum.value(),(ball_grasp.matches(lesson) or self.until.isChecked()),lesson,live,seed,self.views.value(),request or (item['name'] if item else BUILTIN_NAME),key,item,layout=layout,parallel=self.parallel.value(),notes=self.notes.toPlainText().strip(),adjustments=adjustments,interpreter=language.REVISION,model_name=getattr(self,'last_model',''))
            self.stop_archive()
            self.edit_scene.setChecked(False)
            self.selected=key
            self.reload_sidebar(key)
            self.summary_version=None
            self.tools_button.setChecked(False)
            self.state.setProperty('series',self.manager.run['session'] if not live else None)
            self.state.setText('' if live else 'Calcul en cours…')
            if live:
                self.direct.begin(self.manager.run,observation);self.tabs.setCurrentWidget(self.direct)
            else:self.tabs.setCurrentIndex(0)
            self.refresh()
            return True
        except (ValueError,sqlite3.Error) as e:
            self.count.setText(str(e));self.state.setText(str(e));return False
    def local_loop(self,lane):
        while not self.exiting.is_set():
            job=self.manager.pulse('local','Ce Mac','CPU',lane=lane)
            if not job:self.exiting.wait(.12);continue
            try:
                params=job['params'] if job['lesson'] else self.metal.choose(job['params'])
                with self.manager.lock:
                    current=self.manager.run
                    if not current or job['id'] not in current['leases']:continue
                    if current['seed'] is not None and job['params'] and job['params'][0]==current['seed']:
                        params[0]=current['seed']
                    current['leases'][job['id']]['params']=params
                def frame(step,total,q,stage=''):
                    return self.manager.frame('local',job['id'],step,total,q.tolist(),stage)
                results=cpu_batch(job['scene'],job['second'],params,job['lesson'],frame if job['live'] else None,record=job.get('record',False),layout=job.get('layout'),adjustments=job.get('adjustments'))
                self.manager.finish('local',job['id'],results)
            except Exception as e:self.manager.finish('local',job['id'],[],str(e))
    def refresh(self):
        with self.manager.lock:
            r=self.manager.run;busy=bool(r and r['active'])
            for ident,peer in self.manager.peers.items():
                if ident=='local':continue
                if ident not in self.peers:
                    box=QCheckBox();box.setChecked(True);self.targets.addWidget(box);self.peers[ident]=box
                online=time.monotonic()-peer['seen']<15
                box=self.peers[ident];box.setText(peer['name']+' · '+peer['backend']+('' if online else ' · hors ligne'));box.setEnabled(online and not busy)
            if r:
                self.run_request.setText(r['request'])
                text='En cours' if busy else 'Terminé' if r['wins'] or r['completed']==r['limit'] else 'Arrêté'
                if r['error']:text='Erreur · '+r['error']
                self.count.setText(f"{text}   ·   {r['completed']} essais   ·   {spatial_goal.summary(r)}")
                info=[f"{self.manager.peers.get(p,{}).get('name','Machine')} : {n}" for p,n in r['counts'].items()]
                if busy and not any(p=='local' or time.monotonic()-self.manager.peers.get(p,{}).get('seen',0)<15 for p in r['allowed']):
                    info.append('En attente d’une machine sélectionnée')
                self.breakdown.setText('    '.join(info))
            self.replay.setEnabled(bool(r and r['best'] and not busy));self.end.setEnabled(busy)
            any_enabled=self.mac.isChecked() or any(b.isChecked() and b.isEnabled() for b in self.peers.values())
            self.begin.setEnabled(bool(self.rig) and not busy and any_enabled)
            reading=self.reader is not None
            if reading:self.begin.setEnabled(False);self.replay.setEnabled(False)
            self.ball_training.setVisible(bool(self.rig) and self.has_ball())
            self.ball_training.setEnabled(not busy and not reading and not self.draft)
            self.manual.setEnabled(not reading)
            drafting=self.draft is not None
            editable=not (busy or drafting or reading)
            self.notes.setReadOnly(not editable)
            self.notes.setVisible(editable or bool(self.notes.toPlainText().strip()))
            self.execute_here.setEnabled(editable and any_enabled and bool(self.rig))
            self.edit_scene.setEnabled(editable)
            self.object_picker.setEnabled(editable and self.object_picker.count()>0)
            self.add_object.setEnabled(editable)
            for w in [self.instruction,self.try_instruction]:w.setEnabled(bool(self.rig) and not busy and not drafting and not reading)
            self.new_action.setVisible(not drafting);self.new_action.setEnabled(bool(self.rig) and not busy and not reading)
            self.tools_button.setEnabled(not busy and not reading and not drafting)
            for w in [self.goal,self.add_pose,self.finish_lesson,self.cancel_lesson]:w.setVisible(drafting)
            self.add_pose.setEnabled(drafting and len(self.draft)<6)
            self.finish_lesson.setEnabled(bool(self.draft))
            for w in [self.mac,self.until,self.maximum,self.watch,self.action_list,self.compose]:w.setEnabled(not busy and not drafting and not reading)
            for w in [self.scenes,self.bots,self.importer]:w.setEnabled(not busy and not drafting and not reading)
            self.reset_button.setEnabled(not busy and not drafting and not reading)
            written=self.selected is None
            self.instruction.setVisible(written and not busy)
            self.active_request.setVisible(busy)
            if busy:self.active_request.setText(r['request'])
            self.direct.objective.setVisible(False)
            self.begin.setVisible(not busy)
            self.begin.setEnabled(bool(self.rig) and any_enabled and not (drafting or reading or busy))
            self.end.setVisible(busy)
            self.refresh_action(r,busy,reading,drafting)
            self.switch_view.setVisible(bool(r and self.selected==r.get('action') and r['live'] and self.direct.session==r['session'] and not (busy or drafting or reading)))
            self.switch_view.setText('Voir la scène' if self.tabs.currentWidget()==self.direct else 'Revoir les essais')
            if r and not r['live'] and not reading and self.state.property('series')==r['session']:
                self.state.setText(self.count.text())
            if drafting:self.begin.setEnabled(False);self.replay.setEnabled(False)
            if r and not busy and r['best'] and r['lesson'] and self.saved_session!=r['session']:
                if ball_grasp.matches(r['lesson']):
                    if not (r['lesson'].get('training') and r['best_ok']):
                        self.saved_session=r['session'];return
                    if ball_grasp.ID not in self.store.items:
                        self.store.items[ball_grasp.ID]={'id':ball_grasp.ID,'goal':ball_grasp.GOAL,'name':ball_grasp.NAME,'learned':{}}
                        self.store.write()
                if r['lesson']['id'] not in self.store.items or r['lesson'].get('avoid_red'):
                    self.saved_session=r['session'];return
                item=self.store.items[r['lesson']['id']];slot=r['scene']+(':'+'b_' if r['second'] else ':')
                best=r['best']
                previous=item['learned'].get(slot,{})
                if (r['best_ok'],best[0])>(previous.get('ok',False),previous.get('score',-float('inf'))):
                    item['learned'][slot]={'score':best[0],'params':r['used'] if ball_grasp.matches(item) else best[1],'ok':r['best_ok']}
                    try:self.store.write()
                    except OSError as e:self.breakdown.setText('Sauvegarde impossible · '+str(e))
                self.saved_session=r['session']
    def reload_sidebar(self,selected=None):
        self.action_list.blockSignals(True)
        self.action_list.clear()
        for key,title_text in self.history.actions():
            row=QListWidgetItem(title_text)
            row.setData(Qt.UserRole,key)
            self.action_list.addItem(row)
            if key==selected:self.action_list.setCurrentItem(row)
        if selected is None:self.action_list.setCurrentRow(-1)
        self.action_list.blockSignals(False)

    def stop_archive(self):
        self.trace_play=None
        self.replay_source=None
        self.replay_room=None
        self.play=None

    def select_action(self,key):
        self.edit_scene.setChecked(False)
        self.stop_archive()
        self.selected=key
        context=self.history.context(key) if key else None
        self.notes.setPlainText(json.loads(context['coaching']).get('notes','') if context else '')
        self.state.setProperty('series',None)
        self.tabs.setCurrentIndex(0)
        self.tools_button.setChecked(False)
        self.summary_version=None
        if key is None:
            self.show_layout(self.key,self.history.layout(self.key))
            self.action_list.setCurrentRow(-1)
            self.instruction.clear()
            self.state.clear()
        else:
            self.restore_action_scene(key)
        self.refresh()
        if key is None:self.instruction.setFocus()

    def select_example(self):
        self.history.register(None)
        key=action_key(None)
        self.reload_sidebar(key)
        self.select_action(key)

    def show_layout(self,key,layout):
        index=self.scenes.findData(key)
        if index!=self.scenes.currentIndex() or self.layout_state!=layout:
            self.scenes.blockSignals(True)
            self.scenes.setCurrentIndex(index)
            self.scenes.blockSignals(False)
            self.change(layout=layout)

    def restore_action_scene(self,key):
        self.stop_archive()
        context=self.history.context(key)
        if context and context['scene'] not in self.packs:
            self.state.setText('Le modèle local de cette scène est requis.');return
        if context:
            lesson=json.loads(context['lesson'])
            # A visual skill can be tried in the room currently on screen.
            keep_room=bool(self.rig) and (free_grasp.matches(lesson) or (ball_grasp.matches(lesson) and self.has_ball()))
            room=self.key if keep_room else context['scene']
            self.show_layout(room,self.history.layout(room))
            if not keep_room:self.bots.setCurrentIndex(int(context['second']))
            self.restart()
        self.state.clear()

    def refresh_action(self,run,busy,reading,drafting):
        key=self.selected
        self.details.setVisible(bool(key) and not drafting)
        version=(key,run['session'] if run else None,run['completed'] if run else 0,busy)
        if version!=self.summary_version:
            self.summary_version=version
            self.total=self.history.count(key) if key else 0
            self.leader=self.history.best(key) if key else None
            name,definition=self.history.action(key) if key else ('Nouvelle consigne',None)
            self.execute_here.setVisible(bool(self.total) and (free_grasp.matches(definition) or ball_grasp.matches(definition)) and not busy)
            self.action_title.setText(run['request'] if busy and run and run.get('action')==key else name)
            lines=[f'{self.total} essais enregistrés' if self.total!=1 else '1 essai enregistré']
            if self.leader:
                best=result_text(self.leader,json.loads(self.leader['lesson']))
                lines.append(f"Meilleur · essai {self.leader['num']} · {best}")
            if definition and definition.get('learned') and not self.total:
                records=[entry for entry in definition['learned'].values() if 'score' in entry]
                if records:
                    record=max(records,key=lambda e:(e.get('ok',False),e['score']))
                    lines.append('Meilleur antérieur · '+result_text(dict(record,measured=True,ok=record.get('ok',False)),definition))
                else:lines.append('Paramètres antérieurs disponibles')
            self.record_label.setText('   ·   '.join(lines))
        self.limit_label.setText('Essais à ajouter' if self.total else 'Maximum d’essais')
        self.begin.setText('Réentraîner' if key and self.total else 'Lancer les essais')
        self.replay.setVisible(bool(self.leader) and not busy and not drafting)
        self.replay.setEnabled(not reading)
        self.history_button.setEnabled(bool(self.total) and not (busy or reading))
        self.delete_button.setEnabled(not (busy or reading or drafting))
        self.active_request.setVisible(False)

    def browse_history(self):
        if not self.selected:return
        dialog=TrialBrowser(self,self.history,self.selected,self.action_title.text(),self.play_trial)
        dialog.exec()

    def delete_action(self):
        key=self.selected
        if not key:return
        title,item=self.history.action(key)
        answer=QMessageBox.question(self,'Supprimer l’action',f'Supprimer « {title} » et tous ses essais enregistrés ?',
            QMessageBox.Yes|QMessageBox.Cancel,QMessageBox.Cancel)
        if answer!=QMessageBox.Yes:return
        with self.manager.lock:
            if self.manager.run and self.manager.run['active']:return
            self.history.delete(key)
            if self.manager.run and self.manager.run.get('action')==key:self.manager.run=None
            if item and item['id'] in self.store.items:
                remaining=dict(self.history.actions())
                if item['id'] not in remaining and item['id']+'/avoid-red' not in remaining:
                    del self.store.items[item['id']]
                    self.store.write()
                elif key==item['id']:
                    self.store.items[item['id']]['learned'].clear()
                    self.store.write()
        self.reload_sidebar()
        self.select_action(None)

    def show_best(self):
        if self.selected and self.leader:
            self.play_trial(self.selected,self.leader['num'])

    def play_trial(self,key,num):
        self.edit_scene.setChecked(False)
        trial=self.history.trial(key,num)
        if not trial:return
        if trial['scene'] not in self.packs:
            self.state.setText('Le modèle local de cette scène est requis pour la relecture.');return
        original_room=self.replay_room or (self.key,self.bots.currentIndex())
        self.stop_archive()
        self.show_layout(trial['scene'],json.loads(trial['layout']))
        self.bots.setCurrentIndex(int(trial['second']))
        self.tabs.setCurrentIndex(0)
        self.state.setProperty('series',None)
        if trial['trace']:
            steps,positions=self.history.decode(trial['trace'])
            self.trace_play=(steps,positions,time.monotonic())
            self.state.setText(f'Relecture · essai {num}')
        else:
            _,_,self.d,commands=prepare(trial['scene'],bool(trial['second']),[json.loads(trial['params'])],json.loads(trial['lesson']),self.layout_state,json.loads(trial['coaching']).get('adjustments'))
            self.play=(commands[0],0)
            self.state.setText(f'Reconstitution MuJoCo · essai {num}')
        self.replay_room=original_room
        self.replay_source=(key,num)
        self.tick()
    def closeEvent(self,event):
        self.read_timeout.stop()
        if self.account_process:
            self.account_process.kill();self.account_process.waitForFinished(1000)
        if self.reader is not None:
            reader=self.reader;self.reader=None;reader.kill();reader.waitForFinished(1000)
        self.exiting.set();self.manager.stop();self.timer.stop();self.panel.stop()
        if self.manager.server:self.manager.server.shutdown();self.manager.server.server_close()
        self.direct.close_renderer()
        if self.live:self.live.close()
        self.tmp.cleanup();super().closeEvent(event)

def main():
    app=QApplication(sys.argv);app.setApplicationName('Hangar Robotique')
    apply_theme(app)
    window=App();window.show();return app.exec()
if __name__=='__main__':sys.exit(main())
