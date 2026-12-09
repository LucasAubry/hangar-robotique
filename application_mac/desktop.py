import sys
from application_mac import language

import copy
import math
import re
from uuid import uuid4
import json
import sqlite3
import os, shutil, tempfile, threading, time
from functools import partial
from pathlib import Path
import numpy as np
import mujoco as mj
from PySide6.QtCore import Qt,QTimer,QPoint,QPointF,QRectF,QSize,QStandardPaths,QSettings,QByteArray,Signal,QProcess,QUrl
from PySide6.QtGui import QImage,QPixmap,QDesktopServices,QPainter,QColor,QIcon,QPen
from PySide6.QtWidgets import (QApplication,QFormLayout,QTextEdit,QPlainTextEdit,QMenu,QWidget,QScrollArea,QBoxLayout,QLayout,QLabel,QLineEdit,QPushButton,QComboBox,QVBoxLayout,QHBoxLayout,QGridLayout,QStackedWidget,QDialog,QCheckBox,QSpinBox,QFileDialog,QInputDialog,QMessageBox,QFrame,QSizePolicy,QListWidget,QListWidgetItem)
from entrainement.physics import SCENES,Rig,HOME,load,reset,prepare,cpu_batch,ASSETS,place_cube,scene_model
from entrainement import scene_objects
from application_mac import session_history
from entrainement import coaching
from entrainement import motion_plan
from entrainement import grasp_network
from entrainement import approach_network
from entrainement import motor_policy
from entrainement import world_model
from entrainement import body_model
from entrainement import lessons
from entrainement import free_grasp
from entrainement import spatial_goal
from entrainement import ball_grasp
from entrainement.wrist_vision import survey, catalog_kind
from application_mac.cluster import Coordinator
from application_mac.brain_library import BrainLibrary
from application_mac.body_discovery_ui import BodyDiscovery
from application_mac.trial_history import action_key,result_text,BUILTIN_NAME
from application_mac.history_view import TrialBrowser
from application_mac.live_view import LiveView,pose_between,success_rate
from application_mac.network_view import NetworkView
from application_mac.judgment_ui import JudgmentBar
from application_mac.metal_screen import MetalScreen
from application_mac.previews import thumbnail
from application_mac.display_renderer import DisplayRenderer
from application_mac.theme import STYLE,apply_theme

def any_cube_request(text):
    words = ' '.join(text.casefold().strip(' .!?').split())
    match = re.fullmatch(r'(?:attrape|attraper|prends?|prendre|saisis|saisir|ramasse) un cube(?: (rouge|bleu))?', words)
    return {None:'any_cube','rouge':'red_cube', 'bleu':'blue_cube'}[match[1]] if match else None


class ChatReply(QTextEdit):
    def __init__(self):
        super().__init__()
        self.setReadOnly(True)
        self.setAccessibleName('Réponse du robot')
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.document().documentLayout().documentSizeChanged.connect(self.fit_reply)

    def fit_reply(self,size):
        line=self.fontMetrics().lineSpacing()
        self.setFixedHeight(min(4*line+2,max(line+2,math.ceil(size.height())+2)))

    def show_reply(self,text):
        self.setPlainText(text)
        self.verticalScrollBar().setValue(0)
        self.setVisible(bool(text))


def button(text,callback):
    b=QPushButton(text);b.clicked.connect(callback);return b
def row(*items):
    layout=QHBoxLayout()
    for item in items:layout.addWidget(item)
    return layout
def object_icon(kind):
    icon=QPixmap(26,26)
    icon.fill(Qt.transparent)
    paint=QPainter(icon)
    paint.setRenderHint(QPainter.Antialiasing)
    color=QColor.fromRgbF(*scene_objects.KINDS[kind][4][:3])
    paint.setPen(color.lighter(155))
    paint.setBrush(color)
    if kind=='pebble':paint.drawEllipse(2,6,22,14)
    elif kind=='ball':paint.drawEllipse(3,3,20,20)
    elif kind=='cylinder':
        paint.drawRoundedRect(4,4,18,18,4,4)
        paint.drawEllipse(4,3,18,7)
    else:
        paint.drawRect(4,5,17,17)
        paint.drawLine(4,5,8,2)
        paint.drawLine(8,2,24,2)
        paint.drawLine(24,2,21,5)
    paint.end()
    return QIcon(icon)


def title(text):
    l=QLabel(text);l.setObjectName('heading');return l

class View(QLabel):
    pointer=Signal(str,float,float)
    delete_selected=Signal()
    reset_selected=Signal()
    def __init__(self,orbit=None):
        super().__init__();self.orbit=orbit;self.placing=False;self.source=None
        self.height_anchor=None
        self.ring_heading=0.
        self.setMinimumSize(120,115);self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        self.setStyleSheet('background:#10151a;border:1px solid #36424d;border-radius:2px')
    def handle_center(self):
        if not self.placing or self.height_anchor is None:return None
        pix=self.pixmap()
        if pix is None or pix.isNull():return None
        size=pix.deviceIndependentSize()
        u,v=self.height_anchor
        return QPointF((self.width()-size.width())*.5+u*size.width(),
                       (self.height()-size.height())*.5+v*size.height())

    def height_handle(self):
        center=self.handle_center()
        if center is None:return QRectF()
        image_top=(self.height()-self.pixmap().deviceIndependentSize().height())*.5
        top=center.y()-59 if center.y()-image_top>=60 else center.y()+13
        return QRectF(center.x()-10,top,20,46)

    def rotation_ring(self):
        center=self.handle_center()
        if center is None:return QRectF()
        radius=36.
        height=radius*max(.35,abs(math.sin(math.radians(self.orbit.elevation))))
        return QRectF(center.x()-radius,center.y()-height,2*radius,2*height)

    def ring_vector(self,pos):
        ring=self.rotation_ring()
        if ring.isEmpty():return 0.,0.
        return ((pos.x()-ring.center().x())/(ring.width()*.5),
                (ring.center().y()-pos.y())/(ring.height()*.5))

    def tilt_handle(self):
        center=self.handle_center()
        if center is None:return QRectF()
        # Keep the grip clear of the vertical arrow and the flat rotation ring.
        dx=36 if center.x()+48<self.width() else -36
        dy=-33 if center.y()>45 else 33
        return QRectF(center.x()+dx-10,center.y()+dy-10,20,20)

    def keyPressEvent(self,event):
        if self.placing and event.modifiers()==Qt.NoModifier:
            if event.key() in (Qt.Key_Delete,Qt.Key_Backspace,Qt.Key_R):
                if not event.isAutoRepeat():
                    if event.key()==Qt.Key_R:self.reset_selected.emit()
                    else:self.delete_selected.emit()
                event.accept()
                return
        super().keyPressEvent(event)

    def paintEvent(self,event):
        super().paintEvent(event)
        handle=self.height_handle()
        if handle.isEmpty():return
        x=handle.center().x()
        top,bottom=handle.top()+4,handle.bottom()-4
        painter=QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        ring=self.rotation_ring()
        for color,width in (('#403019',5),('#ffbe64',2.5)):
            painter.setPen(QPen(QColor(color),width))
            painter.drawEllipse(ring)
        marker=ring.center()+QPointF(math.cos(self.ring_heading)*ring.width()*.5,
                                    -math.sin(self.ring_heading)*ring.height()*.5)
        painter.setBrush(QColor('#ffbe64'))
        painter.setPen(QPen(QColor('#403019'),1.5))
        painter.drawEllipse(marker,4.,4.)
        for color,width in (('#183049',6),('#7fd9ff',3)):
            painter.setPen(QPen(QColor(color),width,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
            painter.drawLine(QPointF(x,top),QPointF(x,bottom))
            for tip,inset in ((top,6),(bottom,-6)):
                painter.drawLine(QPointF(x-5,tip+inset),QPointF(x,tip))
                painter.drawLine(QPointF(x+5,tip+inset),QPointF(x,tip))
        grip=self.tilt_handle()
        painter.setBrush(QColor('#153d30'))
        painter.setPen(QPen(QColor('#81e8ac'),2))
        painter.drawEllipse(grip.adjusted(1,1,-1,-1))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(grip.adjusted(6,1,-6,-1))
        painter.drawLine(grip.center()-QPointF(8,0),grip.center()+QPointF(8,0))
        painter.end()

    def send_pointer(self,phase,pos):
        pix=self.pixmap()
        if pix is None or pix.isNull():return
        size=pix.deviceIndependentSize()
        x=(pos.x()-(self.width()-size.width())/2)/size.width()
        y=(pos.y()-(self.height()-size.height())/2)/size.height()
        self.pointer.emit(phase,x,y)
    def mousePressEvent(self,e):
        self.prev=e.position()
        self.drag_object=False
        if self.placing and e.button()==Qt.LeftButton:
            phase='press'
            if self.tilt_handle().contains(e.position()):
                phase='tilt_press'
            elif self.height_handle().contains(e.position()):
                phase='height_press'
            elif self.height_anchor is not None:
                vx,vy=self.ring_vector(e.position())
                if abs(math.hypot(vx,vy)-1.)<.20:phase='turn_press'
            self.send_pointer(phase,e.position())
    def mouseReleaseEvent(self,e):
        if self.placing and e.button()==Qt.LeftButton:self.send_pointer('release',e.position())
    def mouseMoveEvent(self,e):
        if self.placing and e.buttons()&Qt.LeftButton and getattr(self,'drag_object',False):
            self.send_pointer('drag',e.position())
        elif self.orbit and e.buttons()&((Qt.LeftButton|Qt.RightButton) if self.placing else Qt.LeftButton):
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
        super().__init__();self.setWindowTitle('Hangar Robotique')
        self.local_lanes={}
        self.local_target=1
        self.metal=MetalScreen();self.exiting=threading.Event();self.tmp=tempfile.TemporaryDirectory()
        self.packs={k:v for k,v in SCENES.items() if (ASSETS/(k+'.xml')).is_file()}
        location=Path(QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation))/('Atelier robotique' if self.packs else 'Hangar Robotique')/'actions.json'
        self.brains=BrainLibrary(library or location,include_builtin=bool(self.packs))
        self.rooms=self.brains.rooms
        self.preferences=QSettings(str(self.brains.original.with_name('reglages.ini')),QSettings.IniFormat)
        profiles=self.brains.profiles()
        selected=self.preferences.value('activeBrain','original',type=str)
        self.brain_id=selected if selected in profiles else next(iter(profiles))
        self.store,self.history=self.brains.open(self.brain_id)
        session_history.prepare(self.history)
        self.arm_prepared=False
        self.draft=None;self.saved_session=None
        self.body_session=None
        self.manager=Coordinator(self.history)
        from connexion.hote import Host
        from entrainement.physics import VERSION
        from connexion.embarquee import EmbeddedHost
        self.legacy_allocation=Host(self.manager,self.tmp.name,VERSION)
        self.remote_login_pending=False
        self.allocation=EmbeddedHost(self.manager,self.tmp.name,VERSION)
        if self.preferences.value('remoteEmbedded',False,type=bool):
            self.allocation.enable()
        self.selected=None
        self.summary_version=None
        self.trace_play=None
        self.replay_source=None
        self.replay_room=None
        self.pending_launch=None
        self.queued_feedback=None
        self.feedback_limit=None
        self.account_process=None
        self.dialogue=None
        self.reader=None
        self.scanning=False
        self.cancel_scan=False
        self.survey_cache=None
        self.read_timeout=QTimer(self)
        self.read_timeout.setSingleShot(True)
        self.read_timeout.timeout.connect(lambda:self.cancel_read(timed_out=True))
        self.cam=mj.MjvCamera();mj.mjv_defaultCamera(self.cam)
        self.live=None;self.play=None;self.custom_path=None;self.peers={};self.first_done=None
        pages=QVBoxLayout(self)
        pages.setContentsMargins(0,0,0,0)
        self.display_pages=QStackedWidget()
        pages.addWidget(self.display_pages)
        workshop=QWidget()
        self.display_pages.addWidget(workshop)
        outer=QHBoxLayout(workshop)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(0)
        sidebar=QFrame()
        sidebar.setObjectName('sidebar')
        self.sidebar=sidebar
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
        self.workspace=QScrollArea()
        self.workspace.setWidgetResizable(True)
        self.workspace.setFrameShape(QFrame.NoFrame)
        self.workspace.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        content=QWidget()
        root=QVBoxLayout(content)
        root.setSizeConstraint(QLayout.SetMinimumSize)
        self.workspace.setWidget(content)
        outer.addWidget(self.workspace,1)
        self.compact_navigation=QWidget()
        nav=QHBoxLayout(self.compact_navigation)
        nav.setContentsMargins(0,0,0,0)
        self.compact_actions=QComboBox()
        self.compact_actions.setAccessibleName('Consignes enregistrées')
        self.compact_actions.setPlaceholderText('Consignes')
        self.compact_actions.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.compact_actions.setModel(self.action_list.model())
        self.compact_actions.activated.connect(self.action_list.setCurrentRow)
        nav.addWidget(self.compact_actions,1)
        nav.addWidget(button('Nouvelle consigne',lambda:self.select_action(None)))
        root.addWidget(self.compact_navigation)
        root.setContentsMargins(24,18,24,18)
        root.setSpacing(12)
        head=QHBoxLayout()
        heading=title('Hangar Robotique')
        self.heading=heading
        pickers=QHBoxLayout()
        commands=QHBoxLayout()
        head.addLayout(pickers,1)
        head.addLayout(commands)
        pickers.addWidget(heading,1)
        self.header_layout=head
        self.scenes=QComboBox()
        self.scenes.setAccessibleName('Scène')
        self.custom_models={}
        self.preview_icons={}
        self.scenes.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.scenes.setMinimumContentsLength(8)
        self.scenes.setIconSize(QSize(64,42))
        for key,label in self.packs.items():
            self.scenes.addItem(label,key)
            self.add_previews(key,load(key),self.scenes.count()-1)
        if not self.packs:self.scenes.addItem('Scène vide','empty')
        for room_id,name,base in self.rooms.named_rooms():
            if self.scenes.findData(base)<0 and Path(base).is_file():
                try:model=mj.MjModel.from_xml_path(base)
                except (ValueError,OSError):continue
                self.custom_models[base]=model
                self.scenes.addItem(Path(base).stem,base)
                self.add_previews(base,model,self.scenes.count()-1)
            if self.scenes.findData(base)>=0:self.append_room(room_id,name,base)
        self.bots=QComboBox()
        self.bots.setAccessibleName('Robot actif')
        self.bots.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.bots.setMinimumContentsLength(7)
        self.bots.setIconSize(QSize(58,38))
        pickers.addWidget(self.scenes)
        pickers.addWidget(self.bots)
        self.brain_button=QPushButton()
        self.brain_menu=QMenu(self.brain_button)
        self.brain_button.setMenu(self.brain_menu)
        self.brain_menu.aboutToShow.connect(self.populate_brains)
        self.set_brain_label(profiles[self.brain_id])
        pickers.addWidget(self.brain_button)
        self.scene_controls=QPushButton('Scène')
        scene_menu=QMenu(self.scene_controls)
        self.scene_controls.setMenu(scene_menu)
        self.new_room_action=scene_menu.addAction('Enregistrer la scène sous…',self.new_room)
        self.delete_room_action=scene_menu.addAction('Supprimer la scène enregistrée…',self.delete_room)
        self.edit_scene=scene_menu.addAction('Choisir un objet par son nom')
        self.edit_scene.setCheckable(True)
        self.restore_positions=scene_menu.addAction('Replacer le bras et les objets')
        self.restore_positions.triggered.connect(self.reset_positions)
        self.restore_scene=scene_menu.addAction('Restaurer la scène d’origine…')
        self.restore_scene.triggered.connect(self.restore_default_layout)
        commands.addWidget(self.scene_controls)
        self.tools_button=scene_menu.addAction('Positionner le bras')
        self.tools_button.setCheckable(True)
        self.atelier_button=QPushButton('Atelier')
        atelier_menu=QMenu(self.atelier_button)
        self.atelier_button.setMenu(atelier_menu)
        commands.addWidget(self.atelier_button)
        self.discuss_button=atelier_menu.addAction('Discuter de la consigne',self.start_discussion)
        self.session_button=atelier_menu.addAction('Discussion et essais',self.open_session_history)
        self.notes_toggle=atelier_menu.addAction('Indications pour le robot')
        self.notes_toggle.setCheckable(True)
        self.notes_toggle.toggled.connect(lambda _:self.refresh())
        atelier_menu.addSeparator()
        atelier_menu.addAction('Scène seule',lambda:self.show_scene_only(True))
        self.network_view=NetworkView(self)
        atelier_menu.addAction('Voir le réseau',self.open_network)
        self.settings=QDialog(self)
        self.settings.setWindowTitle('Machines et réglages')
        self.settings.setMinimumWidth(420)
        self.settings.setWindowModality(Qt.WindowModal)
        atelier_menu.addAction('Réglages',self.show_settings)
        root.addLayout(head)

        card=QFrame()
        card.setObjectName('commandCard')
        card_layout=QVBoxLayout(card)
        card_layout.setContentsMargins(16,12,16,14)
        self.action_title=QLabel('Nouvelle consigne')
        self.action_title.setObjectName('request')
        self.action_title.setWordWrap(True)
        card_layout.addWidget(self.action_title)
        self.parameter_pairs=[]
        self.maximum=QSpinBox()
        self.maximum.setRange(1,100000)
        self.maximum.setValue(64)
        self.maximum.setAccessibleName('Maximum d’essais')
        self.limit_label=QLabel('Maximum d’essais')
        self.parameter_pairs.append(row(self.limit_label,self.maximum))
        self.parallel=QSpinBox()
        self.parallel.setRange(0,2**31-1)
        self.parallel.setSpecialValueText('Sans limite')
        self.parallel.setValue(0)
        self.parallel.setAccessibleName('Essais simultanés')
        self.parameter_pairs.append(row(QLabel('Essais simultanés'),self.parallel))
        self.views=QSpinBox()
        self.views.setRange(1,4)
        self.views.setValue(2)
        self.views.setAccessibleName('Simulations visibles')
        self.parameter_pairs.append(row(QLabel('Vues en direct'),self.views))
        parameters=QHBoxLayout()
        for pair in self.parameter_pairs:parameters.addLayout(pair)
        self.practice_parameters=parameters
        self.discussion_body=QWidget()
        command=QVBoxLayout(self.discussion_body)
        command.setContentsMargins(0,0,0,0)
        card_layout.addWidget(self.discussion_body)
        self.instruction=QLineEdit()
        self.instruction.setAccessibleName('Consigne au robot')
        self.instruction.setPlaceholderText('Écris ta consigne')
        self.try_instruction=button('Entraîner',self.start_series)
        self.try_instruction.setObjectName('primary')
        self.begin=self.try_instruction
        self.instruction.returnPressed.connect(lambda:self.start_instruction(single=True))
        self.end=button('Arrêter',self.stop_training)
        self.cancel_interpretation=button('Annuler',self.cancel_read)
        self.cancel_interpretation.setAccessibleName('Annuler l’interprétation')
        self.replay=button('Revoir le meilleur essai',self.show_best)
        line=QHBoxLayout()
        line.addWidget(self.instruction,1)
        self.active_request=QLabel()
        self.active_request.setTextFormat(Qt.PlainText)
        self.active_request.setWordWrap(True)
        self.active_request.setObjectName('request')
        line.addWidget(self.active_request,1)
        line.addWidget(self.try_instruction)
        line.addWidget(self.end)
        line.addWidget(self.cancel_interpretation)
        line.addWidget(self.replay)
        command.addLayout(line)
        self.reply_panel=QWidget()
        reply_layout=QVBoxLayout(self.reply_panel)
        reply_layout.setContentsMargins(0,0,0,0)
        self.robot_message=ChatReply()
        reply_layout.addWidget(self.robot_message)
        self.reply=QLineEdit()
        self.reply.setPlaceholderText('Ta réponse au robot')
        self.reply.setAccessibleName('Ta réponse au robot')
        self.send_reply_button=button('Envoyer',self.send_reply)
        self.reply.returnPressed.connect(self.send_reply)
        self.reply.textChanged.connect(lambda text:self.send_reply_button.setEnabled(bool(text.strip()) and self.reader is None))
        self.instruction.textEdited.connect(self.clear_dialogue)
        self.close_chat=button('Fermer le chat',self.close_dialogue)
        reply_layout.addLayout(row(self.reply,self.send_reply_button,self.close_chat))
        command.addWidget(self.reply_panel)
        self.reply_panel.hide()
        self.notes=QPlainTextEdit()
        self.notes.setAccessibleName('Indications pour le robot')
        self.notes.setPlaceholderText('Indications pour le robot (facultatif)')
        self.notes.setFixedHeight(58)
        self.notes.setTabChangesFocus(True)
        notes_line=QHBoxLayout()
        notes_line.addWidget(self.notes,1)
        self.apply_feedback=button('Corriger le prochain essai',self.queue_feedback)
        self.notes.textChanged.connect(lambda: self.apply_feedback.setEnabled(bool(self.notes.toPlainText().strip()) and not self.queued_feedback and self.notes.toPlainText().strip()!=(self.manager.run or {}).get('notes','')))
        notes_line.addWidget(self.apply_feedback)
        command.addLayout(notes_line)
        self.execute_here=button('Tester',lambda:self.start_series(single=True))
        line.insertWidget(3,self.execute_here)
        self.details=QWidget()
        self.details.setObjectName('details')
        details_layout=QHBoxLayout(self.details)
        details_layout.setContentsMargins(0,0,0,0)
        self.record_label=QLabel()
        self.record_label.setWordWrap(True)
        details_layout.addWidget(self.record_label,1)
        self.history_button=button('Historique',self.browse_history)
        self.delete_button=button('Supprimer…',self.delete_action)
        details_layout.addWidget(self.history_button)
        details_layout.addWidget(self.delete_button)
        command.addWidget(self.details)
        root.addWidget(card)

        self.tabs=QStackedWidget()
        self.tabs_index=root.count()
        root.addWidget(self.tabs,1)
        self.scene_page=QWidget()
        self.display_pages.addWidget(self.scene_page)
        self.scene_layout=QVBoxLayout(self.scene_page)
        self.back_to_workshop=button('Retour à l’atelier',lambda:self.show_scene_only(False))
        self.scene_header=row(self.back_to_workshop)
        self.scene_header.addStretch()
        self.scene_layout.addLayout(self.scene_header)
        self.scene_run_info=QLabel()
        self.scene_run_info.setWordWrap(True)
        self.scene_run_info.setTextFormat(Qt.PlainText)
        self.scene_run_info.setObjectName('request')
        self.scene_run_info.hide()
        self.scene_layout.addWidget(self.scene_run_info)
        scene=QWidget()
        layout=QVBoxLayout(scene)
        layout.setContentsMargins(0,0,0,0)
        views=QHBoxLayout()
        self.exterior=View(self.cam)
        self.exterior.setFocusPolicy(Qt.StrongFocus)
        self.exterior.delete_selected.connect(self.remove_selected_object)
        self.exterior.reset_selected.connect(self.reset_selected_object)
        self.wrist=View()
        for caption,view,weight in [('Vue spectateur',self.exterior,2),('Caméra à la pince',self.wrist,1)]:
            panel=QWidget()
            column=QVBoxLayout(panel)
            column.setContentsMargins(0,0,0,0)
            label=QLabel(caption)
            column.addWidget(label)
            if view==self.exterior:
                self.spectator_panel,self.spectator_label=panel,label
            else:
                self.wrist_panel,self.wrist_label=panel,label
            column.addWidget(view,1)
            views.addWidget(panel,weight)
        layout.addLayout(views,1)
        self.exterior.pointer.connect(self.edit_pointer)
        self.tabs.addWidget(scene)
        self.direct=LiveView(View,self.cam,self.manager.confirm_ball)
        self.direct.network_button.clicked.connect(self.open_network)
        self.tabs.addWidget(self.direct)
        self.direct.view_mode.currentIndexChanged.connect(self.update_scene_camera)
        self.tabs.currentChanged.connect(self.update_scene_camera)
        self.judgment=JudgmentBar(self)
        root.addWidget(self.judgment)

        self.toolbox=QWidget()
        tools=QVBoxLayout(self.toolbox)
        tools.setContentsMargins(0,0,0,0)
        self.importer=button('Importer un robot…',self.import_scene)
        self.reset_button=self.restore_positions
        self.pending_kind=None
        self.object_picker=QComboBox()
        self.object_picker.setAccessibleName('Objet à déplacer')
        self.drag_origin=None
        self.preview_delta=None
        self.press_xy=None
        self.object_picker.setPlaceholderText('Sélectionner un élément')
        self.object_menu=scene_menu.addMenu('Ajouter un objet')
        self.kind_actions={}
        for kind,entry in scene_objects.KINDS.items():
            action=self.object_menu.addAction(object_icon(kind),entry[0])
            action.triggered.connect(lambda _,k=kind:self.begin_add(k))
            self.kind_actions[kind]=action
        self.remove_object=scene_menu.addAction('Retirer l’objet sélectionné',self.remove_selected_object)
        scene_menu.aboutToShow.connect(self.update_object_menu)
        self.new_action=button('Nouvelle action…',self.new_lesson)
        self.tool_actions=QGridLayout()
        for i,control in enumerate((self.importer,self.new_action)):
            self.tool_actions.addWidget(control,0,i)
        tools.addLayout(self.tool_actions)
        self.edit_bar=QWidget()
        controls=row(self.object_picker)
        controls.setContentsMargins(0,0,0,0)
        self.edit_bar.setLayout(controls)
        self.scene_tools=QWidget()
        scene_tools=QVBoxLayout(self.scene_tools)
        scene_tools.setContentsMargins(0,0,0,0)
        layout.insertWidget(0,self.scene_tools)
        scene_tools.addWidget(self.edit_bar)
        self.edit_bar.hide()
        self.height_bar=QWidget()
        height_controls=QHBoxLayout(self.height_bar)
        height_controls.setContentsMargins(0,0,0,0)
        self.raise_object=button('Monter de 1 cm',lambda:self.adjust_height(.01))
        self.lower_object=button('Descendre de 1 cm',lambda:self.adjust_height(-.01))
        height_controls.addWidget(self.raise_object)
        height_controls.addWidget(self.lower_object)
        self.reset_object=button('Réinitialiser l’objet',self.reset_selected_object)
        height_controls.addWidget(self.reset_object)
        height_controls.addStretch()
        scene_tools.addWidget(self.height_bar)
        self.object_picker.currentIndexChanged.connect(self.update_height_controls)
        self.edit_scene.toggled.connect(self.toggle_editor)
        self.object_picker.activated.connect(self.select_for_placement)
        self.manual=QWidget()
        self.pad=QGridLayout(self.manual)
        self.pad.setContentsMargins(0,0,0,0)
        self.actions={}
        for i,(label,cmd) in enumerate([('Monter','up'),('Descendre','down'),('Avancer','out'),('Reculer','back'),('Base à gauche','left'),('Base à droite','right'),('Poignet +','roll+'),('Poignet −','roll-'),('Ouvrir','open'),('Fermer','close')]):
            b=button(label,lambda _,k=cmd:self.position_arm(k))
            self.pad.addWidget(b,i//5,i%5)
            self.actions[cmd]=b
        self.home_arm=button('Réinitialiser le bras',lambda:self.position_arm('home'))
        self.pad.addWidget(self.home_arm,2,0,1,5)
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
        self.training_footer=QGridLayout()
        self.state=QLabel()
        self.state.setWordWrap(True)
        self.calibrate_camera=atelier_menu.addAction('Calibrer la caméra',lambda:self.start_body_discovery(vision=True))
        self.human_goal=atelier_menu.addAction('Apprendre avec mes choix…',self.start_human_goal)
        self.switch_view=button('Voir la scène',self.switch_stage)
        self.position_training_footer(False)
        root.addLayout(self.training_footer)

        settings_outer=QVBoxLayout(self.settings)
        settings_outer.setContentsMargins(0,0,0,0)
        settings_scroll=QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.NoFrame)
        settings_content=QWidget()
        settings_scroll.setWidget(settings_content)
        settings_outer.addWidget(settings_scroll)
        screen=self.screen().availableGeometry()
        self.settings.resize(min(610,screen.width()),min(640,screen.height()))
        v=QVBoxLayout(settings_content)
        v.addWidget(title('Entraînement'))
        v.addLayout(self.practice_parameters)
        self.vary=QCheckBox('Varier la position, l’orientation et la taille des objets')
        self.vary.setChecked(self.preferences.value('varyScenes',True,type=bool))
        self.vary.toggled.connect(lambda enabled:self.preferences.setValue('varyScenes',enabled))
        self.edit_zones=button('Variations…',self.edit_variations)
        v.addLayout(row(self.vary,self.edit_zones))
        v.addWidget(title('Intelligence artificielle'))
        self.provider=QComboBox()
        self.provider.addItem('ChatGPT','chatgpt')
        self.provider.addItem('Ollama sur ce Mac','ollama')
        self.provider.setAccessibleName('Intelligence artificielle')
        local_default='ollama' if (Path.home()/'.local/share/hangar-robotique/ollama/ollama').is_file() else 'chatgpt'
        self.provider.setCurrentIndex(max(0,self.provider.findData(self.preferences.value('aiProvider',local_default))))
        self.local_model=QLineEdit(self.preferences.value('ollamaModel',language.LOCAL_MODEL,type=str))
        self.local_model.setAccessibleName('Modèle Ollama')
        self.local_model.setPlaceholderText(language.LOCAL_MODEL)
        self.local_model.setVisible(self.provider.currentData()=='ollama')
        self.remote_model=QLineEdit(self.preferences.value('chatgptModel','',type=str))
        self.remote_model.setAccessibleName('Modèle ChatGPT')
        self.remote_model.setPlaceholderText('Modèle ChatGPT automatique')
        self.remote_model.setVisible(self.provider.currentData()=='chatgpt')
        self.remote_model.editingFinished.connect(self.save_ai)
        self.provider.currentIndexChanged.connect(self.save_ai)
        self.local_model.editingFinished.connect(self.save_ai)
        v.addWidget(self.provider)
        v.addWidget(self.local_model)
        v.addWidget(self.remote_model)
        self.account_box=QWidget()
        account=QVBoxLayout(self.account_box)
        account.setContentsMargins(0,0,0,0)
        account.addWidget(title('Compte ChatGPT'))
        self.account_status=QLabel()
        self.account_status.setWordWrap(True)
        account.addWidget(self.account_status)
        self.signin=button('Continuer avec ChatGPT',lambda:self.account_command('login'))
        self.signout=button('Se déconnecter',lambda:self.account_command('logout'))
        self.usage=button('Gérer mon utilisation',lambda:QDesktopServices.openUrl(QUrl('https://chatgpt.com/settings/usage')))
        account.addLayout(row(self.signin,self.signout,self.usage))
        v.addWidget(self.account_box)
        self.account_box.setVisible(self.provider.currentData()=='chatgpt')
        self.signout.hide()
        v.addWidget(title('Machines de calcul'))
        self.targets=QVBoxLayout()
        v.addLayout(self.targets)
        self.mac=QCheckBox('Ce Mac · physique MuJoCo')
        self.mac.setChecked(True)
        self.targets.addWidget(self.mac)
        self.allocation_status=QLabel()
        self.allocation_status.setWordWrap(True)
        v.addWidget(self.allocation_status)
        self.remote_pair=button('Associer ce Mac…',self.enable_remote)
        v.addLayout(row(self.remote_pair,button('Exporter l’agent Windows…',self.export)))
        v.addWidget(button('Invitation réseau local…',self.pair))
        self.network=QLabel()
        self.network.setWordWrap(True)
        v.addWidget(self.network)
        self.trial_seconds=QSpinBox()
        self.trial_seconds.setRange(0,300)
        self.trial_seconds.setSuffix(' s')
        self.trial_seconds.setSpecialValueText('Automatique')
        self.trial_seconds.setAccessibleName('Durée maximale par essai')
        self.trial_seconds.setValue(self.preferences.value('trialSeconds',0,type=int))
        self.trial_seconds.valueChanged.connect(lambda value:self.preferences.setValue('trialSeconds',value))
        v.addLayout(row(QLabel('Durée maximale par essai'),self.trial_seconds))
        self.until=QCheckBox('Arrêter la série à la première réussite')
        self.until.setChecked(self.preferences.value('stopOnSuccess',True,type=bool))
        self.until.toggled.connect(self.change_stop_on_success)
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
        v.addWidget(button('Fermer',self.settings.accept),0,Qt.AlignRight)
        self.views.valueChanged.connect(self.change_views)
        self.parallel.valueChanged.connect(self.change_parallel)
        self.reload_sidebar()
        self.action_list.currentItemChanged.connect(
            lambda item,_:self.select_action(item.data(Qt.UserRole)) if item else None)
        self.tabs.currentChanged.connect(lambda _:self.manager.sync_display(self.tabs.currentWidget()==self.direct))
        self.scenes.currentIndexChanged.connect(self.change);self.bots.currentIndexChanged.connect(self.select_bot)
        self.change()
        self.timer=QTimer(self);self.timer.setTimerType(Qt.PreciseTimer);self.timer.timeout.connect(self.tick);self.timer.start(40)
        self.panel=QTimer(self);self.panel.timeout.connect(self.refresh);self.panel.start(350)
        self.ensure_local_lanes(1)
        self.refresh()

        self.layout_mode=None
        self.restore_window()

    def show_scene_only(self,enabled):
        if enabled==(self.display_pages.currentWidget()==self.scene_page):return
        if enabled:
            self.scene_header.insertWidget(1,self.direct.back)
            self.scene_header.addWidget(self.direct.view_mode)
            self.scene_layout.addWidget(self.tabs,1)
            self.display_pages.setCurrentWidget(self.scene_page)
        else:
            self.direct.toolbar.layout().insertWidget(0,self.direct.back)
            self.direct.toolbar.layout().addWidget(self.direct.view_mode)
            self.workspace.widget().layout().insertWidget(self.tabs_index,self.tabs,1)
            self.display_pages.setCurrentIndex(0)
        self.scene_tools.setVisible(not enabled)
        self.direct.set_scene_only(enabled)
        self.refresh()
        self.update_scene_camera()
        self.tabs.show()
        (self.back_to_workshop if enabled else self.atelier_button).setFocus()

    def update_scene_camera(self):
        scene_only=self.display_pages.currentWidget()==self.scene_page
        has_wrist=bool(self.rig)
        wrist_selected=scene_only and has_wrist and self.direct.view_mode.currentIndex()==1
        self.spectator_panel.setVisible(not wrist_selected)
        self.wrist_panel.setVisible(has_wrist and (not scene_only or wrist_selected))
        self.spectator_label.setVisible(not scene_only)
        self.wrist_label.setVisible(not scene_only)
        self.direct.back.setVisible(self.direct.focus_id is not None and (not scene_only or self.tabs.currentWidget()==self.direct))
        self.direct.view_mode.setVisible(not scene_only or has_wrist or self.tabs.currentWidget()==self.direct)

    def keyPressEvent(self,event):
        if event.key()==Qt.Key_Escape and self.display_pages.currentWidget()==self.scene_page:
            if self.tabs.currentWidget()==self.direct and self.direct.focus_id is not None:
                self.direct.leave_focus()
            else:
                self.show_scene_only(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def restore_window(self):
        saved=self.preferences.value('windowGeometry',QByteArray(),type=QByteArray)
        if saved and self.restoreGeometry(saved):return
        area=self.screen().availableGeometry()
        self.resize(min(1120,round(area.width()*.88)),min(700,round(area.height()*.86)))
        super().move(area.center()-self.rect().center())

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,'layout_mode'):return
        width=event.size().width()
        compact=width<880
        sidebar_width=0 if compact else (172 if width<1280 else 218)
        panel_width=width-sidebar_width
        mode=(compact,sidebar_width,panel_width<1160,panel_width<900,panel_width<665)
        if mode==self.layout_mode:return
        self.layout_mode=mode
        narrow,stack_bar,stack_pairs=mode[2:]
        self.sidebar.setVisible(not compact)
        if not compact:self.sidebar.setFixedWidth(sidebar_width)
        self.compact_navigation.setVisible(compact)
        self.heading.setVisible(not narrow)
        self.header_layout.setDirection(QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight)
        small=panel_width<665
        margin=10 if small else 24
        self.workspace.widget().layout().setContentsMargins(margin,12 if small else 18,margin,12 if small else 18)
        columns=2 if small else 4
        for i,control in enumerate((self.importer,self.new_action)):
            self.tool_actions.addWidget(control,i//columns,i%columns)
        columns=3 if small else 5
        for i,control in enumerate(self.actions.values()):
            self.pad.addWidget(control,i//columns,i%columns)
        self.pad.addWidget(self.home_arm,(len(self.actions)+columns-1)//columns,0,1,columns)
        for pair in self.parameter_pairs:
            pair.setDirection(QBoxLayout.TopToBottom if stack_pairs else QBoxLayout.LeftToRight)
        self.position_training_footer(stack_bar)

    def position_training_footer(self,compact):
        grid=self.training_footer
        grid.addWidget(self.state,0,0)
        grid.addWidget(self.switch_view,1 if compact else 0,0 if compact else 1)
        grid.setColumnStretch(0,1)

    def start_body_discovery(self,checked=False,*,vision=False,predictive=False,room=False):
        if (self.body_session is not None or not self.rig or 'solo' not in self.packs
                or self.reader or self.draft is not None or (self.manager.run or {}).get('active')):
            return
        try:
            dialog=BodyDiscovery(self,View,self.brains,self.brain_id,self.maximum.value(),vision=vision,predictive=predictive,room=room)
        except Exception as error:
            self.state.setText('Préentraînement indisponible · '+str(error))
            return
        self.body_session=dialog
        dialog.finished.connect(self.body_discovery_finished)
        dialog.start()

    def body_discovery_finished(self,_):
        self.body_session=None
        self.refresh()

    def open_network(self):
        self.network_view.refresh_model()
        self.network_view.show()
        self.network_view.raise_()

    def set_brain_label(self,name):
        text='Cerveau · '+name
        self.brain_button.setText(self.brain_button.fontMetrics().elidedText(text,Qt.ElideRight,170))
        self.brain_button.setAccessibleName(text)

    def populate_brains(self):
        self.brain_menu.clear()
        for key,name in self.brains.profiles().items():
            action=self.brain_menu.addAction(name.replace('&','&&'))
            action.setCheckable(True)
            action.setChecked(key==self.brain_id)
            action.triggered.connect(lambda _,k=key:self.change_brain(k))
        self.brain_menu.addSeparator()
        self.brain_menu.addAction('Créer un cerveau…',self.create_brain)
        self.brain_menu.addAction('Renommer ce cerveau…',self.rename_brain)
        self.brain_menu.addAction('Supprimer ce cerveau…',self.delete_brain)

    def change_brain(self,key):
        if self.body_session is not None or key==self.brain_id:return
        try:
            with self.manager.lock:
                if (self.manager.run and self.manager.run['active']) or self.reader or self.draft is not None:return
                self.refresh()  # Save the previous brain's last completed run.
                store,history=self.brains.open(key)
                self.manager.run=None
                self.manager.history=history
                self.store,self.history=store,history
                session_history.prepare(history)
                self.judgment.clear_pair()
                self.brain_id=key
                self.preferences.setValue('activeBrain',key)
                self.preferences.sync()
                self.set_brain_label(self.brains.profiles()[key])
                self.saved_session=self.pending_launch=None
                self.direct.leave_focus()
                self.direct.close_renderer()
                self.direct.session=self.direct.pending=None
                self.run_request.clear();self.count.clear();self.breakdown.clear()
                bot=self.bots.currentData()
                self.reload_sidebar()
                self.select_action(None)
                if self.bots.findData(bot)>=0:self.bots.setCurrentIndex(self.bots.findData(bot))
        except (OSError,ValueError,sqlite3.Error) as error:
            QMessageBox.warning(self,'Cerveau indisponible',str(error))

    def rename_brain(self):
        name,ok=QInputDialog.getText(self,'Renommer le cerveau','Nom du cerveau',text=self.brains.profiles()[self.brain_id])
        if not ok:return
        try:self.set_brain_label(self.brains.rename(self.brain_id,name))
        except (ValueError,sqlite3.Error) as error:QMessageBox.warning(self,'Renommage impossible',str(error))

    def create_angle_training(self):
        if not self.rig or (self.manager.run or {}).get('active'):return
        catalog=motion_plan.objects(self.m)
        if not catalog:
            self.state.setText('Ajoute un objet à prendre dans la scène.')
            return
        dialog=QDialog(self)
        dialog.setWindowTitle('Parcours de prise')
        form=QFormLayout(dialog)
        source,target,advance=QComboBox(),QComboBox(),QComboBox()
        target.addItem('Garder en pince',None)
        for name in catalog:
            label=self.object_picker.itemText(self.object_picker.findData(name)) or name
            source.addItem(label,name)
            target.addItem(label,name)
        def select_default(box,color):
            match=next((k for k,v in catalog.items() if v==dict(shape='box',color=color)),None)
            if match is not None:box.setCurrentIndex(box.findData(match))
        select_default(source,'bleu')
        select_default(target,'rouge')
        advance.addItem('Après chaque réussite','success')
        advance.addItem('Après chaque essai','trial')
        default=dict(advance='success',step=1,min=None,max=None)
        angles=motion_plan.angle_grid(self.m,self.rig.prefix=='b_',default)
        low,high,step=QSpinBox(),QSpinBox(),QSpinBox()
        for spin in (low,high):
            spin.setRange(min(angles),max(angles))
        low.setValue(min(angles));high.setValue(max(angles))
        step.setRange(1,360);step.setValue(1)
        for spin in (low,high,step):spin.setSuffix('°')
        for label,widget in [('Prendre',source),('Déposer sur',target),('Changer d’angle',advance),
                             ('Angle minimal',low),('Angle maximal',high),('Pas du poignet',step)]:
            form.addRow(label,widget)
        start=button('Entraîner',dialog.accept)
        def check():
            start.setEnabled(source.currentData()!=target.currentData() and low.value()<=high.value())
        for box in (source,target):box.currentIndexChanged.connect(check)
        for spin in (low,high):spin.valueChanged.connect(check)
        check()
        form.addRow(start)
        if not dialog.exec():return
        first=source.currentData();support=target.currentData()
        name='Prendre '+source.currentText()
        steps=[dict(op='pick',ref=first,value=0,xyz=[0,0,0])]
        if support:
            name+=' et déposer sur '+target.currentText()
            steps.append(dict(op='place',ref=support,value=0,xyz=[0,0,0]))
        sweep=dict(advance=advance.currentData(),step=step.value(),
                   min=None if low.value()==min(angles) else low.value(),
                   max=None if high.value()==max(angles) else high.value())
        name+=f' · {low.value()}° à {high.value()}° par {step.value()}° · '+advance.currentText().lower()
        task=motion_plan.definition(steps,[],name,catalog,angle_sweep=sweep)
        if self.launch(task,self.watch.isChecked(),request=name,object_catalog=catalog):
            if task['id'] not in self.store.items:
                self.store.items[task['id']]=task
                self.store.write()

    def start_human_goal(self):
        name,ok=QInputDialog.getText(self,'Apprendre avec mes choix','Objectif',text=self.instruction.text().strip())
        if not ok or not name.strip():return
        import hashlib
        name=name.strip()
        key='avis/'+hashlib.sha256(' '.join(name.casefold().split()).encode()).hexdigest()[:24]
        item=self.store.items.get(key) or dict(id=key,name=name,goal='pose',poses=[lessons.START[:],lessons.START[:]],learned={})
        if self.launch(item,True,request=name) and key not in self.store.items:
            self.store.items[key]=item
            self.store.write()

    def create_brain(self):
        name,ok=QInputDialog.getText(self,'Créer un cerveau','Nom du cerveau')
        if not ok:return
        try:key=self.brains.create(name)
        except (ValueError,OSError,sqlite3.Error) as error:
            QMessageBox.warning(self,'Création impossible',str(error));return
        self.change_brain(key)

    def delete_brain(self):
        name=self.brains.profiles()[self.brain_id]
        answer=QMessageBox.question(self,'Supprimer le cerveau',
            f'Supprimer « {name} », ses consignes et tous ses essais ?',
            QMessageBox.Yes|QMessageBox.Cancel,QMessageBox.Cancel)
        if answer!=QMessageBox.Yes:return
        try:
            with self.manager.lock:
                if (self.manager.run and self.manager.run['active']) or self.reader or self.draft is not None:return
                previous=self.brain_id
                fallback=next((k for k in self.brains.profiles() if k!=previous),None)
                if fallback is None:
                    fallback=self.brains.create('Cerveau vierge' if name.casefold()=='principal' else 'Principal')
                self.change_brain(fallback)
                if self.brain_id!=fallback:return
                self.brains.delete(previous)
                self.brains.clean_deleted()
        except (OSError,ValueError,sqlite3.Error) as error:
            QMessageBox.warning(self,'Suppression du cerveau',str(error))

    def change_stop_on_success(self,enabled):
        self.manager.set_stop_on_success(enabled)
        self.preferences.setValue('stopOnSuccess',enabled)
        self.preferences.sync()
        self.refresh()

    def change_parallel(self,value):
        with self.manager.lock:
            if self.manager.run:self.manager.run['parallel']=value

    def toggle_editor(self,opened):
        self.edit_bar.setVisible(opened)
        self.exterior.placing=opened
        self.exterior.setCursor(Qt.CrossCursor if opened else Qt.ArrowCursor)
        self.edit_scene.setText('Masquer la liste des objets' if opened else 'Choisir un objet par son nom')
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
        self.exterior.setFocus(Qt.OtherFocusReason)
        self.state.setText(self.object_picker.currentText()+' · Clique sur la table.')

    def clear_gesture(self):
        self.height_drag_scale=None
        self.tilt_last=None
        self.preview_quat=None
        self.turn_start=None
        self.turn_angle=0.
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
            if layout is None:layout=self.rooms.layout(self.layout_key(key))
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
            for body,label,bot in [('base','SO-101 gauche' if key=='duo' else 'SO-101','arm'),
                                   ('b_base','SO-101 droit','second'),('push_base','Pousseur','push')]:
                if mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,body)>=0:self.bots.addItem(label,bot)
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
        self.rig=Rig(self.m,bot=='second') if self.key in self.packs and bot in ('arm','second') else None
        for cmd,b in self.actions.items():
            b.setVisible(bool(self.rig) or cmd in ('left','right'))
        generic=self.key not in self.packs;self.actions['left'].setText('Diminuer' if generic else 'Base à gauche');self.actions['right'].setText('Augmenter' if generic else 'Base à droite')
        self.update_scene_camera()
        self.bots.setVisible(self.bots.count()>1)
        self.refresh()
    def append_room(self,room_id,name,base):
        index=self.scenes.findData(base)
        self.scenes.addItem(self.scenes.itemIcon(index),name,base)
        self.scenes.setItemData(self.scenes.count()-1,room_id,Qt.UserRole+1)

    def variation_key(self):
        return 'sceneVariation/'+str(self.layout_key(self.key))

    def training_zones(self):
        if self.preferences.value(self.variation_key()+'/individual',False,type=bool):
            return json.loads(self.preferences.value(self.variation_key()+'/zones','{}'))

    def edit_variations(self):
        from application_mac.placement_view import PlacementView
        from application_mac.scene_practice import ZONE_LIMITS
        dialog=QDialog(self)
        dialog.setWindowTitle('Variations · '+self.scenes.currentText())
        outer=QVBoxLayout(dialog)
        columns=QHBoxLayout()
        outer.addLayout(columns)
        form=QFormLayout()
        key=self.variation_key()
        saved=json.loads(self.preferences.value(key+'/zones','{}'))
        items=[]
        for i in range(self.object_picker.count()):
            name=self.object_picker.itemData(i)
            body=self.m.body(name)
            if (body.jntnum[0]==0 or self.m.jnt_type[body.jntadr[0]]!=mj.mjtJoint.mjJNT_FREE
                    or body.geomnum[0]==0):continue
            rgb=self.m.geom_rgba[body.geomadr[0],:3]
            items.append((name,(self.object_picker.itemText(i),QColor.fromRgbF(*(.30+.70*rgb).tolist()))))
        preview=PlacementView(self.m,self.d,items,saved,dialog)
        columns.addWidget(preview,1)
        columns.addLayout(form)
        mode=QComboBox()
        mode.addItems(['Déplacer le groupe','Une zone par objet'])
        mode.setCurrentIndex(int(self.preferences.value(key+'/individual',False,type=bool)))
        form.addRow('Placement',mode)
        selector=QComboBox()
        for name,(label,_) in items:selector.addItem(label,name)
        selector.setAccessibleName('Objet à placer')
        form.addRow('Objet à placer',selector)
        width,depth=QSpinBox(),QSpinBox()
        for spin,label in [(width,'Largeur de sa zone'),(depth,'Longueur de sa zone')]:
            spin.setAccessibleName(label)
            spin.setRange(*ZONE_LIMITS)
            spin.setSuffix(' cm')
            form.addRow(label,spin)

        def show_dimensions(w,d):
            for spin,value in [(width,w),(depth,d)]:
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)

        def select():
            name=selector.currentData()
            preview.select_object(name)
            if name:
                zone=preview.zones[name]
                show_dimensions(zone['span'],zone['depth'])

        def resize():
            if selector.currentData():
                preview.zones[selector.currentData()].update(span=width.value(),depth=depth.value())
                preview.update()

        def change_mode():
            preview.active=bool(items and mode.currentIndex())
            preview.update()
            for widget in (width,depth,selector):widget.setEnabled(preview.active)

        width.valueChanged.connect(resize)
        depth.valueChanged.connect(resize)
        selector.currentIndexChanged.connect(select)
        preview.zone_selected.connect(lambda name:selector.setCurrentIndex(selector.findData(name)))
        preview.zone_resized.connect(show_dimensions)
        mode.currentIndexChanged.connect(change_mode)
        select()
        change_mode()
        outer.addLayout(row(button('Annuler',dialog.reject),button('Enregistrer',dialog.accept)))
        dialog.resize(QSize(900,560).boundedTo(self.screen().availableGeometry().size()))
        try:accepted=dialog.exec()==QDialog.Accepted
        finally:preview.release_renderer()
        if accepted:
            self.preferences.setValue(key+'/individual',bool(mode.currentIndex()))
            self.preferences.setValue(key+'/zones',json.dumps(preview.zones))
            if mode.currentIndex():self.vary.setChecked(True)

    def layout_key(self,base):
        if self.scenes.currentData()==base:
            return self.scenes.currentData(Qt.UserRole+1) or base
        return base

    def new_room(self):
        if (self.manager.run or {}).get('active'):return
        name,ok=QInputDialog.getText(self,'Enregistrer la scène','Nom de la scène')
        if not ok or not name.strip():return
        name=name.strip()
        if self.scenes.findText(name)>=0:
            self.state.setText('Ce nom de scène est déjà utilisé.');return
        room_id='room-'+uuid4().hex
        layout=copy.deepcopy(self.layout_state)
        joints={}
        for j in range(self.m.njnt):
            joint=self.m.joint(j)
            address=int(self.m.jnt_qposadr[j])
            body=int(self.m.jnt_bodyid[j])
            if self.m.jnt_type[j]==mj.mjtJoint.mjJNT_FREE and scene_objects.movable(self.m,body):
                body_name=self.m.body(body).name
                layout.setdefault('moved',{})[body_name]=self.d.qpos[address:address+3].tolist()
                layout.setdefault('orientations',{})[body_name]=self.d.qpos[address+3:address+7].tolist()
            elif joint.name:
                stop=int(self.m.jnt_qposadr[j+1]) if j+1<self.m.njnt else self.m.nq
                joints[joint.name]=self.d.qpos[address:stop].tolist()
        controls={self.m.actuator(i).name:float(self.d.ctrl[i]) for i in range(self.m.nu) if self.m.actuator(i).name}
        try:self.rooms.create_room(room_id,name,self.key,layout,dict(joints=joints,controls=controls))
        except sqlite3.Error as error:
            self.state.setText(str(error));return
        self.append_room(room_id,name,self.key)
        self.scenes.setCurrentIndex(self.scenes.count()-1)
        self.select_action(None)

    def delete_room(self):
        key=self.scenes.currentData(Qt.UserRole+1)
        if not key or (self.manager.run or {}).get('active'):return
        index=self.scenes.currentIndex()
        name=self.scenes.itemText(index)
        if QMessageBox.question(self,'Supprimer la scène',f'Supprimer la scène « {name} » ?',
                                QMessageBox.Yes|QMessageBox.Cancel,QMessageBox.Cancel)!=QMessageBox.Yes:return
        try:self.rooms.delete_room(key)
        except sqlite3.Error as error:
            self.state.setText(str(error));return
        base=self.scenes.findData(self.key)
        self.scenes.blockSignals(True)
        self.scenes.setCurrentIndex(base)
        self.scenes.removeItem(index)
        self.scenes.blockSignals(False)
        self.change()
        self.select_action(None)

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
        self.object_picker.setCurrentIndex(self.object_picker.findData(selected) if selected else -1)
        for kind,action in self.kind_actions.items():
            preferred=scene_objects.KINDS[kind][5]
            exists=preferred and mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,preferred)>=0
            action.setEnabled(not exists and len(self.layout_state.get('added',[]))<scene_objects.LIMIT)

    def selected_addition(self):
        for index,(kind,*_) in enumerate(self.layout_state.get('added',[])):
            if scene_objects.added_name(kind,index)==self.object_picker.currentData():return index
        return None

    def update_object_menu(self):
        self.remove_object.setEnabled(self.exterior.placing and bool(self.object_picker.currentData()) and not self.pending_kind)

    def remove_selected_object(self):
        name=self.object_picker.currentData()
        if not self.exterior.placing or not name or self.pending_kind:return
        index=self.selected_addition()
        layout=copy.deepcopy(self.layout_state)
        if index is None:layout.setdefault('removed',[]).append(name)
        for key in ('moved','orientations'):
            edits=layout.get(key,{})
            edits.pop(name,None)
            if index is not None:
                for old_index in range(index+1,len(layout['added'])):
                    kind=layout['added'][old_index][0]
                    value=edits.pop(scene_objects.added_name(kind,old_index),None)
                    if value is not None:edits[scene_objects.added_name(kind,old_index-1)]=value
        if index is not None:layout['added'].pop(index)
        bot=self.bots.currentData()
        camera=(self.cam.azimuth,self.cam.elevation,self.cam.distance,self.cam.lookat.copy())
        try:
            self.model_for_layout(self.key,layout)
            self.rooms.save_layout(self.layout_key(self.key),layout)
        except (ValueError,RuntimeError,sqlite3.Error) as error:
            self.state.setText(str(error))
            return
        pref=self.variation_key()+'/zones'
        zones=json.loads(self.preferences.value(pref,'{}'))
        if zones:
            zones.pop(name,None)
            if index is not None:
                for old_index in range(index+1,len(self.layout_state['added'])):
                    kind=self.layout_state['added'][old_index][0]
                    zone=zones.pop(scene_objects.added_name(kind,old_index),None)
                    if zone is not None:zones[scene_objects.added_name(kind,old_index-1)]=zone
            self.preferences.setValue(pref,json.dumps(zones))
        self.change(layout=layout)
        if self.bots.findData(bot)>=0:self.bots.setCurrentIndex(self.bots.findData(bot))
        self.cam.azimuth,self.cam.elevation,self.cam.distance,self.cam.lookat[:]=camera
        self.state.setProperty('series',None)
        self.state.setText('Objet retiré')

    def begin_add(self,kind):
        self.clear_gesture()
        self.pending_kind=kind
        self.update_height_controls()
        self.state.setText(f'{scene_objects.KINDS[kind][0]} · Clique sur la table pour l’ajouter.')

    def update_height_controls(self):
        self.height_bar.setVisible(self.exterior.placing and self.object_picker.currentIndex()>=0 and not self.pending_kind)
        self.height_bar.setEnabled(self.object_picker.currentIndex()>=0 and not self.pending_kind)

    def adjust_height(self,step):
        name=self.object_picker.currentData()
        if not self.exterior.placing or not name or self.pending_kind:return
        position=self.height_position(name,step)
        try:self.edit_object(position.tolist())
        except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))

    def height_position(self,name,step):
        body=self.m.body(name)
        position=self.d.body(name).xpos.copy()
        floor=0.
        joint=int(body.jntadr[0])
        if joint>=0 and self.m.jnt_type[joint]==mj.mjtJoint.mjJNT_FREE:
            for geom in range(int(body.geomadr[0]),int(body.geomadr[0]+body.geomnum[0])):
                vertical=self.d.geom_xmat[geom].reshape(3,3)[2]
                center,extent=self.m.geom_aabb[geom].reshape(2,3)
                bottom=self.d.geom_xpos[geom,2]+vertical@center-abs(vertical)@extent
                floor=max(floor,position[2]-bottom)
        position[2]=min(5.,max(floor,position[2]+step))
        return position

    def reset_selected_object(self):
        if not self.exterior.placing or not self.object_picker.currentData():return
        self.clear_gesture()
        try:self.edit_object(None,reset_pose=True)
        except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))

    def edit_object(self,position,*,orientation=None,reset_pose=False):
        layout=copy.deepcopy(self.layout_state)
        coords=[] if reset_pose else list(scene_objects.coordinates(position))
        added=layout.setdefault('added',[])
        if self.pending_kind:
            name=scene_objects.added_name(self.pending_kind,len(added))
            added.append([self.pending_kind,*coords])
        else:
            name=self.object_picker.currentData()
            if not name:return
            if reset_pose:
                layout.get('orientations',{}).pop(name,None)
                layout.get('moved',{}).pop(name,None)
            else:
                moved=layout.setdefault('moved',{})
                saved=moved.get(name)
                if saved is None:
                    index=self.selected_addition()
                    saved=added[index][1:] if index is not None else []
                moved[name]=coords+saved[len(coords):]
        if orientation is not None:
            layout.setdefault('orientations',{})[name]=orientation.tolist()
        model=self.model_for_layout(self.key,layout)
        data=mj.MjData(model)
        # New primitives append a free joint. Translating an existing object keeps its orientation.
        data.qpos[:self.m.nq]=self.d.qpos
        data.qvel[:self.m.nv]=self.d.qvel
        data.ctrl[:]=self.d.ctrl
        joint=model.body(name).jntadr[0]
        if joint>=0 and model.jnt_type[joint]==mj.mjtJoint.mjJNT_FREE:
            q=model.jnt_qposadr[joint]
            v=model.jnt_dofadr[joint]
            data.qpos[q:q+3]=model.qpos0[q:q+3]
            if reset_pose or self.pending_kind or orientation is not None:data.qpos[q+3:q+7]=model.qpos0[q+3:q+7]
            data.qvel[v:v+6]=0
        mj.mj_forward(model,data)
        renderer=DisplayRenderer(model)
        try:self.rooms.save_layout(self.layout_key(self.key),layout)
        except Exception:
            renderer.close()
            raise
        self.live.close()
        self.layout_state=layout
        self.hold_placement=self.arm_prepared or scene_objects.has_height(layout)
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

    def project_height_handle(self,position):
        left,right=self.live.scene.camera
        offset=position-(left.pos+right.pos)*.5
        depth=float(offset@left.forward)
        if depth<=left.frustum_near:return None,None
        span=depth*(left.frustum_top-left.frustum_bottom)/left.frustum_near
        aspect=self.live.width/self.live.height
        u=.5+float(offset@np.cross(left.forward,left.up))/(span*aspect)
        v=.5-float(offset@left.up)/span
        if not (0<=u<=1 and 0<=v<=1):return None,None
        # The projection of world Z shortens as the camera looks down.
        # Limit the sensitivity so the handle stays usable from above.
        vertical=left.up[2]-left.forward[2]*(offset@left.up)/depth
        return (u,v),span/max(.45,vertical)

    def finish_rotation(self,name):
        try:
            if np.linalg.norm(self.preview_quat[1:])<1e-5:return
            body=self.m.body(name)
            joint=int(body.jntadr[0])
            free=joint>=0 and self.m.jnt_type[joint]==mj.mjtJoint.mjJNT_FREE
            quat=self.d.body(name).xquat if free else body.quat
            result=np.empty(4)
            mj.mju_mulQuat(result,self.preview_quat,quat)
            position=self.d.body(name).xpos if free else body.pos
            self.edit_object(position.tolist(),orientation=result)
        except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))
        finally:self.clear_gesture()

    def edit_pointer(self,phase,x,y):
        if not self.exterior.placing or self.exterior.source is None:return
        name=self.object_picker.currentData()
        if phase=='tilt_press':
            if not name or self.pending_kind:return
            self.clear_gesture()
            self.press_xy=self.tilt_last=(x,y)
            self.preview_quat=np.array([1.,0.,0.,0.])
            self.exterior.drag_object=True
            return
        if self.tilt_last is not None:
            size=self.exterior.pixmap().deviceIndependentSize()
            dx=(x-self.tilt_last[0])*size.width()
            dy=(y-self.tilt_last[1])*size.height()
            self.tilt_last=(x,y)
            if dx or dy:
                self.live.update_scene(self.d,camera=self.cam)
                camera=self.live.scene.camera[0]
                axis=dx*camera.up+dy*np.cross(camera.forward,camera.up)
                step=np.empty(4)
                mj.mju_axisAngle2Quat(step,axis/np.linalg.norm(axis),math.hypot(dx,dy)/65.)
                mj.mju_mulQuat(self.preview_quat,step,self.preview_quat.copy())
                self.preview_quat/=np.linalg.norm(self.preview_quat)
            if phase=='release':self.finish_rotation(name)
            return
        if phase=='turn_press' or self.turn_start is not None:
            if not name or self.pending_kind:return
            size=self.exterior.pixmap().deviceIndependentSize()
            pos=QPointF((self.exterior.width()-size.width())*.5+x*size.width(),
                        (self.exterior.height()-size.height())*.5+y*size.height())
            vx,vy=self.exterior.ring_vector(pos)
            if phase=='turn_press':
                self.clear_gesture()
                self.press_xy=(x,y)
                self.turn_start=math.atan2(vy,vx)
                self.exterior.drag_object=True
            else:
                if math.hypot(vx,vy)>.15:self.turn_angle=math.atan2(vy,vx)-self.turn_start
                half=self.turn_angle*.5
                self.preview_quat=np.array([math.cos(half),0.,0.,math.sin(half)])
                if phase=='release':self.finish_rotation(name)
            return
        if phase=='height_press':
            if not name or self.pending_kind:return
            self.clear_gesture()
            self.live.update_scene(self.d,camera=self.cam)
            _,self.height_drag_scale=self.project_height_handle(self.d.body(name).xpos)
            if self.height_drag_scale is not None:
                self.press_xy=(x,y)
                self.exterior.drag_object=True
            return
        if self.height_drag_scale is not None:
            dy=self.press_xy[1]-y
            position=self.height_position(name,dy*self.height_drag_scale)
            self.preview_delta=position-self.d.body(name).xpos
            if phase=='release':
                try:
                    if abs(dy)*self.exterior.pixmap().deviceIndependentSize().height()>=2 and self.preview_delta[2]:
                        self.edit_object(position.tolist())
                except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))
                finally:self.clear_gesture()
            return
        if not (0<=x<=1 and 0<=y<=1):
            if phase=='release':self.clear_gesture()
            return
        self.live.update_scene(self.d,camera=self.cam)
        point=self.table_point(x,y)
        if phase=='press':
            self.preview_delta=None
            self.drag_origin=None
            self.press_xy=(x,y)
            if self.pending_kind or self.place_selected:
                self.exterior.drag_object=True;return
            ids=np.full(3,-1,np.int32)
            aspect=self.exterior.source.width()/self.exterior.source.height()
            body=mj.mjv_select(self.m,self.d,self.live.options,aspect,x,1-y,self.live.scene,
                               np.zeros(3),ids[:1],ids[1:2],ids[2:])
            self.object_picker.setCurrentIndex(-1)
            if body>0:
                root=self.m.body(int(self.m.body_rootid[body])).name
                index=self.object_picker.findData(root)
                self.object_picker.setCurrentIndex(index)
                if index>=0 and point is not None:
                    self.drag_origin=point;self.exterior.drag_object=True
            return
        if self.press_xy is None:return
        if point is None:
            if phase=='release':self.clear_gesture()
            return
        if self.drag_origin is not None:
            start=np.array(self.press_xy)
            pixels=(np.array([x,y])-start)*[self.exterior.width(),self.exterior.height()]
            if np.linalg.norm(pixels)<3:
                self.preview_delta=None
                if phase=='release':self.clear_gesture()
                return
            self.preview_delta=np.append(point-self.drag_origin,0.)
            point=self.d.body(self.object_picker.currentData()).xpos[:2]+self.preview_delta[:2]
        if phase=='release':
            if not (self.pending_kind or self.place_selected or self.preview_delta is not None):
                self.clear_gesture();return
            try:self.edit_object(point.tolist())
            except (ValueError,RuntimeError,sqlite3.Error) as error:self.state.setText(str(error))
            finally:self.clear_gesture()

    def reset_positions(self):
        self.tabs.setCurrentIndex(0)
        self.restart()
        self.render_scene()

    def restore_default_layout(self):
        if any(self.layout_state.get(key) for key in ('added','moved','removed','orientations')):
            answer=QMessageBox.question(self,'Restaurer la scène','Retirer les objets ajoutés et restaurer les positions d’origine ?')
            if answer!=QMessageBox.Yes:return
            try:self.rooms.save_layout(self.layout_key(self.key),{})
            except sqlite3.Error as error:
                self.state.setText(str(error))
                return
        self.change(layout={})

    def restart(self):
        self.stop_archive()
        self.clear_gesture()
        self.hold_placement=scene_objects.has_height(self.layout_state)
        self.arm_prepared=False
        self.play=None
        if self.key not in self.packs:mj.mj_resetData(self.m,self.d);mj.mj_forward(self.m,self.d)
        else:reset(self.m,self.d,self.key)
        room=self.scenes.currentData(Qt.UserRole+1)
        pose=self.rooms.room_pose(room) if room else {}
        if pose:
            for j in range(self.m.njnt):
                start=int(self.m.jnt_qposadr[j])
                stop=int(self.m.jnt_qposadr[j+1]) if j+1<self.m.njnt else self.m.nq
                values=pose['joints'].get(self.m.joint(j).name,[])
                if len(values)==stop-start:self.d.qpos[start:stop]=values
            for i in range(self.m.nu):
                name=self.m.actuator(i).name
                if name in pose['controls']:self.d.ctrl[i]=pose['controls'][name]
            self.arm_prepared=self.hold_placement=True
            mj.mj_forward(self.m,self.d)
        self.state.setText('Importe un robot depuis Outils.' if self.key=='empty' else 'Position de départ')
    def position_arm(self,cmd):
        if self.reader or (self.manager.run or {}).get('active'):return
        if not self.rig or self.draft is not None:
            if cmd!='home':self.move(cmd)
            return
        if cmd=='home':
            self.stop_archive()
            self.d.ctrl[self.rig.a]=HOME
            self.state.setText('Bras en position de départ')
        else:self.move(cmd)
        self.d.qpos[self.rig.q]=self.d.ctrl[self.rig.a]
        joints=self.m.actuator_trnid[self.rig.a,0]
        self.d.qvel[self.m.jnt_dofadr[joints]]=0.
        mj.mj_forward(self.m,self.d)
        self.hold_placement=self.arm_prepared=True
        self.render_scene()

    def move(self,cmd):
        self.hold_placement=False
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
        if self.body_session is not None:return
        interval=16 if self.tabs.currentWidget()==self.direct or self.trace_play else 40
        if self.timer.interval()!=interval:self.timer.setInterval(interval)
        try:
            if self.tabs.currentWidget()==self.direct:
                self.direct.display(self.manager)
                self.judgment.update_trials(self.direct.review_items)
                return
            if self.tabs.currentIndex()!=0 or self.reader is not None or self.scanning:return
            if self.edit_scene.isChecked() or self.press_xy is not None or self.pending_kind:
                self.render_scene();return
            if self.trace_play:
                steps,states,start=self.trace_play
                step=steps[0]+(time.monotonic()-start)/self.m.opt.timestep
                index=max(0,min(len(steps)-1,int(np.searchsorted(steps,step,side='right'))-1))
                self.judgment.update_trials([(self.replay_source[1],('saved',*self.replay_source,int(steps[index])))])
                if index+1<len(steps):
                    fraction=(step-steps[index])/(steps[index+1]-steps[index])
                    self.d.qpos[:]=pose_between(self.m,states[index],states[index+1],fraction)
                else:self.d.qpos[:]=states[index]
                mj.mj_forward(self.m,self.d)
                if step>=steps[-1]:self.state.setText('Relecture terminée')
                self.render_scene()
                return
            if self.hold_placement and self.play is None:
                self.render_scene();return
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
            self.manager.sync_display(False)
            self.timer.stop();self.state.setText('Simulation interrompue · '+str(e))
    def render_scene(self):
        for view,cam in [(self.exterior,self.cam),(self.wrist,self.rig.camera if self.rig else None)]:
            if cam is not None and view.isVisible():
                self.live.update_scene(self.d,camera=cam)
                view.height_anchor=None
                if view==self.exterior and self.exterior.placing and self.object_picker.currentData():
                    root=self.m.body(self.object_picker.currentData()).id
                    if self.preview_quat is not None:
                        rotation=np.empty((3,3))
                        mj.mju_quat2Mat(rotation.ravel(),self.preview_quat)
                    for geom in self.live.scene.geoms[:self.live.scene.ngeom]:
                        if geom.objtype==mj.mjtObj.mjOBJ_GEOM and self.m.body_rootid[self.m.geom_bodyid[geom.objid]]==root:
                            geom.rgba[:3]=geom.rgba[:3]*.68+np.array([.32,.25,.04])
                            if self.preview_delta is not None:geom.pos[:]+=self.preview_delta
                            if self.preview_quat is not None:
                                pivot=self.d.xpos[root]
                                geom.pos[:]=pivot+rotation@(geom.pos-pivot)
                                geom.mat[:]=rotation@geom.mat
                pixels=self.live.render(view.render_size(QSize(640,400)))
                if view==self.exterior and view.placing and self.object_picker.currentData() and not self.pending_kind:
                    axis=self.d.xmat[root].reshape(3,3)[:,0]
                    if self.preview_quat is not None:axis=rotation@axis
                    camera=self.live.scene.camera[0]
                    right=np.cross(camera.forward,camera.up)
                    view.ring_heading=math.atan2(axis[1],axis[0])-math.atan2(right[1],right[0])
                    position=self.d.xpos[root].copy()
                    if self.preview_delta is not None:position+=self.preview_delta
                    view.height_anchor,_=self.project_height_handle(position)
                view.picture(pixels)
    def enable_remote(self):
        self.preferences.setValue('remoteEmbedded',True)
        self.remote_login_pending=True
        self.allocation.enable()
        self.refresh()

    def pair(self):
        try:link=self.manager.serve(self.tmp.name)
        except Exception as e:QMessageBox.warning(self,'Réseau indisponible',str(e));return
        QApplication.clipboard().setText(link);self.network.setText('Invitation copiée · colle-la dans l’agent du PC sur le même réseau.')
    def export(self):
        src=ASSETS.parent/'Agent_Windows.zip';dest,_=QFileDialog.getSaveFileName(self,'Exporter l’agent Windows',str(Path.home()/'Downloads'/'Agent_Windows.zip'),'ZIP (*.zip)')
        if dest:
            try:shutil.copyfile(src,dest);self.network.setText('Agent exporté. Sur le PC, extrais le ZIP puis ouvre « Connecter.cmd ».')
            except OSError as e:QMessageBox.warning(self,'Export impossible',str(e))
    def stop_training(self):
        self.queued_feedback=None
        self.feedback_limit=None
        self.manager.stop()

    def queue_feedback(self):
        notes=self.notes.toPlainText().strip()
        with self.manager.lock:
            r=self.manager.run
            if not r or not r['active'] or r['testing'] or not notes or notes==r['notes']:return
            if grasp_network.enabled(r['lesson']):
                try:grasp_network.correction(notes)
                except ValueError as error:
                    self.state.setText(str(error))
                    return
            self.queued_feedback=r['session']
            r['draining']=True
            if not r['leases']:self.manager.stop()
        self.state.setProperty('series',None)
        self.state.setText('Correction en attente de la fin des essais en cours.')
        self.refresh()

    def check_scan(self):
        QApplication.processEvents()
        if self.cancel_scan or self.exiting.is_set():raise InterruptedError()

    def observe_instruction(self,text):
        key=(self.m,self.rig.prefix,self.d.qpos.tobytes(),self.d.mocap_pos.tobytes(),self.d.mocap_quat.tobytes())
        if self.survey_cache is None or self.survey_cache[0]!=key:
            self.scanning=True
            self.cancel_scan=False
            self.state.setText('Observation de la scène…')
            self.refresh()
            try:
                self.check_scan()
                result=survey(self.m,self.rig,self.d,include_crops=True,catalog=motion_plan.objects(self.m),
                              checkpoint=self.check_scan)
                self.check_scan()
                self.survey_cache=(key,result)
            finally:
                self.scanning=False
                if not self.exiting.is_set():self.refresh()
        seen,picture,crops,visible=self.survey_cache[1]
        self.seen=dict(seen)
        positions={name:((self.seen[catalog_kind(attrs)][0]-self.rig.base)*100).round(1).tolist()
                   for name,attrs in visible.items()}
        self.balls=self.seen.pop('balle',[])
        cylinders=self.seen.pop('cylindre',[])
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
        joint_info={name:{'actuel_deg':round(float(np.rad2deg(self.d.qpos[q])),1),
                         'plage_deg':np.rad2deg(self.m.actuator_ctrlrange[a]).round(1).tolist()}
                   for name,a,q in zip(motion_plan.JOINTS,self.rig.a,self.rig.q)}
        return {'objects':visible,'visual_positions_cm':positions,'joints':joint_info,
                 'hand_cm':(100*(self.d.site_xpos[self.rig.site]-self.rig.base)).round(1).tolist(),'text':text,'images':image_paths,
                 'cubes':['cube '+c for c,points in self.seen.items() for _ in points]+['balle orange']*len(self.balls)+['cylindre vert']*len(cylinders),
                 'lessons':[x['name'] for x in self.store.items.values() if not free_grasp.matches(x) and not ball_grasp.matches(x)]}

    def start_discussion(self):
        title=self.history.action(self.selected)[0] if self.selected else self.instruction.text().strip()
        self.start_instruction(text=title,single=True,discussion=True)

    def start_instruction(self,text=None,single=False,discussion=False):
        if self.draft is not None or not self.rig or self.reader is not None or self.scanning:return
        if self.manager.run and self.manager.run['active']:return
        text=self.instruction.text().strip() if text is None else text
        if not text:
            self.state.setText('Écris une consigne ou une question sur la scène.')
            return
        self.state.setProperty('series',None)
        self.edit_scene.setChecked(False)
        self.play=None
        words=" ".join(text.casefold().replace("’","'").strip(" .!?").split())
        world_requests={'anticipe le mouvement':('world_forecast',0),'prévois le mouvement':('world_forecast',0),
                        "pousse l'objet vers la gauche":('world_push',1),"pousse l'objet vers la droite":('world_push',-1)}
        if not discussion and words in world_requests:
            op,side=world_requests[words]
            self.last_model='Modèle du monde local'
            task=motion_plan.definition([dict(op=op,ref='hand',xyz=[0,side,0],value=0)],[],text)
            if self.launch(task,single or self.watch.isChecked(),request=text,single=single) and not single:
                if task['id'] not in self.store.items:
                    self.store.items[task['id']]=task
                    self.store.write()
            return
        grasp_verb, _, grasp_target = words.partition(' ')
        cube = any_cube_request(text)
        if not discussion and (cube or (grasp_verb in ('attrape', 'prends', 'saisis')
                and grasp_target in ('', 'un objet', 'quelque chose', 'un objet inconnu',
                                     "l'objet inconnu", 'cet objet', "l'objet"))):
            self.last_model='Réseau de prise local'
            task=motion_plan.definition([dict(op='pick_unknown',ref=cube or 'hand',xyz=[0,0,0],value=0)],[],text)
            if self.selected and cube:
                task['revision']=task['id']
                task['id']=self.selected
            if self.launch(task,single or self.watch.isChecked(),request=text,single=single) and not single:
                stored=self.store.items.get(task['id'])
                if not stored or stored.get('revision',stored['id'])!=task.get('revision',task['id']):
                    self.store.items[task['id']]=task
                    self.store.write()
            return
        simple=language.simple_stack_sweep(text)
        if (simple and not discussion and not self.dialogue and self.selected is None
                and not self.notes.toPlainText().strip() and not session_history.load_dialogue(self.history,text)):
            self.language_request={'text':text,'objects':{}}
            self.last_model=''
            self.apply_plan(simple,text,single)
            return
        try:payload=self.observe_instruction(text)
        except InterruptedError:return
        except Exception as error:
            self.state.setText('Lecture de la caméra impossible · '+str(error))
            return
        visible=payload['objects']
        positions=payload['visual_positions_cm']
        previous=self.history.action(self.selected)[1] if self.selected else (self.manager.run or {}).get('lesson')
        r=self.manager.run or {}
        same_run=(r.get('request')==text and r.get('scene')==self.key and r.get('second')==(self.rig.prefix=='b_')
                  and (self.selected is None or self.selected in (r.get('action'),(r.get('lesson') or {}).get('id'))))
        if same_run:
            previous=r.get('lesson')
            observation=r.get('last_result',{})
            old_notes=r.get('notes','')
        elif self.selected:
            rows=self.history.page(self.selected,0,1)
            observation=json.loads(rows[0]['result']) if rows else {}
            ctx=self.history.context(self.selected)
            old_notes=json.loads(ctx['coaching']).get('notes','') if ctx else ''
        else:
            observation={}
            old_notes=''
        if discussion:
            turns=session_history.load_dialogue(self.history,text)
            self.dialogue=dict(context=dict(payload),turns=turns)
            self.robot_message.show_reply('')
            self.reply_panel.show()
            self.read_request(dict(payload,dialogue=[*turns,dict(role='utilisateur',text=text)],reply_only=True),True)
            return
        turns=self.dialogue['turns'] if self.dialogue and text==self.dialogue['context']['text'] else session_history.load_dialogue(self.history,text)
        precision=language.simple_precision_pick(text)
        if (precision and not self.notes.toPlainText().strip() and
                all(t['role']!='utilisateur' or t['text']==text for t in turns)):
            self.language_request=payload
            self.last_model=''
            self.apply_plan(precision,text,single)
            return
        if turns:payload['dialogue']=list(turns)
        if (not self.arm_prepared and r.get('interpreter')==self.interpreter_revision() and not payload.get('dialogue') and same_run and r.get('testing') and motion_plan.matches(previous) and old_notes==self.notes.toPlainText().strip()
                and r.get('object_catalog')==payload['objects'] and r.get('visual_positions_cm',{}).keys()==positions.keys()
                and all(np.linalg.norm(np.subtract(point,r['visual_positions_cm'][name]))<.6 for name,point in positions.items())):
            task=dict(previous,name=text,learned={})
            if self.launch(task,single or self.watch.isChecked(),request=text,single=single,object_catalog=visible):
                if not single and (task['id'] not in self.store.items or self.store.items[task['id']].get('revision',task['id'])!=task.get('revision',task['id'])):
                    self.store.items[task['id']]=task
                    self.store.write()
            return
        references_visible=(not ball_grasp.matches(previous) or 'ball' in visible) and (not free_grasp.matches(previous) or 'blue_cube' in visible)
        if (previous and references_visible and set(previous.get('bindings',{}))<=visible.keys() and
                (same_run or self.selected) and (self.notes.toPlainText().strip() or self.selected and motion_plan.matches(previous))):
            semantic={k:previous[k] for k in ('id','name','goal','steps','criteria','objective','bindings','avoid','hold_seconds','angle_sweep','gripper_only') if k in previous}
            payload.update(previous_plan=semantic,measurements=observation.get('measurements',{}),previous_notes=old_notes)
        if ball_grasp.matches(previous) and self.balls:payload['previous_object']='balle orange'
        elif free_grasp.matches(previous) and self.seen.get('bleu'):payload['previous_object']='cube bleu'
        self.pending_launch=None
        self.read_request(payload,single)

    def model_choice(self):
        if self.provider.currentData()=='ollama':return self.local_model.text().strip() or language.LOCAL_MODEL
        return self.remote_model.text().strip() or 'ChatGPT'

    def interpreter_revision(self):
        provider=self.provider.currentData()
        revision=language.REVISION+('/compact-v1' if provider=='ollama' else '')
        return revision+' / '+provider+' / '+self.model_choice()

    def save_ai(self,*_):
        provider=self.provider.currentData()
        self.preferences.setValue('aiProvider',provider)
        self.preferences.setValue('ollamaModel',self.local_model.text().strip() or language.LOCAL_MODEL)
        self.preferences.setValue('chatgptModel',self.remote_model.text().strip())
        self.local_model.setVisible(provider=='ollama')
        self.remote_model.setVisible(provider=='chatgpt')
        self.account_box.setVisible(provider=='chatgpt')
        self.preferences.sync()

    def show_settings(self):
        self.refresh()
        self.settings.showNormal()
        self.settings.raise_()
        self.settings.activateWindow()
        if self.provider.currentData()=='chatgpt':self.account_command('status')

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

    def open_session_history(self):
        current=self.dialogue['context']['text'] if self.dialogue else (self.history.action(self.selected)[0] if self.selected else self.instruction.text().strip())
        dialog=session_history.SessionHistory(self,current)
        if dialog.exec()!=QDialog.Accepted:return
        text=dialog.requests.currentText()
        self.stop_archive()
        self.tools_button.setChecked(False)
        self.edit_scene.setChecked(False)
        self.tabs.setCurrentIndex(0)
        if self.selected and self.history.action(self.selected)[0]!=text:
            self.selected=None
            self.reload_sidebar(None)
        self.instruction.setText(text)
        self.dialogue=dict(context={'text':text},turns=dialog.turns)
        self.robot_message.show_reply(next((t['text'] for t in reversed(dialog.turns) if t['role']=='robot'),''))
        self.reply_panel.show()
        self.reply.setFocus()
        self.refresh()

    def clear_dialogue(self,*_):
        self.dialogue=None
        self.reply.clear()
        self.reply_panel.hide()

    def close_dialogue(self):
        if self.reader is not None or self.scanning:
            self.cancel_read()
        self.clear_dialogue()
        self.state.clear()
        self.refresh()
        self.instruction.setFocus()

    def ask_user(self,question):
        context=dict(self.language_request)
        turns=list(context.pop('dialogue',[]))
        context.pop('diagnostic',None)
        turns.append(dict(role='robot',text=question,model=self.last_model))
        session_history.save_dialogue(self.history,context['text'],turns)
        self.dialogue=dict(context=context,turns=turns)
        self.pending_launch=None
        self.feedback_limit=None
        self.robot_message.show_reply(question)
        self.reply.clear()
        self.reply_panel.show()
        self.state.clear()
        self.reply.setFocus()

    def send_reply(self):
        text=self.reply.text().strip()
        if not text or not self.dialogue or self.reader or self.scanning or (self.manager.run or {}).get('active'):return
        turns=[*self.dialogue['turns'],dict(role='utilisateur',text=text)]
        try:context=self.observe_instruction(self.dialogue['context']['text'])
        except InterruptedError:return
        except Exception as error:
            self.state.setText('Lecture de la caméra impossible · '+str(error))
            return
        self.dialogue['context']=context
        self.read_request(dict(context,dialogue=turns,reply_only=True),True)

    def read_request(self,payload,single=False):
        notes=self.notes.toPlainText().strip()
        payload['notes']=notes
        payload['training']=not single
        self.request_context=(payload['text'],single)
        self.language_request=payload
        reader=QProcess(self)
        self.reader=reader
        reader.finished.connect(lambda code,status:self.read_finished(reader,code))
        reader.errorOccurred.connect(lambda _:self.reader_error(reader))
        self.state.setProperty('series',None)
        self.state.setText('Réponse en cours…' if payload.get('reply_only') else 'Interprétation par '+self.model_choice()+'…')
        self.refresh()
        folder=Path(self.tmp.name)/'interpretation'
        folder.mkdir(exist_ok=True)
        reader.setWorkingDirectory(str(folder))
        args=[] if getattr(sys,'frozen',False) else [str(Path(__file__).resolve().parents[1]/'desktop.py')]
        reader.start(sys.executable,[*args,'--interpret'])
        # Older execution bindings name a sphere's dominant RGB channel "rouge".
        # The wrist detector specifically recognized an orange silhouette.
        def camera_colors(objects):
            return {name:(dict(obj,color='orange') if obj=={'shape':'sphere','color':'rouge'} else obj)
                    for name,obj in objects.items()}
        packet=dict(payload,objects=camera_colors(payload.get('objects',{})))
        previous=packet.get('previous_plan')
        if previous and 'bindings' in previous:
            packet['previous_plan']=dict(previous,bindings=camera_colors(previous['bindings']))
        packet.update(provider=self.provider.currentData(),chatgpt_model=self.remote_model.text().strip(),local_model=self.local_model.text().strip() or language.LOCAL_MODEL)
        reader.write(json.dumps(packet).encode())
        reader.closeWriteChannel()
        if self.provider.currentData()!='ollama':self.read_timeout.start(150000)

    def cancel_read(self,checked=False,*,timed_out=False):
        reader=self.reader
        if reader is None and not self.scanning:return
        self.read_timeout.stop()
        self.cancel_scan=self.scanning
        self.reader=None
        if reader is not None:
            if reader.state()==QProcess.Starting:reader.started.connect(reader.kill)
            reader.kill()
        if self.dialogue and not self.dialogue['turns'] and not self.reply.text().strip():
            self.clear_dialogue()
        self.pending_launch=None
        self.feedback_limit=None
        self.queued_feedback=None
        self.state.setProperty('series',None)
        self.state.setText('Le modèle n’a pas répondu à temps. Tu peux réessayer.' if timed_out else 'Interprétation annulée.')
        self.refresh()

    def reader_error(self,reader):
        if self.reader is reader and reader.error()==QProcess.FailedToStart:
            self.reader=None
            self.read_timeout.stop()
            self.feedback_limit=None
            self.state.setText('L’interpréteur ne peut pas démarrer · '+reader.errorString())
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
                    message='Limite d’utilisation du modèle atteinte.' if limited else 'Le modèle n’a pas pu interpréter la consigne.'
                raise ValueError(message or 'La connexion au modèle est indisponible.')
            raw=bytes(reader.readAllStandardOutput())
            requested=self.remote_model.text().strip() if self.provider.currentData()=='chatgpt' else ''
            if requested and json.loads(raw).get('model')!=requested:
                raise ValueError(f'Modèle ChatGPT indisponible pour ce compte · {requested}')
            if self.language_request.get('reply_only'):
                message=json.loads(raw)
                answer=message.get('message')
                if not isinstance(answer,str) or not answer.strip():raise ValueError('Réponse illisible. Tu peux renvoyer ton message.')
                if self.dialogue:
                    self.dialogue['turns']=[*self.language_request['dialogue'],dict(role='robot',text=answer.strip(),model=message.get('model') or self.model_choice())]
                    session_history.save_dialogue(self.history,self.language_request['text'],self.dialogue['turns'])
                    self.robot_message.show_reply(answer.strip())
                    self.reply.clear()
                    self.reply.setFocus()
                    self.state.setText('Réponse partielle · Tu peux demander la suite.' if message.get('truncated') else '')
                return
            plan=language.decode(raw)
            self.last_model=plan.get('model') or self.model_choice()
            question=plan['clarification'].strip()
            if question and (plan['skill']=='unsupported' or '?' in question):
                self.ask_user(question)
                return
            if self.language_request.get('previous_plan') and plan['skill']=='lesson':
                raise ValueError('Intègre la correction au plan précédent avant de lancer un nouvel essai.')
            if plan['skill']=='unsupported':
                if self.retry_as_program(plan['clarification']):return
                self.ask_user('Peux-tu préciser le mouvement souhaité ?')
                return
            adjustments=coaching.validate(plan.get('adjustments'))
            if self.pending_launch:
                item,avoid,title,single=self.pending_launch
                self.pending_launch=None
                self.launch(item,self.watch.isChecked() or single,avoid,request=title,adjustments=adjustments,single=single)
            else:self.apply_plan(plan,*self.request_context)
        except (ValueError,TypeError,KeyError) as error:
            if not code and 'plan' in locals() and '?' in str(error):
                self.ask_user(str(error))
                return
            if not code and 'plan' in locals() and plan['skill']!='unsupported' and self.retry_as_program(str(error)):return
            self.feedback_limit=None
            self.state.setText(str(error))

    def retry_as_program(self,reason):
        payload=self.language_request
        if self.pending_launch or payload.get('diagnostic'):return False
        self.read_request(dict(payload,diagnostic=reason or 'Vérifie les mouvements composables.'),self.request_context[1])
        return True

    def apply_plan(self,plan,request=None,single=False):
        skill,target,avoid=plan['skill'],plan['target'],plan['avoid']
        seconds=lessons.check_hold(plan.get('holdSeconds',0))
        if seconds and skill not in ('grasp','liftHighest'):
            raise ValueError('La durée de maintien nécessite une consigne de prise.')
        observation=plan['observation'].strip()
        colors={'blue_cube':'bleu','red_cube':'rouge'}
        if plan.get('adjustments') and skill not in ('program','grasp','liftHighest','displace','optimize','lesson','unsupported'):
            raise ValueError('Ces indications s’appliquent aux essais d’entraînement.')
        if skill=='inspect':
            if target in colors:
                color=colors[target]
                self.state.setText('Cube '+color+(' repéré par la caméra.' if color in self.seen else ' non confirmé dans les vues de la caméra.')+' '+observation)
            else:self.state.setText('Caméra · '+observation)
            return
        if skill=='unsupported':
            raise ValueError(plan['clarification'] or 'Précise le geste souhaité.')
        if skill=='grasp' and target=='any_cube' and avoid=='none' and not plan.get('forbidden'):
            steps=[dict(op='pick_unknown',ref=target,xyz=[0.,0.,0.],value=0.)]
            if seconds:steps.append(dict(op='hold',ref='observed_object',xyz=[0.,0.,0.],value=seconds))
            plan=dict(plan,steps=steps)
            skill='program'
        elif target=='any_cube' and sum(map(len,self.seen.values()))==1:
            target=next(k for k,c in colors.items() if self.seen.get(c))
        forbidden=plan.get('forbidden',[])
        if not isinstance(forbidden,list):raise ValueError('Liste des obstacles illisible.')
        if avoid!='none':
            if avoid in motion_plan.SEARCHABLE:
                forbidden=[*forbidden,avoid] if avoid not in forbidden else forbidden
            elif not forbidden:
                raise ValueError('Indique dans le plan la forme de l’objet à éviter.')
        if skill=='grasp' and target in ('ball','red_cube','blue_cube') and (forbidden or target=='red_cube'):
            if plan.get('adjustments'):
                raise ValueError('Compose la prise en conservant les indications et chaque obstacle dans le plan.')
            steps=[dict(op='pick',ref=target,xyz=[0.,0.,0.],value=0.)]
            if seconds:steps.append(dict(op='hold',ref=target,xyz=[0.,0.,0.],value=seconds))
            plan=dict(plan,steps=steps,criteria=[])
            skill='program'
        if (skill in motion_plan.TRANSLATIONS and target=='none'
                and body_model.ready(self.brains.load_body(self.brain_id)[1])):
            skill='program'
            plan=dict(plan,steps=[motion_plan.translation(plan['skill'])],criteria=[])
        if skill=='program':
            catalog=getattr(self,'language_request',{}).get('objects',{})
            task=motion_plan.definition(plan.get('steps'),forbidden,request or self.instruction.text().strip(),
                                        catalog,plan.get('criteria',[]),plan.get('angleSweep'),plan.get('gripperOnly'))
            previous=getattr(self,'language_request',{}).get('previous_plan')
            if motion_plan.matches(previous) and self.selected==previous['id']:
                task['revision']=task['id']
                task['id']=previous['id']
            stored=self.store.items.get(task['id'])
            if stored and stored.get('revision',stored['id'])==task.get('revision',task['id']):task=stored
            if self.launch(task,single or self.watch.isChecked(),observation=observation,request=request,single=single,object_catalog=catalog):
                if not single and task is not stored:
                    self.store.items[task['id']]=task
                    self.store.write()
            return
        if forbidden:raise ValueError('Compose un plan qui recherche les obstacles indiqués et conserve la consigne principale.')
        motions={'rollLeft':'roll-','rollRight':'roll+',**{k:k for k in self.actions}}
        if skill in motions:
            if not single:raise ValueError('Pour entraîner ce mouvement simple, compose une étape motorisée mesurable.')
            if target!='none':raise ValueError('Précise le mouvement du bras ou de la pince.')
            self.tabs.setCurrentIndex(0)
            self.move(motions[skill])
            return
        if skill=='lesson':
            items=[v for v in self.store.items.values() if v['name']==plan['lesson']]
            if len(items)!=1:raise ValueError('Précise le nom de la leçon à lancer.')
            item=items[0]
        elif skill in ('grasp','liftHighest') and target=='ball':
            if len(self.balls)>1:raise ValueError('Plusieurs balles sont visibles. Laquelle veux-tu prendre ?')
            goal=ball_grasp.HEIGHT_GOAL if skill=='liftHighest' else ball_grasp.GOAL
            task=lessons.grip_definition(goal,seconds)
            item=self.store.items.get(task['id'],task)
        elif skill in ('grasp','liftHighest','displace','optimize'):
            if target not in colors:raise ValueError('Précise une cible que la caméra peut localiser pour la pince.')
            color=colors[target]
            if len(self.seen.get(color,[]))>1:raise ValueError('Plusieurs cubes de cette couleur sont visibles. La cible est ambiguë.')
            if color!='bleu':raise ValueError('Compose cette consigne avec les mouvements de la pince pour le cube rouge.')
            if skill=='optimize':
                item=spatial_goal.make(plan.get('objective'))
                item=self.store.items.get(item['id'],item)
            else:
                goal={'grasp':free_grasp.GOAL,'liftHighest':free_grasp.HEIGHT_GOAL,'displace':free_grasp.DISPLACE_GOAL}[skill]
                task=lessons.grip_definition(goal,seconds)
                item=self.store.items.get(task['id'],task)
        else:raise ValueError('Ce mouvement demande une nouvelle compétence.')
        if self.launch(item,self.watch.isChecked() or single,observation=observation,request=request or self.instruction.text().strip(),adjustments=plan.get('adjustments'),single=single):
            if single or ball_grasp.matches(item):return
            if item['id'] not in self.store.items:
                self.store.items[item['id']]=item
                self.store.write()

    def has_ball(self):
        return mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_GEOM,'ball_surface')>=0

    def start_series(self,checked=False,*,single=False):
        if self.dialogue:
            self.start_instruction(text=self.dialogue['context']['text'],single=single)
            return
        if self.selected is None:self.start_instruction(single=single);return
        title,item=self.history.action(self.selected)
        if self.replay_room:
            key,bot=self.replay_room
            self.show_layout(key,self.rooms.layout(self.layout_key(key)))
            self.bots.setCurrentIndex(bot)
            self.restart()
        avoid=self.selected.endswith('/avoid-red')
        notes=self.notes.toPlainText().strip()
        context=self.history.context(self.selected)
        saved=json.loads(context['coaching']) if context else {}
        changed=notes!=saved.get('notes','') or saved.get('interpreter')!=self.interpreter_revision()
        self.last_model=saved.get('model','')
        if (any_cube_request(title) and motion_plan.matches(item) and not item.get('avoid')
                and not item.get('criteria') and not item.get('angle_sweep')
                and len(item['steps'])==1 and item['steps'][0]['op']=='pick'):
            self.start_instruction(text=title,single=single)
            return
        if changed and (free_grasp.matches(item) or ball_grasp.matches(item) or motion_plan.matches(item)):
            self.start_instruction(text=title,single=single)
            return
        if changed and notes:
            self.edit_scene.setChecked(False)
            self.pending_launch=(item,avoid,title,single)
            self.read_request(dict(text=title,images=[],cubes=[],lessons=[],notesOnly=True))
            return
        self.launch(item,self.watch.isChecked() or single,avoid,request=title,single=single,
                    adjustments=saved.get('adjustments'))

    def launch(self,item,live,avoid_red=False,observation='',request='',adjustments=None,single=False,object_catalog=None):
        if not self.rig:return
        enabled={key for key,box in self.peers.items() if box.isChecked() and box.isEnabled()}
        if self.mac.isChecked():enabled.add('local')
        world=world_model.enabled(item)
        approach=approach_network.enabled(item)
        neural=grasp_network.enabled(item)
        if neural:
            try:grasp_network.correction(self.notes.toPlainText())
            except ValueError as error:
                self.state.setText(str(error))
                return False
        lesson={k:item[k] for k in ('id','poses','goal','objective','hold_seconds','steps','avoid','bindings','criteria','revision','angle_sweep','gripper_only') if k in item} if item else None
        if avoid_red and lesson:lesson['avoid_red']=True
        has_cube=mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,'blue_cube')>=0
        if not has_cube and (lesson is None or free_grasp.matches(lesson) or spatial_goal.matches(lesson) or lesson.get('goal')=='lift'):
            self.state.setText('Ajoute un cube bleu pour cette consigne.');return False
        if ball_grasp.matches(lesson):
            if not self.has_ball():
                self.state.setText('Ajoute une balle pour cette consigne.');return False
            lesson['ball_xy']=self.d.body('ball').xpos[:2].tolist()
            lesson['training']=self.ball_training.isChecked() and not single
            if single:lesson['test_only']=True
        if has_cube and (free_grasp.matches(lesson) or ball_grasp.matches(lesson)):
            lesson['placement']=self.d.body('blue_cube').xpos[:2].tolist()
        slot=self.key+':'+self.rig.prefix
        seed=item['learned'].get(slot,{}).get('params') if item else None
        key=action_key(item,avoid_red)
        prior=self.history.best(key,self.key,self.rig.prefix=='b_')
        learned=item['learned'].get(slot,{}) if item and not avoid_red else {}
        if motion_plan.matches(lesson) and prior:
            prior_lesson=json.loads(prior['lesson'])
            if prior_lesson.get('revision',prior_lesson['id'])!=lesson.get('revision',lesson['id']):prior=None
        if prior is None and item and item.get('goal')==free_grasp.GOAL:prior=self.history.best(key)
        if avoid_red:seed=None
        if prior and (not seed or (prior['ok'],prior['score']) >= (learned.get('ok',False),learned.get('score',-float('inf')))):
            result=json.loads(prior['result'])
            seed=result.get('used') or json.loads(prior['params'])
        if item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL):
            # Use a wrist observation when selecting a grip learned at a similar
            # location. Scene coordinates above only reconstruct the simulation.
            try:detected,_=survey(self.m,self.rig,self.d)
            except (ValueError,RuntimeError,mj.FatalError) as error:
                self.state.setText('Lecture de la caméra à la pince impossible · '+str(error))
                return False
            cubes=detected.get('bleu',[])
            transfer=None
            if len(cubes)==1:
                current_xy=self.rig.xy(cubes[0])
                lesson['relative_xy']=current_xy.tolist()
                transfer=self.history.transferable_grasp(key,current_xy,adjustments)
            legacy_seed=seed if not prior and learned.get('ok') else None
            context=self.history.context(key)
            if context:
                explore=json.loads(context['lesson']).get('explore_grip',False)
            else:
                explore=not bool(learned)
            if explore:
                lesson['explore_grip']=True
                seed=transfer or (json.loads(prior['params']) if prior and (prior['ok'] or not single) else None)
            else:
                seed=transfer or legacy_seed or free_grasp.grasp_proposal()
        procedure=(adjustments or {}).get('procedure')
        if procedure=='visual_grasp' and not (ball_grasp.matches(item) or item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL) or item is None):
            self.state.setText('La séquence de prise visuelle demande une consigne de prise du cube.');return False
        if item and item.get('poses') and ((adjustments or {}).get('search') or procedure):
            self.state.setText('Une leçon de poses ne recherche pas de cible. Choisis une consigne de prise pour guider la recherche.')
            return False
        if single and prior is None and item and item.get('hold_seconds') and not seed:
            base=lessons.grip_definition(item['goal'])
            previous=self.history.best(action_key(base,avoid_red),self.key,self.rig.prefix=='b_')
            if previous and previous['ok']:seed=json.loads(previous['result']).get('used') or json.loads(previous['params'])
        if single and seed is None and item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL):
            lesson.pop('explore_grip',None)
            seed=free_grasp.grasp_proposal()
        if single and seed is None:
            if motion_plan.matches(lesson):seed=motion_plan.DEFAULT.copy()
            elif ball_grasp.matches(lesson):
                seed=[-.014,.021,.10]
                if lesson['goal']==ball_grasp.HEIGHT_GOAL:seed.append(.15)
            elif free_grasp.matches(lesson):
                import random
                seed=lessons.candidate(random.Random(0),lesson,None,None)
            elif lesson:seed=[v for pose in lesson['poses'] for v in pose]
            else:seed=[-.019,.0175]
        validated=self.history.validated_params(key,self.key,self.rig.prefix=='b_',adjustments)
        if validated is not None:seed=validated
        layout=copy.deepcopy(self.layout_state)
        for obj in ('blue_cube','ball'):
            if mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,obj)<0:continue
            position=self.d.body(obj).xpos
            moved=layout.setdefault('moved',{})
            moved[obj]=position.tolist()
        try:
            limit=self.feedback_limit if self.feedback_limit is not None else self.maximum.value()
            self.feedback_limit=None
            motor_model=None
            if motion_plan.can_use_body(lesson):
                _, learned_body=self.brains.load_body(self.brain_id)
                if body_model.ready(learned_body):motor_model=learned_body
            vision_model=None
            if free_grasp.matches(lesson) or motion_plan.can_use_vision(lesson):
                _,vision_model=self.brains.load_vision(self.brain_id)
            predictive_model=None
            if lessons.uses_predictive_vision(lesson):
                _,predictive_model=self.brains.load_predictive(self.brain_id)
            self.manager.start(self.key,self.rig.prefix=='b_',enabled,1 if single else limit,self.until.isChecked(),lesson,live,seed,self.views.value(),request or (item['name'] if item else BUILTIN_NAME),key,item,layout=layout,continuous_policy=self.brains.motor_policy(self.brain_id) if motor_policy.enabled(lesson) else None,learn_motor=partial(self.brains.learn_motor,self.brain_id) if motor_policy.enabled(lesson) else None,approach_policy=self.brains.approach_policy(self.brain_id) if approach else None,learn_approach=partial(self.brains.learn_approach,self.brain_id) if approach else None,parallel=self.parallel.value(),sync_frames=live,world_policy=self.brains.world_policy(self.brain_id) if world else None,learn_world=partial(self.brains.learn_world,self.brain_id) if world else None,grasp_policy=self.brains.grasp_policy(self.brain_id) if neural else None,learn_grasp=partial(self.brains.learn_grasp,self.brain_id) if neural else None,notes=self.notes.toPlainText().strip(),adjustments=adjustments,interpreter=self.interpreter_revision(),model_name=getattr(self,'last_model',''),testing=single,motor_model=motor_model,vision_model=vision_model,predictive_model=predictive_model,learn_predictive=partial(self.brains.learn_predictive,self.brain_id),trial_seconds=self.trial_seconds.value(),room=self.layout_key(self.key),varied=self.vary.isChecked(),object_zones=self.training_zones(),initial_state={name:getattr(self.d,name).tolist() for name in ('qpos','qvel','ctrl')} if world or single or self.vary.isChecked() or self.arm_prepared else None)
            self.manager.run['object_catalog']=object_catalog
            self.manager.run['visual_positions_cm']=getattr(self,'language_request',{}).get('visual_positions_cm',{})
            self.stop_archive()
            self.edit_scene.setChecked(False)
            if not single:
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
    def ensure_local_lanes(self, count, occupied=0):
        self.local_target=count
        self.local_lanes={lane:t for lane,t in self.local_lanes.items() if t.is_alive()}
        if len(self.local_lanes)>=count or len(self.local_lanes)>occupied:return
        lane=next(i for i in range(count) if i not in self.local_lanes)
        thread=threading.Thread(target=self.local_loop,args=(lane,),daemon=True)
        try:thread.start()
        except RuntimeError:return
        self.local_lanes[lane]=thread

    def local_loop(self,lane):
        while lane<self.local_target and not self.exiting.is_set():
            job=self.manager.pulse('local','Ce Mac','CPU',lane=lane)
            if not job:self.exiting.wait(.12);continue
            try:
                params=job['params'] if job['lesson'] or job.get('initial_state') else self.metal.choose(job['params'])
                with self.manager.lock:
                    current=self.manager.run
                    if not current or job['id'] not in current['leases']:continue
                    if current['seed'] is not None and job['params'] and job['params'][0]==current['seed']:
                        params[0]=current['seed']
                    current['leases'][job['id']]['params']=params
                def frame(step,total,q,stage=''):
                    return self.manager.frame('local',job['id'],step,total,q.tolist(),stage)
                def cancelled():
                    with self.manager.lock:
                        run=self.manager.run
                        return not run or not run['active'] or job['id'] not in run['leases']
                def grasp_decision(signal,activity='grasp_activity'):
                    self.manager.grasp_decision(job['id'],signal,activity)
                results=cpu_batch(job['scene'],job['second'],params,job['lesson'],frame if job['live'] else None,record=job.get('record',False),layout=job.get('layout'),adjustments=job.get('adjustments'),initial_state=job.get('initial_state'),trial_seconds=job.get('trial_seconds',0),cancelled=cancelled,on_decision=grasp_decision if approach_network.enabled(job['lesson']) else None)
                self.manager.finish('local',job['id'],results)
            except Exception as e:self.manager.finish('local',job['id'],[],str(e))
    def refresh(self):
        self.allocation_status.setText(self.allocation.message)
        self.remote_pair.setVisible(not self.allocation.ready)
        if self.remote_login_pending and (self.allocation.url or self.allocation.ready):
            self.remote_login_pending=False
            if self.allocation.url:
                QDesktopServices.openUrl(QUrl(self.allocation.url))
        with self.manager.lock:
            r=self.manager.run;busy=bool(r and r['active'])
            local_count=1
            if busy and 'local' in r['allowed'] and not r.get('draining'):
                capacity=r['parallel'] or os.cpu_count() or 1
                local_count=max(1,min(capacity,r['limit']-r['completed']))
            occupied=sum(lease['peer']=='local' and 'review' not in lease for lease in r['leases'].values()) if busy else 0
            self.ensure_local_lanes(local_count,occupied)
            if self.queued_feedback and not busy and r and self.queued_feedback==r['session']:
                self.queued_feedback=None
                self.feedback_limit=max(1,r['limit']-r['completed'])
                self.start_instruction(text=r['request'])
                if self.reader is None:self.feedback_limit=None
                return
            for ident,peer in self.manager.peers.items():
                if ident=='local':continue
                if ident not in self.peers:
                    box=QCheckBox();box.setChecked(True);self.targets.addWidget(box);self.peers[ident]=box
                online=time.monotonic()-peer['seen']<15
                box=self.peers[ident];box.setText(peer['name']+' · '+peer['backend']+('' if online else ' · hors ligne'));box.setEnabled(online and not busy)
            if r and r['testing'] and not busy and not r.get('test_logged'):
                session_history.save_test(self.history,r)
                r['test_logged']=True
            if r and r['testing'] and not busy and not r.get('applied') and r['completed']:
                frame=next(iter(r['frames'].values()),None)
                if self.rig and frame and self.key==r['scene'] and len(frame['positions'][0])==self.m.nq:
                    self.d.qpos[:]=frame['positions'][0];self.d.qvel[:]=0
                    self.d.ctrl[self.rig.a]=self.d.qpos[self.rig.q]
                    mj.mj_forward(self.m,self.d)
                r['applied']=True
            if r:
                self.run_request.setText(r['request'])
                text='En cours' if busy else 'Terminé' if r['wins'] or r['completed']==r['limit'] else 'Arrêté'
                if r['stopped_on_success']:text='Validé sur 3 variantes' if r.get('validated') is not None else 'Arrêt à la première réussite'
                if r.get('angles'):
                    if not busy and not r['testing']:
                        text='Parcours terminé' if r['angle_index']==len(r['angles']) else 'Parcours en pause'
                    text+=' · '+motion_plan.sweep_status(r)
                if r['error']:text='Erreur · '+r['error']
                rate=success_rate(r['lesson'],r['wins'],r['completed'])
                self.count.setText(f"{text}   ·   {r['completed']} essais   ·   {rate or spatial_goal.summary(r)}")
                info=[f"{self.manager.peers.get(p,{}).get('name','Machine')} : {n}" for p,n in r['counts'].items()]
                if busy and not any(p=='local' or time.monotonic()-self.manager.peers.get(p,{}).get('seen',0)<15 for p in r['allowed']):
                    info.append('En attente d’une machine sélectionnée')
                self.breakdown.setText('    '.join(info))
            self.replay.setEnabled(bool(r and r['best'] and not busy));self.end.setEnabled(busy)
            any_enabled=self.mac.isChecked() or any(b.isChecked() and b.isEnabled() for b in self.peers.values())
            self.begin.setEnabled(bool(self.rig) and not busy and any_enabled)
            reading=self.reader is not None or self.scanning
            self.cancel_interpretation.setVisible(reading)
            if reading:self.begin.setEnabled(False);self.replay.setEnabled(False)
            self.ball_training.setVisible(bool(self.rig) and self.has_ball())
            self.ball_training.setEnabled(not busy and not reading and not self.draft)
            self.manual.setEnabled(not (reading or busy))
            self.home_arm.setEnabled(bool(self.rig) and self.draft is None)
            self.session_button.setEnabled(not (reading or busy) and self.draft is None)
            self.provider.setEnabled(not (reading or busy))
            self.local_model.setEnabled(not (reading or busy))
            self.remote_model.setEnabled(not (reading or busy))
            drafting=self.draft is not None
            editable=not (busy or drafting or reading)
            self.calibrate_camera.setEnabled(editable and self.body_session is None)
            self.human_goal.setEnabled(editable and bool(self.rig) and self.body_session is None)
            coaching_live=busy and not r['testing'] and not reading
            self.notes.setReadOnly(not editable and (not coaching_live or bool(self.queued_feedback)))
            self.notes.setVisible((self.notes_toggle.isChecked() or bool(self.notes.toPlainText().strip())) and (editable or coaching_live))
            self.notes_toggle.setEnabled(editable or coaching_live)
            can_place=editable and not self.trace_play and self.play is None and not self.tools_button.isChecked() and self.tabs.currentIndex()==0
            self.exterior.placing=bool(can_place)
            self.update_height_controls()
            self.object_menu.menuAction().setEnabled(bool(can_place))
            self.vary.setEnabled(editable)
            self.edit_zones.setEnabled(editable)
            if self.tabs.currentWidget()!=self.direct and not (self.tabs.currentIndex()==0 and self.trace_play):
                self.judgment.update_trials([])
            showing_live=bool(busy and self.tabs.currentWidget()==self.direct)
            self.sidebar.setVisible(not showing_live and self.width()>=880)
            self.compact_navigation.setVisible(not showing_live and self.width()<880)
            self.action_title.setVisible(not busy and self.selected is not None)
            self.state.setVisible(not showing_live or bool(r and r['error']))
            self.calibrate_camera.setVisible(not showing_live and bool(self.rig) and 'solo' in self.packs)
            self.scenes.setVisible(not showing_live)
            self.bots.setVisible(not showing_live and self.bots.count()>1)
            self.brain_button.setVisible(not showing_live)
            self.apply_feedback.setVisible(coaching_live and self.notes.isVisible())
            self.apply_feedback.setEnabled(coaching_live and not self.queued_feedback and bool(self.notes.toPlainText().strip()) and self.notes.toPlainText().strip()!=r.get('notes',''))
            self.scene_controls.setEnabled(editable or coaching_live)
            self.restore_scene.setEnabled(editable)
            self.new_room_action.setEnabled(editable)
            self.delete_room_action.setEnabled(editable and bool(self.scenes.currentData(Qt.UserRole+1)))
            self.trial_seconds.setEnabled(editable)
            self.discuss_button.setVisible(not busy and not reading and not drafting and self.dialogue is None)
            self.discuss_button.setEnabled(editable and bool(self.rig))
            self.reply_panel.setVisible(self.dialogue is not None and not busy)
            self.reply.setEnabled(editable)
            self.send_reply_button.setEnabled(editable and bool(self.reply.text().strip()))
            self.execute_here.setEnabled(editable and any_enabled and bool(self.rig))
            self.edit_scene.setEnabled(editable)
            self.object_picker.setEnabled(editable and self.object_picker.count()>0)
            for w in [self.instruction,self.try_instruction]:w.setEnabled(bool(self.rig) and not busy and not drafting and not reading)
            self.new_action.setVisible(not drafting);self.new_action.setEnabled(bool(self.rig) and not busy and not reading)
            self.tools_button.setEnabled(not busy and not reading and not drafting)
            for w in [self.goal,self.add_pose,self.finish_lesson,self.cancel_lesson]:w.setVisible(drafting)
            self.add_pose.setEnabled(drafting and len(self.draft)<6)
            self.finish_lesson.setEnabled(bool(self.draft))
            for w in [self.mac,self.maximum,self.watch,self.action_list,self.compose]:w.setEnabled(not busy and not drafting and not reading)
            for w in [self.scenes,self.bots,self.brain_button,self.importer]:w.setEnabled(not busy and not drafting and not reading)
            self.compact_navigation.setEnabled(not busy and not drafting and not reading)
            self.reset_button.setEnabled(not busy and not drafting and not reading)
            written=self.selected is None
            self.instruction.setVisible(written and not busy)
            scene_summary=bool(busy and self.display_pages.currentWidget()==self.scene_page and self.tabs.currentWidget()!=self.direct)
            self.scene_run_info.setVisible(scene_summary)
            if scene_summary:
                self.scene_run_info.setText('  ·  '.join(filter(None,[r['request'],success_rate(r['lesson'],r['wins'],r['completed'])])))
            self.active_request.setVisible(busy and self.tabs.currentWidget()!=self.direct)
            if busy:self.active_request.setText(r['request'])
            if self.network_view.isVisible():self.network_view.refresh_model()
            self.begin.setVisible(not busy and not reading)
            self.begin.setEnabled(bool(self.rig) and any_enabled and not (drafting or reading or busy))
            self.end.setVisible(busy)
            self.refresh_action(r,busy,reading,drafting)
            workshop_title=self.action_title.text() if self.selected else self.instruction.text()
            self.direct.objective.setVisible(busy or self.direct.scene_only or
                                             self.direct.objective.text()!=workshop_title)
            self.record_label.setVisible(self.tabs.currentWidget()!=self.direct)
            self.switch_view.setVisible(bool(r and (self.selected==r.get('action') or r['testing'] and self.selected and self.history.action(self.selected)[0]==r['request']) and r['live'] and self.direct.session==r['session'] and not (busy or drafting or reading)))
            self.switch_view.setText('Voir la scène' if self.tabs.currentWidget()==self.direct else 'Revoir les essais')
            if r and not r['live'] and not reading and self.state.property('series')==r['session']:
                self.state.setText(self.count.text())
            if drafting:self.begin.setEnabled(False);self.replay.setEnabled(False)
            if r and not r['testing'] and not busy and r['best'] and r['lesson'] and self.saved_session!=r['session']:
                if ball_grasp.matches(r['lesson']):
                    if not (r['lesson'].get('training') and r['best_ok']):
                        self.saved_session=r['session'];return
                    goal=r['lesson']['goal']
                    task=lessons.grip_definition(goal,r['lesson'].get('hold_seconds',0))
                    if task['id'] not in self.store.items:
                        self.store.items[task['id']]=task
                        self.store.write()
                if r['lesson']['id'] not in self.store.items or r['lesson'].get('avoid_red'):
                    self.saved_session=r['session'];return
                item=self.store.items[r['lesson']['id']];slot=r['scene']+(':'+'b_' if r['second'] else ':')
                best=r['best']
                previous=item['learned'].get(slot,{})
                validated=r['validated'] is not None
                params=r['validated'] if validated else r['used'] if ball_grasp.matches(item) else best[1]
                score=r['validated_score'] if validated else best[0]
                rank=(validated,r['best_ok'],score)
                prior_rank=(previous.get('validated',False),previous.get('ok',False),previous.get('score',-float('inf')))
                if rank>prior_rank:
                    item['learned'][slot]={'score':score,'params':params,'ok':r['best_ok'],'validated':validated}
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
        self.compact_actions.setCurrentIndex(self.action_list.currentRow())

    def stop_archive(self):
        self.judgment.update_trials([])
        self.trace_play=None
        self.replay_source=None
        self.replay_room=None
        self.play=None

    def select_action(self,key):
        self.clear_dialogue()
        self.edit_scene.setChecked(False)
        self.stop_archive()
        self.selected=key
        self.compact_actions.setCurrentIndex(self.compact_actions.findData(key) if key else -1)
        context=self.history.context(key) if key else None
        self.notes.setPlainText(json.loads(context['coaching']).get('notes','') if context else '')
        self.state.setProperty('series',None)
        self.tabs.setCurrentIndex(0)
        self.tools_button.setChecked(False)
        self.summary_version=None
        if key is None:
            self.show_layout(self.key,self.rooms.layout(self.layout_key(self.key)))
            self.action_list.setCurrentRow(-1)
            self.instruction.clear()
            self.state.clear()
        else:
            self.restore_action_scene(key)
        self.refresh()
        if key is None:
            self.instruction.setFocus()

    def show_layout(self,key,layout):
        index=self.scenes.currentIndex() if self.scenes.currentData()==key else self.scenes.findData(key)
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
            self.show_layout(room,self.rooms.layout(self.layout_key(room)))
            if not keep_room:self.bots.setCurrentIndex(self.bots.findData('second' if context['second'] else 'arm'))
            self.restart()
        self.state.clear()

    def refresh_action(self,run,busy,reading,drafting):
        key=self.selected
        self.details.setVisible(bool(key) and not drafting and not busy)
        version=(key,run['session'] if run else None,run['completed'] if run else 0,busy,self.vary.isChecked())
        if version!=self.summary_version:
            self.summary_version=version
            self.total,wins=self.history.outcomes(key) if key else (0,0)
            self.leader=self.history.best(key) if key else None
            name,definition=self.history.action(key) if key else ('Nouvelle consigne',None)
            goal=run['lesson'] if busy else definition
            reach=motion_plan.compares_reach(goal)
            comparison=spatial_goal.matches(goal)
            sweep=(goal or {}).get('angle_sweep')
            self.until.setEnabled(not sweep and not comparison and not reach)
            self.until.setText('Arrêter à la fin du parcours angulaire' if sweep else 'Comparer les positions atteintes' if reach else 'Distance sans seuil de réussite' if comparison else 'Arrêter après 3 variantes réussies' if self.vary.isChecked() else 'Arrêter à la première réussite')
            self.action_title.setText(run['request'] if busy and run and run.get('action')==key else name)
            lines=[f'{self.total} essais enregistrés' if self.total!=1 else '1 essai enregistré']
            if self.total:
                rate=success_rate(definition,wins,self.total)
                if rate:lines.append(rate)
            if self.leader:
                lines.append(f"Meilleur essai {self.leader['num']}")
            if definition and definition.get('learned') and not self.total:
                records=[entry for entry in definition['learned'].values() if 'score' in entry]
                if records:
                    record=max(records,key=lambda e:(e.get('ok',False),e['score']))
                    lines.append('Meilleur antérieur · '+result_text(dict(record,measured=True,ok=record.get('ok',False)),definition))
                else:lines.append('Paramètres antérieurs disponibles')
            if motion_plan.compares_reach(definition):
                lines.append(('Minimiser' if motion_plan.reach_sign(definition)<0 else 'Maximiser')+' · '+motion_plan.reach_label(definition))
            if definition and definition.get('criteria'):
                lines.append('Cibles · '+motion_plan.criteria_text(definition['criteria']))
            self.record_label.setText('   ·   '.join(lines))
        self.execute_here.setVisible(not busy and not drafting)
        self.limit_label.setText('Essais à ajouter' if self.total else 'Maximum d’essais')
        self.begin.setText('Réentraîner' if key and self.total else 'Entraîner')
        self.replay.setVisible(bool(self.leader) and not busy and not drafting)
        self.replay.setEnabled(not reading)
        self.history_button.setEnabled(bool(self.total) and not (busy or reading))
        self.delete_button.setEnabled(not (busy or reading or drafting))

    def browse_history(self):
        if not self.selected:return
        dialog=TrialBrowser(self,self.history,self.selected,self.action_title.text(),self.play_trial)
        dialog.exec()

    def delete_action(self):
        key=self.selected
        if not key:return
        title,item=self.history.action(key)
        message=f'Supprimer « {title} » et tous ses essais enregistrés ?'
        if item and item.get('goal') in (free_grasp.GOAL,free_grasp.HEIGHT_GOAL):
            message+=' Si tu redonnes cette consigne, le robot cherchera une nouvelle prise.'
        answer=QMessageBox.question(self,'Supprimer l’action',message,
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
        if self.selected:
            best=self.history.best(self.selected)
            if best:self.play_trial(self.selected,best['num'])

    def play_trial(self,key,num):
        self.edit_scene.setChecked(False)
        trial=self.history.trial(key,num)
        if not trial:return
        if trial['scene'] not in self.packs:
            self.state.setText('Le modèle local de cette scène est requis pour la relecture.');return
        original_room=self.replay_room or (self.key,self.bots.currentIndex())
        self.stop_archive()
        replay_layout=json.loads(trial['layout'])
        replay_result=json.loads(trial['result'])
        if 'variant_scale' in replay_result:replay_layout['scale']=replay_result['variant_scale']
        self.show_layout(trial['scene'],replay_layout)
        self.bots.setCurrentIndex(self.bots.findData('second' if trial['second'] else 'arm'))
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
    def save_window(self):
        self.preferences.setValue('windowGeometry',self.saveGeometry())
        self.preferences.sync()

    def closeEvent(self,event):
        if self.body_session is not None:self.body_session.reject()
        self.save_window()
        self.read_timeout.stop()
        if self.account_process:
            self.account_process.kill();self.account_process.waitForFinished(1000)
        if self.reader is not None:
            reader=self.reader;self.reader=None;reader.kill();reader.waitForFinished(1000)
        self.exiting.set();self.manager.stop();self.timer.stop();self.panel.stop()
        self.brains.close()
        self.legacy_allocation.close()
        self.allocation.close()
        if self.manager.server:self.manager.server.shutdown();self.manager.server.server_close()
        self.direct.close_renderer()
        if self.live:self.live.close()
        self.tmp.cleanup();super().closeEvent(event)

def main():
    app=QApplication(sys.argv);app.setApplicationName('Hangar Robotique')
    apply_theme(app)
    window=App()
    app.aboutToQuit.connect(window.save_window)
    window.show()
    return app.exec()
if __name__=='__main__':sys.exit(main())
