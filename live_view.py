"""Render live MuJoCo states published by the machines assigned to the run."""
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from display_renderer import DisplayRenderer
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QComboBox, QVBoxLayout,
                               QHBoxLayout, QGridLayout, QSizePolicy)
import numpy as np
import mujoco as mj
from physics import scene_model
import coaching
import free_grasp
import spatial_goal
import ball_grasp


class LiveView(QWidget):
    def __init__(self, view_class, camera, confirm):
        super().__init__()
        self.camera = camera
        self.confirm = confirm
        self.session = self.renderer = self.last = self.pending = None
        self.limit = 2
        self.focus_id = None
        self.visible_ids = []
        self.press = None
        self.click_targets = {}
        self.grid_camera = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.objective = QLabel()
        self.objective.setWordWrap(True)
        self.machine = QComboBox()
        self.machine.setAccessibleName('Machine affichée')
        self.view_mode = QComboBox()
        self.view_mode.setAccessibleName('Angle de vue')
        self.view_mode.addItems(['Vue extérieure', 'Caméra à la pince'])
        top = QHBoxLayout()
        self.back = QPushButton('Retour à la grille')
        self.back.clicked.connect(self.leave_focus)
        self.back.hide()
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.escape.activated.connect(self.leave_focus)
        self.escape.setEnabled(False)
        top.addWidget(self.back)
        top.addWidget(self.objective, 1)
        top.addStretch()
        top.addWidget(self.machine)
        top.addWidget(self.view_mode)
        layout.addLayout(top)
        self.visual_report = QLabel()
        self.visual_report.setWordWrap(True)
        layout.addWidget(self.visual_report)
        self.grid = QGridLayout()
        layout.addLayout(self.grid, 1)
        self.tiles = []
        for i in range(4):
            box = QWidget()
            col = QVBoxLayout(box)
            col.setContentsMargins(0, 0, 0, 0)
            label = QLabel()
            view = view_class(camera)
            view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            view.setFocusPolicy(Qt.StrongFocus)
            for target in (box,label,view):
                self.click_targets[target] = i
                target.installEventFilter(self)
                target.setCursor(Qt.PointingHandCursor)
            col.addWidget(label)
            col.addWidget(view, 1)
            self.grid.addWidget(box, i//2, i%2)
            self.tiles.append((box, label, view))
            box.hide()
        self.review = QWidget()
        actions = QHBoxLayout(self.review)
        actions.setContentsMargins(0, 0, 0, 0)
        self.review_label = QLabel()
        actions.addWidget(self.review_label, 1)
        for label, held in [('Balle tenue', True), ('Balle tombée', False)]:
            control = QPushButton(label)
            control.clicked.connect(lambda _, v=held: self.confirm_review(v))
            actions.addWidget(control)
        layout.addWidget(self.review)
        self.review.hide()
        self.status = QLabel()
        layout.addWidget(self.status)

    def eventFilter(self, target, event):
        index = self.click_targets.get(target)
        if index is None or self.focus_id is not None or index >= len(self.visible_ids):
            return super().eventFilter(target,event)
        trial = self.visible_ids[index]
        kind = event.type()
        if kind == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            self.press = (target,trial,event.globalPosition())
            # The image must also receive the press to start orbiting. Handle
            # captions and the surrounding tile here before Qt bubbles it up.
            if target is not self.tiles[index][2]:
                return True
        elif kind == QEvent.MouseMove and self.press:
            if (event.globalPosition()-self.press[2]).manhattanLength() >= QApplication.startDragDistance():
                self.press = None
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            press,self.press = self.press,None
            if (press and press[:2] == (target,trial) and target.rect().contains(event.position().toPoint())
                    and (event.globalPosition()-press[2]).manhattanLength() < QApplication.startDragDistance()):
                self.open_focus(trial)
                return True
        elif kind == QEvent.KeyPress and event.key() in (Qt.Key_Return,Qt.Key_Enter,Qt.Key_Space):
            self.open_focus(trial)
            return True
        return super().eventFilter(target,event)

    def open_focus(self, trial):
        self.focus_id = trial
        self.grid_camera = (self.view_mode.currentIndex(),self.camera.azimuth,self.camera.elevation,self.camera.distance)
        self.back.show()
        self.back.setFocus()
        self.escape.setEnabled(True)
        self.last = None

    def leave_focus(self):
        if self.grid_camera is not None:
            mode,self.camera.azimuth,self.camera.elevation,self.camera.distance = self.grid_camera
            self.view_mode.setCurrentIndex(mode)
        self.focus_id = self.grid_camera = self.press = None
        self.back.hide()
        self.escape.setEnabled(False)
        self.last = None

    def confirm_review(self, verdict):
        if self.pending:
            self.confirm(self.pending['peer'], verdict, self.pending['job'])

    def close_renderer(self):
        if self.renderer:
            self.renderer.close()
            self.renderer = None

    def begin(self, run, observation=''):
        self.leave_focus()
        self.visible_ids = []
        self.reading = 'Caméra · '+observation if observation else ''
        self.pending = self.last = None
        self.review.hide()
        self.session = run['session']
        self.model = scene_model(run['scene'],run.get('layout'))
        self.base_name = ('b_' if run['second'] else '') + 'base'
        self.data = mj.MjData(self.model)
        self.close_renderer()
        self.renderer = DisplayRenderer(self.model)
        lesson = run['lesson'] or {}
        self.ball = ball_grasp.matches(lesson)
        self.height_goal=lesson.get('goal')==free_grasp.HEIGHT_GOAL
        procedure=run.get('adjustments',{}).get('procedure')
        if procedure:
            sequence='Caméra → cible repérée → approche → mise en position → prise' if procedure=='visual_grasp' else 'Recherche caméra avant manipulation'
            self.reading='   ·   '.join(filter(None,(self.reading,sequence)))
        if run.get('model_name'):self.reading='   ·   '.join(filter(None,(run['model_name'],self.reading)))
        if self.height_goal:self.reading='   ·   '.join(filter(None,(self.reading,'Objectif : hauteur tenue maximale')))
        self.comparison = lesson.get('objective')
        self.displacing = lesson.get('goal') == free_grasp.DISPLACE_GOAL or bool(self.comparison)
        if self.comparison:
            self.start_xy = lesson.get('placement', self.model.body('blue_cube').pos[:2])
            self.reading += ('    ·    ' if self.reading else '') + spatial_goal.make(self.comparison)['name']
        self.constraint = ' · Cube rouge non repéré au balayage' if lesson.get('avoid_red') else ''
        self.objective.setText(run['request'])
        self.wrist_camera = ('b_' if run['second'] else '') + 'wrist_view'
        self.machine.clear()
        self.machine.addItem('Toutes les machines', None)
        self.machine.hide()
        for box, _, _ in self.tiles:
            box.hide()
        self.status.setText('En attente des premières positions…')
        self.visual_report.setText(self.reading)
        self.visual_report.setVisible(bool(self.reading))

    def display(self, manager):
        with manager.lock:
            r = manager.run
            if not r or self.session != r['session']:
                return
            busy, count, wins, limit = (r[k] for k in ('active','completed','wins','limit'))
            running = sum(len(job['params']) for job in r['leases'].values())
            error = r['error']
            result_summary = spatial_goal.summary(r)
            names = {p: manager.peers.get(p, {}).get('name', p) for p in r['allowed']}
            frames = [f.copy() for f in r['frames'].values()]
        for peer, name in names.items():
            if self.machine.findData(peer) < 0:
                self.machine.addItem(name, peer)
        self.machine.setVisible(len(names) > 1)
        selected = self.machine.currentData()
        frames = sorted((f for f in frames if not selected or f['peer']==selected),
                        key=lambda f: (not (busy and f.get('review')), f['first']))
        rows = [(f,i) for f in frames for i in range(len(f['positions']))]
        # Prioritize the pending verdict, then current trials over finished batches.
        rows.sort(key=lambda t: (not (busy and t[0].get('review')), bool(t[0]['results']),
                                 -t[0]['first'] if t[0]['results'] else t[0]['first']))
        if self.focus_id is not None:
            # Search all current frames: sorting or shrinking the grid must never
            # replace the selected attempt with a different one in the same slot.
            focused = [(f,i) for f,i in rows if (f['job'],i)==self.focus_id]
            superseded=focused and focused[0][0]['results'] and any(
                f['first']>focused[0][0]['first'] for f,i in rows)
            if focused and not superseded:rows=focused
            else:self.leave_focus()
        rows = rows[:self.limit]
        self.visible_ids = [(f['job'],i) for f,i in rows]
        self.pending = next((f for f,_ in rows if busy and f.get('review')), None)
        self.review.setVisible(bool(self.pending))
        if self.pending:
            self.review_label.setText(f"Vérifier la prise de l’essai {self.pending['first']}")
        activity = f'{running} en cours' if busy else 'Série terminée'
        self.status.setText(error or f"{activity}   ·   {count} / {limit} essais   ·   {result_summary}{self.constraint}")
        report = '   ·   '.join(filter(None,[self.reading, next((f.get('adjustment') for f,_ in rows if f.get('adjustment')), '')]))
        self.visual_report.setText(report)
        self.visual_report.setVisible(bool(report))
        for index, (box, _, _) in enumerate(self.tiles):
            box.setVisible(index < len(rows))
        self.grid.activate()
        sizes = [tile[2].render_size(QSize(448,300)) for tile in self.tiles[:len(rows)]]
        key = (busy, self.limit, tuple((f['job'], f['step'], f['stage'], tuple(f['results']), i) for f,i in rows),
               self.view_mode.currentIndex(), self.camera.azimuth, self.camera.elevation, self.camera.distance, self.size(), self.devicePixelRatioF(), sizes)
        if self.last == key:
            return
        self.last = key
        for index, (_, label, view) in enumerate(self.tiles[:len(rows)]):
            frame, i = rows[index]
            stage = frame['stage']
            verdict = ('Réussi' if frame['results'][i] else 'Raté') if frame['results'] else 'En cours' if busy else 'Interrompu'
            if self.ball and (busy or frame['results']):
                verdict = ball_grasp.LABELS.get(stage, verdict)
            elif busy and not frame['results']:
                verdict = {'search':'Recherche du cube','found':'Cube repéré','missing':'Cube introuvable',
                           'grasp':'Déplacement' if self.displacing else 'Tentative de prise'}.get(stage,coaching.STAGES.get(stage,verdict))
            if self.height_goal and frame['results'] and frame['results'][i]:
                verdict='Hauteur tenue · '+spatial_goal.format_distance(frame['measures'][i])
            self.data.qpos[:] = frame['positions'][i]
            mj.mj_forward(self.model,self.data)
            if self.comparison:
                distance = spatial_goal.distances(self.comparison, self.data.body('blue_cube').xpos, self.data.body(self.base_name).xpos, self.start_xy)
                if frame['results']:
                    distance = frame['measures'][i]
                    verdict = 'Distance finale' if distance is not None else 'Cible introuvable'
                if distance is not None:
                    verdict += ' · ' + spatial_goal.format_distance(distance)
            view.setAccessibleName(f"Essai {frame['first']+i}")
            view.setCursor(Qt.OpenHandCursor if self.focus_id is not None else Qt.PointingHandCursor)
            label.setText(f"Essai {frame['first']+i}   ·   {verdict}")
            self.renderer.update_scene(self.data,camera=self.wrist_camera if self.view_mode.currentIndex()==1 else self.camera)
            view.picture(self.renderer.render(sizes[index]))
