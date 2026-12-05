"""Render live MuJoCo states published by the machines assigned to the run."""
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from application_mac.display_renderer import DisplayRenderer
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QComboBox, QVBoxLayout,
                               QHBoxLayout, QGridLayout, QSizePolicy)
from collections import deque
import math
import time
import numpy as np
import mujoco as mj
from entrainement.physics import JOINTS, scene_model
from entrainement import motion_plan
from entrainement import coaching
from entrainement import free_grasp
from entrainement import spatial_goal
from entrainement import ball_grasp


def success_rate(lesson,wins,completed):
    if spatial_goal.matches(lesson) or motion_plan.compares_reach(lesson) or (lesson or {}).get('id','').startswith('avis/'):
        return ''
    if not completed:return 'Réussite · en attente du premier résultat'
    percent=f'{100*wins/completed:.1f}'.removesuffix('.0').replace('.',',')
    return f'{percent} % de réussite · {wins}/{completed}'


def pose_between(model, start, end, fraction):
    if fraction <= 0:return start
    if fraction >= 1:return end
    # Free joints contain quaternions. Interpolate in MuJoCo's tangent space.
    start=np.asarray(start,dtype=np.float64)
    end=np.asarray(end,dtype=np.float64)
    velocity=np.empty(model.nv)
    mj.mj_differentiatePos(model,velocity,1.,start,end)
    pose=start.copy()
    mj.mj_integratePos(model,pose,velocity,fraction)
    return pose


class TrialPlayback:
    def __init__(self, step, pose, now):
        self.samples=deque([(step,pose)])
        self.step=float(step)
        self.updated=now

    def position(self, model, step, pose, now):
        newest=self.samples[-1][0]
        self.step=min(newest,self.step+(now-self.updated)/model.opt.timestep)
        self.updated=now
        if step>newest:self.samples.append((step,pose))
        elif step==newest:self.samples[-1]=(step,pose)
        while len(self.samples)>1 and self.samples[1][0]<=self.step:
            self.samples.popleft()
        first,start=self.samples[0]
        if len(self.samples)==1:return start
        last,end=self.samples[1]
        return pose_between(model,start,end,(self.step-first)/(last-first))


class LiveView(QWidget):
    def __init__(self, view_class, camera, confirm):
        super().__init__()
        self.camera = camera
        self.confirm = confirm
        self.session = self.renderer = self.last = self.pending = None
        self.limit = 2
        self.scene_only = False
        self.focus_id = None
        self.review_items=[]
        self.visible_ids = []
        self.press = None
        self.click_targets = {}
        self.grid_camera = None
        self.workshop_focus = (None, None)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.objective = QLabel()
        self.objective.setWordWrap(True)
        self.objective.setTextFormat(Qt.PlainText)
        self.objective.setObjectName('request')
        self.network_button=QPushButton('Voir le réseau')
        self.rate=QLabel()
        self.machine = QComboBox()
        self.machine.setAccessibleName('Machine affichée')
        self.view_mode = QComboBox()
        self.view_mode.setAccessibleName('Angle de vue')
        self.view_mode.addItems(['Vue spectateur', 'Caméra à la pince'])
        self.toolbar = QWidget()
        top = QHBoxLayout(self.toolbar)
        top.setContentsMargins(0, 0, 0, 0)
        self.back = QPushButton('Retour à la grille')
        self.back.clicked.connect(self.leave_focus)
        self.back.hide()
        self.escape = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self.escape.activated.connect(self.leave_focus)
        self.escape.setEnabled(False)
        top.addWidget(self.back)

        top.addStretch()
        top.addWidget(self.machine)
        top.addWidget(self.view_mode)
        layout.addWidget(self.objective)
        summary=QHBoxLayout()
        summary.addWidget(self.rate,1)
        summary.addWidget(self.network_button)
        layout.addLayout(summary)
        layout.addWidget(self.toolbar)
        self.visual_report = QLabel()
        self.visual_report.setWordWrap(True)
        layout.addWidget(self.visual_report)
        self.grid = QGridLayout()
        layout.addLayout(self.grid, 1)
        self.tiles = []
        self.view_class = view_class
        self.grid_shape = None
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
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def add_tile(self):
        i = len(self.tiles)
        box = QWidget()
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        label = QLabel()
        label.setWordWrap(True)
        view = self.view_class(self.camera)
        self.tile_minimum = view.minimumSize()
        view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        view.setFocusPolicy(Qt.StrongFocus)
        for target in (box,label,view):
            self.click_targets[target] = i
            target.installEventFilter(self)
            target.setCursor(Qt.PointingHandCursor)
        col.addWidget(label)
        col.addWidget(view, 1)
        self.tiles.append((box, label, view))
        box.hide()

    def layout_tiles(self, count):
        columns = 2
        if self.scene_only and count:
            # Choose the arrangement with the largest image in the available area.
            columns = max(range(1, count+1), key=lambda n: min(
                self.width() / (n * (448/300)), self.height() / math.ceil(count/n)))
        shape = count, columns, self.scene_only
        if shape == self.grid_shape:return
        while len(self.tiles) < count:
            self.add_tile()
        for i, (box, _, view) in enumerate(self.tiles):
            if i < count:
                self.grid.addWidget(box, i//columns, i%columns)
                view.setMinimumSize(QSize(1,1) if self.scene_only else self.tile_minimum)
            box.setVisible(i < count)
        self.grid_shape = shape
        self.grid.activate()

    def set_scene_only(self, enabled):
        if enabled:
            self.workshop_focus = self.focus_id, self.grid_camera
            self.focus_id = self.grid_camera = None
        else:
            self.leave_focus()
            self.focus_id, self.grid_camera = self.workshop_focus
            self.workshop_focus = (None, None)
        self.press = None
        self.scene_only = enabled
        self.back.setVisible(self.focus_id is not None)
        self.toolbar.setVisible(not enabled)
        self.escape.setEnabled(self.focus_id is not None)
        self.visual_report.setVisible(not enabled and self.focus_id is not None and bool(self.visual_report.text()))
        self.status.setVisible(not enabled or not self.visible_ids)
        self.last = None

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
        self.workshop_focus = (None, None)
        self.leave_focus()
        self.review_items=[]
        self.visible_ids = []
        self.reading = 'Caméra · '+observation if observation else ''
        self.pending = self.last = None
        self.review.hide()
        self.session = run['session']
        self.model = scene_model(run['scene'],run.get('layout'))
        self.base_name = ('b_' if run['second'] else '') + 'base'
        self.data = mj.MjData(self.model)
        self.object_geoms={int(self.model.body_geomadr[b]) for b in range(self.model.nbody)
                           if self.model.body_jntadr[b]>=0 and self.model.jnt_type[self.model.body_jntadr[b]]==mj.mjtJoint.mjJNT_FREE and self.model.body_geomnum[b]==1}
        self.close_renderer()
        self.renderer = DisplayRenderer(self.model)
        lesson = run['lesson'] or {}
        self.trial_seconds=run.get('trial_seconds',0)
        self.fixed_motion=not ball_grasp.matches(lesson) and not motion_plan.matches(lesson)
        self.playbacks={}
        self.focused_row=None
        self.grid_context=None
        self.background_trials=set()
        self.motion_samples={}
        prefix='b_' if run['second'] else ''
        self.joints=[self.model.jnt_qposadr[self.model.joint(prefix+name).id] for name in JOINTS]
        self.hold_seconds=lesson.get("hold_seconds",0)
        self.ball = ball_grasp.matches(lesson)
        self.height_goal=lesson.get('goal') in (free_grasp.HEIGHT_GOAL,ball_grasp.HEIGHT_GOAL)
        procedure=run.get('adjustments',{}).get('procedure')
        if procedure:
            sequence='Caméra → cible repérée → approche → mise en position → prise' if procedure=='visual_grasp' else 'Recherche caméra avant manipulation'
            self.reading='   ·   '.join(filter(None,(self.reading,sequence)))
        if any(s['op'] in ('world_forecast','world_push') for s in lesson.get('steps',[])):
            self.reading='Point turquoise · position prévue à 120 ms'
        if run.get('model_name'):self.reading='   ·   '.join(filter(None,(run['model_name'],self.reading)))
        if self.hold_seconds:self.reading='   ·   '.join(filter(None,[self.reading,f'Maintien demandé · {self.hold_seconds} s']))
        if motion_plan.compares_reach(lesson):self.reading='   ·   '.join(filter(None,(self.reading,('Minimiser' if motion_plan.reach_sign(lesson)<0 else 'Maximiser')+' · '+motion_plan.reach_label(lesson))))
        if lesson.get('criteria'):self.reading='   ·   '.join(filter(None,(self.reading,'Cibles · '+motion_plan.criteria_text(lesson['criteria']))))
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
        self.layout_tiles(0)
        self.status.setText('En attente des premières positions…')
        self.visual_report.setText(self.reading)
        self.visual_report.hide()

    def timing(self, frame, active):
        step=frame['step']
        dt=self.model.opt.timestep
        def duration(seconds):
            minutes,seconds=divmod(max(0,int(seconds)),60)
            return f'{minutes}:{seconds:02d}'
        if active and self.trial_seconds:
            left=math.ceil(max(0., self.trial_seconds-step*dt)-1e-8)
            return f'{duration(left)} restantes'
        if active and self.fixed_motion and frame['stage'] in (
                'approach','align','close_jaw','lift_cube','hold_cube','hold_pose','follow_pose','grasp'):
            return f"{duration(math.ceil((frame['total']-step)*dt-1e-8))} restantes"
        elapsed=duration(math.floor(step*dt+1e-8))
        return f'{elapsed} écoulées · fin automatique' if active else f'{elapsed} écoulées'

    def movement_notice(self,frame,index,now):
        age=now-frame.get('progressed_at',now)
        if age>=3:
            return f'Aucune progression reçue depuis {int(age)} s'
        # Compare the selected arm's encoders, even when the object or spectator camera moves.
        key=(frame['job'],index)
        angles=np.asarray(frame['positions'][index])[self.joints]
        previous=self.motion_samples.get(key)
        if previous is None or np.max(np.abs(angles-previous[1]))>.01:
            self.motion_samples[key]=(frame['step'],angles)
        elif (frame['step']-previous[0])*self.model.opt.timestep>=2 and frame['stage'] not in (
                'wait_action','hold_pose','hold_cube','hold_object','ball_holding'):
            return 'Bras immobile · simulation active'
        return ''

    def display(self, manager):
        with manager.lock:
            r = manager.run
            if not r or self.session != r['session']:
                return
            busy, count, wins, limit = (r[k] for k in ('active','completed','wins','limit'))
            rate = success_rate(r['lesson'],wins,count)
            parallel = r['parallel']
            active_jobs=set(r['leases'])
            running = sum(len(job['params']) for job in r['leases'].values())
            testing=r['testing']
            stopped_on_success = r['stopped_on_success']
            error = r['error']
            result_summary = '' if rate else spatial_goal.summary(r)
            if r.get('angles'):result_summary+=' · '+motion_plan.sweep_status(r)
            if r.get('practice'):
                result_summary+=f" · Variantes réussies avec un même réglage {r['variant_passes']}/3"
            names = {p: manager.peers.get(p, {}).get('name', p) for p in r['allowed']}
            gpu_stations=dict(r.get('gpu_stations',{}))
            depth_training=any(s['op']=='pick_unknown' for s in (r['lesson'] or {}).get('steps',[]))
            modes={p:manager.peers.get(p,{}).get('backend','') for p in names}
            frames = [f.copy() for f in r['frames'].values()]
            receipts = [f['presented'] for f in frames if 'presented' in f]
        if self.rate.text()!=rate:self.rate.setText(rate)
        self.rate.setVisible(bool(rate))
        now=time.monotonic()
        self.motion_samples={k:v for k,v in self.motion_samples.items() if k[0] in active_jobs}
        for peer, name in names.items():
            if self.machine.findData(peer) < 0:
                self.machine.addItem(name, peer)
        self.machine.setVisible(len(names) > 1)
        selected = None if self.scene_only else self.machine.currentData()
        frames = sorted((f for f in frames if not selected or f['peer']==selected),
                        key=lambda f: (not (busy and f.get('review')), f['first']))
        rows = [(f,i) for f in frames for i in range(len(f['positions']))]
        # Prioritize the pending verdict, then current trials over finished batches.
        rows.sort(key=lambda t: (not (busy and t[0].get('review')), t[0]['job'] not in active_jobs, bool(t[0]['results']),
                                 -t[0]['first'] if t[0]['results'] else t[0]['first']))
        if stopped_on_success:
            rows.sort(key=lambda t:not (t[0]['results'] and t[0]['results'][t[1]]))
        if self.focus_id is not None:
            # Search all current frames: sorting or shrinking the grid must never
            # replace the selected attempt with a different one in the same slot.
            focused = [(f,i) for f,i in rows if (f['job'],i)==self.focus_id]
            if focused:self.focused_row=focused[0]
            if self.focused_row and (self.focused_row[0]['job'],self.focused_row[1])==self.focus_id:
                rows=[self.focused_row]
            else:self.leave_focus()
        # A reduced parallelism setting applies to future jobs. Keep showing
        # every world already running, including batched worlds from one peer.
        context=(self.scene_only,self.focus_id,selected,self.limit)
        candidates={(f['job'],i) for f,i in rows}
        if context!=self.grid_context:
            self.background_trials.clear()
            self.grid_context=context
        self.background_trials.intersection_update(candidates)
        if self.scene_only:
            active_count = sum(f['job'] in active_jobs for f, _ in rows)
            capacity=max(active_count, parallel)
        else:
            capacity=self.limit
        if busy and self.focus_id is None:
            # Prefer a new trial when a tile opens, then an already running
            # background trial. Finished frames come after every active trial.
            available=sorted(rows,key=lambda row: (
                not row[0].get('review'),row[0]['job'] not in active_jobs,
                (row[0]['job'],row[1]) in self.background_trials))
            keep={ (f['job'],i):(f,i) for f,i in available if f['job'] in active_jobs }
            if any(f.get('review') for f,i in available):
                rows=available[:capacity]
            else:
                slots=[keep.get(key) for key in self.visible_ids[:capacity]]
                slots.extend([None]*(capacity-len(slots)))
                retained={key for key,slot in zip(self.visible_ids,slots) if slot is not None}
                queue=iter((f,i) for f,i in available if (f['job'],i) not in retained)
                rows=[row for slot in slots if (row:=slot or next(queue,None)) is not None]
            shown={(f['job'],i) for f,i in rows}
            self.background_trials.update(candidates-shown)
        else:
            rows = rows[:capacity]
        if not busy and not stopped_on_success and self.focus_id is None:
            current={(f['job'],i):(f,i) for f in frames for i in range(len(f['positions']))}
            final=[current[key] for key in self.visible_ids[:capacity] if key in current]
            retained={(f['job'],i) for f,i in final}
            rows=(final+[(f,i) for f,i in rows if (f['job'],i) not in retained])[:capacity]
        self.visible_ids = [(f['job'],i) for f,i in rows]
        self.playbacks={key:v for key,v in self.playbacks.items() if key in self.visible_ids}
        poses=[]
        for frame,i in rows:
            key=(frame['job'],i)
            position=frame['positions'][i]
            if key not in self.playbacks:
                self.playbacks[key]=TrialPlayback(frame['step'],position,now)
            playback=self.playbacks[key]
            poses.append(playback.position(self.model,frame['step'],position,now))
            # Queue at most one future segment before releasing the producer.
            receipt=frame.get('presented')
            if len(playback.samples)>2 and receipt in receipts:receipts.remove(receipt)
        self.review_items=[] if testing or not r.get('action') else [
            (f['first']+i,('live',self.session,f['job'],i,f['first']+i,int(self.playbacks[f['job'],i].step))) for f,i in rows]
        self.pending = next((f for f,_ in rows if busy and f.get('review')), None)
        self.review.setVisible(bool(self.pending))
        if self.pending:
            self.review_label.setText(f"Vérifier la prise de l’essai {self.pending['first']}")
        activity = f'{running} en cours' if busy else 'Série terminée'
        if testing:activity='Test en cours' if busy else 'Test terminé'
        if busy and running and not rows:activity+=' · en attente des premières positions'
        if stopped_on_success:activity='Validé sur 3 variantes' if r.get('validated') is not None else 'Arrêt à la première réussite'
        # In the grid a shared failure belongs to the series summary. Each
        # focused trial retains its full measurements and camera observations.
        failures=[f['details'][i].partition(' · ')[0] for f,i in rows
                  if f.get('results') and not f['results'][i] and f.get('details')]
        shared_reason=failures[0] if (self.focus_id is None and len(failures)>1 and
                                      len(set(failures))==1) else ''
        self.status.setVisible(not self.scene_only or not rows or bool(error))
        stations=[]
        if depth_training:
            for peer,name in sorted(names.items()):
                if selected and peer!=selected:continue
                if peer in gpu_stations:mode='vision 3D confirmée sur '+gpu_stations[peer]
                elif modes[peer].startswith('CUDA'):mode='CUDA à confirmer'
                elif modes[peer].startswith('CPU') or peer=='local':mode='mode CPU'
                else:mode='en attente de la machine'
                stations.append(f"{name} · {mode}")
        gpu=' · '.join(stations)
        self.status.setText(error or ' · '.join(filter(None,[activity,f'{count} / {limit} essais',gpu,result_summary.strip(' ·'),shared_reason]))+self.constraint)
        report = '   ·   '.join(filter(None,[self.reading, next((f.get('adjustment') for f,_ in rows if f.get('adjustment')), '')]))
        self.visual_report.setText(report)
        self.visual_report.setVisible(not self.scene_only and self.focus_id is not None and bool(report))
        self.layout_tiles(len(rows))
        sizes = [tile[2].render_size(QSize(448,300)) for tile in self.tiles[:len(rows)]]
        key = (busy, self.limit, tuple((f['job'], self.playbacks[f['job'],i].step, f['stage'], tuple(f['results']), i) for f,i in rows),
               self.view_mode.currentIndex(), self.camera.azimuth, self.camera.elevation, self.camera.distance, self.size(), self.devicePixelRatioF(), sizes)
        redraw=self.last!=key
        self.last=key
        for index, (_, label, view) in enumerate(self.tiles[:len(rows)]):
            frame, i = rows[index]
            stage = frame['stage']
            active=busy and frame['job'] in active_jobs and not frame['results'] and not frame.get('review')
            detail=frame['details'][i] if frame.get('details') else ''
            timed_out=bool(frame.get('timeouts') and frame['timeouts'][i])
            if frame['results']:
                verdict='Durée maximale atteinte' if timed_out else ('Réussi' if frame['results'][i] else 'À ajuster')
                if self.hold_seconds and frame['results'][i]:verdict=f'Objet tenu {self.hold_seconds} s'
                if self.height_goal and frame['results'][i] and frame.get('measures'):
                    verdict='Hauteur tenue · '+spatial_goal.format_distance(frame['measures'][i])
            elif busy and frame.get('review') and frame['job'] in active_jobs:
                verdict='En attente de ta vérification de la prise'
            elif active and frame['step']==0:
                verdict='Position de départ'
            elif active:
                common={'search':'Recherche de la balle' if self.ball else 'Recherche de la cible',
                        'found':'Centre de la cible confirmé','missing':'Cible non confirmée',
                        'grasp':'Déplacement de l’objet' if self.displacing else 'Tentative de prise'}
                verdict=coaching.STAGES.get(stage) or ball_grasp.LABELS.get(stage) or common.get(stage,'Exécution de la consigne')
            else:
                verdict='Interrompu'
            if redraw or self.comparison:
                self.data.qpos[:] = poses[index]
                mj.mj_forward(self.model,self.data)
            if self.comparison and not timed_out:
                distance = spatial_goal.distances(self.comparison, self.data.body('blue_cube').xpos, self.data.body(self.base_name).xpos, self.start_xy)
                if frame['results']:
                    distance = frame['measures'][i]
                    verdict = 'Distance finale' if distance is not None else 'Cible introuvable'
                if distance is not None:
                    verdict += ' · ' + spatial_goal.format_distance(distance)
            if frame['results'] and (r['lesson'] or {}).get('id','').startswith('avis/'):verdict='Exploration terminée'
            if frame.get('user_estimates') and frame['user_estimates'][i] is not None:
                from entrainement.human_judgment import text
                verdict+=' · '+('Jugement incertain · donne ton avis' if frame['user_uncertain'][i] else text(frame['user_estimates'][i]))
            if frame['results'] and detail:
                if self.focus_id is None:
                    detail=detail.partition(' · ')[0] if not frame['results'][i] else ''
                    if detail==shared_reason:detail=''
                if detail and detail!=verdict:verdict+=' · '+detail
            view.setAccessibleName(f"Essai {frame['first']+i}")
            view.setCursor(Qt.OpenHandCursor if self.focus_id is not None else Qt.PointingHandCursor)
            notice=self.movement_notice(frame,i,now) if active else ''
            caption=f"Essai {frame['first']+i} · {self.timing(frame,active)}\n{verdict}"
            if self.focus_id is not None and frame.get('grip_angle') is not None:caption+=f" · prise {frame['grip_angle']}°"
            if frame.get('variant') is not None:
                caption=caption.replace(' · ',f" · variante {frame['variant']}/3 · ",1)
            if notice:caption+=' · '+notice
            if self.scene_only:
                caption=f"Essai {frame['first']+i}"
                if frame['results']:caption+=' · '+('Réussi' if frame['results'][i] else 'À ajuster')
            if label.text()!=caption:label.setText(caption)
            if not redraw:continue
            self.renderer.update_scene(self.data,camera=self.wrist_camera if self.view_mode.currentIndex()==1 else self.camera)
            if frame.get('scale',1.)!=1.:
                for geom in self.renderer.scene.geoms[:self.renderer.scene.ngeom]:
                    if geom.objtype==mj.mjtObj.mjOBJ_GEOM and geom.objid in self.object_geoms:geom.size[:]*=frame['scale']
            marker=frame.get('forecast')
            if marker is not None:
                scene=self.renderer.scene
                if scene.ngeom<scene.maxgeom:
                    mj.mjv_initGeom(scene.geoms[scene.ngeom],mj.mjtGeom.mjGEOM_SPHERE,
                                    np.array([.006,0.,0.]),np.asarray(marker),np.eye(3).ravel(),
                                    np.array([.08,1.,.82,.9],dtype=np.float32))
                    scene.ngeom+=1
            view.picture(self.renderer.render(sizes[index]))
            if frame['step']==0:view.repaint()
        # A filtered or off-grid trial can continue too. Only acknowledge the
        # frames taken in this snapshot, never a newer frame in the same slot.
        for receipt in receipts:receipt.set()
