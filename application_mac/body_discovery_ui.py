"""Live, local MuJoCo exploration with independent physics and display data."""
from contextlib import nullcontext
import math
import threading
import time

import mujoco as mj
from PySide6.QtCore import QTimer, QSize, Qt
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QHeaderView, QHBoxLayout,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from entrainement import body_model
from entrainement import body_validation
from entrainement import vision_calibration
from entrainement.wrist_vision import HEIGHT, WIDTH
from application_mac.display_renderer import DisplayRenderer
from entrainement.physics import ASSETS, Rig, reset


class BodyDiscovery(QDialog):
    def __init__(self,parent,view_class,library,brain_id,limit,*,vision=False,predictive=False,room=False):
        super().__init__(parent)
        self.room=room
        self.vision=vision
        self.predictive=predictive
        self.uses_camera=vision or predictive
        if predictive:
            from entrainement import visual_dynamics
            self.engine=visual_dynamics
            load,self.save=library.load_predictive,library.save_predictive
            title='Apprendre à prévoir'
        elif vision:
            self.engine=vision_calibration
            load,self.save=library.load_vision,library.save_vision
            title='Calibrer la caméra'
        else:
            self.engine=body_model
            load,self.save=library.load_body,library.save_body
            title='Découvrir mon corps'
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModal)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.limit=limit
        self.revision,memory=load(brain_id)
        self.memory=memory if memory is not None else self.engine.blank()
        self.previous=self.memory['trials']
        self.usable=self.engine.ready(self.memory)
        self.coverage=None if self.uses_camera else body_model.coverage(self.memory)
        self.validation=None
        self.shown_coverage=None
        self.completed=0
        self.error=''
        self.last_error_mm=None
        self.vision_reading=None
        self.forecast=None
        self.cancel=threading.Event()
        self.lock=threading.Lock()
        self.frame=None
        self.brain_name=library.profiles()[brain_id]
        # All supported SO-101 arms share these joint coordinates. A separate
        # empty workspace keeps the user's room and its object placements intact.
        self.scene='objects' if predictive and (ASSETS/'objects.xml').is_file() else 'solo'
        if room:
            from entrainement.trajectory_model import RoomForecast
            self.model=parent.m
            self.scene=parent.key
            self.rig=Rig(self.model,parent.rig.prefix=='b_')
            state={k:getattr(parent.d,k).copy() for k in ('qpos','qvel','ctrl')}
            self.engine=RoomForecast(self.model,self.rig,state)
            self.usable=self.engine.ready(self.memory)
            self.setWindowTitle('Prévoir les mouvements · '+parent.scenes.currentText())
        else:
            spec=mj.MjSpec.from_file(str(ASSETS/(self.scene+'.xml')))
            if not self.uses_camera:spec.delete(spec.body('blue_cube'))
            if predictive:
                for name,shape,size,color in [('practice_red',mj.mjtGeom.mjGEOM_BOX,[.017,.017,.017],[.9,.04,.05,1]),
                                               ('practice_cylinder',mj.mjtGeom.mjGEOM_CYLINDER,[.016,.022,0],[.09,.68,.26,1])]:
                    body=spec.worldbody.add_body(name=name,pos=[.21,.9+size[0]*10,size[1]])
                    body.add_freejoint()
                    body.add_geom(type=shape,size=size,rgba=color,mass=.02)
            self.model=spec.compile()
            self.rig=Rig(self.model)
        self.display=mj.MjData(self.model)
        reset(self.model,self.display,self.scene)
        self.renderer=DisplayRenderer(self.model)
        self.camera=mj.MjvCamera()
        mj.mjv_defaultCamera(self.camera)
        self.camera.azimuth=115
        self.camera.elevation=-18
        self.camera.distance=.73
        self.camera.lookat[:]=[.12,0,.15]
        self.exterior=view_class(self.camera)
        self.wrist=view_class()
        root=QVBoxLayout(self)
        heading=QLabel(self.brain_name+' · SO-101')
        heading.setTextFormat(Qt.PlainText)
        heading.setObjectName('heading')
        root.addWidget(heading)
        views=QHBoxLayout()
        for title,view,weight in [('Vue spectateur',self.exterior,2),('Caméra à la pince',self.wrist,1)]:
            panel=QVBoxLayout()
            label=QLabel(title)
            if view is self.wrist:
                self.wrist_label=label
                label.setWordWrap(self.predictive)
            panel.addWidget(label)
            panel.addWidget(view,1)
            views.addLayout(panel,weight)
        root.addLayout(views,1)
        if not self.uses_camera:self.add_joint_table(root)
        self.verdict=QLabel()
        self.verdict.setWordWrap(True)
        self.verdict.setTextFormat(Qt.PlainText)
        root.addWidget(self.verdict)
        bottom=QHBoxLayout()
        self.status=QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        bottom.addWidget(self.status,1)
        self.control=QPushButton('Arrêter')
        self.control.clicked.connect(self.stop_or_close)
        bottom.addWidget(self.control)
        root.addLayout(bottom)
        self.resize(min(920,parent.width()),min(680,parent.height()))
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.thread=threading.Thread(target=self.explore,args=(brain_id,),daemon=True)

    def add_joint_table(self,root):
        self.joints=QTableWidget(6,4)
        self.joints.setAccessibleName('Amplitude des six moteurs')
        self.joints.setHorizontalHeaderLabels(['Moteur','Limites simulées','Angles observés','Tranches ≤ 1°'])
        self.joints.verticalHeader().hide()
        self.joints.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.joints.setSelectionMode(QAbstractItemView.NoSelection)
        self.joints.setFocusPolicy(Qt.NoFocus)
        self.joints.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.joints.horizontalHeader().setStretchLastSection(True)
        self.joints.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        limits=body_model.joint_limits(self.model,self.rig)
        joints=('Rotation de base','Épaule','Coude','Flexion du poignet','Rotation du poignet','Pince')
        for i,joint in enumerate(joints):
            for col,value in enumerate((joint,self.degrees(limits[i]),'—','—')):
                self.joints.setItem(i,col,QTableWidgetItem(value))
        ideal=self.joints.horizontalHeader().sizeHint().height()+self.joints.verticalHeader().length()+4
        self.joints.setMaximumHeight(ideal)
        self.joints.setMinimumHeight(78)
        root.addWidget(self.joints)

    @staticmethod
    def degrees(pair):
        return ' à '.join(f'{math.degrees(v):.1f}°'.replace('.',',') for v in pair)

    def show_diagnostics(self,coverage,test):
        if coverage is not None and coverage is not self.shown_coverage:
            for i,(angles,bins,fraction) in enumerate(zip(coverage['observed'],coverage['bins'],coverage['joint_fractions'])):
                observed=self.degrees(angles)
                for limit,probe in zip(coverage['limits'][i],coverage['probes'][i]):
                    if probe and probe['contact'] and abs(math.degrees(probe['actual']-limit))>2:
                        observed+=f"\nContact à {math.degrees(probe['actual']):+.1f}°".replace('.',',')
                self.joints.item(i,2).setText(observed)
                self.joints.item(i,3).setText(f'{sum(bins)}/{len(bins)} · {fraction*100:.0f} %')
            self.joints.setMaximumHeight(self.joints.horizontalHeader().sizeHint().height()+self.joints.verticalHeader().length()+4)
            self.shown_coverage=coverage
        if test is None:
            self.verdict.setText('Approche du cube · en attente du test de précision')
            return
        label='Prêt pour l’approche du cube' if test['ready'] else 'Approche du cube à travailler'
        label+=f" · {test['passed']}/{test['total']} cibles à {test['tolerance_mm']:g} mm"
        if test['missing']:
            label+=f" · {test['missing']} hors couverture"
        if test['contacts']:
            label+=f" · {test['contacts']} avec contact"
        if test['max_error_mm'] is not None:
            label+=f" · Écart maximal {test['max_error_mm']:.1f} mm".replace('.',',')
        self.verdict.setText(label)

    def show_visual_diagnostics(self,test,reading):
        if test is None:
            self.verdict.setText('Positions de contrôle · en attente')
        else:
            if self.usable:
                title='Localisation validée' if test['ready'] else 'Contrôle de localisation'
                lines=[f"{title} · {test['passed']}/{test['total']} positions à {test['tolerance_mm']:g} mm"]
            else:
                lines=[f"Contrôle initial · {test['total']} positions de référence"]
            if test['missing']:lines[0]+=f" · {test['missing']} non localisées"
            for name,prefix in [('Avant calibration','baseline_'),('Avec calibration','')]:
                position=test.get(prefix+'max_position_mm')
                distance=test.get(prefix+'max_range_mm')
                if position is not None and (prefix or self.usable):
                    line=f"{name} · écart maximal de position {position:.1f} mm"
                    if distance is not None:line+=f" · en distance {distance:.1f} mm"
                    lines.append(line.replace('.',','))
            self.verdict.setText('\n'.join(lines))
        if not reading:return ''
        if not reading['seen']:return 'Cube non localisé'
        if reading['xy_mm'] is None:return 'Cube repéré'
        errors=(f"Écart sur la table {reading['xy_mm']:.1f} mm · "
                f"en hauteur {reading['z_mm']:.1f} mm")
        estimated=reading.get('estimated_range_mm')
        actual=reading.get('true_range_mm')
        if estimated is not None and actual is not None:
            errors=f"Caméra → cube · estimation {estimated/10:.1f} cm · réel {actual/10:.1f} cm\n"+errors
        return errors.replace('.',',')

    def show_predictive_diagnostics(self,test,reading):
        if self.room:
            if test and test['samples']:
                self.verdict.setText(f"Trajectoires de contrôle · écart moyen {test['motion_error']:.1f} px · dernière position {test['motion_baseline']:.1f} px".replace('.',','))
            else:self.verdict.setText('En attente de trajectoires visibles dans la caméra à la pince')
            return f"{reading['samples']} déplacements observés" if reading else ''
        if test is None:
            self.verdict.setText('Mouvements de contrôle en attente')
        elif not test.get('samples'):
            self.verdict.setText('Aucun déplacement visible dans les vues de contrôle')
        else:
            count=test['samples']
            lines=[f"Erreur moyenne du centre · {count}/{test['total']} mouvements observés"]
            errors=[]
            for name,key in [('Image supposée immobile','baseline_px'),('Modèle appris','prediction_px')]:
                if test.get(key) is not None:errors.append(f"{name} {test[key]:.1f} px".replace('.',','))
            if errors:lines.append(' · '.join(errors))
            if test.get('decisions'):
                lines.append(f"Cadrage amélioré par le mouvement choisi · {test['improved']}/{test['decisions']}")
            if test.get('motion_error') is not None:
                lines.append(f"Mouvement de l’objet · écart {test['motion_error']:.1f} px · dernière position {test['motion_baseline']:.1f} px".replace('.',','))
            returns=test.get('reappearances',0)
            if returns:
                count=test['gap_predictions']
                detail=f"Hors de vue · {count}/{returns} retours avec estimation"
                if count:
                    detail+=(f" · écart moyen {test['gap_error_px']:.1f} px"
                             f" · dernière position {test['gap_baseline_px']:.1f} px").replace('.',',')
                lines.append(detail)
            self.verdict.setText('\n'.join(lines))
        if not reading:return ''
        predicted=reading.get('predicted_center_px')
        observed=reading.get('observed_center_px')
        if predicted is None or observed is None:return ''
        def point(pair):return f'({pair[0]:.0f}, {pair[1]:.0f})'
        return f"Dernier centre prévu {point(predicted)} px · observé {point(observed)} px"

    def start(self):
        self.open()
        self.thread.start()
        self.timer.start(40)
        self.refresh()

    def explore(self,brain_id):
        data=mj.MjData(self.model)
        reset(self.model,data,self.scene)
        try:
            sensor=(mj.Renderer(self.model,height=HEIGHT,width=WIDTH) if self.uses_camera else nullcontext())
            with sensor as renderer:
                self.collect(brain_id,data,renderer)
        except InterruptedError:
            if not self.cancel.is_set():self.error='Simulation interrompue.'
        except Exception as error:
            self.error=str(error) or 'Échec du préentraînement.'

    def collect(self,brain_id,data,renderer):
        def evaluate(memory):
            if self.predictive:return self.engine.evaluate(memory,self.model,renderer=renderer,cancelled=self.cancel.is_set)
            if self.vision:return self.engine.evaluate(memory,self.model,renderer=renderer)
            return body_validation.evaluate(memory,self.model)

        if self.vision or self.usable:
            validation=evaluate(self.memory)
            with self.lock:self.validation=validation
        for index in range(self.limit):
            if self.cancel.is_set():break
            start=time.monotonic()

            def notify(step,total,positions,stage=''):
                if self.cancel.wait(max(0,start+step*self.model.opt.timestep-time.monotonic())):
                    return False
                with self.lock:
                    self.frame=positions[0].copy()
                    if self.predictive:self.forecast=stage if isinstance(stage,dict) else None
                return True

            camera_args={'renderer':renderer} if self.uses_camera else {}
            updated,result=self.engine.explore(self.model,self.rig,data,self.memory,notify=notify,**camera_args)
            if self.cancel.is_set():break
            self.revision=self.save(brain_id,self.revision,updated)
            usable=self.engine.ready(updated)
            coverage=None if self.uses_camera else body_model.coverage(updated)
            check_now=usable and (not self.uses_camera or not self.usable or (index+1)%4==0 or index+1==self.limit)
            if self.predictive and index+1==self.limit:check_now=True
            with self.lock:
                self.memory=updated
                self.usable=usable
                self.coverage=coverage
                self.frame=data.qpos.copy()
                if self.uses_camera:self.vision_reading=result['measurements']
                else:self.last_error_mm=result['measurements']['prediction_error_mm']
                self.completed+=1
            if check_now and not self.cancel.is_set():
                validation=evaluate(updated)
                with self.lock:self.validation=validation

    def refresh(self):
        with self.lock:
            frame=self.frame
            completed=self.completed
            error_mm=self.last_error_mm
            usable=self.usable
            coverage=self.coverage
            validation=self.validation
            reading=self.vision_reading
            samples=(self.memory.get('trajectory',{}).get('samples',0) if self.room else self.memory.get('samples',0)) if self.predictive else 0
            reappearances=self.memory.get('gap',{}).get('samples',0) if self.predictive else 0
            forecast=self.forecast
        visual_text=None
        if self.predictive:visual_text=self.show_predictive_diagnostics(validation,reading)
        elif self.vision:visual_text=self.show_visual_diagnostics(validation,reading)
        else:self.show_diagnostics(coverage,validation)
        active=self.thread.is_alive()
        if frame is not None:
            self.display.qpos[:]=frame
            mj.mj_forward(self.model,self.display)
        for view,camera in ((self.exterior,self.camera),(self.wrist,self.rig.camera)):
            if view.isVisible():
                self.renderer.update_scene(self.display,camera=camera)
                wrist_prediction=self.predictive and view is self.wrist
                aspect=QSize(WIDTH,HEIGHT) if wrist_prediction else QSize(640,400)
                rgb=self.renderer.render(view.render_size(aspect))
                if wrist_prediction:
                    label='Caméra à la pince'
                    if forecast:
                        target={'bleu':'cube bleu','balle':'balle','rouge':'cube rouge','cylindre':'cylindre'}[forecast['kind']]
                        point=forecast.get('predicted_center_px')
                        marked=point is not None and self.mark_forecast(rgb,point)
                        if forecast.get('hidden'):
                            label+=f' · {target} hors de vue'
                            if point is not None:
                                location='centre estimé' if marked else 'estimation hors image'
                                label+=f' · {location} ({point[0]:.0f}, {point[1]:.0f}) px'
                                radius=forecast.get('uncertainty_px')
                                if radius is not None:label+=f' · rayon estimé {radius:.0f} px'
                        elif marked:
                            label+=f' · centre prévu ({target})'
                    self.wrist_label.setText(label)
                view.picture(rgb)
        if self.error:
            status=('Calibration interrompue' if self.vision else 'Préentraînement interrompu')+' · '+self.error
        elif not active:
            status='Terminé' if completed==self.limit else 'Arrêté'
        elif self.cancel.is_set():
            status='Arrêt en cours…'
        else:
            status=f'Essai {min(completed+1,self.limit)} / {self.limit}'
        total=self.previous+completed
        if self.predictive:
            status+=f' · {total} essai'+('s' if total!=1 else '')+f' · {samples} observation'+('s' if samples!=1 else '')
            status+=f' · {reappearances} réapparition'+('s' if reappearances!=1 else '')
            if visual_text:status+='\n'+visual_text
        elif self.vision:
            status+=f' · {total} essai'+('s de calibration' if total!=1 else ' de calibration')
            if visual_text:status+='\n'+visual_text
        else:
            status+=f' · {total} mouvement'+('s mémorisés' if total!=1 else ' mémorisé')
            status+=' · '+('Modèle utilisable' if usable else 'Exploration initiale')
        if error_mm is not None:
            status+=f' · Erreur de prédiction {error_mm:.1f} mm'.replace('.',',')
        self.status.setText(status)
        if not active:
            self.control.setText('Fermer')
            self.control.setEnabled(True)

    @staticmethod
    def mark_forecast(rgb,point):
        # Draw on the spectator's copy of the wrist frame; the learning renderer
        # gets unmodified sensor pixels at its original 192 × 144 resolution.
        height,width=rgb.shape[:2]
        x=round((point[0]+.5)*width/WIDTH-.5)
        y=round((point[1]+.5)*height/HEIGHT-.5)
        if not (0<=x<width and 0<=y<height):return False
        radius=max(4,round(height/26))
        for thickness,length,color in [(2,radius+1,(21,23,24)),(1,radius,(255,229,118))]:
            rgb[max(0,y-thickness):y+thickness+1,max(0,x-length):x+length+1]=color
            rgb[max(0,y-length):y+length+1,max(0,x-thickness):x+thickness+1]=color
        return True

    def stop_or_close(self):
        if self.thread.is_alive():
            self.cancel.set()
            self.control.setEnabled(False)
        else:
            self.accept()

    def shutdown(self):
        self.timer.stop()
        self.cancel.set()
        if self.thread.is_alive():self.thread.join()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer=None

    def done(self,result):
        self.shutdown()
        super().done(result)
