"""Non-modal view of the selected brain's actual connection weights."""
import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget, QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView

from entrainement import grasp_network
from entrainement import approach_network
from entrainement import motor_policy
from entrainement import world_model


def model_parameters(kind, snapshot):
    if kind == 'motor_policy':
        w,b,v,c=motor_policy.parameters(snapshot)
        return (w,v),(b,c)
    if kind == 'approach_policy':
        w,b,v,c=approach_network.parameters(snapshot)
        return (w,v),(b,c)
    if kind == 'grasp_policy':
        w,b,v,c = grasp_network.parameters(snapshot)
        return (w,v), (b,c)
    return (world_model.HIDDEN, np.asarray(snapshot['weights']).reshape(3,-1).T), ()


def node_names(kind, groups):
    if kind=='motor_policy':
        return [approach_network.INPUTS,[f'Neurone {i+1}' for i in range(groups[1])],motor_policy.LABELS]
    if kind=='approach_policy':
        return [approach_network.INPUTS,[f'Neurone {i+1}' for i in range(groups[1])],approach_network.NAMES]
    if kind == 'grasp_policy':
        inputs=['Largeur','Hauteur','Position X','Position Y','Sinus du double angle','Cosinus du double angle']
        outputs=[f'Prise · hauteur {h:+d}, serrage {g:+d}' for h,g in grasp_network.ACTIONS]
        return [inputs,[f'Neurone {i+1}' for i in range(groups[1])],
                outputs+['Préférence de hauteur','Préférence de serrage']]
    return [['Constante d’entrée','Largeur','Hauteur','Proportions','Vitesse','Distance à la pince',
             'Proximité du contact','Distance commandée'],
            ['Constante 1']+[f'Signal fixe {i}' for i in range(1,groups[1])],
            ['Inertie','Transport par la pince','Poussée normale']]


class NeuronCanvas(QWidget):
    node_picked = Signal(int,int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName('Réseau complet · sélectionner un neurone')
        self.groups = []
        self.points = []
        self.selected = None
        self.edges = []
        self.change_time = None
        self.show_activity = False
        self.decision = None
        self.animation = QTimer(self)
        self.animation.setInterval(45)
        self.animation.timeout.connect(self.animate)

    def set_weights(self, kind, current, previous):
        weights,biases = model_parameters(kind,current)
        old_weights,old_biases = model_parameters(kind,previous) if previous is not None else (weights,biases)
        is_grasp=kind!='world_model'
        self.labels = ('Perception','Neurones','Sorties') if is_grasp else ('État','Signaux','Termes')
        self.groups = [weights[0].shape[0],weights[1].shape[0],weights[1].shape[1]]
        self.names = node_names(kind,self.groups)
        self.edges = []
        self.params = {}
        self.glow = [np.zeros(n) for n in self.groups]
        for layer,(matrix,old) in enumerate(zip(weights,old_weights)):
            delta=matrix-old
            scale=max(float(np.max(np.abs(matrix))),1e-12)
            change=max(float(np.max(np.abs(delta))),1e-12)
            for src,dst in np.ndindex(matrix.shape):
                # The world model prepends a constant to the ten tanh features.
                # That constant has no upstream connection.
                target=dst+1 if not is_grasp and layer==0 else dst
                source_node=(layer,src)
                target_node=(layer+1,target)
                value=float(matrix[src,dst])
                self.params[source_node,target_node]=(value,float(old[src,dst]) if previous is not None else None)
                diff=float(delta[src,dst])/change
                self.edges.append((layer,src,target,abs(value)/scale,diff))
                self.glow[layer][src]=max(self.glow[layer][src],abs(diff))
                self.glow[layer+1][target]=max(self.glow[layer+1][target],abs(diff))
        for layer,(bias,old) in enumerate(zip(biases,old_biases),start=1):
            for dst,value in enumerate(bias):
                self.params[None,(layer,dst)]=(float(value),float(old[dst]) if previous is not None else None)
        self.edges.sort(key=lambda e: (abs(e[4]),e[3]))
        changed=any(old is not None and value!=old for value,old in self.params.values())
        self.change_time=time.monotonic() if changed else None
        if changed:self.animation.start()
        else:self.animation.stop()
        self.update()

    def animate(self):
        if not self.isVisible() or time.monotonic()-self.change_time >= 1.65:self.animation.stop()
        self.update()

    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton:
            for layer,points in enumerate(self.points):
                for i,point in enumerate(points):
                    if (point-event.position()).manhattanLength()<13:
                        self.node_picked.emit(layer,i)
                        return
        super().mousePressEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1,1,-1,-1)
        bg = QLinearGradient(rect.topLeft(), rect.bottomRight())
        bg.setColorAt(0, QColor('#0a1828'))
        bg.setColorAt(.5, QColor('#111c32'))
        bg.setColorAt(1, QColor('#151728'))
        p.setBrush(bg);p.setPen(QPen(QColor('#344659'),1))
        p.drawRoundedRect(rect,15,15)
        if not self.groups:return
        w, h = rect.width(), rect.height()
        height = h-52
        groups = []
        for layer,count in enumerate(self.groups):
            points=[]
            for n in range(count):
                t=(n+.5)/count
                if layer==1:
                    angle=n*math.pi*(3-math.sqrt(5))+.42
                    radius=math.sqrt((n+.6)/count)
                    x=.50+.178*radius*math.cos(angle)
                    y=.50+.445*radius*math.sin(angle)
                else:
                    x=.118+.034*math.cos(t*2*math.pi)
                    if layer==2:x=1-x
                    y=.07+.86*t
                points.append(QPointF(w*x,12+height*y))
            groups.append(points)
        self.points=groups
        elapsed=time.monotonic()-self.change_time if self.change_time is not None else 2.
        for layer,src,dst,strength,delta in self.edges:
            if self.selected is not None and self.selected not in ((layer,src),(layer+1,dst)):continue
            a,b=groups[layer][src],groups[layer+1][dst]
            span=b.x()-a.x()
            curve=QPainterPath(a)
            bend=math.sin(src*2.7+dst)*min(15.,height*.035)
            curve.cubicTo(QPointF(a.x()+span*.47,a.y()+bend),QPointF(b.x()-span*.44,b.y()-bend),b)
            if self.show_activity:
                delta=0.
                color=QColor('#85a7c7')
                color.setAlphaF((.23 if self.selected is not None else .018)+.09*strength)
            elif delta!=0.:
                color=QColor('#69f5d6' if delta>0 else '#ffab85')
                color.setAlphaF(min(1.,.12+.55*abs(delta)+max(0.,1.-elapsed/1.65)*.3*abs(delta)))
            else:
                color=QColor('#7caac5' if layer==0 else '#af9eeb')
                color.setAlphaF((.22 if self.selected is not None else .032)+.23*strength)
            p.setBrush(Qt.NoBrush);p.setPen(QPen(color,.6+1.15*max(strength,abs(delta))))
            p.drawPath(curve)
        for layer,points in enumerate(groups):
            for i,point in enumerate(points):
                accent=QColor(('#65dacc','#a1bafc','#c6a9f6')[layer])
                level=self.glow[layer][i]
                if self.show_activity:
                    value=self.decision['layers'][layer][i] if self.decision else 0.
                    level=min(1.,abs(value)/(2. if layer==0 else 1.))
                    tint=QColor('#60f6d2' if value>=0 else '#ffab85')
                    base=QColor('#35485b')
                    accent=QColor.fromRgbF(*(base.getRgbF()[j]*(1-level)+tint.getRgbF()[j]*level for j in range(3)))
                radius=(4.8 if layer==1 else 6.1)+level*1.6
                halo=QRadialGradient(point,radius*3.4)
                center=QColor(accent);center.setAlpha(96+int(50*level))
                halo.setColorAt(0,center);center.setAlpha(0);halo.setColorAt(1,center)
                p.setPen(Qt.NoPen);p.setBrush(halo);p.drawEllipse(point,radius*3.4,radius*3.4)
                if self.show_activity and self.decision and layer==2 and i==self.decision['action']:
                    p.setPen(QPen(QColor('#ffe09e'),2));p.setBrush(Qt.NoBrush)
                    p.drawEllipse(point,radius*2.35,radius*2.35)
                if self.selected==(layer,i):
                    p.setPen(QPen(QColor('#ffffff'),1.4));p.setBrush(Qt.NoBrush)
                    p.drawEllipse(point,radius*1.95,radius*1.95)
                # Curved dendrites share a soma but vary in length and orientation.
                def radial(angle, distance):
                    return point+QPointF(math.cos(angle)*radius*distance,math.sin(angle)*radius*distance)
                angle0=math.sin(i*3.1+layer)*.8
                soma=QPainterPath()
                soma.moveTo(radial(angle0,.90))
                for k in range(4):
                    angle=angle0+k*math.pi/2
                    reach=1.35+.48*math.sin(1.7*i+2.6*k)
                    end=radial(angle+.16,reach)
                    twig=QPainterPath(point)
                    twig.quadTo(radial(angle-.26,.92),end)
                    twig.quadTo(radial(angle+.28,reach+.38),radial(angle+.47,reach+.88))
                    twig.moveTo(end)
                    twig.quadTo(radial(angle+.09,reach+.30),radial(angle-.09,reach+.58))
                    filament=QColor(accent);filament.setAlpha(155)
                    p.setPen(QPen(filament,1.05,Qt.SolidLine,Qt.RoundCap))
                    p.setBrush(Qt.NoBrush);p.drawPath(twig)
                    soma.quadTo(radial(angle+math.pi/4,.34),radial(angle+math.pi/2,.90))
                soma.closeSubpath()
                p.setPen(Qt.NoPen);p.setBrush(accent);p.drawPath(soma)
                p.setBrush(accent.lighter(145) if self.show_activity else QColor('#ebfaff'));p.drawEllipse(point,1.8,1.8)
        p.setPen(QColor('#d3e2ef'))
        for x,label,n in zip((.15,.5,.85),self.labels,self.groups):
            p.drawText(QRectF(w*x-w*.15,h-35,w*.30,28),Qt.AlignCenter,f'{label} · {n}')


class NetworkView(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Réseau de neurones')
        self.resize(790,500)
        self.owner=parent
        self.session=None
        self.revision=None
        layout=QVBoxLayout(self)
        layout.setContentsMargins(18,16,18,14)
        top=QHBoxLayout()
        self.brain=QLabel()
        self.brain.setTextFormat(Qt.PlainText)
        self.brain.setObjectName('request')
        self.kind=QComboBox()
        self.kind.setAccessibleName('Réseau affiché')
        self.kind.addItem('Réseau de prise','grasp_policy')
        self.kind.addItem('Modèle du monde','world_model')
        self.kind.addItem('Réseau d’approche','approach_policy')
        self.kind.addItem('Réseau du geste','motor_policy')
        self.display=QComboBox()
        self.display.setAccessibleName('Valeurs affichées')
        self.display.addItems(['Activations','Poids'])
        top.addWidget(self.brain,1);top.addWidget(self.kind);top.addWidget(self.display)
        layout.addLayout(top)
        self.canvas=NeuronCanvas()
        layout.addWidget(self.canvas,1)
        self.node=QComboBox()
        self.node.setAccessibleName('Neurone à inspecter')
        layout.addWidget(self.node)
        self.table=QTableWidget(0,3)
        self.table.setAccessibleName('Valeurs des paramètres du neurone')
        self.table.setHorizontalHeaderLabels(['Connexion','Valeur actuelle','Valeur précédente'])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(125)
        self.table.setMaximumHeight(190)
        self.table.hide()
        layout.addWidget(self.table)
        self.node.currentIndexChanged.connect(self.inspect_node)
        self.canvas.node_picked.connect(self.select_node)
        self.node_kind=None
        self.status=QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.weight_legend=('<span style="color:#69f5d6">●</span> Poids en hausse&nbsp;&nbsp;&nbsp; <span style="color:#ffab85">●</span> Poids en baisse')
        self.legend=QLabel()
        layout.addWidget(self.legend)
        self.value=QLabel()
        layout.insertWidget(layout.indexOf(self.node)+1,self.value)
        self.value.hide()
        self.display.currentIndexChanged.connect(self.refresh_model)
        self.live_timer=QTimer(self)
        self.live_timer.setInterval(100)
        self.live_timer.timeout.connect(self.refresh_model)
        self.kind.currentIndexChanged.connect(self.refresh_model)

    def showEvent(self,event):
        super().showEvent(event)
        self.refresh_model()
        self.live_timer.start()

    def hideEvent(self,event):
        self.live_timer.stop()
        super().hideEvent(event)

    def select_node(self,layer,index):
        self.node.setCurrentIndex(1+sum(self.canvas.groups[:layer])+index)

    def inspect_node(self):
        index=self.node.currentIndex()-1
        self.canvas.selected=None
        if index>=0:
            for layer,count in enumerate(self.canvas.groups):
                if index<count:
                    self.canvas.selected=(layer,index)
                    break
                index-=count
        selected=self.canvas.selected
        activity=self.canvas.show_activity
        self.table.setVisible(selected is not None and not activity)
        self.value.setVisible(selected is not None and activity)
        self.canvas.update()
        if selected is None:return
        if activity:
            decision=self.canvas.decision
            if decision:
                layer,index=selected
                value=float(decision['layers'][layer][index])
                self.value.setText(f'Valeur mesurée  {value:+.8g}')
            else:
                self.value.setText('En attente d’une mesure')
            return
        rows=[]
        for (src,dst),(value,old) in self.canvas.params.items():
            if selected not in (src,dst):continue
            name=self.canvas.names[dst[0]][dst[1]]
            if src is None:label='Biais · '+name
            elif dst==selected:label='Depuis '+self.canvas.names[src[0]][src[1]]
            else:label='Vers '+name
            rows.append((label,repr(value),'—' if old is None else repr(old)))
        self.table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,text in enumerate(row):self.table.setItem(i,j,QTableWidgetItem(text))

    def refresh_model(self):
        owner=self.owner
        with owner.manager.lock:
            run=owner.manager.run or {}
            lesson=run.get('job_lesson') or {}
            active_kind=next((k for k in ('motor_policy','grasp_policy','approach_policy','world_model') if k in lesson),None)
            session=(owner.brain_id,run.get('session'))
            if session!=self.session:
                self.session=session
                self.kind.blockSignals(True)
                self.kind.setCurrentIndex(self.kind.findData(active_kind or 'grasp_policy'))
                self.kind.blockSignals(False)
            kind=self.kind.currentData()
            activity=kind!='world_model' and self.display.currentIndex()==0
            trace=run.get({'motor_policy':'motor_activity','approach_policy':'approach_activity','grasp_policy':'grasp_activity'}[kind]) if activity else None
            live=bool(trace and run.get('active') and trace['job'] in run['leases'])
            snapshot=trace['policy'] if trace else lesson.get(kind)
            previous=run.get('previous_motor') if kind=='motor_policy' else run.get('previous_approach') if kind=='approach_policy' else run.get('previous_network') if kind==active_kind else None
            training=bool(run.get('active') and not run.get('testing') and kind in lesson)
            testing=bool(run.get('testing') and kind in lesson)
        count_key='count' if kind!='world_model' else 'samples'
        revision=(session,kind,activity,snapshot[count_key] if snapshot else None)
        decision=trace['decision'] if trace else None
        signal_changed=self.canvas.decision is not decision
        self.canvas.decision=decision
        self.canvas.show_activity=activity
        self.display.setVisible(kind!='world_model')
        if revision!=self.revision:
            self.revision=revision
            if snapshot is None:
                snapshot={'motor_policy':owner.brains.motor_policy,'grasp_policy':owner.brains.grasp_policy,'approach_policy':owner.brains.approach_policy,'world_model':owner.brains.world_policy}[kind](owner.brain_id)
            self.count=snapshot[count_key]
            self.canvas.set_weights(kind,snapshot,None if activity else previous)
            if self.node_kind!=(owner.brain_id,kind):
                self.node_kind=(owner.brain_id,kind)
                self.node.blockSignals(True)
                self.node.clear()
                self.node.addItem('Tous les neurones')
                for group in self.canvas.names:self.node.addItems(group)
                self.node.blockSignals(False)
            self.inspect_node()
        elif signal_changed:self.inspect_node()
        self.brain.setText(owner.brain_button.accessibleName())
        mode='Apprentissage' if training else 'Test · poids figés' if testing else 'Au repos'
        noun=('essai appris' if self.count==1 else 'essais appris') if kind!='world_model' else ('observation' if self.count==1 else 'observations')
        if run.get('active') and not active_kind:
            mode='Réseau consulté au repos pendant cette consigne'
        if activity:
            if trace:
                if decision is not None:
                    action=('Exploration du geste' if decision.get('exploring') else 'Geste appris') if kind=='motor_policy' else self.canvas.names[2][decision['action']]
                    state='Objet repéré' if live else 'Dernière décision'
                    message=f'{state}  ·  {action}'
                else:
                    message='Recherche de l’objet' if live else 'Aucune décision'
                self.status.setText(f'Essai {trace["trial"]}  ·  {message}')
            else:
                self.status.setText('En attente d’une décision')
            legend='<span style="color:#60f6d2">●</span> Positif　<span style="color:#ffab85">●</span> Négatif'
            if kind!='motor_policy':legend+='　<span style="color:#ffe09e">◯</span> Choix du réseau'
            self.legend.setText(legend)
            return
        self.legend.setText(self.weight_legend)
        self.status.setText(f'{mode}  ·  {self.count} {noun}  ·  {len(self.canvas.edges)} connexions')
