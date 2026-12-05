from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog,QHBoxLayout,QVBoxLayout,QListWidget,QListWidgetItem,
                               QPushButton,QComboBox,QLabel)
import json
from application_mac.progress_plot import ProgressPlot
from entrainement import motion_plan
from entrainement import spatial_goal
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement.physics import SCENES
from application_mac.trial_history import result_text


class TrialBrowser(QDialog):
    def __init__(self,parent,history,key,title,play):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(780,680)
        self.history,self.key,self.play=history,key,play
        self.page=0
        self.size_per_page=50
        layout=QVBoxLayout(self)
        rows=history.series(key)
        _,action=history.action(key)
        spatial=spatial_goal.matches(action)
        height=bool(action and action.get('goal') in (free_grasp.HEIGHT_GOAL,ball_grasp.HEIGHT_GOAL))
        sign=motion_plan.reach_sign(action) if motion_plan.compares_reach(action) else 1
        self.plot=ProgressPlot(rows,spatial or height,action['objective']['direction'] if spatial else 'max',height=height,score_sign=sign)
        if motion_plan.compares_reach(action):self.plot.axis_title=motion_plan.reach_label(action)+' (cm)  '+('↓' if sign<0 else '↑')
        self.plot.replay.connect(self.replay_number)
        layout.addWidget(self.plot,2)
        if len(rows)>100:
            ranges=QComboBox()
            ranges.setAccessibleName('Plage du graphique')
            ranges.addItem('Tous les essais',(0,len(rows)))
            for start in range(0,len(rows),100):
                end=min(start+100,len(rows))
                ranges.addItem(f"Essais {rows[start]['num']} à {rows[end-1]['num']}",(start,end))
            ranges.currentIndexChanged.connect(lambda _:self.plot.set_range(*ranges.currentData()))
            layout.addWidget(ranges)
        self.order=QComboBox()
        self.order.addItems(['Essais récents','Meilleurs résultats'])
        layout.addWidget(self.order)
        self.rows=QListWidget()
        layout.addWidget(self.rows,1)
        self.indications=QLabel()
        self.indications.setWordWrap(True)
        self.indications.setTextFormat(Qt.PlainText)
        layout.addWidget(self.indications)
        self.rows.currentItemChanged.connect(self.show_notes)
        bottom=QHBoxLayout()
        self.previous=QPushButton('Précédent')
        self.next=QPushButton('Suivant')
        self.position=QLabel()
        self.watch=QPushButton('Visionner')
        for widget in (self.previous,self.position,self.next,self.watch):bottom.addWidget(widget)
        layout.addLayout(bottom)
        self.previous.clicked.connect(lambda:self.load(self.page-1))
        self.next.clicked.connect(lambda:self.load(self.page+1))
        self.order.currentIndexChanged.connect(lambda _:self.load(0))
        self.rows.itemDoubleClicked.connect(lambda _:self.choose())
        self.watch.clicked.connect(self.choose)
        self.load(0)

    def load(self,page):
        self.page=page
        total=self.history.count(self.key,ranked=self.order.currentIndex()==1)
        rows=self.history.page(self.key,page*self.size_per_page,self.size_per_page,self.order.currentIndex()==1)
        self.rows.clear()
        for row in rows:
            text=result_text(row,json.loads(row['lesson']))
            item=QListWidgetItem(f"Essai {row['num']}    ·    {text}    ·    {SCENES[row['scene']]}")
            item.setData(Qt.UserRole,row['num'])
            item.setData(Qt.UserRole+1,json.loads(row['coaching']).get('notes',''))
            self.rows.addItem(item)
        self.rows.setCurrentRow(0)
        pages=max(1,(total+self.size_per_page-1)//self.size_per_page)
        self.position.setText(f'{page+1} / {pages}')
        self.previous.setEnabled(page>0)
        self.next.setEnabled(page+1<pages)
        self.watch.setEnabled(bool(rows))

    def show_notes(self,item,_):
        text=item.data(Qt.UserRole+1) if item else ''
        self.indications.setText(text)
        self.indications.setVisible(bool(text))

    def choose(self):
        item=self.rows.currentItem()
        if item:
            self.replay_number(item.data(Qt.UserRole))

    def replay_number(self,num):
        self.accept()
        self.play(self.key,num)
