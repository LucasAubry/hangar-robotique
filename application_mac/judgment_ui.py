from PySide6.QtCore import Qt,QTimer
from PySide6.QtGui import QPixmap,QImage
from PySide6.QtWidgets import (QWidget,QDialog,QLabel,QHBoxLayout,QVBoxLayout,QComboBox,
                               QPushButton,QMessageBox)
import sqlite3
from entrainement import human_judgment


class JudgmentBar(QWidget):
    def __init__(self,owner):
        super().__init__(owner)
        self.owner=owner
        self.refs={}
        self.pinned=None
        self.notice=QLabel()
        self.notice.setWordWrap(True)
        self.picker=QComboBox()
        self.picker.setAccessibleName('Essai à juger')
        self.ok=QPushButton('Réussi')
        self.compare=QPushButton('Comparer')
        self.pressed_ref=None
        for button in (self.ok,self.compare):button.pressed.connect(self.freeze_selection)
        self.ok.clicked.connect(lambda:self.capture(False))
        self.compare.clicked.connect(lambda:self.capture(True))
        box=QVBoxLayout(self)
        box.setContentsMargins(0,0,0,0)
        row=QHBoxLayout()
        for w in (self.picker,self.ok,self.compare):row.addWidget(w)
        row.addStretch()
        box.addLayout(row)
        box.addWidget(self.notice)
        self.notice.hide()
        self.hide()

    def update_trials(self,items):
        # Rebuild only when the visible trial identities change. A timer updates their steps.
        self.refs=dict(items)
        ids=list(self.refs)
        if [self.picker.itemData(j) for j in range(self.picker.count())]!=ids:
            prior=self.picker.currentData()
            self.picker.clear()
            for n in ids:self.picker.addItem(f'Essai {n}',n)
            if prior in ids:self.picker.setCurrentIndex(ids.index(prior))
        self.setVisible(bool(ids))

    def clear_pair(self):
        self.pinned=None
        self.compare.setText('Comparer')
        self.notice.hide()

    def message(self,msg):
        self.notice.setText(msg)
        self.notice.show()

    def freeze_selection(self):
        n=self.picker.currentData()
        self.pressed_ref=(n,self.refs.get(n))

    def capture(self,compare):
        n,ref=self.pressed_ref or (self.picker.currentData(),self.refs.get(self.picker.currentData()))
        self.pressed_ref=None
        if not ref:return
        try:
            if ref[0]=='live':clip=self.owner.manager.review_live(*ref[1:])
            else:clip=self.owner.manager.review_saved(*ref[1:])
            times,states=zip(*clip.pop('path'))
            clip['step']=int(times[-1])
            clip['brain']=self.owner.brain_id
            clip['vectors'],images=human_judgment.describe(clip['scene'],clip['layout'],clip['second'],times,states,preview=compare)
            if not compare:
                self.save(clip)
                return
            clip['images']=images
            a=self.pinned
            if not a or a['brain']!=clip['brain'] or a['action']!=clip['action'] or self.owner.history.revision(a['lesson'])!=self.owner.history.revision(clip['lesson']):
                self.pinned=clip
                self.compare.setText(f'Comparer à l’essai {n}')
                self.message('Sélectionne un autre essai de cette consigne.')
                return
            if a['num']==n:
                self.message('Choisis un autre essai dans la grille ou dans l’historique.')
                return
            winner=self.choose(a,clip)
            if winner:
                self.clear_pair()
                self.save(*winner)
        except (ValueError,RuntimeError,sqlite3.Error,OSError) as exc:
            self.message(str(exc))

    def save(self,winner,other=None):
        if winner['brain']!=self.owner.brain_id:return
        count=self.owner.manager.teach(winner,other)
        self.owner.summary_version=None
        self.message(f"Essai {winner['num']} "+('préféré' if other else 'marqué réussi')+f" · {count} avis pour cette consigne")
        self.owner.refresh()

    def choose(self,a,b):
        dialog=QDialog(self)
        dialog.setWindowTitle('Quel essai préfères-tu ?')
        layout=QHBoxLayout(dialog)
        clips=[];chosen=[]
        for clip,other in ((a,b),(b,a)):
            col=QVBoxLayout()
            number=clip['num']
            label=QLabel(f'Essai {number}')
            image=QLabel()
            frames=[]
            for rgb in clip['images']:
                h,w,_=rgb.shape
                frame=QImage(rgb.data,w,h,rgb.strides[0],QImage.Format_RGB888).copy()
                frames.append(QPixmap.fromImage(frame).scaled(288,216,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            image.setPixmap(frames[0])
            pick=QPushButton(f'Je préfère l’essai {number}')
            def select(_,pair=(clip,other)):
                chosen.append(pair)
                dialog.accept()
            pick.clicked.connect(select)
            col.addWidget(label);col.addWidget(image);col.addWidget(pick)
            layout.addLayout(col)
            clips.append((image,frames))
        phase=0
        def advance():
            nonlocal phase
            phase=(phase+1)%8
            for image,frames in clips:image.setPixmap(frames[min(len(frames)-1,phase)])
        timer=QTimer(dialog)
        timer.timeout.connect(advance);timer.start(230)
        dialog.exec()
        return chosen[0] if chosen else None
