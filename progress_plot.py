"""Chronological plot of measured trials. Point IDs are the archive's replay IDs."""
from bisect import bisect_left, bisect_right
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class ProgressPlot(QWidget):
    replay = Signal(int)
    ink = QColor('#e0e6eb')
    muted = QColor('#a7b2be')
    curve = QColor('#6dc1f6')
    record = QColor('#ffc36e')

    def __init__(self, rows, spatial, direction, parent=None, *, height=False,score_sign=1):
        super().__init__(parent)
        self.setMinimumSize(330,195)
        self.setAccessibleName('Progression chronologique des essais')
        self.rows = rows
        self.height_metric=height
        self.axis_title=None
        self.score_sign=score_sign
        self.spatial = spatial
        self.direction = direction
        self.best = []
        rank = None
        best_value = None
        for row in rows:
            if row['measured'] and (rank is None or (row['ok'],row['score']) > rank):
                rank = (row['ok'],row['score'])
                best_value = self.value(row)
            self.best.append(best_value)
        self.start,self.end = 0,len(rows)
        self.points = []
        self.xs = []

    def value(self,row):
        return abs(row['score'])*100 if self.spatial else self.score_sign*row['score']

    def set_range(self,start,end):
        self.start,self.end = start,end
        self.update()

    def paintEvent(self,event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(),QColor('#11161b'))
        rows = self.rows[self.start:self.end]
        self.points,self.xs = [],[]
        if not rows:
            p.setPen(self.muted)
            p.drawText(self.rect(),Qt.AlignCenter,'Aucun essai enregistré')
            return
        best = self.best[self.start:self.end]
        values = [self.value(row) for row in rows if row['measured']]
        values.extend(v for v in best if v is not None)
        lo,hi = (min(values),max(values)) if values else (0.,1.)
        if lo==hi:
            pad=max(.01,abs(lo)*.05)
            lo,hi=lo-pad,hi+pad
        def number(value):
            return f'{value:.3g}'.replace('.',',')
        labels=[number(hi),number((hi+lo)/2),number(lo)]
        left=max(p.fontMetrics().horizontalAdvance(t) for t in labels)+18
        area=QRectF(left,42,max(1,self.width()-left-22),max(1,self.height()-82))
        p.setPen(self.ink)
        label=('Distance finale (cm)  '+('↓' if self.direction=='min' else '↑')) if self.spatial else 'Score de l’essai  ↑'
        if self.height_metric:label='Hauteur tenue (cm)  ↑'
        if self.axis_title:label=self.axis_title
        p.drawText(QRectF(12,4,area.width(),26),Qt.AlignLeft|Qt.AlignVCenter,label)
        p.setPen(self.record)
        p.drawText(QRectF(0,4,self.width()-16,26),Qt.AlignRight|Qt.AlignVCenter,'─  Record')
        for i,label in enumerate(labels):
            y=area.top()+i*area.height()/2
            p.setPen(QColor('#34404a'))
            p.drawLine(QPointF(area.left(),y),QPointF(area.right(),y))
            p.setPen(self.muted)
            p.drawText(QRectF(0,y-12,left-8,24),Qt.AlignVCenter|Qt.AlignRight,label)
        def height(v):
            return area.bottom()-(v-lo)/(hi-lo)*area.height()
        first,last=rows[0]['num'],rows[-1]['num']
        line,leader=QPolygonF(),QPolygonF()
        segments=[]
        dense=len(rows)>area.width()/4
        for row,record in zip(rows,best):
            x=area.center().x() if first==last else area.left()+(row['num']-first)/(last-first)*area.width()
            y=height(self.value(row)) if row['measured'] else area.bottom()+8
            point=QPointF(x,y)
            self.points.append((row['num'],point,bool(row['measured'])))
            self.xs.append(x)
            if row['measured']:
                line.append(point)
            elif not line.isEmpty():
                segments.append(line)
                line=QPolygonF()
            if record is not None:
                if not leader.isEmpty():leader.append(QPointF(x,leader.last().y()))
                leader.append(QPointF(x,height(record)))
        segments.append(line)
        p.setPen(QPen(self.record,1.4,Qt.DashLine))
        p.drawPolyline(leader)
        p.setPen(QPen(self.curve,1.6))
        for segment in segments:p.drawPolyline(segment)
        for _,point,measured in self.points:
            if measured:
                p.setPen(Qt.NoPen)
                p.setBrush(self.curve)
                p.drawEllipse(point,2 if dense else 4,2 if dense else 4)
            else:
                p.setPen(self.muted)
                p.drawLine(point-QPointF(3,3),point+QPointF(3,3))
                p.drawLine(point-QPointF(3,-3),point+QPointF(3,-3))
        p.setPen(self.muted)
        p.drawText(QRectF(area.left()-8,area.bottom()+13,110,24),Qt.AlignLeft|Qt.AlignVCenter,str(first))
        if last!=first:p.drawText(QRectF(area.right()-102,area.bottom()+13,112,24),Qt.AlignRight|Qt.AlignVCenter,str(last))
        p.drawText(QRectF(area.left(),area.bottom()+13,area.width(),24),Qt.AlignCenter,'Essai')

    def mouseReleaseEvent(self,event):
        if event.button()!=Qt.LeftButton:return
        click=event.position()
        a,b=bisect_left(self.xs,click.x()-10),bisect_right(self.xs,click.x()+10)
        candidates=[((p.x()-click.x())**2+(p.y()-click.y())**2,n) for n,p,_ in self.points[a:b]]
        if candidates:
            distance,num=min(candidates)
            if distance<=100:self.replay.emit(num)
