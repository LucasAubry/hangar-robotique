"""Conversations and test-only results, alongside each brain's training history."""
import json
import time

from PySide6.QtWidgets import QComboBox,QDialog,QDialogButtonBox,QPlainTextEdit,QVBoxLayout
from application_mac.trial_history import result_text


def prepare(history):
    with history.db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS robot_dialogues(
            request TEXT PRIMARY KEY, turns TEXT NOT NULL, updated REAL NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS robot_tests(
            session TEXT PRIMARY KEY, request TEXT NOT NULL, model TEXT, verdict TEXT NOT NULL, updated REAL NOT NULL)""")


def load_dialogue(history,request):
    with history.db() as db:
        row=db.execute('SELECT turns FROM robot_dialogues WHERE request=?',(request,)).fetchone()
        return json.loads(row[0]) if row else []


def save_dialogue(history,request,turns):
    with history.db() as db:
        db.execute('INSERT OR REPLACE INTO robot_dialogues VALUES(?,?,?)',
                   (request,json.dumps(turns,ensure_ascii=False),time.time()))


def save_test(history,run):
    result=run.get('last_result') or {}
    verdict='Réussi' if run['wins'] else ('Interrompu' if not run['completed'] else 'Échoué')
    detail=result.get('detail') or run.get('error')
    if detail:verdict+=' · '+str(detail)
    with history.db() as db:
        db.execute('INSERT OR IGNORE INTO robot_tests VALUES(?,?,?,?,?)',
                   (run['session'],run['request'],run['model_name'],verdict,time.time()))


class SessionHistory(QDialog):
    def __init__(self,parent,current):
        super().__init__(parent)
        self.history=parent.history
        self.setWindowTitle('Discussion et essais')
        self.resize(620,450)
        layout=QVBoxLayout(self)
        self.requests=QComboBox()
        self.requests.setAccessibleName('Consigne')
        layout.addWidget(self.requests)
        self.content=QPlainTextEdit()
        self.content.setReadOnly(True)
        layout.addWidget(self.content)
        buttons=QDialogButtonBox(QDialogButtonBox.Close)
        self.resume=buttons.addButton('Reprendre la discussion',QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        with self.history.db() as db:
            titles=[row[0] for row in db.execute("""SELECT request FROM
                (SELECT request,updated FROM robot_dialogues UNION ALL SELECT request,updated FROM robot_tests
                UNION ALL SELECT request,0 FROM runs) WHERE request IS NOT NULL AND request!=''
                GROUP BY request ORDER BY MAX(updated) DESC, request""")]
        if current and current not in titles:titles.insert(0,current)
        self.requests.addItems(titles)
        if current:self.requests.setCurrentText(current)
        self.requests.currentIndexChanged.connect(self.show_history)
        self.show_history()

    def show_history(self,*_):
        request=self.requests.currentText()
        with self.history.db() as db:
            row=db.execute('SELECT turns FROM robot_dialogues WHERE request=?',(request,)).fetchone()
            self.turns=json.loads(row[0]) if row else []
            lines=[('Toi' if t['role']=='utilisateur' else t.get('model') or 'Robot')+' · '+t['text'] for t in self.turns]
            for r in db.execute('SELECT model,verdict FROM robot_tests WHERE request=? ORDER BY updated',(request,)):
                lines.append('Test · '+' · '.join(filter(None,r)))
            trials=db.execute('SELECT t.*,r.lesson FROM trials t JOIN runs r ON r.id=t.run WHERE r.request=? ORDER BY t.rowid',(request,))
            for r in trials:
                lines.append(f"Essai {r['num']} · "+result_text(r,json.loads(r['lesson']) or {}))
        self.content.setPlainText('\n\n'.join(lines) or 'Aucun échange ni essai enregistré.')
        self.resume.setEnabled(bool(request))
