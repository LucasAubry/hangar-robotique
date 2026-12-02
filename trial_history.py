"""Transactional training history, shared by local and remote result callbacks."""
from contextlib import contextmanager, closing
import io
import json
import sqlite3
import zlib
import numpy as np
import spatial_goal
import free_grasp

BUILTIN = 'builtin:grasp'
BUILTIN_NAME = 'Prise du cube · séquence fournie'


def action_key(item, avoid=False):
    key = item['id'] if item else BUILTIN
    return key + ('/avoid-red' if avoid else '')


def result_text(row, lesson):
    if not row['measured']:
        return 'Cible introuvable'
    if lesson and lesson.get('goal')==free_grasp.HEIGHT_GOAL:
        return 'Hauteur tenue · '+spatial_goal.format_distance(row['score']) if row['ok'] else 'Prise non maintenue'
    if spatial_goal.matches(lesson):
        return spatial_goal.format_distance(row['score'])
    return ('Réussi' if row['ok'] else 'Raté') + f" · score {row['score']:.3f}"


class History:
    def __init__(self, path, legacy, include_builtin=True):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript("""
                CREATE TABLE IF NOT EXISTS actions(
                  key TEXT PRIMARY KEY, title TEXT NOT NULL, definition TEXT NOT NULL,
                  last_number INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS runs(
                  id TEXT PRIMARY KEY, action TEXT REFERENCES actions(key) ON DELETE CASCADE,
                  scene TEXT, second INTEGER, lesson TEXT, request TEXT);
                CREATE INDEX IF NOT EXISTS runs_action ON runs(action);
                CREATE TABLE IF NOT EXISTS trials(
                  action TEXT REFERENCES actions(key) ON DELETE CASCADE, num INTEGER,
                  run TEXT REFERENCES runs(id) ON DELETE CASCADE, params TEXT, result TEXT,
                  ok INTEGER, score REAL, measured INTEGER, trace BLOB,
                  PRIMARY KEY(action,num));
                CREATE INDEX IF NOT EXISTS trials_rank ON trials(action,measured,ok DESC,score DESC,num);
                CREATE TABLE IF NOT EXISTS migrations(id INTEGER PRIMARY KEY);
            """)
            db.execute('BEGIN IMMEDIATE')
            if 'layout' not in {col[1] for col in db.execute('PRAGMA table_info(runs)')}:
                db.execute("ALTER TABLE runs ADD COLUMN layout TEXT NOT NULL DEFAULT '{}'")
            if 'coaching' not in {col[1] for col in db.execute('PRAGMA table_info(runs)')}:
                db.execute("ALTER TABLE runs ADD COLUMN coaching TEXT NOT NULL DEFAULT '{}'")
            db.execute('CREATE TABLE IF NOT EXISTS scene_layouts(scene TEXT PRIMARY KEY,layout TEXT NOT NULL)')
            if not db.execute('SELECT 1 FROM migrations WHERE id=1').fetchone():
                if include_builtin:self.put(db, BUILTIN, BUILTIN_NAME, None)
                for item in legacy.values():
                    self.put(db, item['id'], item['name'], item)
                db.execute('INSERT INTO migrations VALUES(1)')

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path,timeout=8)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            with db:
                yield db

    @staticmethod
    def put(db,key,title,item):
        db.execute('INSERT OR IGNORE INTO actions(key,title,definition) VALUES(?,?,?)',
                   (key,title,json.dumps(item,ensure_ascii=False)))

    def register(self,item):
        with self.db() as db:
            self.put(db,action_key(item),item['name'] if item else BUILTIN_NAME,item)

    def layout(self,scene):
        with self.db() as db:
            row=db.execute('SELECT layout FROM scene_layouts WHERE scene=?',(scene,)).fetchone()
            return json.loads(row[0]) if row else {}

    def save_layout(self,scene,layout):
        with self.db() as db:
            db.execute('INSERT OR REPLACE INTO scene_layouts VALUES(?,?)',(scene,json.dumps(layout)))

    def actions(self):
        with self.db() as db:
            return [(r['key'],r['title']) for r in db.execute('SELECT key,title FROM actions ORDER BY rowid DESC')]

    def action(self,key):
        with self.db() as db:
            row=db.execute('SELECT * FROM actions WHERE key=?',(key,)).fetchone()
            return (row['title'],json.loads(row['definition'])) if row else ('',None)

    def start(self,run,key,item):
        with self.db() as db:
            definition=dict(item,learned={}) if item and key!=item['id'] else item
            self.put(db,key,run['request'],definition)
            # Adopt the actual request when first exercising an imported skill.
            db.execute('UPDATE actions SET title=? WHERE key=? AND NOT EXISTS(SELECT 1 FROM runs WHERE action=?)',
                       (run['request'],key,key))
            db.execute('INSERT INTO runs(id,action,scene,second,lesson,request,layout,coaching) VALUES(?,?,?,?,?,?,?,?)',(run['session'],key,run['scene'],run['second'],
                       json.dumps(run['lesson']),run['request'],json.dumps(run.get('layout',{})),
                       json.dumps({'model':run.get('model_name',''), 'interpreter':run.get('interpreter'), 'notes':run.get('notes',''),'adjustments':run.get('adjustments',{})})))

    def reserve(self,key,count):
        with self.db() as db:
            row=db.execute('UPDATE actions SET last_number=last_number+? WHERE key=? RETURNING last_number',
                           (count,key)).fetchone()
            if row is None:raise ValueError('Cette action a été supprimée.')
            return row[0]-count+1

    def record(self,run,lease,results):
        samples=lease.get('samples',[])
        states=np.asarray([q for _,q in samples],dtype='<f4') if samples else None
        steps=np.asarray([s for s,_ in samples],dtype='<i4')
        with self.db() as db:
            for i,(params,result) in enumerate(zip(lease['params'],results)):
                trace=None
                result=result.copy()
                fast_path=result.pop('trajectory',None)
                if samples or fast_path:
                    steps_i,positions=(zip(*fast_path) if fast_path else (steps,states[:,i,:]))
                    out=io.BytesIO()
                    np.savez(out,steps=np.asarray(steps_i,dtype='<i4'),positions=np.asarray(positions,dtype='<f4'))
                    trace=zlib.compress(out.getvalue(),3)
                db.execute('INSERT INTO trials VALUES(?,?,?,?,?,?,?,?,?)',(
                    run['action'],lease['first']+i,run['session'],json.dumps(params),json.dumps(result),
                    result['ok'],result['score'],result.get('measured',True),trace))

    def best(self,key,scene=None,second=False):
        where='t.action=? AND t.measured=1'
        args=[key]
        if scene is not None:
            where+=' AND r.scene=? AND r.second=?'
            args.extend((scene,second))
        with self.db() as db:
            return db.execute('SELECT t.num,t.score,t.ok,t.measured,t.params,t.result,r.lesson FROM trials t '
                'JOIN runs r ON r.id=t.run WHERE '+where+' ORDER BY t.ok DESC,t.score DESC,t.num LIMIT 1',args).fetchone()

    def transferable_grasp(self,key,relative_xy,adjustments):
        """Prefer grips that held the cube at distinct positions relative to the arm."""
        def cell(xy):return tuple(round(value/.015) for value in xy)
        here=cell(relative_xy)
        grips={}
        with self.db() as db:
            rows=db.execute(
                'SELECT t.params,r.scene,r.second,r.lesson,r.layout,r.coaching,'
                ' MAX(t.ok) AS held,MAX(CASE WHEN t.ok THEN t.score END) AS score'
                ' FROM trials t JOIN runs r ON r.id=t.run WHERE t.action=? AND t.measured=1'
                ' GROUP BY t.run,t.params',(key,))
            for row in rows:
                task=json.loads(row['lesson']) or {}
                if 'placement' not in task:continue
                if (json.loads(row['coaching']).get('adjustments') or {})!=(adjustments or {}):continue
                moved=json.loads(row['layout']).get('moved',{})
                if 'relative_xy' in task:
                    point=cell(task['relative_xy'])
                else:
                    base=moved.get('b_base') if row['second'] else moved.get('base',[0,0])
                    if base is None:continue
                    point=cell([(v-origin)*(-1 if row['second'] else 1) for v,origin in zip(task['placement'],base)])
                positions,failed,score=grips.setdefault(row['params'],(set(),set(),-float('inf')))
                if row['held']:
                    positions.add(point)
                    grips[row['params']]=(positions,failed,max(score,row['score']))
                else:failed.add(point)
        eligible=[(here in positions,len(positions),score,params) for params,(positions,failed,score) in grips.items()
                  if positions and (here not in failed or here in positions)]
        return json.loads(max(eligible)[-1]) if eligible else None

    def context(self,key):
        with self.db() as db:
            return db.execute('SELECT scene,second,lesson,layout,coaching FROM runs WHERE action=? ORDER BY rowid DESC LIMIT 1',(key,)).fetchone()

    def count(self,key):
        with self.db() as db:
            return db.execute('SELECT COUNT(*) FROM trials WHERE action=?',(key,)).fetchone()[0]

    def series(self,key):
        with self.db() as db:
            return db.execute('SELECT num,ok,score,measured FROM trials WHERE action=? ORDER BY num',(key,)).fetchall()

    def page(self,key,offset,size,ranked=False):
        order='t.measured DESC,t.ok DESC,t.score DESC,t.num' if ranked else 't.num DESC'
        with self.db() as db:
            return db.execute('SELECT t.num,t.ok,t.score,t.measured,r.scene,r.lesson,r.coaching FROM trials t JOIN runs r ON r.id=t.run '
                'WHERE t.action=? ORDER BY '+order+' LIMIT ? OFFSET ?',(key,size,offset)).fetchall()

    def trial(self,key,num):
        with self.db() as db:
            return db.execute('SELECT t.*,r.scene,r.second,r.lesson,r.layout,r.coaching FROM trials t JOIN runs r ON r.id=t.run '
                              'WHERE t.action=? AND t.num=?',(key,num)).fetchone()

    def delete(self,key):
        with self.db() as db:db.execute('DELETE FROM actions WHERE key=?',(key,))

    @staticmethod
    def decode(blob):
        with np.load(io.BytesIO(zlib.decompress(blob)),allow_pickle=False) as data:
            return data['steps'],data['positions']
