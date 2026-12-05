"""Transactional training history, shared by local and remote result callbacks."""
from contextlib import contextmanager, closing
import io
import json
import sqlite3
import zlib
import zipfile
import math
import numpy as np
from entrainement import motion_plan
from entrainement import spatial_goal
from entrainement import free_grasp
from entrainement import ball_grasp
from entrainement import human_judgment

# For otherwise equal successful grips, prefer fewer attempts. Earlier trial
# numbers provide a stable order even when remote batches finish out of order.
RANK = ("t.user_success DESC,t.user_score DESC,t.measured DESC,t.ok DESC,t.score DESC,"
        "CASE WHEN t.ok THEN COALESCE(NULLIF(json_array_length(t.result,'$.events'),0),1) ELSE 0 END,"
        "COALESCE(json_extract(t.result,'$.progress'),0) DESC,t.num ASC")

BUILTIN = 'builtin:grasp'
BUILTIN_NAME = 'Prise du cube · séquence fournie'


def unpack_history(blob):
    limit = 64 * 1024 * 1024
    decoder = zlib.decompressobj()
    raw = decoder.decompress(blob, limit + 1)
    if len(raw) > limit or not decoder.eof or decoder.unused_data:
        raise ValueError("Enregistrement de l’historique incorrect")
    return raw


def replay_arrays(blob):
    raw = unpack_history(blob)
    arrays = []
    with zipfile.ZipFile(io.BytesIO(raw)) as record:
        for name, kind, dimensions in (("steps.npy", "<i4", 1), ("positions.npy", "<f4", 2)):
            info = record.getinfo(name)
            if info.compress_type != zipfile.ZIP_STORED or info.file_size > len(raw):
                raise ValueError("Piste de relecture incorrecte")
            with record.open(info) as part:
                if np.lib.format.read_magic(part) != (1, 0):
                    raise ValueError("Format de relecture inconnu")
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(part)
                size = info.file_size - part.tell()
                if len(shape) != dimensions or dtype.str != kind or math.prod(shape) * dtype.itemsize != size:
                    raise ValueError("Dimensions de relecture incorrectes")
                array = np.frombuffer(part.read(size), dtype=dtype).reshape(shape, order="F" if fortran else "C")
                arrays.append(array.copy())
    if len(arrays[0]) != len(arrays[1]):
        raise ValueError("Nombre de positions incorrect")
    return tuple(arrays)


def action_key(item, avoid=False):
    key = item['id'] if item else BUILTIN
    return key + ('/avoid-red' if avoid else '')


def result_text(row, lesson):
    if 'result' in row.keys():
        result=json.loads(row['result'])
        if 'grip_angle' in result:
            measured=result.get('measured_angle')
            detail=result.get('detail') or ('Réussi' if row['ok'] else 'Échec')
            actual=f' · mesuré {measured:g}°' if measured is not None else ''
            return f"Prise {result['grip_angle']}°{actual} · {detail}"
    if 'user_success' in row.keys() and row['user_success']:return 'Réussi selon toi'
    if 'user_score' in row.keys() and row['user_score'] is not None:
        if 'result' in row.keys() and json.loads(row['result']).get('user_uncertain'):return 'Jugement incertain · donne ton avis'
        return human_judgment.text(row['user_score'])
    if (lesson or {}).get('id','').startswith('avis/'):return 'En attente de ton avis'
    if 'result' in row.keys() and json.loads(row['result']).get('validated_params') is not None:return 'Validé sur 3 variantes'
    if not row['measured']:
        if 'result' in row.keys() and json.loads(row['result']).get('timed_out'):
            return 'Durée maximale atteinte'
        return 'Cible introuvable'
    duration=f" pendant {lesson['hold_seconds']} s" if lesson and lesson.get('hold_seconds') else ''
    if lesson and lesson.get('goal') in (free_grasp.HEIGHT_GOAL,ball_grasp.HEIGHT_GOAL):
        return 'Hauteur tenue · '+spatial_goal.format_distance(row['score'])+duration if row['ok'] else 'Prise non maintenue'
    if ball_grasp.matches(lesson) and row['ok'] and 'result' in row.keys():
        events=json.loads(row['result']).get('events',[])
        if events:return ('Balle tenue du premier coup' if len(events)==1 else 'Balle tenue à la reprise')+duration
    if motion_plan.compares_reach(lesson) and row['ok']:
        return f"{motion_plan.reach_label(lesson)} {row['score']*motion_plan.reach_sign(lesson):.2f} cm".replace('.',',')
    if motion_plan.matches(lesson) and lesson.get('criteria') and 'result' in row.keys():
        observed=json.loads(row['result']).get('measurements')
        if observed:return ('Réussi' if row['ok'] else 'À ajuster')+' · '+motion_plan.criteria_text(lesson['criteria'],observed)
    if duration and row['ok']:return 'Objet tenu'+duration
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
                CREATE TABLE IF NOT EXISTS human_votes(
                    action TEXT REFERENCES actions(key) ON DELETE CASCADE,
                    revision TEXT, pair TEXT, winner INTEGER, loser INTEGER, moment INTEGER,
                    positive TEXT, negative TEXT, params TEXT, scene TEXT, second INTEGER,
                    PRIMARY KEY(action,revision,pair));
                CREATE TABLE IF NOT EXISTS migrations(id INTEGER PRIMARY KEY);
            """)
            db.execute('BEGIN IMMEDIATE')
            trial_columns={col[1] for col in db.execute('PRAGMA table_info(trials)')}
            for col,kind in [('user_success','INTEGER NOT NULL DEFAULT 0'),('user_score','REAL'),('user_vectors','BLOB')]:
                if col not in trial_columns:db.execute(f'ALTER TABLE trials ADD COLUMN {col} {kind}')
            if 'layout' not in {col[1] for col in db.execute('PRAGMA table_info(runs)')}:
                db.execute("ALTER TABLE runs ADD COLUMN layout TEXT NOT NULL DEFAULT '{}'")
            if 'coaching' not in {col[1] for col in db.execute('PRAGMA table_info(runs)')}:
                db.execute("ALTER TABLE runs ADD COLUMN coaching TEXT NOT NULL DEFAULT '{}'")
            db.execute('CREATE TABLE IF NOT EXISTS named_rooms(id TEXT PRIMARY KEY,name TEXT UNIQUE,base TEXT NOT NULL)')
            if 'pose' not in {col[1] for col in db.execute('PRAGMA table_info(named_rooms)')}:
                db.execute("ALTER TABLE named_rooms ADD COLUMN pose TEXT NOT NULL DEFAULT '{}'")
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

    def named_rooms(self):
        with self.db() as db:return db.execute('SELECT id,name,base FROM named_rooms ORDER BY rowid').fetchall()

    def create_room(self,key,name,base,layout,pose=None):
        with self.db() as db:
            db.execute('INSERT INTO named_rooms(id,name,base,pose) VALUES(?,?,?,?)',(key,name,base,json.dumps(pose or {})))
            db.execute('INSERT INTO scene_layouts VALUES(?,?)',(key,json.dumps(layout)))

    def room_pose(self,key):
        with self.db() as db:
            row=db.execute('SELECT pose FROM named_rooms WHERE id=?',(key,)).fetchone()
            return json.loads(row[0]) if row else {}

    def delete_room(self,key):
        with self.db() as db:
            if db.execute('DELETE FROM named_rooms WHERE id=?',(key,)).rowcount:
                db.execute('DELETE FROM scene_layouts WHERE scene=?',(key,))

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
            if motion_plan.matches(item):
                db.execute('UPDATE actions SET definition=? WHERE key=?',(json.dumps(item,ensure_ascii=False),key))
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
                votes=self.votes(run['action'],run['lesson'],db)
                vectors=result.pop('user_vectors',None)
                score=human_judgment.Judge(votes).evaluate(vectors)
                marked=db.execute('SELECT 1 FROM human_votes WHERE action=? AND revision=? AND winner=? AND loser IS NULL',
                                  (run['action'],self.revision(run['lesson']),lease['first']+i)).fetchone()
                db.execute('INSERT INTO trials(action,num,run,params,result,ok,score,measured,trace,user_success,user_score,user_vectors) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
                    run['action'],lease['first']+i,run['session'],json.dumps(params),json.dumps(result),
                    result['ok'],result['score'],result.get('measured',True),trace,int(bool(marked)),score,self.pack_vectors(vectors)))

    @staticmethod
    def revision(lesson):
        return (lesson or {}).get('revision',(lesson or {}).get('id',''))

    @staticmethod
    def pack_vectors(vectors):
        return zlib.compress(json.dumps(vectors,separators=(',',':')).encode(),1) if vectors else None

    def votes(self,key,lesson,db=None):
        if db is None:
            with self.db() as conn:return self.votes(key,lesson,conn)
        return [(json.loads(a),json.loads(b) if b else None) for a,b in db.execute(
            'SELECT positive,negative FROM human_votes WHERE action=? AND revision=?',(key,self.revision(lesson)))]

    def human_seed(self,key,lesson,scene,second):
        with self.db() as db:
            row=db.execute('SELECT params FROM human_votes WHERE action=? AND revision=? AND scene=? AND second=? ORDER BY rowid DESC LIMIT 1',
                           (key,self.revision(lesson),scene,second)).fetchone()
            return json.loads(row[0]) if row else None

    def teach(self,winner,other=None):
        key=winner['action'];revision=self.revision(winner['lesson']);num=winner['num']
        if other and (key!=other['action'] or self.revision(other['lesson'])!=revision or num==other['num']):
            raise ValueError('Choisis deux essais différents pour la même consigne.')
        pair='ok/'+str(num) if not other else '/'.join(map(str,sorted((num,other['num']))))
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR REPLACE INTO human_votes VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                       (key,revision,pair,num,other['num'] if other else None,winner['step'],
                        json.dumps(winner['vectors'][-1]),json.dumps(other['vectors'][-1]) if other else None,
                        json.dumps(winner['params']),winner['scene'],winner['second']))
            if not other:db.execute('UPDATE trials SET user_success=1 WHERE action=? AND num=?',(key,num))
            for clip in (winner,other):
                if clip and clip.get('complete'):
                    db.execute('UPDATE trials SET user_vectors=? WHERE action=? AND num=?',
                               (self.pack_vectors(clip['vectors']),key,clip['num']))
            judge=human_judgment.Judge(self.votes(key,winner['lesson'],db))
            rows=db.execute("SELECT t.num,t.user_vectors FROM trials t JOIN runs r ON r.id=t.run WHERE t.action=? AND t.user_vectors IS NOT NULL AND COALESCE(json_extract(r.lesson,'$.revision'),json_extract(r.lesson,'$.id'),'')=?",(key,revision)).fetchall()
            for n,payload in rows:
                score,uncertain=judge.assess(json.loads(unpack_history(payload)))
                db.execute("UPDATE trials SET user_score=?,result=json_set(result,'$.user_uncertain',?) WHERE action=? AND num=?",
                           (score,int(uncertain),key,n))
        return len(judge.votes)

    def current_rule(self,key):
        _,item=self.action(key)
        if motion_plan.matches(item):
            return " AND COALESCE(json_extract(r.lesson,'$.revision'),json_extract(r.lesson,'$.id'))=?", [item.get('revision',item['id'])]
        return '',[]

    def best(self,key,scene=None,second=False):
        rule,params=self.current_rule(key)
        where='t.action=? AND (t.measured=1 OR t.user_success=1 OR t.user_score IS NOT NULL)'+rule
        args=[key,*params]
        if scene is not None:
            where+=' AND r.scene=? AND r.second=?'
            args.extend((scene,second))
        with self.db() as db:
            return db.execute('SELECT t.user_success,t.user_score,t.num,t.score,t.ok,t.measured,t.params,t.result,r.lesson FROM trials t '
                'JOIN runs r ON r.id=t.run WHERE '+where+' ORDER BY '+RANK+' LIMIT 1',args).fetchone()

    def validated_params(self,key,scene,second,adjustments):
        rule,extra=self.current_rule(key)
        with self.db() as db:
            rows=db.execute("""SELECT t.result,r.coaching FROM trials t JOIN runs r ON r.id=t.run
                               WHERE t.action=? AND r.scene=? AND r.second=?
                                 AND json_type(t.result,'$.validated_params')='array'
                               """+rule+' ORDER BY t.rowid DESC',(key,scene,second,*extra))
            for row in rows:
                if (json.loads(row['coaching']).get('adjustments') or {})==(adjustments or {}):
                    return json.loads(row['result'])['validated_params']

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
                " AND json_extract(t.result,'$.variant') IS NULL GROUP BY t.run,t.params",(key,))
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

    def angle_grasp(self,key,scene,second,series,angle):
        with self.db() as db:
            row=db.execute("""SELECT t.params FROM trials t JOIN runs r ON r.id=t.run
                              WHERE t.action=? AND r.scene=? AND r.second=? AND t.ok=1
                                AND json_extract(t.result,'$.angle_series')=?
                              ORDER BY abs(json_extract(t.result,'$.grip_angle')-?),t.score DESC,t.num DESC
                              LIMIT 1""",(key,scene,second,series,angle)).fetchone()
        return json.loads(row[0]) if row else None

    def angle_progress(self,key,scene,second,series):
        with self.db() as db:
            row=db.execute("SELECT json_extract(t.result,'$.next_angle'),json_extract(t.result,'$.angles_done') FROM trials t JOIN runs r ON r.id=t.run "
                           "WHERE t.action=? AND r.scene=? AND r.second=? AND json_extract(t.result,'$.angle_series')=? "
                           "ORDER BY t.rowid DESC LIMIT 1",(key,scene,second,series)).fetchone()
        return (int(row[0]),set(json.loads(row[1] or '[]'))) if row else (0,set())

    def next_angle(self,key,scene,second,series):
        return self.angle_progress(key,scene,second,series)[0]

    def context(self,key):
        with self.db() as db:
            return db.execute('SELECT scene,second,lesson,layout,coaching FROM runs WHERE action=? ORDER BY rowid DESC LIMIT 1',(key,)).fetchone()

    def outcomes(self,key):
        with self.db() as db:
            return tuple(db.execute('SELECT COUNT(*),COALESCE(SUM(ok),0) FROM trials WHERE action=?',(key,)).fetchone())

    def count(self,key,ranked=False):
        if ranked:
            rule,args=self.current_rule(key)
            with self.db() as db:
                return db.execute('SELECT COUNT(*) FROM trials t JOIN runs r ON r.id=t.run WHERE t.action=?'+rule,(key,*args)).fetchone()[0]
        with self.db() as db:
            return db.execute('SELECT COUNT(*) FROM trials WHERE action=?',(key,)).fetchone()[0]

    def series(self,key):
        with self.db() as db:
            rule,args=self.current_rule(key)
            return db.execute('SELECT t.num,t.ok,t.score,t.measured FROM trials t JOIN runs r ON r.id=t.run WHERE t.action=?'+rule+' ORDER BY num',(key,*args)).fetchall()

    def page(self,key,offset,size,ranked=False):
        order=RANK if ranked else 't.num DESC'
        rule,args=self.current_rule(key) if ranked else ('',[])
        with self.db() as db:
            return db.execute('SELECT t.user_success,t.user_score,t.num,t.ok,t.score,t.measured,t.result,r.scene,r.lesson,r.coaching FROM trials t JOIN runs r ON r.id=t.run '
                'WHERE t.action=?'+rule+' ORDER BY '+order+' LIMIT ? OFFSET ?',(key,*args,size,offset)).fetchall()

    def trial(self,key,num):
        with self.db() as db:
            return db.execute('SELECT t.*,r.scene,r.second,r.lesson,r.layout,r.coaching FROM trials t JOIN runs r ON r.id=t.run '
                              'WHERE t.action=? AND t.num=?',(key,num)).fetchone()

    def delete(self,key):
        with self.db() as db:db.execute('DELETE FROM actions WHERE key=?',(key,))

    @staticmethod
    def decode(blob):
        return replay_arrays(blob)
