"""Named local training memories, with the original library kept in place."""
from pathlib import Path
import json
from entrainement import grasp_network
from entrainement import approach_network
from entrainement import motor_policy
from entrainement import world_model
import shutil
import sqlite3
from contextlib import closing
from uuid import UUID, uuid4

from application_mac.lesson_store import LessonStore
from application_mac.trial_history import History


class BrainLibrary:
    def __init__(self, path, include_builtin):
        self.original = Path(path)
        self.session = None
        # Existing installations may have lessons older than the SQLite history.
        legacy = LessonStore(self.original)
        self.rooms = History(self.original.with_suffix('.sqlite3'), legacy.items, include_builtin)
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS brains (id TEXT PRIMARY KEY, name TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0)')
            for table in ('so101_body_models', 'so101_vision_models', 'so101_predictive_models', 'so101_grasp_networks', 'so101_world_models', 'so101_approach_models', 'so101_motor_policies'):
                db.execute(f'''CREATE TABLE IF NOT EXISTS {table} (
                    brain TEXT PRIMARY KEY REFERENCES brains(id) ON DELETE CASCADE,
                    revision INTEGER NOT NULL, model TEXT NOT NULL)''')
            if not db.execute('SELECT 1 FROM brains LIMIT 1').fetchone():
                db.execute("INSERT INTO brains(id,name) VALUES ('original','Principal')")
        self.clean_deleted()

    def profiles(self):
        with self.rooms.db() as db:
            return dict(db.execute('SELECT id,name FROM brains WHERE deleted=0 ORDER BY rowid'))

    def world_policy(self, key):
        _, model=self._load_model(key,'so101_world_models')
        return world_model.snapshot(model or world_model.blank())

    def learn_world(self, key, rows):
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("""SELECT m.model FROM brains b LEFT JOIN so101_world_models m
                ON b.id=m.brain WHERE b.id=? AND b.deleted=0""",(key,)).fetchone()
            if row is None:raise ValueError('Ce cerveau a été supprimé.')
            updated=world_model.learn(json.loads(row[0]) if row[0] else world_model.blank(),rows)
            db.execute("""INSERT INTO so101_world_models VALUES (?,1,?)
                ON CONFLICT(brain) DO UPDATE SET revision=revision+1, model=excluded.model""",
                (key,json.dumps(updated,allow_nan=False,separators=(',',':'))))
        return world_model.snapshot(updated)

    def motor_policy(self,key):
        _,model=self._load_model(key,'so101_motor_policies')
        return model or motor_policy.blank()

    def learn_motor(self,key,row):
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            item=db.execute("""SELECT m.model FROM brains b LEFT JOIN so101_motor_policies m
                ON b.id=m.brain WHERE b.id=? AND b.deleted=0""",(key,)).fetchone()
            if item is None:raise ValueError('Ce cerveau a été supprimé.')
            policy=motor_policy.learn(json.loads(item[0]) if item[0] else motor_policy.blank(),row)
            db.execute("""INSERT INTO so101_motor_policies VALUES (?,1,?)
                ON CONFLICT(brain) DO UPDATE SET revision=revision+1, model=excluded.model""",
                (key,json.dumps(policy,allow_nan=False,separators=(',',':'))))
        return policy

    def approach_policy(self,key):
        _,model=self._load_model(key,'so101_approach_models')
        return model or approach_network.blank()

    def learn_approach(self,key,rows):
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute("""SELECT m.model FROM brains b LEFT JOIN so101_approach_models m
                ON b.id=m.brain WHERE b.id=? AND b.deleted=0""",(key,)).fetchone()
            if row is None:raise ValueError('Ce cerveau a été supprimé.')
            model=approach_network.learn(json.loads(row[0]) if row[0] else approach_network.blank(),rows)
            db.execute("""INSERT INTO so101_approach_models VALUES (?,1,?)
                ON CONFLICT(brain) DO UPDATE SET revision=revision+1, model=excluded.model""",
                (key,json.dumps(model,allow_nan=False,separators=(',',':'))))
        return model

    def grasp_policy(self, key):
        _, model = self._load_model(key, 'so101_grasp_networks')
        return grasp_network.snapshot(model or grasp_network.blank())

    def learn_grasp(self, key, example):
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("""SELECT m.model FROM brains b LEFT JOIN so101_grasp_networks m
                ON b.id=m.brain WHERE b.id=? AND b.deleted=0""", (key,)).fetchone()
            if row is None:
                raise ValueError('Ce cerveau a été supprimé.')
            current = json.loads(row[0]) if row[0] else grasp_network.blank()
            model = grasp_network.learn(current, example)
            db.execute("""INSERT INTO so101_grasp_networks VALUES (?,1,?)
                ON CONFLICT(brain) DO UPDATE SET revision=revision+1, model=excluded.model""",
                (key,json.dumps(model,allow_nan=False,separators=(',',':'))))
        return grasp_network.snapshot(model)

    def load_body(self, key):
        return self._load_model(key, 'so101_body_models')

    def load_vision(self, key):
        return self._load_model(key, 'so101_vision_models')

    def load_predictive(self, key):
        return self._load_model(key, 'so101_predictive_models')

    def _load_model(self, key, table):
        with self.rooms.db() as db:
            row = db.execute(f'''SELECT m.revision, m.model FROM brains b
                LEFT JOIN {table} m ON m.brain=b.id
                WHERE b.id=? AND b.deleted=0''', (key,)).fetchone()
        if row is None:
            raise ValueError('Ce cerveau a été supprimé.')
        if row['revision'] is None:
            return 0, None
        return row['revision'], json.loads(row['model'])

    def save_body(self, key, expected_revision, model):
        return self._save_model(key, expected_revision, model, 'so101_body_models')

    def save_vision(self, key, expected_revision, model):
        return self._save_model(key, expected_revision, model, 'so101_vision_models')

    def save_predictive(self, key, expected_revision, model):
        return self._save_model(key, expected_revision, model, 'so101_predictive_models')

    def learn_predictive(self, key, transitions):
        """Merge a completed training batch against the latest brain revision."""
        from entrainement import visual_dynamics
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('''SELECT model FROM so101_predictive_models m
                JOIN brains b ON m.brain=b.id WHERE b.id=? AND b.deleted=0''',(key,)).fetchone()
            if row is None:return None
            updated=visual_dynamics.update_transitions(json.loads(row['model']),transitions)
            if updated is None:return None
            payload=json.dumps(updated,separators=(',',':'),allow_nan=False)
            db.execute('UPDATE so101_predictive_models SET revision=revision+1, model=? WHERE brain=?',(payload,key))
            return visual_dynamics.snapshot(updated)

    def _save_model(self, key, expected_revision, model, table):
        payload = json.dumps(model, separators=(',', ':'), allow_nan=False)
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM brains WHERE id=? AND deleted=0', (key,)).fetchone():
                raise ValueError('Ce cerveau a été supprimé.')
            if expected_revision == 0:
                change = db.execute(f'INSERT OR IGNORE INTO {table} VALUES (?,1,?)',
                                    (key, payload))
            else:
                change = db.execute(f'''UPDATE {table} SET revision=revision+1, model=?
                    WHERE brain=? AND revision=?''', (payload, key, expected_revision))
            if change.rowcount != 1:
                raise ValueError('Une autre fenêtre a entraîné ce cerveau. Relance la séance pour reprendre sa progression.')
        return expected_revision + 1

    def path(self, key):
        if key == 'original':
            return self.original
        return self.original.parent / 'Cerveaux' / UUID(key).hex / 'actions.json'

    def _session_connection(self, key):
        # A separate rollback-journal database allows shared readers and an
        # exclusive deletion lock, including across two open copies of Hangar.
        folder = self.original.parent / 'Cerveaux' / '.sessions'
        folder.mkdir(parents=True, exist_ok=True)
        filename = 'original' if key == 'original' else UUID(key).hex
        return sqlite3.connect(folder / filename, timeout=0)

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

    def open(self, key):
        session = self._session_connection(key)
        try:
            session.execute('BEGIN')
            session.execute('SELECT count(*) FROM sqlite_master').fetchone()
            if key not in self.profiles():
                raise ValueError('Ce cerveau a été supprimé.')
            path = self.path(key)
            store = LessonStore(path)
            history = self.rooms if key == 'original' else History(path.with_suffix('.sqlite3'), store.items, include_builtin=False)
        except Exception:
            session.close()
            raise
        self.close()
        self.session = session
        return store, history

    def _name(self, db, name, key):
        name=name.strip()
        if not 1<=len(name)<=60:raise ValueError('Choisis un nom de 1 à 60 caractères.')
        if any(row[0].casefold()==name.casefold() for row in db.execute(
                'SELECT name FROM brains WHERE deleted=0 AND id<>?',(key,))):
            raise ValueError('Ce nom de cerveau est déjà utilisé.')
        return name

    def create(self, name):
        key=uuid4().hex
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO brains(id,name) VALUES (?,?)',(key,self._name(db,name,key)))
        return key

    def rename(self,key,name):
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            name=self._name(db,name,key)
            if not db.execute('UPDATE brains SET name=? WHERE id=? AND deleted=0',(name,key)).rowcount:
                raise ValueError('Ce cerveau a été supprimé.')
        return name

    def delete(self, key):
        with closing(self._session_connection(key)) as guard, self.rooms.db() as db:
            try:
                guard.execute('BEGIN EXCLUSIVE')
            except sqlite3.OperationalError as error:
                if error.sqlite_errorcode not in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED):raise
                raise ValueError('Ce cerveau est ouvert dans une autre fenêtre de Hangar.') from error
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('UPDATE brains SET deleted=1 WHERE id=? AND deleted=0',(key,)).rowcount:
                raise ValueError('Ce cerveau a déjà été supprimé.')
            if key == 'original':
                # The same database also owns the room layouts and the catalog.
                db.execute('DELETE FROM actions')
            if not db.execute('SELECT 1 FROM brains WHERE deleted=0 LIMIT 1').fetchone():
                raise ValueError('Sélectionne un cerveau de remplacement.')

    def clean_deleted(self):
        # Complete file cleanup even if Hangar quit after committing a deletion.
        with self.rooms.db() as db:
            db.execute('BEGIN IMMEDIATE')
            for (key,) in db.execute('SELECT id FROM brains WHERE deleted=1').fetchall():
                path = self.path(key)
                if key == 'original':
                    path.unlink(missing_ok=True)
                elif path.parent.exists():
                    shutil.rmtree(path.parent)
                db.execute('DELETE FROM brains WHERE id=?',(key,))
