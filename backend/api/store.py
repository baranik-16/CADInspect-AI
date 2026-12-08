"""Small SQLite repository; connections are local to individual operations."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)

class Store:
    def __init__(self, path: Path):
        self.path = path
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, inventory TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL REFERENCES datasets(id),
                    profile TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    request TEXT NOT NULL, error TEXT, summary TEXT
                );
                CREATE TABLE IF NOT EXISTS images (
                    run_id TEXT REFERENCES runs(id), id TEXT, report TEXT NOT NULL,
                    geometry TEXT, trace TEXT, graph TEXT, PRIMARY KEY(run_id,id)
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    image_id TEXT NOT NULL, stencil_id INTEGER NOT NULL,
                    decision TEXT NOT NULL, reviewer TEXT NOT NULL, note TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id,image_id) REFERENCES images(run_id,id)
                );
                CREATE TABLE IF NOT EXISTS run_progress (
                    run_id TEXT PRIMARY KEY REFERENCES runs(id), detail TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS review_scope ON reviews(run_id,image_id,stencil_id,id);
            ''')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def query(self, sql, values=()):
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, values)]

    def execute(self, sql, values=()):
        with self.connect() as db:
            cur = db.execute(sql, values)
            return cur.lastrowid

    def recover(self):
        with self.connect() as db:
            ids = [r['id'] for r in db.execute("SELECT id FROM runs WHERE status IN ('queued','running')")]
            stamp = now()
            for run_id in ids:
                self._update_progress(db, run_id, stamp, stage='interrupted')
            db.execute("UPDATE runs SET status='failed', stage='interrupted', error='Server stopped before completion; submit a new run', updated_at=? WHERE status IN ('queued','running')", (stamp,))

    def enqueue(self, run_id, dataset_id, profile, request, total_images):
        stamp = now()
        with self.connect() as db:
            db.execute('INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?)',
                       (run_id,dataset_id,profile,'queued','queued',stamp,stamp,encode(request),None,None))
            detail = {'stage':'queued','stage_started_at':stamp,'total_images':total_images,
                      'completed_images':0,'stage_seconds':{}}
            db.execute('INSERT INTO run_progress VALUES (?,?)',(run_id,encode(detail)))

    @staticmethod
    def _update_progress(db, run_id, stamp, *, stage=None, completed_images=None):
        row = db.execute('SELECT detail FROM run_progress WHERE run_id=?',(run_id,)).fetchone()
        if row is None:
            return
        details = json.loads(row['detail'])
        if stage is not None and stage!=details['stage']:
            duration = (datetime.fromisoformat(stamp)-datetime.fromisoformat(details['stage_started_at'])).total_seconds()
            details['stage_seconds'][details['stage']] = round(max(0.,duration),6)
            details['stage'] = stage
            details['stage_started_at'] = stamp
            details['completed_images'] = details['total_images'] if stage=='completed' else 0
        if completed_images is not None:
            details['completed_images'] = max(details['completed_images'], min(details['total_images'],completed_images))
        db.execute('UPDATE run_progress SET detail=? WHERE run_id=?',(encode(details),run_id))

    def set_stage(self, run_id, stage):
        with self.connect() as db:
            stamp = now()
            cur=db.execute("UPDATE runs SET status='running', stage=?, updated_at=? WHERE id=? AND status IN ('queued','running')",
                           (stage,stamp,run_id))
            if cur.rowcount:
                self._update_progress(db,run_id,stamp,stage=stage)

    def advance(self, run_id, completed_images):
        with self.connect() as db:
            stamp = now()
            cur=db.execute("UPDATE runs SET updated_at=? WHERE id=? AND status='running'",(stamp,run_id))
            if cur.rowcount:
                self._update_progress(db,run_id,stamp,completed_images=completed_images)

    def complete(self, run_id, summary, images):
        with self.connect() as db:
            db.executemany('INSERT INTO images VALUES (?,?,?,?,?,?)', [(run_id, i, encode(report), encode(geometry), encode(trace), encode(graph)) for i,report,geometry,trace,graph in images])
            stamp = now()
            db.execute("UPDATE runs SET status='completed', stage='completed', summary=?, updated_at=? WHERE id=?", (encode(summary), stamp, run_id))
            self._update_progress(db,run_id,stamp,stage='completed')

    def fail(self, run_id, error, *, stage='failed'):
        with self.connect() as db:
            stamp = now()
            cur = db.execute("UPDATE runs SET status='failed', stage=?, error=?, updated_at=? WHERE id=? AND status IN ('running','queued')",
                             (stage,error,stamp,run_id))
            if cur.rowcount:
                self._update_progress(db,run_id,stamp,stage=stage)

    def datasets(self, dataset_id=None):
        rows = self.query('SELECT * FROM datasets WHERE id=?',(dataset_id,)) if dataset_id else self.query('SELECT * FROM datasets ORDER BY created_at DESC')
        return [{**r,'inventory':json.loads(r['inventory'])} for r in rows]

    def runs(self, run_id=None):
        sql = 'SELECT runs.*, run_progress.detail AS progress FROM runs LEFT JOIN run_progress ON runs.id=run_progress.run_id'
        rows = self.query(sql+' WHERE runs.id=?', (run_id,)) if run_id else self.query(sql+' ORDER BY runs.created_at DESC LIMIT 200')
        return [{**r,'request':json.loads(r['request']),'summary':json.loads(r['summary']) if r['summary'] else None,
                 'progress':json.loads(r['progress']) if r['progress'] else None} for r in rows]

    def images(self, run_id, image_id=None):
        rows = self.query('SELECT * FROM images WHERE run_id=? AND id=?',(run_id,image_id)) if image_id else self.query('SELECT * FROM images WHERE run_id=? ORDER BY id',(run_id,))
        return [{**r,**{k:json.loads(r[k]) for k in ('report','geometry','trace','graph')}} for r in rows]
