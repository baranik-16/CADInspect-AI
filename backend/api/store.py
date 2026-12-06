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
        self.execute("UPDATE runs SET status='failed', stage='interrupted', error='Server stopped before completion; submit a new run', updated_at=? WHERE status IN ('queued','running')", (now(),))

    def set_stage(self, run_id, stage):
        self.execute("UPDATE runs SET status='running', stage=?, updated_at=? WHERE id=?", (stage, now(), run_id))

    def complete(self, run_id, summary, images):
        with self.connect() as db:
            db.executemany('INSERT INTO images VALUES (?,?,?,?,?,?)', [(run_id, i, encode(report), encode(geometry), encode(trace), encode(graph)) for i,report,geometry,trace,graph in images])
            db.execute("UPDATE runs SET status='completed', stage='completed', summary=?, updated_at=? WHERE id=?", (encode(summary), now(), run_id))

    def fail(self, run_id, error):
        self.execute("UPDATE runs SET status='failed', stage='failed', error=?, updated_at=? WHERE id=?", (error, now(), run_id))

    def datasets(self):
        rows = self.query('SELECT * FROM datasets ORDER BY created_at DESC')
        return [{**r,'inventory':json.loads(r['inventory'])} for r in rows]

    def runs(self, run_id=None):
        rows = self.query('SELECT * FROM runs WHERE id=?', (run_id,)) if run_id else self.query('SELECT * FROM runs ORDER BY created_at DESC LIMIT 200')
        return [{**r,'request':json.loads(r['request']),'summary':json.loads(r['summary']) if r['summary'] else None} for r in rows]

    def images(self, run_id, image_id=None):
        rows = self.query('SELECT * FROM images WHERE run_id=? AND id=?',(run_id,image_id)) if image_id else self.query('SELECT * FROM images WHERE run_id=? ORDER BY id',(run_id,))
        return [{**r,**{k:json.loads(r[k]) for k in ('report','geometry','trace','graph')}} for r in rows]
