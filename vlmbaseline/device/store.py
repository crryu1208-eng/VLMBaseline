"""The device's own SQLite file (device.sqlite, design 2.4): what it still has to send (the outbox) and the state to
come back to after a restart (the mission, the map's blocks, the last sync), written in one transaction so that a
restart finds them in step: a result is either queued with the mission state that made it, or neither is."""
from __future__ import annotations

import json
import pickle
import sqlite3
import threading
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS outbox (n INTEGER PRIMARY KEY AUTOINCREMENT, req_id TEXT UNIQUE, kind TEXT, body TEXT,
    done INTEGER DEFAULT 0, result TEXT);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v BLOB);
"""


class DeviceStore:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    @contextmanager
    def tx(self):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    def close(self):
        self.db.close()

    # ------------------------------------------------------------ outbox
    @staticmethod
    def enqueue(db, req_id, kind, body):
        """Queued once: the same req_id again (the same result made again after a restart) is not queued twice."""
        db.execute("INSERT OR IGNORE INTO outbox (req_id, kind, body) VALUES (?,?,?)",
                   (req_id, kind, json.dumps(body, ensure_ascii=False, default=str)))

    def pending(self, limit=100):
        with self.lock:
            rows = self.db.execute("SELECT req_id, kind, body FROM outbox WHERE done=0 ORDER BY n LIMIT ?",
                                   (limit,)).fetchall()
        return [{"req_id": r, "kind": k, "body": json.loads(b)} for r, k, b in rows]

    def mark_done(self, db, req_id, result):
        db.execute("UPDATE outbox SET done=1, result=? WHERE req_id=?",
                   (json.dumps(result, ensure_ascii=False, default=str), req_id))

    def sent(self, kind=None):
        """What was sent and the server's answer to each (oldest first)."""
        with self.lock:
            rows = self.db.execute("SELECT req_id, kind, body, result FROM outbox WHERE done=1 AND (? IS NULL OR kind=?) "
                                   "ORDER BY n", (kind, kind)).fetchall()
        return [{"req_id": r, "kind": k, "body": json.loads(b), "result": json.loads(x)} for r, k, b, x in rows]

    # ------------------------------------------------------------ state
    @staticmethod
    def put(db, k, blob):
        db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, blob))

    def get(self, k):
        with self.lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return None if row is None else row[0]


class Pickler(pickle.Pickler):
    """The mission and its Followers, without the map (scene objects, places, the index: the device has them) and the
    functions bound to the shared state (re-made on restore)."""

    def __init__(self, f, refs):
        super().__init__(f, protocol=pickle.HIGHEST_PROTOCOL)
        self.refs = refs

    def persistent_id(self, obj):
        r = self.refs.get(id(obj))
        if r is not None:
            return r
        if callable(obj) and "<locals>" in getattr(obj, "__qualname__", ""):
            return ("fn", obj.__qualname__)
        return None


class Unpickler(pickle.Unpickler):
    def __init__(self, f, back):
        super().__init__(f)
        self.back = back

    def persistent_load(self, pid):
        return None if pid[0] == "fn" else self.back[pid]
