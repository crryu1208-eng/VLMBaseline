"""One SQLite file for what the team shares (design 3rd draft 4.3): events, requests, users and devices, assignments,
task progress / observations / facts, the rally point. Standard library only.

Everything a request changes is written in one transaction together with the request's response, so a request sent
again after the server stopped between the commit and the reply gets the same response and changes nothing (6.10):

    with store.once(req_id, body) as r:      # r.done: an earlier answer (r.response) or a conflict (r.conflict)
        if not r.done:
            ... r.db.execute(...)             # writes of this request
            r.response = {...}                # kept with them

A single writer: every write takes the store's lock; reads see the last commit.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE, scene TEXT,
    map_version TEXT, kind TEXT, by TEXT, t REAL, payload TEXT);
CREATE TABLE IF NOT EXISTS requests (req_id TEXT PRIMARY KEY, body_hash TEXT, response TEXT, t REAL);
CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, role TEXT, token TEXT UNIQUE, join_key TEXT, link_code TEXT,
    joined_t REAL, left_t REAL, heartbeat_t REAL);
CREATE TABLE IF NOT EXISTS devices (user TEXT PRIMARY KEY, device_gen INTEGER, device TEXT, linked_t REAL,
    pose TEXT, pose_seq INTEGER, pose_t_obs REAL, pose_recv_t REAL, map_version TEXT, localized INTEGER,
    uncertain INTEGER);
CREATE TABLE IF NOT EXISTS assignments (assignment_id TEXT PRIMARY KEY, revision INTEGER, owner TEXT, mission_id TEXT,
    kind TEXT, target_id TEXT, scene TEXT, map_version TEXT, expires_at REAL, status TEXT, t REAL);
CREATE TABLE IF NOT EXISTS task_progress (id INTEGER PRIMARY KEY AUTOINCREMENT, assignment_id TEXT, revision INTEGER,
    target_id TEXT, result TEXT, text TEXT, by TEXT, t REAL, obs_id INTEGER);
CREATE TABLE IF NOT EXISTS observations (obs_id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE, observer TEXT,
    device_gen INTEGER, scene TEXT, map_version TEXT, target_id TEXT, result TEXT, text TEXT, t_obs REAL, t_recv REAL,
    assignment_id TEXT, assignment_revision INTEGER, mission_id TEXT, applied INTEGER, why TEXT);
CREATE TABLE IF NOT EXISTS facts (scene TEXT, target_id TEXT, state TEXT, evidence TEXT, t REAL,
    PRIMARY KEY (scene, target_id));
CREATE TABLE IF NOT EXISTS publication (activation_id INTEGER PRIMARY KEY AUTOINCREMENT, scene TEXT, map_version TEXT,
    base_activation_id INTEGER, kind TEXT, cutoff_seq INTEGER, by TEXT, t REAL);
CREATE TABLE IF NOT EXISTS active_maps (user TEXT, scene TEXT, device_gen INTEGER, map_version TEXT, t REAL,
    PRIMARY KEY (user, scene));
CREATE TABLE IF NOT EXISTS rally (scene TEXT PRIMARY KEY, area_id INTEGER, name TEXT, anchor TEXT, map_version TEXT,
    revision INTEGER, by TEXT, t REAL);
CREATE TABLE IF NOT EXISTS uploads (upload_id TEXT PRIMARY KEY, user TEXT, session_id TEXT, manifest_revision INTEGER,
    manifest TEXT, state TEXT, validation TEXT, t REAL, UNIQUE (user, session_id));
CREATE TABLE IF NOT EXISTS object_checks (check_id INTEGER PRIMARY KEY AUTOINCREMENT, scene TEXT, map_version TEXT,
    symbol TEXT, decision TEXT, label TEXT, by TEXT, t REAL);
CREATE TABLE IF NOT EXISTS check_log (id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL, scene TEXT, map_version TEXT,
    symbol TEXT, kind TEXT, decision TEXT, label TEXT, user TEXT, page TEXT, req_id TEXT, status TEXT, reason TEXT);
CREATE INDEX IF NOT EXISTS check_log_req ON check_log (req_id);
CREATE TABLE IF NOT EXISTS review_decisions (decision_id INTEGER PRIMARY KEY AUTOINCREMENT, scene TEXT, subject_id TEXT,
    symbol TEXT, map_version TEXT, scope TEXT, value TEXT, evidence_ids TEXT, evidence_xy TEXT, reviewer TEXT, t REAL);
CREATE TABLE IF NOT EXISTS identity_changes (scene TEXT, candidate_version TEXT, op TEXT, inputs TEXT, outputs TEXT,
    evidence TEXT);
CREATE TABLE IF NOT EXISTS upload_files (upload_id TEXT, path TEXT, size INTEGER, sha256 TEXT, committed INTEGER,
    done INTEGER, PRIMARY KEY (upload_id, path));
"""


def body_hash(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


class Once:
    def __init__(self, db):
        self.db, self.done, self.conflict, self.response = db, False, False, None


class Store:
    def __init__(self, path=":memory:"):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")  # a commit is on disk before the reply goes out
        self.db.executescript(SCHEMA)
        try:  # stage 6: the target as the report named it, when it was translated to the current version
            self.db.execute("ALTER TABLE observations ADD COLUMN ref TEXT")
        except sqlite3.OperationalError:
            pass
        self.lock = threading.RLock()
        self.depth = 0  # a tx() inside another (same thread, under the lock) is part of the outer one

    @contextmanager
    def tx(self):
        """One write transaction (BEGIN IMMEDIATE: the single writer); rolled back on any error."""
        with self.lock:
            if self.depth:
                self.depth += 1
                try:
                    yield self.db
                finally:
                    self.depth -= 1
                return
            self.db.execute("BEGIN IMMEDIATE")
            self.depth = 1
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            finally:
                self.depth = 0
            self.db.execute("COMMIT")

    @contextmanager
    def once(self, req_id, body):
        """A request applied at most once (6.10): same req_id and body = the earlier response, another body under the
        same req_id = conflict (nothing changes). Without req_id the request is just applied."""
        h = body_hash(body)
        with self.tx() as db:
            r = Once(db)
            if req_id:
                row = db.execute("SELECT body_hash, response FROM requests WHERE req_id=?", (req_id,)).fetchone()
                if row is not None:
                    r.done = True
                    if row["body_hash"] == h:
                        r.response = dict(json.loads(row["response"]), resent=True)
                    else:
                        r.conflict = True
                        r.response = {"status": "conflict", "reason": "같은 요청 번호로 다른 내용이 왔습니다"}
            yield r
            if req_id and not r.done:
                db.execute("INSERT INTO requests VALUES (?,?,?,?)",
                           (req_id, h, json.dumps(r.response, ensure_ascii=False, default=str), time.time()))

    # ------------------------------------------------------------ events
    def add_event(self, db, kind, by, scene=None, map_version="", event_id=None, t=None, **payload):
        """Inside a transaction: one shared event, its sequence number given by the database."""
        t = time.time() if t is None else t
        cur = db.execute("INSERT INTO events (event_id, scene, map_version, kind, by, t, payload) VALUES (?,?,?,?,?,?,?)",
                         (event_id, scene, map_version, kind, by, round(t, 2),
                          json.dumps(payload, ensure_ascii=False, default=str)))
        return {"seq": cur.lastrowid, "t": round(t, 2), "kind": kind, "by": by, **payload}

    def events(self, scene=None, after=0, limit=2000):
        with self.lock:
            rows = self.db.execute("SELECT * FROM events WHERE seq>? AND (? IS NULL OR scene=? OR scene IS NULL) "
                                   "ORDER BY seq LIMIT ?", (after, scene, scene, limit)).fetchall()
        return [{"seq": r["seq"], "t": r["t"], "kind": r["kind"], "by": r["by"], **json.loads(r["payload"])}
                for r in rows]

    def last_seq(self):
        with self.lock:
            return self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0]

    def one(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchone()

    def all(self, sql, args=()):
        with self.lock:
            return self.db.execute(sql, args).fetchall()
