"""A session bundle uploaded after a mission and carried on where it stopped (design 4.1, 4.3 'uploads', 7).

The device sends the manifest (every file with its size and SHA-256), then each file in pieces at the offset the server
has committed; a piece at another offset is answered with the committed one (409) and nothing is written. A file is
done when it is whole and its hash matches; a wrong hash throws the file away (sent again from 0). When every file is
done the bundle is stored, and judged per task (bundle.py): stored and usable are separate answers.
A later manifest of the same session (the bag added after the keyframes: the design's advice is to send the bag only
for sessions taken into a rebuild) is a new revision of the same upload; files already done stay done.

Server side: Sessions (the demo server's /api/sessions). Client:

    python -m vlmbaseline.sessions.upload <session dir> --server http://<server>:8765 --token <token> [--no-bag]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from vlmbaseline.sessions.bundle import MAP_DIRS, validate_bundle

SCHEMA_VERSION = 1
CHUNK = 8 << 20
OBS_FILES = ("frames.jsonl", "trajectory_nodes.csv", "camera_calib.json", "agent_frames.json")
MAP_FILES = ("mesh.ply", "dsg_with_mesh.json", "dsg.json")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def make_manifest(session, user, device="d435i", map_version=None, bag=True):
    """The manifest of a session folder: the files the tasks use (bundle.py), with sizes and hashes."""
    p = Path(session)
    files = []
    obs = p / "observations"
    files += [obs / f for f in OBS_FILES if (obs / f).is_file()]
    for d in ("rgb", "depth"):
        if (obs / d).is_dir():
            files += sorted(x for x in (obs / d).iterdir() if x.is_file())
    md = next((d for d in MAP_DIRS if (p / d / "hydra/backend/mesh.ply").is_file()), None)
    if md is not None:
        files += [p / md / "hydra/backend" / f for f in MAP_FILES if (p / md / "hydra/backend" / f).is_file()]
    if bag and (p / "bag").is_dir():
        files += sorted(x for x in (p / "bag").iterdir() if x.is_file())
    t = []
    if (obs / "frames.jsonl").is_file():
        with open(obs / "frames.jsonl") as f:
            t = [int(json.loads(line)["timestamp_ns"]) for line in f if line.strip()]
    return {"schema_version": SCHEMA_VERSION, "session_id": p.name, "user": user, "sensor_profile": device,
            "map_version": map_version, "start_ns": min(t) if t else None, "end_ns": max(t) if t else None,
            "files": {str(f.relative_to(p)): {"size": f.stat().st_size, "sha256": sha256(f)} for f in files}}


def _safe(rel):
    q = Path(rel)
    return not q.is_absolute() and ".." not in q.parts and rel == q.as_posix()


class Sessions:
    """The server's uploads: rows in the team's SQLite file (store.py), files under root/<user>/<session>/."""

    def __init__(self, store, root):
        self.store, self.root = store, Path(root)
        self.lock = threading.Lock()  # one writer of the upload rows (pieces of one file come in order anyway)

    def begin(self, user, manifest):
        """A new upload, or the next revision of this user's upload of the same session. The files still to send,
        each with the offset to go on from."""
        sid = str(manifest.get("session_id") or "")
        if not sid or not _safe(sid) or "/" in sid or manifest.get("schema_version") != SCHEMA_VERSION:
            return {"status": "rejected", "reason": "session_id / schema_version"}
        files = manifest.get("files") or {}
        if not all(_safe(f) and isinstance(m.get("size"), int) and len(str(m.get("sha256"))) == 64
                   for f, m in files.items()):
            return {"status": "rejected", "reason": "files: a path outside the session or no size / sha256"}
        with self.lock, self.store.tx() as db:
            row = db.execute("SELECT * FROM uploads WHERE user=? AND session_id=?", (user, sid)).fetchone()
            if row is None:
                uid = f"u{hashlib.sha256(f'{user}/{sid}/{time.time()}'.encode()).hexdigest()[:10]}"
                db.execute("INSERT INTO uploads VALUES (?,?,?,?,?,?,?,?)",
                           (uid, user, sid, 1, json.dumps(manifest), "receiving", None, time.time()))
                rev = 1
            else:
                uid, rev = row["upload_id"], row["manifest_revision"]
                if json.loads(row["manifest"]) != manifest:
                    rev += 1  # more files (the bag after the keyframes) or files changed
                    db.execute("UPDATE uploads SET manifest_revision=?, manifest=?, state='receiving', validation=NULL, "
                               "t=? WHERE upload_id=?", (rev, json.dumps(manifest), time.time(), uid))
            for f, m in files.items():
                old = db.execute("SELECT * FROM upload_files WHERE upload_id=? AND path=?", (uid, f)).fetchone()
                if old is None or old["size"] != m["size"] or old["sha256"] != m["sha256"]:
                    db.execute("INSERT OR REPLACE INTO upload_files VALUES (?,?,?,?,?,?)",
                               (uid, f, m["size"], m["sha256"], 0, 0))
            db.execute(f"DELETE FROM upload_files WHERE upload_id=? AND path NOT IN ({','.join('?' * len(files))})",
                       (uid, *files)) if files else None
            todo = db.execute("SELECT path, committed, size FROM upload_files WHERE upload_id=? AND done=0 ORDER BY path",
                              (uid,)).fetchall()
        return {"status": "ok", "upload_id": uid, "manifest_revision": rev,
                "files": [{"path": r["path"], "committed": r["committed"], "size": r["size"]} for r in todo]}

    def _row(self, user, uid):
        r = self.store.one("SELECT * FROM uploads WHERE upload_id=?", (uid,))
        if r is None or r["user"] != user:
            raise PermissionError("내 업로드가 아닙니다")
        return r

    def dir(self, r):
        return self.root / r["user"] / r["session_id"]

    def put(self, user, uid, path, offset, data):
        """One piece of a file at offset. {'status': 'ok', 'committed', 'done'} / 'conflict' (another offset: the
        committed one is in the answer) / 'bad_hash' (the whole file did not match: send it again from 0)."""
        r = self._row(user, uid)
        with self.lock:
            f = self.store.one("SELECT * FROM upload_files WHERE upload_id=? AND path=?", (uid, path))
            if f is None:
                return {"status": "rejected", "reason": f"not in the manifest: {path}"}
            if f["done"]:
                return {"status": "ok", "committed": f["size"], "done": True}
            if offset != f["committed"]:
                return {"status": "conflict", "committed": f["committed"]}
            if offset + len(data) > f["size"]:
                return {"status": "rejected", "reason": "past the end of the file"}
            dst = self.dir(r) / path
            part = dst.with_name(dst.name + ".part")
            part.parent.mkdir(parents=True, exist_ok=True)
            with open(part, "r+b" if part.exists() else "wb") as fh:
                fh.seek(offset)
                fh.truncate()
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())  # on disk before the offset is committed
            committed, done = offset + len(data), False
            if committed == f["size"]:
                if sha256(part) != f["sha256"]:
                    part.unlink()
                    committed = 0
                    with self.store.tx() as db:
                        db.execute("UPDATE upload_files SET committed=0 WHERE upload_id=? AND path=?", (uid, path))
                    return {"status": "bad_hash", "committed": 0}
                os.replace(part, dst)
                done = True
            with self.store.tx() as db:
                db.execute("UPDATE upload_files SET committed=?, done=? WHERE upload_id=? AND path=?",
                           (committed, int(done), uid, path))
        return {"status": "ok", "committed": committed, "done": done}

    def done(self, user, uid):
        """Every file whole: stored; then judged per task (bundle.py). Answers both, apart."""
        r = self._row(user, uid)
        left = self.store.all("SELECT path FROM upload_files WHERE upload_id=? AND done=0", (uid,))
        if left:
            return {"status": "incomplete", "stored": False, "missing": [x["path"] for x in left[:20]],
                    "n_missing": len(left)}
        d = self.dir(r)
        (d / "manifest.json").write_text(r["manifest"])
        v = validate_bundle(d)
        with self.store.tx() as db:
            db.execute("UPDATE uploads SET state='stored', validation=?, t=? WHERE upload_id=?",
                       (json.dumps(v, ensure_ascii=False), time.time(), uid))
        return {"status": "ok", "stored": True, "manifest_revision": r["manifest_revision"], "tasks": v["tasks"],
                "calibrations": v["calibrations"], **({"split": v["split"]} if "split" in v else {})}

    def list(self, user=None):
        rows = self.store.all("SELECT upload_id, user, session_id, manifest_revision, state, validation, t FROM uploads "
                              "WHERE ? IS NULL OR user=? ORDER BY t", (user, user))
        return [{**{k: r[k] for k in ("upload_id", "user", "session_id", "manifest_revision", "state", "t")},
                 "tasks": (json.loads(r["validation"]) or {}).get("tasks") if r["validation"] else None} for r in rows]


# ------------------------------------------------------------ client
def _req(method, url, body=None, data=None, timeout=60):
    hdr = {"Content-Type": "application/json" if data is None else "application/octet-stream"}
    req = urllib.request.Request(url, data=data if data is not None else (json.dumps(body).encode() if body else None),
                                 headers=hdr, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def upload(session, server, token, manifest=None, chunk=CHUNK, log=print, at="/api/sessions"):
    """Send a session (manifest made here unless given); run again after a cut and it goes on. The final answer.
    at: where (a worker's map package: /api/maps/upload, the same protocol)."""
    man = manifest or make_manifest(session, None)
    b = _req("POST", f"{server}{at}", {"token": token, "manifest": man})
    if b.get("status") != "ok":
        return b
    uid = b["upload_id"]
    for f in b["files"]:
        off, size = f["committed"], f["size"]
        with open(Path(session) / f["path"], "rb") as fh:
            while off < size:
                fh.seek(off)
                q = urllib.parse.urlencode({"token": token, "path": f["path"], "offset": off})
                r = _req("PUT", f"{server}{at}/{uid}?{q}", data=fh.read(chunk))
                if r.get("status") in ("ok", "conflict", "bad_hash"):
                    off = r["committed"] if not r.get("done") else size
                else:
                    return r
        log(f"{f['path']}: {size} B")
    return _req("POST", f"{server}{at}/{uid}/done", {"token": token})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--user")
    ap.add_argument("--map-version")
    ap.add_argument("--no-bag", action="store_true", help="keyframes, poses and mesh first; the bag later if wanted")
    a = ap.parse_args()
    man = make_manifest(a.session, a.user, map_version=a.map_version, bag=not a.no_bag)
    print(f"{len(man['files'])} files, {sum(m['size'] for m in man['files'].values()) / 1e6:.0f} MB")
    try:
        r = upload(a.session, a.server.rstrip("/"), a.token, man, log=lambda s: None)
    except (OSError, urllib.error.URLError) as e:  # the link or the server dropped: what is committed stays
        raise SystemExit(f"연결이 끊겼습니다({type(e).__name__}). 다시 실행하면 받은 곳부터 이어서 보냅니다.")
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
