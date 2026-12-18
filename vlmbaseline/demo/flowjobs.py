"""The after-mission flow on another computer (stage 12): the field server keeps the leader's page, the decisions and
the published versions; a worker on the computer with the GPU and the container (maps/worker.py) runs the flows.

The worker calls in every few seconds (POST /api/maps/flow/worker) with the flows it can run (their candidate, base
and steps as its pipeline.json says) and how its job goes; the answer gives it a job the leader started (with the
leader's object decisions and the published versions), or asks it to stop one. Every call is one round: nothing
waits on the worker, and a worker that stops calling is seen as gone (the page says so, a stop then ends the job
here). A finished candidate comes back as a package upload (PackageUploads, the session uploads' protocol: resumable,
per-file hashes), verified before it is a version on the server.

    flow_jobs (job_id, scene, candidate, by, t, state queued | running | done | failed | stopped, worker, stop, exit,
               t_seen)
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

from vlmbaseline.sessions.upload import Sessions

WORKER_SEEN_S = 30  # a worker not heard from for longer is gone


class FlowJobs:
    def __init__(self, store, maps, saved_checks, now=time.time):
        self.store, self.maps, self.saved_checks, self.now = store, Path(maps), saved_checks, now
        self.workers = {}  # name -> {"t", "user", "flows": [{candidate, scene, base, cfg, steps, log}]}
        self.lock = threading.Lock()
        with store.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS flow_jobs (job_id TEXT PRIMARY KEY, scene TEXT, candidate TEXT, "
                       "by TEXT, t REAL, state TEXT, worker TEXT, stop INTEGER DEFAULT 0, exit INTEGER, t_seen REAL)")

    # ------------------------------------------------------------ what the workers can run
    def flow(self, scene, ver):
        """(worker name, its flow) of a worker heard from lately that can make candidate ver of scene, or None."""
        for name, w in sorted(self.workers.items(), key=lambda kv: -kv[1]["t"]):
            if self.now() - w["t"] > WORKER_SEEN_S:
                continue
            for f in w["flows"]:
                if f.get("candidate") == ver and f.get("scene", scene) == scene:
                    return name, f
        return None

    def flows(self, scene):
        out, seen = [], set()
        for name, w in self.workers.items():
            for f in w["flows"]:
                if f.get("scene", scene) == scene and f.get("candidate") not in seen:
                    seen.add(f.get("candidate"))
                    out.append(dict(f, worker=name, worker_seen=round(self.now() - w["t"], 1)))
        return out

    def job(self, ver):
        return self.store.one("SELECT * FROM flow_jobs WHERE candidate=? ORDER BY t DESC LIMIT 1", (ver,))

    def busy(self, ver):
        j = self.job(ver)
        return j is not None and j["state"] in ("queued", "running")

    # ------------------------------------------------------------ the leader's page
    def start(self, scene, ver, user):
        w = self.flow(scene, ver)
        if w is None:
            return {"status": "rejected", "reason": "이 판의 흐름을 돌릴 작업자 컴퓨터가 연결되어 있지 않습니다"}
        with self.lock:
            if self.busy(ver):
                return {"status": "rejected", "reason": "이 판의 흐름이 이미 돌고 있습니다"}
            jid = f"j{int(self.now() * 1000)}"
            with self.store.tx() as db:
                db.execute("INSERT INTO flow_jobs (job_id, scene, candidate, by, t, state, worker, stop) "
                           "VALUES (?,?,?,?,?,?,?,0)", (jid, scene, ver, user, self.now(), "queued", w[0]))
        return {"status": "ok", "candidate": ver, "job_id": jid, "worker": w[0]}

    def stop(self, ver):
        j = self.job(ver)
        if j is None or j["state"] not in ("queued", "running"):
            return {"status": "rejected", "reason": "이 판의 흐름은 돌고 있지 않습니다"}
        w = self.workers.get(j["worker"])
        gone = w is None or self.now() - w["t"] > WORKER_SEEN_S
        with self.store.tx() as db:
            if j["state"] == "queued" or gone:  # not taken yet, or nobody left to tell: ended here
                db.execute("UPDATE flow_jobs SET state='stopped', stop=1 WHERE job_id=?", (j["job_id"],))
            else:
                db.execute("UPDATE flow_jobs SET stop=1 WHERE job_id=?", (j["job_id"],))
        return {"status": "ok", "candidate": ver, "job_id": j["job_id"]}

    def status(self, scene, ver):
        """What GET /api/maps/flow says of a candidate made by a worker."""
        w, j = self.flow(scene, ver), self.job(ver)
        if w is None and j is None:
            last = next((f for f in self.flows(scene) if f.get("candidate") == ver), None)
            if last is None:
                return {"exists": False}
            w = (last["worker"], last)
        f = w[1] if w else {}
        wk = self.workers.get(j["worker"] if j else w[0]) or {}
        seen = None if not wk else round(self.now() - wk["t"], 1)
        return {"exists": True, "cfg": f.get("cfg"), "worker": j["worker"] if j else w[0], "worker_seen": seen,
                "worker_gone": seen is None or seen > WORKER_SEEN_S,
                "running": bool(j and j["state"] in ("queued", "running")), "queued": bool(j and j["state"] == "queued"),
                "stopping": bool(j and j["stop"] and j["state"] == "running"),
                "started_by": j and j["by"], "started_t": j and j["t"], "exit": j and j["exit"],
                "steps": f.get("steps") or [], "log": f.get("log") or []}

    # ------------------------------------------------------------ the worker's call
    def call(self, user, req):
        """POST /api/maps/flow/worker {worker, flows, job: {job_id, state, exit}}: what it can run and how its job
        goes; the answer: {start: {job_id, candidate, checks, published}} | {stop: job_id} | nothing to do."""
        name = str(req.get("worker") or user)[:40]
        flows = [f for f in req.get("flows") or [] if isinstance(f, dict) and f.get("candidate")]
        self.workers[name] = {"t": self.now(), "user": user, "flows": flows}
        j = req.get("job") or {}
        if j.get("job_id"):
            row = self.store.one("SELECT * FROM flow_jobs WHERE job_id=? AND worker=?", (j["job_id"], name))
            if row is not None and row["state"] in ("queued", "running"):
                st = j.get("state") if j.get("state") in ("running", "done", "failed", "stopped") else "running"
                with self.store.tx() as db:
                    db.execute("UPDATE flow_jobs SET state=?, exit=?, t_seen=? WHERE job_id=?",
                               (st, j.get("exit"), self.now(), j["job_id"]))
                if row["stop"] and st == "running":
                    return {"status": "ok", "stop": j["job_id"]}
                return {"status": "ok"}
        if j.get("job_id"):
            return {"status": "ok"}  # a job of ours it still reports, ended here: nothing more
        with self.lock:
            q = self.store.one("SELECT * FROM flow_jobs WHERE worker=? AND state='queued' ORDER BY t LIMIT 1", (name,))
            if q is None:
                return {"status": "ok"}
            with self.store.tx() as db:
                db.execute("UPDATE flow_jobs SET state='running', t_seen=? WHERE job_id=?", (self.now(), q["job_id"]))
        pub = sorted(p.name for p in (self.maps / "published").glob("*")) if (self.maps / "published").is_dir() else []
        return {"status": "ok", "start": {"job_id": q["job_id"], "candidate": q["candidate"],
                                          "checks": {"map_version": q["candidate"],
                                                     "decisions": self.saved_checks(q["candidate"])},
                                          "published": pub}}


class PackageUploads(Sessions):
    """A worker's finished candidate, sent like a session bundle (manifest of files with size and SHA-256, pieces at
    the committed offset, carried on after a cut), received under <maps>/.incoming/<worker>/<version>/. When every
    file is there, the package is verified (maps/package.py) and becomes <maps>/<version>; a published version is
    never replaced, an earlier candidate of the same name is."""

    def __init__(self, store, maps, on_version=None):
        super().__init__(store, Path(maps) / ".incoming")
        self.maps, self.on_version = Path(maps), on_version

    def begin(self, user, manifest):
        ver = str(manifest.get("session_id") or "")
        if (self.maps / "published" / ver).exists():
            return {"status": "rejected", "reason": f"이미 발행한 판입니다: {ver}"}
        return super().begin(user, manifest)

    def done(self, user, uid):
        from vlmbaseline.maps.package import verify
        r = self._row(user, uid)
        left = self.store.all("SELECT path FROM upload_files WHERE upload_id=? AND done=0", (uid,))
        if left:
            return {"status": "incomplete", "missing": [x["path"] for x in left[:20]], "n_missing": len(left)}
        d, ver = self.dir(r), r["session_id"]
        bad = verify(d)
        if bad:
            return {"status": "rejected", "reason": "꾸러미 검증 실패", "problems": bad[:5]}
        if (self.maps / "published" / ver).exists():
            return {"status": "rejected", "reason": f"이미 발행한 판입니다: {ver}"}
        dst = self.maps / ver
        tmp = self.maps / f".{ver}.new"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(d, tmp, copy_function=os.link)  # (linked: the received copy stays for a next upload of
        # this candidate, which then sends only what changed)
        if dst.exists():
            old = self.maps / f".{ver}.old"
            shutil.rmtree(old, ignore_errors=True)
            os.replace(dst, old)
            os.replace(tmp, dst)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.replace(tmp, dst)
        with self.store.tx() as db:
            db.execute("UPDATE uploads SET state='stored', t=? WHERE upload_id=?", (time.time(), uid))
        if self.on_version:
            self.on_version(ver)
        return {"status": "ok", "map_version": ver, "files": len(json.loads(r["manifest"])["files"])}
