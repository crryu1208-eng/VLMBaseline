"""The worker: runs the after-mission flows on the computer with the GPU and the container, for a field server
elsewhere (stage 12; the server runs with --flow-worker, demo/flowjobs.py).

Every few seconds it calls the server with the flows it can run (its cfg.json folder: candidate, base, the steps as
pipeline.json says, the end of the log) and how its job goes. A job the leader started comes with the leader's object
decisions (written where the flow reads them, <maps>/checks/<candidate>.json) and the published versions (marked, so
a published name is never built again here either). The base version's package, if this computer lacks it, is
fetched from the server as a device fetches a version (device/maps.py). The flow runs as on the server
(`python -m vlmbaseline.maps.pipeline run <cfg>`); a stop from the server ends it (SIGTERM: the step, in the container
too). A candidate made is sent back as a package upload (resumable; unchanged files are not sent again) and the job
reported done.

    python -m vlmbaseline.maps.worker --server http://<server>:8765 --token <worker token> --flows <cfg folder>
        [--maps <packages folder>] [--name gpu1]

The cfg files' paths are this computer's; their "maps" folder is where the candidate is built (the --maps default).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

from vlmbaseline.maps.pipeline import REPO, progress


def _sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def package_manifest(pkg):
    """A package folder as an upload manifest (sessions/upload.py's form): every file with size and hash."""
    pkg = Path(pkg)
    files = {str(f.relative_to(pkg)): {"size": f.stat().st_size, "sha256": _sha(f)}
             for f in sorted(pkg.rglob("*")) if f.is_file()}
    return {"session_id": pkg.name, "schema_version": 1, "files": files}


class Worker:
    def __init__(self, server, token, flows, maps=None, name=None, post=None, log=print):
        from vlmbaseline.device.device import Http
        self.server, self.token, self.flows_dir = server.rstrip("/"), token, Path(flows)
        self.name = name or token
        self.http = Http(self.server, timeout=30)
        self.post = post or self.http.post
        self.maps = Path(maps) if maps else None
        self.log = log
        self.job = None  # {job_id, candidate, cfg, proc, log, state, exit}

    # ------------------------------------------------------------ what it can run
    def cfgs(self):
        out = []
        for f in sorted(self.flows_dir.glob("*.json")):
            try:
                c = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(c, dict) and c.get("candidate") and "work" in c:
                out.append((f, c))
        return out

    def flows(self):
        out = []
        for f, c in self.cfgs():
            try:
                st = json.loads((Path(c["work"]) / "pipeline.json").read_text())
            except (OSError, ValueError):
                st = {"steps": {}}
            j = self.job if self.job and self.job["candidate"] == c["candidate"] else None
            tail = []
            if j and Path(j["log"]).exists():
                tail = Path(j["log"]).read_text(errors="replace").splitlines()[-12:]
            out.append({"candidate": c["candidate"], "scene": c.get("scene"), "base": c.get("base"), "cfg": f.name,
                        "steps": progress(c, st), "log": tail})
        return out

    # ------------------------------------------------------------ one call
    def once(self):
        """One round with the server: report, then do what the answer says. The answer."""
        j = self.job
        if j and j["state"] == "running" and j["proc"].poll() is not None:
            self.finish()
        body = {"token": self.token, "user": self.name, "worker": self.name, "flows": self.flows()}
        if self.job:
            body["job"] = {k: self.job[k] for k in ("job_id", "state", "exit")}
        r = self.post("/api/maps/flow/worker", body)
        if self.job and self.job["state"] != "running":
            self.job = None  # its end is reported
        if r.get("stop") and self.job and r["stop"] == self.job["job_id"]:
            self.log(f"멈춤 요청: {self.job['candidate']}")
            self.job["proc"].send_signal(signal.SIGTERM)
        if r.get("start") and self.job is None:
            self.begin(r["start"])
        return r

    def begin(self, s):
        cand = s["candidate"]
        found = next(((f, c) for f, c in self.cfgs() if c["candidate"] == cand), None)
        if found is None:  # (announced a moment ago, gone now)
            self.job = {"job_id": s["job_id"], "candidate": cand, "state": "failed", "exit": 2, "log": ""}
            return
        f, c = found
        maps = Path(c.get("maps") or self.maps)
        for v in s.get("published") or []:  # a published name is not built again here either
            (maps / "published").mkdir(parents=True, exist_ok=True)
            (maps / "published" / v).touch()
        (maps / "checks").mkdir(parents=True, exist_ok=True)
        (maps / "checks" / f"{cand}.json").write_text(json.dumps(s.get("checks") or {"decisions": []},
                                                                 ensure_ascii=False))
        log = Path(c["work"]) / "logs" / f"flow_{time.strftime('%Y%m%d_%H%M%S')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        if c.get("base") and not (maps / c["base"] / "manifest.json").exists():
            from vlmbaseline.device.maps import MapCache
            self.log(f"기준 판 {c['base']}을 서버에서 받습니다")
            got = MapCache(maps, self.http).fetch(c["base"])
            if got["status"] != "ok":
                log.write_text(f"기준 판 {c['base']}을 받지 못했습니다: {got}\n")
                self.job = {"job_id": s["job_id"], "candidate": cand, "state": "failed", "exit": 2, "log": str(log)}
                return
        fh = open(log, "w")
        proc = subprocess.Popen([sys.executable, "-m", "vlmbaseline.maps.pipeline", "run", str(f)], cwd=REPO,
                                stdout=fh, stderr=subprocess.STDOUT)
        fh.close()
        self.job = {"job_id": s["job_id"], "candidate": cand, "cfg": c, "proc": proc, "log": str(log),
                    "state": "running", "exit": None, "maps": maps}
        self.log(f"흐름 시작: {cand} ({f.name})")

    def finish(self):
        """The flow ended: a made candidate is sent to the server; the job's end is what is reported next."""
        from vlmbaseline.sessions.upload import upload
        j = self.job
        rc = j["proc"].returncode
        st = json.loads((Path(j["cfg"]["work"]) / "pipeline.json").read_text()) if (
            Path(j["cfg"]["work"]) / "pipeline.json").exists() else {"steps": {}}
        stopped = any(r.get("state") == "stopped" for r in st["steps"].values())
        state, ex = ("stopped" if stopped else "failed" if rc else "done"), rc
        pkg = j["maps"] / j["candidate"]
        if state == "done" and (pkg / "manifest.json").exists():
            with open(j["log"], "a") as fh:
                fh.write("판 꾸러미를 서버로 보냅니다\n")
            try:
                r = upload(pkg, self.server, self.token, package_manifest(pkg), log=lambda s: None,
                           at="/api/maps/upload")
            except OSError as e:  # the network: tried again next round (what came stays on the server)
                with open(j["log"], "a") as fh:
                    fh.write(f"보내다 끊김: {e}\n")
                return
            with open(j["log"], "a") as fh:
                fh.write(f"보냄: {json.dumps(r, ensure_ascii=False)[:300]}\n")
            if r.get("status") != "ok":
                state, ex = "failed", 3
        j["state"], j["exit"] = state, ex  # (only now: the next report carries the end)
        self.log(f"흐름 끝: {j['candidate']} {state} (exit {ex})")

    def forever(self, every=3.0):
        while True:
            try:
                self.once()
            except ConnectionError as e:  # the field network dropped: the flow goes on, the report waits
                self.log(f"서버에 닿지 않음: {e}")
            time.sleep(every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--flows", required=True, help="folder of this computer's flow cfg.json")
    ap.add_argument("--maps", help="packages folder (default: each cfg's maps)")
    ap.add_argument("--name")
    ap.add_argument("--every", type=float, default=3.0)
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    Worker(a.server, a.token, a.flows, a.maps, a.name).forever(a.every)


if __name__ == "__main__":
    main()
