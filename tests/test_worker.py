"""Stage 12: the after-mission flow on another computer. The server (--flow-worker) keeps the page, the decisions and
the versions; a worker (maps/worker.py) calls in, runs the flows the leader starts and sends the package back."""
import json
import time
from pathlib import Path

from tests.test_check import JPEG, decide, srv  # noqa: F401  (srv is a fixture)
from tests.test_maps import ALIGN, AUG, fake_db
from tests.test_multiuser import LAB, idx  # noqa: F401
from tests.test_team_http import call, join
from vlmbaseline.maps.package import build, verify
from vlmbaseline.maps.worker import Worker, package_manifest
from vlmbaseline.sessions.upload import upload


def _worker(base, tok, tmp_path, cand="lab_03-w"):
    flows = tmp_path / "wflows"
    flows.mkdir(exist_ok=True)
    (flows / "w.cfg.json").write_text(json.dumps({  # no session: judged, then nothing to align (fails fast)
        "candidate": cand, "scene": LAB, "work": str(tmp_path / "wwork"), "maps": str(tmp_path / "wmaps"),
        "reference": {"session": str(tmp_path / "ref")}, "sessions": [], "mounts": [[str(tmp_path), "/root/data"]]}))
    return Worker(base, tok, flows, name="gpu1", log=lambda s: None)


def test_a_worker_runs_the_flow_the_leader_starts(srv, tmp_path):
    d, base, root = srv
    d.flow_worker = True
    a, lead, wt = join(base, "A", "member"), join(base, "L", "leader"), join(base, "W", "worker")
    flow = f"/api/maps/flow?scene={LAB}&candidate=lab_03-w"
    assert call(base, flow)[1]["exists"] is False
    r = call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]
    assert r["status"] == "rejected" and "작업자" in r["reason"]  # no worker has called in
    w = _worker(base, wt, tmp_path)
    assert w.once() == {"api_version": 1, "status": "ok"}  # it says what it can run
    f = call(base, flow)[1]
    assert f["exists"] and f["worker"] == "gpu1" and not f["worker_gone"] and not f["running"]
    assert f["steps"][0] == {"name": "judge", "state": "todo", "where": None, "sec": None, "error": None, "t0": None}
    v = call(base, f"/api/maps/versions?scene={LAB}")[1]["versions"]
    assert v[0]["map_version"] == "lab_03-w" and v[0]["unbuilt"]
    # a member's call as a worker is refused
    assert "작업자" in call(base, "/api/maps/flow/worker", {"token": a, "worker": "x", "flows": []})[1]["reason"]
    # the leader decides on an object of a candidate and starts the flow: the worker gets both
    assert call(base, "/api/maps/flow", {"scene": LAB, "token": a, "candidate": "lab_03-w"})[1]["status"] == "rejected"
    r = call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]
    assert r["status"] == "ok" and r["worker"] == "gpu1"
    assert call(base, flow)[1]["queued"] is True
    assert call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]["status"] == "rejected"
    r = w.once()
    assert r["start"]["candidate"] == "lab_03-w" and w.job["state"] == "running"
    assert json.loads((tmp_path / "wmaps/checks/lab_03-w.json").read_text())["decisions"] == []
    for _ in range(300):  # the flow runs on the worker; each call reports
        w.once()
        if w.job is None:
            break
        time.sleep(0.1)
    f = call(base, flow)[1]
    assert not f["running"] and f["exit"] == 1 and f["started_by"] == "L"
    steps = {s["name"]: s["state"] for s in f["steps"]}
    assert steps["judge"] == "done" and steps["choose"] == "failed" and any("choose" in x for x in f["log"])
    # stopped before the worker took it: ended on the server
    assert call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]["status"] == "ok"
    r = call(base, "/api/maps/flow/stop", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]
    assert r["status"] == "ok" and call(base, flow)[1]["running"] is False
    assert w.once() == {"api_version": 1, "status": "ok"}  # nothing to start
    # a worker gone silent: the page says so, a new start is refused
    d.flowjobs().workers["gpu1"]["t"] -= 60
    assert call(base, flow)[1]["worker_gone"] is True
    assert "작업자" in call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]["reason"]


def test_a_worker_sends_the_package_back(srv, tmp_path):
    """The package travels as a resumable upload of its files; verified, it is a version on the server. A version
    published there is never replaced."""
    d, base, root = srv
    d.flow_worker = True
    lead, wt = join(base, "L", "leader"), join(base, "W", "worker")
    wm = tmp_path / "wmaps"
    fake_db(tmp_path / "w.db", [n["id"] for n in json.loads(ALIGN.read_text())["nodes"]])
    (tmp_path / "wviews").mkdir()
    (tmp_path / "wviews/O1.jpg").write_bytes(JPEG)
    build(wm, "lab_03-w", tmp_path / "w.db", ALIGN, "data/lab_03", AUG, check_views=tmp_path / "wviews")
    pkg = wm / "lab_03-w"
    (pkg / "gate.json").write_text(json.dumps({"ok": True, "checks": []}))
    man = package_manifest(pkg)
    assert "rtabmap.db" in man["files"] and "check_views/O1.jpg" in man["files"] and "gate.json" in man["files"]
    r = upload(pkg, base, wt, man, log=lambda s: None, at="/api/maps/upload")
    assert r["status"] == "ok" and r["map_version"] == "lab_03-w"
    assert verify(root / "lab_03-w") == [] and (root / "lab_03-w/gate.json").exists()
    assert "lab_03-w" in [v["map_version"] for v in call(base, f"/api/maps/versions?scene={LAB}")[1]["versions"]]
    # sent again after a change: only the changed file goes
    (pkg / "gate.json").write_text(json.dumps({"ok": True, "checks": [], "again": 1}))
    b = call(base, "/api/maps/upload", {"token": wt, "manifest": package_manifest(pkg)})[1]
    assert [f["path"] for f in b["files"]] == ["gate.json"]
    # a package that does not verify is not taken
    (pkg / "align.json").write_text("{}")
    r = upload(pkg, base, wt, package_manifest(pkg), log=lambda s: None, at="/api/maps/upload")
    assert r["status"] == "rejected" and "검증" in r["reason"]
    # a member does not send packages
    assert call(base, "/api/maps/upload", {"token": join(base, "A", "member"), "manifest": man})[1]["status"] == "rejected"
    # published on the server: refused
    (root / "published").mkdir(exist_ok=True)
    (root / "published/lab_03-w").touch()
    assert "이미 발행" in call(base, "/api/maps/upload", {"token": wt, "manifest": man})[1]["reason"]


def test_a_stop_reaches_the_running_flow_on_the_worker(srv, tmp_path):
    import subprocess
    d, base, root = srv
    d.flow_worker = True
    lead, wt = join(base, "L", "leader"), join(base, "W", "worker")
    w = _worker(base, wt, tmp_path)
    w.once()
    assert call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]["status"] == "ok"
    w.once()
    w.job["proc"].wait()  # (the test flow ends at once: a long step stands in for it)
    w.job["proc"] = subprocess.Popen(["sleep", "30"])
    assert call(base, "/api/maps/flow/stop", {"scene": LAB, "token": lead, "candidate": "lab_03-w"})[1]["status"] == "ok"
    assert call(base, f"/api/maps/flow?scene={LAB}&candidate=lab_03-w")[1]["stopping"] is True
    r = w.once()
    assert r["stop"] == w.job["job_id"]
    assert w.job["proc"].wait(timeout=5) == -15  # SIGTERM: the flow records its step stopped and ends
    w.once()  # its end reported
    f = call(base, f"/api/maps/flow?scene={LAB}&candidate=lab_03-w")[1]
    assert f["running"] is False and w.job is None
