"""Stage 9: the leader checks a candidate's new objects on the server and publishes it. The decisions are kept for
the next run of the after-mission flow (<maps>/checks/<version>.json, as records of what each object is); only the
leader decides, only on a version not yet published; the page shows each object's picture."""
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.test_device import Clock
from tests.test_maps import ALIGN, AUG, fake_db
from tests.test_multiuser import LAB, demo, idx  # noqa: F401  (idx is a fixture)
from tests.test_team_http import call, join
from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team
from vlmbaseline.maps.gate import check
from vlmbaseline.maps.objects import load_decisions
from vlmbaseline.maps.package import build, verify

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64 + b"\xff\xd9"


@pytest.fixture
def srv(idx, tmp_path):
    if not ALIGN.exists() or not (AUG / "areas_vlm.json").exists() or not Path("data/lab_03").exists():
        pytest.skip("no lab_03 alignment / export")
    root = tmp_path / "maps"
    fake_db(tmp_path / "c.db", [n["id"] for n in json.loads(ALIGN.read_text())["nodes"]])
    oc = {"counts": {"seen": 1, "removed": 0, "pending": 2, "decided": 0, "kept_new": 0, "base": 122,
                     "base_seen_again": 1, "objects": 122, "unmatched": 0},
          "objects": [{"symbol": "O9001", "label": "door", "result": "seen", "base": "O1"},
                      {"symbol": "O9003", "label": "chair", "result": "pending", "xy": [30.0, -26.0],
                       "center": [30.0, -26.0, 0.5], "size": [0.5, 0.5, 0.9], "n_obs": 4, "top3": ["chair"],
                       "hint": None, "emb": "AAAA"},
                      {"symbol": "O9004", "label": "plant", "result": "pending", "xy": [30.0, -28.0],
                       "center": [30.0, -28.0, 0.5], "size": [0.4, 0.4, 0.8], "n_obs": 3, "top3": ["plant"],
                       "hint": None, "emb": None}],
          "unmatched": []}
    (tmp_path / "oc.json").write_text(json.dumps(oc))
    (tmp_path / "views").mkdir()
    (tmp_path / "views/O9003.jpg").write_bytes(JPEG)
    build(root, "lab_03-c", tmp_path / "c.db", ALIGN, "data/lab_03", AUG, objects_check=tmp_path / "oc.json",
          check_views=tmp_path / "views")
    (root / "lab_03-c/gate.json").write_text(json.dumps(check(root / "lab_03-c")))
    d = demo(idx)
    d.team = Team(Store(str(tmp_path / "state.sqlite")), team_code="7777", map_versions={LAB: "test"},
                  now=Clock(2_000_000.0))
    d.tokens, d.maps, d.enc = {}, str(root), None
    d.shared[LAB].store = d.team.store
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{h.server_address[1]}", root
    h.shutdown()
    idx.blocks.reset()
    idx.rally_at = None


def decide(base, tok, sym, decision, label=None, ver="lab_03-c"):
    return call(base, "/api/maps/checks", {"scene": LAB, "token": tok, "map_version": ver, "symbol": sym,
                                           "decision": decision, "label": label})[1]


def test_the_leader_decides_on_new_objects_and_the_flow_gets_the_records(srv):
    d, base, root = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    assert verify(root / "lab_03-c") == []  # the pictures are package files like any other
    assert decide(base, a, "O9003", "keep")["status"] == "rejected"  # a member does not decide
    assert decide(base, lead, "O9001", "keep")["status"] == "rejected"  # not one left to a person
    assert decide(base, lead, "O9003", "keep", "folding chair")["status"] == "ok"
    assert decide(base, lead, "O9004", "keep")["status"] == "ok"
    assert decide(base, lead, "O9004", "remove")["status"] == "ok"  # changed: the latest counts
    recs = {r["symbol"]: r for r in load_decisions(root / "checks/lab_03-c.json")}
    assert recs["O9003"]["decision"] == "keep" and recs["O9003"]["label"] == "folding chair"
    assert recs["O9003"]["orig_label"] == "chair" and recs["O9003"]["center"] == [30.0, -26.0, 0.5]
    assert recs["O9003"]["emb"] == "AAAA" and recs["O9004"]["decision"] == "remove" and len(recs) == 2
    code, r = call(base, f"/api/maps/checks?scene={LAB}&map_version=lab_03-c")
    rows = {o["symbol"]: o for o in r["objects"]}
    assert set(rows) == {"O9003", "O9004"} and rows["O9003"]["view"] and not rows["O9004"]["view"]
    assert rows["O9003"]["saved"]["label"] == "folding chair" and rows["O9003"]["decision"] is None  # not built yet
    assert "emb" not in rows["O9003"]
    assert decide(base, lead, "O9004", "undo")["status"] == "ok"
    assert [r["symbol"] for r in load_decisions(root / "checks/lab_03-c.json")] == ["O9003"]
    n = d.team.store.one("SELECT COUNT(*) FROM object_checks")[0]
    assert n == 4  # every decision kept in the server's history
    v = call(base, f"/api/maps/versions?scene={LAB}")[1]
    c = next(x for x in v["versions"] if x["map_version"] == "lab_03-c")
    assert c["saved_checks"] == 1 and c["check"]["pending"] == 2 and not c["published"] and c["gate"]


def test_the_page_and_pictures_are_served_and_a_published_version_is_not_changed(srv):
    import urllib.request
    d, base, root = srv
    lead = join(base, "L", "leader")
    with urllib.request.urlopen(base + "/check") as r:
        assert "지도 판 확인과 발행" in r.read().decode()
    with urllib.request.urlopen(f"{base}/api/maps/lab_03-c/check_view?sym=O9003") as r:
        assert r.headers["Content-Type"] == "image/jpeg" and r.read() == JPEG
    assert call(base, "/api/maps/lab_03-c/check_view?sym=../../x")[0] == 404
    r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p1", "map_version": "lab_03-c",
                                         "force_reason": "두 물체는 다음 판에서"})[1]
    assert r["status"] == "ok"
    r = decide(base, lead, "O9003", "keep")
    assert r["status"] == "rejected" and "발행한 판" in r["reason"]
    v = call(base, f"/api/maps/versions?scene={LAB}")[1]
    assert v["current"] == "lab_03-c" and v["versions"][0]["current"]


def test_the_flow_reads_what_the_page_saved(tmp_path):
    from vlmbaseline.maps.pipeline import Pipeline
    cfg = {"candidate": "lab_03-v2", "work": str(tmp_path / "w"), "maps": str(tmp_path / "maps"),
           "reference": {"session": str(tmp_path / "ref")}}
    assert Pipeline(cfg).checks() is None
    f = tmp_path / "maps/checks/lab_03-v2.json"
    f.parent.mkdir(parents=True)
    f.write_text('{"decisions": []}')
    assert Path(Pipeline(cfg).checks()) == f
    assert Pipeline(dict(cfg, object_checks="x.json")).checks() == "x.json"  # cfg object_checks first


def test_a_published_version_is_not_built_again(srv, tmp_path):
    """Publishing marks the version (<maps>/published/<version>); the flow's package step then refuses to make a
    package under that name again (a device may already hold it)."""
    from vlmbaseline.maps.pipeline import Pipeline
    d, base, root = srv
    lead = join(base, "L", "leader")
    r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p2", "map_version": "lab_03-c",
                                         "force_reason": "두 물체는 다음 판에서"})[1]
    assert r["status"] == "ok" and (root / "published/lab_03-c").exists()
    p = Pipeline({"candidate": "lab_03-c", "work": str(tmp_path / "w"), "maps": str(root),
                  "reference": {"session": str(tmp_path / "ref")}})
    with pytest.raises(RuntimeError, match="이미 발행한 판"):
        p.package()
    assert verify(root / "lab_03-c") == []  # left as it was


def test_decisions_not_in_the_package_hold_publishing(srv):
    """Stage 10: a decision saved on /check after the package was built is not in it; publishing then needs a
    reason (the gate's 'objects_unapplied'), as a failed block check does."""
    d, base, root = srv
    lead = join(base, "L", "leader")
    r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p2", "map_version": "lab_03-c"})[1]
    assert r["status"] == "rejected" and "objects_undecided" in r["gate"]  # stage 12: nobody decided on the two
    assert d.undecided("lab_03-c") == ["O9003", "O9004"]
    assert decide(base, lead, "O9003", "keep")["status"] == "ok"
    assert d.unapplied("lab_03-c") == ["O9003"] and d.undecided("lab_03-c") == ["O9004"]
    assert decide(base, lead, "O9004", "remove")["status"] == "ok"
    assert d.unapplied("lab_03-c") == ["O9003", "O9004"] and d.undecided("lab_03-c") == []
    r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p3", "map_version": "lab_03-c"})[1]
    assert r["status"] == "rejected" and "objects_unapplied" in r["gate"]
    r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p4", "map_version": "lab_03-c",
                                         "force_reason": "의자 하나는 다음 판에서"})[1]
    assert r["status"] == "ok" and r["forced"]["gate"] == ["objects_unapplied"]


def test_the_leader_runs_the_flow_from_the_page(srv, tmp_path):
    """POST /api/maps/flow runs `maps.pipeline run <cfg>` for the candidate (cfg found in --flows by its candidate);
    GET /api/maps/flow shows its steps and log. Refused for a member, while a run holds the work folder (one from the
    command line too), and publishing waits for it."""
    import fcntl
    import time
    d, base, root = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    flows = tmp_path / "flows"
    flows.mkdir()
    work = tmp_path / "work"
    (flows / "c.cfg.json").write_text(json.dumps({  # no session: judged, then nothing to align (fails fast)
        "candidate": "lab_03-c", "scene": LAB, "work": str(work), "maps": str(root),
        "reference": {"session": str(tmp_path / "ref")}, "sessions": [], "mounts": [[str(tmp_path), "/root/data"]]}))
    d.flows = str(flows)
    assert call(base, f"/api/maps/flow?scene={LAB}&candidate=nothing")[1]["exists"] is False
    assert call(base, "/api/maps/flow", {"scene": LAB, "token": a, "candidate": "lab_03-c"})[1]["status"] == "rejected"
    work.mkdir()
    with open(work / "pipeline.lock", "a") as lk:  # a run from the command line holds it
        fcntl.flock(lk, fcntl.LOCK_EX)
        r = call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-c"})[1]
        assert r["status"] == "rejected" and "이미 돌고" in r["reason"]
        assert call(base, f"/api/maps/flow?scene={LAB}&candidate=lab_03-c")[1]["running"]
        r = call(base, "/api/maps/publish", {"scene": LAB, "token": lead, "req_id": "p5", "map_version": "lab_03-c"})[1]
        assert r["status"] == "rejected" and "흐름이 돌고" in r["reason"]
        stop = {"scene": LAB, "candidate": "lab_03-c"}
        assert "지휘자만" in call(base, "/api/maps/flow/stop", dict(stop, token=a))[1]["reason"]
        assert "명령줄" in call(base, "/api/maps/flow/stop", dict(stop, token=lead))[1]["reason"]  # not this server's
    r = call(base, "/api/maps/flow", {"scene": LAB, "token": lead, "candidate": "lab_03-c"})[1]
    assert r["status"] == "ok"
    for _ in range(300):
        f = call(base, f"/api/maps/flow?scene={LAB}&candidate=lab_03-c")[1]
        if not f["running"]:
            break
        time.sleep(0.1)
    assert f["exit"] == 1 and f["started_by"] == "L"
    steps = {s["name"]: s["state"] for s in f["steps"]}
    assert list(steps)[:2] == ["judge", "choose"] and steps["judge"] == "done" and steps["choose"] == "failed"
    assert {v for k, v in steps.items() if k not in ("judge", "choose")} == {"todo"}  # the rest of the plan, to do
    assert any("choose" in line for line in f["log"])
    r = call(base, "/api/maps/flow/stop", {"scene": LAB, "token": lead, "candidate": "lab_03-c"})[1]
    assert r["status"] == "rejected" and "돌고 있지 않습니다" in r["reason"]


def test_a_base_object_maybe_gone_is_decided_on_the_page(srv):
    """Stage 12: rows 'gone' (base objects the new sessions looked at and did not find) are asked like new ones,
    with kind 'gone': a new object under the same number keeps its own decision."""
    d, base, root = srv
    lead = join(base, "L", "leader")
    f = root / "lab_03-c/objects_check.json"
    oc = json.loads(f.read_text())
    oc["objects"].append({"symbol": "O9003", "label": "cabinet", "result": "gone", "source": "ov", "xy": [20.0, -20.0],
                          "center": [20.0, -20.0, 0.6], "size": [0.6, 0.5, 1.2], "looked": 30, "through": 28})
    f.write_text(json.dumps(oc))
    rows = call(base, f"/api/maps/checks?scene={LAB}&map_version=lab_03-c")[1]["objects"]
    assert [(r["symbol"], r["result"]) for r in rows] == [("O9003", "pending"), ("O9004", "pending"), ("O9003", "gone")]
    assert rows[2]["looked"] == 30 and rows[2]["view"] is False
    assert d.undecided("lab_03-c") == ["O9003", "O9004", "O9003"]
    assert decide(base, lead, "O9003", "keep")["status"] == "ok"  # the new chair
    assert d.undecided("lab_03-c") == ["O9004", "O9003"]  # the gone one still open
    r = call(base, "/api/maps/checks", {"scene": LAB, "token": lead, "map_version": "lab_03-c", "symbol": "O9003",
                                        "decision": "remove", "kind": "gone", "label": "ignored"})[1]
    assert r["status"] == "ok" and r["saved"] == 2
    recs = load_decisions(root / "checks/lab_03-c.json")
    assert sorted((x["kind"] if "kind" in x else "pending", x["decision"]) for x in recs) == [("gone", "remove"),
                                                                                              ("pending", "keep")]
    assert next(x for x in recs if x.get("kind") == "gone")["label"] is None
    assert d.undecided("lab_03-c") == ["O9004"] and d.unapplied("lab_03-c") == ["O9003", "O9003"]


def test_every_decision_sent_is_logged_and_a_resend_is_saved_once(srv):
    """Stage 13: the server keeps each decision request it got, taken or refused, with the page and request it came
    from; the page's resend of a request (the same req_id) already taken is answered as before, not saved again."""
    d, base, root = srv
    a, lead = join(base, "A", "member"), join(base, "L", "leader")
    req = {"scene": LAB, "token": lead, "map_version": "lab_03-c", "symbol": "O9003", "decision": "remove",
           "req_id": "p1-r1", "page": "p1"}
    r = call(base, "/api/maps/checks", req)[1]
    assert r["status"] == "ok" and r["req_id"] == "p1-r1" and "again" not in r
    assert call(base, "/api/maps/checks", dict(req, token=a, req_id="p2-r1", page="p2"))[1]["status"] == "rejected"
    decide(base, lead, "O9004", "keep")  # an older page: no ids
    # the leader keeps it meanwhile; the first request arrives again (a resend after no answer): not saved again
    assert call(base, "/api/maps/checks", dict(req, decision="keep", req_id="p1-r2"))[1]["status"] == "ok"
    r = call(base, "/api/maps/checks", req)[1]
    assert r["status"] == "ok" and r["again"] is True
    recs = {x["symbol"]: x for x in load_decisions(root / "checks/lab_03-c.json")}
    assert recs["O9003"]["decision"] == "keep"
    log = call(base, f"/api/maps/check_log?scene={LAB}&map_version=lab_03-c")[1]["log"]
    assert [(x["symbol"], x["decision"], x["user"], x["status"], x["req_id"]) for x in log] == [
        ("O9003", "keep", "L", "ok", "p1-r2"), ("O9004", "keep", "L", "ok", None),
        ("O9003", "remove", "A", "rejected", "p2-r1"), ("O9003", "remove", "L", "ok", "p1-r1")]
    assert "지휘자" in log[2]["reason"] and log[3]["page"] == "p1"
    assert call(base, f"/api/maps/check_log?scene={LAB}&map_version=lab_03-x")[1]["log"] == []
