"""The team side through the demo server's HTTP API (design 3rd draft 7, stage 2 of 8), with the model replaced by the
scripted agent of test_multiuser: tokens, the leader's rally point, assignments of a search, a late '찾음', resends."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from tests.test_blocks import detour, no_closed  # noqa: F401  (detour is a fixture)
from tests.test_multiuser import LAB, demo, idx, kf  # noqa: F401  (idx is a fixture)
from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team


@pytest.fixture
def srv(idx, tmp_path):
    d = demo(idx)
    d.team, d.tokens = Team(Store(str(tmp_path / "state.sqlite")), team_code="7777", map_versions={LAB: "test"}), {}
    d.shared[LAB].store = d.team.store
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{h.server_address[1]}"
    h.shutdown()
    idx.rally_at = None


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def join(base, name, role):
    code, j = call(base, "/api/join", {"name": name, "role": role, "team_code": "7777", "join_key": f"k-{name}"})
    assert code == 200 and j["status"] == "ok" and j["api_version"] == 1
    return j["token"]


def test_tokens_and_the_leaders_rally_point(srv, idx):
    d, base = srv
    assert call(base, "/api/join", {"name": "X", "role": "member", "team_code": "0000"})[1]["status"] == "rejected"
    a, b = join(base, "A", "leader"), join(base, "B", "member")
    pa, pb = kf(idx, 100), kf(idx, 0)
    q = {"scene": LAB, "q": "여기 뭐 있어", "pose": list(pb)}
    assert call(base, "/api/ask", q)[0] == 401  # no token in a team with a code
    assert call(base, "/api/ask", dict(q, token=b))[0] == 200
    name = next(r.get("이름") for r in idx.s.areas.values() if r.get("이름"))
    code, r = call(base, "/api/ask", {"scene": LAB, "q": f"재집결 지점은 {name}로 하자", "pose": list(pb), "token": b})
    assert r["command"]["status"] == "rejected" and "지휘자" in r["answer"] and d.team.rally(LAB) is None
    assert idx.rally_at is None and d.shared[LAB].rally is None  # the member's words changed nothing
    code, r = call(base, "/api/ask", {"scene": LAB, "q": f"재집결 지점은 {name}로 하자", "pose": list(pa), "token": a})
    assert r["command"]["status"] == "ok" and d.team.rally(LAB)["name"] == name == d.shared[LAB].rally["name"]
    said = [x[1] for x in d.live[(LAB, "B")]["say"]]
    assert any(t.startswith(f"A님이 재집결 지점을 {name}") for t in said)
    kinds = [e["kind"] for e in call(base, f"/api/shared?scene={LAB}")[1]["events"]]
    assert kinds.count("join") == 2 and kinds.count("rally") == 2  # team-wide and the scene's events in one order


def test_search_assignments_and_a_late_found(srv, idx):
    d, base = srv
    a = join(base, "A", "member")
    p = kf(idx, 100)
    r = call(base, "/api/ask", {"scene": LAB, "q": "소화기 수색해 줘", "pose": list(p), "token": a})[1]
    m = d.follow[(LAB, "A")]
    if len(m.order) < 2:
        pytest.skip("one target")
    first = m.order[m.i].symbol
    asg = call(base, f"/api/assignments?owner=A&scene={LAB}")[1]["assignments"]
    assert [x["target_id"] for x in asg] == [first] and asg[0]["state"] == "active" and asg[0]["owner"] == "A"
    at = d.live_get(LAB, 0, "A")["at"]
    assert at["target_id"] == first and at["assignment_id"] == asg[0]["assignment_id"]
    call(base, "/api/ask", {"scene": LAB, "q": "다음", "pose": list(p), "token": a})  # moves on (first skipped)
    second = m.order[m.i].symbol
    assert second != first
    late = {"scene": LAB, "q": "찾음", "pose": list(p), "token": a, "at": dict(at, event_id="A-e1", req_id="A-r1")}
    r = call(base, "/api/ask", late)[1]
    assert r["report"]["status"] == "observation_only" and first in r["answer"]
    assert m.order[m.i].symbol == second and not any(x["symbol"] == second for x in m.results)  # not the current one
    again = call(base, "/api/ask", late)[1]
    assert again["report"]["resent"] and len(d.team.observations(LAB, first)) == 2  # the skip and the late '찾음'
    assert {o["result"] for o in d.team.observations(LAB, first)} == {"skipped", "found"}
    facts = call(base, f"/api/facts?scene={LAB}")[1]["facts"]
    assert {f["target_id"]: f["state"] for f in facts}[first] == "present"


def test_report_resent_and_conflict(srv):
    d, base = srv
    a = join(base, "A", "member")
    body = {"token": a, "req_id": "q1", "event_id": "e1", "target_id": "O1", "scene": LAB, "kind": "found"}
    c1, r1 = call(base, "/api/report", body)
    c2, r2 = call(base, "/api/report", body)
    assert c1 == c2 == 200 and r2 == dict(r1, resent=True)
    c3, r3 = call(base, "/api/report", dict(body, kind="not_found"))
    assert c3 == 409 and r3["status"] == "conflict" and len(d.team.observations()) == 1


def test_field_network_needs_a_team_code(monkeypatch):
    monkeypatch.setattr("sys.argv", ["server", "--host", "0.0.0.0", "--no-model"])
    with pytest.raises(SystemExit):
        S.main()


def test_a_block_reroutes_plain_guidance_and_only_the_leader_clears_it(srv, idx, detour):
    """Pass criterion: after a block every guidance goes round it (an open parallel passage) or holds; the new route
    drops the sentences queued for the old one; a member cannot clear the block, the leader can."""
    from vlmbaseline.spatial.follow import Follower
    d, base = srv
    a, b = join(base, "A", "leader"), join(base, "B", "member")
    pose, goal, before = detour
    f = Follower(idx, goal=goal)
    f.start(pose)
    d.follow[(LAB, "B")] = f
    live = {"scene": LAB, "token": b, "localized": True, "pose": list(pose)}
    call(base, "/api/live", live)
    s0 = d.live_get(LAB, 0, "B")["stream"]
    rec = idx.report_block(pose, ahead=f.ahead(), reporter="A", map_version="test")
    call(base, "/api/live", live)
    lv = d.live_get(LAB, 0, "B")
    assert lv["stream"] > s0 and f.total > before + 5.0 and no_closed(idx, f.path)
    assert any(t.startswith("막힌 곳을 피해") for _, t, st in lv["say"] if st == lv["stream"])
    clear = {"scene": LAB, "kind": "block_clear", "args": {"block_id": rec["block_id"]}}
    code, r = call(base, "/api/command", dict(clear, token=b, req_id="b1"))
    assert r["status"] == "rejected" and idx.blocks.records[rec["block_id"]]["status"] == "active"
    code, r = call(base, "/api/command", dict(clear, token=a, req_id="a1"))
    assert r["status"] == "ok" and idx.blocks.records[rec["block_id"]]["status"] == "cleared"
    assert any("열렸다고" in x[1] for x in d.live[(LAB, "B")]["say"])
    call(base, "/api/live", live)
    assert abs(f.total - before) < 1.0  # the short way again
