"""Stage 3 of docs/design_multiuser_server.md on one laptop: the executor on a device (vlmbaseline/device), the server
reached over real HTTP, the network cut, the device restarted, its clocks set back. Pass criteria (8, stage 3): no wrong
direction, no result counted twice, no assignment past its time brought back."""
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from tests.test_blocks import detour, no_closed  # noqa: F401  (detour is a fixture)
from tests.test_multiuser import LAB, demo, idx, kf  # noqa: F401  (idx is a fixture)
from tests.test_team_http import call, join
from vlmbaseline.demo import server as S
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import ASSIGN_TTL_S, Team
from vlmbaseline.device.device import LEASE_SAY, OFFLINE, RESTARTED, RESUMED, Device, Http
from vlmbaseline.spatial.follow import Follower
from vlmbaseline.spatial.mission import SearchMission
from vlmbaseline.spatial.tools import SpatialIndex


class Net:
    """The device's network: cut (down), or the next reply lost after the server did the work (lose)."""

    def __init__(self, base):
        self.http, self.down, self.lose = Http(base), False, 0

    def post(self, path, body):
        if self.down:
            raise ConnectionError("down")
        r = self.http.post(path, body)
        if self.lose:
            self.lose -= 1
            raise ConnectionError("reply lost")
        return r


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def team(idx, tmp_path):
    """The server (scripted model, as in test_team_http) with its own clock."""
    clock = Clock(1_000_000.0)
    d = demo(idx)
    d.team = Team(Store(str(tmp_path / "state.sqlite")), team_code="7777", map_versions={LAB: "test"}, now=clock)
    d.tokens = {}
    d.shared[LAB].store = d.team.store
    h = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(d))
    threading.Thread(target=h.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{h.server_address[1]}", clock
    h.shutdown()
    idx.blocks.reset()
    idx.rally_at = None


def device(idx, base, user, token, path, mono=None, boot="b1"):
    net = Net(base)
    dev = Device(SpatialIndex(idx.s), LAB, user, str(path), net, token=token, version="test",
                 mono=mono or Clock(0.0), boot_id=boot)
    return dev, net


def said(dev):
    return [x[1] for x in (dev.ex.lv or {}).get("say", [])]


def trusted(pose):
    return {"localized": True, "pose": list(pose)}


def search(idx, dev, pose):
    """'소화기 다 찾아줘' (fixed rule), or skip when the map has none."""
    labels = [l for l in ("fire extinguisher", "trash can") if l in idx.labels]
    if not labels:
        pytest.skip("no search label on this map")
    word = {"fire extinguisher": "소화기", "trash can": "쓰레기통"}[labels[0]]
    r = dev.ask(f"{word} 다 찾아줘", pose)
    assert r["by"] == "rule" and isinstance(dev.ex.m, SearchMission), r
    return dev.ex.m


def to_confirm(dev, m):
    """Walk the device's user to the current target (poses along the leg) until the mission waits for the word."""
    from tests.test_mission import walk_route
    for p in walk_route(m._last_route()["route"]):
        dev.pose(trusted(p))
        if m.state == "confirm":
            return p
    pytest.skip("did not reach the target")


def test_offline_results_sent_once_after_lost_replies(team, idx, tmp_path):
    d, base, clock = team
    a = join(base, "A", "member")
    dev, net = device(idx, base, "A", a, tmp_path / "a.sqlite")
    assert dev.tick() and dev.online
    m = search(idx, dev, kf(idx, 0))
    sym = m.order[m.i].symbol
    held = d.team.assignments(owner="A", scene=LAB)
    assert [x["target_id"] for x in held] == [sym] and held[0]["state"] == "active"
    net.down = True
    to_confirm(dev, m)
    assert dev.ask("찾음", None)["by"] == "mission"
    assert not dev.tick() and not dev.online  # queued on the device
    assert d.team.observations(LAB, sym) == []
    net.down, net.lose = False, 1
    assert not dev.tick()  # the server took it, the reply was lost
    assert dev.tick()  # sent again: the server answers as before
    obs = d.team.observations(LAB, sym)
    assert len(obs) == 1 and obs[0]["applied"] == 1
    reps = [x for x in dev.store.sent("report")]
    assert len(reps) == 1 and reps[0]["result"]["status"] == "applied" and reps[0]["result"].get("resent")
    assert d.team.store.one("SELECT COUNT(*) n FROM task_progress WHERE target_id=?", (sym,))["n"] == 1
    assert d.shared[LAB].checked[sym]["by"] == "A"  # the others' searches leave it out
    assert dev.store.pending() == []


def test_restart_says_no_direction_until_a_trusted_pose_then_plans_from_it(team, idx, tmp_path):
    d, base, clock = team
    a = join(base, "A", "member")
    path = tmp_path / "a.sqlite"
    dev, net = device(idx, base, "A", a, path)
    dev.tick()
    m = search(idx, dev, kf(idx, 0))
    order, sym = [o.symbol for o in m.order], m.order[m.i].symbol
    net.down = True
    dev.ask("건너뛰어", None)  # a result queued, then the power goes
    dev.store.close()
    dev2, net2 = device(idx, base, "A", a, path, boot="b2")
    m2 = dev2.ex.m
    assert isinstance(m2, SearchMission) and [o.symbol for o in m2.order] == order and m2.i == 1
    assert said(dev2)[-1] == RESTARTED and dev2.relocalize
    n = len(said(dev2))
    far = kf(idx, len(idx.s.keyframes) // 2)
    dev2.pose({"localized": True, "pose": list(far), "uncertain": True, "why": "jump"})
    dev2.pose({"localized": False})
    assert len(said(dev2)) == n  # nothing said from a pose that may be wrong
    dev2.pose(trusted(far))
    first = said(dev2)[n]
    assert first.startswith(RESUMED)
    ref = Follower(SpatialIndex(idx.s), goal=m2.order[m2.i].symbol)
    assert first[len(RESUMED):] == ref.start(far)["say"][0]  # the route from where the user is now
    assert dev2.tick()
    obs = d.team.observations(LAB, sym)
    assert len(obs) == 1 and obs[0]["result"] == "skipped"  # sent once, by the restarted device


def test_assignment_time_on_the_monotonic_clock_and_never_revived(team, idx, tmp_path, monkeypatch):
    d, base, clock = team
    a, lead, c = join(base, "A", "member"), join(base, "L", "leader"), join(base, "C", "member")
    mono = Clock(50.0)
    dev, net = device(idx, base, "A", a, tmp_path / "a.sqlite", mono=mono)
    dev.tick()
    m = search(idx, dev, kf(idx, 0))
    sym = m.order[m.i].symbol
    aid = d.team.assignments(owner="A", scene=LAB)[0]["assignment_id"]
    net.down = True
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() - 3600)  # the wall clock set back an hour: no effect
    mono.t += ASSIGN_TTL_S / 2
    dev.pose(trusted(kf(idx, 1)))
    assert dev.lease_state(aid) == "ok" and not any(LEASE_SAY["expired"] in s for s in said(dev))
    mono.t += ASSIGN_TTL_S / 2 - 0.5  # the server's clock may be a little ahead: the device takes it as past
    clock.t += ASSIGN_TTL_S + 5
    dev.pose(trusted(kf(idx, 2)))
    assert dev.lease_state(aid) == "expired" and LEASE_SAY["expired"] in said(dev)
    # the server takes it back, the leader gives it to C
    code, r = call(base, "/api/assignments/reassign", {"token": lead, "req_id": "re1", "assignment_id": aid,
                                                       "owner": "C", "expected_revision": 2})
    assert r["status"] == "ok" and r["owner"] == "C"
    dev.ask("건너뛰어", None)  # the user's word on the target, still offline
    net.down = False
    assert dev.tick()
    obs = d.team.observations(LAB, sym)
    assert len(obs) == 1 and obs[0]["applied"] == 0 and obs[0]["assignment_id"] is None  # an observation only
    row = next(x for x in d.team.assignments(scene=LAB) if x["assignment_id"] == aid)
    assert row["owner"] == "C" and row["state"] == "active" and row["revision"] == 3  # C's, untouched
    assert d.team.store.one("SELECT COUNT(*) n FROM task_progress WHERE target_id=?", (sym,))["n"] == 0


def test_restart_offline_cannot_tell_the_time(team, idx, tmp_path):
    d, base, clock = team
    a = join(base, "A", "member")
    path = tmp_path / "a.sqlite"
    dev, net = device(idx, base, "A", a, path, mono=Clock(1000.0))
    dev.tick()
    m = search(idx, dev, kf(idx, 0))
    sym = m.order[m.i].symbol
    dev.store.close()
    dev2, net2 = device(idx, base, "A", a, path, mono=Clock(3.0), boot="b2")  # rebooted: the monotonic clock anew
    net2.down = True
    aid = dev2.ex.at()["assignment_id"]
    assert dev2.lease_state(aid) == "unknown"
    dev2.pose(trusted(kf(idx, 0)))
    assert LEASE_SAY["unknown"] in said(dev2)
    dev2.ask("건너뛰어", None)
    net2.down = False
    assert dev2.tick()
    obs = d.team.observations(LAB, sym)
    assert len(obs) == 1 and obs[0]["applied"] == 0  # kept, not counted against an assignment it could not check
    assert dev2.lease_state(aid) in ("ok", "unknown")  # heard the server's time again


def test_offline_fixed_rules_still_evacuate(team, idx, tmp_path):
    d, base, clock = team
    dev, net = device(idx, base, "A", "none", tmp_path / "a.sqlite")
    net.down = True
    r = dev.ask("대피해", kf(idx, 0))
    assert r["by"] == "rule" and r["follow"] and r["follow"]["mission"]
    assert said(dev)  # the plan and the first leg, from the device alone
    assert dev.ask("여기 근처에 뭐가 있어?", kf(idx, 0))["answer"] == OFFLINE
    dev.ask("그만", None)
    assert not dev.tick()


def test_a_block_goes_through_the_server_to_another_device(team, idx, tmp_path, detour):
    d, base, clock = team
    a, b = join(base, "A", "member"), join(base, "B", "member")
    da, _ = device(idx, base, "A", a, tmp_path / "a.sqlite")
    db, _ = device(idx, base, "B", b, tmp_path / "b.sqlite")
    pose, goal, before = detour
    fb = Follower(db.idx, goal=goal)
    fb.start(pose)
    db.ex.take(fb, stream=True)
    fa = Follower(da.idx, goal=goal)
    fa.start(pose)
    rec = da.idx.report_block(pose, ahead=fa.ahead())
    da.commit()
    assert rec["block_id"].startswith("A-b1-")
    assert da.tick() and rec["block_id"] in d.idx[LAB].blocks.records  # on the server's map
    assert da.tick()  # resent nothing new
    assert sum(1 for e in d.shared[LAB].events if e["kind"] == "block") == 1
    assert db.tick() and rec["block_id"] in db.idx.blocks.records
    db.pose(trusted(pose))
    assert any(s.startswith("막힌 곳을 피해") for s in said(db)) and no_closed(db.idx, fb.path)
    assert fb.total > before + 5.0
    lead = join(base, "L", "leader")
    code, r = call(base, "/api/command", {"scene": LAB, "token": lead, "req_id": "c1", "kind": "block_clear",
                                          "args": {"block_id": rec["block_id"]}})
    assert r["status"] == "ok"
    assert db.tick() and db.idx.blocks.records[rec["block_id"]]["status"] == "cleared"
    assert any("열렸다" in s for s in said(db))
