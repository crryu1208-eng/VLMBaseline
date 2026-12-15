"""The team side of the server (demo/team.py, demo/store.py), on the pass criteria of stage 2 of the multi-user design
(docs/design_multiuser_server.md 8): two devices at once, contact lost -> taken back -> back with an old '찾음' sent
twice, a request resent after the server stopped before replying, a member's rally recommendation, device generations."""
import threading

import pytest

from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def team(tmp_path):
    clock = Clock()
    t = Team(Store(str(tmp_path / "state.sqlite")), team_code="1234", now=clock, map_versions={"lab": "v1"})
    t.clock = clock
    return t


def people(team):
    a = team.join("A", "leader", "1234", join_key="ka")
    b = team.join("B", "member", "1234", join_key="kb")
    c = team.join("C", "member", "1234", join_key="kc")
    return a, b, c


def test_join_rules(team):
    a = team.join("A", "leader", "1234", join_key="ka")
    assert a["status"] == "ok" and a["token"]
    assert team.join("A", "leader", "1234", join_key="ka") == dict(a, resent=True)  # resent join: same token
    assert team.join("A", "member", "1234", join_key="other")["status"] == "name_taken"
    assert team.join("Z", "member", "0000", join_key="kz")["status"] == "rejected"  # wrong team code
    assert team.join("Z", "captain", "1234", join_key="kz")["status"] == "rejected"


def test_device_generation_drops_the_old_device(team):
    a = team.join("A", "member", "1234", join_key="ka")
    g1 = team.link(a["link_code"], "orin-1", req_id="l1")["device_gen"]
    assert team.pose(a["token"], g1, 1, (1, 2, 0))["status"] == "ok"
    g2 = team.link(a["link_code"], "orin-2", req_id="l2")["device_gen"]
    assert g2 == g1 + 1
    assert team.pose(a["token"], g1, 2, (9, 9, 0))["status"] == "stale_device"  # the old device is ignored
    assert team.pose(a["token"], g2, 1, (3, 4, 0))["status"] == "ok"
    assert team.pose(a["token"], g2, 1, (3, 4, 0))["status"] == "old"  # resent pose: not fresher
    team.clock.t += 5
    u = team.users()[0]
    assert u["pose"][:2] == [3, 4] and not u["pose_fresh"] and u["contact"] == "ok"
    team.clock.t += 200
    assert team.users()[0]["contact"] == "lost"


def test_two_devices_at_once(team):
    """Pass criterion: two devices send commands at the same time; every write lands once, in one order."""
    a, b, _ = people(team)
    out = {}

    def run(who, tok):
        out[who] = [team.assign(tok, f"{who}-{i}", owner=who, mission_id=f"m{who}", kind="search",
                                target_id=f"O{who}{i}", scene="lab") for i in range(30)]
    ts = [threading.Thread(target=run, args=("A", a["token"])), threading.Thread(target=run, args=("B", b["token"]))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(r["status"] == "ok" for r in out["A"] + out["B"])
    assert len(team.assignments(scene="lab")) == 60
    seqs = [e["seq"] for e in team.store.events() if e["kind"] == "assignment"]
    assert seqs == sorted(seqs) and len(set(seqs)) == 60


def test_one_target_one_owner(team):
    a, b, _ = people(team)
    x = team.assign(a["token"], "r1", "A", "m1", "search", "O12", "lab")
    y = team.assign(b["token"], "r2", "B", "m2", "search", "O12", "lab")
    assert x["status"] == "ok" and y["status"] == "taken" and y["owner"] == "A"
    assert team.assign(b["token"], "r3", "A", "m2", "search", "O13", "lab")["status"] == "rejected"  # not the leader


def test_taken_back_then_old_found_twice(team):
    """Pass criterion: contact lost -> the assignment is taken back and given to another -> the user comes back and
    the device sends its old '찾음' twice: one observation, the new owner keeps the target."""
    a, b, c = people(team)
    x = team.assign(b["token"], "r1", "B", "mB", "search", "O12", "lab", ttl_s=60)
    aid = x["assignment_id"]
    team.clock.t += 61  # B is out of contact past the time
    assert team.sweep() == 1
    r = [s for s in team.assignments() if s["assignment_id"] == aid][0]
    assert r["state"] == "reclaimed" and r["revision"] == 2
    y = team.reassign(a["token"], "r2", aid, "C", expected_revision=2)
    assert y["status"] == "ok" and y["owner"] == "C" and y["revision"] == 3
    old = dict(event_id="B-e7", target_id="O12", scene="lab", result="found", assignment_id=aid, assignment_revision=1,
               t_obs=1050.0)
    r1 = team.report(b["token"], "B-q1", **old)
    r2 = team.report(b["token"], "B-q2", **old)  # the device's queue resent under a new request number
    assert r1["status"] == "observation_only" and r1["why"] == "assignment_changed"
    assert r2["status"] == "duplicate" and r2["obs_id"] == r1["obs_id"]
    assert len(team.observations(target_id="O12")) == 1
    cur = [s for s in team.assignments() if s["assignment_id"] == aid][0]
    assert cur["owner"] == "C" and cur["state"] == "active" and cur["revision"] == 3
    assert team.renew(b["token"], "B-q3", aid, expected_revision=1)["status"] == "rejected"  # not revived for B
    assert team.report(c["token"], "C-q1", event_id="C-e1", target_id="O12", scene="lab", result="found",
                       assignment_id=aid, assignment_revision=3)["status"] == "applied"


def test_resend_after_a_stop_before_the_reply(tmp_path):
    """Pass criterion: the server commits, stops before replying, starts again from the file; the resent request
    gets the same answer and is in the store once."""
    path = str(tmp_path / "state.sqlite")
    t1 = Team(Store(path), team_code="1234", now=Clock(), map_versions={"lab": "v1"})
    a = t1.join("A", "member", "1234", join_key="ka")
    x = t1.assign(a["token"], "r1", "A", "m1", "search", "O12", "lab")
    first = t1.report(a["token"], "q1", event_id="e1", target_id="O12", scene="lab", result="found",
                      assignment_id=x["assignment_id"], assignment_revision=1)
    t1.store.db.close()  # the reply never left
    t2 = Team(Store(path), team_code="1234", now=Clock(), map_versions={"lab": "v1"})
    again = t2.report(a["token"], "q1", event_id="e1", target_id="O12", scene="lab", result="found",
                      assignment_id=x["assignment_id"], assignment_revision=1)
    assert again == dict(first, resent=True)
    assert len(t2.observations()) == 1
    assert len(t2.store.all("SELECT * FROM task_progress")) == 1
    other = t2.report(a["token"], "q1", event_id="e2", target_id="O12", scene="lab", result="not_found",
                      assignment_id=x["assignment_id"], assignment_revision=1)
    assert other["status"] == "conflict" and len(t2.observations()) == 1  # same number, other body: nothing changes


def test_not_found_does_not_make_it_absent(team):
    a, b, _ = people(team)
    team.report(a["token"], "q1", event_id="e1", target_id="O5", scene="lab", result="not_found")
    assert team.facts("lab")[0]["state"] == "not_detected"
    team.report(b["token"], "q2", event_id="e2", target_id="O5", scene="lab", result="found")
    assert team.facts("lab")[0]["state"] == "needs_check"  # one saw it, one did not: someone must look again


def test_a_note_does_not_finish_the_target(team):
    a, _, _ = people(team)
    x = team.assign(a["token"], "r1", "A", "m1", "recon", "area:3", "lab")
    team.report(a["token"], "q1", event_id="e1", target_id="area:3", scene="lab", result="note", text="문이 잠겨 있음",
                assignment_id=x["assignment_id"], assignment_revision=1)
    assert [s["state"] for s in team.assignments()] == ["active"]
    team.report(a["token"], "q2", event_id="e2", target_id="area:3", scene="lab", result="found",
                assignment_id=x["assignment_id"], assignment_revision=1)
    assert [s["state"] for s in team.assignments()] == ["done"]


def test_rally_is_the_leaders(team):
    """Pass criterion: a member's command does not change the shared rally point; the leader's does, once per revision."""
    a, b, _ = people(team)
    r = team.command(b["token"], "b1", "lab", "rally_set", {"name": "로비", "area_id": 3})
    assert r["status"] == "rejected" and team.rally("lab") is None
    ok = team.command(a["token"], "a1", "lab", "rally_set", {"name": "로비", "area_id": 3}, map_version="v1",
                      expected_revision=0)
    assert ok["status"] == "ok" and team.rally("lab")["name"] == "로비"
    late = team.command(a["token"], "a2", "lab", "rally_set", {"name": "복도", "area_id": 4}, expected_revision=0)
    assert late["status"] == "conflict" and team.rally("lab")["name"] == "로비"
    assert team.command(a["token"], "a3", "lab", "rally_set", {"name": "복도"}, map_version="v0")["status"] == "stale_map"


def test_open_team_for_the_one_laptop_demo(tmp_path):
    t = Team(Store(), team_code=None, now=Clock())
    assert t.command("나", "x1", "lab", "rally_set", {"name": "로비"})["status"] == "ok"  # a page's user name works
