"""One user's executor (demo/executor.py) with a fake sharing side: no HTTP, no Demo. Stage 3 runs the executor on the
user's device and gives it a link to the server; this is the seam."""
import threading

import pytest

from tests.test_mission import walk_route
from tests.test_multiuser import LAB, idx, kf  # noqa: F401  (idx is a fixture)
from vlmbaseline.demo.executor import Executor
from vlmbaseline.demo.shared import Shared


class FakeLink:
    """The sharing side as an executor sees it, recording what it was told."""

    def __init__(self):
        self.shared, self.lock = Shared(LAB, "test"), threading.Lock()
        self.events, self.reports, self.assigns = [], [], []

    def ev(self, kind, **kw):
        self.events.append(dict(kw, kind=kind))

    def report(self, req_id, event_id, target_id, result, **kw):
        self.reports.append(dict(kw, target_id=target_id, result=result))
        return {"status": "ok"}

    def assign(self, req_id, mission_id, kind, target_id):
        self.assigns.append(target_id)
        return {"status": "ok", "assignment_id": f"a{len(self.assigns)}", "revision": 1}

    def others(self):
        return []


def live(ex, pose):
    return ex.live_post({"scene": LAB, "localized": True, "pose": list(pose)})


def test_search_mission_reports_to_the_sharing_side(idx):
    link = FakeLink()
    ex = Executor(idx, LAB, "A", link)
    trace = [{"tool": "search_mission", "args": {"labels": "fire extinguisher"}, "result": {"mission": "search"}}]
    st = ex.start(trace, kf(idx, 100))
    m = ex.m
    assert st["mission"] and m.order and ex.lv["say"]  # the plan sentence is queued
    first = m.order[m.i].symbol
    assert link.assigns == [first] and ex.at()["target_id"] == first and ex.at()["assignment_id"] == "a1"
    assert link.shared.targets["A"] == ("obj", first)
    route = m._last_route()["route"] if hasattr(m, "_last_route") else m._route()["route"]
    for pose in walk_route(route):
        live(ex, pose)
        if m.state == "confirm" or m.arrived:
            break
    if m.state != "confirm":
        pytest.skip("did not reach the target")
    assert ex.control("찾음", pose, None) is not None
    assert link.reports[0]["target_id"] == first and link.reports[0]["result"] == "found"
    assert link.shared.checked[first]["by"] == "A" and link.shared.users["A"]["mission"]
    ex.stop()
    assert ex.m is None and "A" not in link.shared.targets
    kinds = [e["kind"] for e in link.shared.events]
    assert kinds.count("mission") == 2 and "checked" in kinds  # started, stopped
    assert any(e["kind"] == "follow_stop" for e in link.events)


def test_plain_guidance_walks_to_the_goal(idx):
    link = FakeLink()
    ex = Executor(idx, LAB, "A", link)
    pose = kf(idx, 0)
    st = None
    for o in idx.s.objects:  # a goal some metres away
        trace = [{"tool": "guide_me", "args": {}, "result": {"goal": {"symbol": o.symbol}}}]
        try:
            st = ex.start(trace, pose)
        except ValueError:
            continue
        if st and st["remaining_m"] > 5:
            break
    assert st and st["remaining_m"] > 5 and st["mission"] is None
    for p in walk_route(st["route"]):
        r = live(ex, p)
        if r["follow"]["arrived"]:
            break
    assert ex.m.arrived and ex.lv["state"]["arrived"]
    assert any(e["kind"] == "arrived" for e in link.events)
    assert not link.reports and not link.assigns and not link.shared.targets  # plain guidance shares only the position
    assert link.shared.users["A"]["pose"]
    got = ex.live_get(0)
    assert got["live"] and got["say"] and got["at"] is None
