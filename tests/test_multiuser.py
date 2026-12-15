"""Several users on one map in the demo server: shared blocks, divided search and recon, rally point, positions."""
import threading
from pathlib import Path

import numpy as np
import pytest

from vlmbaseline.demo import server as S
from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.follow import _seg_near

LAB = "lab"


@pytest.fixture(scope="module")
def idx():
    root = Path("data") / "lab_03"
    if not root.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import attach_areas, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export(root)
    areas = Path("outputs/augmented/lab_03/areas_vlm.json")
    if not areas.exists():
        pytest.skip("no areas")
    attach_areas(s, areas)
    return SpatialIndex(s)


class FakeAgent:
    """Calls the mission tools as the model does for these words (the tool results are the real ones)."""

    def __init__(self, idx):
        self.idx = idx

    def ask(self, q, pose=None, history=None, here_area=None):
        idx = self.idx
        if "재집결 지점은" in q:
            point = q.split("재집결 지점은")[1].split("으로")[0].split("로 하자")[0].strip()
            r = M.rally_plan(idx, point, "set", pose)
            return r.get("summary", "?"), [{"tool": "rally", "args": {"point": point, "mode": "set"}, "result": r}]
        if pose is None:
            return "위치를 알려 주세요.", []
        if "재집결" in q:
            r = M.rally_plan(idx, None, "go", pose)
            return r.get("summary", "?"), [{"tool": "rally", "args": {"mode": "go"}, "result": r}]
        if "대피" in q:
            return "대피합니다.", [{"tool": "evacuate", "args": {}, "result": {"mission": "evac"}}]
        if "수색" in q:
            return "수색합니다.", [{"tool": "search_mission", "args": {"labels": "fire extinguisher, trash can"},
                                    "result": {"mission": "search"}}]
        if "정찰" in q:
            return "정찰합니다.", [{"tool": "recon_mission", "args": {}, "result": {"mission": "recon"}}]
        return "네.", []


def demo(idx):
    d = object.__new__(S.Demo)
    d.idx, d.agent, d.log = {LAB: idx}, {LAB: FakeAgent(idx)}, None
    d.follow, d.live, d.stt_hint = {}, {}, {}
    d.shared = {LAB: S.Shared(LAB, "test")}
    d.lock, d.flock = threading.Lock(), threading.Lock()
    return d


def kf(idx, i):
    return nav.pose_from_T(idx.s.keyframes[i].world_T_sensor)


def said(d, user):
    return [x[1] for x in d.live.get((LAB, user), {}).get("say", [])]


def walk(d, user, until):
    """Walk the user along the current route (follow_update) until until(m) or the end; the last pose."""
    from tests.test_mission import walk_route
    m = d.follow[(LAB, user)]
    route = m._last_route()["route"] if hasattr(m, "_last_route") else m._route()["route"]
    pose = None
    for pose in walk_route(route):
        d.follow_update(LAB, pose, user)
        if until(m):
            break
    return pose


def test_a_block_reported_by_one_user_reroutes_the_others(idx):
    goals = M.evac_goals(idx)
    from tests.test_mission import far_pose, walk_route
    p = far_pose(idx, goals) if goals else None
    if p is None:
        pytest.skip("no start with a way round")
    d = demo(idx)
    d.ask(LAB, "대피하자", p, user="A")
    d.ask(LAB, "대피하자", p, user="B")
    mA, mB = d.follow[(LAB, "A")], d.follow[(LAB, "B")]
    pts = walk_route(mA._route()["route"])
    for q in pts[:len(pts) // 3]:
        d.follow_update(LAB, q, "A")
    r = d.ask(LAB, "앞이 막혔어요", pts[len(pts) // 3 - 1], user="A")
    assert mA.blocks and r["answer"].startswith("막힌 곳을 피해")
    sh = d.shared[LAB]
    assert len(sh.blocks) == 1 and sh.blocks[0]["by"] == "A"
    assert [b["by"] for b in mB.blocks] == ["A"]
    assert any(t.startswith("A님이 알린 막힌 곳을 피해 다시 안내합니다.") for t in said(d, "B"))
    if mB.state == "going":  # B's new route keeps off the block
        line = mB.f.line
        assert not any(_seg_near(line[k], line[k + 1], sh.blocks[0]["xy"], 0.5) for k in range(len(line) - 1))
    d.ask(LAB, "대피하자", p, user="C")  # a later evacuation starts with the block
    assert [b["by"] for b in d.follow[(LAB, "C")].blocks] == ["A"]
    kinds = [e["kind"] for e in sh.events]
    assert kinds.count("block") == 1 and kinds.count("mission") == 3


def test_search_divided_no_target_checked_twice(idx):
    d = demo(idx)
    p = kf(idx, 100)
    d.ask(LAB, "소화기 수색해 줘", p, user="A")
    d.ask(LAB, "소화기 수색해 줘", p, user="B")
    mA, mB = d.follow[(LAB, "A")], d.follow[(LAB, "B")]
    targets = {o.symbol for o in mA.order}
    if len(targets) < 2:
        pytest.skip("one target")
    assert mB.order[0].symbol != mA.order[0].symbol  # A is heading to its first target: B goes elsewhere first
    for _ in range(4 * len(targets)):
        busy = False
        for u, m in (("A", mA), ("B", mB)):
            if m.arrived:
                continue
            busy = True
            pose = walk(d, u, lambda m: m.state == "confirm" or m.arrived)
            if m.state == "confirm":
                d.ask(LAB, "찾음", pose, user=u)
        if not busy:
            break
    assert mA.arrived and mB.arrived
    found = [r["symbol"] for m in (mA, mB) for r in m.results if r["result"] == "found"]
    assert len(found) == len(set(found))  # nobody confirmed a target the other had confirmed
    assert set(found) == targets and set(d.shared[LAB].checked) == targets
    assert len(set(r["symbol"] for r in mA.results if r["result"] == "found")) > 0
    assert len(set(r["symbol"] for r in mB.results if r["result"] == "found")) > 0


def test_recon_shares_areas_and_notes(idx):
    d = demo(idx)
    p = kf(idx, 100)
    d.ask(LAB, "이 층 정찰해 줘", p, user="A")
    mA = d.follow[(LAB, "A")]
    first = mA.order[0]
    d.ask(LAB, "이 층 정찰해 줘", p, user="B")
    mB = d.follow[(LAB, "B")]
    assert mB.order[0] != first and mB.order[-1] == first  # the area A is heading to goes last for B
    if mA.state != "confirm":
        walk(d, "A", lambda m: m.state == "confirm")
    d.ask(LAB, "특이사항 문이 잠겨 있음", None, user="A")
    sh = d.shared[LAB]
    assert [n["text"] for n in sh.notes[first]] == ["문이 잠겨 있음"]  # shared at once, before the area is done
    d.ask(LAB, "이상 없음", None, user="A")
    assert sh.areas_done[first]["by"] == "A" and sh.areas_done[first]["result"] == "note"
    assert sh.notes_of("B")(first) == ["A: 문이 잠겨 있음"] and sh.notes_of("A")(first) == []
    assert len(sh.notes[first]) == 1  # not added again when the area was recorded
    d.ask(LAB, "그만", None, user="B")
    d.ask(LAB, "이 층 정찰해 줘", p, user="C")
    assert first not in d.follow[(LAB, "C")].order  # done by A: left out


def test_rally_point_set_by_one_is_everyone_s(idx):
    d = demo(idx)
    pa, pb = kf(idx, 100), kf(idx, 0)
    d.ask(LAB, "여기 뭐 있어", pb, user="B")  # B is on the map
    name = next(a.get("이름") for a in idx.s.areas.values() if a.get("이름"))
    d.ask(LAB, f"재집결 지점은 {name}로 하자", pa, user="A")
    sh = d.shared[LAB]
    assert sh.rally["name"] == name and sh.rally["by"] == "A"
    assert any(t.startswith(f"A님이 재집결 지점을 {name}") for t in said(d, "B"))
    r = d.ask(LAB, "재집결하자", pb, user="B")
    assert d.follow[(LAB, "B")].goal["name"] == name or "이미 재집결 지점" in str(r.get("follow"))


def test_where_are_the_others_and_go_to_them(idx):
    d = demo(idx)
    far = max(range(0, len(idx.s.keyframes), 10),
              key=lambda i: np.linalg.norm(np.array(kf(idx, i)[:2]) - np.array(kf(idx, 0)[:2])))
    pa, pb = kf(idx, 0), kf(idx, far)
    assert d.ask(LAB, "다들 어디 있어?", pa, user="A")["answer"].startswith("지금 이 지도에서")
    d.ask(LAB, "여기 뭐 있어", pb, user="B")
    area_b = d.shared[LAB].users["B"]["area_name"]
    r = d.ask(LAB, "B 어디 있어?", pa, user="A")
    assert r["answer"].startswith(f"B님은 {area_b}에 있습니다(여기서 걸어서 약 ") and r["follow"] is None
    assert d.ask(LAB, "다들 어디 있어?", pa, user="A")["answer"].startswith("B님은")
    r = d.ask(LAB, "B한테 가자", pa, user="A")
    a_area = d.shared[LAB].users["A"]["area"]
    if a_area == d.shared[LAB].users["B"]["area"]:
        assert "같은" in r["answer"]
    else:
        assert r["answer"].startswith(f"B님이 있는 {area_b}") and r["follow"]["route"]
        assert (LAB, "A") in d.follow
    r = d.ask(LAB, "소화기 몇 개 있어?", pa, user="A")  # not about the others: the model answers
    assert r["answer"] == "네."


def test_one_order_for_every_page(idx):
    d = demo(idx)
    d.ask(LAB, "여기 뭐 있어", kf(idx, 0), user="A")
    d.ask(LAB, "여기 뭐 있어", kf(idx, 100), user="B")
    d.ask(LAB, "대피하자", kf(idx, 100), user="B")
    a, b = d.shared_get(LAB, 0), d.shared_get(LAB, 0)
    seqs = [e["seq"] for e in a["events"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs) and a["events"] == b["events"]
    later = d.shared_get(LAB, seqs[1])
    assert [e["seq"] for e in later["events"]] == seqs[2:] and not later["reset"]
    assert set(a["users"]) == {"A", "B"} and a["version"] == "test"


def test_recon_notes_alone_do_not_finish_an_area(idx):
    """6.4: an area left with a note and skipped is not reconnoitred: the others still go there; the team side keeps
    the skip as progress of the assignment and the note as an observation."""
    d = demo(idx)
    p = kf(idx, 100)
    d.ask(LAB, "이 층 정찰해 줘", p, user="A")
    mA = d.follow[(LAB, "A")]
    first = mA.order[0]
    if mA.state != "confirm":
        walk(d, "A", lambda m: m.state == "confirm")
    d.ask(LAB, "특이사항 문이 잠겨 있음", None, user="A")
    d.ask(LAB, "다음", None, user="A")
    sh = d.shared[LAB]
    assert mA.results[0]["result"] == "note" and mA.results[0]["visit"] == "skipped"
    assert first not in sh.areas_done and [n["text"] for n in sh.notes[first]] == ["문이 잠겨 있음"]
    d.ask(LAB, "이 층 정찰해 줘", p, user="B")
    assert first in d.follow[(LAB, "B")].order
    obs = d.team.observations(LAB, f"area:{first}")
    assert [o["result"] for o in obs] == ["skipped"] and obs[0]["text"] == "문이 잠겨 있음" and obs[0]["applied"]
