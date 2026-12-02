"""The demo server holds every answer from a live pose that may be wrong (demo/server.py Demo.pose_hold)."""
import threading
import time
from pathlib import Path

import pytest

from vlmbaseline.demo import server as S
from vlmbaseline.spatial import mission as M


@pytest.fixture(scope="module")
def idx():
    root = Path("data") / "lab_03"
    if not root.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import attach_areas, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export(root)
    areas = Path("outputs/augmented/lab_03/areas_vlm.json")
    if areas.exists():
        attach_areas(s, areas)
    return SpatialIndex(s)


K = ("lab", S.ME)  # the default user's key


class FakeAgent:
    """Starts an evacuation when it gets a pose (as the model does for '대피하자'); keeps the pose it got."""
    def __init__(self):
        self.got = "unset"

    def ask(self, q, pose=None, history=None, here_area=None):
        self.got = pose
        if pose is None:
            return "위치를 알려 주세요.", []
        return "대피합니다.", [{"tool": "evacuate", "args": {}, "result": {"mission": "evac"}}]


def demo(idx):
    d = object.__new__(S.Demo)
    d.idx, d.agent, d.log = {"lab": idx}, {"lab": FakeAgent()}, None
    d.follow, d.live, d.stt_hint = {}, {}, {}
    d.shared = {"lab": S.Shared("lab")}
    d.lock, d.flock = threading.Lock(), threading.Lock()
    return d


def pose0(idx):
    from vlmbaseline.spatial import nav
    return nav.pose_from_T(idx.s.keyframes[100].world_T_sensor)


def live(d, pose, age=0.0, localized=True, uncertain=False, why=None):
    d.live[K] = {"seq": 0, "say": [], "t": time.time() - age, "localized": localized, "uncertain": uncertain,
                     "why": why, "pose": list(pose)}


def test_pose_used_when_set_by_hand_or_live_and_sure(idx):
    p = pose0(idx)
    d = demo(idx)
    r = d.ask("lab", "대피하자", p)  # no live pipeline: the page's pose is used
    assert r["pose_held"] is None and d.agent["lab"].got == p and r["follow"]
    d = demo(idx)
    live(d, p)
    r = d.ask("lab", "대피하자", p, live=True)
    assert r["pose_held"] is None and r["follow"]
    d = demo(idx)
    live(d, p, age=600)  # an old live run, the pose now set by hand on the page
    assert d.ask("lab", "대피하자", p)["pose_held"] is None


@pytest.mark.parametrize("kw,want", [(dict(uncertain=True, why="far"), "far"), (dict(uncertain=True), "jump"),
                                     (dict(localized=False), "searching"), (dict(age=10.0), "lost")])
def test_no_answer_or_start_from_a_doubtful_pose(idx, kw, want):
    p = pose0(idx)
    d = demo(idx)
    live(d, p, **kw)
    r = d.ask("lab", "여기서 가장 가까운 출구로 대피하자", p, live=True)
    assert r["pose_held"] == want
    assert d.agent["lab"].got == "unset" and r["follow"] is None and K not in d.follow  # no model call
    assert r["answer"] == S.HOLD_ASK
    r = d.ask("lab", "소화기 몇 개 있어?", p, live=True)  # needs no position: the model answers, without one
    assert r["answer"] != S.HOLD_ASK and d.agent["lab"].got is None


def test_live_switch_on_without_any_pose_is_lost(idx):
    d = demo(idx)
    r = d.ask("lab", "대피하자", pose0(idx), live=True)
    assert r["pose_held"] == "lost" and r["follow"] is None


def test_block_taken_but_no_directions_while_held(idx):
    goals = M.evac_goals(idx)
    if not goals:
        pytest.skip("no exits on this map")
    from tests.test_mission import far_pose, walk_route
    p = far_pose(idx, goals)
    if p is None:
        pytest.skip("no start with a way round")
    d = demo(idx)
    live(d, p)
    st = d.ask("lab", "대피하자", p, live=True)["follow"]
    m = d.follow[K]
    pts = walk_route(st["route"])
    for q in pts[:len(pts) // 3]:  # trusted poses come by the live pipeline
        live(d, q)
        d.follow_update("lab", q)
    live(d, p, uncertain=True, why="jump")
    r = d.ask("lab", "앞이 막혔어요", p, live=True)  # the doubtful pose (back at the start) is not used
    assert m.blocks and r["pose_held"] == "jump"
    assert r["answer"].startswith("막힌 곳을 기록했습니다.") and S.HOLD_GO in r["answer"] and r["follow"]["say"] == [r["answer"]]
    r = d.ask("lab", "그만", p, live=True)  # stopping is always taken
    assert m.state == "cancelled" and "그만둡니다" in r["answer"]
