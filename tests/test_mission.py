"""Building search mission (spatial/mission.py) on the lab scene, walked by a simulated user (no model)."""
from pathlib import Path

import numpy as np
import pytest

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


def start_pose(idx):
    from vlmbaseline.spatial import nav
    return nav.pose_from_T(idx.s.keyframes[100].world_T_sensor)


def walk_route(route, k=0.3):
    """Poses every k m along a route line, facing along it."""
    pts = np.asarray(route, float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        v = b - a
        L = float(np.linalg.norm(v))
        for t in np.arange(0.0, L, k):
            p = a + v * t / L
            out.append((float(p[0]), float(p[1]), float(np.arctan2(v[1], v[0]))))
    return out + [(float(pts[-1][0]), float(pts[-1][1]), out[-1][2] if out else 0.0)]


def walk_to_confirm(m, st):
    pose = None
    for pose in walk_route(st["route"]):
        m.update(pose)
        if m.state == "confirm":
            break
    return pose


def test_order_not_longer_than_nearest_first(idx):
    objs, _ = M.targets_of(idx, ["fire extinguisher", "trash can"])
    order, walk, greedy = M.order_targets(idx, idx._pose_place(start_pose(idx)), objs)
    assert len(order) == len(objs) and walk <= greedy + 1e-6
    if len(objs) <= 7:
        assert walk <= M.best_order_m(idx, idx._pose_place(start_pose(idx)), objs) * 1.10


def test_whole_search_with_answers(idx):
    m = M.SearchMission(idx, "fire extinguisher, trash can")
    st = m.start(start_pose(idx))
    assert "수색합니다" in st["say"][0]
    answers = ["찾았어", "없어요", "다음", "찾음", "네 있어요"]
    for a in answers:
        if m.arrived:
            break
        pose = walk_to_confirm(m, st)
        assert m.state == "confirm"
        st = m.control(a, pose)
        assert st is not None and st["answer"]
    while not m.arrived:  # the rest: all found
        st = m.control("찾음", walk_to_confirm(m, st))
    rep = m.report()
    assert rep["state"] == "done" and len(rep["results"]) == rep["n"]
    assert [r["result"] for r in rep["results"][:3]] == ["found", "not_found", "skipped"]
    assert "수색을 마쳤습니다" in st["say"][0]


def test_questions_are_not_answers(idx):
    m = M.SearchMission(idx, ["fire extinguisher"])
    st = m.start(start_pose(idx))
    pose = walk_to_confirm(m, st)
    assert m.control("소화기 있어?", pose) is None  # a question goes to the agent
    assert m.control("여기가 어디야", pose) is None
    s = m.control("몇 개 남았어?", pose)
    assert s is not None and "남았습니다" in s["answer"] and m.state == "confirm"


def test_walking_on_without_answer_and_cancel(idx):
    m = M.SearchMission(idx, ["fire extinguisher", "trash can"], leave_m=4.0)
    st = m.start(start_pose(idx))
    pose = walk_to_confirm(m, st)
    x, y, yaw = pose
    for d in np.arange(0.5, 6.0, 0.5):  # walks off 5.5 m without a word
        st = m.update((x + d, y, yaw))
        if m.results:
            break
    assert m.results[0]["result"] == "unconfirmed" and "확인 없이" in st["say"][0]
    st = m.control("그만", pose)
    assert m.arrived and m.state == "cancelled" and "그만둡니다" in st["answer"]
    assert m.control("찾음", pose) is None  # over


def test_area_limits_targets(idx):
    if not idx.s.areas:
        pytest.skip("no areas")
    objs, _ = M.targets_of(idx, ["door"])
    aid = idx.area_of.get(objs[0].place)
    if aid is None:
        pytest.skip("door outside the areas")
    inside, a2 = M.targets_of(idx, ["door"], aid)
    assert a2 == aid and 0 < len(inside) <= len(objs)
    assert all(idx.area_of.get(o.place) == aid for o in inside)
