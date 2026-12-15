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


# ---------------------------------------------------------------- evacuation
def far_pose(idx, goals):
    """A keyframe pose far (by walking) from the nearest goal, so there is a way to block."""
    from vlmbaseline.spatial import nav
    for k in range(0, len(idx.s.keyframes), 10):
        pose = nav.pose_from_T(idx.s.keyframes[k].world_T_sensor)
        _, w = M.nearest_goal(idx, idx._pose_place(pose), goals)
        if np.isfinite(w) and 10.0 < w < 25.0:
            m = M.EvacMission(idx)
            st = m.start(pose)
            pts = walk_route(st["route"])
            for p in pts[:len(pts) // 3]:
                m.update(p)
            m.control("길이 막혔어", pts[len(pts) // 3 - 1])
            ok = m.state == "going"  # a way round exists from here
            idx.blocks.reset()  # the probe's block is not the test's
            if ok:
                return pose
    return None


def test_evac_goes_to_the_nearest_exit(idx):
    goals = M.evac_goals(idx)
    if not goals:
        pytest.skip("no exits on this map")
    assert all(g["name"] != "벽(O416)" for g in goals)  # an 'elevator' the VLM called a wall is no exit
    pose = start_pose(idx)
    plan = M.evac_plan(idx, None, pose)
    dist, _ = idx._dijkstra(idx._pose_place(pose))
    assert plan["walking_m"] == round(min(M.goal_walk(idx, dist, g) for g in goals), 1)
    named = M.evac_goals(idx, "엘리베이터")
    assert named and all(g["kind"] == "object" and idx.obj[g["ref"]].label == "elevator" for g in named)


def test_evac_block_replans_around(idx):
    goals = M.evac_goals(idx)
    if not goals:
        pytest.skip("no exits on this map")
    pose = far_pose(idx, goals)
    if pose is None:
        pytest.skip("no start with a way round")
    m = M.EvacMission(idx)
    st = m.start(pose)
    assert "대피 지점" in st["say"][0]
    pts = walk_route(st["route"])
    for p in pts[:len(pts) // 3]:
        m.update(p)
    here = pts[len(pts) // 3 - 1]
    st = m.control("앞이 막혔어요", here)
    assert st is not None and "막힌 곳을 피해" in st["answer"] and m.blocks and idx.blocks.closed_places()
    assert idx._pose_place(here) not in idx.blocks.closed_places()  # the user's own place stays open
    # the new route keeps clear of the block point
    from vlmbaseline.spatial.follow import _seg_near
    line = np.asarray(st["route"])
    assert not any(_seg_near(a, b, m.blocks[0]["xy"], 0.9) for a, b in zip(line[:-1], line[1:]))
    assert "남았습니다" in m.control("얼마나 남았어?", here)["answer"]
    assert m.control("저기 뭐가 있어?", here) is None  # a question goes to the agent
    for p in walk_route(st["route"]):
        st = m.update(p)
        if m.arrived:
            break
    assert m.state == "done" and "대피 안내를 마칩니다" in st["say"][0] and "막힌 곳 1곳을 피했습니다" in st["say"][0]


def test_evac_other_goal_no_way_and_cancel(idx):
    goals = M.evac_goals(idx)
    if len(goals) < 2:
        pytest.skip("needs two exits")
    pose = far_pose(idx, goals)
    if pose is None:
        pytest.skip("no start away from the exits")
    m = M.EvacMission(idx)
    st = m.start(pose)
    first = m.goal
    st = m.control("다른 출구로 가자", pose)
    assert m.goal != first and "빼고 다시 안내합니다" in st["answer"]
    st = m.control("그만", pose)
    assert m.arrived and m.state == "cancelled" and "그만둡니다" in st["answer"]
    # every exit left out: no way
    m = M.EvacMission(idx)
    m.start(pose)
    for _ in range(len(goals)):
        st = m.control("다른 곳으로 가자", pose)
        if m.arrived:
            break
    assert m.state == "no_way" and "대피 지점이 없습니다" in st["answer"]


# ---------------------------------------------------------------- reconnaissance
def test_recon_facts_from_the_map(idx):
    if not idx.s.areas:
        pytest.skip("no areas")
    for aid in idx.s.areas:
        f = M.area_facts(idx, aid)
        for s in [x[x.index("(") + 1:-1] for x in f["exits"] + f["safety"]]:
            assert idx.area_of.get(idx.obj[s].place) == aid  # nothing from another area
    if "O416" in idx.obj and (idx.obj["O416"].vlm or {}).get("이름") == "벽":  # with VLM names attached
        assert all("O416" not in x for aid in idx.s.areas for x in M.area_facts(idx, aid)["exits"])


def test_recon_walk_notes_and_report(idx):
    if not idx.s.areas:
        pytest.skip("no areas")
    names = [r["이름"] for r in idx.s.areas.values() if r.get("이름")]
    names = [n for n in names if names.count(n) == 1][:3]
    m = M.ReconMission(idx, ", ".join(names))
    st = m.start(start_pose(idx))
    assert "개 구역을 정찰합니다" in st["say"][0]
    plan = []
    while not m.arrived:
        if m.state == "going":
            pose = walk_to_confirm(m, st)
        assert m.state == "confirm" and "출입구" in " ".join(m._arrive(pose, [])["say"])
        if not plan:
            assert "기록했습니다" in m.control("특이사항, 문이 열려 있음", pose)["answer"]
            assert m.control("저기 뭐야?", pose) is None  # a question goes to the agent
            st = m.control("다음", pose)
            assert "특이사항을 기록했습니다" in st["answer"]
            plan.append("note")
        else:
            st = m.control("이상 없음", pose)
            plan.append("ok")
    rep = m.report()
    assert rep["state"] == "done" and [r["result"] for r in rep["results"]] == plan
    assert rep["results"][0]["notes"] == ["문이 열려 있음"]
    assert len(rep["text"].splitlines()) == len(plan) and "문이 열려 있음" in rep["text"].splitlines()[0]
    assert "정찰을 마쳤습니다" in st["say"][0]


def test_rally_suggest_set_and_go(idx):
    if not idx.s.areas:
        pytest.skip("no areas")
    idx.rally_at = None
    pose = start_pose(idx)
    rank = M.rally_rank(idx)
    ok = [r for r in rank if r["ok"]]
    assert ok and all("복도" not in r["name"] for r in ok)
    assert [r["mean_m"] for r in ok] == sorted(r["mean_m"] for r in ok)
    r = M.rally_plan(idx, None, "suggest", pose)
    assert r["rally_point"] is None and idx.rally_at is None  # a recommendation changes nothing (design 2.1)
    assert ok[0]["name"] in r["summary"] and "정해 둔 재집결 지점은 없습니다" in r["summary"]
    g0 = M.rally_plan(idx, None, "go", pose)
    assert g0["chosen_by"] == "suggested" and g0["goal"] == ok[0]["name"] and idx.rally_at is None
    names = [a.get("이름") for a in idx.s.areas.values()]
    if "엘리베이터 앞" in names:
        assert M.rally_plan(idx, "엘리베이터", "set", pose)["rally_point"] == "엘리베이터 앞"  # the area, not O416
    far = max((a for a in idx.s.areas if idx.area_of.get(idx._pose_place(pose)) != a),
              key=lambda a: len(idx.s.areas[a]["places"]))
    name = idx.s.areas[far]["이름"]
    p = M.rally_plan(idx, name, "set", pose)
    assert p["proposal"]["kind"] == "rally_set" and idx.rally_at is None  # proposed, not yet the rally point
    M.apply_rally(idx, p)
    assert idx.rally_at["name"] == name
    g = M.rally_plan(idx, None, "go", pose)
    assert g["mission"] == "rally" and g["goal"] == name and g["chosen_by"] == "set"
    m = M.RallyMission(idx)
    st = m.start(pose)
    assert st["say"][0].startswith("재집결 지점") and m.report()["kind"] == "rally"
    assert m.control("다른 출구로 가자", pose) is None  # one rally point: nothing else to switch to
    for p in walk_route(st["route"]):
        st = m.update(p)
        if m.arrived:
            break
    assert m.state == "done" and "재집결 안내를 마칩니다" in st["say"][0]
    assert idx.area_of.get(idx._pose_place(p)) == far or min(
        np.linalg.norm(idx.place[q].center[:2] - np.asarray(p[:2])) for q in idx.s.areas[far]["places"]) < 2.5
    idx.rally_at = None
