"""One block state for every route (SpatialIndex.blocks): guidance, Follower, search, recon go around a reported
block or hold, the anchor of a report stays on the reporter's route, clearing restores the route."""
from pathlib import Path

import numpy as np
import pytest

from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.follow import Follower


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


def kf(idx, i):
    return nav.pose_from_T(idx.s.keyframes[i].world_T_sensor)


def no_closed(idx, path):
    """A route never enters a closed place (the one it starts on may be: the user stands there)."""
    closed = idx.blocks.closed_places()
    return not any(q in closed for q in path[1:])


@pytest.fixture(scope="module")
def detour(idx):
    """(pose, goal, route m before) where a block reported at the start of the route leaves a way round that is
    at least 5 m longer: the corridor is shut and the route goes by another passage (the round corridor)."""
    ring = [a for a, r in idx.s.areas.items() if r.get("이름") == "원형 복도"]
    for k in range(0, len(idx.s.keyframes), 20):
        pose = kf(idx, k)
        if ring and idx.area_of.get(idx._pose_place(pose)) != ring[0]:
            continue
        for o in idx.s.objects[::3]:
            f = Follower(idx, goal=o.symbol)
            try:
                f.start(pose)
            except ValueError:
                continue
            before = f.total
            idx.report_block(pose, ahead=f.ahead())
            r = f.update(pose)
            ok = not r.get("no_way") and r.get("rerouted") and r["remaining_m"] > before + 5.0
            idx.blocks.reset()
            if ok:
                return pose, o.symbol, before
    pytest.skip("no block with a way round on this map")


def test_guide_and_follower_go_around_a_block(idx, detour):
    pose, goal, before = detour
    idx.pose = pose
    g0 = idx.guide_me(goal=goal)
    f = Follower(idx, goal=goal)
    st = f.start(pose)
    rev0, path0 = st["route_revision"], list(f.path)
    rec = idx.report_block(pose, ahead=f.ahead(), reporter="A", map_version="v1")
    assert rec["status"] == "active" and rec["reporter"] == "A" and rec["map_version"] == "v1" and rec["places"]
    assert len(rec["segment"]) == 2 and rec["revision"] == idx.blocks.revision
    assert set(rec["places"]) & set(path0[1:])  # the block is on the route it was reported on
    r = f.update(pose)  # the next update re-plans around it
    assert r["rerouted"] and r["say"][0].startswith("막힌 곳을 피해 다시 안내합니다.")
    assert r["route_revision"] > rev0 and no_closed(idx, f.path)
    # the sentence, the drawn route and the remaining distance are of the same new route
    assert r["route"] == [[round(float(x), 2), round(float(y), 2)] for x, y in f.line]
    assert r["remaining_m"] == round(f.total, 1) and f"{nav.half_m(f.total)} m" in r["say"][0]
    assert f.total > before + 5.0
    g1 = idx.guide_me(goal=goal)  # guidance asked now takes the same way round
    assert g1["walking_m"] > g0["walking_m"] + 5.0
    dist, prev = idx._dijkstra(idx._pose_place(pose))
    assert no_closed(idx, idx._path(prev, idx._pose_place(pose), idx.obj[goal].place))


def test_no_way_holds_and_never_routes_through(idx):
    pose = kf(idx, 100)
    o = next(o for o in idx.s.objects[::-1] if Follower(idx, goal=o.symbol)._walk_now(pose)[1] > 8.0)
    idx.pose = pose
    f = Follower(idx, goal=o.symbol)
    f.start(pose)
    # every way into the goal's place shut (its neighbours), the place itself open
    idx.blocks.add({v for v, _ in idx.adj[o.place]}, reporter="B")
    r = idx.guide_me(goal=o.symbol)
    assert r["reachable"] is False and r["blocked"] and "error" in r and "steps" not in r
    st = f.update(pose)
    assert st["no_way"] and st["route"] == [] and st["remaining_m"] is None and "길이 없습니다" in st["say"][0]
    assert f.update(pose)["say"] == []  # said once; holding
    with pytest.raises(ValueError):
        Follower(idx, goal=o.symbol).start(pose)
    # the goal's own place closed (a report beside it, without a route)
    idx.blocks.reset()
    rec = idx.report_block((*idx.place[o.place].center[:2], 0.0))
    assert "error" not in rec and o.place in rec["places"]
    assert idx.guide_me(goal=o.symbol)["blocked"]
    st = f.update(pose)
    assert st["no_way"] and st["route"] == []


def test_report_without_route_far_from_places_is_not_placed(idx):
    c = np.array([idx.place[q].center[:2] for q in idx.adj])
    far = c.max(axis=0) + 10.0
    r = idx.report_block((float(far[0]), float(far[1]), 0.0))
    assert "error" in r and idx.blocks.revision >= 0 and not idx.blocks.active()


def test_search_and_recon_plans_after_a_block(idx, detour):
    pose, goal, _ = detour
    idx.pose = pose
    m0 = M.SearchMission(idx, "fire extinguisher, trash can")
    st0 = m0.start(pose)
    p0 = M.plan(idx, "fire extinguisher, trash can", pose=pose)
    r0 = M.recon_plan(idx, None, pose)
    rec = idx.report_block(pose, ahead=m0.f.ahead())  # on the way to the first target
    m = M.SearchMission(idx, "fire extinguisher, trash can")
    st = m.start(pose)
    assert st["route_revision"] > st0["route_revision"] and no_closed(idx, m.f.path)
    order = [o for o in m.order]
    for a, b in zip([None] + order[:-1], order):  # every leg of the order avoids the block
        src = idx._pose_place(pose) if a is None else a.place
        dist, prev = idx._dijkstra(src)
        assert b.place in dist and no_closed(idx, idx._path(prev, src, b.place))
    p1 = M.plan(idx, "fire extinguisher, trash can", pose=pose)
    assert p1["walking_m"] >= p0["walking_m"] - 0.05
    assert p1["count"] <= p0["count"]
    assert not any(o.place in rec["places"] for o in order)
    r1 = M.recon_plan(idx, None, pose)
    assert r1["walking_m"] >= r0["walking_m"] - 0.05
    rm = M.ReconMission(idx)
    st = rm.start(pose)
    if rm.f is not None:
        assert no_closed(idx, rm.f.path)
    # a running search whose route the block now crosses re-plans on its next update
    idx.blocks.reset()
    m2 = M.SearchMission(idx, "fire extinguisher, trash can")
    s2 = m2.start(pose)
    idx.report_block(pose, ahead=m2.f.ahead())
    u = m2.update(pose)
    assert (u.get("rerouted") and u["route_revision"] > s2["route_revision"] and no_closed(idx, m2.f.path)) or \
        m2.results[-1]["result"] == "blocked"


def test_anchor_stays_on_the_route_not_across_a_wall(idx):
    """Two places close in a straight line but far apart walking (a wall between): a report on a route through one
    never closes the other, even when the point said is nearer to it."""
    ids = list(idx.adj)
    c = np.array([idx.place[q].center[:2] for q in ids])
    pair = None
    for i, a in enumerate(ids):
        dd = np.linalg.norm(c - c[i], axis=1)
        d, _ = idx._dijkstra(a)
        j = next((j for j in np.argsort(dd)[1:8] if dd[j] < 2.0 and d.get(ids[j], 1e9) > 3 * dd[j] + 3), None)
        if j is not None:
            pair = (a, ids[j])
            break
    if pair is None:
        pytest.skip("no places across a wall")
    a, w = pair
    da, prev_a = idx._dijkstra(a)
    # a route through a: from a place ~3 m before it to one ~3 m after (the far end of a shortest path through a)
    src = min((q for q in da if 2.5 < da[q] < 4.0), key=lambda q: da[q], default=None)
    if src is None:
        pytest.skip("no start near the place")
    ds, prev_s = idx._dijkstra(src)
    ends = sorted((q for q in ds if ds[q] - da.get(q, 1e9) > ds[a] - 0.05 and ds[q] < ds[a] + 4.0), key=lambda q: -ds[q])
    path = next((pa for pa in (idx._path(prev_s, src, q) for q in ends) if a in pa and w not in pa), None)
    if path is None:
        pytest.skip("no route through the place")
    pose = (*idx.place[src].center[:2], 0.0)
    point = idx.place[w].center[:2] + 0.3 * (idx.place[a].center[:2] - idx.place[w].center[:2])
    nearest = ids[int(np.linalg.norm(c - point, axis=1).argmin())]
    assert nearest == w  # the place nearest the point is the one across the wall
    rec = idx.report_block(pose, ahead=(point, path[1:]))
    assert "error" not in rec and w not in rec["places"]
    d_route = {}
    for q in path[1:]:
        for p, x in idx._dijkstra(q, closed=())[0].items():
            d_route[p] = min(d_route.get(p, 1e9), x)
    assert all(d_route[p] <= 1.5 + 2.5 for p in rec["places"])  # near the route (anchor on it or one edge off)
    seg = [tuple(v) for v in rec["segment"]]
    assert all(any(np.allclose(v, idx.place[q].center[:2], atol=0.01) for q in path) for v in seg)


def test_clearing_restores_the_route_and_bumps_the_revision(idx, detour):
    pose, goal, before = detour
    idx.pose = pose
    g0 = idx.guide_me(goal=goal)
    f = Follower(idx, goal=goal)
    f.start(pose)
    rec = idx.report_block(pose, ahead=f.ahead(), reporter="A")
    f.update(pose)
    assert f.total > before + 5.0
    rev = idx.blocks.revision
    idx.blocks.clear(rec["block_id"], by="leader")
    assert idx.blocks.revision == rev + 1 and rec["status"] == "cleared" and rec["revision"] == rev + 1
    assert not idx.blocks.closed_places() and rec["block_id"] in idx.blocks.records  # kept, not deleted
    assert idx.guide_me(goal=goal)["walking_m"] == g0["walking_m"]
    r = f.update(pose)  # the running guidance takes the shorter way again
    assert r["rerouted"] and "열려" in r["say"][0] and abs(f.total - before) < 0.05
    # a resent report with the same id does not add a block again
    again = idx.blocks.add(rec["places"], block_id=rec["block_id"])
    assert again is rec and idx.blocks.revision == rev + 1
    idx.blocks.set_status(rec["block_id"], "recheck")  # not confirmed for long: still closed
    assert set(rec["places"]) <= idx.blocks.closed_places()


def test_route_revision_only_when_the_block_is_on_the_path(idx, detour):
    pose, goal, _ = detour
    f = Follower(idx, goal=goal)
    st = f.start(pose)
    r0 = st["route_revision"]
    # a block far from the route: same route, same revision
    far = max(idx.adj, key=lambda q: min(np.linalg.norm(idx.place[q].center[:2] - p) for p in f.line))
    idx.blocks.add([far])
    r = f.update(pose)
    assert r["route_revision"] == r0 and not r.get("rerouted")
    idx.report_block(pose, ahead=f.ahead())
    r = f.update(pose)
    assert r["route_revision"] > r0 and r["rerouted"]


def test_evac_mission_anchor_and_shared_block(idx, detour):
    """An evacuation's '막혔어' goes into idx.blocks; plain guidance of another user re-plans from the same state."""
    goals = M.evac_goals(idx)
    if not goals:
        pytest.skip("no exits on this map")
    from tests.test_mission import far_pose, walk_route
    p = far_pose(idx, goals)
    if p is None:
        pytest.skip("no start with a way round")
    m = M.EvacMission(idx, user="A")
    st = m.start(p)
    pts = walk_route(st["route"])
    for q in pts[:len(pts) // 3]:
        m.update(q)
    here = pts[len(pts) // 3 - 1]
    ahead = set(m.f.ahead()[1])
    st = m.control("길이 막혔어", here)
    rec = idx.blocks.records[m.blocks[0]["block_id"]]
    assert rec["reporter"] == "A" and set(rec["places"]) & (ahead | {v for q in ahead for v, _ in idx.adj[q]})
    assert no_closed(idx, m.f.path) and st["route_revision"]
    # another evacuation started with the shared copy (no id) does not add the block twice
    n = len(idx.blocks.records)
    m2 = M.EvacMission(idx, blocks=[{"xy": rec["xy"], "places": rec["places"], "by": "A"}])
    m2.start(p)
    assert len(idx.blocks.records) == n and [b["by"] for b in m2.blocks] == ["A"]
    # cleared: an old shared copy does not bring it back
    idx.blocks.clear(rec["block_id"])
    m3 = M.EvacMission(idx, blocks=[{"xy": rec["xy"], "places": rec["places"], "by": "A"}])
    m3.start(p)
    assert not idx.blocks.closed_places() and m3.blocks == []
