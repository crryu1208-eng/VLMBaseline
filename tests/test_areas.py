from pathlib import Path

import pytest

from vlmbaseline.spatial.areas import split_areas


@pytest.mark.parametrize("scene", ["lab_03", "library_merged"])
def test_split_areas(scene):
    root = Path("data") / scene
    if not root.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    idx = SpatialIndex(load_export(root))
    areas = split_areas(idx, radius=7.0)
    every = [p for ps in areas.values() for p in ps]
    assert sorted(every) == sorted(idx.adj) and len(every) == len(set(every))  # each place in exactly one area
    for ps in areas.values():
        assert len(ps) >= 12
        inside, seen, todo = set(ps), set(), [ps[0]]
        while todo:  # connected inside the area
            u = todo.pop()
            if u not in seen:
                seen.add(u)
                todo += [v for v, _ in idx.adj[u] if v in inside]
        assert seen == inside


def _corridor(xs, jitter=0.0, island=()):
    """A place graph along x (1 m apart, each place a 1 m square), plus a separate piece at `island`."""
    from types import SimpleNamespace

    import numpy as np
    place, adj = {}, {}
    pts = [(f"p{i}", x + jitter, 0.0) for i, x in enumerate(xs)] + [(f"i{i}", x, 50.0) for i, x in enumerate(island)]
    for pid, x, y in pts:
        sq = np.array([[x - .5, y - .5, 0], [x + .5, y - .5, 0], [x + .5, y + .5, 0], [x - .5, y + .5, 0]])
        place[pid] = SimpleNamespace(center=np.array([x, y, 0.0]), boundary=sq)
        adj[pid] = []
    for group in ([p for p in pts if p[0][0] == "p"], [p for p in pts if p[0][0] == "i"]):
        for (a, *_), (b, *_) in zip(group, group[1:]):
            adj[a].append((b, 1.0))
            adj[b].append((a, 1.0))
    return SimpleNamespace(adj=adj, place=place, s=SimpleNamespace(objects=[], keyframes=[]))


def test_a_new_version_keeps_the_base_areas():
    from vlmbaseline.maps.augment import plan_areas
    base = _corridor(range(30))
    base_areas = {1: {"places": [f"p{i}" for i in range(15)], "이름": "앞 복도", "ok": True},
                  2: {"places": [f"p{i}" for i in range(15, 30)], "이름": "뒤 복도", "ok": True}}
    # walked again (places moved 0.2 m) and further: 15 more places, and a piece off the graph
    new = _corridor(range(45), jitter=0.2, island=(0, 1, 2))
    areas, jobs = plan_areas(base, base_areas, new)
    assert areas[1]["이름"] == "앞 복도" and areas[1]["places"] == sorted(f"p{i}" for i in range(15))
    assert areas[2]["이름"] == "뒤 복도"
    assert {f"p{i}" for i in range(30, 33)} <= set(areas[2]["places"])  # within 3.5 m of walking: joins
    assert jobs == [3] and areas[3]["ok"] is False and set(areas[3]["places"]) == {f"p{i}" for i in range(33, 45)}
    assert not any(p.startswith("i") for a in areas.values() for p in a["places"])  # islands: no area
    assert areas[2]["neighbours"] == [1, 3]
    # a short extension (under 12 places beyond the attach distance) joins the area it touches
    areas, jobs = plan_areas(base, base_areas, _corridor(range(38), jitter=0.2))
    assert jobs == [] and set(areas) == {1, 2} and "p37" in areas[2]["places"]
