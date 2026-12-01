"""Entrances and passages (spatial/exits.py) on the lab scene."""
import re
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def idx():
    root = Path("data") / "lab_03"
    if not root.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import attach_areas, attach_vlm, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export(root)
    for f, fn in (("objects_vlm.json", attach_vlm), ("areas_vlm.json", attach_areas)):
        p = Path("outputs/augmented/lab_03") / f
        if p.exists():
            fn(s, p)
    return SpatialIndex(s)


def test_floor_summary_counts(idx):
    from vlmbaseline.spatial.exits import exit_objects, overview
    r = overview(idx)
    objs = exit_objects(idx)
    assert r["exits"]["total"] == len(objs) == sum(len(v) for v in r["by_area"].values())
    assert f"모두 {len(objs)}곳" in r["summary"] if objs else "없습니다" in r["summary"]
    assert f"통로는 {len(r['passages'])}곳" in r["summary"]
    opened = {re.search(r"O\d+", x).group() for x in r["open"]}
    assert opened == {o.symbol for o in objs if "열" in ((o.vlm or {}).get("상태") or "")}


def test_area_and_nearest(idx):
    from vlmbaseline.spatial import nav
    from vlmbaseline.spatial.exits import overview
    if not idx.s.areas:
        pytest.skip("no areas")
    aid = next(iter(idx.s.areas))
    r = overview(idx, aid)
    assert all(idx.area_of.get(idx.obj[e["symbol"]].place) == aid for es in r["by_area"].values() for e in es)
    assert "nearest_exits" not in r
    r = overview(idx, pose=nav.pose_from_T(idx.s.keyframes[100].world_T_sensor))
    w = [n["walking_m"] for n in r["nearest_exits"]]
    assert w == sorted(w)


def test_answer_is_the_summary():
    from vlmbaseline.spatial.agent import Agent
    tr = [{"tool": "exits", "args": {}, "result": {"summary": "이 층의 출입구는 문 2, 모두 2곳입니다."}}]
    assert Agent._mission_answer("문이 세 개 있습니다", tr) == "이 층의 출입구는 문 2, 모두 2곳입니다."
