"""Entrances and passages of the floor ('이 층 진입로와 탈출로 알려줘', '사무실 출입구 어디야?', '열린 문 있어?').

Everything from the map, in code: the exits (door, glass door, elevator, stairs; not one the VLM named otherwise)
with the state seen when the scene was recorded (열림 / 닫힘 / 모름) and the areas each one joins (the areas of
the places within join_m of it), the passages between areas (neighbouring areas), and, when the user's position is
known, the nearest exits by walking (the evacuation goals). The answer sentence is written here too (`summary`), so
the numbers said are the numbers counted.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial.follow import josa, ko_name
from vlmbaseline.spatial.names import KO


def exit_objects(idx):
    return [o for o in idx.s.objects if o.label in M.EXIT_OBJ and
            (not (o.vlm or {}).get("이름") or M.EXIT_NAME.search(o.vlm["이름"]))]


def state_of(o):
    st = (o.vlm or {}).get("상태") or ""
    if "열림" in st or "열려" in st:
        return "열림"
    if "닫힘" in st or "닫혀" in st:
        return "닫힘"
    return "모름"


def joins(idx, o, join_m=1.5):
    """Names of the areas an exit joins: the areas of the graph places within join_m of it."""
    ids = list(idx.adj)
    c = np.array([idx.place[p].center[:2] for p in ids])
    d = np.linalg.norm(c - o.center[:2], axis=1)
    aids = []
    for k in np.argsort(d):
        if d[k] > join_m and aids:
            break
        a = idx.area_of.get(ids[k])
        if a is not None and a not in aids:
            aids.append(a)
        if d[k] > join_m:  # nothing within join_m: the nearest place's area only
            break
    return [idx.s.areas[a].get("이름") or f"구역 {a}" for a in aids]


def name_of(o):
    return f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"


def passages(idx, aids=None):
    """Neighbouring area pairs (names), each once; only pairs with an area in aids when given."""
    out, seen = [], set()
    for a, r in idx.s.areas.items():
        for b in r.get("neighbours", []):
            key = tuple(sorted((a, b)))
            if key in seen or b not in idx.s.areas or (aids is not None and a not in aids and b not in aids):
                continue
            seen.add(key)
            out.append([idx.s.areas[key[0]].get("이름") or f"구역 {key[0]}",
                        idx.s.areas[key[1]].get("이름") or f"구역 {key[1]}"])
    return out


def _kinds(objs):
    c = Counter(ko_name(None, o.label) for o in objs)
    return ", ".join(f"{k} {v}" for k, v in c.items())


def overview(idx, area=None, pose=None, k_near=3):
    """The tool result: exits by area with state and joined areas, open ones, passages, nearest exits, summary."""
    aid = idx._area_arg(area) if area not in (None, "") else None
    objs = exit_objects(idx)
    if aid is not None:
        objs = [o for o in objs if idx.area_of.get(o.place) == aid]
    by_area = {}
    for o in objs:
        a = idx.area_of.get(o.place)
        an = (idx.s.areas.get(a) or {}).get("이름") or (f"구역 {a}" if a is not None else "구역 밖")
        by_area.setdefault(an, []).append({"symbol": o.symbol, "kind": KO.get(o.label, o.label), "name": name_of(o),
                                           "state": state_of(o), "joins": joins(idx, o)})
    states = Counter(state_of(o) for o in objs)
    open_ = [o for o in objs if state_of(o) == "열림"]
    pas = passages(idx, None if aid is None else {aid})
    r = {"area": (idx.s.areas[aid].get("이름") or f"구역 {aid}") if aid is not None else None,
         "exits": {"total": len(objs), "kinds": dict(Counter(KO.get(o.label, o.label) for o in objs)),
                   "states": dict(states)},
         "by_area": by_area, "open": [name_of(o) for o in open_], "passages": pas,
         "note": "states are as seen when the scene was recorded; say the summary as it is"}
    pose = pose or idx.pose
    near = []
    if pose is not None and aid is None:
        goals = M.evac_goals(idx)
        if goals:
            dist, _ = idx._dijkstra(idx._pose_place(pose))
            w = sorted(((M.goal_walk(idx, dist, c), c["name"]) for c in goals), key=lambda t: t[0])
            near = [{"goal": n, "walking_m": round(float(x), 1)} for x, n in w if np.isfinite(x)][:k_near]
        r["nearest_exits"] = near
    r["summary"] = summary(r, objs, open_)
    return r


def summary(r, objs, open_):
    where = f"{r['area']}의 " if r["area"] else "이 층의 "
    if not objs:
        txt = f"{where}지도에는 문·유리문·엘리베이터가 없습니다."
    else:
        st = r["exits"]["states"]
        parts = [f"{k} {v}" for k, v in (("닫힘", st.get("닫힘")), ("열림", st.get("열림")), ("상태 모름", st.get("모름"))) if v]
        txt = f"{where}출입구는 {_kinds(objs)}, 모두 {len(objs)}곳입니다({', '.join(parts)})."
        if open_:
            ex = []
            for o in open_[:4]:
                j = next(e["joins"] for es in r["by_area"].values() for e in es if e["symbol"] == o.symbol)
                ex.append(name_of(o) + (f": {' - '.join(j)}" if len(j) > 1 else f": {j[0]}" if j else ""))
            txt += f" 열린 문은 {len(open_)}곳입니다({'; '.join(ex)})."
        if r["area"]:
            txt += " " + "; ".join(f"{e['name']} {e['state']}" + (f", {' - '.join(e['joins'])} 사이" if len(e["joins"]) > 1 else "")
                                   for es in r["by_area"].values() for e in es[:6]) + "."
    if r["area"]:
        nb = sorted({b if a == r["area"] else a for a, b in r["passages"]})
        if nb:
            txt += f" {josa(r['area'], ('은', '는'))} {', '.join(nb)}{'와' if _vowel(nb[-1]) else '과'} 이어져 있습니다."
    else:
        txt += f" 구역 사이 통로는 {len(r['passages'])}곳입니다."
    if r.get("nearest_exits"):
        txt += " 지금 위치에서 가까운 탈출 지점은 " + ", ".join(
            f"{n['goal']} (지금 있는 곳)" if n["walking_m"] < 1.0 else f"{n['goal']} {n['walking_m']:g} m"
            for n in r["nearest_exits"]) + "입니다."
    elif r["area"] is None and "nearest_exits" in r:
        txt += " 출구로 표시된 곳이 없어 탈출 지점은 정할 수 없습니다."
    return txt + " 문 상태는 녹화할 때 본 것입니다." if objs else txt


def _vowel(word):
    ch = (word or " ")[-1]
    return not ("가" <= ch <= "힣") or (ord(ch) - 0xAC00) % 28 == 0
