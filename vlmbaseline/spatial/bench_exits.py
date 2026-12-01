"""Benchmark the entrances and passages tool (spatial/exits.py).

    python -m vlmbaseline.spatial.bench_exits                          # the tool, no model
    python -m vlmbaseline.spatial.bench_exits --model Qwen/Qwen3.5-9B  # + spoken questions -> exits

Tool (the whole floor and every area, from a few start poses), checked against the scene:
  listed      every exit object of the floor / area listed once, nothing else
  states      each state = the recorded state (열림 / 닫힘 / else 모름); 'open' = the objects recorded 열림
  joins       each exit joins its own area; an exit joining two areas sits between neighbouring areas
  numbers     the numbers in the summary (total, each kind, open, passages) = the counts
  nearest     nearest exits = the evacuation plan's order from the pose
Model: questions about entrances ('이 층 진입로와 탈출로 알려줘', '<구역> 출입구 알려줘', '열린 문 있어?') and
questions that are not ('가장 가까운 출구로 대피하자', '<구역> 정찰하고 보고해', '<X> 어디 있어?').
  exits       exits called for the expected area (or the floor), and the answer is the summary
  not         no exits call
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.exits import overview
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import SpatialIndex

EXIT_LABELS = ("door", "glass door", "elevator", "stairs", "staircase", "emergency exit")


def truth_exits(idx, aid=None):
    """Exit objects by the plain rule: an exit label, unless the VLM gave it a name that is no door / elevator."""
    out = []
    for o in idx.s.objects:
        nm = (o.vlm or {}).get("이름")
        if o.label not in EXIT_LABELS or (nm and not re.search(r"문|엘리베이터|승강기|계단|출구|비상구|현관", nm)):
            continue
        if aid is None or idx.area_of.get(o.place) == aid:
            out.append(o)
    return out


def recorded(o):
    st = (o.vlm or {}).get("상태") or ""
    return "열림" if "열" in st else "닫힘" if "닫" in st else "모름"


def check(idx, r, aid):
    want = truth_exits(idx, aid)
    listed = [e for es in r["by_area"].values() for e in es]
    syms = [e["symbol"] for e in listed]
    ok_listed = sorted(syms) == sorted(o.symbol for o in want) and len(set(syms)) == len(syms)
    ok_states = all(e["state"] == recorded(idx.obj[e["symbol"]]) for e in listed) and \
        sorted(r["open"]) == sorted(f"{x}" for x in r["open"]) and \
        {re.search(r"O\d+", x).group() for x in r["open"]} == {o.symbol for o in want if recorded(o) == "열림"}
    nb = {frozenset(p) for p in r["passages"]} | {frozenset(p) for p in
                                                  [[(idx.s.areas[a].get("이름")), (idx.s.areas[b].get("이름"))]
                                                   for a, ar in idx.s.areas.items() for b in ar.get("neighbours", [])]}
    ok_joins = True
    for an, es in r["by_area"].items():
        for e in es:
            if an not in e["joins"]:
                ok_joins = False
            if len(e["joins"]) == 2 and frozenset(e["joins"]) not in nb:
                ok_joins = False
    s = r["summary"]
    nums = [f"모두 {len(want)}곳"] if want else ["없습니다"]
    nums += [f"{KO.get(k, k)} {v}" for k, v in Counter(o.label for o in want).items()]
    n_open = sum(recorded(o) == "열림" for o in want)
    if n_open:
        nums.append(f"열린 문은 {n_open}곳")
    if aid is None:
        nums.append(f"통로는 {len(r['passages'])}곳")
    ok_numbers = all(x in s for x in nums)
    return dict(listed=ok_listed, states=ok_states, joins=ok_joins, numbers=ok_numbers, missing=[x for x in nums if x not in s])


def tool_bench(idx, name, rng, n_pose=5):
    rows = []
    for k in range(n_pose):
        pose = nav.pose_from_T(rng.choice(idx.s.keyframes).world_T_sensor)
        idx.pose = pose
        r = overview(idx)
        c = check(idx, r, None)
        plan = M.evac_plan(idx, None, pose)
        want = ([{"goal": plan["goal"], "walking_m": plan["walking_m"]}] + plan["others"])[:3] if "goal" in plan else []
        got = r.get("nearest_exits", [])
        c["nearest"] = [g["goal"] for g in got] == [g["goal"] for g in want]
        rows.append(dict(scene=name, area=None, **c))
        if k == 0:
            for aid in idx.s.areas:
                ra = overview(idx, aid)
                rows.append(dict(scene=name, area=aid, nearest=True, **check(idx, ra, aid)))
    idx.pose = None
    return rows


def questions(idx, rng, n):
    names = [r.get("이름") for r in idx.s.areas.values() if r.get("이름")]
    names = [x for x in names if names.count(x) == 1]
    labels = [l for l in KO if 1 <= idx.labels.get(l, 0) <= 10]
    floor = ["이 층 진입로와 탈출로 알려줘.", "출입구 어디 어디 있어?", "열린 문 있어?", "이 층에 나가는 문이 몇 개야?"]
    out = []
    for _ in range(n):
        out.append((rng.choice(floor), None))
        a = rng.choice(names)
        out.append((rng.choice([f"{a} 출입구 알려줘.", f"{a}에서 나가는 문 어디 있어?"]), a))
        out.append(("가장 가까운 출구로 대피하자.", "none"))
        out.append((f"{rng.choice(names)} 정찰하고 보고해.", "none"))
        out.append((f"{KO[rng.choice(labels)]} 어디 있어?", "none"))
    return out


def with_model(idx, name, agent, rng, n):
    rows = []
    for q, area in questions(idx, rng, n):
        pose = nav.pose_from_T(rng.choice(idx.s.keyframes).world_T_sensor)
        ans, tr = agent.ask(q, pose=pose)
        calls = [t for t in tr if t["tool"] == "exits"]
        if area == "none":
            ok = not calls
        else:
            want = None if area is None else idx._area_arg(area)
            ok = any((t["args"].get("area") in (None, "") and want is None) or
                     (t["args"].get("area") not in (None, "") and want is not None and idx._area_arg(t["args"]["area"]) == want)
                     for t in calls) and any(isinstance(t["result"], dict) and t["result"].get("summary") == ans for t in calls)
        rows.append(dict(scene=name, kind="not" if area == "none" else "exits", q=q, ok=ok,
                         calls=[t["args"] for t in calls], tools=[t["tool"] for t in tr], answer=ans))
        print(f"[{'OK' if ok else '--'}] {rows[-1]['kind']:5s} {name} {q} -> {rows[-1]['calls']} {ans[:90]!r}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--m", type=int, default=3, help="question rounds per scene for the model")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/exits")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows, agent_rows = [], []
    model = proc = None
    if a.model:
        from vlmbaseline.bench.run import load
        proc, model = load(a.model, "4bit")
    for name in a.scenes:
        s = load_export(Path("data") / name)
        attach_vlm(s, Path(a.aug) / name / "objects_vlm.json")
        attach_areas(s, Path(a.aug) / name / "areas_vlm.json")
        idx = SpatialIndex(s)
        rows += tool_bench(idx, name, rng)
        if model is not None:
            from vlmbaseline.spatial.agent import Agent
            agent_rows += with_model(idx, name, Agent(proc, model, idx), rng, a.m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "tool.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    summ = {"cases": len(rows), "floor": sum(r["area"] is None for r in rows), "areas": sum(r["area"] is not None for r in rows)}
    for k in ("listed", "states", "joins", "numbers", "nearest"):
        summ[k] = f"{sum(r[k] for r in rows)}/{len(rows)}"
    if agent_rows:
        with open(out / "model.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in agent_rows)
        for k in ("exits", "not"):
            v = [r["ok"] for r in agent_rows if r["kind"] == k]
            summ[f"model_{k}"] = f"{sum(v)}/{len(v)}"
    print(json.dumps(summ, ensure_ascii=False))
    bad = [r for r in rows if not all(r[k] for k in ("listed", "states", "joins", "numbers", "nearest"))]
    for r in bad[:10]:
        print("BAD", json.dumps(r, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
