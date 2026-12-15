"""Benchmark the rally (재집결) point and guidance (spatial/mission.py rally_plan, RallyMission).

    python -m vlmbaseline.spatial.bench_rally [--n 30]                   # the code, no model
    python -m vlmbaseline.spatial.bench_rally --model Qwen/Qwen3.5-9B    # + spoken commands -> rally

Recommendation (each scene), checked by a computation of its own (a Dijkstra from every place of each area):
  suggest     every area's mean / farthest walk from the floor, the 'ok' flags (no corridor, at least the median
              size, reached from 90 % of the floor) and the recommended area = the ok area with the smallest mean
Guidance: a trial = a start keyframe and a rally point (a named area, or an object of a label one time in three)
set by '<곳>으로 하자'; then '재집결하자' (no place said) guides there. A simulated user walks the route (pose every
0.3 m, 0.15 m noise), saying '길이 막혔어' once on half the trials, or '그만' on one trial in ten.
  goal        the guidance goes to the point that was set (not to another one)
  arrived     the walk ended at the point (in the area or within 2.5 m), or with 'no way' when, with the closed
              places, the point cannot be reached (checked separately); a cancelled trial ends 'cancelled'
  avoided     after a block, no pose within 0.9 m of the block point lies beyond it (as in bench_evac)
Model: rally commands (go with / without a place, set a place, ask where) and other questions (evacuation, area
info, guidance, search).
  rally       rally called with the expected mode and place, and the answer is its summary
  not         no rally call
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.bench_evac import walk
from vlmbaseline.spatial.follow import josa
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import SpatialIndex


def check_suggest(idx):
    """The ranking against a plain computation: per area, min over its places of each place's own Dijkstra."""
    places = list(idx.adj)
    size = {a: [p for p in r.get("places", []) if p in idx.adj] for a, r in idx.s.areas.items()}
    med = float(np.median([len(v) for v in size.values() if v]))
    cache = {}
    mine = {}
    for a, ps in size.items():
        if not ps:
            continue
        best = {}
        for q in ps:
            if q not in cache:
                cache[q] = idx._dijkstra(q)[0]
            for p, d in cache[q].items():
                best[p] = min(best.get(p, np.inf), d)
        reach = [best[p] for p in places if p in best]
        nm = " ".join([idx.s.areas[a].get("이름") or "", idx.s.areas[a].get("종류") or ""])
        mine[a] = dict(mean=round(float(np.mean(reach)), 1), max=round(float(np.max(reach)), 1),
                       ok="복도" not in nm and len(ps) >= med and len(reach) >= 0.9 * len(places))
    rank = M.rally_rank(idx)
    same = all(abs(r["mean_m"] - mine[r["area"]]["mean"]) <= 0.051 and abs(r["max_m"] - mine[r["area"]]["max"]) <= 0.051
               and r["ok"] == mine[r["area"]]["ok"] for r in rank) and len(rank) == len(mine)
    ok = [a for a in mine if mine[a]["ok"]]
    want = min(ok, key=lambda a: mine[a]["mean"]) if ok else min(mine, key=lambda a: mine[a]["mean"])
    idx.rally_at = None
    r = M.rally_plan(idx, None, "suggest")
    top = abs(mine[want]["mean"] - mine[[x["area"] for x in rank][0]]["mean"]) <= 0.051
    first = r["suggest"][0]["name"]  # a recommendation sets nothing (rally_point stays None)
    out = dict(areas=len(mine), ok_areas=len(ok), recommended=first, want=idx.s.areas[want].get("이름"),
               suggest=same and top and first == rank[0]["name"], summary=r["summary"])
    idx.rally_at = None
    return out


def points(idx, rng):
    named = [r.get("이름") for r in idx.s.areas.values() if r.get("이름")]
    named = [n for n in named if named.count(n) == 1]
    labels = [l for l in KO if 1 <= idx.labels.get(l, 0) <= 10 and l not in ("book", "paper", "sticky note")]
    return named, labels


def at_point(idx, g, pose):
    if g["kind"] == "area":
        return idx.area_of.get(idx._pose_place(pose)) == g["ref"] or \
            min(float(np.linalg.norm(idx.place[q].center[:2] - np.asarray(pose[:2]))) for q in idx.s.areas[g["ref"]]["places"]) <= 2.5
    return float(np.linalg.norm(idx.obj[g["ref"]].center[:2] - np.asarray(pose[:2]))) <= 2.5


def executor(idx, name, rng, nrng, n):
    rows = []
    named, labels = points(idx, rng)
    t = 0
    while len(rows) < n and t < 20 * n:
        t += 1
        idx.rally_at = None
        idx.blocks.reset()  # each trial on the open map
        pose = nav.pose_from_T(rng.choice(idx.s.keyframes).world_T_sensor)
        point = KO[rng.choice(labels)] if (t % 3 == 0 and labels) else rng.choice(named)
        try:
            M.apply_rally(idx, M.rally_plan(idx, point, "set", pose))  # the server's confirmation, here at once
        except (KeyError, ValueError):
            continue
        g = dict(idx.rally_at)
        plan = M.rally_plan(idx, None, "go", pose)
        if "error" in plan:
            continue
        m = M.RallyMission(idx)
        st = m.start(pose)
        if m.arrived or m.f.total < 8.0:
            continue
        what = "cancel" if len(rows) % 10 == 9 else rng.choice(["block", "none"])
        goal_ok = plan["chosen_by"] == "set" and plan["goal"] == g["name"] and m.goal == g
        said_at, avoided, past_m = None, True, np.inf
        if what != "none":
            pose, _, st = walk(idx, m, st, nrng, stop_at=rng.uniform(0.25, 0.6))
            if not m.arrived:
                st = m.control("길이 막혔어" if what == "block" else "그만", pose)
                if what == "block" and m.blocks:
                    said_at = (np.asarray(pose[:2]), np.asarray(m.blocks[0]["xy"]))
        if not m.arrived:
            pose, walked, st = walk(idx, m, st, nrng)
            if said_at is not None:
                a, b = said_at
                for p in walked:
                    xy = np.asarray(p[:2])
                    if np.linalg.norm(xy - a) <= 1.5 or idx._pose_place(p) not in idx.blocks.closed_places():
                        continue
                    v = b - a
                    if np.linalg.norm(v) > 1e-6 and np.dot(xy - a, v) / np.dot(v, v) > 1.0:
                        avoided = False
                        past_m = min(past_m, float(np.linalg.norm(xy - b)))
        no_way_ok = None
        if m.state == "no_way":
            no_way_ok = M.nearest_goal(idx, idx._pose_place(pose), [g])[0] is None
        arrived = (m.state == "done" and at_point(idx, g, pose)) or bool(no_way_ok) or \
            (what == "cancel" and m.state == "cancelled")
        gxy = idx.obj[g["ref"]].center[:2] if g["kind"] == "object" else None
        goal_to_block = round(float(np.linalg.norm(gxy - said_at[1])), 2) if gxy is not None and said_at else None
        rows.append(dict(scene=name, point=point, goal=g["name"], what=what, state=m.state, goal_ok=goal_ok,
                         goal_to_block_m=goal_to_block,
                         arrived=arrived, no_way_ok=no_way_ok, blocked=said_at is not None, avoided=avoided,
                         past_block_m=past_m, reroutes=m.reroutes, plan_m=round(m.plan_m, 1),
                         walked_m=round(m.walked_m, 1)))
    idx.rally_at = None
    return rows


# ---------------------------------------------------------------- model
def commands(idx, rng, n):
    """(question, expected (mode, area name or label or None)) or (question, 'none')."""
    named, labels = points(idx, rng)
    out = []
    for _ in range(n):
        out.append((rng.choice(["재집결하자.", "다들 다시 모이자.", "재집결 지점으로 안내해 줘."]), ("go", None)))
        a = rng.choice(named)
        out.append((rng.choice([f"{a}에서 다시 모이자.", f"모두 {josa(a, ('으로', '로'))} 집결하자."]), ("go", a)))
        a = rng.choice(named)
        out.append((f"재집결 지점은 {josa(a, ('으로', '로'))} 하자.", ("set", a)))
        out.append((rng.choice(["어디서 모이는 게 좋아?", "재집결 지점 추천해 줘."]), ("suggest", None)))
        a = rng.choice(named)
        out.append((f"{josa(a, ('으로', '로'))} 대피하자.", "none"))
        out.append((f"{josa(rng.choice(named), ('은', '는'))} 어떤 곳이야?", "none"))
        out.append((f"여기서 {rng.choice(named)}까지 어떻게 가?", "none"))
        out.append((f"{KO[rng.choice(labels)]} 다 찾아줘.", "none"))
    return out


def with_model(idx, name, agent, rng, n):
    rows = []
    for q, want in commands(idx, rng, n):
        idx.rally_at = None
        idx.blocks.reset()  # each trial on the open map
        pose = nav.pose_from_T(rng.choice(idx.s.keyframes).world_T_sensor)
        ans, tr = agent.ask(q, pose=pose)
        calls = [t for t in tr if t["tool"] == "rally"]
        if want == "none":
            ok = not calls
        else:
            mode, place = want
            ok = False
            for t in calls:
                r = t["result"]
                if not isinstance(r, dict) or "error" in r or t["args"].get("mode") != mode:
                    continue
                got = t["args"].get("point")
                if place is None:
                    ok = got is None
                else:
                    try:
                        ok = got is not None and M._rally_goal(idx, got, pose) == M._rally_goal(idx, place, pose)
                    except (KeyError, ValueError):
                        ok = False
                ok = ok and r.get("summary") == ans
        rows.append(dict(scene=name, kind="not" if want == "none" else "rally", want=want, q=q, ok=ok,
                         calls=[t["args"] for t in calls], tools=[t["tool"] for t in tr], answer=ans))
        print(f"[{'OK' if ok else '--'}] {rows[-1]['kind']:5s} {name} {q} -> {rows[-1]['calls']} {rows[-1]['tools']} "
              f"{ans[:80]!r}", flush=True)
    idx.rally_at = None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--n", type=int, default=30, help="guidance trials per scene")
    ap.add_argument("--model", default=None)
    ap.add_argument("--m", type=int, default=3, help="command rounds per scene for the model")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/rally")
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    sug, rows, agent_rows = [], [], []
    model = proc = None
    if a.model:
        from vlmbaseline.bench.run import load
        proc, model = load(a.model, "4bit")
    for name in a.scenes:
        s = load_export(Path("data") / name)
        attach_vlm(s, Path(a.aug) / name / "objects_vlm.json")
        attach_areas(s, Path(a.aug) / name / "areas_vlm.json")
        idx = SpatialIndex(s)
        sug.append(dict(scene=name, **check_suggest(idx)))
        print(json.dumps(sug[-1], ensure_ascii=False), flush=True)
        rows += executor(idx, name, rng, nrng, a.n)
        if model is not None:
            from vlmbaseline.spatial.agent import Agent
            agent_rows += with_model(idx, name, Agent(proc, model, idx), rng, a.m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "executor.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in sug + rows)
    blocked = [r for r in rows if r["blocked"]]
    summ = {"suggest": f"{sum(r['suggest'] for r in sug)}/{len(sug)}", "trials": len(rows),
            "by_kind": {k: sum(r["what"] == k for r in rows) for k in ("block", "cancel", "none")},
            "goal": f"{sum(r['goal_ok'] for r in rows)}/{len(rows)}",
            "arrived_or_no_way": f"{sum(r['arrived'] for r in rows)}/{len(rows)}",
            "no_way": f"{sum(r['state'] == 'no_way' for r in rows)} (correct {sum(bool(r['no_way_ok']) for r in rows)})",
            "avoided": f"{sum(r['past_block_m'] > 0.9 for r in blocked)}/{len(blocked)}",
            "reroutes": sum(r["reroutes"] for r in rows)}
    if agent_rows:
        with open(out / "model.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in agent_rows)
        for k in ("rally", "not"):
            v = [r["ok"] for r in agent_rows if r["kind"] == k]
            summ[f"model_{k}"] = f"{sum(v)}/{len(v)}"
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
