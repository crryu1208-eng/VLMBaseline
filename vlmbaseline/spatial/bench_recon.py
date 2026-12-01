"""Benchmark the area reconnaissance mission (spatial/mission.py ReconMission).

    python -m vlmbaseline.spatial.bench_recon [--n 30]                  # the executor, no model
    python -m vlmbaseline.spatial.bench_recon --model Qwen/Qwen3.5-9B   # + spoken commands -> recon_mission

Executor: a trial = a start keyframe and 2-4 named areas (one trial in five: every area of the floor). A simulated
user walks each guided route (a pose every 0.3 m, 0.15 m noise) and in each area says '이상 없음', gives one or two
notes ('특이사항, ...') then '다음', says '다음', or walks on without a word. One trial per scene says '그만' half way.
  done        the mission ended with a result for every area (or for the areas before '그만')
  records     each result is what the user did (ok / note / skipped / unconfirmed) and every note is kept word for word
  arrivals    each arrival inside the area (or within 2.5 m of one of its places)
  facts       every object named in an area's facts is in that area (none invented), and every exit and safety
              object of the area is named (none missed); counted over all visited areas
  report      the written report has one line per visited area, in the visiting order, with its notes
  order       planned walk / shortest over all orders (up to 7 areas)
Model: commands with area names ('<구역> 정찰하고 보고해', '<A>랑 <B> 둘러보고 보고해 줘', '이 층 전체 정찰해') and
questions that are not one (area info, guidance, search).
  recon       recon_mission called, its areas = the expected areas
  not         no recon_mission
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np

from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.bench_mission import route_poses
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import SpatialIndex

NOTES = ["문이 열려 있음", "사람 두 명이 있음", "바닥에 물이 고여 있음", "상자가 통로를 막고 있음", "조명이 꺼져 있음"]


def unique_names(idx):
    names = [r.get("이름") for r in idx.s.areas.values() if r.get("이름")]
    return [n for n in names if names.count(n) == 1]


def best_order_m(idx, src, aids):
    reps = M.order_areas(idx, src, aids)[0]
    from types import SimpleNamespace
    objs = []
    for aid in reps:
        ps = [p for p in idx.s.areas[aid]["places"] if p in idx.adj]
        c = np.mean([idx.place[p].center[:2] for p in ps], axis=0)
        objs.append(SimpleNamespace(place=min(ps, key=lambda q: float(np.linalg.norm(idx.place[q].center[:2] - c))),
                                    symbol=aid))
    d0, _ = idx._dijkstra(src)
    dd = {o.symbol: idx._dijkstra(o.place)[0] for o in objs}
    return min(d0[p[0].place] + sum(dd[a.symbol][b.place] for a, b in zip(p, p[1:]))
               for p in itertools.permutations(objs))


def check_facts(idx, f):
    """(invented, missed) object counts of an area's facts against the scene."""
    named = re.findall(r"\((O\d+)\)", json.dumps(f, ensure_ascii=False))
    invented = sum(1 for s in named if s not in idx.obj or idx.area_of.get(idx.obj[s].place) != f["area"])
    want = [o.symbol for o in idx.s.objects if idx.area_of.get(o.place) == f["area"] and
            (o.label in M.SAFETY or (o.label in M.EXIT_OBJ and
                                    (not (o.vlm or {}).get("이름") or M.EXIT_NAME.search(o.vlm["이름"]))))]
    missed = sum(1 for s in want if s not in named)
    return invented, missed


def in_area(idx, pose, aid):
    if idx.area_of.get(idx._pose_place(pose)) == aid:
        return True
    return min(float(np.linalg.norm(idx.place[p].center[:2] - np.asarray(pose[:2]))) for p in idx.s.areas[aid]["places"]) <= 2.5


def executor(idx, name, rng, nrng, n):
    rows = []
    kfs = idx.s.keyframes
    names = unique_names(idx)
    for t in range(n):
        areas = None if t % 5 == 4 else ", ".join(rng.sample(names, rng.choice([2, 3, 4])))
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        m = M.ReconMission(idx, areas)
        st = m.start(pose)
        cancel_at = len(m.order) // 2 if t == 0 else None
        want, arr_ok, steps = [], [], 0
        while not m.arrived and steps < 20000:
            if cancel_at is not None and len(m.results) == cancel_at:
                m.control("그만", pose)
                break
            if m.state == "going":
                for pose in route_poses(st["route"], nrng):
                    st = m.update(pose)
                    steps += 1
                    if m.state == "confirm" or m.arrived or st.get("rerouted"):
                        break
                if st.get("rerouted") and m.state == "going":
                    continue
                if m.state != "confirm":
                    break
            aid = m.order[m.i]
            arr_ok.append(in_area(idx, pose, aid))
            what = str(nrng.choice(["ok", "note", "skipped", "unconfirmed"], p=[.4, .3, .15, .15]))
            notes = []
            if what == "note":
                notes = [str(x) for x in nrng.choice(NOTES, size=int(nrng.integers(1, 3)), replace=False)]
                for x in notes:
                    m.control(f"특이사항, {x}", pose)
                st = m.control(rng.choice(["다음", "이상 없음"]), pose)
            elif what == "ok":
                st = m.control(rng.choice(["이상 없음", "이상 없어요", "확인 완료"]), pose)
            elif what == "skipped":
                st = m.control("다음", pose)
            else:
                x, y, yaw = pose
                for d in np.arange(0.5, 12.0, 0.5):  # walks on, back the way it came
                    st = m.update((x - d * np.cos(yaw), y - d * np.sin(yaw), yaw + np.pi))
                    if len(m.results) == len(want) + 1:
                        break
            want.append((what, notes))
        rep = m.report()
        got = [(r["result"], r["notes"]) for r in rep["results"]]
        inv = mis = 0
        for r in rep["results"]:
            a, b = check_facts(idx, m.facts[r["area"]])
            inv, mis = inv + a, mis + b
        lines = rep["text"].split("\n") if rep["text"] else []
        report_ok = len(lines) == len(rep["results"]) and all(
            ln.startswith(f"- {r['name']} (") and all(x in ln for x in r["notes"]) for ln, r in zip(lines, rep["results"]))
        rows.append(dict(scene=name, areas=areas, n=rep["n"], cancelled=cancel_at is not None,
                         done=(rep["state"] == "done" and len(got) == rep["n"]) or
                              (cancel_at is not None and rep["state"] == "cancelled" and len(got) == cancel_at),
                         records=got == want, arrivals_ok=all(arr_ok), invented=inv, missed=mis,
                         facts_n=sum(len(m.facts[r["area"]]["exits"]) + len(m.facts[r["area"]]["safety"])
                                     for r in rep["results"]),
                         report_ok=report_ok, reroutes=m.reroutes, plan_m=m.plan_m, greedy_m=m.greedy_m,
                         best_m=best_order_m(idx, m.src_place, m.order) if len(m.order) <= 7 else None,
                         results=rep["results"]))
    return rows


def commands(idx, rng, n):
    """(question, expected areas argument for recon_areas or 'none' for no recon_mission)."""
    names = unique_names(idx)
    labels = [l for l in KO if 1 <= idx.labels.get(l, 0) <= 10]
    out = []
    for _ in range(n):
        a = rng.choice(names)
        out.append((rng.choice([f"{a} 정찰하고 보고해.", f"{a} 둘러보고 이상 있는지 보고해 줘."]), a))
        a, b = rng.sample(names, 2)
        out.append((f"{a}랑 {b} 정찰하고 보고해 줘.", f"{a}, {b}"))
        out.append((rng.choice(["이 층 전체 정찰해.", "이 층 구역 전부 정찰하고 보고해."]), None))
        a = rng.choice(names)
        out.append((f"{a}는 어떤 곳이야?", "none"))
        out.append((f"여기서 {a}까지 어떻게 가?", "none"))
        out.append((f"{KO[rng.choice(labels)]} 다 찾아줘.", "none"))
    return out


def with_model(idx, name, agent, rng, n):
    rows = []
    kfs = idx.s.keyframes
    for q, areas in commands(idx, rng, n):
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        ans, tr = agent.ask(q, pose=pose)
        calls = [t for t in tr if t["tool"] == "recon_mission"]
        if areas == "none":
            ok = not calls
        else:
            want = sorted(M.recon_areas(idx, areas))
            got = None
            for t in calls:
                try:
                    got = sorted(M.recon_areas(idx, t["args"].get("areas")))
                except (KeyError, ValueError):
                    got = None
            ok = got == want
        rows.append(dict(scene=name, kind="not" if areas == "none" else "recon", q=q, ok=ok,
                         calls=[t["args"] for t in calls], tools=[t["tool"] for t in tr], answer=ans))
        print(f"[{'OK' if ok else '--'}] {rows[-1]['kind']:5s} {name} {q} -> {rows[-1]['calls']} {ans[:80]!r}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--n", type=int, default=30, help="executor trials per scene")
    ap.add_argument("--model", default=None)
    ap.add_argument("--m", type=int, default=3, help="command rounds per scene for the model")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/recon")
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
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
        rows += executor(idx, name, rng, nrng, a.n)
        if model is not None:
            from vlmbaseline.spatial.agent import Agent
            agent_rows += with_model(idx, name, Agent(proc, model, idx), rng, a.m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "executor.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    ratio = [r["plan_m"] / r["best_m"] for r in rows if r["best_m"]]
    summ = {"trials": len(rows), "areas": sum(r["n"] for r in rows),
            "done": f"{sum(r['done'] for r in rows)}/{len(rows)}",
            "records": f"{sum(r['records'] for r in rows)}/{len(rows)}",
            "arrivals_ok": f"{sum(r['arrivals_ok'] for r in rows)}/{len(rows)}",
            "facts_invented": sum(r["invented"] for r in rows), "facts_missed": sum(r["missed"] for r in rows),
            "facts_exit_safety_named": sum(r["facts_n"] for r in rows),
            "report_ok": f"{sum(r['report_ok'] for r in rows)}/{len(rows)}",
            "reroutes": sum(r["reroutes"] for r in rows),
            "order_vs_best_median": round(float(np.median(ratio)), 3) if ratio else None,
            "order_vs_best_max": round(float(np.max(ratio)), 3) if ratio else None}
    if agent_rows:
        with open(out / "model.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in agent_rows)
        for k in ("recon", "not"):
            v = [r["ok"] for r in agent_rows if r["kind"] == k]
            summ[f"model_{k}"] = f"{sum(v)}/{len(v)}"
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
