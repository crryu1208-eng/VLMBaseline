"""Benchmark the building search mission (spatial/mission.py).

    python -m vlmbaseline.spatial.bench_mission [--n 30]                 # the executor, no model
    python -m vlmbaseline.spatial.bench_mission --model Qwen/Qwen3.5-9B  # + spoken commands -> search_mission

Executor: a trial = a start keyframe of the recording, 1-2 labels (2-8 objects, a third of the trials inside one
area); a simulated user walks each guided route (pose every 0.3 m, 0.15 m noise), and at each arrival answers
'찾음', '없음' or '다음', or walks on without a word (then '확인 안 함' is expected). One trial per scene is cancelled
half way ('그만').
  done        the mission ended with a result for every object
  records     each result is what the user did (found / not_found / skipped / unconfirmed)
  arrivals    each arrival said within 2.5 m of the object
  reroutes    'left the route' while following (false alarms)
  order       planned walk / shortest over all orders (up to 7 objects), and / nearest-first
Model: commands built from the scene's labels and area names, and questions that are not a mission.
  mission     search_mission called, its objects = the expected objects (labels read with the tool's matching)
  not         a guidance or count question: no search_mission
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import mission as M
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.bench_qa import KO
from vlmbaseline.spatial.tools import SpatialIndex

ANSWER = {"found": "찾았어", "not_found": "없어요", "skipped": "다음"}


def route_poses(route, rng, k=0.3, noise=0.15):
    pts = np.asarray(route, float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        v = b - a
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            continue
        yaw = float(np.arctan2(v[1], v[0]))
        for t in np.arange(0.0, L, k):
            p = a + v * t / L + rng.normal(0, noise, 2)
            out.append((float(p[0]), float(p[1]), yaw + float(rng.normal(0, 0.05))))
    end = pts[-1]
    return out + [(float(end[0]), float(end[1]), out[-1][2] if out else 0.0)]


def label_sets(idx, rng, n):
    labels = [l for l in KO if idx.labels.get(l)]
    areas = {}
    for o in idx.s.objects:
        a = idx.area_of.get(o.place)
        if a is not None and o.label in KO:
            areas.setdefault((a, o.label), []).append(o)
    in_area = [k for k, v in areas.items() if 2 <= len(v) <= 8]
    out = []
    while len(out) < n:
        if in_area and len(out) % 3 == 2:
            a, l = rng.choice(in_area)
            out.append(([l], a))
            continue
        ls = rng.sample(labels, rng.choice([1, 2]))
        if 2 <= sum(len(idx._match(l)) for l in ls) <= 8:
            out.append((ls, None))
    return out


def executor(idx, name, rng, nrng, n):
    rows, times = [], []
    kfs = idx.s.keyframes
    for t, (labels, area) in enumerate(label_sets(idx, rng, n)):
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        m = M.SearchMission(idx, labels, area)
        try:
            st = m.start(pose)
        except ValueError:
            continue
        cancel_at = len(m.order) // 2 if t == 0 else None
        want, arr_err, steps = [], [], 0
        while not m.arrived and steps < 5000:
            if cancel_at is not None and len(m.results) == cancel_at:
                st = m.control("그만", pose)
                break
            for pose in route_poses(st["route"], nrng):
                t0 = time.perf_counter()
                st = m.update(pose)
                times.append(time.perf_counter() - t0)
                steps += 1
                if m.state == "confirm" or m.arrived or st.get("rerouted"):
                    break
            if st.get("rerouted") and m.state == "going":
                continue  # follow the new route
            if m.state != "confirm":
                break  # walked the whole route without an arrival
            tgt = m.order[m.i]
            arr_err.append(float(np.linalg.norm(np.asarray(pose[:2]) - tgt.center[:2])))
            what = nrng.choice(["found", "found", "not_found", "skipped", "unconfirmed"], p=[.35, .2, .2, .1, .15])
            want.append(str(what))
            if what == "unconfirmed":
                x, y, yaw = pose
                for d in np.arange(0.5, 8.0, 0.5):  # walks on, back the way it came
                    st = m.update((x - d * np.cos(yaw), y - d * np.sin(yaw), yaw + np.pi))
                    if len(m.results) == len(want):
                        break
            else:
                st = m.control(ANSWER[what], pose)
        rep = m.report()
        got = [r["result"] for r in rep["results"]]
        rows.append(dict(scene=name, labels=labels, area=area, n=rep["n"], cancelled=cancel_at is not None,
                         done=(rep["state"] == "done" and len(got) == rep["n"]) or
                              (cancel_at is not None and rep["state"] == "cancelled" and len(got) == cancel_at),
                         records=got == want, arrivals_ok=all(e <= 2.5 for e in arr_err), arr_err=arr_err,
                         reroutes=m.reroutes, plan_m=m.plan_m, greedy_m=m.greedy_m, best_m=best_of(idx, m),
                         report=rep["results"]))
    return rows, times


def best_of(idx, m):
    if len(m.order) > 7:
        return None
    return M.best_order_m(idx, m.src_place, m.order)


def commands(idx, rng, n):
    """(question, expected target symbols or None for 'no mission', area id or None)."""
    labels = [l for l in KO if 2 <= idx.labels.get(l, 0) <= 10]  # labels of the scene itself
    named = {a: r.get("이름") for a, r in idx.s.areas.items() if r.get("이름")}
    uniq = {v: [a for a, w in named.items() if w == v] for v in named.values()}
    named = {a: v for a, v in named.items() if len(uniq[v]) == 1}
    out = []
    one = ["이 층에 있는 {A} 다 찾아줘.", "{A} 전부 수색해.", "{A} 모두 확인하러 가자."]
    two = ["{A}랑 {B} 전부 수색해 줘.", "{A}하고 {B} 위치 다 점검해 줘."]
    for _ in range(n):
        a = rng.choice(labels)
        out.append((rng.choice(one).format(A=KO[a]), [a], None))
        a, b = rng.sample(labels, 2)
        out.append((rng.choice(two).format(A=KO[a], B=KO[b]), [a, b], None))
        cand = [(aid, l) for aid in named for l in labels
                if sum(1 for o in idx.s.objects if o.label == l and idx.area_of.get(o.place) == aid) >= 1]
        if cand:
            aid, l = rng.choice(cand)
            out.append((f"{named[aid]}에서 {KO[l]} 다 찾아봐.", [l], aid))
        a = rng.choice(labels)
        out.append((f"여기서 가장 가까운 {KO[a]}까지 어떻게 가?", None, None))
        out.append((f"{KO[rng.choice(labels)]}는 몇 개 있어?", None, None))
    return out


def with_model(idx, name, agent, rng, n):
    rows = []
    kfs = idx.s.keyframes
    for q, labs, aid in commands(idx, rng, n):
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        ans, tr = agent.ask(q, pose=pose)
        calls = [t for t in tr if t["tool"] == "search_mission"]
        if labs is None:
            ok = not calls
            want = None
        else:
            want = sorted(o.symbol for o in M.targets_of(idx, labs, aid)[0])
            got = None
            for t in calls:
                try:
                    got = sorted(o.symbol for o in M.targets_of(idx, M.split_labels(t["args"].get("labels", "")),
                                                                  t["args"].get("area"))[0])
                except (KeyError, ValueError):
                    got = None
            ok = got == want
        rows.append(dict(scene=name, kind="mission" if labs else "not", q=q, ok=ok, want=want,
                         calls=[t["args"] for t in calls], tools=[t["tool"] for t in tr], answer=ans))
        print(f"[{'OK' if ok else '--'}] {rows[-1]['kind']:7s} {name} {q} -> {[t['args'] for t in calls]} "
              f"{ans[:80]!r}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--n", type=int, default=30, help="executor trials per scene")
    ap.add_argument("--model", default=None)
    ap.add_argument("--m", type=int, default=3, help="command rounds per scene for the model")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/mission")
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    agent_rows, rows, times = [], [], []
    proc = model = None
    if a.model:
        from vlmbaseline.bench.run import load
        proc, model = load(a.model, "4bit")
    for name in a.scenes:
        s = load_export(Path("data") / name)
        attach_vlm(s, Path(a.aug) / name / "objects_vlm.json")
        attach_areas(s, Path(a.aug) / name / "areas_vlm.json")
        idx = SpatialIndex(s)
        r, t = executor(idx, name, rng, nrng, a.n)
        rows += r
        times += t
        if model is not None:
            from vlmbaseline.spatial.agent import Agent
            agent_rows += with_model(idx, name, Agent(proc, model, idx), rng, a.m)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "executor.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    ratio = [r["plan_m"] / r["best_m"] for r in rows if r["best_m"]]
    summ = {"trials": len(rows), "objects": sum(r["n"] for r in rows),
            "done": f"{sum(r['done'] for r in rows)}/{len(rows)}",
            "records": f"{sum(r['records'] for r in rows)}/{len(rows)}",
            "arrivals_ok": f"{sum(r['arrivals_ok'] for r in rows)}/{len(rows)}",
            "arrival_err_median_m": round(float(np.median([e for r in rows for e in r["arr_err"]])), 2),
            "reroutes": sum(r["reroutes"] for r in rows),
            "order_vs_best_median": round(float(np.median(ratio)), 3) if ratio else None,
            "order_vs_best_max": round(float(np.max(ratio)), 3) if ratio else None,
            "order_vs_greedy_mean": round(float(np.mean([r["plan_m"] / r["greedy_m"] for r in rows])), 3),
            "update_ms_p50": round(1000 * float(np.median(times)), 2),
            "update_ms_p99": round(1000 * float(np.percentile(times, 99)), 2)}
    if agent_rows:
        with open(out / "model.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in agent_rows)
        for k in ("mission", "not"):
            v = [r["ok"] for r in agent_rows if r["kind"] == k]
            summ[f"model_{k}"] = f"{sum(v)}/{len(v)}"
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
