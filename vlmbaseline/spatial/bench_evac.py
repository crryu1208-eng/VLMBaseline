"""Benchmark the evacuation route mission (spatial/mission.py EvacMission).

    python -m vlmbaseline.spatial.bench_evac [--n 40]                   # the executor, no model
    python -m vlmbaseline.spatial.bench_evac --model Qwen/Qwen3.5-9B    # + spoken commands -> evacuate

Executor: a trial = a start keyframe of the recording and the goals (the map's exits; on a floor without exits,
2 named areas). A simulated user walks the guided route (pose every 0.3 m, 0.15 m noise); on part of the walk says
'길이 막혔어' once or twice, or '다른 출구로 가자', and walks the new route to the end.
  nearest     the goal at start (and after each re-plan) is the nearest by walking over the open graph, checked by
              a Dijkstra of its own over all goals
  arrived     the walk ended at the goal (within 2.5 m), or with 'no way' when no goal is reachable any more
  no_way_ok   'no way' only when, with the closed places, no goal is reachable (checked separately)
  avoided     after a block, the walk never gets past it: no pose within 0.9 m of the block point lies beyond it (as
              seen from where '막혔어' was said)
  edge        poses beyond the block point that are nearest to a closed place but farther than 0.9 m from the point
              (going round the edge of the closed places, as in an open room)
  touched     (stricter, for reference) no pose beyond 1.5 m of where it was said is nearest to a closed place
  reroutes    'left the route' while following (false alarms)
Model: commands with evacuation words (to the nearest exit, to a named label or area) and questions that are not
an evacuation (guidance, search, count).
  evac        evacuate called, its goals = the expected goals
  not         no evacuate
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
from vlmbaseline.spatial.bench_mission import route_poses
from vlmbaseline.spatial.follow import josa
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import SpatialIndex


def goal_sets(idx, rng):
    """The goals of a trial: None (the map's exits) when the map has exits, else 2 named areas."""
    if M.evac_goals(idx):
        return None
    named = [r.get("이름") for r in idx.s.areas.values() if r.get("이름")]
    named = [n for n in named if named.count(n) == 1]
    return ", ".join(rng.sample(named, 2))


def check_nearest(idx, m, pose):
    """The mission's goal is the nearest reachable one over the open graph (ties within 0.05 m are fine)."""
    left = [c for c in m.goals if (c["kind"], c["ref"]) not in m.dropped]
    dist, _ = idx._dijkstra(idx._pose_place(pose))
    w = [M.goal_walk(idx, dist, c) for c in left]
    best = min(w, default=np.inf)
    if not np.isfinite(best):
        return m.goal is None or m.state == "no_way"
    return m.goal is not None and abs(M.goal_walk(idx, dist, m.goal) - best) <= 0.05


def walk(idx, m, st, nrng, stop_at=None):
    """Walk the route; returns (last pose, poses walked, stopped early). stop_at = fraction of the route."""
    poses = route_poses(st["route"], nrng)
    if stop_at is not None:
        poses = poses[:max(1, int(len(poses) * stop_at))]
    walked = []
    for p in poses:
        st = m.update(p)
        walked.append(p)
        if m.arrived:
            return p, walked, st
        if st.get("rerouted"):
            return walk(idx, m, st, nrng, stop_at)
    return walked[-1], walked, st


def executor(idx, name, rng, nrng, n):
    rows, times = [], []
    kfs = idx.s.keyframes
    t = 0
    while len(rows) < n and t < 20 * n:
        t += 1
        goal = goal_sets(idx, rng)
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        idx.blocks.reset()  # each trial on the open map
        m = M.EvacMission(idx, goal)
        try:
            st = m.start(pose)
        except ValueError:
            continue
        if m.arrived or m.f.total < 8.0:  # already there / too short to block on the way
            continue
        what = rng.choice(["block", "block", "block2", "other", "none"])
        nearest = [check_nearest(idx, m, pose)]
        events, avoided, steps = [], True, 0
        plan = ["block"] if what == "block" else ["block", "block"] if what == "block2" else \
            ["other"] if what == "other" else []
        for ev in plan:
            if m.arrived:
                break
            pose, _, st = walk(idx, m, st, nrng, stop_at=rng.uniform(0.25, 0.6))
            if m.arrived:
                break
            t0 = time.perf_counter()
            st = m.control("길이 막혔어" if ev == "block" else "다른 출구로 가자", pose)
            times.append(time.perf_counter() - t0)
            events.append({"ev": ev, "xy": [round(pose[0], 2), round(pose[1], 2)], "state": m.state,
                           "goal": m.goal and m.goal["name"]})
            nearest.append(check_nearest(idx, m, pose))
        said_at = [(np.asarray(e["xy"]), np.asarray(b["xy"]))
                   for e, b in zip([e for e in events if e["ev"] == "block"], m.blocks)]
        touched, past_m = True, np.inf
        if not m.arrived:
            pose, walked, st = walk(idx, m, st, nrng)
            if said_at:
                for p in walked:
                    xy = np.asarray(p[:2])
                    if min(np.linalg.norm(xy - a) for a, _ in said_at) <= 1.5 or idx._pose_place(p) not in idx.blocks.closed_places():
                        continue
                    touched = False
                    for a, b in said_at:  # past the block point, along the way the user was going
                        v = b - a
                        if np.linalg.norm(v) > 1e-6 and np.dot(xy - a, v) / np.dot(v, v) > 1.0:
                            avoided = False
                            past_m = min(past_m, float(np.linalg.norm(xy - b)))
        rep = m.report()
        if m.state == "done" and m.goal is not None:
            g = m.goal
            gxy = idx.obj[g["ref"]].center[:2] if g["kind"] == "object" else None
            err = float(np.linalg.norm(np.asarray(pose[:2]) - gxy)) if gxy is not None else \
                (0.0 if idx.area_of.get(idx._pose_place(pose)) == g["ref"] else
                 float(min(np.linalg.norm(idx.place[q].center[:2] - pose[:2]) for q in idx.s.areas[g["ref"]]["places"])))
        else:
            err = None
        no_way_ok = None
        if m.state == "no_way":
            left = [c for c in m.goals if (c["kind"], c["ref"]) not in m.dropped]
            no_way_ok = M.nearest_goal(idx, idx._pose_place(pose), left)[0] is None
        rows.append(dict(scene=name, goal=goal, what=what, events=events, state=m.state, nearest=all(nearest),
                         arrived=(m.state == "done" and err is not None and err <= 2.5) or bool(no_way_ok),
                         arr_err=err, no_way_ok=no_way_ok, avoided=avoided, touched=touched, past_block_m=past_m, reroutes=m.reroutes,
                         plan_m=rep["plan_m"], walked_m=rep["walked_m"], blocks=rep["blocks"]))
    return rows, times


# ---------------------------------------------------------------- model
def commands(idx, rng, n):
    """(question, expected goal argument for evac_goals or 'none' for no evacuate)."""
    out = []
    labels = [l for l in KO if 1 <= idx.labels.get(l, 0) <= 10]
    exits = [l for l in M.EXIT_LABELS if idx.labels.get(l)]
    named = [r.get("이름") for r in idx.s.areas.values() if r.get("이름")]
    named = [a for a in named if named.count(a) == 1]
    default = ["비상 상황이야. 가장 가까운 출구로 대피시켜 줘.", "여기서 빨리 빠져나가야 해. 대피 경로 알려줘.",
               "화재 경보야, 대피하자.", "부상자 후송해야 해. 제일 가까운 출구로 안내해."]
    for _ in range(n):
        if M.evac_goals(idx):
            out.append((rng.choice(default), None))
        if exits:
            l = rng.choice(exits)
            out.append((f"환자 후송해야 해. {KO[l]}까지 데려가 줘.", l))
        if named:
            a = rng.choice(named)
            out.append((f"{josa(a, ('으로', '로'))} 대피하자.", a))
        out.append((f"여기서 가장 가까운 {KO[rng.choice(labels)]}까지 어떻게 가?", "none"))
        out.append((f"{KO[rng.choice(labels)]} 다 찾아줘.", "none"))
        out.append((f"{KO[rng.choice(labels)]}는 몇 개 있어?", "none"))
    return out


def with_model(idx, name, agent, rng, n):
    rows = []
    kfs = idx.s.keyframes
    for q, goal in commands(idx, rng, n):
        pose = nav.pose_from_T(rng.choice(kfs).world_T_sensor)
        ans, tr = agent.ask(q, pose=pose)
        calls = [t for t in tr if t["tool"] == "evacuate"]
        if goal == "none":
            ok, want, got = not calls, None, None
        else:
            want = sorted((c["kind"], str(c["ref"])) for c in M.evac_goals(idx, goal))
            got = None
            for t in calls:
                try:
                    got = sorted((c["kind"], str(c["ref"])) for c in M.evac_goals(idx, t["args"].get("goal")))
                except (KeyError, ValueError):
                    got = None
            ok = got == want
        rows.append(dict(scene=name, kind="not" if goal == "none" else "evac", q=q, ok=ok, calls=[t["args"] for t in calls],
                         tools=[t["tool"] for t in tr], answer=ans))
        print(f"[{'OK' if ok else '--'}] {rows[-1]['kind']:4s} {name} {q} -> {rows[-1]['calls']} {ans[:80]!r}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--n", type=int, default=40, help="executor trials per scene")
    ap.add_argument("--model", default=None)
    ap.add_argument("--m", type=int, default=3, help="command rounds per scene for the model")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/evac")
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    rows, times, agent_rows = [], [], []
    model = proc = None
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
    blocked = [r for r in rows if any(e["ev"] == "block" for e in r["events"])]
    summ = {"trials": len(rows), "by_kind": {k: sum(r["what"] == k for r in rows) for k in ("block", "block2", "other", "none")},
            "nearest": f"{sum(r['nearest'] for r in rows)}/{len(rows)}",
            "arrived_or_no_way": f"{sum(r['arrived'] for r in rows)}/{len(rows)}",
            "no_way": f"{sum(r['state'] == 'no_way' for r in rows)} (correct {sum(bool(r['no_way_ok']) for r in rows)})",
            "avoided": f"{sum(r['past_block_m'] > 0.9 for r in blocked)}/{len(blocked)}",
            "edge": sum(r['past_block_m'] > 0.9 and not r['avoided'] for r in blocked),
            "touched_none": f"{sum(r['touched'] for r in blocked)}/{len(blocked)}",
            "arrival_err_median_m": round(float(np.median([r["arr_err"] for r in rows if r["arr_err"] is not None])), 2),
            "reroutes": sum(r["reroutes"] for r in rows),
            "extra_walk_after_block_mean": round(float(np.mean([r["walked_m"] / r["plan_m"] for r in blocked
                                                                  if r["state"] == "done"])), 2) if blocked else None,
            "control_ms_p50": round(1000 * float(np.median(times)), 1),
            "control_ms_max": round(1000 * float(np.max(times)), 1)}
    if agent_rows:
        with open(out / "model.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in agent_rows)
        for k in ("evac", "not"):
            v = [r["ok"] for r in agent_rows if r["kind"] == k]
            summ[f"model_{k}"] = f"{sum(v)}/{len(v)}"
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
