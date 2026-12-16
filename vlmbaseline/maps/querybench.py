"""The question bench of the gate (6.14): do people's questions get the same answers on the candidate?

The model is the same for both versions; a map version changes what the spatial tools answer. So the questions of
the scene bench (spatial/bench_qa.py natural_set kinds) are asked of both versions' tools, without a model, the
objects named by their persistent ids (identity.json), and the answers compared:

  count     how many of a label                              same count (or the candidate has more: seen anew)
  nearest   the nearest <label> to an object                 the same thing (persistent id)
  walk      walking distance between two objects             within max(1 m, 20 %)
  guide     a route from where every base object stands       still reachable on the candidate
            (a base object that cannot be reached any more is a person's to look at)

ok when every kind agrees for at least AGREE of its questions (guide: every reachable object still is).

    python -m vlmbaseline.maps.querybench <candidate package> <base package> [-o out.json]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

AGREE = 0.9
WALK_M, WALK_SHARE = 1.0, 0.2


def _index(pkg):
    from vlmbaseline.maps.package import open_index
    idx = open_index(pkg)
    ident = json.loads((Path(pkg) / "identity.json").read_text())
    return idx, ident["objects"]


def run(cand_pkg, base_pkg, n=30, seed=1):
    from vlmbaseline.spatial.bench_qa import KO
    b, b_pid = _index(base_pkg)
    c, c_pid = _index(cand_pkg)
    sym_c = {p: s for s, p in c_pid.items()}
    in_c = lambda s: sym_c.get(b_pid.get(s))  # base symbol -> candidate symbol (same persistent id) or None
    rng = random.Random(seed)
    objs = [o for o in b.s.objects if o.label in KO and in_c(o.symbol)]
    labels = sorted({o.label for o in b.s.objects if o.label in KO})
    multi = [l for l in labels if b.labels[l] >= 2]
    res = {k: [] for k in ("count", "nearest", "walk", "guide")}
    for l in labels:
        bc, cc = b.labels[l], c.labels.get(l, 0)
        res["count"].append({"q": f"{KO[l]} 몇 개", "base": bc, "cand": cc, "ok": cc >= bc})
    for _ in range(n):
        if not objs or not multi:
            break
        a = rng.choice(objs)
        l = rng.choice([m for m in multi if m != a.label] or multi)
        try:
            gb = b.nearest(a.symbol, l)["nearest"][0]["symbol"]
            gc = c.nearest(in_c(a.symbol), l)["nearest"][0]["symbol"]
        except (KeyError, IndexError):
            res["nearest"].append({"q": f"{a.symbol} 근처 {l}", "ok": False, "error": "답 없음"})
            continue
        res["nearest"].append({"q": f"{a.symbol} 근처 {l}", "base": gb, "cand": gc,
                               "ok": b_pid.get(gb) == c_pid.get(gc)})
    for _ in range(n):
        if len(objs) < 2:
            break
        x, y = rng.sample(objs, 2)
        wb = b.distance(x.symbol, y.symbol).get("walking_m")
        wc = c.distance(in_c(x.symbol), in_c(y.symbol)).get("walking_m")
        ok = wb is None or (wc is not None and abs(wc - wb) <= max(WALK_M, WALK_SHARE * wb))
        res["walk"].append({"q": f"{x.symbol}→{y.symbol}", "base": wb, "cand": wc, "ok": bool(ok)})
    # every base object reachable on the base from the main graph: still on the candidate
    start_b = next(p for p in b.adj if p not in b.islands)
    start_c = next(p for p in c.adj if p not in c.islands)
    db, _ = b._dijkstra(start_b, closed=())
    dc, _ = c._dijkstra(start_c, closed=())
    for o in b.s.objects:
        if o.place not in db:
            continue
        s = in_c(o.symbol)
        oc = c.obj.get(s) if s else None
        res["guide"].append({"q": o.symbol, "cand": s, "ok": bool(oc and oc.place in dc),
                             **({} if oc else {"error": "후보 판에 없음"})})
    summary = {}
    for k, rows in res.items():
        good = sum(r["ok"] for r in rows)
        need = 1.0 if k == "guide" else AGREE
        summary[k] = {"agree": f"{good}/{len(rows)}", "ok": not rows or good >= need * len(rows)}
    return {"ok": all(v["ok"] for v in summary.values()), "summary": summary,
            "failed": {k: [r for r in rows if not r["ok"]][:10] for k, rows in res.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("base")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    r = run(a.cand, a.base)
    if a.out:
        Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps(r["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
