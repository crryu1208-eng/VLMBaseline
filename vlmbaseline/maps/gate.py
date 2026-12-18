"""The checks a candidate map version passes before the leader may publish it (design 6.14).

  package        every file whole, the database and its alignment a pair (package.verify)
  alignment      each session aligned into it was accepted, or a person picked its candidate (--candidate N;
                 kept as chosen_by: person, or localization when maps/evidence.py picked it), not held (alignment_report.json of align_sessions.py)
  wall_edges     new place-graph edges (not in the base version) that leave the floor for more than WALL_M: the
                 floor is the places' boundary polygons widened by FLOOR_PAD (existing edges of lab_03 and library
                 leave it by 0.46 m at most); such an edge is a walk through a wall
  exits          places from which no exit can be walked to, islands left out; more than in the base version blocks
  islands        parts of the place graph not joined to the largest one (6.13). Those of at most ISLAND_MAX places
                 are marked islands (spatial/tools.py): no user is placed on one and none is a goal ("본 지도와
                 이어지지 않은 곳"); listed with where they are for a person to look at
  duplicates     same-label objects closer than DUP_M (a merge that did not happen)
  identity       objects kept / new / merged / split / gone / held (identity.json): many changes = look first
  objects_kept   more than GONE_BLOCK of the base version's objects gone blocks
  objects_pending  new objects not yet decided by a person (objects_check.json): they are left out; and decisions
                 no object of this fusion took (unmatched)
  area_names     areas whose name changed against the base version (by shared places)
  localization   replaying earlier walks on the new map (6.9) and the question bench: not run here; give their
                 results with --extra, else they are 'not run' (a warning: the leader decides)

A failed 'block' check stops publishing; the leader can still publish with a reason (kept with the activation).
The report (gate.json, next to the package) names the manifest it judged (sha256): a package changed after the
check has no valid gate.

    python -m vlmbaseline.maps.gate outputs/maps/lab_03-v2 --base outputs/maps/lab_03-v1 [--alignment r.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

FLOOR_PAD = 0.1
CELL = 0.05
WALL_M = 0.5
SAME_EDGE_M = 0.5
DUP_M = 0.5
CHANGE_SHARE = 0.1  # identity changes (merge, split, gone, hold) over this share of the objects: a warning
GONE_BLOCK = 0.5  # share of the base version's objects gone that blocks


def floor_grid(scene, pad=FLOOR_PAD, cell=CELL):
    from PIL import Image, ImageDraw, ImageFilter
    polys = [p.boundary[:, :2] for p in scene.places if len(p.boundary) >= 3]
    if not polys:
        return None
    allp = np.vstack(polys)
    lo = allp.min(0) - 1.0
    W, H = (np.ceil((allp.max(0) + 1.0 - lo) / cell)).astype(int)
    im = Image.new("L", (int(W), int(H)), 0)
    d = ImageDraw.Draw(im)
    for p in polys:
        d.polygon([tuple(v) for v in ((p - lo) / cell)], fill=255)
    k = int(round(pad / cell))
    g = np.asarray(im.filter(ImageFilter.MaxFilter(2 * k + 1)) if k else im) > 0
    return g, lo, cell


def off_floor(grid, A, B):
    """Longest stretch (m) of the segment A-B outside the floor."""
    g, lo, cell = grid
    L = float(np.linalg.norm(B - A))
    n = max(2, int(L / (cell / 2)) + 1)
    P = ((A + (B - A) * np.linspace(0, 1, n)[:, None] - lo) / cell).astype(int)
    inside = (P[:, 0] >= 0) & (P[:, 1] >= 0) & (P[:, 0] < g.shape[1]) & (P[:, 1] < g.shape[0])
    off = np.ones(n, bool)
    off[inside] = ~g[P[inside, 1], P[inside, 0]]
    best = run = 0
    for o in off:
        run = run + 1 if o else 0
        best = max(best, run)
    return best * L / (n - 1)


def _edges(idx):
    return {(min(a, b), max(a, b)) for a in idx.adj for b, _ in idx.adj[a]}


def new_edges(idx, base):
    """Edges of idx with no base edge joining places at both of its ends (within SAME_EDGE_M)."""
    if base is None:
        return sorted(_edges(idx))
    bp = list(base.adj)
    C = np.array([base.place[p].center[:2] for p in bp])
    near = {}
    for p in idx.adj:
        d = np.linalg.norm(C - idx.place[p].center[:2], axis=1)
        near[p] = {bp[i] for i in np.nonzero(d <= SAME_EDGE_M)[0]}
    be = _edges(base)
    out = []
    for a, b in _edges(idx):
        if not any((min(x, y), max(x, y)) in be or x == y for x in near[a] for y in near[b]):
            out.append((a, b))
    return out


def components(idx):
    seen, comps = set(), []
    for s in idx.adj:
        if s in seen:
            continue
        stack, comp = [s], set()
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            stack.extend(v for v, _ in idx.adj[u] if v not in comp)
        seen |= comp
        comps.append(comp)
    return sorted(comps, key=len, reverse=True)


def no_exit(idx):
    """Places (with edges) from which no exit can be walked to."""
    from vlmbaseline.spatial.mission import evac_goals
    goals = set()
    for g in evac_goals(idx):
        if g["kind"] == "object":
            goals.add(idx.obj[g["ref"]].place)
        else:
            goals |= {p for p, a in idx.area_of.items() if a == g["ref"]}
    reach = set()
    for c in components(idx):
        if c & goals:
            reach |= c
    return [p for p in idx.adj if p not in reach]


def duplicates(idx):
    out = []
    objs = idx.s.objects
    for i, a in enumerate(objs):
        for b in objs[i + 1:]:
            if a.label == b.label and np.linalg.norm(a.center[:3] - b.center[:3]) < DUP_M:
                out.append([a.symbol, b.symbol])
    return out


def area_names(idx, base):
    out = []
    if base is None:
        return out
    for a, r in idx.s.areas.items():
        ps = set(r.get("places", []))
        best = None
        for b, rb in base.s.areas.items():
            cb = [base.place[p].center[:2] for p in rb.get("places", []) if p in base.place]
            if not cb or not ps:
                continue
            C = np.asarray(cb)
            hit = sum(1 for p in ps if p in idx.place and np.linalg.norm(C - idx.place[p].center[:2], axis=1).min() < 0.5)
            if hit and (best is None or hit > best[0]):
                best = (hit, b)
        if best and (base.s.areas[best[1]].get("이름") or "") != (r.get("이름") or ""):
            out.append({"area": a, "old": base.s.areas[best[1]].get("이름"), "new": r.get("이름")})
    return out


def check(pkg, base_pkg=None, alignment=None, extra=None):
    from vlmbaseline.maps.package import open_index, verify
    pkg = Path(pkg)
    res = []

    def add(name, ok, level, **kw):
        res.append({"check": name, "ok": bool(ok), "level": level, **kw})

    bad = verify(pkg)
    add("package", not bad, "block", problems=bad[:5])
    if bad:
        return _report(pkg, res)
    idx = open_index(pkg)
    base = open_index(base_pkg) if base_pkg else None
    for r in alignment or []:
        add("alignment", r.get("decision") == "accept" or (r.get("forced") and r.get("chosen") is not None), "block",
            session=r.get("session"), decision=r.get("decision"), reason=r.get("reason"),
            chosen_by=(("localization" if (r.get("evidence") or {}).get("picked") == r.get("chosen") else "person")
                       if r.get("forced") else None), chosen=r.get("chosen"),
            **({"evidence": r["evidence"].get("reason")} if r.get("evidence") else {}))
    grid = floor_grid(idx.s)
    ne = new_edges(idx, base)
    walls = []
    if grid is not None:
        for a, b in ne:
            m = off_floor(grid, idx.place[a].center[:2], idx.place[b].center[:2])
            if m > WALL_M:
                walls.append({"edge": [a, b], "off_floor_m": round(m, 2)})
    add("wall_edges", not walls, "block", new_edges=len(ne), through_walls=walls[:10], n=len(walls))
    # places marked as islands (small pieces apart from the main graph, spatial/tools.py) are never where a user is
    # placed nor a goal: they are a person's to look at (warn), not places left without a way out
    ne_now = [p for p in no_exit(idx) if p not in idx.islands]
    ne_base = [p for p in no_exit(base) if p not in base.islands] if base else []
    add("exits", len(ne_now) <= len(ne_base), "block", places_without_exit=len(ne_now), base=len(ne_base))
    comps = components(idx)
    isl = [c for c in comps[1:] if c <= idx.islands]
    add("islands", len(comps) <= 1, "warn", parts=[len(c) for c in comps[:6]], marked=[
        {"places": len(c), "xy": [round(float(v), 1) for v in np.mean([idx.place[p].center[:2] for p in c], axis=0)]}
        for c in isl])
    dup, dup_b = duplicates(idx), (duplicates(base) if base else [])
    add("duplicates", len(dup) <= len(dup_b) + 2, "warn", n=len(dup), base=len(dup_b), pairs=dup[:10])
    ident = pkg / "identity.json"
    if ident.exists():
        c = json.loads(ident.read_text()).get("counts") or {}
        ch = sum(c.get(k, 0) for k in ("merge", "split", "gone", "hold"))
        add("identity", ch <= CHANGE_SHARE * max(1, len(idx.s.objects)), "warn", counts=c)
        # most of the base version's objects gone: what users look for would vanish (a step left out, e.g. the
        # open-vocabulary objects not made): blocks, the leader may still publish with a reason
        nb = len(base.s.objects) if base else 0
        add("objects_kept", not nb or c.get("gone", 0) <= GONE_BLOCK * nb, "block", gone=c.get("gone", 0), base=nb)
    else:
        add("identity", False, "warn", reason="identity.json 없음")
    oc = pkg / "objects_check.json"  # objects new in this version left to a person (maps/objects.py)
    if oc.exists():
        ocr = json.loads(oc.read_text())
        rows = [r for r in ocr["objects"] if r["result"] in ("pending", "gone")]  # (gone: base objects, stage 12)
        left = [r["symbol"] for r in rows if "decision" not in r]
        lost = ocr.get("unmatched", [])  # a person's decisions no object of this fusion took
        add("objects_pending", not left and not lost, "warn", pending=len(rows), undecided=len(left), symbols=left[:20],
            unmatched=[r["symbol"] for r in lost][:20])
    names = area_names(idx, base)
    add("area_names", not names, "warn", changed=names)
    for k in ("localization", "query_bench"):
        e = (extra or {}).get(k)
        add(k, bool(e and e.get("ok")), "warn", **({"result": e} if e else {"reason": "not run"}))
    return _report(pkg, res)


def _report(pkg, res):
    man = (Path(pkg) / "manifest.json")
    return {"map_version": pkg.name, "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest()
            if man.exists() else None, "ok": all(r["ok"] for r in res if r["level"] == "block"),
            "failed": [r["check"] for r in res if not r["ok"]], "checks": res}


def valid(pkg):
    """The gate report of a package if it judged this manifest, else None."""
    p = Path(pkg)
    try:
        g = json.loads((p / "gate.json").read_text())
    except (OSError, ValueError):
        return None
    if g.get("manifest_sha256") != hashlib.sha256((p / "manifest.json").read_bytes()).hexdigest():
        return None
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--base")
    ap.add_argument("--alignment", nargs="*", default=[], help="alignment_report.json of each session aligned in")
    ap.add_argument("--extra", help="json {localization: {ok, ...}, query_bench: {ok, ...}}")
    a = ap.parse_args()
    r = check(a.package, a.base, [json.loads(Path(x).read_text()) for x in a.alignment],
              json.loads(Path(a.extra).read_text()) if a.extra else None)
    (Path(a.package) / "gate.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print("ok" if r["ok"] else f"blocked: {r['failed']}", Counter(c["level"] for c in r["checks"] if not c["ok"]))
    raise SystemExit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
