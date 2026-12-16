"""What the team knows, carried to another map version (design 6.4, 6.5, 6.14 '사건 이관').

- A block's stretch is found again along the new map's walkable graph: the places nearest the two ends of its segment
  and the shortest walk between them; it closes what a fresh report there would (the places within BLOCK_R walking of
  that walk). A straight-line search (package.refind) also took places behind a wall (a parallel corridor 1.2 m away);
  a walk never goes through one. No walk not much longer than the segment = not found ('recheck', nothing closed).
- A reconnaissance covers the places it had when it was done (their centres are kept with it). On another version an
  area counts as done only if nearly all of its places lie on reconnoitred floor; the rest (an area grown by new
  places) is still to do.
- A search result names an object of its version: carried through the identities to the one object it means; when the
  object was split, it is not carried (the result stays on the old version's id, the parts are to check).
"""
from __future__ import annotations

import heapq

import numpy as np

BLOCK_R = 1.5  # m walking from the found stretch: what a fresh report closes around its point (tools.report_block)
END_M = 1.0  # a segment end must have a place this close on the new map
DETOUR = 1.5  # the walk may be this much longer than the segment (+ 1 m): else it is another way round, not the stretch
COVER_M = 0.75  # a place of the new map within this of a reconnoitred place is reconnoitred floor
DONE_SHARE = 0.9  # share of an area's places on reconnoitred floor for the area to count as done


def _walk(idx, sources, closed=()):
    d, prev, h = {}, {}, [(0.0, s, None) for s in sources]
    while h:
        w, u, p = heapq.heappop(h)
        if u in d:
            continue
        d[u], prev[u] = w, p
        for v, c in idx.adj[u]:
            if v not in d and v not in closed:
                heapq.heappush(h, (w + c, v, u))
    return d, prev


def _nearest(idx, xy, within):
    ids = list(idx.adj)
    c = np.array([idx.place[p].center[:2] for p in ids])
    d = np.linalg.norm(c - np.asarray(xy, float)[:2], axis=1)
    k = int(d.argmin())
    return ids[k] if d[k] <= within else None


def refind_walk(rec, idx, block_r=BLOCK_R):
    """The places a block closes on idx (another version): [] when its stretch is not found."""
    seg = [v for v in (rec.get("segment") or []) if v is not None] or ([rec["xy"]] if rec.get("xy") else [])
    if not seg:
        return []
    a, b = _nearest(idx, seg[0], END_M), _nearest(idx, seg[-1], END_M)
    if a is None or b is None:
        return []
    d, prev = _walk(idx, [a])
    if b not in d:
        return []
    L = float(np.linalg.norm(np.asarray(seg[-1], float) - np.asarray(seg[0], float)))
    if d[b] > DETOUR * L + 1.0:
        return []
    path, u = [], b
    while u is not None:
        path.append(u)
        u = prev[u]
    near, _ = _walk(idx, path)
    return sorted(p for p, w in near.items() if w <= block_r)


def scope(idx, aid):
    """What a reconnaissance of area aid covers, fixed when it is done: its places and their centres."""
    ps = [p for p, a in idx.area_of.items() if a == aid]
    return {"places": sorted(ps), "xy": [[round(float(v), 2) for v in idx.place[p].center[:2]] for p in sorted(ps)]}


def carry_areas(done, idx):
    """done: {area id: {'result', 'by', 't', 'scope': {'xy': [...]}}} of another version -> (done on idx, partial),
    partial: {new area id: {'covered': n, 'places': n, 'by'}} for areas only partly reconnoitred (still to do)."""
    pts = [xy for r in done.values() for xy in (r.get("scope") or {}).get("xy", [])]
    out, partial = {}, {}
    if not pts:
        return out, partial
    P = np.asarray(pts, float)
    by = {}
    for aid, r in done.items():
        for xy in (r.get("scope") or {}).get("xy", []):
            by[tuple(xy)] = r
    areas = {}
    for p, a in idx.area_of.items():
        areas.setdefault(a, []).append(p)
    for a, ps in areas.items():
        cov = []
        for p in ps:
            d = np.linalg.norm(P - idx.place[p].center[:2], axis=1)
            if d.min() <= COVER_M:
                cov.append(by[tuple(pts[int(d.argmin())])])
        if not cov:
            continue
        r = cov[0]
        if len(cov) >= DONE_SHARE * len(ps):
            out[a] = {"result": r["result"], "by": r["by"], "t": r["t"], "scope": scope(idx, a), "carried": True}
        else:
            partial[a] = {"covered": len(cov), "places": len(ps), "by": r["by"]}
    return out, partial


def carry_checked(checked, ids, old_version, version):
    """Search results {symbol: rec} of old_version -> ({symbol on version: rec}, {old symbol: candidates}) through the
    identities: a result goes to the one object it means; split = not carried (candidates returned)."""
    out, held = {}, {}
    for sym, r in checked.items():
        cand = ids.resolve(old_version, sym, version)
        if len(cand) == 1:
            out[cand[0]] = dict(r, carried_from=sym)
        elif cand:
            held[sym] = cand
    return out, held
