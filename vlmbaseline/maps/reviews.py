"""People's decisions on objects, kept with the persistent id and carried to later versions (design 6.2).

A decision: {decision_id, subject_id (persistent id), symbol and map_version it was made on, scope, value,
evidence_ids, evidence_xy (where the evidence shows the thing), reviewer}. Scopes:
  delete  not a thing (a wall patch, a reflection): left out of the map
  label   the right label ('sign stand', not 'sign')
  name    the name users say ('2층 소화기')
On another version a decision goes to the one object it means (identity.Identities.resolve); when that object was
split it goes only to the part its evidence is at; if the evidence does not tell, it waits for a person (pending)
and is never put on both parts.

A package holds reviews.json {applied: {symbol: [decision]}, pending: [decision + candidates]}: open_index applies it.
"""
from __future__ import annotations

import json
from pathlib import Path

from vlmbaseline.maps.identity import carry_review

SCOPES = ("delete", "label", "name")


def apply(idx, symbol, scope, value):
    """One decision on an index (in place). False if the object is not there."""
    o = idx.obj.get(symbol)
    if o is None:
        return False
    if scope == "delete":
        idx.s.objects = [x for x in idx.s.objects if x.symbol != symbol]
        del idx.obj[symbol]
        if o in idx.on_place.get(o.place, []):
            idx.on_place[o.place].remove(o)
        idx.labels[o.label] -= 1
    elif scope == "label":
        idx.labels[o.label] -= 1
        o.label = str(value)
        idx.labels[o.label] += 1
    elif scope == "name":
        o.vlm = dict(o.vlm or {}, 이름=str(value))
    else:
        raise ValueError(f"scope must be one of {SCOPES}")
    return True


def carry(ids, decisions, version, scene):
    """{'applied': {symbol: [decision]}, 'pending': [...]} of version for decisions made on any version."""
    applied, pending = {}, []
    for d in decisions:
        if d["map_version"] == version:
            applied.setdefault(d["symbol"], []).append(d)
            continue
        r = carry_review(ids, {"subject": d["subject_id"] or d["symbol"], "map_version": d["map_version"],
                               "evidence_xy": d.get("evidence_xy")}, version, scene)
        if "to" in r:
            applied.setdefault(r["to"], []).append(dict(d, carried_to=r["to"]))
        else:
            pending.append(dict(d, candidates=r["pending"], why=r["why"]))
    return {"map_version": version, "applied": applied, "pending": pending}


def apply_file(idx, path):
    p = Path(path)
    if not p.exists():
        return 0
    r = json.loads(p.read_text())
    n = 0
    for sym, ds in r.get("applied", {}).items():
        for d in sorted(ds, key=lambda d: d.get("decision_id", 0)):
            n += apply(idx, sym, d["scope"], d.get("value"))
            if d["scope"] == "delete":
                break
    idx.pending_reviews = r.get("pending", [])
    return n
