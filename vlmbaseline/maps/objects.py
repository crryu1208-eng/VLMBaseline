"""The candidate's objects: the base version's checked objects carried, what the new sessions saw checked against
them, and only what is really new left to a person (stage 8).

The base version's objects were checked by hand (lab_03: 306 fused objects looked at one by one, 192 removed as
junk / mixed / parts, labels, joins and door boxes set by hand). A new fusion of the merged map would make all of
that again, under new numbers. So the candidate's objects are made from:

  base objects     the base version's export objects (checked), node and attributes as they are, attached to the
                   candidate's nearest floor place (not an island). The merged map is in the reference's frame, so
                   they stay where they were.
  new fusion       the open-vocabulary objects fused from the new sessions' keyframes only (ov_session.py fuse with
                   their kf dirs), and the Hydra objects of the merged map, each tested against
                     - a base object: the same thing (identity.same_thing 'yes') or a part of one (inside its box)
                       -> seen again: dropped, the base object stays (counted as evidence)
                     - an object removed in the base version's check (ov_objects.json `removed`, its check code; Hydra
                       objects in closed_removed.json) -> removed again, with that reason
                     - else -> pending: a person decides (objects_check.json), with what it is near
  decisions        a person's decisions on pending objects (cfg object_checks; the server's check page writes them,
                   stage 9): {"decisions": [{symbol, decision "keep" | "remove", label, center, size, emb, by, t}]}.
                   Each names the object by what it is, not only by its number: a new fusion numbers objects anew,
                   so a decision goes to the pending object with its symbol at the same spot, else to the one that is
                   the same thing (identity.same_thing 'yes') nearest to it; one never left over is reported
                   (`unmatched`). Kept ones go in with their label; pending ones without a decision stay out of the
                   candidate (the gate counts them). The old form {symbol: "keep" | "remove" | {"label": word}} is
                   still read (by number only).
  removed record   what checks removed travels with every version (package removed_objects.json): the base
                   version's, + what a person removes now, so a thing removed once is not asked about again
  gone?            a base object the new sessions did not see again, though their camera looked at its place
                   (LOOK_MIN frames, nothing in front) and mostly saw through it (the depth behind its box): left to a
                   person as 'gone' (stage 12): remove (it is not there any more) or keep (it is; the fusion missed
                   it). Until decided it stays. A base object never looked at stays without a question.

    python -m vlmbaseline.maps.objects <candidate export> <base export> <fused dsg.json> <out export>
        [--fused-objects ov_objects.json] [--decisions checks.json]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import numpy as np

from vlmbaseline.maps.identity import inside, same_thing
from vlmbaseline.scene.loader import OBJECTS, PLACES, Object, _symbol

CHECK_WHY = {"J": "기준 판 확인에서 지움: 물체 아님(벽·바닥·천장·흐림)", "M": "기준 판 확인에서 지움: 주변과 섞임",
             "P": "기준 판 확인에서 지움: 부분·중복", None: "기준 판 확인에서 지움"}
LINK = ("keyframes", "observations", "camera_calib.json", "README.md")


def _kind(n):
    return n["layer"], n.get("partition", 0)


def _obj(n, label=None):
    a = n["attributes"]
    ov = (a.get("metadata") or {}).get("ov") or {}
    f = (a.get("semantic_feature") or {}).get("data")
    bb = a["bounding_box"]
    return Object(id=n["id"], symbol=_symbol(n["id"]), label=label if label is not None else a.get("name") or "",
                  center=np.asarray(bb["world_P_center"], float), size=np.asarray(bb["dimensions"], float),
                  feature=np.asarray(f, np.float32) if f else None,
                  source="hydra" if ov.get("source") == "hydra" or ov.get("id") is None else "ov",
                  top3=ov.get("top3", []), n_obs=ov.get("n_obs", 0))


def removed_record(base_export):
    """What a version's check removed, as records {symbol, label, center, size, emb (base64 float16) | None, why}:
    fused objects (ov_objects.json `removed`, its check code) and Hydra objects (closed_removed.json, their boxes
    from the graph before the open-vocabulary objects)."""
    b = Path(base_export) / "hydra/backend"
    out = []
    f = b / "ov_objects.json"
    if f.exists():
        for r in json.loads(f.read_text()):
            if r.get("removed"):
                out.append({"symbol": f"fusion {r['id']}", "label": r.get("label_manual") or r.get("label") or "",
                            "center": r["center"], "size": r["size"], "emb": r.get("emb"),
                            "why": CHECK_WHY.get(r.get("check"), CHECK_WHY[None])})
    f, g = b / "closed_removed.json", b / "before_ov_objects/dsg.json"
    if f.exists() and g.exists():
        gone = set(json.loads(f.read_text()))
        for n in json.loads(g.read_text())["nodes"]:
            if _kind(n) == OBJECTS and _symbol(n["id"]) in gone:
                o = _obj(n)
                out.append({"symbol": f"hydra {o.symbol}", "label": o.label, "center": o.center.tolist(),
                            "size": o.size.tolist(), "emb": None,
                            "why": "기준 판 확인에서 지움: 열린 어휘 물체와 중복된 Hydra 물체"})
    return out


def _as_objects(record):
    out = []
    for r in record:
        emb = np.frombuffer(base64.b64decode(r["emb"]), np.float16).astype(np.float32) if r.get("emb") else None
        o = Object(id=-1, symbol=r["symbol"], label=r["label"], center=np.asarray(r["center"], float),
                   size=np.asarray(r["size"], float), feature=emb, source="ov", top3=[], n_obs=0)
        o.why = r["why"]
        out.append(o)
    return out


def _record_of(n, why):
    o = _obj(n)
    f = (n["attributes"].get("semantic_feature") or {}).get("data")
    return {"symbol": o.symbol, "label": o.label, "center": o.center.tolist(), "size": o.size.tolist(),
            "emb": base64.b64encode(np.asarray(f, np.float16).tobytes()).decode() if f else None, "why": why}


SAME_SPOT_M = 0.05
GONE_V = 2          # the gone rules' version (a change reruns the objects step)
LOOK_MIN = 10       # new session frames that looked at a base object's place (nothing in front, 0.8-4 m, in view)
GONE_SHARE = 0.6    # of those, the share that saw through it (depth behind its box): gone?
ALIGN_ERR_M = 0.3   # how far a new session's frame may be off where it looks (alignment): 'through' around that
BASE_THROUGH = 0.3  # the base session's own frames saw through its place this often (or more): the place is not a
                    # surface (seen through a glass pane, a depth error), so 'through' now says nothing (stage 13)
DOOR_NEAR_M = 0.5   # this close to a base door's box (DOOR_LABELS): it may hang on the door, gone when it opens
DOOR_LABELS = ("door", "elevator", "gate", "shutter")


def _box_gap(a, b):
    """The gap between two objects' boxes (0: they touch or overlap)."""
    lo, hi = a.center[:3] - a.size / 2, a.center[:3] + a.size / 2
    blo, bhi = b.center[:3] - b.size / 2, b.center[:3] + b.size / 2
    return float(np.linalg.norm(np.maximum(0, np.maximum(blo - hi, lo - bhi))))


def unsure_gone(o, base, look_b, thr_b):
    """Why a base object the new sessions saw through is not asked about as gone, or None. Its place seen through by
    the base session too (it never sat on a surface seen from there); or it may hang on a door (opened since)."""
    if look_b and thr_b >= BASE_THROUGH * look_b:
        return "base_through"
    if any(any(k in d.label for k in DOOR_LABELS) and d.symbol != o.symbol and _box_gap(o, d) <= DOOR_NEAR_M
           for d in base):
        return "door"
    return None


def looked(objs, frames_jsonl, cam, sessions, every=2):
    """For each object (Object), in the sessions' frames (every `every`th): how many looked at its place with nothing
    in front, and how many of these saw through it. (looked, through) arrays."""
    from PIL import Image
    from vlmbaseline.maps.report import frames
    n = len(objs)
    look, through = np.zeros(n, int), np.zeros(n, int)
    if not n:
        return look, through
    C = np.stack([o.center[:3] for o in objs])
    half = np.array([float(np.max(o.size)) / 2 for o in objs])
    W, H, fx, fy, cx, cy = (cam[k] for k in ("width", "height", "fx", "fy", "cx", "cy"))
    for R, t, d, _, dep in frames(frames_jsonl, sessions)[::every]:
        p = (C - t) @ R  # in the camera: R^T (c - t)
        z = p[:, 2]
        u, v = fx * p[:, 0] / np.maximum(z, 1e-3) + cx, fy * p[:, 1] / np.maximum(z, 1e-3) + cy
        ok = np.flatnonzero((z > 0.8) & (z < 4.0) & (u > 0.1 * W) & (u < 0.9 * W) & (v > 0.1 * H) & (v < 0.9 * H))
        if not len(ok):
            continue
        try:
            D = np.asarray(Image.open(d / dep), np.float32) / 1000.0
        except OSError:
            continue
        for i in ok:
            pt = D[max(int(v[i]) - 2, 0):int(v[i]) + 3, max(int(u[i]) - 2, 0):int(u[i]) + 3]
            pt = pt[pt > 0]
            if not pt.size:
                continue
            dz = float(np.median(pt))
            if dz < z[i] - half[i] - 0.3:
                continue  # something in front: not looked at
            look[i] += 1
            # through: nothing at the object's depth anywhere it could be, the box and the alignment's error
            # (ALIGN_ERR_M) around it; a thin thing on a wall next to an open door is otherwise 'seen through'
            r = int(fx * (half[i] + ALIGN_ERR_M) / z[i])
            win = D[max(int(v[i]) - r, 0):int(v[i]) + r + 1, max(int(u[i]) - r, 0):int(u[i]) + r + 1]
            win = win[win > 0]
            through[i] += bool(win.size) and float(np.percentile(win, 2)) > z[i] + half[i] + 0.3
    return look, through


def load_decisions(path):
    """The decisions file as records {symbol, decision, label, center?, size?, emb?, kind?} (the old {symbol: d} form
    too). kind 'gone': on a base object asked about as gone (by its symbol)."""
    if not path or not Path(path).exists():
        return []
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "decisions" in d:
        return [r for r in d["decisions"] if r.get("decision") in ("keep", "remove")]
    out = []
    for sym, v in d.items():
        lab = v.get("label") if isinstance(v, dict) else None
        out.append({"symbol": sym, "decision": "remove" if v == "remove" else "keep", "label": lab})
    return out


def match_decisions(pending, records):
    """{symbol of a pending object: record}; and the records no pending object took. pending: [(symbol, Object)]."""
    got, left = {}, []
    free = dict(pending)
    for r in records:
        if "center" not in r:  # by number only
            if r["symbol"] in free:
                got[r["symbol"]] = r
                free.pop(r["symbol"])
            else:
                left.append(r)
            continue
        c = np.asarray(r["center"], float)
        o = free.get(r["symbol"])
        if o is not None and np.linalg.norm(o.center[:3] - c[:3]) <= SAME_SPOT_M:
            got[r["symbol"]] = r
            free.pop(r["symbol"])
            continue
        ro = _as_objects([{**r, "why": "", "label": r.get("orig_label") or r.get("label") or ""}])[0]
        best = None
        for sym, o in free.items():
            if same_thing(ro, o) == "yes":
                d = float(np.linalg.norm(o.center[:3] - c[:3]))
                if best is None or d < best[0]:
                    best = (d, sym)
        if best is None:
            left.append(r)
        else:
            got[best[1]] = r
            free.pop(best[1])
    return got, left


def _emb(n):
    f = (n["attributes"].get("semantic_feature") or {}).get("data")
    return base64.b64encode(np.asarray(f, np.float16).tobytes()).decode() if f else None


def classify(new, base, removed):
    """('seen', base object) | ('removed', removed object) | ('pending', hint)."""
    near = sorted(base, key=lambda b: float(np.linalg.norm(b.center[:2] - new.center[:2])))
    for b in near[:6]:
        if same_thing(b, new) == "yes" or inside(new, b) or inside(b, new, pad=0.0):
            return "seen", b
    for r in sorted(removed, key=lambda r: float(np.linalg.norm(r.center[:2] - new.center[:2])))[:6]:
        if same_thing(r, new) == "yes":
            return "removed", r
    hint = None
    if near and np.linalg.norm(near[0].center[:2] - new.center[:2]) <= 1.5:
        b = near[0]
        hint = {"near": b.symbol, "label": b.label, "dist_m": round(float(np.linalg.norm(b.center[:2] - new.center[:2])), 2)}
    return "pending", hint


def build(cand_export, base_export, fused_dsg, out, fused_objects=None, decisions=None, removed=None,
          frames=None, cam=None, sessions=None, base_sessions=None):
    """removed: the base version's record of what checks removed (its package's removed_objects.json); None: read
    from the base export's check files. Writes <out>/removed_objects.json: that record + what this version's check
    removed (carried again, or a person's 'remove'), for the next version. frames, cam, sessions: the merged frames,
    the camera and the new sessions' names, to ask about base objects gone (none given: not asked); base_sessions:
    the base's own (its frames tell a place never seen as a surface)."""
    cand_export, base_export, out = Path(cand_export), Path(base_export), Path(out)
    g = json.loads((cand_export / "hydra/backend/dsg.json").read_text())
    base_g = json.loads((base_export / "hydra/backend/dsg.json").read_text())
    fused_g = json.loads(Path(fused_dsg).read_text())
    records = load_decisions(decisions)
    gone_dec = {r["symbol"]: r for r in records if r.get("kind") == "gone"}
    records = [r for r in records if r.get("kind") != "gone"]
    best = {}
    if fused_objects and Path(fused_objects).exists():
        best = {str(r["id"]): r for r in json.loads(Path(fused_objects).read_text())}

    # floor places with edges, islands left out (spatial/tools.py)
    from vlmbaseline.scene import load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    idx = SpatialIndex(load_export(cand_export))
    pids = [p for p in idx.adj if p not in idx.islands]
    pxy = np.array([idx.place[p].center[:2] for p in pids])

    def parent(c):
        return int(pids[int(np.linalg.norm(pxy - np.asarray(c[:2]), axis=1).argmin())])

    base_nodes = [n for n in base_g["nodes"] if _kind(n) == OBJECTS]
    base = [_obj(n) for n in base_nodes]
    record = json.loads(Path(removed).read_text()) if removed else removed_record(base_export)
    removed = _as_objects(record)
    newly = []
    rows, seen = [], {}
    keep_new = []
    found = []
    for n in fused_g["nodes"]:
        if _kind(n) != OBJECTS:
            continue
        o = _obj(n)
        found.append((n, o, *classify(o, base, removed)))
    dec, unmatched = match_decisions([(o.symbol, o) for n, o, k, x in found if k == "pending"], records)
    for n, o, k, x in found:
        ov = (n["attributes"].get("metadata") or {}).get("ov") or {}
        r = {"symbol": o.symbol, "label": o.label, "source": o.source, "xy": [round(float(v), 2) for v in o.center[:2]],
             "center": [round(float(v), 3) for v in o.center[:3]],
             "size": [round(float(v), 2) for v in o.size], "n_obs": o.n_obs, "top3": o.top3, "result": k}
        if ov.get("id") is not None and str(ov["id"]) in best:
            b = best[str(ov["id"])]
            r.update(fusion_id=ov["id"], best_stamp=b.get("best_stamp"), best_box=b.get("best_box"))
        if k == "seen":
            r["base"] = x.symbol
            seen.setdefault(x.symbol, []).append(o.symbol)
        elif k == "removed":
            r["why"], r["as"] = x.why, x.symbol
        else:
            r["hint"], r["emb"] = x, _emb(n)
            d = dec.get(o.symbol)
            if d is not None:
                r["decision"] = ("remove" if d["decision"] == "remove" else {"label": d["label"]} if d.get("label")
                                 else "keep")
                if d.get("by"):
                    r["decided_by"] = d["by"]
                if d["symbol"] != o.symbol:
                    r["decided_as"] = d["symbol"]  # decided on an earlier fusion's number
                if d["decision"] == "remove":
                    newly.append(_record_of(n, "사람 확인에서 지움"))
                else:
                    keep_new.append((n, d.get("label")))
        rows.append(r)

    # base objects not seen again whose place the new sessions looked at and saw through: gone? (a person decides)
    gone_rm = set()
    unseen = [b for b in base if b.symbol not in seen]
    if frames and cam and sessions and Path(frames).exists():
        look, thr = looked(unseen, frames, cam, sessions)
        maybe = [i for i, (n, m) in enumerate(zip(look, thr)) if n >= LOOK_MIN and m >= GONE_SHARE * n]
        lb, tb = looked([unseen[i] for i in maybe], frames, cam, base_sessions) if base_sessions and maybe else \
            (np.zeros(len(maybe), int), np.zeros(len(maybe), int))
        for i, nb, mb in zip(maybe, lb, tb):
            b, n, m = unseen[i], look[i], thr[i]
            r = {"symbol": b.symbol, "label": b.label, "source": b.source, "xy": [round(float(v), 2) for v in b.center[:2]],
                 "center": [round(float(v), 3) for v in b.center[:3]], "size": [round(float(v), 2) for v in b.size],
                 "n_obs": b.n_obs, "top3": b.top3, "result": "gone", "looked": int(n), "through": int(m),
                 "base_looked": int(nb), "base_through": int(mb)}
            why = unsure_gone(b, base, int(nb), int(mb))
            if why:  # not asked: kept, the reason listed
                rows.append(dict(r, result="gone_unsure", why=why))
                continue
            d = gone_dec.get(b.symbol)
            if d is not None:
                r["decision"] = d["decision"]
                if d.get("by"):
                    r["decided_by"] = d["by"]
                if d["decision"] == "remove":
                    gone_rm.add(b.symbol)
            rows.append(r)
    base_nodes = [n for n in base_nodes if _symbol(n["id"]) not in gone_rm]

    # the graph: candidate without its objects, + base objects + kept new ones, each under a floor place
    nodes = [n for n in g["nodes"] if _kind(n) != OBJECTS]
    kinds = {n["id"]: _kind(n) for n in g["nodes"]}
    edges = [e for e in g["edges"] if kinds.get(e["source"]) != OBJECTS and kinds.get(e["target"]) != OBJECTS]
    used = {n["id"] for n in nodes}
    info = next((e.get("info") for e in g["edges"] if e.get("info") is not None), {"weight": 1.0, "weighted": False})
    added = 0
    for n, lab in [(n, None) for n in base_nodes] + keep_new:
        n = json.loads(json.dumps(n))
        while n["id"] in used:  # a new object numbered like a base one: the next free number
            n["id"] += 1
        used.add(n["id"])
        if lab:
            n["attributes"]["name"] = lab
            n["attributes"].setdefault("metadata", {}).setdefault("ov", {})["label_manual"] = lab
        nodes.append(n)
        edges.append({"info": info, "source": parent(n["attributes"]["bounding_box"]["world_P_center"]),
                      "target": n["id"]})
        added += 1
    g2 = dict(g, nodes=nodes, edges=edges)

    if out.exists():
        import shutil
        shutil.rmtree(out)
    (out / "hydra/backend").mkdir(parents=True)
    for f in LINK:
        if (cand_export / f).exists():
            os.symlink(os.path.relpath((cand_export / f).resolve(), out), out / f)
    for f in (cand_export / "hydra/backend").iterdir():
        if f.name not in ("dsg.json", "dsg_with_mesh.json"):
            os.symlink(os.path.relpath(f.resolve(), out / "hydra/backend"), out / "hydra/backend" / f.name)
    (out / "hydra/backend/dsg.json").write_text(json.dumps(g2))
    counts = {k: sum(r["result"] == k for r in rows) for k in ("seen", "removed", "pending", "gone", "gone_unsure")}
    pend = [r for r in rows if r["result"] == "pending"]
    counts.update(decided=sum("decision" in r for r in pend), kept_new=len(keep_new), base=len(base),
                  base_seen_again=len(seen), objects=added, unmatched=len(unmatched), gone_removed=len(gone_rm))
    rep = {"counts": counts, "objects": rows, "seen_again": seen,
           "unmatched": [{k: r.get(k) for k in ("symbol", "decision", "label", "center", "by")} for r in unmatched]}
    (out / "objects_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    (out / "removed_objects.json").write_text(json.dumps(record + newly, ensure_ascii=False))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand_export")
    ap.add_argument("base_export")
    ap.add_argument("fused_dsg")
    ap.add_argument("out")
    ap.add_argument("--fused-objects")
    ap.add_argument("--decisions")
    ap.add_argument("--removed", help="the base version's removed_objects.json")
    a = ap.parse_args()
    print(json.dumps(build(a.cand_export, a.base_export, a.fused_dsg, a.out, a.fused_objects, a.decisions,
                           a.removed)["counts"],
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
