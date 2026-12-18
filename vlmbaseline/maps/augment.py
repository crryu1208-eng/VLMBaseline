"""Augmentation of a new map version, only what changed (design 6.7).

The VLM descriptions (objects_vlm.json, augment/describe_objects.py) are by symbol of one export. For a new version:
an object kept (identity 'keep') that did not change (same label, moved < MOVED_M, size within SIZE_RATIO, look alike)
keeps its description, now under its new symbol; everything else (new, merged, split, held, changed) is a job for the
describe run. A description never follows an id across a split or a merge (an old one on a split part would describe
the merged blob). The name a description gave is kept: if the new description names it otherwise, the old name stays
and the change waits for a person (names are what users say).

Jobs: {job_id, base_map, map_version, object_id (persistent), symbol, why, evidence (keyframes that see it),
model_revision, prompt_revision}. Results of other jobs (another base, model or prompt) are not taken (6.17).

    python -m vlmbaseline.maps.augment plan <new export> <identity.json> --base <package> --out <dir>
    python -m vlmbaseline.augment.describe_objects <new export> --jobs <dir>/jobs.json --out <dir>   (the VLM run)
    python -m vlmbaseline.maps.augment merge <dir>      -> <dir>/objects_vlm.json (kept + new, names kept)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MOVED_M = 0.3
SIZE_RATIO = 1.5
FEAT_SAME = 0.85
MODEL_REVISION = "Qwen/Qwen3.5-9B@4bit"
PROMPT_REVISION = "describe_objects.PROMPT@v1"


def _prompt_revision():
    try:
        from vlmbaseline.augment.describe_objects import PROMPT
        return "describe_objects.PROMPT@" + hashlib.sha256(PROMPT.encode()).hexdigest()[:8]
    except Exception:
        return PROMPT_REVISION


def unchanged(o, n):
    if o.label != n.label or np.linalg.norm(o.center[:3] - n.center[:3]) > MOVED_M:
        return False
    r = (np.maximum(o.size, 0.05) / np.maximum(n.size, 0.05))
    if np.any(r > SIZE_RATIO) or np.any(r < 1 / SIZE_RATIO):
        return False
    if o.feature is not None and n.feature is not None:
        c = float(np.dot(o.feature, n.feature) / (np.linalg.norm(o.feature) * np.linalg.norm(n.feature) + 1e-9))
        return c >= FEAT_SAME
    return True


def plan(base_scene, base_ident, base_aug, scene, ident, base_map, model_revision=MODEL_REVISION):
    """{'kept': {new symbol: description}, 'jobs': [...]}."""
    pid_old = {p: s for s, p in base_ident["objects"].items()}
    old = {o.symbol: o for o in base_scene.objects}
    ops = {}
    for c in ident["changes"]:
        for p in c["outputs"]:
            ops[p] = c["op"]
    kept, jobs, prompt = {}, [], _prompt_revision()
    for n in scene.objects:
        pid = ident["objects"][n.symbol]
        op = ops.get(pid, "keep")
        so = pid_old.get(pid)
        why = op
        if op == "keep" and so in old and so in base_aug and base_aug[so].get("ok"):
            if unchanged(old[so], n):
                kept[n.symbol] = dict(base_aug[so], carried_from=so, object_id=pid)
                continue
            why = "changed"
        elif op == "keep":
            why = "no_description"
        jobs.append({"job_id": hashlib.sha256(f"{ident['map_version']}/{pid}/{model_revision}/{prompt}".encode())
                     .hexdigest()[:12], "base_map": base_map, "map_version": ident["map_version"], "object_id": pid,
                     "symbol": n.symbol, "why": why, "old_symbol": so if op == "keep" else None,
                     "model_revision": model_revision, "prompt_revision": prompt})
    return {"kept": kept, "jobs": jobs}


AREA_KEYS = ("이름", "종류", "설명", "용도", "특징")
AREAS_METHOD = "keep-base-areas"  # in the flow's augment step configuration: a new method makes the step run again
AREA_NEAR_M = 0.5  # a new place this close to a place of the base version stays in that place's area (6.6)
AREA_ATTACH_M = 3.5  # walking distance from such places within which a new place joins their area


def plan_areas(base_idx, base_areas, idx, radius=7.0, min_places=12):
    """Areas of a new version (6.6): every place within 0.5 m of a base version place keeps that place's area, and
    the places within 3.5 m of walking of those join the nearest kept area; only the rest is split anew (as
    describe_areas does, no model), and a new piece smaller than `min_places` joins the area it shares most edges
    with. Kept areas keep their id, name and description; new areas get ids after the base's and are jobs. Places
    off the largest connected piece (islands) are in no area, as split_areas leaves them.
    ({area id: entry}, [area ids to describe])."""
    from collections import Counter
    from types import SimpleNamespace

    from vlmbaseline.augment.describe_areas import area_table
    from vlmbaseline.maps.gate import components
    from vlmbaseline.spatial.areas import _multi_dijkstra, split_areas
    comps = components(idx)
    main = comps[0] if comps else set()
    adj = {p: [(v, w) for v, w in idx.adj[p] if v in main] for p in main}
    oc, owner = [], []
    for a, r in base_areas.items():
        for p in r.get("places", []):
            if p in base_idx.place:
                oc.append(base_idx.place[p].center[:2])
                owner.append(a)
    oc = np.asarray(oc) if oc else np.zeros((0, 2))
    keep = {}
    for p in adj:
        if len(oc):
            d = np.linalg.norm(oc - idx.place[p].center[:2], axis=1)
            k = int(d.argmin())
            if d[k] <= AREA_NEAR_M:
                keep[p] = owner[k]
    groups, rest = {}, []
    seeds = list(keep)
    dist, near = _multi_dijkstra(adj, seeds) if seeds else ({}, {})
    for p in adj:
        if p in dist and dist[p] <= AREA_ATTACH_M:
            groups.setdefault(keep[seeds[near[p]]], []).append(p)
        else:
            rest.append(p)
    if rest:
        inside = set(rest)
        sub = {p: [(v, w) for v, w in adj[p] if v in inside] for p in rest}
        pieces = split_areas(SimpleNamespace(adj=sub, place=idx.place), radius=radius, min_places=min_places)
        nxt = max(list(base_areas) + list(groups) + [0]) + 1
        where = {p: a for a, ps in groups.items() for p in ps}
        for ps in pieces.values():
            share = Counter(where[v] for p in ps for v, _ in adj[p] if v in where)
            if len(ps) < min_places and share:
                groups[share.most_common(1)[0][0]].extend(ps)
            else:
                groups[nxt] = list(ps)
                nxt += 1
    areas = {a: sorted(ps) for a, ps in sorted(groups.items())}
    tab = area_table(idx, areas)
    out, jobs = {}, []
    for aid, t in tab.items():
        t.pop("kfs", None)
        old = base_areas.get(aid)
        if old and old.get("ok"):
            out[aid] = dict(t, **{k: old[k] for k in AREA_KEYS if k in old}, ok=True, carried_from=aid)
        else:
            out[aid] = dict(t, ok=False)
            jobs.append(aid)
    return out, jobs


def merge(kept, results, jobs, base_aug):
    """objects_vlm.json of the new version: the kept descriptions, and the job results that belong to these jobs
    (same job_id); a re-described object that had a name keeps it, the new one is put aside for a person."""
    out = dict(kept)
    review = []
    by_sym = {j["symbol"]: j for j in jobs}
    for sym, r in results.items():
        j = by_sym.get(sym)
        if j is None or r.get("job_id") != j["job_id"]:
            continue  # another base, model or prompt: not this version's
        r = dict(r, object_id=j["object_id"])
        old = base_aug.get(j.get("old_symbol") or "", {})
        if old.get("이름") and r.get("이름") and r["이름"] != old["이름"]:
            review.append({"object_id": j["object_id"], "symbol": sym, "old_name": old["이름"], "new_name": r["이름"]})
            r["이름_제안"], r["이름"] = r["이름"], old["이름"]
        out[sym] = r
    return out, review


def main():
    from vlmbaseline.scene import load_export
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("export")
    p.add_argument("identity")
    p.add_argument("--base", required=True, help="package of the base version")
    p.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("dir")
    m.add_argument("--base", required=True)
    a = ap.parse_args()
    if a.cmd == "plan":
        b = Path(a.base)
        bm = json.loads((b / "manifest.json").read_text())["map_version"]
        aug = json.loads((b / "augmented/objects_vlm.json").read_text())
        r = plan(load_export(b / "export"), json.loads((b / "identity.json").read_text()), aug,
                 load_export(a.export), json.loads(Path(a.identity).read_text()), bm)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "kept.json").write_text(json.dumps(r["kept"], ensure_ascii=False, indent=1))
        (out / "jobs.json").write_text(json.dumps(r["jobs"], ensure_ascii=False, indent=1))
        print(f"kept {len(r['kept'])}, to describe {len(r['jobs'])}")
    else:
        d = Path(a.dir)
        base_aug = json.loads((Path(a.base) / "augmented/objects_vlm.json").read_text())
        res = json.loads((d / "objects_vlm.jobs.json").read_text()) if (d / "objects_vlm.jobs.json").exists() else {}
        out, review = merge(json.loads((d / "kept.json").read_text()), res,
                            json.loads((d / "jobs.json").read_text()), base_aug)
        (d / "objects_vlm.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
        (d / "name_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1))
        print(f"{len(out)} described, {len(review)} names to check")


if __name__ == "__main__":
    main()
