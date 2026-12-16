"""Object identities that outlive a map version (design 6.2, 6.3).

The O… symbol of an object is Hydra's node name in one export: it changes when the map is rebuilt. A persistent id
(`obj-<n>`) stays with the thing. Each package holds identity.json:

  {"map_version", "base": the version it was resolved against,
   "objects": {symbol: pid},                       the objects of this version
   "members": {pid: [pid, ...]},                   the things a pid stands for here (more than itself after a merge)
   "status":  {pid: "alias:<pid>" | "tombstone" | "split:<pid>,<pid>"},   ids no longer an object of their own
   "last":    {pid: [x, y, z]},                    where each id was last (to restore merged ones on a split)
   "changes": [{op, inputs, outputs, evidence}],   keep / new / merge / split / gone / hold, this version against base
   "next": n}

Same thing (6.3): near (centres within NEAR_M), labels compatible (one contains the other, or a Korean name of it) or
SigLIP2 features alike (cosine >= FEAT_SAME). The pairs make groups: 1 old : 1 new = kept, 2+ old : 1 new = merged
(the new object keeps the id seen most, the others become its aliases), 1 old : 2+ new = split (if the old id stood for
several things, each goes back to the new object nearest where it was; else every part gets a new id and the old one
records the split), old with no new = gone (tombstone), new with no old = new. A pair that is near but neither label
nor look agree is not joined: the new object gets a new id and the change is 'hold' (a person looks).

A reference made on version V (an observation, a review) is resolved as of V: the things its id stood for then, and
the objects of now holding any of them. One = that object; two or more = candidates (never copied to both); none = gone.

    python -m vlmbaseline.maps.identity <new export> --base <package of the base version> --out identity.json
    python -m vlmbaseline.maps.identity <export> --first --out identity.json     (the first version: all new)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

NEAR_M = 0.8  # a rebuilt map moves an object's box centre by 0.1-0.5 m; two chairs side by side are ~0.6-1 m apart
FEAT_SAME = 0.8  # SigLIP2 image embeddings of one object seen in two sessions (same-object test of the OV fusion)
EVIDENCE_M = 1.0  # a review's evidence (where the reviewer saw it) picks a part of a split within this distance


def _xyz(o):
    return [round(float(v), 3) for v in o.center[:3]]


def labels_agree(a, b):
    a, b = a.strip().lower(), b.strip().lower()
    if not a or not b:  # no label (a raw Hydra object): the look decides
        return False
    return a == b or a in b or b in a


def _cos(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def same_thing(o, n):
    """'yes' (one thing), 'maybe' (near, but neither label nor look agree: hold), None (not the same)."""
    if np.linalg.norm(o.center[:3] - n.center[:3]) > NEAR_M:
        return None
    c = _cos(o.feature, n.feature)
    if labels_agree(o.label, n.label) or (c is not None and c >= FEAT_SAME):
        return "yes"
    return "maybe"


def inside(a, b, pad=0.2):
    """a's centre within b's box (+ pad): a part of b."""
    return bool(np.all(np.abs(a.center[:3] - b.center[:3]) <= b.size[:3] / 2 + pad))


def first(scene, version):
    """identity.json of a first version: every object a new id."""
    objs = {o.symbol: f"obj-{i + 1}" for i, o in enumerate(scene.objects)}
    return {"map_version": version, "base": None, "objects": objs, "members": {p: [p] for p in objs.values()},
            "status": {}, "last": {objs[o.symbol]: _xyz(o) for o in scene.objects},
            "changes": [{"op": "new", "inputs": [], "outputs": [p]} for p in objs.values()], "next": len(objs) + 1}


def resolve(base_scene, base_id, scene, version, n_obs=None):
    """identity.json of scene (a new version) against base_scene with its identity base_id."""
    pid_of = base_id["objects"]
    members = {p: list(m) for p, m in {**base_id.get("history", {}), **base_id["members"]}.items()}
    status, last = dict(base_id["status"]), dict(base_id["last"])
    nxt = base_id["next"]
    old = {o.symbol: o for o in base_scene.objects if o.symbol in pid_of}
    new = {o.symbol: o for o in scene.objects}
    # candidate pairs, nearest first: each old and each new object in one pair at most (dense rows of the same thing,
    # potted plants 0.3 m apart, stay one to one); what is left is a merge or a split only if it lies inside the box
    # of the object it would join
    yes, maybe = [], []
    for so, o in old.items():
        for sn, n in new.items():
            s = same_thing(o, n)
            if s == "yes":
                yes.append((float(np.linalg.norm(o.center[:3] - n.center[:3])), so, sn))
            elif s == "maybe":
                maybe.append((so, sn))
    match, taken = {}, set()
    for _, so, sn in sorted(yes):
        if so not in match and sn not in taken:
            match[so] = sn
            taken.add(sn)
    into = {sn: [so] for so, sn in match.items()}  # new -> the olds it stands for
    parts = {so: [sn] for so, sn in match.items()}  # old -> the news it became
    for _, so, sn in sorted(yes):
        if so not in match and sn in taken and inside(old[so], new[sn]):
            into[sn].append(so)
            match[so] = sn
    for _, so, sn in sorted(yes):
        if sn not in taken and so in parts and len(into[parts[so][0]]) == 1 and inside(new[sn], old[so]):
            parts[so].append(sn)
            taken.add(sn)
    groups = []
    for sn, olds in into.items():
        if len(olds) > 1:
            groups.append((olds, [sn]))
    for so, news in parts.items():
        if len(into[news[0]]) == 1:
            groups.append(([so], news))
    objects, changes = {}, []

    def fresh():
        nonlocal nxt
        p = f"obj-{nxt}"
        nxt += 1
        members[p] = [p]
        return p

    used_old = set()
    for olds, news in sorted(groups, key=lambda g: sorted(g[1])):
        olds, news = sorted(olds), sorted(news)
        used_old |= set(olds)
        pids = [pid_of[s] for s in olds]
        if len(olds) == 1 and len(news) == 1:
            objects[news[0]] = pids[0]
            changes.append({"op": "keep", "inputs": pids, "outputs": pids})
        elif len(news) == 1:  # merged: the id seen most survives, the others are its aliases
            keep = max(pids, key=lambda p: ((n_obs or {}).get(p, 0), -int(p.split("-")[1])))
            for p in pids:
                if p != keep:
                    members[keep] = sorted(set(members[keep]) | set(members.get(p, [p])), key=_num)
                    status[p] = f"alias:{keep}"
            objects[news[0]] = keep
            changes.append({"op": "merge", "inputs": pids, "outputs": [keep]})
        else:  # split (or several olds into several news: treated as a split of all of them)
            things = sorted({m for p in pids for m in members.get(p, [p])}, key=_num)
            out = {}
            if len(things) > 1:  # the things the old id(s) stood for go back each to the nearest part (closest first)
                pairs = sorted((float(np.linalg.norm(new[s].center[:3] - np.asarray(last[m]))), m, s)
                               for m in things if m in last for s in news)
                for _, m, s in pairs:
                    if m not in out and s not in out.values():
                        out[m] = s
            for m, s in out.items():
                objects[s] = m
                members[m] = [m]
                status.pop(m, None)
            for s in news:
                if s not in objects:
                    objects[s] = fresh()
            outs = [objects[s] for s in news]
            for p in pids:
                if p not in outs:
                    status[p] = "split:" + ",".join(outs)
            changes.append({"op": "split", "inputs": pids, "outputs": outs})
    for so in sorted(set(old) - used_old):
        p = pid_of[so]
        hold = [sn for o2, sn in maybe if o2 == so and sn not in objects]
        status[p] = "tombstone"
        changes.append({"op": "gone", "inputs": [p], "outputs": []})
        for sn in hold:  # near but not clearly the same: a new id, a person decides
            objects[sn] = fresh()
            changes.append({"op": "hold", "inputs": [p], "outputs": [objects[sn]],
                            "evidence": {"why": "가까우나 라벨·모양이 다름", "old": old[so].label, "new": new[sn].label}})
    for sn in sorted(set(new) - set(objects)):
        objects[sn] = fresh()
        changes.append({"op": "new", "inputs": [], "outputs": [objects[sn]]})
    for s, p in objects.items():
        if len(members.get(p, [p])) == 1:  # a merged object's things keep where each was seen apart
            last[p] = _xyz(new[s])
    live = set(objects.values())
    return {"map_version": version, "base": base_id["map_version"], "objects": objects,
            "members": {p: members.get(p, [p]) for p in sorted(live, key=_num)},
            "history": {p: m for p, m in members.items() if p not in live},
            "status": status, "last": last, "changes": changes, "next": nxt,
            "counts": dict(Counter(c["op"] for c in changes))}


def _num(p):
    return int(p.split("-")[1])


class Identities:
    """The identity files of several versions (a server or a device keeps the ones of its packages)."""

    def __init__(self):
        self.v = {}

    def add(self, ident):
        self.v[ident["map_version"]] = ident
        return self

    def pid(self, version, symbol):
        return self.v[version]["objects"].get(str(symbol).upper())

    def things(self, version, pid):
        """What pid stood for on version: its members then (an alias stands for its survivor's members)."""
        i = self.v[version]
        if pid in i["members"]:
            return set(i["members"][pid])
        st = i["status"].get(pid, "")
        if st.startswith("alias:"):
            return self.things(version, st[6:])
        return {pid}

    def resolve(self, ref_version, ref, version):
        """The objects (symbols) of version a reference made on ref_version means: ref is a symbol of ref_version or
        a pid. [] = gone; one = that object; more = candidates."""
        if ref_version not in self.v or version not in self.v:
            return []
        pid = ref if str(ref).startswith("obj-") else self.pid(ref_version, ref)
        if pid is None:
            return []
        things = self.things(ref_version, pid)
        cur = self.v[version]
        sym_of = {p: s for s, p in cur["objects"].items()}
        out = []
        for p, ms in cur["members"].items():
            if things & set(ms) and p in sym_of:
                out.append(sym_of[p])
        if not out:  # ids made by a split without history: follow split records
            for p in things:
                st = cur["status"].get(p, "")
                if st.startswith("split:"):
                    out += [sym_of[q] for q in st[6:].split(",") if q in sym_of]
        return sorted(set(out))


def carry_review(ids, rec, version, scene):
    """Where a review decision of an object goes on version: {'to': symbol} or {'pending': [candidates], 'why'}.
    rec: {subject (symbol), map_version, evidence_xy}. Never to two objects."""
    cand = ids.resolve(rec["map_version"], rec["subject"], version)
    if len(cand) == 1:
        return {"to": cand[0]}
    if not cand:
        return {"pending": [], "why": "대상이 새 판에 없음"}
    ev = rec.get("evidence_xy")
    if ev is not None:
        objs = {o.symbol: o for o in scene.objects}
        d = sorted((float(np.linalg.norm(objs[s].center[:2] - np.asarray(ev[:2], float))), s) for s in cand)
        # the evidence clearly at one part: within EVIDENCE_M, and the next part twice as far and 10 cm farther
        if d[0][0] <= EVIDENCE_M and (len(d) == 1 or (d[1][0] > 2 * d[0][0] and d[1][0] - d[0][0] > 0.1)):
            return {"to": d[0][1]}
    return {"pending": cand, "why": "나뉜 물체: 증거로 정할 수 없음"}


def main():
    from vlmbaseline.scene import load_export
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--version", required=True)
    ap.add_argument("--base", help="package of the base version (with identity.json and export/)")
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = load_export(a.export)
    if a.first:
        r = first(s, a.version)
    else:
        b = Path(a.base)
        r = resolve(load_export(b / "export"), json.loads((b / "identity.json").read_text()), s, a.version)
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(r.get("counts") or f"{len(r['objects'])} new")


if __name__ == "__main__":
    main()
