"""A map version as one package (design 4.2): the localization map (RTAB-Map database), its alignment to the scene graph,
the scene graph export and its augmentation, with a manifest of every file's size and SHA-256.

    maps/<version>/
      manifest.json   map_version, base, created, files {path: {size, sha256}}, db_sha256, export_sha256, align_schema
      rtabmap.db      localization map
      align.json      per-node corrections (live/align.py), with the db_sha256 and export_sha256 it was made from
      export/         hydra/backend/dsg.json, keyframes/keyframes.jsonl, camera_calib.json (what load_export reads)
      augmented/      objects_vlm.json, areas_vlm.json
      identity.json   persistent object ids of this version against its base (identity.py)
      reviews.json    people's decisions carried to this version's objects (reviews.py)
      objects_check.json, removed_objects.json, check_views/<symbol>.jpg   the objects check (objects.py): what
                      was carried, removed again or left to a person, and a picture of each left
    and, after the package, gate.json: the checks before publishing (gate.py; names the manifest it judged)

A package opens only when every file matches the manifest AND the alignment names the same database and export as the
manifest AND every aligned node is in the database: a database from one version with the alignment of another (each
file whole and correctly hashed) does not open (8, stage 4).

    python -m vlmbaseline.maps.package build outputs/maps lab_03-v1 --db outputs/live/maps/lab_03.db \
        --align outputs/live/lab_03_align.json --export data/lab_03 --aug outputs/augmented/lab_03
    python -m vlmbaseline.maps.package verify outputs/maps/lab_03-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

ALIGN_SCHEMA = 1
EXPORT_FILES = ("hydra/backend/dsg.json", "keyframes/keyframes.jsonl", "camera_calib.json")
AUG_FILES = ("objects_vlm.json", "areas_vlm.json")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def export_sha256(files):
    """The export as one hash: of its files' paths and hashes ({path under export/: sha256})."""
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def _put(src, dst, link):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def build(root, version, db, align, export, aug, base=None, link=False, identity=None, reviews=None,
          objects_check=None, removed_objects=None, check_views=None):
    """Make maps/<version> from the files of a version; the manifest last (a package without one is not finished).
    link: the database hard-linked, not copied (saves the disk; but a database written in place later, as RTAB-Map may
    do on close, then no longer matches the manifest and the package stops opening)."""
    out = Path(root) / version
    if out.exists():
        raise FileExistsError(out)
    tmp = Path(root) / f".build-{version}"
    shutil.rmtree(tmp, ignore_errors=True)
    _put(Path(db), tmp / "rtabmap.db", link)
    ex = {}
    for f in EXPORT_FILES:
        _put(Path(export) / f, tmp / "export" / f, False)
        ex[f] = sha256(tmp / "export" / f)
    for f in AUG_FILES:
        if (Path(aug) / f).exists():
            _put(Path(aug) / f, tmp / "augmented" / f, False)
    for name, src in (("identity.json", identity), ("reviews.json", reviews), ("objects_check.json", objects_check),
                      ("removed_objects.json", removed_objects)):
        if src is not None:
            _put(Path(src), tmp / name, False)
    if check_views is not None:  # pictures of the objects left to a person (maps/objects.py)
        for f in sorted(Path(check_views).glob("*.jpg")):
            _put(f, tmp / "check_views" / f.name, False)
    db_sha = sha256(tmp / "rtabmap.db")
    al = json.loads(Path(align).read_text())
    nodes = db_nodes(tmp / "rtabmap.db")
    matched = sum(1 for n in al["nodes"] if n["id"] in nodes)
    al.update(map_version=version, align_schema=ALIGN_SCHEMA, db_sha256=db_sha, export_sha256=export_sha256(ex),
              match={"aligned_nodes": len(al["nodes"]), "in_db": matched, "db_nodes": len(nodes)})
    (tmp / "align.json").write_text(json.dumps(al))
    files = {str(p.relative_to(tmp)): {"size": p.stat().st_size,
                                       "sha256": db_sha if p.name == "rtabmap.db" else sha256(p)}
             for p in sorted(tmp.rglob("*")) if p.is_file()}
    man = {"map_version": version, "base": base, "created": round(time.time(), 1), "align_schema": ALIGN_SCHEMA,
           "db_sha256": db_sha, "export_sha256": export_sha256(ex), "files": files,
           "tools": {"align": "vlmbaseline.live.align", "package": "vlmbaseline.maps.package"}}
    (tmp / "manifest.json").write_text(json.dumps(man, indent=1))
    tmp.rename(out)
    return man


def db_nodes(path):
    """The node ids of an RTAB-Map database (read only)."""
    db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    try:
        return {r[0] for r in db.execute("SELECT id FROM Node")}
    finally:
        db.close()


def verify(path, hashes=True):
    """Problems found in the package at path ([] = it opens). hashes=False skips re-hashing (a package this device
    verified when it took it)."""
    p = Path(path)
    try:
        man = json.loads((p / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        return [f"manifest: {e}"]
    bad = []
    for f, m in man["files"].items():
        fp = p / f
        if not fp.is_file():
            bad.append(f"missing: {f}")
        elif fp.stat().st_size != m["size"]:
            bad.append(f"size: {f}")
        elif hashes and sha256(fp) != m["sha256"]:
            bad.append(f"sha256: {f}")
    if bad:
        return bad
    try:
        al = json.loads((p / "align.json").read_text())
    except (OSError, ValueError) as e:
        return [f"align: {e}"]
    if al.get("align_schema") != ALIGN_SCHEMA:
        bad.append(f"align_schema {al.get('align_schema')}")
    if al.get("db_sha256") != man["db_sha256"] or man["files"]["rtabmap.db"]["sha256"] != man["db_sha256"]:
        bad.append("align.json was not made for this rtabmap.db")
    ex = {f[len("export/"):]: m["sha256"] for f, m in man["files"].items() if f.startswith("export/")}
    if al.get("export_sha256") != man["export_sha256"] or export_sha256(ex) != man["export_sha256"]:
        bad.append("align.json was not made for this export")
    if al.get("map_version") != man["map_version"]:
        bad.append(f"align.json is of {al.get('map_version')}, the package of {man['map_version']}")
    if not bad:
        try:
            nodes = db_nodes(p / "rtabmap.db")
        except sqlite3.Error as e:
            return [f"rtabmap.db: {e}"]
        missing = [n["id"] for n in al["nodes"] if n["id"] not in nodes]
        if missing:
            bad.append(f"{len(missing)} aligned nodes not in rtabmap.db (e.g. {missing[:3]})")
    return bad


def manifest(path):
    return json.loads((Path(path) / "manifest.json").read_text())


def open_index(path, encoder=None):
    """The SpatialIndex of a package (verify it first)."""
    from vlmbaseline.scene import attach_areas, attach_vlm, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    p = Path(path)
    s = load_export(p / "export")
    attach_vlm(s, p / "augmented" / "objects_vlm.json")
    attach_areas(s, p / "augmented" / "areas_vlm.json")
    idx = SpatialIndex(s, encoder)
    idx.map_version = manifest(p)["map_version"]
    from vlmbaseline.maps.reviews import apply_file
    apply_file(idx, p / "reviews.json")
    return idx


def refind(rec, idx, near_m=1.5):
    """The places of idx within near_m (straight line) of a block's blocked stretch (its segment, else its point).
    Stage 4's way of finding a block on another version; it also takes places behind a wall, so blocks are now found
    along the walkable graph (carry.refind_walk); kept for comparison."""
    import numpy as np
    pts = [v for v in (rec.get("segment") or []) if v is not None] or ([rec["xy"]] if rec.get("xy") else [])
    if not pts:
        return []
    a, b = np.asarray(pts[0], float), np.asarray(pts[-1], float)
    v, L2 = b - a, float(np.dot(b - a, b - a))
    out = []
    for p, pl in idx.place.items():
        c = pl.center[:2]
        t = 0.0 if L2 < 1e-12 else float(np.clip(np.dot(c - a, v) / L2, 0.0, 1.0))
        if float(np.linalg.norm(a + t * v - c)) <= near_m:
            out.append(p)
    return out


def take_block(idx, rec, version):
    from vlmbaseline.maps.carry import refind_walk
    """One block record of any version into idx (kept by id: a record already there is left as it is, but for its
    status). Found again by segment when it is of another version; not found = 'recheck' with no places. True if
    placed."""
    have = idx.blocks.records.get(rec["block_id"])
    if have is None:
        same = rec.get("map_version") == version
        places = list(rec["places"]) if same else refind_walk(rec, idx)  # along the walkable graph (carry.py)
        idx.blocks.add(places, rec.get("segment"), rec.get("xy"), rec.get("reporter"), rec.get("t_obs"),
                       version if not same else rec.get("map_version", ""), block_id=rec["block_id"])
        have = idx.blocks.records[rec["block_id"]]
        status = rec["status"] if places or rec["status"] == "cleared" else "recheck"
    else:
        status = rec["status"] if have["places"] or rec["status"] == "cleared" else "recheck"
    idx.blocks.set_status(rec["block_id"], status, rec.get("by"))
    return bool(have["places"])


def carry_blocks(old, idx, version):
    """Every block of another version (a Blocks) into idx (6.5): ids and statuses kept (a cleared one stays cleared,
    so an old copy cannot bring it back). {block_id: 'found' | 'not_found'}."""
    return {bid: "found" if take_block(idx, r, version) else "not_found" for bid, r in old.records.items()}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("root")
    b.add_argument("version")
    b.add_argument("--db", required=True)
    b.add_argument("--align", required=True)
    b.add_argument("--export", required=True)
    b.add_argument("--aug", required=True)
    b.add_argument("--base")
    b.add_argument("--link", action="store_true", help="hard-link the database instead of copying it")
    b.add_argument("--identity", help="identity.json (maps/identity.py)")
    b.add_argument("--reviews", help="reviews.json (maps/reviews.py carry)")
    v = sub.add_parser("verify")
    v.add_argument("path")
    a = ap.parse_args()
    if a.cmd == "build":
        man = build(a.root, a.version, a.db, a.align, a.export, a.aug, a.base, a.link, a.identity, a.reviews)
        print(f"{a.version}: {len(man['files'])} files, db {man['db_sha256'][:12]}")
    else:
        bad = verify(a.path)
        print("ok" if not bad else "\n".join(bad))
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
