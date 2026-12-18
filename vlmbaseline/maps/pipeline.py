"""After a mission: from the uploaded sessions to a candidate map version the leader can publish (design 5).

  judge      the sessions' bundles judged per task (sessions/bundle.py); only those that can be aligned (mesh) and
             rebuilt (bag) go on, the others are named with why
  align:<s>  each session aligned to the reference (the session(s) the base version was built from), several
             candidates, accepted or held (hydra-realtime align_sessions.py)                         [container]
  evidence:<s> a held session (with a base version, no person's pick): its own bag localized in the base version's
             map; the candidate the localized poses agree with is written as its alignment (maps/evidence.py)
  choose     the accepted sessions; held ones are left out (6.13: an island waits for a person)
  merge      one scene graph of the reference and the accepted sessions; sessions recorded at the same time are
             played one after the other (merge_sessions.sh, replay_sessions.py)               [container, GPU]
  ov         (cfg ov) open-vocabulary objects. With a base version: only the new sessions' keyframes are fused
             (ov_session.py extract, or the session's ov/kf made before; fuse into ov_new/) and `objects` carries the
             base version's checked objects and checks the new ones against them and against what its check removed
             (maps/objects.py): only what is really new is left to a person (cfg object_checks: their decisions).
             Without one: every session fused into the merged graph and exported again           [container, GPU]
  export     keyframes and the graph as the export the server reads (export_keyframes.py)            [container]
  locmap     the localization map of all the sessions' bags (scripts/build_map.sh)                   [container]
  align_db   the per-node corrections of that map to the export (live/align.py)
  identity   persistent object ids against the base version (identity.py)
  augment    descriptions kept for unchanged objects and areas, jobs for the rest (augment.py); with cfg describe,
             the VLM describes the jobs (GPU) and the results are merged; else changed objects go undescribed
  reviews    people's decisions carried to the candidate (reviews.py; cfg reviews: GET /api/reviews of the server)
  package    the candidate package (package.py)
  regress:<w>  each walk of cfg walks localized in the candidate (localize_bag.sh) and benchmarked (bench_live.py):
             localized share, first fix, jumps, distance off the floor                               [container]
  gate       the checks before publishing (gate.py), the regression results and the question bench (querybench.py:
             the base version's questions answered by both versions' tools) included
Publishing stays the leader's: POST /api/maps/publish.

Every step records its state in <work>/pipeline.json with a fingerprint of its inputs (the files' paths, sizes and
times, the configuration it uses); `run` skips a step done with the same fingerprint, so after a failure (or a fixed
input) it starts again where it has to. A step whose inputs changed runs again, and so do the steps after it;
except the localization regression, which depends only on the localization map, its alignment and the walk: a new
objects decision does not replay the walks.

Container steps run in the hydra-dev container (`docker exec`); the work folder and the sessions must be under the
data folder it mounts (/home/etri/hydra_data -> /root/data), paths are translated.

    python -m vlmbaseline.maps.pipeline plan cfg.json      # the steps and their commands, nothing run
    python -m vlmbaseline.maps.pipeline run cfg.json [--until <step>]
    python -m vlmbaseline.maps.pipeline status cfg.json
    python -m vlmbaseline.maps.pipeline clean <flows folder> [--apply]   # work folders that can go (and why)

cfg.json: {"candidate": "lab_03-v2", "scene": "lab_03", "work": ".../hydra_data/pipeline/lab_03-v2",
           "maps": "outputs/maps", "base": "lab_03-v1", "reference": {"session": ".../realtime/lab_03",
           "map": "rebuilt/levelled"}, "sessions": [".../uploads/B/lab_02"], "walks": [".../realtime/lab_03/bag"],
           "ov": false, "describe": false, "reviews": null, "align": ".../lab_03_align_db.json" (optional),
           "choose": {"lab_02": 0}  (optional: a person's pick of a held alignment's candidate, by its index),
           "object_checks": ".../checks.json"  (optional: a person's decisions on the pending objects; default
                                         <maps>/checks/<candidate>.json, what the server's check page saved),
           "base_record": "data/lab_03"  (optional: the export with the base version's check files, when its
                                          package has no removed_objects.json),
           "start_from": ".../pipeline/lab_03-v2"  (optional: the work folder of the version this one follows, copied
                                          on the first run; the steps still valid there are not run again),
           "suggest": "Qwen/Qwen3.5-9B"  (optional: a VLM's suggestion on each new object for the leader, step
                                          'suggest' after 'objects', maps/suggest.py)}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HOST_DATA, BOX_DATA = "/home/etri/hydra_data", "/root/data"
HOST_WS, BOX_WS = "/home/etri/hydra_ws", "/root/hydra_ws"
RT = f"{BOX_WS}/src/hydra-realtime/realtime"
CONTAINER = "hydra-dev"
TOOLS = "/tmp/vlmlive"
OVENV = f"PYTHONPATH=$PYTHONPATH:{BOX_DATA}/ov_bench/.venv/lib/python3.12/site-packages"  # as rt.launch.yaml ov_objects
# TOOLS: this repository's live/ and scripts copied into the container
REPO = Path(__file__).resolve().parents[2]
PY = sys.executable

# localization regression: what a walk must reach on the candidate (bench_live.py summary)
# (lab_03 replayed in its own map: 616/617 localized, first fix 1 s, 2 jumps over 1 m in 5 min, p90 off the floor
# 0.43 m, guidance arrived 40/40)
LOC_SHARE, LOC_FIRST_S, LOC_OFF_FLOOR_M, LOC_JUMPS_PER_MIN, LOC_ARRIVED = 0.9, 15.0, 1.0, 1.0, 0.9


MOUNTS = ((HOST_DATA, BOX_DATA), (HOST_WS, BOX_WS))


def box(p, mounts=MOUNTS):
    """A host path as the container sees it."""
    p = str(p)
    for h, b in mounts:
        if p == h or p.startswith(h + "/"):
            return b + p[len(h):]
    raise ValueError(f"not under a folder the container mounts: {p}")


def fingerprint(paths, extra=None):
    """Of files and folders (path, size, mtime; folders: their files, not deeper than 2) and the configuration."""
    h = hashlib.sha256(json.dumps(extra, sort_keys=True, default=str).encode())
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(q for q in p.glob("*") if q.is_file()) + \
            sorted(q for q in p.glob("*/*") if q.is_file()) if p.is_dir() else []
        h.update(str(p).encode())
        for f in files:
            st = f.stat()
            if st.st_size < 4 << 20:  # small files (decisions, reports): their content, a rewrite in the same second counts
                h.update(f"{f}:".encode() + hashlib.sha256(f.read_bytes()).digest())
            else:
                h.update(f"{f}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


class Stopped(Exception):
    pass


class Step:
    def __init__(self, name, where, run, inputs=(), outputs=(), conf=None, why="", alone=False):
        self.name, self.where, self.run, self.why, self.alone = name, where, run, why, alone
        self.inputs, self.outputs, self.conf = list(inputs), list(outputs), conf

    def command(self):
        return self.run if isinstance(self.run, str) else f"(in-process) {self.run.__name__}"


class Pipeline:
    def __init__(self, cfg, runner=None):
        self.cfg = cfg
        self.work = Path(cfg["work"]).resolve()
        self.maps = Path(cfg["maps"]).resolve()
        self.ref = Path(cfg["reference"]["session"]).resolve()
        self.ref_map = cfg["reference"].get("map", "rebuilt/levelled")
        self.runner = runner or self._shell  # (step, command) -> return code; tests give their own
        self.state_file = self.work / "pipeline.json"
        mounts = tuple(tuple(m) for m in cfg.get("mounts", MOUNTS))
        self.box = lambda p: box(p, mounts)

    # ------------------------------------------------------------ state
    def state(self):
        try:
            return json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return {"steps": {}}

    def _save(self, st):
        self.work.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1))
        os.replace(tmp, self.state_file)

    def _read(self, name, default=None):
        try:
            return json.loads((self.work / name).read_text())
        except (OSError, ValueError):
            return default

    # ------------------------------------------------------------ the steps (made from what earlier steps decided)
    def accepted(self):
        return self._read("accepted.json", {}).get("accepted", [])

    def usable(self):
        return self._read("judge.json", {}).get("usable", [])

    def link_session(self, s):
        """<work>/sessions/<name>: the session's folders linked (relative links: they resolve on the host and in the
        container), so the alignment writes its output here, not into the recording."""
        s = Path(s)
        d = self.work / "sessions" / s.name
        d.mkdir(parents=True, exist_ok=True)
        for sub in ("bag", "observations", "rebuilt", "levelled", "labels", "hydra"):
            if (s / sub).exists() and not (d / sub).exists():
                os.symlink(os.path.relpath(s / sub, d), d / sub)
        return d

    def steps(self):
        from vlmbaseline.maps.augment import AREAS_METHOD
        c, w = self.cfg, self.work
        ref_name = self.ref.name
        out = [Step("judge", "host", self.judge, [*c["sessions"]], [w / "judge.json"],
                    why="sessions usable for alignment and rebuilding")]
        for s in self.usable():
            d = w / "sessions" / Path(s).name
            pick = (c.get("choose") or {}).get(Path(s).name)  # a person picked a candidate of a held alignment
            out.append(Step(f"align:{Path(s).name}", "container",
                            f"rm -rf {self.box(d)}/aligned_to_{ref_name} && python3 {RT}/align_sessions.py {self.box(self.ref)} "
                            f"{self.box(d)} --ref-map {self.ref_map} --map rebuilt/levelled"
                            + (f" --candidate {int(pick)}" if pick is not None else ""),
                            [Path(s) / "rebuilt/levelled/hydra/backend/mesh.ply"],
                            [d / f"aligned_to_{ref_name}/alignment_report.json"]))
            out += self.evidence_steps(Path(s).name, d, pick)
        out.append(Step("choose", "host", self.choose, [w / "judge.json"], [w / "accepted.json"]))
        acc = self.accepted()
        merged = w / "merged"
        srcs = [self.box(self.ref)] + [f"{self.box(w / 'sessions' / n)}:{self.box(w / 'sessions' / n / f'aligned_to_{ref_name}/observations')}"
                                  for n in acc]
        out.append(Step("merge", "container", f"rm -rf {self.box(merged)} && bash {RT}/merge_sessions.sh {self.box(merged)} "
                        + " ".join(srcs), [w / "accepted.json"], [merged / "hydra/backend/dsg_with_mesh.json"]))
        ex = w / "export"
        out.append(Step("export", "container", f"rm -rf {self.box(ex)} && python3 {RT}/export_keyframes.py {self.box(merged)} "
                        f"{self.box(merged / 'merged_poses/frames.jsonl')} {self.box(ex)}",
                        [merged / "hydra/backend"], [ex / "hydra/backend/dsg.json", ex / "keyframes/keyframes.jsonl"]))
        bags = [self.box(self.ref / "bag")] + [self.box(w / "sessions" / n / "bag") for n in acc]
        loc = w / "locmap"
        if c.get("align"):  # a localization map built before (with its alignment): taken as it is
            out.append(Step("locmap", "host", self.given_locmap, [c["align"], c["db"]], [loc / "map.db"]))
        else:
            out.append(Step("locmap", "container", f"rm -rf {self.box(loc)} && bash {TOOLS}/build_map.sh {self.box(loc)} "
                            + " ".join(bags), [w / "accepted.json"], [loc / "map.db", loc / "map_poses.txt"]))
        out.append(Step("align_db", "host", self.align_db, [loc / "map.db", ex / "hydra/backend/dsg.json"],
                        [w / "align.json"]))
        carry = c.get("ov") and c.get("base")  # the base version's checked objects carried (maps/objects.py)
        if c.get("ov"):
            kf = []
            news = [(n, w / "sessions" / n) for n in acc]
            for n, s in (news if carry else [(ref_name, self.ref)] + news):
                obs = s / "rebuilt/levelled/observations" if n == ref_name else s / f"aligned_to_{ref_name}/observations"
                had = (Path(s) / "ov/kf") if n == ref_name else (w / "sessions" / n / "bag").resolve().parent / "ov/kf"
                if had.is_dir() and any(had.glob("kf_*.npz")):  # extracted before (keyframe masks do not depend on poses)
                    kf.append(self.box(had.resolve()))
                    continue
                k = w / "ov" / n
                kf.append(self.box(k))
                out.append(Step(f"ov_extract:{n}", "container", f"rm -rf {self.box(k)} && {OVENV} python3 {RT}/ov_session.py "
                                f"extract {self.box(obs)} {self.box(s / 'labels/efficientvit')} {self.box(k)}", [obs],
                                [k / "timing.jsonl"]))
            fo = w / "ov_new" if carry else merged / "hydra/backend"
            out.append(Step("ov_fuse", "container", f"{OVENV} python3 {RT}/ov_session.py fuse "
                            f"{self.box(merged / 'merged_poses/frames.jsonl')} {','.join(kf)} "
                            f"{self.box(merged / 'hydra/backend')}" + (f" {self.box(fo)}" if carry else ""),
                            [merged / "hydra/backend/dsg_with_mesh.json"], [fo / "ov_summary.json"]))
            if carry:
                out.append(Step("objects", "host", self.objects, [ex / "hydra/backend/dsg.json", fo / "dsg.json"]
                                + ([self.checks()] if self.checks() else [])
                                + ([c["base_record"]] if c.get("base_record") else []),
                                [w / "objects/objects_check.json"], conf={"gone": _gone_v()}))
                if c.get("suggest"):  # a VLM's suggestion on each new object, for the leader (maps/suggest.py)
                    from vlmbaseline.maps.suggest import PROMPT_V
                    out.append(Step("suggest", "host", self.suggest, [w / "objects/objects_check.json"],
                                    [w / "objects/check_views/suggest.json"],
                                    conf={"model": c["suggest"], "prompt": PROMPT_V}))
                ex = w / "objects"
            else:  # the merged graph changed: exported again
                out.append(Step("export_ov", "container", f"rm -rf {self.box(ex)} && python3 {RT}/export_keyframes.py "
                                f"{self.box(merged)} {self.box(merged / 'merged_poses/frames.jsonl')} {self.box(ex)}",
                                [merged / "hydra/backend/ov_summary.json"], [ex / "hydra/backend/dsg.json"]))
        base = self.maps / c["base"] if c.get("base") else None
        out.append(Step("identity", "host", self.identity, [ex / "hydra/backend/dsg.json"] + ([base] if base else []),
                        [w / "identity.json"], conf={"candidate": c["candidate"], "base": c.get("base")}))
        out.append(Step("augment", "host", self.augment, [w / "identity.json"], [w / "augmented/objects_vlm.json",
                        w / "augmented/areas_vlm.json"], conf={"describe": c.get("describe"),
                                                                   "areas": AREAS_METHOD}))
        out.append(Step("reviews", "host", self.reviews, [w / "identity.json"] + ([c["reviews"]] if c.get("reviews") else []),
                        [w / "reviews.json"]))
        pkg = self.maps / c["candidate"]
        out.append(Step("package", "host", self.package, [w / "align.json", w / "identity.json", w / "reviews.json",
                        w / "augmented", loc / "map.db", ex], [pkg / "manifest.json"]))
        for i, walk in enumerate(c.get("walks", [])):
            r = w / f"regress/{i}"
            out.append(Step(f"regress:{i}", "container",
                            f"rm -rf {self.box(r)} && bash {TOOLS}/localize_bag.sh {self.box(loc / 'map.db')} {self.box(walk)} "
                            f"{self.box(w / 'align.json')} {self.box(r)} {c.get('rate', 1.0)}",
                            [loc / "map.db", w / "align.json", walk], [r / "poses.jsonl"], alone=True))
            # (the localization map the package carries byte for byte, and the alignment its align.json is made from;
            # not the package's copies: a new version name or new decisions leave these, and the walk is not replayed)
        out.append(Step("gate", "host", self.gate, [pkg / "manifest.json"] + [w / f"regress/{i}/poses.jsonl"
                        for i in range(len(c.get("walks", [])))], [pkg / "gate.json"]))
        return out

    def evidence_steps(self, n, d, pick):
        """A held alignment (no person's pick): its bag localized in the base version's map, and the candidate that
        agrees with it written as the alignment (maps/evidence.py)."""
        c, ref_name = self.cfg, self.ref.name
        rep = self._read(f"sessions/{n}/aligned_to_{ref_name}/alignment_report.json")
        if pick is not None or not c.get("base") or not rep or (rep.get("decision") != "hold" and not
                                                               (self.work / f"sessions/{n}/evidence.json").exists()):
            return []
        base, e = self.maps / c["base"], self.work / f"evidence/{n}"
        out = [Step(f"evidence:{n}", "container",
                    f"rm -rf {self.box(e)} && bash {TOOLS}/localize_bag.sh {self.box(base / 'rtabmap.db')} "
                    f"{self.box(d / 'bag')} {self.box(base / 'align.json')} {self.box(e)} {c.get('rate', 1.0)}",
                    [base / "manifest.json"], [e / "poses.jsonl"]),
               Step(f"evidence_judge:{n}", "host", lambda: self.evidence_judge(n), [e / "poses.jsonl"],
                    [d / "evidence.json"])]
        ev = self._read(f"sessions/{n}/evidence.json") or {}
        if ev.get("picked") is not None:
            out.append(Step(f"realign:{n}", "container",
                            f"rm -rf {self.box(d)}/aligned_to_{ref_name} && "  # (the tool refuses an existing output)
                            f"python3 {RT}/align_sessions.py {self.box(self.ref)} {self.box(d)} --ref-map {self.ref_map} "
                            f"--map rebuilt/levelled --candidate {int(ev['picked'])}", [d / "evidence.json"],
                            [d / f"aligned_to_{ref_name}/observations/frames.jsonl"]))
        return out

    def evidence_judge(self, n):
        from vlmbaseline.maps.evidence import judge
        d = self.work / "sessions" / n
        rep = json.loads((d / f"aligned_to_{self.ref.name}/alignment_report.json").read_text())
        r = judge(rep, d / "rebuilt/levelled/observations/frames.jsonl", self.work / f"evidence/{n}/poses.jsonl")
        r["alignment_reason"] = rep.get("reason")
        (d / "evidence.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))

    # ------------------------------------------------------------ in-process steps
    def judge(self):
        from vlmbaseline.sessions.bundle import validate_bundle
        res, usable = {}, []
        for s in self.cfg["sessions"]:
            v = validate_bundle(s)
            t = v["tasks"]
            ok = t["can_align_mesh"]["ok"] and t["can_rebuild_hydra"]["ok"]
            res[Path(s).name] = {"usable": ok, "why": t["can_align_mesh"]["why"] + t["can_rebuild_hydra"]["why"],
                                 "split": v.get("split")}
            if ok:
                usable.append(str(s))
                self.link_session(s)
        (self.work / "judge.json").write_text(json.dumps({"usable": usable, "sessions": res}, ensure_ascii=False,
                                                         indent=1))

    def choose(self):
        acc, held = [], {}
        for s in self.usable():
            n = Path(s).name
            r = self._read(f"sessions/{n}/aligned_to_{self.ref.name}/alignment_report.json", {})
            ev = self._read(f"sessions/{n}/evidence.json") or {}
            if r.get("decision") == "accept" or (r.get("forced") and r.get("chosen") is not None):
                acc.append(n)
            else:
                held[n] = (r.get("reason") or "no report") + (f"; 위치 찾기 근거: {ev['reason']}" if ev else "")
        (self.work / "accepted.json").write_text(json.dumps({"accepted": acc, "held": held}, ensure_ascii=False,
                                                            indent=1))
        if not acc and not self.cfg.get("allow_reference_only"):
            raise RuntimeError(f"정합된 세션이 없습니다: {held}")

    def export(self):
        """The export the candidate is made from: with carried objects (cfg ov and base) the objects step's."""
        return self.work / ("objects" if self.cfg.get("ov") and self.cfg.get("base") else "export")

    def objects(self):
        from vlmbaseline.maps import objects as OB
        base = self.maps / self.cfg["base"]
        rec = base / "removed_objects.json"
        if not rec.exists():  # a base package made without it: what its check removed, from its source export
            if not self.cfg.get("base_record"):
                raise RuntimeError(f"{base.name}에 removed_objects.json이 없습니다: cfg base_record에 확인 기록이 있는 "
                                   "export를 적으세요")
            rec = self.work / "base_removed.json"
            rec.write_text(json.dumps(OB.removed_record(self.cfg["base_record"]), ensure_ascii=False))
        cam = json.loads((self.work / "export/camera_calib.json").read_text())["sensors"]["camera"]
        frames = self.work / "merged/merged_poses/frames.jsonl"
        new = set(self.accepted())
        r = OB.build(self.work / "export", base / "export", self.work / "ov_new/dsg.json", self.work / "objects",
                     self.work / "ov_new/ov_objects.json", self.checks(), rec, frames, cam, new, {self.ref.name})
        # a picture of each object left to a person (the server's check page; package check_views/): a new one where
        # it was seen best; a base one maybe gone, where the new sessions looked (<sym>_gone.jpg) and where the base
        # session saw it (<sym>_gone.before.jpg)
        from vlmbaseline.maps.report import views
        pend = [o for o in r["objects"] if o["result"] == "pending"]
        gone = [o for o in r["objects"] if o["result"] == "gone"]
        vd = self.work / "objects/check_views"
        vd.mkdir(parents=True, exist_ok=True)
        if frames.exists():
            for objs, sessions, name in ((pend, None, "{}.jpg"), (gone, new, "{}_gone.jpg"),
                                         (gone, {self.ref.name}, "{}_gone.before.jpg")):
                for o, im in zip(objs, views(frames, cam, objs, raw=True, sessions=sessions) if objs else []):
                    if im:
                        (vd / name.format(o["symbol"])).write_bytes(im)
        (self.work / "objects_summary.json").write_text(json.dumps(r["counts"], ensure_ascii=False))

    def suggest(self):
        """The VLM's suggestions (a process of its own: the model on the GPU). Not having them stops nothing: the
        leader decides anyway; the failure is written where the suggestions would be."""
        v = self.work / "objects/check_views"
        try:
            self._py(["-m", "vlmbaseline.maps.suggest", str(self.work / "objects/objects_check.json"), str(v),
                      "--base", str(self.maps / self.cfg["base"] / "export"), "--model", str(self.cfg["suggest"])])
        except Exception as e:  # noqa: BLE001
            (v / "suggest.json").write_text(json.dumps({"model": self.cfg["suggest"], "error": str(e)[-300:],
                                                        "objects": {}}, ensure_ascii=False))
            self.log(f"   (물체 제안을 만들지 못했습니다: 결정은 제안 없이 합니다) {str(e)[-120:]}")

    def checks(self):
        """A person's decisions on pending objects: cfg object_checks, else what the server's check page saved for
        this candidate (<maps>/checks/<candidate>.json)."""
        if self.cfg.get("object_checks"):
            return self.cfg["object_checks"]
        f = self.maps / "checks" / f"{self.cfg['candidate']}.json"
        return f if f.exists() else None

    def given_locmap(self):
        loc = self.work / "locmap"
        loc.mkdir(parents=True, exist_ok=True)
        if not (loc / "map.db").exists():
            os.symlink(os.path.abspath(self.cfg["db"]), loc / "map.db")

    def align_db(self):
        if self.cfg.get("align"):
            import shutil
            shutil.copyfile(self.cfg["align"], self.work / "align.json")
            return
        self._py(["-m", "vlmbaseline.live.align", str(self.work / "locmap/map_poses.txt"), str(self.work / "export"),
                  "-o", str(self.work / "align.json")])

    def identity(self):
        from vlmbaseline.maps import identity as I
        from vlmbaseline.scene import load_export
        s = load_export(self.export())
        base = self.maps / self.cfg["base"] if self.cfg.get("base") else None
        if base is None or not (base / "identity.json").exists():
            r = I.first(s, self.cfg["candidate"])
        else:
            r = I.resolve(load_export(base / "export"), json.loads((base / "identity.json").read_text()), s,
                          self.cfg["candidate"])
        (self.work / "identity.json").write_text(json.dumps(r, ensure_ascii=False))

    def augment(self):
        from vlmbaseline.maps import augment as A
        from vlmbaseline.maps.package import open_index
        from vlmbaseline.scene import load_export
        from vlmbaseline.spatial.tools import SpatialIndex
        out = self.work / "augmented"
        out.mkdir(parents=True, exist_ok=True)
        s = load_export(self.export())
        ident = json.loads((self.work / "identity.json").read_text())
        base = self.maps / self.cfg["base"] if self.cfg.get("base") else None
        if base is not None:
            aug = json.loads((base / "augmented/objects_vlm.json").read_text())
            p = A.plan(load_export(base / "export"), json.loads((base / "identity.json").read_text()), aug, s, ident,
                       self.cfg["base"])
            base_areas = json.loads((base / "augmented/areas_vlm.json").read_text())
            areas, area_jobs = A.plan_areas(open_index(base), {int(k): v for k, v in base_areas.items()},
                                            SpatialIndex(s))
        else:
            aug, p, area_jobs = {}, {"kept": {}, "jobs": []}, []
            from vlmbaseline.augment.describe_areas import area_table
            from vlmbaseline.spatial.areas import split_areas
            idx = SpatialIndex(s)
            areas = {a: dict(t, ok=False) for a, t in area_table(idx, split_areas(idx)).items()}
            for t in areas.values():
                t.pop("kfs", None)
                area_jobs.append(None)
        (out / "jobs.json").write_text(json.dumps(p["jobs"], ensure_ascii=False, indent=1))
        (out / "kept.json").write_text(json.dumps(p["kept"], ensure_ascii=False))
        res = {}
        if self.cfg.get("describe") and p["jobs"]:
            self._py(["-m", "vlmbaseline.augment.describe_objects", str(self.export()), "--jobs",
                      str(out / "jobs.json"), "--out", str(out)])
            res = json.loads((out / "objects_vlm.jobs.json").read_text())
        objs, names = A.merge(p["kept"], res, p["jobs"], aug)
        (out / "objects_vlm.json").write_text(json.dumps(objs, ensure_ascii=False))
        (out / "name_review.json").write_text(json.dumps(names, ensure_ascii=False, indent=1))
        (out / "areas_vlm.json").write_text(json.dumps(areas, ensure_ascii=False, default=str))
        (out / "summary.json").write_text(json.dumps({"objects_kept": len(p["kept"]), "objects_to_describe": len(
            p["jobs"]), "described": len(res), "areas": len(areas), "areas_to_describe": len(area_jobs)}))

    def reviews(self):
        from vlmbaseline.maps import identity as I
        from vlmbaseline.maps import reviews as R
        from vlmbaseline.scene import load_export
        ds = json.loads(Path(self.cfg["reviews"]).read_text()).get("reviews", []) if self.cfg.get("reviews") else []
        ids = I.Identities().add(json.loads((self.work / "identity.json").read_text()))
        for v in {d["map_version"] for d in ds}:
            f = self.maps / v / "identity.json"
            if f.exists():
                ids.add(json.loads(f.read_text()))
        r = R.carry(ids, ds, self.cfg["candidate"], load_export(self.export()))
        (self.work / "reviews.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))

    def package(self):
        from vlmbaseline.maps.package import build
        import shutil
        pkg = self.maps / self.cfg["candidate"]
        if (self.maps / "published" / self.cfg["candidate"]).exists():  # (the server marks it, demo/server.py)
            raise RuntimeError(f"{self.cfg['candidate']}는 이미 발행한 판입니다: 같은 이름으로 다시 만들지 않습니다. "
                               "cfg candidate를 새 판 이름으로 바꾸세요")
        if pkg.exists():  # made by an earlier run of this step with other inputs: made again
            shutil.rmtree(pkg)
        build(self.maps, self.cfg["candidate"], self.work / "locmap/map.db", self.work / "align.json",
              self.export(), self.work / "augmented", base=self.cfg.get("base"), link=True,
              identity=self.work / "identity.json", reviews=self.work / "reviews.json",
              objects_check=oc if (oc := self.export() / "objects_check.json").exists() else None,
              removed_objects=rm if (rm := self.export() / "removed_objects.json").exists() else None,
              check_views=cv if (cv := self.export() / "check_views").is_dir() else None)

    def gate(self):
        from vlmbaseline.maps import gate as G
        pkg = self.maps / self.cfg["candidate"]
        walks = []
        for i in range(len(self.cfg.get("walks", []))):
            out = self.work / f"regress_bench_{i}.json"  # regress/<i> is the container's (root's)
            self._py(["-m", "vlmbaseline.live.bench_live", str(self.work / f"regress/{i}/poses.jsonl"),
                      "--package", str(pkg), "-o", str(out)])
            s = json.loads(out.read_text())["summary"]
            n, k = (int(v) for v in s["localized"].split("/"))
            minutes = k / 2 / 60  # 2 Hz updates
            fa, ft = (int(v) for v in s.get("follow_arrived", "0/0").split("/"))
            ok = (k and n / k >= LOC_SHARE and (s.get("first_s") or 1e9) <= LOC_FIRST_S
                  and s["jumps_over_1m"] <= LOC_JUMPS_PER_MIN * max(1.0, minutes)
                  and s["on_map_m_median_90_max"][1] <= LOC_OFF_FLOOR_M and (not ft or fa / ft >= LOC_ARRIVED))
            walks.append({"walk": self.cfg["walks"][i], "ok": bool(ok), **s})
        extra = {"localization": {"ok": all(x["ok"] for x in walks), "walks": walks}} if walks else {}
        if self.cfg.get("base"):  # the same questions answered on both versions (maps/querybench.py)
            from vlmbaseline.maps.querybench import run as qbench
            q = qbench(pkg, self.maps / self.cfg["base"])
            (self.work / "query_bench.json").write_text(json.dumps(q, ensure_ascii=False, indent=1))
            extra["query_bench"] = {"ok": q["ok"], "summary": q["summary"], "failed": q["failed"]}
        al = [json.loads((self.work / f"sessions/{n}/aligned_to_{self.ref.name}/alignment_report.json").read_text())
              for n in self.accepted()]
        al = [dict(r, session=n, evidence=self._read(f"sessions/{n}/evidence.json")) for r, n in zip(al, self.accepted())]
        r = G.check(pkg, self.maps / self.cfg["base"] if self.cfg.get("base") else None, al, extra)
        (pkg / "gate.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))

    def _py(self, args):
        r = subprocess.run([PY, *args], cwd=REPO, capture_output=True, text=True)
        log = self.work / "logs"
        log.mkdir(parents=True, exist_ok=True)
        (log / f"py_{int(time.time() * 1000)}.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise RuntimeError(f"{' '.join(args[:3])}: {r.stderr.strip()[-500:]}")

    # ------------------------------------------------------------ running
    def _box_pid(self):
        """Inside the container: the pid of the running step's process group (to stop it: `docker exec` does not
        pass a signal on)."""
        return f"/tmp/vlmflow_{hashlib.sha256(str(self.work).encode()).hexdigest()[:12]}.pid"

    def _shell(self, step, cmd):
        log = self.work / "logs" / f"{step.name.replace(':', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        argv = (["docker", "exec", CONTAINER, "setsid", "--wait", "bash", "-lc", f"echo $$ > {self._box_pid()}; {cmd}"]
                if step.where == "container" else ["bash", "-c", cmd])
        with open(log, "a") as f:
            f.write(f"\n== {time.strftime('%F %T')} {cmd}\n")
            f.flush()
            self._child = (step, subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, start_new_session=True))
            try:
                return self._child[1].wait()
            finally:
                self._child = None

    def _on_stop(self, signum, frame):
        """SIGTERM (the leader's stop on the check page, or kill): the running command and what it started, in the
        container too, are ended; the step is recorded 'stopped' and the run ends (the container stopped if this
        run started it). An in-process step is interrupted where it is."""
        import signal
        self.stopping = True
        ch = getattr(self, "_child", None)
        if ch is None:
            raise Stopped()
        step, proc = ch
        if step.where == "container":
            subprocess.run(["docker", "exec", CONTAINER, "bash", "-c",
                            f"kill -TERM -- -$(cat {self._box_pid()}) 2>/dev/null; sleep 2; "
                            f"kill -KILL -- -$(cat {self._box_pid()}) 2>/dev/null; true"], capture_output=True)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def tools(self):
        """this repository's live/ and scripts copied into the container (localize_bag.sh, build_map.sh, bridge)."""
        if self.runner != self._shell:  # (a bound method is a new object each time: compared by ==)
            return
        up = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER], capture_output=True, text=True)
        if up.stdout.strip() != "true":  # stopped: started for this run, stopped again after it
            subprocess.run(["docker", "start", CONTAINER], check=True, capture_output=True)
            self.started_box = True
            self.log(f"   ({CONTAINER} 컨테이너를 켰습니다: 흐름이 끝나면 끕니다)")
        subprocess.run(["docker", "exec", CONTAINER, "mkdir", "-p", TOOLS], check=True)
        for p in sorted((REPO / "vlmbaseline/live").glob("*.py")) + [REPO / "scripts/build_map.sh",
                                                                       REPO / "scripts/localize_bag.sh"]:
            subprocess.run(["docker", "cp", str(p), f"{CONTAINER}:{TOOLS}/"], check=True, capture_output=True)

    def busy(self):
        """Is a run of this work folder going on (here or in another process)?"""
        import fcntl
        try:
            with open(self.work / "pipeline.lock", "a") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
        except BlockingIOError:
            return True
        except OSError:
            return False

    def run(self, until=None, log=print):
        """Run the steps not done (or done with other inputs). The state after it. One run of a work folder at a
        time (a lock file: the command line and the server's page may both start one); the container, if it had to
        be started, is stopped again after it."""
        import fcntl
        self.work.mkdir(parents=True, exist_ok=True)
        self.log, self.started_box = log, False
        with open(self.work / "pipeline.lock", "a") as lk:
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("이 후보의 흐름이 이미 돌고 있습니다") from None
            import signal
            self.stopping, self._child = False, None
            main_thread = __import__("threading").current_thread() is __import__("threading").main_thread()
            old = signal.signal(signal.SIGTERM, self._on_stop) if main_thread else None
            try:
                if self.cfg.get("start_from") and not self.state_file.exists():
                    self.start_from(self.cfg["start_from"], log)
                return self._run(until, log)
            except Stopped:  # between steps
                log("   멈췄습니다")
                return self.state()
            finally:
                if main_thread:
                    signal.signal(signal.SIGTERM, old)
                if self.started_box:
                    subprocess.run(["docker", "stop", CONTAINER], capture_output=True)
                    log(f"   ({CONTAINER} 컨테이너를 껐습니다)")

    # ------------------------------------------------------------ a new version's work folder from the previous one
    def valid(self):
        """The steps whose recorded result still holds (done, same fingerprint, outputs there), as `run` would skip
        them now."""
        st, ok, rerun = self.state(), [], False
        for step in self.steps():
            rec = st["steps"].get(step.name, {})
            if ((not rerun or step.alone) and rec.get("state") == "done"
                    and rec.get("fp") == fingerprint(step.inputs, [step.command(), step.conf])
                    and all(Path(o).exists() for o in step.outputs)):
                ok.append(step.name)
            else:
                rerun = True
        return ok

    def start_from(self, src, log=print):
        """cfg "start_from": the work folder of the version this one follows, copied into this (new) work folder:
        paths in its records and links moved here, and the steps valid there recorded done here, so only what this
        version's configuration changes runs (not the whole flow again). Each version keeps its own folder."""
        import re
        import shutil
        src = Path(src).resolve()
        try:
            ost = json.loads((src / "pipeline.json").read_text())
        except (OSError, ValueError):
            raise RuntimeError(f"앞 작업 폴더에 흐름 기록이 없습니다: {src}") from None
        ocfg = dict(ost.get("cfg") or {}, work=str(src))
        old = Pipeline(ocfg, runner=self.runner)
        if old.busy():
            raise RuntimeError(f"앞 작업 폴더의 흐름이 돌고 있습니다: {src}")
        keep = old.valid()
        skip = {"pipeline.json", "pipeline.tmp", "pipeline.lock", "flow_run.json", "logs"}
        for q in src.iterdir():
            if q.name in skip:
                continue
            if q.is_dir() and not q.is_symlink():
                shutil.copytree(q, self.work / q.name, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(q, self.work / q.name, follow_symlinks=False)
        pairs = [(str(src), str(self.work)), (self.box(src), self.box(self.work))]
        pat = re.compile("|".join(re.escape(a) + r"(?=[/\"'\s,:]|$)" for a, _ in pairs))
        to = dict(pairs)
        for f in self.work.rglob("*"):
            if f.is_symlink():
                t = os.readlink(f)  # where it pointed from the old folder: inside it, the copy; else the same place
                was = Path(t) if os.path.isabs(t) else Path(os.path.normpath(src / f.parent.relative_to(self.work) / t))
                at = self.work / was.relative_to(src) if (was == src or src in was.parents) else was
                f.unlink()
                os.symlink(at if os.path.isabs(t) else os.path.relpath(at, f.parent), f)
            elif f.is_file() and f.suffix in (".json", ".jsonl", ".yaml", ".yml", ".txt", ".csv") and \
                    "logs" not in f.relative_to(self.work).parts and f.stat().st_size < 256 << 20:
                txt = f.read_text(errors="surrogateescape")
                new = pat.sub(lambda m: to[m.group(0)], txt)
                if new != txt:
                    stt = f.stat()
                    f.write_text(new, errors="surrogateescape")
                    os.utime(f, ns=(stt.st_atime_ns, stt.st_mtime_ns))
        moved = Pipeline(dict(ocfg, work=str(self.work)), runner=self.runner)
        steps = {}
        for step in moved.steps():
            if step.name in keep:
                steps[step.name] = dict(ost["steps"][step.name], command=step.command(),
                                        fp=fingerprint(step.inputs, [step.command(), step.conf]))
        self._save({"steps": steps, "cfg": self.cfg, "started_from": str(src)})
        log(f"   (앞 작업 폴더 {src.name}에서 가져왔습니다: 단계 {len(steps)}개는 그대로 씁니다)")

    def _run(self, until, log):
        st = self.state()
        st["cfg"] = self.cfg
        rerun = False
        tools_ok = False
        i = 0
        while True:
            steps = self.steps()  # made again: a step's result decides the next ones
            if i >= len(steps):
                break
            step = steps[i]
            i += 1
            fp = fingerprint(step.inputs, [step.command(), step.conf])
            rec = st["steps"].get(step.name, {})
            if ((not rerun or step.alone) and rec.get("state") == "done" and rec.get("fp") == fp
                    and all(Path(o).exists() for o in step.outputs)):
                continue
            rerun = True  # everything after a step that runs runs too (but a step 'alone': only on its own inputs)
            if step.where == "container" and not tools_ok:
                self.tools()
                tools_ok = True
            log(f"-> {step.name} ({step.where})")
            t0 = time.time()
            rec = {"state": "running", "where": step.where, "command": step.command(), "t0": round(t0, 1), "fp": fp}
            st["steps"][step.name] = rec
            self._save(st)
            try:
                if callable(step.run):
                    step.run()
                    rc = 0
                else:
                    rc = self.runner(step, step.run)
                missing = [str(o) for o in step.outputs if not Path(o).exists()]
                err = f"exit {rc}" if rc else (f"no output: {missing}" if missing else None)
            except Stopped:
                err = "stopped"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            if getattr(self, "stopping", False):
                rec.update(state="stopped", sec=round(time.time() - t0, 1), error="멈춤")
                self._save(st)
                log("   멈췄습니다")
                break
            rec.update(state="failed" if err else "done", sec=round(time.time() - t0, 1), **({"error": err} if err
                                                                                            else {}))
            self._save(st)
            if err:
                log(f"   failed: {err}")
                break
            log(f"   done in {rec['sec']} s")
            if until and step.name == until:
                break
        return st


def _gone_v():
    from vlmbaseline.maps.objects import GONE_V
    return GONE_V


def progress(cfg, st):
    """The steps in the order they run (the plan, then any recorded and no longer planned), with when each
    started (t0: the page tells this run's from an earlier one's). The check page shows these (demo/server.py, and
    a worker's report, maps/worker.py)."""
    rec = st.get("steps", {})
    try:
        order = [x.name for x in Pipeline(cfg).steps()]
    except Exception:  # noqa: BLE001  (a plan that cannot be made now: as recorded)
        order = []
    names = [n for n in order if n in rec] + [n for n in order if n not in rec] + [n for n in rec if n not in order]
    return [{"name": n, **{x: rec.get(n, {}).get(x) for x in ("state", "where", "sec", "error", "t0")}}
            | ({} if n in rec else {"state": "todo"}) for n in dict.fromkeys(names)]


def _published_at(marker):
    """When a version was last published: the time the server wrote in its marker (demo/server.py), else the
    marker file's time (an older marker)."""
    try:
        return float(marker.read_text().strip())
    except (OSError, ValueError):
        return marker.stat().st_mtime


def _du(p):
    n = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                n += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return n


def _rm_tree(p, log=print):
    """Remove a work folder; parts the container wrote (root's) are removed in the container."""
    import shutil
    try:
        shutil.rmtree(p)
        return
    except PermissionError:
        pass
    up = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER], capture_output=True, text=True)
    started = up.stdout.strip() != "true"
    if started:
        subprocess.run(["docker", "start", CONTAINER], check=True, capture_output=True)
    try:
        subprocess.run(["docker", "exec", CONTAINER, "rm", "-rf", box(p)], check=True, capture_output=True)
    finally:
        if started:
            subprocess.run(["docker", "stop", CONTAINER], capture_output=True)


def clean(flows, maps, apply=False, log=print):
    """Which work folders can go (stage 12). A folder is kept while it may still be needed:
      - the folder of a candidate not yet published (unless a version was published after its last run: passed by);
      - the folder of the newest published version: the next version starts from it (start_from);
      - a folder a flow not run yet starts from, and any folder with a run going on.
    The rest can go: a published version's package keeps everything a device needs, and a folder no flow
    configuration uses any more (another one builds that version) is only history.
    [(folder, size, keep, why)]; with apply, the folders that can go are removed."""
    flows, maps = Path(flows), Path(maps)
    cfgs = []
    for f in sorted(flows.glob("*.json")):
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(c, dict) and "work" in c and "candidate" in c:
            cfgs.append(c)
    pub = {m.name: _published_at(m) for m in (maps / "published").glob("*")} if (maps / "published").is_dir() else {}
    newest = max(pub, key=pub.get) if pub else None
    used = {}  # folder -> candidates whose flow uses it
    for c in cfgs:
        used.setdefault(Path(c["work"]).resolve(), []).append(c["candidate"])
    starts = {Path(c["start_from"]).resolve() for c in cfgs
              if c.get("start_from") and not (Path(c["work"]) / "pipeline.json").exists()}
    folders = {Path(c["work"]).resolve() for c in cfgs if Path(c["work"]).exists()} | \
        {Path(c["start_from"]).resolve() for c in cfgs if c.get("start_from") and Path(c["start_from"]).exists()}
    folders |= {d.resolve() for d in flows.iterdir() if d.is_dir() and (d / "pipeline.json").exists()}
    out = []
    for d in sorted(folders):
        try:
            st = json.loads((d / "pipeline.json").read_text())
            last = (st.get("cfg") or {}).get("candidate")
            t = (d / "pipeline.json").stat().st_mtime
        except (OSError, ValueError):
            st, last, t = {}, None, 0
        if Pipeline({"work": str(d), "maps": str(maps), "reference": {"session": str(d)}}).busy():
            keep, why = True, "흐름이 돌고 있음"
        elif d in starts:
            keep, why = True, "아직 돌지 않은 흐름의 시작점(start_from)"
        elif last and any(c["candidate"] == last and Path(c["work"]).resolve() != d for c in cfgs) and \
                last not in used.get(d, []):
            keep, why = False, f"마지막으로 만든 판 {last}의 흐름은 이제 다른 폴더를 씀"
        elif d not in used:
            keep, why = False, f"이 폴더를 쓰는 흐름 설정이 없음(마지막으로 만든 판 {last}은 다른 폴더에서 만듦)"
        elif last in pub:
            keep, why = (True, f"지금 최신 발행 판({last})의 폴더: 다음 판이 여기서 시작") if last == newest else \
                (False, f"발행한 판 {last}: 꾸러미에 다 있고, 더 새 판({newest})이 발행됨")
        elif newest and pub[newest] > t:
            keep, why = False, f"발행되지 않은 후보 {last or used[d]}: 그 뒤에 {newest}이 발행됨"
        else:
            keep, why = True, f"발행되지 않은 후보 {last or used[d]}"
        out.append((d, _du(d), keep, why))
    for d, n, keep, why in out:
        log(f"{'둠' if keep else '지워도 됨':6s} {n / 1e9:6.2f} GB  {d}  ({why})")
    if apply:
        for d, n, keep, why in out:
            if not keep:
                _rm_tree(d, log)
                log(f"지웠습니다: {d}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "run", "status", "clean"))
    ap.add_argument("cfg")
    ap.add_argument("--until")
    ap.add_argument("--maps", help="clean: the maps folder (default: the cfgs')")
    ap.add_argument("--apply", action="store_true", help="clean: remove the folders that can go (else only listed)")
    a = ap.parse_args()
    if a.cmd == "clean":  # cfg: the folder of the flow configurations
        maps = a.maps or next((json.loads(f.read_text()).get("maps") for f in sorted(Path(a.cfg).glob("*.json"))
                               if "maps" in f.read_text()), None)
        clean(a.cfg, maps, a.apply)
        return
    p = Pipeline(json.loads(Path(a.cfg).read_text()))
    sys.stdout.reconfigure(line_buffering=True)
    if a.cmd == "plan":
        for s in p.steps():
            print(f"{s.name:16s} {s.where:9s} {s.command()}")
        print("(steps after 'judge' / 'choose' depend on their results)")
    elif a.cmd == "status":
        for n, r in p.state().get("steps", {}).items():
            print(f"{n:16s} {r['state']:8s} {r.get('sec', '')!s:>8} {r.get('error', '')}")
    else:
        try:
            st = p.run(a.until)
        except RuntimeError as e:
            print(e)
            raise SystemExit(2)
        bad = [n for n, r in st["steps"].items() if r["state"] in ("failed", "stopped")]
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
