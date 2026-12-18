"""A page to look at what the after-mission flow made (maps/pipeline.py): the steps and their times, the sessions
judged and aligned (every candidate), the base version and the candidate side by side (places, walkable links,
areas, objects coloured by what their persistent id did, places with no way to an exit), the localization
regression and the gate.

    python -m vlmbaseline.maps.report <work folder> -o report.html

The page carries its data (map geometry of the recordings): it is written outside the repository."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np

from vlmbaseline.maps import gate as G
from vlmbaseline.maps.package import open_index


HOST, BOX = "/home/etri/hydra_data", "/root/data"


def _r(v, n=2):
    return round(float(v), n)


def map_data(pkg, ident=None, ops=True):
    idx = open_index(pkg)
    areas = json.loads((pkg / "augmented/areas_vlm.json").read_text()) if (pkg / "augmented/areas_vlm.json").exists() else {}
    area_of = {p: int(a) for a, t in areas.items() for p in t.get("places", [])}
    comps = G.components(idx)
    comp_of = {p: i for i, c in enumerate(comps) for p in c}
    stuck = set(G.no_exit(idx))
    pid_of = (ident or {}).get("objects", {})
    op_of = {}
    for ch in (ident or {}).get("changes", []):
        for o in ch.get("outputs", []):
            op_of[o] = ch["op"]
    stuck -= idx.islands
    places = [[_r(p.center[0]), _r(p.center[1]), area_of.get(k, -1), comp_of.get(k, -1),
               2 if k in idx.islands else int(k in stuck)]
              for k, p in idx.place.items()]
    pos = {k: i for i, k in enumerate(idx.place)}
    edges = sorted({(min(pos[a], pos[b]), max(pos[a], pos[b])) for a in idx.adj for b, _ in idx.adj[a]
                    if a in pos and b in pos})
    objs = []
    for o in idx.s.objects:
        pid = pid_of.get(o.symbol)
        op = (op_of.get(pid, "keep") if ops else "keep") if pid else ""
        objs.append([_r(o.center[0]), _r(o.center[1]), o.label or "", pid or "", op])
    return {"version": pkg.name, "places": places, "edges": [list(e) for e in edges], "objects": objs,
            "areas": {a: [t.get("이름") or "", t.get("center"), bool(t.get("carried_from"))] for a, t in areas.items()},
            "components": [len(c) for c in comps], "stuck": len(stuck), "islands": len(idx.islands)}


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def frames(frames_jsonl, sessions=None):
    """The recorded frames [(R, t, observations folder, rgb path, depth path)] (world_T_sensor: the corrected pose if
    any); sessions: only frames of these sessions (the merged frames name theirs)."""
    fr = []
    for line in open(frames_jsonl):
        d = json.loads(line)
        if d.get("status") != "written" or (sessions is not None and d.get("session") not in sessions):
            continue
        c = d.get("corrected") or {}
        T = c["world_T_sensor"] if c.get("status") == "ok" else d["world_T_sensor"]
        src = (d.get("source_observations") or str(Path(frames_jsonl).parent)).replace(BOX, HOST, 1)
        fr.append((_R(T["q_wxyz"]), np.asarray(T["t"]), Path(src), d["rgb_path"], d["depth_path"]))
    return fr


def views(frames_jsonl, cam, objs, width=300, raw=False, sessions=None):
    """For each object (center, size), a JPEG (data URI; raw: its bytes) of the recorded frame that shows it best: box in front,
    1-3.5 m away, its centre well inside the image and not hidden (the depth there within 0.4 m); box drawn.
    sessions: from these sessions' frames only."""
    from PIL import Image, ImageDraw
    fr = frames(frames_jsonl, sessions)
    if not fr:
        return [None] * len(objs)
    Rs = np.stack([f[0] for f in fr]); ts = np.stack([f[1] for f in fr])
    W, H, fx, fy, cx, cy = (cam[k] for k in ("width", "height", "fx", "fy", "cx", "cy"))
    out = []
    # (near, far, edge, depth must agree): first the clear view, the depth there the object's; then, for what has
    # none (small things, lamps on the ceiling, big ones), nearer or farther and nearer the edge of the image, and
    # only nothing in front of it (a small thing may not be in the depth, the wall behind it is)
    tries = ((1.0, 3.5, 0.15, True), (0.5, 6.0, 0.05, False))
    for o in objs:
        c, sz = np.asarray(o["center"]), np.asarray(o["size"])
        p = np.einsum("nji,nj->ni", Rs, c - ts)  # in each camera: R^T (c - t)
        z = p[:, 2]
        u, v = fx * p[:, 0] / np.maximum(z, 1e-3) + cx, fy * p[:, 1] / np.maximum(z, 1e-3) + cy
        pick = None
        for near, far, edge, agree in tries:
            ok = (z > near) & (z < far + sz.max()) & (u > edge * W) & (u < (1 - edge) * W) & (v > edge * H) & \
                (v < (1 - edge) * H)
            order = np.argsort(np.abs(z - 2.0) + np.hypot(u - W / 2, v - H / 2) / W)
            for i in order[:400]:
                if not ok[i]:
                    continue
                try:
                    dep = np.asarray(Image.open(fr[i][2] / fr[i][4]))
                except OSError:
                    continue
                dz = dep[int(v[i]), int(u[i])] / 1000.0
                if dz == 0 or (abs(dz - z[i]) <= 0.4 + sz.max() / 2 if agree else dz >= z[i] - 0.2 - sz.max() / 2):
                    pick = i
                    break
            if pick is not None:
                break
        if pick is None:
            out.append(None)
            continue
        R, t, d, rgb, _ = fr[pick]
        corners = c + np.array([[sx, sy, sz_] for sx in (-.5, .5) for sy in (-.5, .5) for sz_ in (-.5, .5)]) * sz
        q = (corners - t) @ R
        qz = np.maximum(q[:, 2], 0.2)
        us, vs = fx * q[:, 0] / qz + cx, fy * q[:, 1] / qz + cy
        im = Image.open(d / rgb).convert("RGB")
        dr = ImageDraw.Draw(im)
        b = [max(0, us.min()), max(0, vs.min()), min(W - 1, us.max()), min(H - 1, vs.max())]
        dr.rectangle(b, outline=(255, 60, 90), width=3)
        bw, bh = b[2] - b[0], b[3] - b[1]
        m = max(bw, bh) * 0.6 + 60
        crop = im.crop((max(0, b[0] - m), max(0, b[1] - m), min(W, b[2] + m), min(H, b[3] + m)))
        crop.thumbnail((width, width))
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=78)
        out.append(buf.getvalue() if raw else "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
    return out


def gone(base_ident, ident, base_pkg):
    """Base version objects whose id did not reach the candidate: where they were."""
    if not base_ident:
        return []
    alive = set(ident.get("objects", {}).values())
    idx = open_index(base_pkg)
    out = []
    for o in idx.s.objects:
        pid = base_ident["objects"].get(o.symbol)
        if pid and pid not in alive:
            out.append([_r(o.center[0]), _r(o.center[1]), o.label or "", pid])
    return out


def collect(work):
    work = Path(work)
    st = json.loads((work / "pipeline.json").read_text())
    cfg = st["cfg"]
    rd = lambda p, d=None: json.loads(p.read_text()) if p.exists() else d
    maps = Path(cfg["maps"]).resolve()
    pkg = maps / cfg["candidate"]
    base = maps / cfg["base"] if cfg.get("base") else None
    ident = rd(pkg / "identity.json", {})
    base_ident = rd(base / "identity.json") if base else None
    ref = Path(cfg["reference"]["session"]).name
    aligns = {}
    for s in (rd(work / "judge.json", {}).get("usable") or []):
        n = Path(s).name
        r = rd(work / f"sessions/{n}/aligned_to_{ref}/alignment_report.json")
        if r:
            aligns[n] = {k: r.get(k) for k in ("decision", "reason", "chosen", "forced", "thresholds")}
            aligns[n]["candidates"] = [{k: c.get(k) for k in ("yaw_deg", "shift_m", "score", "overlap", "s2r_inlier",
                                                               "r2s_inlier", "median_dist_m")} for c in r["candidates"]]
            aligns[n]["evidence"] = rd(work / f"sessions/{n}/evidence.json")
    walks = [rd(work / f"regress_bench_{i}.json", {}).get("summary") for i in range(len(cfg.get("walks", [])))]
    oc = rd(work / "objects/objects_check.json")
    check = None
    if oc:
        pend = [r for r in oc["objects"] if r["result"] == "pending"]
        cam = json.loads((work / "export/camera_calib.json").read_text())["sensors"]["camera"]
        ims = views(work / "merged/merged_poses/frames.jsonl", cam, pend)
        check = {"counts": oc["counts"], "decisions": cfg.get("object_checks"),
                 "pending": [{k: r.get(k) for k in ("symbol", "label", "source", "xy", "size", "n_obs", "top3", "hint",
                                                    "decision")} | {"img": im} for r, im in zip(pend, ims)],
                 "removed": [[*r["xy"], r["label"], r["why"]] for r in oc["objects"] if r["result"] == "removed"]}
    return {
        "candidate": cfg["candidate"], "base": cfg.get("base"), "reference": ref,
        "steps": [{"name": k, **{x: v.get(x) for x in ("state", "where", "sec", "error")}}
                  for k, v in st["steps"].items()],
        "judge": rd(work / "judge.json", {}).get("sessions", {}), "accepted": rd(work / "accepted.json", {}),
        "alignment": aligns, "augment": rd(work / "augmented/summary.json", {}),
        "identity": ident.get("counts", {}), "gate": rd(pkg / "gate.json"), "walks": walks,
        "maps": [map_data(base, base_ident, ops=False)] if base else [],
        "candidate_map": map_data(pkg, ident) if (pkg / "manifest.json").exists() else None,
        "gone": gone(base_ident, ident, base) if base and ident else [],
        "check": check,
    }


def page(data):
    tpl = (Path(__file__).with_name("report.html")).read_text()
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return (tpl.replace("{{TITLE}}", html.escape(f"{data['candidate']} 후보 판"))
            .replace("{{DATA}}", blob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(page(collect(a.work)))
    print(a.out)


if __name__ == "__main__":
    main()
