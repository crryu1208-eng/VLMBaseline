"""Independent evidence for a held alignment (design 5 (1): several candidates and an independent check).

The mesh alignment (align_sessions.py) holds a session when the fit is poor or two placements fit about equally.
Its limits cannot be loosened on their own: unrelated placements score about as well as a short session that
saw only part of the place (stage 5: 2 of 6 unrelated synthetic placements passed them; stage 7: lab_02, a real
part of lab_03, was held with ref->session 0.61). The evidence here is of another kind: the session's own bag
localized in the base version's localization map (RTAB-Map: camera features, not mesh geometry;
scripts/localize_bag.sh). Each candidate's transform puts the session's own trajectory into the reference frame;
the candidate the localized poses agree with is the one.

  agree      a candidate whose placed trajectory is within MATCH_M (median) of the localized poses, with at least
             SHARE_IN of them within IN_M, from at least MIN_LOCALIZED of the session's updates localized
  picked     the agreeing candidate (the best one or another); none or two agreeing: stays held

    python -m vlmbaseline.maps.evidence <alignment_report.json> <session frames.jsonl> <poses.jsonl> -o evidence.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

MATCH_M, IN_M, SHARE_IN, MIN_LOCALIZED = 0.5, 1.0, 0.6, 0.5
FRESH_S = 1.0  # a pose this long after the last match with the map (odometry in between) is not counted


def trajectory(frames_jsonl):
    """stamp_ns -> (x, y, z) of the camera in the session's own frame."""
    out = {}
    for line in open(frames_jsonl):
        d = json.loads(line)
        if d.get("status") != "written":
            continue
        c = d.get("corrected") or {}
        T = c["world_T_sensor"] if c.get("status") == "ok" else d["world_T_sensor"]
        out[int(d.get("obs_ns") or d["timestamp_ns"])] = np.asarray(T["t"], float)
    return out


def judge(report, frames_jsonl, poses_jsonl):
    traj = trajectory(frames_jsonl)
    st = np.array(sorted(traj))
    P = [json.loads(l) for l in open(poses_jsonl)]
    loc = [r for r in P if r.get("pose") and not r.get("uncertain") and r.get("since_loc_s", 0) <= FRESH_S]
    pairs = []
    for r in loc:
        i = int(np.searchsorted(st, r["stamp_ns"]))
        j = min((k for k in (i - 1, i) if 0 <= k < len(st)), key=lambda k: abs(st[k] - r["stamp_ns"]), default=None)
        if j is not None and abs(st[j] - r["stamp_ns"]) <= 0.2e9:
            pairs.append((traj[st[j]], np.asarray(r["pose"][:2], float)))
    share = len(loc) / max(1, len(P))
    out = {"updates": len(P), "localized_fresh": len(loc), "paired": len(pairs), "localized_share": round(share, 3),
           "candidates": []}
    if not pairs:
        return dict(out, picked=None, reason="위치 찾기 결과가 세션 궤적과 짝지어지지 않음")
    A = np.stack([a for a, _ in pairs])
    B = np.stack([b for _, b in pairs])
    agree = []
    for i, c in enumerate(report["candidates"]):
        T = np.asarray(c["ref_T_session"])
        d = np.linalg.norm((A @ T[:3, :3].T + T[:3, 3])[:, :2] - B, axis=1)
        rec = {"candidate": i, "median_m": round(float(np.median(d)), 3), "within_1m": round(float((d <= IN_M).mean()), 3)}
        rec["agree"] = bool(share >= MIN_LOCALIZED and rec["median_m"] <= MATCH_M and rec["within_1m"] >= SHARE_IN)
        out["candidates"].append(rec)
        if rec["agree"] and c.get("same_as") is None:
            agree.append(i)
    if share < MIN_LOCALIZED:
        return dict(out, picked=None, reason=f"위치 찾기 비율 {share:.2f} < {MIN_LOCALIZED}")
    if len(agree) != 1:
        return dict(out, picked=None, reason="맞는 후보 없음" if not agree else f"맞는 후보가 여럿: {agree}")
    return dict(out, picked=agree[0], reason=f"위치 찾기와 후보 #{agree[0]}이 맞음 "
                f"(중앙 {out['candidates'][agree[0]]['median_m']} m)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("frames")
    ap.add_argument("poses")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    r = judge(json.load(open(a.report)), a.frames, a.poses)
    open(a.out, "w").write(json.dumps(r, ensure_ascii=False, indent=1))
    print(r["reason"])


if __name__ == "__main__":
    main()
