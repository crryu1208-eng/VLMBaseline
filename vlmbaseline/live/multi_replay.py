"""Several recorded walks replayed at once as several users of the demo server (the shared map, end to end).

    python -m vlmbaseline.live.multi_replay --scene lab_03 \
        ~/hydra_data/vlm_walks/<walk 1>/poses.jsonl:A ~/hydra_data/vlm_walks/<walk 2>/poses.jsonl:B \
        --ask "20:A:여기서 가장 가까운 출구로 대피하자" --ask "25:B:대피하자" --ask "40:A:앞이 막혔어요" \
        [--speed 2] [--server http://127.0.0.1:8765] [-o out.json]

Each walk's 2 Hz poses (live/bridge.py poses.jsonl) are posted to /api/live as its user, all walks starting together,
`speed` times faster than recorded. --ask t:user:question asks at t seconds of walk time with that user's live pose.
At the end: each user's answers and announcements (/api/live say queue) and the shared events (/api/shared), and a
check that every user read the same shared events in the same order.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def call(server, path, body=None):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def load_walk(spec):
    """'poses.jsonl:user' or 'poses.jsonl:user:skip' (leave out the first skip seconds of the walk)."""
    parts = spec.split(":")
    skip = float(parts.pop()) if len(parts) > 2 else 0.0
    path, user = ":".join(parts[:-1]), parts[-1]
    R = [json.loads(l) for l in open(Path(path).expanduser()) if l.strip()]
    t0 = R[0]["stamp_ns"] + skip * 1e9
    return user, [((r["stamp_ns"] - t0) / 1e9, r) for r in R if r["stamp_ns"] >= t0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("walks", nargs="+", help="poses.jsonl:user[:skip s]")
    ap.add_argument("--scene", default="lab_03")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--ask", action="append", default=[], help="t:user:question")
    ap.add_argument("--max-s", type=float, default=0, help="stop after this much walk time (0: the longest walk)")
    ap.add_argument("-o", "--out", default="")
    a = ap.parse_args()
    walks = dict(load_walk(w) for w in a.walks)
    asks = sorted((float(t), u, q) for t, u, q in (x.split(":", 2) for x in a.ask))
    end = a.max_s or max(w[-1][0] for w in walks.values())
    seq0 = call(a.server, f"/api/shared?scene={a.scene}&after=0")["seq"]
    pos = {u: 0 for u in walks}
    last = {u: None for u in walks}
    log, t_start = [], time.time()
    while True:
        t = (time.time() - t_start) * a.speed
        for u, w in walks.items():
            while pos[u] < len(w) and w[pos[u]][0] <= t:
                rec = dict(w[pos[u]][1], scene=a.scene, user=u)
                call(a.server, "/api/live", rec)
                if rec.get("localized") and rec.get("pose") and not rec.get("uncertain"):
                    last[u] = rec["pose"]
                pos[u] += 1
        while asks and asks[0][0] <= t:
            ta, u, q = asks.pop(0)
            r = call(a.server, "/api/ask", {"scene": a.scene, "user": u, "q": q, "pose": last[u], "live": True})
            log.append({"t": round(t, 1), "user": u, "q": q, "answer": r.get("answer"), "held": r.get("pose_held"),
                        "follow": (r.get("follow") or {}).get("goal"), "sec": r.get("sec")})
            print(f"{t:6.1f} {u}: {q}\n       -> {r.get('answer')}", flush=True)
        if t >= end or all(pos[u] >= len(w) for u, w in walks.items()) and not asks:
            break
        time.sleep(0.05)
    said = {u: [s for _, s in call(a.server, f"/api/live?scene={a.scene}&user={urllib.request.quote(u)}&after=0")
                .get("say", [])] for u in walks}
    views = [call(a.server, f"/api/shared?scene={a.scene}&after={seq0}") for _ in walks]  # one read per user
    ev = views[0]["events"]
    same = all(v["events"][:len(ev)] == ev for v in views)
    out = {"walk_s": round(end, 1), "asks": log, "said": said,
           "shared": [{k: e[k] for k in ("seq", "kind", "by") if k in e} | {x: e[x] for x in ("name", "area_name", "result",
                                                                                            "state", "text") if x in e}
                      for e in ev if e["kind"] != "user"],
           "users": {u: {k: v[k] for k in ("area_name", "mission", "age_s")} for u, v in views[0]["users"].items()},
           "blocks": len(views[0]["blocks"]), "same_order_for_all": same}
    print(json.dumps({k: out[k] for k in ("shared", "users", "blocks", "same_order_for_all")}, ensure_ascii=False,
                     indent=1))
    for u, s in said.items():
        print(f"--- {u} heard:")
        for x in s:
            print("   ", x)
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
