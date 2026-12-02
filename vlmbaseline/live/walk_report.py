"""What a real walk with the demo did: battery and heat, position, floor marks, questions and guidance.

    python -m vlmbaseline.live.walk_report [demo log] [--walk ~/hydra_data/vlm_walks/<run>] [--sheet marks.csv]
    python -m vlmbaseline.live.walk_report [demo log] --scored marks.csv        # after filling the sheet by hand

demo log   outputs/logs/demo_<start>.jsonl of the demo server (default: the latest); its 'sys' lines come from
           demo/sysmon.py, its 'mark' lines from the page's 기준점 button (stand on a taped floor mark and press;
           give the same name each time you are back on the same mark)
--walk     the run kept by scripts/walk_test.sh: poses.jsonl (2 Hz pose), odom.log (time per camera frame), raw.jsonl
--sheet    writes one row per question and per guidance sentence, to fill in by hand while listening to the walk:
           said (what was really said), heard_ok / intent_ok / target_ok (y/n) for questions, wrong (y) for a
           guidance sentence that sent the walker the wrong way or said 'arrived' too early
--scored   reads that sheet back and counts

Sections
power      battery at the start and end, % per hour on battery, charger, CPU / GPU temperature, GPU watts
position   time with a trusted pose; times the pose was missing or doubtful and how long until it came back
marks      for each floor mark seen more than once, how far apart the poses on its visits are (the walk itself has no
           ground truth; a mark is the same spot each time, so the spread is the position error there)
camera     --walk: odometry time per frame (66 ms per frame at 15 fps), frames per second, odometry lost
questions  spoken (recognized) and typed questions, seconds to recognize and to answer, held for a doubtful pose
guidance   started, arrived, missions ended and how, sentences said and why (follow / hold / resume)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

LOG_DIR = Path("outputs/logs")
FRAME_MS = 1000 / 15


def load(path):
    E = []
    for line in open(path):
        line = line.strip()
        if line:
            e = json.loads(line)
            e["_t"] = datetime.fromisoformat(e["t"]).timestamp()
            E.append(e)
    return E


def pct(v, q):
    return round(float(np.percentile(v, q)), 2) if len(v) else None


def stats(v):
    return {"n": len(v), "median": pct(v, 50), "p90": pct(v, 90), "max": round(float(max(v)), 2) if v else None}


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


def power(E):
    S = [e for e in E if e["kind"] == "sys"]
    if not S:
        return None
    out = {"samples": len(S)}
    b = [(e["_t"], e["battery_pct"]) for e in S if e.get("battery_pct") is not None]
    if b:
        out["battery_start_end"] = [b[0][1], b[-1][1]]
        off = [(t, p) for (t, p), e in zip(b, [e for e in S if e.get("battery_pct") is not None]) if not e.get("on_ac")]
        if len(off) >= 2 and off[-1][0] - off[0][0] > 60:
            h = (off[-1][0] - off[0][0]) / 3600
            out["battery_pct_per_hour"] = round((off[0][1] - off[-1][1]) / h, 1)
            out["on_battery_min"] = round(h * 60, 1)
    out["on_ac"] = sorted({bool(e.get("on_ac")) for e in S if "on_ac" in e})
    for k in ("cpu_c", "gpu_c"):
        v = [e[k] for e in S if e.get(k) is not None]
        if v:
            out[k + "_max"] = max(v)
    for k in ("gpu_w", "battery_w", "gpu_util"):
        v = [e[k] for e in S if e.get(k) is not None]
        if v:
            out[k + "_mean"] = round(float(np.mean(v)), 1)
    return out


def position(E, end_t):
    """Trusted time and the stretches without it, from the server's 'live' events (one per change of state, and one
    after the signal came back from a gap of more than 3 s)."""
    L = [e for e in E if e["kind"] == "live"]
    if not L:
        return None
    seg = []  # [start, end, state]: each state holds until the next event; a gap before an event is 'lost'
    for i, e in enumerate(L):
        t1 = L[i + 1]["_t"] if i + 1 < len(L) else end_t
        g = (L[i + 1].get("gap_s") or 0) if i + 1 < len(L) else 0
        seg.append([e["_t"], max(e["_t"], t1 - g), e["state"].split(":")[0]])
        if g:
            seg.append([max(e["_t"], t1 - g), t1, "lost"])
    ok_s = sum(b - a for a, b, st in seg if st == "ok")
    bad = []  # consecutive untrusted segments, one stretch; its kinds in order
    for a, b, st in seg:
        if st == "ok":
            if b > a:
                bad.append(None)  # a trusted stretch ends the untrusted one before it
            continue
        if bad and bad[-1] is not None and abs(bad[-1][1] - a) < 1e-6:
            bad[-1][1] = b
            if st not in bad[-1][2]:
                bad[-1][2].append(st)
        else:
            bad.append([a, b, [st]])
    bad = [x for x in bad if x is not None]
    span = end_t - L[0]["_t"]
    open_end = bool(bad) and abs(bad[-1][1] - end_t) < 1e-6
    return {"span_s": round(span, 1), "trusted_share": round(ok_s / span, 3) if span > 0 else None,
            "first_trusted_s": next((round(e["_t"] - L[0]["_t"], 1) for e in L if e["state"] == "ok"), None),
            "untrusted_stretches": len(bad), "kinds": dict(Counter(k for x in bad for k in x[2])),
            "recovery_s": stats([round(x[1] - x[0], 2) for x in (bad[:-1] if open_end else bad)]),
            "ended_untrusted": open_end,
            "stretches": [{"at": mmss(x[0] - E[0]["_t"]), "kinds": "+".join(x[2]), "s": round(x[1] - x[0], 1)}
                          for x in bad]}


def marks(E):
    M = [e for e in E if e["kind"] == "mark"]
    if not M:
        return None
    by = defaultdict(list)
    for e in M:
        by[e.get("label", "")].append(e)
    rows, worst = [], 0.0
    for lab, vs in by.items():
        P = [v["pose"] for v in vs if v.get("pose") and v.get("state") == "ok"]
        r = {"mark": lab, "visits": len(vs), "trusted": len(P)}
        if len(P) >= 2:
            p = np.array([q[:2] for q in P], float)
            d = np.linalg.norm(p[:, None] - p[None], axis=2)
            r["spread_m"] = round(float(d.max()), 2)
            worst = max(worst, r["spread_m"])
        rows.append(r)
    return {"marks": rows, "max_spread_m": round(worst, 2) if any("spread_m" in r for r in rows) else None,
            "pressed_untrusted": sum(1 for e in M if e.get("state") != "ok")}


def camera(walk):
    walk = Path(walk)
    out = {}
    if (walk / "odom.log").exists():
        ms = [float(m) * 1000 for m in re.findall(r"update time=([\d.]+)s", (walk / "odom.log").read_text())]
        if ms:
            out["odom_ms"] = stats(ms)
            out["odom_over_frame"] = f"{sum(m > FRAME_MS for m in ms)}/{len(ms)}"
    if (walk / "raw.jsonl").exists():
        k = Counter()
        t = []
        for line in open(walk / "raw.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k[r.get("k")] += 1
            if r.get("k") in ("o", "lost"):
                t.append(r["t"])
        if len(t) > 1:
            out["odom_fps"] = round(len(t) / ((t[-1] - t[0]) / 1e9), 1)
        out["odom_lost"] = k.get("lost", 0)
        out["localizations"] = k.get("l", 0)
    if (walk / "poses.jsonl").exists():
        R = [json.loads(l) for l in open(walk / "poses.jsonl") if l.strip()]
        loc = [r for r in R if r.get("pose")]
        out["pose_updates"] = f"{len(loc)}/{len(R)} localized"
        if len(loc) > 1:
            P = np.array([r["pose"][:2] for r in loc])
            out["jumps_over_1m"] = int((np.linalg.norm(np.diff(P, axis=0), axis=1) > 1.0).sum())
    return out


def questions(E):
    t0 = E[0]["_t"]
    A = [e for e in E if e["kind"] in ("ask", "mission_control")]
    T = [e for e in E if e["kind"] == "stt"]
    spoken, used = [], set()
    for a in A:  # a recognized text sent within 60 s as the question
        for i, s in enumerate(T):
            if i not in used and s.get("text") and s["text"].strip() == a["q"].strip() and 0 <= a["_t"] - s["_t"] < 60:
                used.add(i)
                spoken.append((s, a))
                break
    return {"asked": len(A), "spoken": len(spoken), "spoken_not_sent": sum(1 for i, s in enumerate(T) if i not in used),
            "stt_s": stats([s["sec"] for s in T if s.get("sec") is not None]),
            "answer_s": stats([a["sec"] for a in A if a.get("sec") is not None]),
            "speech_end_to_answer_s": stats([round(a["_t"] - s["_t"] + s.get("sec", 0), 2) for s, a in spoken]),
            "held": dict(Counter(a["held"] for a in A if a.get("held"))),
            "first_at": mmss(A[0]["_t"] - t0) if A else None}


def guidance(E):
    k = Counter(e["kind"] for e in E)
    ends = Counter((e.get("mission") or {}).get("state") for e in E if e["kind"] == "mission_end")
    return {"started": k["follow_start"], "arrived": k["arrived"], "stopped": k["follow_stop"],
            "missions_ended": dict(ends), "said": dict(Counter(e.get("why") for e in E if e["kind"] == "say")),
            "page_said": k["page_say"]}


SHEET = ["n", "at", "kind", "heard", "answer_or_said", "tools", "sec", "said", "heard_ok", "intent_ok", "target_ok",
         "wrong", "note"]


def sheet(E, path):
    t0 = E[0]["_t"]
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, SHEET)
        w.writeheader()
        for e in E:
            if e["kind"] in ("ask", "mission_control"):
                tools = ", ".join(x["tool"] for x in e.get("tools", []))
                kind, text = "question", " / ".join(x.strip() for x in str(e.get("answer", "")).splitlines() if x.strip())
                heard = e["q"]
            elif e["kind"] in ("say", "page_say"):
                kind, text, heard, tools = f"say:{e.get('why') or 'page'}", e.get("text", ""), "", ""
            else:
                continue
            n += 1
            w.writerow({"n": n, "at": mmss(e["_t"] - t0), "kind": kind, "heard": heard, "answer_or_said": text,
                        "tools": tools, "sec": e.get("sec", "")})
    return n


def scored(path):
    R = list(csv.DictReader(open(path)))
    out = {}
    Q = [r for r in R if r["kind"] == "question"]
    for k in ("heard_ok", "intent_ok", "target_ok"):
        v = [r[k].strip().lower() for r in Q if r.get(k, "").strip()]
        if v:
            out[k] = f"{sum(x in ('y', 'yes', 'o', '1') for x in v)}/{len(v)}"
    S = [r for r in R if r["kind"].startswith("say")]
    out["wrong_guidance"] = f"{sum(r.get('wrong', '').strip().lower() in ('y', 'yes', 'o', '1') for r in S)}/{len(S)}"
    return out


def report(E, walk=None):
    end_t = E[-1]["_t"]
    out = {"log_span": mmss(end_t - E[0]["_t"]), "scenes": sorted({e["scene"] for e in E if e.get("scene")})}
    for name, v in (("power", power(E)), ("position", position(E, end_t)), ("marks", marks(E)),
                    ("camera", camera(walk) if walk else None), ("questions", questions(E)), ("guidance", guidance(E))):
        if v:
            out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?")
    ap.add_argument("--walk")
    ap.add_argument("--sheet")
    ap.add_argument("--scored")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    path = Path(a.log) if a.log else max(LOG_DIR.glob("demo_*.jsonl"), key=lambda p: p.stat().st_mtime)
    E = load(path)
    if not E:
        raise SystemExit(f"{path}: empty")
    out = {"log": str(path), **report(E, a.walk)}
    if a.scored:
        out["scored"] = scored(a.scored)
    if a.sheet:
        out["sheet"] = f"{a.sheet} ({sheet(E, a.sheet)} rows)"
    s = json.dumps(out, ensure_ascii=False, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s + "\n")


if __name__ == "__main__":
    main()
