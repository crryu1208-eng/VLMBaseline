"""Summarise resmon samples per phase tag: duration, GPU memory, power, energy, CPU, RSS.
    python -m vlmbaseline.bench.res_report samples.jsonl [--questions 72]
"""
import argparse
import json
import os
import statistics as st
from collections import defaultdict

RAPL_MAX = "/sys/class/powercap/intel-rapl:0/max_energy_range_uj"


def q(v, p):
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def energy(L, key):
    return sum((a.get(key) or 0) * (b["t"] - a["t"]) for a, b in zip(L, L[1:]))


def summary(L, questions=None):
    dur = L[-1]["t"] - L[0]["t"]
    r = dict(n=len(L), sec=round(dur))
    for key in ("gpu_mem", "ram_used", "proc_rss"):
        v = [s.get(key) for s in L if s.get(key) is not None]
        if v:
            r[key] = dict(median=round(st.median(v)), max=round(max(v)))
    u = [s["gpu_util"] for s in L if s.get("gpu_util") is not None]
    if u:
        r["gpu_util_pct"] = dict(mean=round(st.mean(u)), median=round(st.median(u)))
    for key in ("gpu_w", "board_w"):
        v = [s.get(key) for s in L if s.get(key) is not None]
        if v:
            r[key] = dict(mean=round(st.mean(v), 1), p95=round(q(v, .95), 1))
            r[key + "_J"] = round(energy(L, key))
            if questions:
                r[key + "_J_per_q"] = round(energy(L, key) / questions)
    rp = [(s["t"], s["rapl_uj"]) for s in L if s.get("rapl_uj") is not None]
    if len(rp) > 1:  # CPU package energy counter; wraps at max_energy_range_uj
        wrap = int(open(RAPL_MAX).read()) if os.path.exists(RAPL_MAX) else 2**32
        uj = sum((b - a) % wrap for (_, a), (_, b) in zip(rp, rp[1:]))
        r["cpu_pkg_w"] = round(uj / 1e6 / (rp[-1][0] - rp[0][0]), 1)
        r["cpu_pkg_J"] = round(uj / 1e6)
        if questions:
            r["cpu_pkg_J_per_q"] = round(uj / 1e6 / questions)
    r["cpu_mean_pct"] = round(st.mean(s["cpu"] for s in L if s.get("cpu") is not None), 1)
    r["busiest_core_pct"] = round(st.mean(max(s["cpu_cores"]) for s in L if s.get("cpu_cores")))
    pc = [s["proc_cpu"] for s in L if s.get("proc_cpu") is not None]
    if pc:
        r["proc_cpu_pct"] = round(st.mean(pc))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples")
    ap.add_argument("--questions", type=int)
    a = ap.parse_args()
    g = defaultdict(list)
    for line in open(a.samples):
        s = json.loads(line)
        g[s["tag"]].append(s)
    for tag, L in g.items():
        print(tag, json.dumps(summary(L, a.questions if tag.endswith(":qa") else None), ensure_ascii=False))


if __name__ == "__main__":
    main()
