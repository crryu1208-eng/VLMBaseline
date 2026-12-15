"""Resource sampler for model runs: GPU memory/util/power, CPU, RAM, process RSS, every --every s to JSONL.

Laptop: one long-running nvidia-smi (+ Intel RAPL CPU package power when readable).
Jetson (no nvidia-smi): tegrastats, whose RAM is shared by CPU and GPU (unified memory). Not yet run on an Orin.
The phase tag is read from --tag-file each sample so a driver script can mark idle / model / bench.
    python -m vlmbaseline.bench.resmon out.jsonl --tag-file tag --match vlmbaseline.spatial
"""
import argparse
import json
import re
import shutil
import subprocess
import time

import psutil

RAPL = "/sys/class/powercap/intel-rapl:0/energy_uj"


def rapl():
    try:
        return int(open(RAPL).read())
    except Exception:
        return None


Q = "memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu"


def parse_nvsmi(line):
    """One line of a long-running `nvidia-smi --query-gpu=Q -lms N`. A fresh nvidia-smi per sample reads
    utilization as 0 when the driver is not in persistence mode, so the sampler keeps one process open."""
    g = line.strip().split(", ")
    return dict(gpu_mem=float(g[0]), gpu_util=float(g[1]), gpu_w=float(g[2]), sm_mhz=float(g[3]), gpu_c=float(g[4]))


def parse_tegra(line):
    """One tegrastats line → dict. GPU power is the VDD_GPU* rail; board_w sums every listed rail (module power)."""
    r = {}
    m = re.search(r"RAM (\d+)/(\d+)MB", line)
    if m:
        r["ram_used"], r["ram_total"] = int(m[1]), int(m[2])
    m = re.search(r"GR3D_FREQ (\d+)%", line)
    if m:
        r["gpu_util"] = float(m[1])
    m = re.search(r"CPU \[([^\]]*)\]", line)
    if m:
        r["cpu_cores"] = [float(x.split("%")[0]) for x in m[1].split(",") if "%" in x]
    for name, mw in re.findall(r"(VDD_\w+|VIN_\w+) (\d+)mW", line):
        r[f"mw_{name}"] = int(mw)
    r["gpu_w"] = sum(v for k, v in r.items() if k.startswith("mw_VDD_GPU")) / 1000 or None
    r["board_w"] = sum(v for k, v in r.items() if k.startswith("mw_")) / 1000 or None  # all listed rails
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tag-file")
    ap.add_argument("--match", default="vlmbaseline.spatial", help="substring of the measured process command line")
    ap.add_argument("--every", type=float, default=0.5)
    a = ap.parse_args()
    out = open(a.out, "a", buffering=1)
    ms = str(int(a.every * 1000))
    if shutil.which("nvidia-smi"):
        src, parse = subprocess.Popen(["nvidia-smi", f"--query-gpu={Q}", "--format=csv,noheader,nounits", "-lms", ms],
                                      stdout=subprocess.PIPE, text=True), parse_nvsmi
    else:
        src, parse = subprocess.Popen(["tegrastats", "--interval", ms], stdout=subprocess.PIPE, text=True), parse_tegra
    tegra = parse is parse_tegra
    if not tegra:
        src.stdout.readline()  # the first nvidia-smi line can be bogus (seen: 752 W at 7 % use), as in demo/sysmon
    psutil.cpu_percent(None)
    procs = {}
    while True:
        t = time.time()
        r = dict(t=round(t, 2), tag=open(a.tag_file).read().strip() if a.tag_file else "")
        r.update(parse(src.stdout.readline()))  # paced by the GPU tool's own interval
        if not tegra:
            vm = psutil.virtual_memory()
            r["ram_used"] = round((vm.total - vm.available) / 2**20)
            r["cpu_cores"] = psutil.cpu_percent(None, percpu=True)
            r["rapl_uj"] = rapl()
        r["cpu"] = round(sum(r["cpu_cores"]) / len(r["cpu_cores"]), 1) if r.get("cpu_cores") else None
        for p in psutil.process_iter(["cmdline"]):
            if a.match in " ".join(p.info["cmdline"] or []):
                try:
                    p = procs.setdefault(p.pid, p)
                    r["proc_rss"] = round(p.memory_info().rss / 2**20)
                    r["proc_cpu"] = p.cpu_percent(None)
                except psutil.Error:
                    pass
        out.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
