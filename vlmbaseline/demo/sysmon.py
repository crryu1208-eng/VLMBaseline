"""Battery, heat and GPU while the demo runs, into the session log as 'sys' events (for a walk on battery).

Read from /sys (battery, charger, CPU temperature) and nvidia-smi; whatever a computer does not have is left out.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

PS = Path("/sys/class/power_supply")
HWMON = Path("/sys/class/hwmon")


def _read(p):
    try:
        return p.read_text().strip()
    except OSError:
        return None


def _num(s, scale=1.0):
    try:
        return round(float(s) / scale, 1)
    except (TypeError, ValueError):
        return None


def battery(root=PS):
    """{'battery_pct', 'on_ac', 'battery_w'} (the watts the battery gives or takes, when the computer says)."""
    out = {}
    for d in sorted(root.glob("*")):
        typ = _read(d / "type")
        if typ == "Battery" and "battery_pct" not in out:
            out["battery_pct"] = _num(_read(d / "capacity"))
            w = _num(_read(d / "power_now"), 1e6)
            if w is None:
                v, i = _num(_read(d / "voltage_now"), 1e6), _num(_read(d / "current_now"), 1e6)
                w = round(v * i, 1) if v is not None and i is not None else None
            if w is not None:
                out["battery_w"] = w
        elif typ == "Mains":
            on = _read(d / "online")
            if on is not None:
                out["on_ac"] = out.get("on_ac", False) or on == "1"
    return out


def cpu_temp(root=HWMON):
    """The CPU package temperature (coretemp / k10temp / zenpower), in °C."""
    for d in sorted(root.glob("*")):
        if _read(d / "name") in ("coretemp", "k10temp", "zenpower"):
            ts = [_num(_read(f), 1000) for f in sorted(d.glob("temp*_input"))]
            ts = [t for t in ts if t is not None]
            if ts:
                return max(ts)
    return None


GPU_Q = "temperature.gpu,utilization.gpu,power.draw,clocks.sm"


def parse_gpu(line):
    v = [_num(x) for x in line.split(",")]
    return {k: x for k, x in zip(("gpu_c", "gpu_util", "gpu_w", "gpu_mhz"), v) if x is not None}


class GpuReader:
    """The last line of one long-running `nvidia-smi --query-gpu=... -l 1`. A fresh nvidia-smi per sample wakes an
    idle GPU and its first reading is wrong (also the first line of this one, which is dropped) (752 W and 7 % on the 115 W laptop GPU, 2026-12-14; the same as
    bench/resmon.py found on 12-03)."""

    def __init__(self):
        self.last, self.proc = {}, None
        try:
            self.proc = subprocess.Popen(["nvidia-smi", f"--query-gpu={GPU_Q}", "--format=csv,noheader,nounits", "-l", "1"],
                                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        threading.Thread(target=self._read, daemon=True, name="sysmon-gpu").start()

    def _read(self):
        first = True
        for line in self.proc.stdout:
            if line.strip() and not first:  # the first line is the wake-up reading
                self.last = parse_gpu(line)
            first = False

    def close(self):
        if self.proc is not None:
            self.proc.terminate()


def sample(gpu=None):
    out = battery()
    t = cpu_temp()
    if t is not None:
        out["cpu_c"] = t
    out.update(gpu.last if gpu is not None else {})
    return out


def start(ev, every=10.0):
    """Log a 'sys' event now and every `every` seconds, on a daemon thread; returns the stop event."""
    stop = threading.Event()
    g = GpuReader()

    def run():
        stop.wait(min(every, 2.5))  # the second nvidia-smi line (the first is dropped)
        while True:
            try:
                ev("sys", **sample(g))
            except Exception:  # a reading must never stop the demo
                pass
            if stop.wait(every):
                g.close()
                return

    threading.Thread(target=run, daemon=True, name="sysmon").start()
    return stop
