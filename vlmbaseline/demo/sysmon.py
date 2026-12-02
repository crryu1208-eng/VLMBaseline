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


def gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,power.draw,clocks.sm",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    v = [_num(x) for x in r.stdout.splitlines()[0].split(",")]
    return {k: x for k, x in zip(("gpu_c", "gpu_util", "gpu_w", "gpu_mhz"), v) if x is not None}


def sample():
    out = battery()
    t = cpu_temp()
    if t is not None:
        out["cpu_c"] = t
    out.update(gpu())
    return out


def start(ev, every=10.0):
    """Log a 'sys' event now and every `every` seconds, on a daemon thread; returns the stop event."""
    stop = threading.Event()

    def run():
        while True:
            try:
                ev("sys", **sample())
            except Exception:  # a reading must never stop the demo
                pass
            if stop.wait(every):
                return

    threading.Thread(target=run, daemon=True, name="sysmon").start()
    return stop
