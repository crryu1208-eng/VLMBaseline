"""Run a user's device (stage 3): the executor on this machine, its map copy from data/<scene>, the server reached when
it can be. Point the localization bridge here instead of at the server (live/bridge.py --server http://127.0.0.1:8766):

    python -m vlmbaseline.device --server http://<server>:8765 --scene lab_03 --token <token> --state device.sqlite

    POST /api/live   a pose from the bridge (the same record the server takes)
    GET  /api/live?after=   the announcements queued after that number, the state, the position
    POST /api/ask    {q, pose?, history?, at?}: the mission's words, the fixed rules, the server's model when connected
    GET  /api/device the device's state: online, assignments and their time, what is still to send

--model Qwen/Qwen3.5-4B asks a small model on this machine when the rules do not take a question and the server cannot
be reached (with VLM_SERVER set, the one served there, e.g. by vLLM: scripts/bench_vllm.sh).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from vlmbaseline.demo.server import _np, export_version
from vlmbaseline.device.device import Device, Http
from vlmbaseline.device.maps import MapCache
from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial.tools import SpatialIndex


def load(scene, aug="outputs/augmented"):
    s = load_export(Path("data") / scene)
    attach_vlm(s, Path(aug) / scene / "objects_vlm.json")
    attach_areas(s, Path(aug) / scene / "areas_vlm.json")
    return SpatialIndex(s)


def handler(dev):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            b = json.dumps(body, ensure_ascii=False, default=_np).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/api/live":
                with dev.lock:
                    return self._send(200, dev.ex.live_get(int(qs.get("after", 0))))
            if u.path == "/api/device":
                with dev.lock:
                    return self._send(200, {"online": dev.online, "map_ok": dev.map_ok, "boot": dev.boot,
                                            "map_version": dev.shared.version, "server_map": dev.server_map,
                                            "maps": dev.maps.state if dev.maps else None,
                                            "relocalize": dev.relocalize, "to_send": len(dev.store.pending(1000)),
                                            "assignments": {a: dev.lease_state(a) for a in dev.expires},
                                            "mission": getattr(dev.ex.m, "name", None)})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if path == "/api/live":
                    return self._send(200, dev.pose(req))
                if path == "/api/ask":
                    pose = tuple(float(v) for v in req["pose"]) if req.get("pose") else None
                    return self._send(200, dev.ask(str(req["q"]).strip()[:300], pose, req.get("history"),
                                                   req.get("at") if isinstance(req.get("at"), dict) else None))
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(404, {"error": "not found"})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--token")
    ap.add_argument("--state", default="outputs/device.sqlite")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between syncs with the server")
    ap.add_argument("--maps", help="the device's map versions (device/maps.py): fetched from the server, switched to")
    ap.add_argument("--model", help="a small model on this machine (or served: VLM_SERVER), for questions offline")
    a = ap.parse_args()
    net = Http(a.server)
    cache = MapCache(a.maps, net) if a.maps else None
    idx, ver = cache.open() if cache else (None, None)  # the version in use, else the last good one
    if idx is None:
        idx, ver = load(a.scene), export_version(a.scene)
    model = None
    if a.model:
        from vlmbaseline.bench.run import load as load_model
        from vlmbaseline.spatial.agent import Agent
        model = Agent(*load_model(a.model, "4bit"), idx)  # with VLM_SERVER set: the served model, a.model the processor
    dev = Device(idx, a.scene, a.user, a.state, net, token=a.token, version=ver, model=model, maps=cache)

    def sync():
        while True:
            if dev.tick():
                dev.update_map()  # toward the server's current version (fetched here, switched when no mission)
            time.sleep(a.every)
    threading.Thread(target=sync, daemon=True).start()
    h = ThreadingHTTPServer(("127.0.0.1", a.port), handler(dev))
    print(f"device {a.user} on {a.scene}: http://127.0.0.1:{a.port} (server {a.server})", flush=True)
    h.serve_forever()


if __name__ == "__main__":
    main()
