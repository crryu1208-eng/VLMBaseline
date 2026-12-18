"""Local web page to try the agent: top-down map, set your position / heading, ask in Korean, see the route.

    python -m vlmbaseline.demo.server [--model Qwen/Qwen3.5-9B] [--port 8765] [--scenes library_merged lab_03]
    open http://127.0.0.1:8765

--no-model serves the map and runs only the tools (for checking the page without a GPU).
Several users on one map: each page and each live pipeline names its user (?user= on the page, bridge --user);
guidance, missions and the live state are run per user by an executor (demo/executor.py, design 2.4: stage 3 moves it
onto the user's device), and what they share (positions, blocks, checked targets, notes, the rally point) is in
demo/shared.py, given to every page in one order (GET /api/shared); this side keeps the model, the team questions and
the confirmed commands.
Listens on 127.0.0.1 only: the page shows recorded images of the space.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from collections.abc import MutableMapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from vlmbaseline.demo.eventlog import EventLog, compact_trace, wav_seconds
from vlmbaseline.demo.executor import HOLD_GO, NO_FOLLOW, Executor  # noqa: F401  (HOLD_GO: tests read it here)
from vlmbaseline.demo.shared import Shared
from vlmbaseline.demo.store import Store
from vlmbaseline.demo.team import Team
from vlmbaseline.maps.package import carry_blocks, manifest, open_index, take_block, verify
from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.follow import Follower, josa
from vlmbaseline.spatial.mission import ReconMission, apply_rally
from vlmbaseline.spatial.tools import SpatialIndex

HERE = Path(__file__).parent
STT_HINT = False  # docs/bench_2026-11-19.md, voice input


LIVE_STALE_S = 3.0  # no live pose for longer than this: the signal is lost
LIVE_RECENT_S = 120.0  # a live pose this recent means the page's pose comes from the live pipeline
HOLD_ASK = "지금 위치가 정확하지 않아 위치를 기준으로 한 답과 안내는 잠시 멈춥니다. 위치를 다시 맞춘 뒤 다시 물어봐 주세요."
ME = "나"  # the user when a page or pipeline does not say
API_VERSION = 1
ASK = ("pending", "gone")  # objects_check.json rows left to a person (maps/objects.py)
TEAM_POST = ("/api/join", "/api/link", "/api/leave", "/api/heartbeat", "/api/pose", "/api/report", "/api/assign",
             "/api/assignments/renew", "/api/assignments/reassign", "/api/command", "/api/sync", "/api/reviews", "/api/maps/publish",
             "/api/maps/rollback", "/api/devices/active_map", "/api/maps/checks",
             "/api/maps/flow", "/api/maps/flow/stop", "/api/maps/flow/worker")
TEAM_ALL = re.compile(r"(다들|모두|팀원|동료|다른\s*사람|다른\s*사용자|우리\s*팀).*(어디|위치)")
WHERE = re.compile(r"어디|위치")
GO_TO = re.compile(r"(한테|에게|쪽|있는\s*(곳|데))\s*(으로|로)?\s*(가자|가\s*줘|데려|안내|갈래|가야|가고)")


def user_of(v):
    v = str(v or "").strip()[:20]
    return v if v and re.fullmatch(r"[\w가-힣 .-]+", v) else ME


POSE_Q = re.compile(r"여기|지금|내\s*위치|가까운|어떻게\s*가|가는\s*길|길\s*알려|안내|데려|대피|재집결|모이|수색|찾아|정찰|"
                    r"출구|탈출|가자|가줘|가 줘|가야|왼쪽|오른쪽|앞에|뒤에|주변|근처")


class _Link:
    """The sharing / assignment side as one user's executor reaches it (demo/executor.py). In one process: the scene's
    Shared, the team service with the user's token, the event log, the other executors; stage 3 makes these calls from
    the device."""

    def __init__(self, demo, scene, user):
        self.d, self.scene, self.user = demo, scene, user

    shared = property(lambda self: self.d.shared[self.scene])
    lock = property(lambda self: self.d.flock)

    def ev(self, kind, **kw):
        self.d.ev(kind, **kw)

    def report(self, req_id, event_id, target_id, result, **kw):
        return self.d._teamsvc().report(self.d._tok(self.user), req_id, event_id, target_id, self.scene, result, **kw)

    def assign(self, req_id, mission_id, kind, target_id):
        return self.d._teamsvc().assign(self.d._tok(self.user), req_id, self.user, mission_id, kind, target_id,
                                        self.scene)

    def others(self):
        return [e for (n, u), e in list(self.d._exs().items()) if n == self.scene and u != self.user]


class _View(MutableMapping):
    """(scene, user) -> one field of the users' executors ('m' the mission, 'lv' the live state), None left out: the
    Demo.follow / Demo.live dicts of before the executor split."""

    def __init__(self, demo, attr):
        self.d, self.attr = demo, attr

    def __getitem__(self, k):
        v = getattr(self.d._exs().get(k), self.attr, None)
        if v is None:
            raise KeyError(k)
        return v

    def __setitem__(self, k, v):
        setattr(self.d._ex(*k), self.attr, v)

    def __delitem__(self, k):
        self[k]
        setattr(self.d.ex[k], self.attr, None)

    def __iter__(self):
        return iter([k for k, e in list(self.d._exs().items()) if getattr(e, self.attr) is not None])

    def __len__(self):
        return len(list(iter(self)))

    def reset(self, v):
        for e in self.d._exs().values():
            setattr(e, self.attr, None)
        self.update(v)


class Demo:
    def __init__(self, scenes, model_id, aug, use_model=True, use_tts=True, use_stt=True, log=None, state=":memory:",
                 team_code=None, maps=None, sessions=None, flows=None, flow_worker=False):
        self.aug = Path(aug)
        self.flows = flows  # the after-mission flows' configurations (maps/pipeline.py cfg.json), run from /check
        self.flow_worker = flow_worker  # the flows run by a worker on another computer (demo/flowjobs.py, stage 12)
        self._flow = {}  # candidate -> the run this server started: {proc, by, t0, log}
        self.sessions_dir = sessions  # uploaded session bundles (sessions/upload.py): <sessions>/<user>/<session>/
        self.maps = maps  # map packages (vlmbaseline/maps/package.py): <maps>/<version>/; None = data/<scene> only
        self.log = log  # eventlog.EventLog or None
        self.speaker = self.listener = None
        if use_tts:
            from vlmbaseline.demo.tts import Speaker
            self.speaker = Speaker()  # loads in the background
        if use_stt:
            from vlmbaseline.demo.stt import Listener
            self.listener = Listener()  # loads in the background
        self.idx, self.agent = {}, {}
        enc = None
        try:
            from vlmbaseline.spatial.search import TextEncoder
            enc = TextEncoder()
        except Exception as e:  # search still works on descriptions only
            print("text encoder not loaded:", e)
        proc = model = None
        self.enc = enc
        if use_model:
            from vlmbaseline.bench.run import load
            proc, model = load(model_id, "4bit")
        for name in scenes:
            s = load_export(Path("data") / name)
            attach_vlm(s, self.aug / name / "objects_vlm.json")
            attach_areas(s, self.aug / name / "areas_vlm.json")
            self.idx[name] = SpatialIndex(s, enc)
            if model is not None:
                from vlmbaseline.spatial.agent import Agent
                self.agent[name] = Agent(proc, model, self.idx[name])
        self.stt_hint = {}  # scene -> area and object names given to Whisper (stt.scene_hint), when STT_HINT
        if self.listener is not None and STT_HINT:
            from vlmbaseline.demo.stt import scene_hint
            self.stt_hint = {n: scene_hint(i) for n, i in self.idx.items()}
        self.ex = {}  # (scene, user) -> Executor: the user's guidance or mission, live state and announcements
        self.lock = threading.Lock()  # one GPU, one question at a time
        self.flock = threading.Lock()  # executors and the shared state (pose updates must not wait for a question)
        # the team side (demo/team.py): users, devices, assignments, observations, confirmed commands, in one SQLite
        # file with the shared events; without team_code an open team (the one-laptop demo: a page's user name is enough)
        self.team = Team(Store(state), team_code, map_versions={n: export_version(n) for n in self.idx})
        self.shared = {n: Shared(n, export_version(n), self.team.store) for n in self.idx}  # what the users share
        self.tokens = {}  # user -> token (the executor here reports for the user; stage 3 moves it to the device)
        self.team.translate = self._translate
        if maps:
            for r in self.team.store.all("SELECT map_version, MAX(t) AS t FROM publication GROUP BY map_version"):
                self._mark_published(r["map_version"], r["t"])
        for name in list(self.idx):  # the version published last (a restart opens it again)
            cur = self.team.current_map(name) if maps else None
            if cur is not None and cur["map_version"] != self.shared[name].version:
                self._switch(name, cur["map_version"], "server")
                self.team.map_versions[name] = cur["map_version"]

    # ------------------------------------------------------------ the team side (demo/team.py)
    def uploads(self):
        """Session bundles sent after a mission (sessions/upload.py), kept under --sessions."""
        if getattr(self, "_uploads", None) is None:
            if not getattr(self, "sessions_dir", None):
                raise ValueError("이 서버는 세션을 받지 않습니다(--sessions)")
            from vlmbaseline.sessions.upload import Sessions
            self._uploads = Sessions(self._teamsvc().store, self.sessions_dir)
        return self._uploads

    def _remote(self):
        return bool(getattr(self, "flow_worker", False))

    def flowjobs(self):
        """The flows a worker on another computer runs (--flow-worker), and the packages it sends back."""
        if getattr(self, "_fj", None) is None:
            from vlmbaseline.demo.flowjobs import FlowJobs, PackageUploads
            if not self.maps:
                raise ValueError("작업자가 만든 판을 받으려면 --maps가 필요합니다")
            st = self._teamsvc().store
            self._fj = FlowJobs(st, self.maps, self._saved_checks)
            self._pkgup = PackageUploads(st, self.maps)
        return self._fj

    def pkg_uploads(self):
        self.flowjobs()
        return self._pkgup

    def _teamsvc(self):
        if getattr(self, "team", None) is None:  # a Demo made without __init__ (tests): an open team in memory
            self.team, self.tokens = Team(Store()), {}
        return self.team

    def _tok(self, user):
        return self.tokens.get(user, user)  # an open team takes the user name as the token

    def who(self, req):
        """The user of a request: from its token in a team with a code, else the page's user name."""
        tm = self._teamsvc()
        if tm.team_code is None:
            return user_of(req.get("user"))
        name = tm.user_of(req.get("token"))
        if name is None:
            raise PermissionError("참가증(token)이 필요합니다")
        self.tokens[name] = req["token"]
        return name

    # ------------------------------------------------------------ the users' executors (demo/executor.py)
    def _exs(self):
        if getattr(self, "ex", None) is None:  # a Demo made without __init__ (tests)
            self.ex = {}
        return self.ex

    def _ex(self, name, user):
        """The user's executor on this scene, made on first use."""
        e = self._exs().get((name, user))
        if e is None:
            e = self.ex[(name, user)] = Executor(self.idx[name], name, user, _Link(self, name, user))
        return e

    # (scene, user) -> the executor's mission / live state, as before the split (tests and the code here read them)
    follow = property(lambda self: _View(self, "m"), lambda self, v: _View(self, "m").reset(v))
    live = property(lambda self: _View(self, "lv"), lambda self, v: _View(self, "lv").reset(v))

    # ------------------------------------------------------------ map data
    def scene_json(self, name):
        idx = self.idx[name]
        s = idx.s
        r2 = lambda v: [round(float(x), 2) for x in v]
        places = [{"id": str(p.id), "c": r2(p.center[:2]), "b": [r2(q[:2]) for q in p.boundary]} for p in s.places]
        edges = [[r2(idx.place[a].center[:2]), r2(idx.place[b].center[:2])] for a, b in s.edges
                 if a in idx.place and b in idx.place]
        objs = []
        for o in s.objects:
            v = o.vlm or {}
            objs.append({"sym": o.symbol, "label": o.label, "c": r2(o.center[:2]), "s": r2(o.size[:2]),
                         "name": v.get("이름"), "state": v.get("상태"), "desc": v.get("설명"),
                         "check": bool(v.get("점검_필요")),
                         "view": (self.aug / name / "views" / f"{o.symbol}.jpg").exists()})
        areas = [{"id": a, "name": r.get("이름"), "kind": r.get("종류"), "desc": r.get("설명"), "c": r.get("center"),
                  "places": [str(p) for p in r.get("places", [])]} for a, r in s.areas.items()]
        return {"name": name, "places": places, "areas": areas, "edges": edges, "objects": objs,
                "keyframes": [list(nav.pose_from_T(k.world_T_sensor)) for k in s.keyframes[::10]]}

    # ------------------------------------------------------------ route polyline for the map
    def route_points(self, idx, tool, args, result):
        if not isinstance(result, dict) or "error" in result:
            return None
        if isinstance(result.get("goal_area"), dict) and "steps" in result:
            return self._area_route(idx, tool, result)
        if not isinstance(result.get("goal"), dict):
            return None
        goal = idx.obj.get(result["goal"]["symbol"])
        if goal is None:
            return None
        if tool == "guide_me":
            if idx.pose is None:
                return None
            src, head = idx._pose_place(), [list(idx.pose[:2])]
        else:
            st = result.get("start", {})
            a = idx.obj.get(st.get("symbol") if isinstance(st, dict) else None)
            if a is None:
                return None
            src, head = a.place, [a.center[:2].tolist()]
        dist, prev = idx._dijkstra(src)
        if goal.place not in dist:
            return None
        path = idx._path(prev, src, goal.place)
        pts = head + [idx.place[p].center[:2].tolist() for p in path] + [goal.center[:2].tolist()]
        return [[round(x, 2), round(y, 2)] for x, y in pts]

    def _area_route(self, idx, tool, result):
        if tool == "guide_me":
            if idx.pose is None:
                return None
            src, head = idx._pose_place(), [list(idx.pose[:2])]
        else:
            a = idx.obj.get((result.get("start") or {}).get("symbol"))
            if a is None:
                return None
            src, head = a.place, [a.center[:2].tolist()]
        dist, prev = idx._dijkstra(src)
        tgt = idx._area_target(dist, result["goal_area"]["area"])
        pts = head + [idx.place[p].center[:2].tolist() for p in idx._path(prev, src, tgt)]
        return [[round(x, 2), round(y, 2)] for x, y in pts]

    # ------------------------------------------------------------ ask
    def pose_hold(self, name, live=False, user=ME):
        """Why the user's pose must not be used now, or None. Only for a pose from the live pipeline (the page's
        live switch is on, or a live pose came lately): lost (no pose for LIVE_STALE_S), searching (not on the
        map), or uncertain (live/posecore.py: jump / lost / far). A pose set on the page by hand is used as is."""
        lv = self.live.get((name, user))
        if not lv or "t" not in lv:
            return "lost" if live else None
        age = time.time() - lv["t"]
        if not live and age > LIVE_RECENT_S:
            return None
        if age > LIVE_STALE_S:
            return "lost"
        if not lv.get("localized") or not lv.get("pose"):
            return "searching"
        if lv.get("uncertain"):
            return lv.get("why") or "jump"
        return None

    def ask(self, name, q, pose, history=None, live=False, user=ME, at=None):
        """at: the search target (and its assignment) the page showed when the user started speaking (6.10); a
        '찾음' / '없음' about another target than the mission's current one is kept as an observation of that target."""
        idx = self.idx[name]
        t = time.perf_counter()
        ex = self._ex(name, user)
        m = ex.m
        late = ex.late_report(q, at)
        if late is not None:
            self.ev("late_report", scene=name, user=user, q=q, at=at, result=late)
            return {"answer": late["answer"], "trace": [], "route": None, "cited": [], "warning": None, "goal_area": None,
                    "follow": None, "pose_held": None, "report": late, "sec": round(time.perf_counter() - t, 1)}
        held = self.pose_hold(name, live, user) if pose is not None or live else None
        if held:
            pose = None  # no answer, start, reroute or arrival from a position that may be wrong
        elif pose is not None:
            with self.flock:
                ex.seen(pose)
        st = ex.control(q, pose, held)  # 찾음 / 없음 / 다음 / 그만 / 몇 개 남았어: answered by the mission, no model
        if st is not None:
            self.ev("mission_control", scene=name, user=user, q=q, answer=st["answer"], pose=pose,
                    mission=st["mission"], held=held, sec=round(time.perf_counter() - t, 1))
            return {"answer": st["answer"], "trace": [], "route": None, "cited": [], "warning": None,
                    "goal_area": None, "sec": round(time.perf_counter() - t, 1), "pose_held": held,
                    "follow": {"goal": st.get("goal"), "route": st.get("route"),
                               "remaining_m": st.get("remaining_m"), "mission": st["mission"],
                               "say": st.get("say", [])}}
        team = self._team(name, user, q, pose, held)  # '다들 어디 있어?', 'B 어디야?', 'B한테 가자': by code
        if team is not None:
            self.ev("ask", scene=name, user=user, q=q, pose=pose, answer=team["answer"], tools=[], team=True,
                    follow=team["follow"] and team["follow"]["goal"], held=held, sec=round(time.perf_counter() - t, 1))
            return {"trace": [], "route": team["follow"] and team["follow"]["route"], "cited": [], "warning": None,
                    "goal_area": None, "pose_held": held, "sec": round(time.perf_counter() - t, 1), **team}
        rally0 = getattr(idx, "rally_at", None)
        with self.lock:
            if held and POSE_Q.search(q):  # needs the position: said by code, no model (it would guess without one)
                ans, trace = HOLD_ASK, []
            elif name in self.agent:
                here = m.order[m.i] if isinstance(m, ReconMission) and m.state == "confirm" else None  # '여기' = this area
                ans, trace = self.agent[name].ask(q, pose=pose, history=history, here_area=here)
            else:
                idx.pose = pose
                ans, trace = "(모델 없이 실행 중: 도구 결과만 보여줍니다)", self._tools_only(idx, q)
            route = None
            for tr in reversed(trace):
                if tr["tool"] in ("guide_me", "route", "guide_to"):
                    route = self.route_points(idx, tr["tool"], tr["args"], tr["result"])
                    if route:
                        break
        goal_area = next((tr["result"]["goal_area"]["area"] for tr in reversed(trace)
                          if isinstance(tr.get("result"), dict) and isinstance(tr["result"].get("goal_area"), dict)), None)
        warn = next((tr["result"]["warning"] for tr in trace
                     if isinstance(tr.get("result"), dict) and tr["result"].get("warning")), None)
        if held and POSE_Q.search(q):
            self.ev("pose_held", scene=name, user=user, q=q, why=held)
        command = self._propose(name, user, trace)
        if command is not None and command["status"] != "ok":
            ans = f"{command['reason']}. 재집결 지점은 그대로입니다." + (
                f" 지금 재집결 지점은 {idx.rally_at['name']}입니다." if getattr(idx, "rally_at", None) else "")
        if getattr(idx, "rally_at", None) != rally0:
            with self.flock:
                self._rally_changed(name, user)
        cited = [x for x in dict.fromkeys(re.findall(r"O\d+", ans)) if x in idx.obj]
        follow = ex.start(trace, pose)  # no pose (held): no guidance starts
        self.ev("ask", scene=name, user=user, q=q, pose=pose, history=len(history or []), answer=ans,
                tools=compact_trace(trace), follow=follow and follow["goal"], held=held,
                sec=round(time.perf_counter() - t, 1))
        return {"answer": ans, "trace": trace, "route": route, "cited": cited, "warning": warn, "goal_area": goal_area,
                "follow": follow, "pose_held": held, "command": command, "sec": round(time.perf_counter() - t, 1)}

    def _propose(self, name, user, trace):
        """A command the model proposed (2.1): the rally tool's 'set' is checked by the team side (the leader's; map
        version) and applied only when confirmed. The CommandResult, or None when there was none."""
        for tr in trace:
            r = tr.get("result")
            if tr["tool"] != "rally" or not isinstance(r, dict) or "proposal" not in r:
                continue
            g = r["proposal"]["goal"]
            idx = self.idx[name]
            anchor = self._anchor(idx, g)
            res = self._teamsvc().command(self._tok(user), None, name, "rally_set",
                                          {"name": g["name"], "area_id": g["ref"] if g["kind"] == "area" else None,
                                           "anchor": anchor}, map_version=self.team.map_versions.get(name))
            if res["status"] == "ok":
                apply_rally(idx, r)
            self.ev("command", scene=name, user=user, command="rally_set", name=g["name"], result=res)
            return res
        return None

    @staticmethod
    def _anchor(idx, g):
        """A point of the goal to compare across map versions (6.5: by area and point, not by name)."""
        if g["kind"] == "area":
            ps = idx.s.areas[g["ref"]].get("places", [])
            c = np.mean([idx.place[p].center[:2] for p in ps if p in idx.place], axis=0) if ps else None
            return None if c is None else [round(float(v), 2) for v in c]
        o = idx.obj.get(g.get("ref"))
        return None if o is None else [round(float(v), 2) for v in o.center[:2]]

    def command(self, name, user, req):
        """POST /api/command: a command proposed by a page or device, confirmed by the team side. rally_set takes the
        place by name ('로비', an area or a label) and, when confirmed, becomes everyone's rally point."""
        kind, args = str(req.get("kind")), dict(req.get("args") or {})
        if kind == "rally_set":
            from vlmbaseline.spatial.mission import _rally_goal
            idx = self.idx[name]
            try:
                g = _rally_goal(idx, args.get("point") or args.get("name"))
            except (KeyError, ValueError) as e:
                return {"status": "rejected", "reason": f"그런 곳을 찾지 못했습니다: {e}"}
            args = {"name": g["name"], "area_id": g["ref"] if g["kind"] == "area" else None, "anchor": self._anchor(idx, g)}
            res = self.team.command(self._tok(user), req.get("req_id"), name, kind, args, req.get("map_version"),
                                    req.get("expected_revision"))
            if res["status"] == "ok" and not res.get("resent") and getattr(idx, "rally_at", None) != g:
                idx.rally_at = g
                with self.flock:
                    self._rally_changed(name, user)
        elif kind == "block_clear":
            idx, bid = self.idx[name], str(args.get("block_id"))
            if bid not in idx.blocks.records:
                return {"status": "rejected", "reason": f"없는 막힘 번호입니다: {bid}"}
            res = self.team.command(self._tok(user), req.get("req_id"), name, kind, {"block_id": bid},
                                    req.get("map_version"), req.get("expected_revision"))
            if res["status"] == "ok" and idx.blocks.records[bid]["status"] != "cleared":
                with self.flock:
                    rec = idx.blocks.clear(bid, by=user)
                    sh = self.shared[name]
                    for b in sh.blocks:
                        if b.get("block_id") == bid:
                            b["status"] = "cleared"
                    sh.add("block_cleared", user, block_id=bid, revision=rec["revision"])
                    for k in {k for k in list(self.follow) + list(self.live) if k[0] == name}:
                        self.ex[k].say([f"{user}님이 막혔던 곳({bid})이 열렸다고 알렸습니다."], "shared")
        else:
            res = self.team.command(self._tok(user), req.get("req_id"), name, kind, args, req.get("map_version"),
                                    req.get("expected_revision"))
        self.ev("command", scene=name, user=user, command=kind, args=args, result=res)
        return res

    # ------------------------------------------------------------ devices (stage 3: the executor runs on the device)
    def sync(self, name, user, req):
        """POST /api/sync (design 7): a device sends what it queued (each item once, by req_id: a resent queue changes
        nothing) and its position and target now; it gets back the server time, its assignments, the blocks and the
        rally point of the map, and the shared events since after_seq. Items, in order:
          report  {event_id, target_id, result, assignment_id, assignment_revision, mission_id, text, t_obs}
          assign  {mission_id, kind, target_id}
          renew   {assignment_id, expected_revision}
          block   a block record (spatial/tools.py Blocks) the device's user reported
          shared  {kind, data}: an event of the device's executor (checked, area, note, mission)"""
        team, idx, sh = self._teamsvc(), self.idx[name], self.shared[name]
        tok = req.get("token") or self._tok(user)
        team.heartbeat(tok)
        if req.get("active_map"):
            team.set_active_map(tok, name, str(req["active_map"]), req.get("device_gen"))
        out = []
        for it in list(req.get("items") or [])[:200]:
            rid, kind, b = it.get("req_id"), it.get("kind"), dict(it.get("body") or {})
            try:
                if kind == "report":
                    r = team.report(tok, rid, b.get("event_id"), b.get("target_id"), name, b.get("result"),
                                    b.get("assignment_id"), b.get("assignment_revision"), b.get("mission_id"),
                                    b.get("map_version"), b.get("t_obs"), str(b.get("text", ""))[:500],
                                    req.get("device_gen"))
                elif kind == "assign":
                    r = team.assign(tok, rid, user, b.get("mission_id"), b.get("kind"), b.get("target_id"), name)
                elif kind == "renew":
                    r = team.renew(tok, rid, b.get("assignment_id"), b.get("expected_revision"))
                elif kind in ("block", "shared"):
                    with team.store.once(rid, {"kind": kind, **b}) as o:
                        if not o.done:
                            o.response = self._device_event(name, user, kind, b)
                    r = o.response
                else:
                    r = {"status": "rejected", "reason": f"unknown item: {kind}"}
            except (KeyError, ValueError, TypeError) as e:
                r = {"status": "rejected", "reason": f"{type(e).__name__}: {e}"}
            out.append({"req_id": rid, **r})
        with self.flock:
            if isinstance(req.get("user_state"), dict):  # the position the device trusts now, for the others
                rec, old = dict(req["user_state"], t=round(time.time(), 2)), sh.users.get(user)
                sh.users[user] = rec
                if old is None or old.get("area") != rec.get("area"):
                    sh.add("user", user, area=rec.get("area"), area_name=rec.get("area_name"), pose=rec.get("pose"))
            tgt = req.get("target")
            if tgt:
                sh.targets[user] = tuple(tgt)
            else:
                sh.targets.pop(user, None)
        g = getattr(idx, "rally_at", None)
        cur = team.current_map(name)
        return {"status": "ok", "server_now": round(team.now(), 3), "map_version": sh.version, "results": out,
                "map_current": {"map_version": sh.version, "activation_id": cur and cur["activation_id"]},
                "assignments": team.assignments(owner=user, scene=name),
                "blocks": list(idx.blocks.records.values()),
                "rally": g and {**g, "by": (sh.rally or {}).get("by")},
                "shared": sh.since(int(req.get("after_seq") or 0))}

    def _device_event(self, name, user, kind, b):
        """One block or shared event from a device, applied (once: the caller holds the request)."""
        idx, sh = self.idx[name], self.shared[name]
        with self.flock:
            if kind == "shared":
                e = sh.apply(str(b["kind"]), user, dict(b.get("data") or {}))
                return {"status": "ok", "seq": e["seq"]}
            new = b["block_id"] not in idx.blocks.records
            take_block(idx, dict(b, reporter=user, status=b.get("status", "active")), sh.version)  # by segment if
            rec = idx.blocks.records[b["block_id"]]  # reported on another version (a device not switched yet)
            if new and rec["status"] == "active":
                blk = {"xy": rec["xy"], "places": rec["places"], "by": user, "t": round(time.time(), 2),
                       "block_id": rec["block_id"], "status": "active"}
                sh.blocks.append(blk)
                sh.add("block", user, xy=rec["xy"], places=len(rec["places"]), block_id=rec["block_id"])
                for (n, u), e in list(self._exs().items()):
                    if n == name and u != user:
                        e.on_block(blk)
            return {"status": "ok", "block_id": rec["block_id"], "new": new}

    # ------------------------------------------------------------ map versions (stage 4: 4.2, 6.8, 6.14)
    # ------------------------------------------------------------ persistent object ids and people's decisions (6.2)
    def ids(self):
        """The identities of the packages this server has seen (identity.json), loaded when first asked for."""
        from vlmbaseline.maps.identity import Identities
        if getattr(self, "_ids", None) is None:
            self._ids = Identities()
        return self._ids

    def _ident(self, ver):
        i = self.ids()
        if ver not in i.v and getattr(self, "maps", None):
            f = Path(self.maps) / str(ver) / "identity.json"
            if re.fullmatch(r"[\w.\-]+", str(ver)) and f.exists():
                i.add(json.loads(f.read_text()))
        return ver in i.v

    def _translate(self, scene, map_version, target_id):
        """The objects of the scene's current version a target named on map_version means ([] gone, several split)."""
        cur = self.shared[scene].version if scene in getattr(self, "shared", {}) else None
        if cur is None or not (self._ident(map_version) and self._ident(cur)):
            return [target_id]  # no identities: taken as named
        return self.ids().resolve(map_version, target_id, cur)

    def resolve_ref(self, scene, ref, map_version):
        """GET /api/objects/resolve: what an object named on map_version is now: {'objects': [...], 'state'}."""
        cand = self._translate(scene, map_version, ref)
        idx = self.idx[scene]
        objs = [idx._brief(idx.obj[c]) for c in cand if c in idx.obj]
        return {"ref": ref, "map_version": map_version, "now": self.shared[scene].version, "objects": objs,
                "deleted": [c for c in cand if c not in idx.obj],  # parts a person decided are not things
                "state": "gone" if not objs else "one" if len(objs) == 1 else "candidates"}

    def review(self, scene, user, req):
        """POST /api/reviews {symbol, scope, value, evidence_xy, evidence_ids}: a leader's decision on an object of
        the current version, kept with its persistent id and applied now (reviews.py)."""
        from vlmbaseline.maps.reviews import SCOPES, apply
        team = self._teamsvc()
        u = team.store.one("SELECT role FROM users WHERE name=?", (user,))
        if team.team_code is not None and (u is None or u["role"] != "leader"):
            return {"status": "rejected", "reason": "물체 결정은 지휘자만 할 수 있습니다"}
        sym, scope = str(req.get("symbol", "")).upper(), req.get("scope")
        idx, ver = self.idx[scene], self.shared[scene].version
        if scope not in SCOPES or sym not in idx.obj:
            return {"status": "rejected", "reason": f"scope {SCOPES}, 이 판의 물체 기호가 필요합니다"}
        pid = self.ids().pid(ver, sym) if self._ident(ver) else None
        ev = req.get("evidence_xy")
        with team.store.tx() as db:
            cur = db.execute("INSERT INTO review_decisions (scene, subject_id, symbol, map_version, scope, value, "
                             "evidence_ids, evidence_xy, reviewer, t) VALUES (?,?,?,?,?,?,?,?,?,?)",
                             (scene, pid, sym, ver, scope, json.dumps(req.get("value")),
                              json.dumps(req.get("evidence_ids") or []), json.dumps(ev), user, time.time()))
            did = cur.lastrowid
            team.store.add_event(db, "review", user, scene, ver, decision_id=did, symbol=sym, subject_id=pid,
                                 scope=scope, value=req.get("value"))
        with self.lock, self.flock:
            apply(idx, sym, scope, req.get("value"))
        return {"status": "ok", "decision_id": did, "subject_id": pid}

    def reviews(self, scene):
        rows = self._teamsvc().store.all("SELECT * FROM review_decisions WHERE scene=? ORDER BY decision_id", (scene,))
        return [dict(r, value=json.loads(r["value"]), evidence_ids=json.loads(r["evidence_ids"]),
                     evidence_xy=json.loads(r["evidence_xy"])) for r in rows]

    # ------------------------------------------------------------ a candidate's objects check (stage 9, maps/objects.py)
    def _pkg(self, ver):
        ver = str(ver or "")
        return Path(self.maps) / ver if self.maps and re.fullmatch(r"[\w.\-]+", ver) and \
            (Path(self.maps) / ver / "manifest.json").is_file() else None

    @staticmethod
    def _asked(d):
        """A package's objects left to a person: new ones ('pending') and base ones maybe gone ('gone', stage 12)."""
        if d is None or not (d / "objects_check.json").exists():
            return []
        return [r for r in json.loads((d / "objects_check.json").read_text())["objects"] if r["result"] in ASK]

    @staticmethod
    def _same(rec, row):
        """Is a saved decision about this row? Same kind (a new object and a base one may share a number) and its
        symbol, or the earlier fusion's symbol the row was decided as."""
        return (rec.get("kind") or "pending") == row["result"] and rec["symbol"] in (row["symbol"], row.get("decided_as"))

    def unapplied(self, ver):
        """The objects whose saved decision (<maps>/checks/<ver>.json) the package was not built with."""
        rows = self._asked(self._pkg(ver))
        if not rows:
            return []
        out = []
        for rec in self._saved_checks(ver):
            row = next((r for r in rows if self._same(rec, r)), None)
            want = "remove" if rec["decision"] == "remove" else {"label": rec["label"]} if rec.get("label") else "keep"
            if row is None or row.get("decision") != want:
                out.append(rec["symbol"])
        return out

    def undecided(self, ver):
        """The objects left to a person on which nobody decided: none in the package, none saved (stage 12: a click
        that never reached the server must not let a version out without the object)."""
        saved = self._saved_checks(ver)
        return [r["symbol"] for r in self._asked(self._pkg(ver))
                if r.get("decision") is None and not any(self._same(rec, r) for rec in saved)]

    # ------------------------------------------------------------ the after-mission flow, run from /check (stage 10)
    def _runs(self):
        if getattr(self, "_flow", None) is None:  # (a Demo made without __init__: tests)
            self._flow = {}
        return self._flow

    def _flow_cfg(self, scene, ver):
        """The flow configuration (in --flows) that makes candidate ver of scene, or None."""
        if not getattr(self, "flows", None) or not re.fullmatch(r"[\w.\-]+", str(ver or "")):
            return None
        for f in sorted(Path(self.flows).glob("*.json")):
            try:
                c = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(c, dict) and c.get("candidate") == ver and c.get("scene", scene) == scene and "work" in c:
                return f, c
        return None

    def _flow_busy(self, ver):
        if self._remote():
            return self.flowjobs().busy(ver)
        r = self._runs().get(ver)
        if r is not None and r["proc"].poll() is None:
            return True
        found = None
        for sc in self.idx:
            found = found or self._flow_cfg(sc, ver)
        if found is None:
            return False
        from vlmbaseline.maps.pipeline import Pipeline
        return Pipeline(found[1]).busy()  # a run started on the command line

    @staticmethod
    def _flow_steps(c, st):
        from vlmbaseline.maps.pipeline import progress
        return progress(c, st)

    def flow_get(self, scene, ver):
        """GET /api/maps/flow?scene=&candidate=: the flow that makes this candidate: its steps (pipeline.json), whether
        it runs, who started it, the end of its log."""
        if self._remote():
            st = self.flowjobs().status(scene, ver)
            if not st["exists"]:
                return {"status": "ok", "exists": False}
            return {"status": "ok", **st,
                    "published": (Path(self.maps) / "published" / ver).exists(),
                    "unapplied": self.unapplied(ver), "undecided": self.undecided(ver)}
        found = self._flow_cfg(scene, ver)
        if found is None:
            return {"status": "ok", "exists": False}
        f, c = found
        try:
            st = json.loads((Path(c["work"]) / "pipeline.json").read_text())
        except (OSError, ValueError):
            st = {"steps": {}}
        r = self._runs().get(ver)
        if r is None:  # started before this server (re)started
            try:
                r = json.loads((Path(c["work"]) / "flow_run.json").read_text())
                r = r if r.get("candidate") == ver else None
            except (OSError, ValueError):
                r = None
        tail = []
        if r is not None and Path(r["log"]).exists():
            tail = Path(r["log"]).read_text(errors="replace").splitlines()[-12:]
        running = self._flow_busy(ver)
        failed = [x["name"] for x in self._flow_steps(c, st) if x["state"] in ("failed", "stopped")]
        ex = r["proc"].poll() if r and "proc" in r else (None if running or not r else int(bool(failed)))
        return {"status": "ok", "exists": True, "cfg": f.name, "running": running,
                "started_by": r and r["by"], "started_t": r and r["t0"], "exit": ex,
                "steps": self._flow_steps(c, st),
                "published": (Path(self.maps) / "published" / ver).exists() if self.maps else False,
                "unapplied": self.unapplied(ver), "undecided": self.undecided(ver), "log": tail}

    def flow_run(self, scene, user, req):
        """POST /api/maps/flow {candidate}: the leader runs the after-mission flow of a candidate again (after deciding
        on its objects): `python -m vlmbaseline.maps.pipeline run <cfg>` here, its log under <work>/logs/. Not for a
        version published already, not while it runs."""
        import subprocess
        import sys
        team = self._teamsvc()
        u = team.store.one("SELECT role FROM users WHERE name=?", (user,))
        if team.team_code is not None and (u is None or u["role"] != "leader"):
            return {"status": "rejected", "reason": "흐름은 지휘자만 시작할 수 있습니다"}
        ver = str(req.get("candidate") or "")
        if self.maps and (Path(self.maps) / "published" / ver).exists():
            return {"status": "rejected", "reason": "이미 발행한 판입니다: 새 판 이름의 흐름으로 만듭니다"}
        if self._remote():
            r = self.flowjobs().start(scene, ver, user)
            if r["status"] == "ok":
                self.ev("flow_started", scene=scene, user=user, candidate=ver, worker=r["worker"])
            return r
        found = self._flow_cfg(scene, ver)
        if found is None:
            return {"status": "rejected", "reason": f"이 판을 만드는 흐름 설정이 없습니다(--flows): {ver}"}
        if not hasattr(self, "_flow_lock"):
            self._flow_lock = threading.Lock()
        with self._flow_lock:
            if self._flow_busy(ver):
                return {"status": "rejected", "reason": "이 판의 흐름이 이미 돌고 있습니다"}
            f, c = found
            log = Path(c["work"]) / "logs" / f"flow_{time.strftime('%Y%m%d_%H%M%S')}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = open(log, "w")
            proc = subprocess.Popen([sys.executable, "-m", "vlmbaseline.maps.pipeline", "run", str(f)],
                                    cwd=Path(__file__).resolve().parents[2], stdout=fh, stderr=subprocess.STDOUT)
            fh.close()
            self._runs()[ver] = {"proc": proc, "by": user, "t0": round(time.time(), 1), "log": str(log)}
            # kept with the work too: a restarted server still says who started the run and where its log is
            (Path(c["work"]) / "flow_run.json").write_text(json.dumps(
                {"candidate": ver, "by": user, "t0": self._runs()[ver]["t0"], "log": str(log), "pid": proc.pid},
                ensure_ascii=False))
        self.ev("flow_started", scene=scene, user=user, candidate=ver, cfg=f.name)

        def wait():
            rc = proc.wait()
            self.ev("flow_done", scene=scene, user=user, candidate=ver, exit=rc)
        threading.Thread(target=wait, daemon=True).start()
        return {"status": "ok", "candidate": ver, "log": log.name}

    def flow_stop(self, scene, user, req):
        """POST /api/maps/flow/stop {candidate}: the leader stops the running flow of a candidate. The flow ends its
        step (in the container too), records it 'stopped' and stops the container if it started it; the next run
        starts again at that step."""
        import signal
        team = self._teamsvc()
        u = team.store.one("SELECT role FROM users WHERE name=?", (user,))
        if team.team_code is not None and (u is None or u["role"] != "leader"):
            return {"status": "rejected", "reason": "흐름은 지휘자만 멈출 수 있습니다"}
        ver = str(req.get("candidate") or "")
        if self._remote():
            r = self.flowjobs().stop(ver)
            if r["status"] == "ok":
                self.ev("flow_stop", scene=scene, user=user, candidate=ver)
            return r
        found = self._flow_cfg(scene, ver)
        if found is None or not self._flow_busy(ver):
            return {"status": "rejected", "reason": "이 판의 흐름은 돌고 있지 않습니다"}
        r = self._runs().get(ver)
        pid = r["proc"].pid if r else None
        if pid is None:  # started before this server (re)started, or on the command line
            try:
                pid = int(json.loads((Path(found[1]["work"]) / "flow_run.json").read_text()).get("pid"))
            except (OSError, ValueError, TypeError):
                pid = None
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode() if pid else ""
        except OSError:
            cmd = ""
        if "vlmbaseline.maps.pipeline" not in cmd or str(found[0]) not in cmd:
            return {"status": "rejected", "reason": "이 흐름은 여기서 시작하지 않아 멈출 수 없습니다(명령줄에서 멈춥니다)"}
        os.kill(pid, signal.SIGTERM)
        self.ev("flow_stop", scene=scene, user=user, candidate=ver)
        return {"status": "ok", "candidate": ver}

    def _mark_published(self, ver, t=None):
        """<maps>/published/<version>: a version once published is never built again under its name (the
        after-mission flow refuses to, maps/pipeline.py): devices may hold it as it was. It holds when the version
        was last published (the work-folder cleaning keeps the newest's folder; not the file's time, which a
        restart would otherwise change)."""
        f = Path(self.maps) / "published" / str(ver)
        f.parent.mkdir(parents=True, exist_ok=True)
        text = repr(float(t if t is not None else time.time()))
        if not f.exists() or f.read_text().strip() != text:
            f.write_text(text)

    def _saved_checks(self, ver):
        """What the leader decided on a candidate's pending objects, kept for the next run of the after-mission flow
        (maps/pipeline.py reads <maps>/checks/<version>.json): one record per object, the latest."""
        f = Path(self.maps) / "checks" / f"{ver}.json"
        return json.loads(f.read_text())["decisions"] if f.exists() else []

    def map_versions_list(self, scene):
        """GET /api/maps/versions?scene=: the packages, newest first, with their gate and objects check, and which
        one is published."""
        if not self.maps:
            return {"versions": [], "current": None}
        team = self._teamsvc()
        cur = team.current_map(scene)
        pub = {r["map_version"] for r in team.store.all("SELECT DISTINCT map_version FROM publication WHERE scene=?",
                                                         (scene,))}
        out = []
        for d in sorted(Path(self.maps).iterdir(), key=lambda d: -d.stat().st_mtime):
            if not (d / "manifest.json").is_file():
                continue
            man = json.loads((d / "manifest.json").read_text())
            g = json.loads((d / "gate.json").read_text()) if (d / "gate.json").exists() else None
            oc = json.loads((d / "objects_check.json").read_text()) if (d / "objects_check.json").exists() else None
            out.append({"map_version": d.name, "base": man.get("base"), "created": man.get("created"),
                        "published": d.name in pub, "current": bool(cur and cur["map_version"] == d.name),
                        "gate": g and {"ok": g.get("ok"), "checks": [{k: c.get(k) for k in ("check", "level", "ok")}
                                                                     for c in g.get("checks", [])]},
                        "check": oc and oc["counts"], "saved_checks": len(self._saved_checks(d.name))})
        have = {v["map_version"] for v in out}
        if self._remote():  # candidates a worker's flow makes, not here yet
            for c in self.flowjobs().flows(scene):
                if c["candidate"] not in have:
                    out.insert(0, {"map_version": c["candidate"], "base": c.get("base"), "created": None,
                                   "published": False, "current": False, "gate": None, "check": None,
                                   "saved_checks": len(self._saved_checks(c["candidate"])), "unbuilt": True})
        elif getattr(self, "flows", None):  # candidates a flow makes, not built yet
            for f in sorted(Path(self.flows).glob("*.json")):
                try:
                    c = json.loads(f.read_text())
                except (OSError, ValueError):
                    continue
                if isinstance(c, dict) and c.get("candidate") and c.get("scene", scene) == scene and \
                        c["candidate"] not in have and "work" in c:
                    out.insert(0, {"map_version": c["candidate"], "base": c.get("base"), "created": None,
                                   "published": False, "current": False, "gate": None, "check": None,
                                   "saved_checks": len(self._saved_checks(c["candidate"])), "unbuilt": True})
        return {"versions": out, "current": cur and cur["map_version"]}

    def checks_get(self, scene, ver):
        """GET /api/maps/checks?scene=&map_version=: the candidate's objects left to a person (with a picture), what
        its build applied, and what was decided since (applied when the flow runs again)."""
        d = self._pkg(ver)
        if d is None or not (d / "objects_check.json").exists():
            return {"status": "rejected", "reason": f"물체 확인 기록이 없는 판입니다: {ver}"}
        oc = json.loads((d / "objects_check.json").read_text())
        saved = self._saved_checks(ver)
        try:  # a VLM's suggestions (maps/suggest.py), if the flow made them
            sug = json.loads((d / "check_views/suggest.json").read_text()).get("objects") or {}
        except (OSError, ValueError):
            sug = {}
        rows = []
        for r in self._asked(d):
            sv = next((x for x in saved if self._same(x, r)), None)
            v = d / "check_views" / (r["symbol"] + ("_gone" if r["result"] == "gone" else ""))
            rows.append({k: r.get(k) for k in ("symbol", "label", "source", "xy", "size", "n_obs", "top3", "hint",
                                               "decision", "decided_as", "decided_by", "result", "looked", "through")}
                        | {"saved": sv and {k: sv.get(k) for k in ("decision", "label", "by", "t")},
                           "view": v.with_suffix(".jpg").exists(),
                           "before": Path(f"{v}.before.jpg").exists(),
                           "suggest": sug.get(r["symbol"]) if r["result"] == "pending" else None})
        published = self._teamsvc().store.one("SELECT 1 FROM publication WHERE scene=? AND map_version=?", (scene, ver))
        return {"status": "ok", "map_version": ver, "counts": oc["counts"], "objects": rows,
                "unmatched": oc.get("unmatched", []), "published": bool(published)}

    def check(self, scene, user, req):
        """Every decision the server is sent, taken or refused, is kept in check_log with the page and the request it
        came from (stage 13): a decision missing later is found as never sent, sent and refused, or saved and lost.
        A request sent again (the page's resend, the same req_id) once taken is answered as before, not saved
        twice."""
        team = self._teamsvc()
        rid, page = str(req.get("req_id") or "")[:40] or None, str(req.get("page") or "")[:40] or None
        done = rid and team.store.one("SELECT 1 FROM check_log WHERE req_id=? AND status='ok'", (rid,))
        if done:
            return {"status": "ok", "symbol": str(req.get("symbol") or "").upper(), "decision": req.get("decision"),
                    "again": True, "req_id": rid}
        r = self._check(scene, user, req)
        with team.store.tx() as db:
            db.execute("INSERT INTO check_log (t, scene, map_version, symbol, kind, decision, label, user, page, req_id, "
                       "status, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                       (time.time(), scene, str(req.get("map_version") or ""), str(req.get("symbol") or "").upper(),
                        str(req.get("kind") or "pending"), str(req.get("decision") or ""),
                        (str(req.get("label") or "")[:60] or None), user, page, rid, r["status"], r.get("reason")))
        return dict(r, req_id=rid)

    def check_log(self, scene, ver, limit=300):
        """GET /api/maps/check_log?scene=&map_version=: what the server was sent for a version, newest first."""
        rows = self._teamsvc().store.all("SELECT t, symbol, kind, decision, label, user, page, req_id, status, reason FROM check_log "
                              "WHERE scene=? AND map_version=? ORDER BY id DESC LIMIT ?", (scene, str(ver or ""), limit))
        return {"status": "ok", "log": [dict(r) for r in rows]}

    def _check(self, scene, user, req):
        """POST /api/maps/checks {map_version, symbol, decision: keep | remove | undo, label}: the leader's decision on
        a pending object of a candidate not yet published. Kept as a record of what the object is (place, size, look),
        so it still finds the object when the next run fuses and numbers them anew (maps/objects.py)."""
        team = self._teamsvc()
        u = team.store.one("SELECT role FROM users WHERE name=?", (user,))
        if team.team_code is not None and (u is None or u["role"] != "leader"):
            return {"status": "rejected", "reason": "물체 확인은 지휘자만 할 수 있습니다"}
        ver, sym = str(req.get("map_version") or ""), str(req.get("symbol") or "").upper()
        dec, label = req.get("decision"), (str(req.get("label") or "").strip()[:60] or None)
        d = self._pkg(ver)
        if d is None or not (d / "objects_check.json").exists():
            return {"status": "rejected", "reason": f"물체 확인 기록이 없는 판입니다: {ver}"}
        if team.store.one("SELECT 1 FROM publication WHERE scene=? AND map_version=?", (scene, ver)):
            return {"status": "rejected", "reason": "이미 발행한 판입니다: 물체 결정은 다음 판에서 합니다"}
        if dec not in ("keep", "remove", "undo"):
            return {"status": "rejected", "reason": "decision은 keep, remove, undo 중 하나입니다"}
        kind = "gone" if req.get("kind") == "gone" else "pending"
        row = next((r for r in self._asked(d) if r["result"] == kind and r["symbol"] == sym), None)
        if row is None:
            return {"status": "rejected", "reason": f"이 판에서 확인을 기다리는 물체가 아닙니다: {sym}"}
        if kind == "gone":
            label = None
        if not hasattr(self, "_check_lock"):
            self._check_lock = threading.Lock()
        with self._check_lock:
            recs = [r for r in self._saved_checks(ver) if not self._same(r, row)]
            if dec != "undo":
                recs.append({"symbol": sym, "decision": dec, "label": label if dec == "keep" else None,
                             "orig_label": row["label"], "center": row["center"], "size": row["size"],
                             "emb": row.get("emb"), "by": user, "t": round(time.time(), 1)}
                            | ({"kind": "gone"} if kind == "gone" else {}))
            f = Path(self.maps) / "checks" / f"{ver}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"map_version": ver, "decisions": recs}, ensure_ascii=False))
            tmp.replace(f)
            with team.store.tx() as db:
                db.execute("INSERT INTO object_checks (scene, map_version, symbol, decision, label, by, t) "
                           "VALUES (?,?,?,?,?,?,?)", (scene, ver, sym, dec, label, user, time.time()))
                team.store.add_event(db, "object_check", user, scene, ver, symbol=sym, decision=dec, label=label)
        return {"status": "ok", "symbol": sym, "decision": dec, "saved": len(recs)}

    def publish(self, name, user, req):
        """POST /api/maps/publish {map_version} or /api/maps/rollback {to}: the leader makes a verified package the
        scene's current version (a roll back is a new activation of an earlier one). Blocks are carried over by their
        segment, including those added meanwhile; the users' guidance stops and they are told."""
        if not self.maps:
            return {"status": "rejected", "reason": "이 서버는 지도 판을 관리하지 않습니다(--maps)"}
        kind = "rollback" if req.get("to") else "publish"
        ver = str(req.get("to") or req.get("map_version") or "")
        d = Path(self.maps) / ver
        if not re.fullmatch(r"[\w.\-]+", ver) or not d.is_dir():
            return {"status": "rejected", "reason": f"없는 판입니다: {ver}"}
        team = self._teamsvc()
        if kind == "rollback" and not team.store.one("SELECT 1 FROM publication WHERE scene=? AND map_version=?",
                                                     (name, ver)):
            return {"status": "rejected", "reason": f"발행한 적이 없는 판으로는 되돌릴 수 없습니다: {ver}"}
        bad = verify(d)
        if bad:
            self.ev("map_refused", scene=name, user=user, map_version=ver, problems=bad[:5])
            return {"status": "rejected", "reason": "판 꾸러미가 맞지 않습니다", "problems": bad[:5]}
        forced = None
        if kind == "publish":  # the checks before publishing (6.14); a roll back goes to a version published before
            from vlmbaseline.maps.gate import valid
            if self._flow_busy(ver):
                return {"status": "rejected", "reason": "이 판을 만드는 흐름이 돌고 있습니다: 끝난 뒤 발행합니다"}
            g = valid(d)
            failed = (g or {}).get("failed") if g is not None else ["gate.json 없음 또는 다른 꾸러미의 것"]
            blocking = failed if g is None else [c["check"] for c in g["checks"] if c["level"] == "block" and not c["ok"]]
            if self.unapplied(ver):  # decisions saved on /check the package was not built with (stage 10)
                blocking = blocking + ["objects_unapplied"]
            if self.undecided(ver):  # objects nobody decided on (stage 12)
                blocking = blocking + ["objects_undecided"]
            if blocking:
                reason = str(req.get("force_reason") or "").strip()
                if not reason:
                    self.ev("map_refused", scene=name, user=user, map_version=ver, gate=blocking)
                    return {"status": "rejected", "reason": "검증 관문을 통과하지 못한 판입니다", "gate": blocking}
                forced = {"gate": blocking, "reason": reason[:300]}
        res = team.activate(self._tok(user), req.get("req_id"), name, ver, kind, req.get("expected_activation"),
                            bool(req.get("force")))
        if res["status"] == "ok" and forced:
            self.ev("map_forced", scene=name, user=user, map_version=ver, activation_id=res["activation_id"], **forced)
            res = dict(res, forced=forced)
        if res["status"] == "ok":
            self._mark_published(ver)
        if res["status"] == "ok" and self.shared[name].version != ver:
            res = dict(res, **self._switch(name, ver, user))
        return res

    def _switch(self, name, ver, user):
        """The scene's map becomes the package ver: a new index with the blocks and the rally point carried over, the
        model's tools on it, every executor stopped and moved to it."""
        from vlmbaseline.maps.carry import carry_areas, carry_checked
        from vlmbaseline.maps.reviews import apply as apply_review
        from vlmbaseline.maps.reviews import carry as carry_reviews
        new = open_index(Path(self.maps) / ver, getattr(self, "enc", None))
        sh = self.shared[name]
        old_ver = sh.version
        have_ids = self._ident(old_ver) and self._ident(ver)
        # people's decisions made since the package was built (the package's reviews.json has those before it)
        done = {d.get("decision_id") for ds in json.loads((Path(self.maps) / ver / "reviews.json").read_text())
                .get("applied", {}).values() for d in ds} if (Path(self.maps) / ver / "reviews.json").exists() else set()
        later = [d for d in self.reviews(name) if d["decision_id"] not in done] if have_ids else []
        rv = carry_reviews(self.ids(), later, ver, new.s) if later else {"applied": {}, "pending": []}
        with self.lock, self.flock:
            old = self.idx[name]
            carried = carry_blocks(old.blocks, new, ver)
            for sym, ds in rv["applied"].items():
                for d in ds:
                    apply_review(new, sym, d["scope"], d["value"])
            new.pending_reviews = list(getattr(new, "pending_reviews", [])) + rv["pending"]
            # search results through the identities, reconnaissance by the floor it covered (carry.py)
            if have_ids:
                checked, held = carry_checked(sh.checked, self.ids(), old_ver, ver)
            else:
                checked, held = {}, {s: [] for s in sh.checked}
            areas, partial = carry_areas(sh.areas_done, new)
            sh.checked, sh.areas_done = checked, areas
            g = getattr(old, "rally_at", None)
            if g and ((g["kind"] == "area" and g["ref"] in new.s.areas) or g.get("ref") in new.obj):
                new.rally_at = g
            self.idx[name] = new
            if name in self.agent:
                from vlmbaseline.spatial.agent import Agent
                a = self.agent[name]
                self.agent[name] = Agent(a.proc, a.model, new) if isinstance(a, Agent) else a
                if not isinstance(a, Agent) and hasattr(a, "idx"):
                    a.idx = new
            sh = self.shared[name]
            sh.version = ver
            sh.blocks = [{"xy": r["xy"], "places": r["places"], "by": r["reporter"], "t": r["t_obs"],
                          "block_id": b, "status": r["status"]} for b, r in new.blocks.records.items()]
            for (n, u), e in list(self._exs().items()):
                if n == name:
                    e.stop()
                    e.idx = new
                    e.say([f"지도가 새 판({ver})으로 바뀌었습니다. 안내가 필요하면 다시 말해 주세요."], "map")
            self._teamsvc().map_versions[name] = ver
        out = {"blocks": carried, "checked": {"carried": len(checked), "held": held},
               "areas": {"done": sorted(areas), "partial": partial},
               "reviews": {"applied": sum(len(v) for v in rv["applied"].values()), "pending": len(rv["pending"])}}
        self.ev("map_switch", scene=name, user=user, map_version=ver, **out)
        return out

    def answer(self, name, q, pose, history=None, user=ME):
        """POST /api/ask with device=true: the server's model answers a question a device's rules did not take; the
        device starts any guidance itself from the trace. A rally the model set is confirmed here as for a page."""
        idx, t = self.idx[name], time.perf_counter()
        with self.lock:
            if name in self.agent:
                ans, trace = self.agent[name].ask(q, pose=pose, history=history)
            else:
                idx.pose = pose
                ans, trace = "(모델 없이 실행 중: 도구 결과만 보여줍니다)", self._tools_only(idx, q)
        command = self._propose(name, user, trace)
        if command is not None and command["status"] != "ok":
            ans = f"{command['reason']}. 재집결 지점은 그대로입니다."
        elif command is not None:
            with self.flock:
                self._rally_changed(name, user)
        self.ev("ask", scene=name, user=user, q=q, pose=pose, answer=ans, tools=compact_trace(trace), device=True,
                sec=round(time.perf_counter() - t, 1))
        return {"answer": ans, "trace": trace, "command": command, "sec": round(time.perf_counter() - t, 1)}

    # ------------------------------------------------------------ guidance while walking
    def stop_follow(self, name, user=ME):
        e = self._exs().get((name, user))
        if e is not None:
            e.stop()

    def follow_update(self, name, pose, user=ME):
        e = self._exs().get((name, user))
        return e.update(pose) if e is not None else {"error": NO_FOLLOW}

    def _rally_changed(self, name, user):
        """The rally point was set by this user: shared, said to the others, their rally guidance re-planned."""
        idx, sh = self.idx[name], self.shared[name]
        g = idx.rally_at
        sh.rally = {"name": g["name"], "by": user, "t": round(time.time(), 2)}
        sh.add("rally", user, name=g["name"])
        users = set(sh.users) | {u for (n, u) in list(self.live) + list(self.follow) if n == name}
        for u2 in sorted(users - {user}):
            self._ex(name, u2).on_rally(user, g)

    def _team(self, name, user, q, pose, held):
        """Questions about the other users, answered by code from the shared positions; None when it is not one."""
        sh, idx = self.shared[name], self.idx[name]
        others = [u for u in sh.users if u != user]
        named = [u for u in others if u != ME and u in q]  # '나' is in too many sentences to be a name
        if not (TEAM_ALL.search(q) or (named and (WHERE.search(q) or GO_TO.search(q)))):
            return None
        if not others:
            return {"answer": "지금 이 지도에서 위치를 알려 온 다른 사용자가 없습니다.", "follow": None}
        if named and GO_TO.search(q):
            u = named[0]
            v = sh.users[u]
            if pose is None:
                return {"answer": HOLD_ASK if held else "내 위치를 몰라 안내할 수 없습니다. 지도에서 위치를 정해 주세요.",
                        "follow": None}
            if v["area"] is None:
                return {"answer": f"{u}님의 위치가 구역 밖이라 안내할 수 없습니다.", "follow": None}
            if idx.area_of.get(idx._pose_place(pose)) == v["area"]:
                return {"answer": f"{u}님과 같은 {v['area_name']}에 있습니다.", "follow": None}
            f = Follower(idx, area=v["area"])
            with self.flock:
                try:
                    st = f.start(pose)
                except ValueError:  # blocks cut the way off (spatial/tools.py Blocks)
                    return {"answer": f"{u}님이 있는 {v['area_name']}까지 막힌 곳 때문에 갈 수 있는 길이 없습니다.",
                            "follow": None}
                self._ex(name, user).take(f)
            age = time.time() - v["t"]
            ans = f"{u}님이 있는 {josa(v['area_name'], ('으로', '로'))} 안내합니다. 걷는 거리는 약 {round(st['remaining_m']):g} m입니다."
            if age > 30:
                ans += f" {u}님의 위치는 {self._ago(age)} 것입니다."
            self.ev("follow_start", scene=name, user=user, goal=f.name, remaining_m=st["remaining_m"], pose=pose,
                    to_user=u)
            return {"answer": ans, "follow": {"goal": f.name, "route": st["route"], "remaining_m": st["remaining_m"],
                                              "mission": None}}
        lines = [self._where(idx, u, sh.users[u], pose) for u in (named or others)]
        return {"answer": " ".join(lines), "follow": None}

    @staticmethod
    def _ago(age):
        return f"{int(age)}초 전" if age < 120 else f"{int(age // 60)}분 전"

    def _where(self, idx, u, v, pose):
        age = time.time() - v["t"]
        where = v["area_name"] or "구역 밖"
        txt = f"{u}님은 {where}에 있습니다"
        if pose is not None and v["area"] is not None:
            d, _ = idx._dijkstra(idx._pose_place(pose))
            w = d.get(idx._pose_place(v["pose"]))
            if w is not None:
                txt += f"(여기서 걸어서 약 {max(1, round(w)):g} m)"
        txt += "."
        if v.get("mission"):
            txt += f" {v['mission']} 중입니다."
        if age > 10:
            txt += f" {self._ago(age)} 위치입니다."
        return txt

    # ------------------------------------------------------------ live pose (mapping pipeline)
    def ev(self, kind, **kw):
        if self.log is not None:
            try:
                self.log.add(kind, **kw)
            except OSError as e:  # a full disk must not stop the guidance
                print("log:", e, flush=True)

    def live_post(self, rec):
        """A pose from live/bridge.py, for the user's executor."""
        return self._ex(rec["scene"], self.who(rec)).live_post(rec)

    def mark(self, name, label, user=ME):
        """The walker stands on a floor mark (tape) and presses the page's button: keep the live pose there, so the
        report can compare visits of the same mark (live/walk_report.py)."""
        lv = self.live.get((name, user)) or {}
        age = round(time.time() - lv["t"], 1) if "t" in lv else None
        state = None if age is None else "lost" if age > LIVE_STALE_S else \
            "searching" if not lv.get("localized") else f"uncertain:{lv.get('why')}" if lv.get("uncertain") else "ok"
        rec = {"label": label, "pose": lv.get("pose"), "state": state, "age_s": age}
        self.ev("mark", scene=name, user=user, **rec)
        return rec

    def live_get(self, name, after=0, user=ME):
        e = self._exs().get((name, user))
        return e.live_get(after) if e is not None else {"live": False}

    def shared_get(self, name, after=0):
        with self.flock:
            return self.shared[name].since(after)

    @staticmethod
    def _tools_only(idx, q):
        res = idx.around_me() if idx.pose is not None else idx.search(q)
        return [{"tool": "around_me" if idx.pose is not None else "search", "args": {}, "result": res}]


def make_handler(demo: Demo):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, ensure_ascii=False, default=_np).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/check":  # the leader's page: a candidate's new objects, its gate, publishing (stage 9)
                return self._send(200, (HERE / "check.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/scenes":
                return self._send(200, {"scenes": list(demo.idx), "model": bool(demo.agent),
                                        "tts": bool(demo.speaker and demo.speaker.ready),
                                        "stt": bool(demo.listener and demo.listener.ready)})
            if u.path == "/api/tts":  # the guidance sentence as speech (wav), made on this computer
                w = demo.speaker.wav(qs.get("text", "")) if demo.speaker else None
                if w is None:
                    return self._send(503, {"error": "speech not loaded"})
                return self._send(200, w, "audio/wav")
            if u.path == "/api/scene" and qs.get("name") in demo.idx:
                return self._send(200, demo.scene_json(qs["name"]))
            if u.path == "/api/live" and qs.get("scene") in demo.idx:
                return self._send(200, demo.live_get(qs["scene"], int(qs.get("after", 0) or 0), user_of(qs.get("user"))))
            if u.path == "/api/shared" and qs.get("scene") in demo.idx:
                return self._send(200, demo.shared_get(qs["scene"], int(qs.get("after", 0) or 0)))
            team = demo._teamsvc()
            if u.path == "/api/users":
                return self._send(200, {"api_version": API_VERSION, "users": team.users()})
            if u.path == "/api/assignments":
                return self._send(200, {"api_version": API_VERSION,
                                        "assignments": team.assignments(qs.get("owner"), qs.get("scene"))})
            if u.path == "/api/maps/current" and qs.get("scene") in demo.idx:
                cur = team.current_map(qs["scene"])
                return self._send(200, {"api_version": API_VERSION, "scene": qs["scene"],
                                        "map_version": demo.shared[qs["scene"]].version,
                                        "activation_id": cur and cur["activation_id"],
                                        "active_maps": team.active_maps(qs["scene"])})
            if u.path == "/api/objects/resolve" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, **demo.resolve_ref(
                    qs["scene"], qs.get("ref", ""), qs.get("map_version", demo.shared[qs["scene"]].version))})
            if u.path == "/api/reviews" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, "reviews": demo.reviews(qs["scene"]),
                                        "pending": getattr(demo.idx[qs["scene"]], "pending_reviews", [])})
            if u.path == "/api/sessions":  # the uploads: the leader sees all, a member their own
                tok = qs.get("token") or (qs.get("user") if team.team_code is None else None)
                who = team.user_of(tok) if team.team_code is not None else tok
                if not who:
                    return self._send(401, {"status": "unauthorized"})
                lead = team.store.one("SELECT role FROM users WHERE name=?", (who,))
                try:
                    rows = demo.uploads().list(None if lead and lead["role"] == "leader" else who)
                except ValueError as e:
                    return self._send(400, {"status": "rejected", "reason": str(e)})
                return self._send(200, {"api_version": API_VERSION, "uploads": rows})
            if u.path == "/api/maps/versions" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, **demo.map_versions_list(qs["scene"])})
            if u.path == "/api/maps/flow" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, **demo.flow_get(qs["scene"], qs.get("candidate"))})
            if u.path == "/api/maps/check_log" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, **demo.check_log(qs["scene"], qs.get("map_version"))})
            if u.path == "/api/maps/checks" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, **demo.checks_get(qs["scene"],
                                                                                      qs.get("map_version"))})
            m = re.fullmatch(r"/api/maps/([\w.\-]+)/check_view", u.path)
            if m and re.fullmatch(r"O\d+", qs.get("sym", "")) and demo._pkg(m[1]) is not None:
                # (a base object maybe gone: <sym>_gone.jpg now, <sym>_gone.before.jpg in the base session)
                f = demo._pkg(m[1]) / "check_views" / (qs["sym"] + ("_gone" if qs.get("kind") == "gone" else "")
                                                       + (".before" if qs.get("which") == "before" else "") + ".jpg")
                if f.exists():
                    return self._send(200, f.read_bytes(), "image/jpeg")
            m = re.fullmatch(r"/api/maps/([\w.\-]+)/(manifest|file)", u.path)
            if m and demo.maps and (Path(demo.maps) / m[1] / "manifest.json").is_file():
                man = manifest(Path(demo.maps) / m[1])
                if m[2] == "manifest":
                    return self._send(200, man)
                f = qs.get("path", "")
                if f not in man["files"]:  # only the package's own files
                    return self._send(404, {"error": "not in the package"})
                with open(Path(demo.maps) / m[1] / f, "rb") as fh:  # from an offset: a download carried on
                    fh.seek(max(0, int(qs.get("offset", 0))))
                    data = fh.read(int(qs.get("limit", 8 << 20)))
                return self._send(200, data, "application/octet-stream")
            if u.path == "/api/facts" and qs.get("scene") in demo.idx:
                return self._send(200, {"api_version": API_VERSION, "facts": team.facts(qs["scene"]),
                                        "observations": team.observations(qs["scene"])})
            if u.path == "/api/view" and qs.get("name") in demo.idx and re.fullmatch(r"O\d+", qs.get("sym", "")):
                f = demo.aug / qs["name"] / "views" / f"{qs['sym']}.jpg"
                if f.exists():
                    return self._send(200, f.read_bytes(), "image/jpeg")
            self._send(404, {"error": "not found"})

        def _json(self, limit=200_000):
            n = int(self.headers.get("Content-Length", 0))
            if n > limit:
                raise ValueError("too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def _team_post(self, path):
            """Design 3rd draft 7: join, link, leave, heartbeat, pose, command, report, assignments. Every write takes
            req_id (resent = the same answer)."""
            team = demo._teamsvc()
            req = self._json(16_000_000 if path in ("/api/sessions", "/api/maps/upload", "/api/maps/flow/worker")
                             else 200_000)  # a manifest lists every keyframe
            if path == "/api/join":
                return team.join(req.get("name"), req.get("role"), req.get("team_code"), req.get("join_key"))
            if path == "/api/link":
                return team.link(req.get("link_code"), req.get("device"), req.get("req_id"))
            tok = req.get("token") or (req.get("user") if team.team_code is None else None)
            if path == "/api/leave":
                return team.leave(tok, req.get("req_id"))
            if path == "/api/heartbeat":
                return team.heartbeat(tok)
            if path == "/api/pose":
                return team.pose(tok, req.get("device_gen"), req.get("pose_seq"), req.get("pose"), req.get("t_obs"),
                                 req.get("scene"), req.get("map_version", ""), req.get("localized", True),
                                 req.get("uncertain", False))
            if path == "/api/report":
                return team.report(tok, req.get("req_id"), req.get("event_id"), req.get("target_id"), req.get("scene"),
                                   req.get("kind") or req.get("result"), req.get("assignment_id"),
                                   req.get("assignment_revision"), req.get("mission_id"), req.get("map_version"),
                                   req.get("t_obs"), str(req.get("text", ""))[:500], req.get("device_gen"))
            if path == "/api/assign":
                return team.assign(tok, req.get("req_id"), req.get("owner"), req.get("mission_id"), req.get("kind"),
                                   req.get("target_id"), req.get("scene"), req.get("map_version"))
            if path == "/api/assignments/renew":
                return team.renew(tok, req.get("req_id"), req.get("assignment_id"), req.get("expected_revision"))
            if path == "/api/assignments/reassign":
                return team.reassign(tok, req.get("req_id"), req.get("assignment_id"), req.get("owner"),
                                     req.get("expected_revision"))
            if path == "/api/command":
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return demo.command(req["scene"], demo.who(req), req)
            if path == "/api/sync":
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return demo.sync(req["scene"], demo.who(req), req)
            if path in ("/api/maps/publish", "/api/maps/rollback"):
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return demo.publish(req["scene"], demo.who(req), req)
            if path == "/api/sessions" or (path.startswith("/api/sessions/") and path.endswith("/done")):
                ss = demo.uploads()
                user = team.user_of(tok) if team.team_code is not None else tok
                if not user:
                    raise PermissionError("참가증(token)이 필요합니다")
                if path == "/api/sessions":
                    return ss.begin(user, req.get("manifest") or {})
                return ss.done(user, path.split("/")[3])
            if path == "/api/reviews":
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return demo.review(req["scene"], demo.who(req), req)
            if path == "/api/maps/flow/worker" or path.startswith("/api/maps/upload"):
                # (an open team: the token is the name, as for the pieces, PUT)
                user = demo.who(req) if team.team_code is not None else str(req.get("token") or req.get("user") or "")
                u = team.store.one("SELECT role FROM users WHERE name=?", (user,))
                if team.team_code is not None and (u is None or u["role"] not in ("worker", "leader")):
                    return {"status": "rejected", "reason": "작업자(worker)나 지휘자만 쓸 수 있습니다"}
                if path == "/api/maps/flow/worker":
                    return demo.flowjobs().call(user, req)
                if path == "/api/maps/upload":
                    return demo.pkg_uploads().begin(user, req.get("manifest") or {})
                if path.endswith("/done") and path.count("/") == 5:
                    return demo.pkg_uploads().done(user, path.split("/")[4])
                return {"status": "rejected", "reason": "path"}
            if path in ("/api/maps/flow", "/api/maps/flow/stop"):
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return (demo.flow_run if path == "/api/maps/flow" else demo.flow_stop)(req["scene"], demo.who(req), req)
            if path == "/api/maps/checks":
                if req.get("scene") not in demo.idx:
                    return {"status": "rejected", "reason": "scene"}
                return demo.check(req["scene"], demo.who(req), req)
            if path == "/api/devices/active_map":
                team.set_active_map(tok, req.get("scene"), str(req.get("map_version")), req.get("device_gen"))
                return {"status": "ok"}
            return None

        def do_PUT(self):
            """PUT /api/sessions/<upload_id>?token=&path=&offset= : one piece of a file of a session bundle;
            PUT /api/maps/upload/<upload_id>?...: of a package a worker made (stage 12)."""
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            pkg = u.path.startswith("/api/maps/upload/") and u.path.count("/") == 4
            if not pkg and (not u.path.startswith("/api/sessions/") or u.path.count("/") != 3):
                return self._send(404, {"error": "not found"})
            try:
                team, n = demo._teamsvc(), int(self.headers.get("Content-Length", 0))
                if n > 64 << 20:
                    return self._send(413, {"status": "rejected", "reason": "piece over 64 MB"})
                user = team.user_of(q.get("token")) if team.team_code is not None else q.get("token")
                if not user:
                    raise PermissionError("참가증(token)이 필요합니다")
                up = demo.pkg_uploads() if pkg else demo.uploads()
                out = up.put(user, u.path.split("/")[-1], q.get("path", ""), int(q.get("offset", -1)), self.rfile.read(n))
            except PermissionError as e:
                return self._send(401, {"status": "unauthorized", "reason": str(e)})
            except ValueError as e:
                return self._send(400, {"status": "rejected", "reason": str(e)})
            return self._send({"conflict": 409}.get(out["status"], 200), {"api_version": API_VERSION, **out})

        def do_POST(self):
            path = urlparse(self.path).path
            if path in TEAM_POST or path.startswith(("/api/sessions", "/api/maps/upload")):
                try:
                    out = self._team_post(path)
                except PermissionError as e:
                    return self._send(401, {"api_version": API_VERSION, "status": "unauthorized", "reason": str(e)})
                except (ValueError, TypeError, KeyError) as e:
                    return self._send(400, {"api_version": API_VERSION, "status": "rejected", "reason": str(e)})
                if out is None:
                    return self._send(404, {"api_version": API_VERSION, "status": "rejected", "reason": "not found"})
                code = {"unauthorized": 401, "conflict": 409}.get(out.get("status"), 200)
                return self._send(code, {"api_version": API_VERSION, **out})
            if path == "/api/live":
                try:
                    rec = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    if rec.get("scene") not in demo.idx:
                        return self._send(400, {"error": "scene"})
                    return self._send(200, demo.live_post(rec))
                except PermissionError as e:
                    return self._send(401, {"error": str(e)})
                except Exception as e:
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if path == "/api/stt":  # a spoken question (wav) -> text, recognized on this computer
                n = int(self.headers.get("Content-Length", 0))
                if not demo.listener or n > 5_000_000:
                    return self._send(503 if not demo.listener else 413, {"error": "voice input"})
                sc = parse_qs(urlparse(self.path).query).get("scene", [None])[0]
                t0 = time.perf_counter()
                wav = self.rfile.read(n)
                try:
                    t = demo.listener.text(wav, demo.stt_hint.get(sc))
                except Exception as e:
                    demo.ev("stt_error", scene=sc, error=f"{type(e).__name__}: {e}")
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
                demo.ev("stt", scene=sc, text=t, audio_s=wav_seconds(wav),
                        sec=round(time.perf_counter() - t0, 2), audio=demo.log.audio(wav) if demo.log else None)
                if t is None:
                    return self._send(503, {"error": "voice input not loaded"})
                return self._send(200, {"text": t})
            if path == "/api/event":  # said by the page itself (searching, signal lost, back)
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(min(n, 4000)) or b"{}")
                if req.get("kind") == "page_say" and req.get("scene") in demo.idx:
                    demo.ev("page_say", scene=req["scene"], user=user_of(req.get("user")),
                            text=str(req.get("text", ""))[:300])
                if req.get("kind") == "mark" and req.get("scene") in demo.idx:
                    return self._send(200, demo.mark(req["scene"], str(req.get("label", ""))[:40],
                                                     user_of(req.get("user"))))
                return self._send(200, {"ok": True})
            if path == "/api/follow_stop":
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if req.get("scene") in demo.idx:
                    demo.stop_follow(req["scene"], user_of(req.get("user")))
                return self._send(200, {"ok": True})
            if path == "/api/follow":
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    if req.get("scene") not in demo.idx:
                        return self._send(400, {"error": "scene"})
                    pose = tuple(float(v) for v in req["pose"])
                    user = user_of(req.get("user"))
                    st = demo.follow_update(req["scene"], pose, user)
                    for t in st.get("say", []):
                        demo.ev("say", scene=req["scene"], user=user, text=t, why="follow_map", pose=pose)
                    return self._send(200, st)
                except Exception as e:
                    return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if path != "/api/ask":
                return self._send(404, {"error": "not found"})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                name, q = req["scene"], str(req["q"]).strip()[:300]
                if name not in demo.idx or not q:
                    return self._send(400, {"error": "scene / question"})
                pose = req.get("pose")
                pose = tuple(float(v) for v in pose) if pose else None
                hist = [{"q": str(h.get("q", ""))[:300], "a": str(h.get("a", ""))[:1500]}
                        for h in (req.get("history") or [])[-3:] if isinstance(h, dict)]
                at = req.get("at") if isinstance(req.get("at"), dict) else None
                if req.get("device"):  # the device runs the guidance; the server only answers
                    return self._send(200, demo.answer(name, q, pose, hist, user=demo.who(req)))
                self._send(200, demo.ask(name, q, pose, hist, live=bool(req.get("live")), user=demo.who(req), at=at))
            except PermissionError as e:
                self._send(401, {"error": str(e)})
            except Exception as e:  # report to the page instead of dropping the connection
                demo.ev("ask_error", q=locals().get("q"), error=f"{type(e).__name__}: {e}")
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return H


def export_version(name):
    """The export a scene was loaded from, as a version string (folder and the time of dsg.json)."""
    d = (Path("data") / name).resolve()
    f = d / "hydra" / "backend" / "dsg.json"
    return f"{d.name}@{int(f.stat().st_mtime)}" if f.exists() else d.name


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-tts", action="store_true", help="no speech on the server (the page uses the browser's voice)")
    ap.add_argument("--no-stt", action="store_true", help="no voice input (Whisper on the GPU, ~1.8 GB)")
    ap.add_argument("--no-log", action="store_true", help="no session log (outputs/logs/, demo/eventlog.py)")
    ap.add_argument("--keep-audio", action="store_true", help="keep the spoken questions next to the log")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to listen on; another than this computer (the field network) needs --team-code")
    ap.add_argument("--team-code", default=None, help="team code to join (demo/team.py); none: an open team")
    ap.add_argument("--maps", default=None, help="map packages (vlmbaseline/maps/package.py): published versions")
    ap.add_argument("--flows", default=None,
                    help="folder of the after-mission flows' cfg.json (maps/pipeline.py): the leader runs them from /check")
    ap.add_argument("--flow-worker", action="store_true",
                    help="the flows run on another computer (maps/worker.py calls in); else here, from --flows")
    ap.add_argument("--sessions", default=None, help="where uploaded session bundles go (sessions/upload.py)")
    ap.add_argument("--state", default=":memory:",
                    help="SQLite file of the team's events, requests, assignments, observations (survives a restart)")
    ap.add_argument("--sys-every", type=float, default=10.0,
                    help="seconds between battery / heat / GPU readings in the log (demo/sysmon.py); 0: none")
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.team_code:
        ap.error("--host other than this computer needs --team-code (anyone on the network could join otherwise)")
    if a.state != ":memory:":
        Path(a.state).parent.mkdir(parents=True, exist_ok=True)
    log = None if a.no_log else EventLog(keep_audio=a.keep_audio)
    demo = Demo(a.scenes, a.model, a.aug, use_model=not a.no_model, use_tts=not a.no_tts, use_stt=not a.no_stt,
                log=log, state=a.state, team_code=a.team_code, maps=a.maps,
                sessions=a.sessions, flows=a.flows, flow_worker=a.flow_worker)
    demo.ev("start", scenes=a.scenes, model=None if a.no_model else a.model, tts=not a.no_tts, stt=not a.no_stt,
            keep_audio=a.keep_audio)
    if log:
        print("log:", log.path, flush=True)
        if a.sys_every > 0:
            from vlmbaseline.demo import sysmon
            sysmon.start(demo.ev, a.sys_every)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(demo))
    print(f"http://{a.host}:{a.port}" + (" (team code required)" if a.team_code else ""), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
