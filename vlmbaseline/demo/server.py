"""Local web page to try the agent: top-down map, set your position / heading, ask in Korean, see the route.

    python -m vlmbaseline.demo.server [--model Qwen/Qwen3.5-9B] [--port 8765] [--scenes library_merged lab_03]
    open http://127.0.0.1:8765

--no-model serves the map and runs only the tools (for checking the page without a GPU).
Several users on one map: each page and each live pipeline names its user (?user= on the page, bridge --user);
guidance, missions and the live state are per user, and what they share (positions, blocks, checked targets, notes,
the rally point) is in demo/shared.py, given to every page in one order (GET /api/shared).
Listens on 127.0.0.1 only: the page shows recorded images of the space.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from vlmbaseline.demo.eventlog import EventLog, compact_trace, wav_seconds
from vlmbaseline.demo.shared import Shared
from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.follow import Follower, josa
from vlmbaseline.spatial.mission import EvacMission, RallyMission, ReconMission, SearchMission
from vlmbaseline.spatial.tools import SpatialIndex

HERE = Path(__file__).parent
STT_HINT = False  # docs/bench_2026-11-19.md, voice input


# said once when the guidance holds because the pose may be wrong (live/posecore.py, by the reason)
HOLD_SAY = {"jump": "위치를 다시 확인하고 있습니다. 천천히 걸어 주세요.",
            "lost": "위치가 정확하지 않을 수 있습니다. 지도와 다시 맞출 때까지 안내를 멈춥니다. 주변을 천천히 둘러봐 주세요.",
            "far": "위치가 정확하지 않을 수 있습니다. 지도와 다시 맞출 때까지 안내를 멈춥니다."}

LIVE_STALE_S = 3.0  # no live pose for longer than this: the signal is lost
LIVE_RECENT_S = 120.0  # a live pose this recent means the page's pose comes from the live pipeline
HOLD_GO = "지금 위치가 정확하지 않아 길 안내는 잠시 멈춥니다. 위치를 다시 맞추면 이어서 안내합니다."
HOLD_ASK = "지금 위치가 정확하지 않아 위치를 기준으로 한 답과 안내는 잠시 멈춥니다. 위치를 다시 맞춘 뒤 다시 물어봐 주세요."
ME = "나"  # the user when a page or pipeline does not say
ENDED = ("done", "cancelled", "no_way")
TEAM_ALL = re.compile(r"(다들|모두|팀원|동료|다른\s*사람|다른\s*사용자|우리\s*팀).*(어디|위치)")
WHERE = re.compile(r"어디|위치")
GO_TO = re.compile(r"(한테|에게|쪽|있는\s*(곳|데))\s*(으로|로)?\s*(가자|가\s*줘|데려|안내|갈래|가야|가고)")


def user_of(v):
    v = str(v or "").strip()[:20]
    return v if v and re.fullmatch(r"[\w가-힣 .-]+", v) else ME


POSE_Q = re.compile(r"여기|지금|내\s*위치|가까운|어떻게\s*가|가는\s*길|길\s*알려|안내|데려|대피|재집결|모이|수색|찾아|정찰|"
                    r"출구|탈출|가자|가줘|가 줘|가야|왼쪽|오른쪽|앞에|뒤에|주변|근처")


class Demo:
    def __init__(self, scenes, model_id, aug, use_model=True, use_tts=True, use_stt=True, log=None):
        self.aug = Path(aug)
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
        self.follow = {}  # (scene, user) -> Follower of the user's last guidance from the pose, or a running mission
        self.lock = threading.Lock()  # one GPU, one question at a time
        self.flock = threading.Lock()  # followers and the shared state (pose updates must not wait for a question)
        self.live = {}  # (scene, user) -> latest pose from the mapping pipeline (live/bridge.py) and announcements
        self.shared = {n: Shared(n, export_version(n)) for n in self.idx}  # what the users of a scene share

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

    def ask(self, name, q, pose, history=None, live=False, user=ME):
        idx = self.idx[name]
        t = time.perf_counter()
        k = (name, user)
        m = self.follow.get(k)
        held = self.pose_hold(name, live, user) if pose is not None or live else None
        if held:
            pose = None  # no answer, start, reroute or arrival from a position that may be wrong
        elif pose is not None:
            with self.flock:
                self._seen(name, user, pose)
        if isinstance(m, (SearchMission, EvacMission, ReconMission)) and not m.arrived:
            nb = len(getattr(m, "blocks", []))
            with self.flock:  # 찾음 / 없음 / 다음 / 그만 / 몇 개 남았어: answered by the mission, no model
                st = m.control(q, pose)  # without a pose: the last trusted one (the block is still taken)
                if st is not None:
                    self._sync(name, user, m)
            if st is not None and held and st.get("say") and \
                    st.get("mission", {}).get("state") not in ("done", "cancelled", "no_way"):
                # the mission took the words (a block, a find), but the directions from here are not said
                first = "막힌 곳을 기록했습니다" if len(getattr(m, "blocks", [])) > nb else \
                    st["answer"].split(". ")[0].rstrip(".")
                st = dict(st, answer=f"{first}. {HOLD_GO}", say=[f"{first}. {HOLD_GO}"])
            if st is not None:
                self._mission_said(name, st, pose, user)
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
        if getattr(idx, "rally_at", None) != rally0:
            with self.flock:
                self._rally_changed(name, user)
        cited = [x for x in dict.fromkeys(re.findall(r"O\d+", ans)) if x in idx.obj]
        follow = self._start_follow(name, trace, pose, user)  # no pose (held): no guidance starts
        self.ev("ask", scene=name, user=user, q=q, pose=pose, history=len(history or []), answer=ans,
                tools=compact_trace(trace), follow=follow and follow["goal"], held=held,
                sec=round(time.perf_counter() - t, 1))
        return {"answer": ans, "trace": trace, "route": route, "cited": cited, "warning": warn, "goal_area": goal_area,
                "follow": follow, "pose_held": held, "sec": round(time.perf_counter() - t, 1)}

    # ------------------------------------------------------------ guidance while walking
    def _start_follow(self, name, trace, pose, user=ME):
        """After guidance from the user's pose, keep a Follower so pose updates get announcements. Any other answer
        (a question asked while walking, '그 옆에 뭐가 있어?') leaves the current guidance running."""
        if pose is None:
            return None
        for tr in reversed(trace):
            r = tr.get("result")
            if tr["tool"] not in ("guide_me", "search_mission", "evacuate", "recon_mission", "rally") or \
                    not isinstance(r, dict) or "error" in r or (tr["tool"] == "rally" and r.get("mission") != "rally"):
                continue
            sh = self.shared[name]
            if tr["tool"] == "search_mission":
                f = SearchMission(self.idx[name], tr["args"].get("labels", ""), tr["args"].get("area"),
                                  skip=sh.skip_obj(user))
            elif tr["tool"] == "evacuate":
                f = EvacMission(self.idx[name], tr["args"].get("goal"), blocks=sh.blocks)
            elif tr["tool"] == "rally":
                f = RallyMission(self.idx[name], blocks=sh.blocks)
            elif tr["tool"] == "recon_mission":
                f = ReconMission(self.idx[name], tr["args"].get("areas"), skip=sh.skip_area(user),
                                 notes_of=sh.notes_of(user))
            elif isinstance(r.get("goal"), dict) and r["goal"].get("symbol"):
                f = Follower(self.idx[name], goal=r["goal"]["symbol"])
            elif isinstance(r.get("goal_area"), dict):
                f = Follower(self.idx[name], area=r["goal_area"]["area"])
            else:
                continue
            with self.flock:
                old = self.follow.get((name, user))
                st = f.start(pose)
                self.follow[(name, user)] = f
                if old is not None and old is not f:
                    self._sync(name, user, old, replaced=True)
                self._sync(name, user, f)
            lv = self.live.get((name, user))
            if lv is not None:
                lv["state"] = None  # the page shows the new guidance from the answer, not the last one's state
            self.ev("follow_start", scene=name, user=user, goal=f.name, remaining_m=st["remaining_m"], pose=pose,
                    mission=st.get("mission"))
            if "mission" in st:  # the plan sentence and the first leg are said by the mission, not by the answer
                self._mission_said(name, st, pose, user)
            return {"goal": f.name, "route": st["route"], "remaining_m": st["remaining_m"], "mission": st.get("mission"),
                    **({"say": st["say"]} if "mission" in st else {})}
        return None

    def _mission_said(self, name, st, pose, user=ME):
        """Queue the mission's sentences like guidance announcements (the page speaks the live queue)."""
        lv = self.live.setdefault((name, user), {"seq": 0, "say": []})
        self._say(lv, st.get("say", []), "mission", name, user)
        if st.get("mission", {}).get("state") in ENDED:
            self.ev("mission_end", scene=name, user=user, mission=st["mission"], pose=pose)
        lv["state"] = {k: st.get(k) for k in ("next", "remaining_m", "arrived", "goal", "route", "mission")}

    def stop_follow(self, name, user=ME):
        with self.flock:
            f = self.follow.pop((name, user), None)
            if f is not None:
                self._sync(name, user, f, replaced=True)
        if f is not None:
            self.ev("follow_stop", scene=name, user=user)
        if (name, user) in self.live:
            self.live[(name, user)]["state"] = None

    def follow_update(self, name, pose, user=ME):
        f = self.follow.get((name, user))
        if f is None:
            return {"error": "길 안내를 먼저 받아야 합니다"}
        with self.flock:
            self._seen(name, user, pose)
            st = f.update(pose)
            self._sync(name, user, f)
            return st

    # ------------------------------------------------------------ shared between the users (demo/shared.py)
    def _seen(self, name, user, pose, state="ok"):
        """A trusted pose of the user: kept for the others ('B 어디 있어?', the map); an event when the area changes."""
        sh, idx = self.shared[name], self.idx[name]
        aid = idx.area_of.get(idx._pose_place(pose))
        u = sh.users.get(user)
        f = self.follow.get((name, user))
        rec = {"pose": [round(float(v), 2) for v in pose[:3]], "t": round(time.time(), 2), "state": state,
               "area": aid, "area_name": self._area_name(idx, aid),
               "mission": getattr(f, "name", None) if f is not None and not f.arrived else None}
        sh.users[user] = rec
        if u is None or u.get("area") != aid:
            sh.add("user", user, area=aid, area_name=rec["area_name"], pose=rec["pose"])

    @staticmethod
    def _area_name(idx, aid):
        return (idx.s.areas.get(aid) or {}).get("이름") or (f"구역 {aid}" if aid is not None else None)

    def _sync(self, name, user, m, replaced=False):
        """What the user's mission did since the last call, into the shared state; the others' missions take it.
        Call under self.flock."""
        sh = self.shared[name]
        kind = {SearchMission: "search", ReconMission: "recon", RallyMission: "rally", EvacMission: "evacuate"}.get(
            type(m))
        if kind is None:  # plain guidance: nothing to share but the position
            return
        c = m.__dict__.setdefault("_synced", {"results": 0, "blocks": 0, "notes": {}, "started": False, "ended": False})
        if not c["started"]:
            c["started"] = True
            sh.add("mission", user, mission=kind, name=getattr(m, "name", None), state="started")
        res = getattr(m, "results", [])
        for r in res[c["results"]:]:
            if kind == "search" and r["result"] in ("found", "not_found"):
                sh.checked[r["symbol"]] = {"result": r["result"], "by": user, "t": round(time.time(), 2)}
                sh.add("checked", user, symbol=r["symbol"], name=r["name"], result=r["result"])
            if kind == "recon" and r["result"] in ("ok", "note"):
                self._notes(sh, user, r["area"], r["notes"], c)
                sh.areas_done[r["area"]] = {"result": r["result"], "by": user, "t": round(time.time(), 2)}
                sh.add("area", user, area=r["area"], name=r["name"], result=r["result"])
        c["results"] = len(res)
        if kind == "recon" and not m.arrived and m.state == "confirm":
            self._notes(sh, user, m.order[m.i], m.cur_notes, c)
        own = [b for b in getattr(m, "blocks", []) if not b.get("by")]
        for b in own[c["blocks"]:]:
            blk = {"xy": b["xy"], "places": b["places"], "by": user, "t": round(time.time(), 2)}
            sh.blocks.append(blk)
            sh.add("block", user, xy=b["xy"], places=len(b["places"]),
                   area_name=self._area_name(self.idx[name], self.idx[name].area_of.get(
                       self.idx[name]._pose_place((*b["xy"], 0.0)))))
            for (n2, u2), f2 in list(self.follow.items()):  # the others' evacuations / rallies take it now
                if n2 == name and u2 != user and isinstance(f2, EvacMission) and not f2.arrived:
                    st = f2.add_block(blk)
                    if st is not None:
                        self._mission_said(name, st, None, u2)
        c["blocks"] = len(own)
        cur = None
        if not m.arrived and not replaced:
            if kind == "search" and m.state in ("going", "confirm"):
                cur = ("obj", m.order[m.i].symbol)
            elif kind == "recon" and m.state in ("going", "confirm"):
                cur = ("area", m.order[m.i])
        if cur is None:
            sh.targets.pop(user, None)
        else:
            sh.targets[user] = cur
        if (m.arrived or replaced) and not c["ended"]:
            c["ended"] = True
            sh.add("mission", user, mission=kind, name=getattr(m, "name", None),
                   state=m.state if m.arrived else "stopped")

    @staticmethod
    def _notes(sh, user, aid, notes, c):
        n0 = c["notes"].get(aid, 0)
        for text in notes[n0:]:
            sh.notes.setdefault(aid, []).append({"text": text, "by": user, "t": round(time.time(), 2)})
            sh.add("note", user, area=aid, text=text)
        c["notes"][aid] = max(n0, len(notes))

    def _rally_changed(self, name, user):
        """The rally point was set by this user: shared, said to the others, their rally guidance re-planned."""
        idx, sh = self.idx[name], self.shared[name]
        g = idx.rally_at
        sh.rally = {"name": g["name"], "by": user, "t": round(time.time(), 2)}
        sh.add("rally", user, name=g["name"])
        users = set(sh.users) | {u for (n, u) in list(self.live) + list(self.follow) if n == name}
        for u2 in sorted(users - {user}):
            n2 = name
            lv = self.live.setdefault((name, u2), {"seq": 0, "say": []})
            f2 = self.follow.get((n2, u2))
            if isinstance(f2, RallyMission) and not f2.arrived and f2.goal and f2.goal["name"] != g["name"]:
                f2.goals, f2.dropped = f2._goals(), []
                st = f2._replan(f2.last, f"{user}님이 재집결 지점을 {josa(g['name'], ('으로', '로'))} 바꿨습니다.")
                self._mission_said(name, st, None, u2)
            else:
                self._say(lv, [f"{user}님이 재집결 지점을 {josa(g['name'], ('으로', '로'))} 정했습니다."], "shared", name, u2)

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
                old = self.follow.get((name, user))
                st = f.start(pose)
                self.follow[(name, user)] = f
                if old is not None and old is not f:
                    self._sync(name, user, old, replaced=True)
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

    def _say(self, lv, texts, why=None, scene=None, user=ME):
        for t in texts:
            self.ev("say", scene=scene, user=user, text=t, why=why)
            lv["seq"] += 1
            lv["say"].append([lv["seq"], t])
        del lv["say"][:-50]

    def live_post(self, rec):
        """A pose from live/bridge.py: keep it; with an active guidance, update it and queue the announcements."""
        name, user = rec["scene"], user_of(rec.get("user"))
        lv = self.live.setdefault((name, user), {"seq": 0, "say": []})
        unc = bool(rec.get("uncertain"))
        now = time.time()
        state = "ok" if rec.get("localized") and not unc else f"uncertain:{rec.get('why')}" if unc else "searching"
        gap = now - lv["t"] if "t" in lv else 0
        if state != lv.get("logstate") or gap > 3:
            lv["logstate"] = state
            self.ev("live", scene=name, user=user, state=state, pose=rec.get("pose"),
                    since_loc_s=rec.get("since_loc_s"), gap_s=round(gap, 1) if gap > 3 else None)
        lv.update(t=now, localized=bool(rec.get("localized")), since_loc_s=rec.get("since_loc_s"), uncertain=unc,
                  why=rec.get("why"))
        if not rec.get("localized") or not rec.get("pose"):
            return {"ok": True, "follow": None}
        lv["pose"] = [float(v) for v in rec["pose"]]
        st = None
        if not unc:
            with self.flock:
                self._seen(name, user, lv["pose"])
        f = self.follow.get((name, user))
        if f is not None and not f.arrived and unc:
            # the pose may be wrong (live/posecore.py): no turn, reroute or arrival from it; say so once
            if not lv.get("held"):
                lv["held"] = True
                self._say(lv, [HOLD_SAY.get(rec.get("why"), HOLD_SAY["jump"])], "hold", name, user)
            return {"ok": True, "follow": None, "held": True}
        if lv.get("held") and f is not None and not f.arrived:
            self._say(lv, ["위치를 다시 맞췄습니다. 안내를 이어 갑니다."], "resume", name, user)
        lv["held"] = False
        if f is not None and not f.arrived:
            st = self.follow_update(name, tuple(lv["pose"]), user)
            self._say(lv, st.get("say", []), "follow", name, user)
            if st.get("arrived"):
                self.ev("arrived", scene=name, user=user, goal=f.name, pose=lv["pose"])
            if st.get("mission", {}).get("state") in ENDED:
                self.ev("mission_end", scene=name, user=user, mission=st["mission"], pose=lv["pose"])
            lv["state"] = {k: st.get(k) for k in ("next", "remaining_m", "arrived", "goal", "route", "mission")}
        return {"ok": True, "follow": st}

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
        lv = self.live.get((name, user))
        if lv is None:
            return {"live": False}
        return {"live": True, "age_s": round(time.time() - lv["t"], 1), "localized": lv.get("localized"),
                "uncertain": lv.get("uncertain", False), "why": lv.get("why"),
                "since_loc_s": lv.get("since_loc_s"), "pose": lv.get("pose"), "state": lv.get("state"),
                "say": [x for x in lv["say"] if x[0] > after], "seq": lv["seq"]}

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
            if u.path == "/api/view" and qs.get("name") in demo.idx and re.fullmatch(r"O\d+", qs.get("sym", "")):
                f = demo.aug / qs["name"] / "views" / f"{qs['sym']}.jpg"
                if f.exists():
                    return self._send(200, f.read_bytes(), "image/jpeg")
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/api/live":
                try:
                    rec = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    if rec.get("scene") not in demo.idx:
                        return self._send(400, {"error": "scene"})
                    return self._send(200, demo.live_post(rec))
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
                self._send(200, demo.ask(name, q, pose, hist, live=bool(req.get("live")), user=user_of(req.get("user"))))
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
    ap.add_argument("--sys-every", type=float, default=10.0,
                    help="seconds between battery / heat / GPU readings in the log (demo/sysmon.py); 0: none")
    a = ap.parse_args()
    log = None if a.no_log else EventLog(keep_audio=a.keep_audio)
    demo = Demo(a.scenes, a.model, a.aug, use_model=not a.no_model, use_tts=not a.no_tts, use_stt=not a.no_stt,
                log=log)
    demo.ev("start", scenes=a.scenes, model=None if a.no_model else a.model, tts=not a.no_tts, stt=not a.no_stt,
            keep_audio=a.keep_audio)
    if log:
        print("log:", log.path, flush=True)
        if a.sys_every > 0:
            from vlmbaseline.demo import sysmon
            sysmon.start(demo.ev, a.sys_every)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(demo))
    print(f"http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
