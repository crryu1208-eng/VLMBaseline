"""One user's executor (design 2.4): the user's guidance or mission, its live state and announcement queue, and what
the mission did, pushed to the sharing side. Stage 2 runs it in the server process, one per (scene, user); stage 3
moves it unchanged onto the user's device (AGX Orin), so it reaches the sharing side only through `link`:

  link.shared   the scene's shared state (demo/shared.py Shared): blocks, checked targets, notes, positions
  link.lock     the lock of that state; the executor takes it around mission steps
  link.ev(kind, **kw)                                   the event log
  link.report(req_id, event_id, target_id, result, **kw)  an observation / progress, as the user (Team.report)
  link.assign(req_id, mission_id, kind, target_id)      the user's assignment of a target (Team.assign)
  link.others() the other users' executors on this scene (a block reported here reroutes their evacuations)

The server's link is demo/server.py _Link; tests/test_executor.py runs an executor with a fake one.
"""
from __future__ import annotations

import time
import uuid

from vlmbaseline.spatial.follow import Follower, josa
from vlmbaseline.spatial.mission import FOUND, NOT_FOUND, EvacMission, RallyMission, ReconMission, SearchMission, _norm

# said once when the guidance holds because the pose may be wrong (live/posecore.py, by the reason)
HOLD_SAY = {"jump": "위치를 다시 확인하고 있습니다. 천천히 걸어 주세요.",
            "lost": "위치가 정확하지 않을 수 있습니다. 지도와 다시 맞출 때까지 안내를 멈춥니다. 주변을 천천히 둘러봐 주세요.",
            "far": "위치가 정확하지 않을 수 있습니다. 지도와 다시 맞출 때까지 안내를 멈춥니다."}
HOLD_GO = "지금 위치가 정확하지 않아 길 안내는 잠시 멈춥니다. 위치를 다시 맞추면 이어서 안내합니다."
ENDED = ("done", "cancelled", "no_way")
NO_FOLLOW = "길 안내를 먼저 받아야 합니다"
KIND = {SearchMission: "search", ReconMission: "recon", RallyMission: "rally", EvacMission: "evacuate"}


def area_name(idx, aid):
    return (idx.s.areas.get(aid) or {}).get("이름") or (f"구역 {aid}" if aid is not None else None)


class Executor:
    def __init__(self, idx, scene, user, link):
        self.idx, self.scene, self.user, self.link = idx, scene, user, link
        self.m = None  # Follower of the user's last guidance from the pose, or a running mission
        self.lv = None  # latest pose from the mapping pipeline (live/bridge.py) and the announcement queue

    def _ev(self, kind, **kw):
        self.link.ev(kind, scene=self.scene, user=self.user, **kw)

    def live(self):
        if self.lv is None:
            self.lv = {"seq": 0, "say": []}
        return self.lv

    # ------------------------------------------------------------ announcements
    def say(self, texts, why=None):
        lv = self.live()
        for t in texts:
            self._ev("say", text=t, why=why)
            lv["seq"] += 1
            lv["say"].append([lv["seq"], t, lv.get("stream", 0)])
        del lv["say"][:-50]

    def mission_said(self, st, pose):
        """Queue the mission's sentences like guidance announcements (the page speaks the live queue)."""
        self.say(st.get("say", []), "mission")
        if st.get("mission", {}).get("state") in ENDED:
            self._ev("mission_end", mission=st["mission"], pose=pose)
        self.lv["state"] = {k: st.get(k) for k in ("next", "remaining_m", "arrived", "goal", "route", "mission")}

    def new_stream(self):
        """A new guidance (or none): its sentences carry a new stream number, and the page drops queued sentences of
        an older stream (6.10: a route changed or restarted, the old instructions are no use)."""
        lv = self.live()
        lv["stream"] = lv.get("stream", 0) + 1

    # ------------------------------------------------------------ guidance and missions
    def take(self, f, stream=False):
        """f (started) becomes the user's guidance; the one it replaces is closed on the sharing side. Under link.lock."""
        old, self.m = self.m, f
        if stream:
            self.new_stream()
        if old is not None and old is not f:
            self.sync(old, replaced=True)

    def start(self, trace, pose):
        """After guidance from the user's pose, keep a Follower so pose updates get announcements. Any other answer
        (a question asked while walking, '그 옆에 뭐가 있어?') leaves the current guidance running."""
        if pose is None:
            return None
        idx = self.idx
        for tr in reversed(trace):
            r = tr.get("result")
            if tr["tool"] not in ("guide_me", "search_mission", "evacuate", "recon_mission", "rally") or \
                    not isinstance(r, dict) or "error" in r or (tr["tool"] == "rally" and r.get("mission") != "rally"):
                continue
            sh = self.link.shared
            if tr["tool"] == "search_mission":
                f = SearchMission(idx, tr["args"].get("labels", ""), tr["args"].get("area"), skip=sh.skip_obj(self.user))
            elif tr["tool"] == "evacuate":
                f = EvacMission(idx, tr["args"].get("goal"), blocks=sh.blocks)
            elif tr["tool"] == "rally":
                f = RallyMission(idx, blocks=sh.blocks, goal_ref=r.get("goal_ref"))
            elif tr["tool"] == "recon_mission":
                f = ReconMission(idx, tr["args"].get("areas"), skip=sh.skip_area(self.user),
                                 notes_of=sh.notes_of(self.user))
            elif isinstance(r.get("goal"), dict) and r["goal"].get("symbol"):
                f = Follower(idx, goal=r["goal"]["symbol"])
            elif isinstance(r.get("goal_area"), dict):
                f = Follower(idx, area=r["goal_area"]["area"])
            else:
                continue
            with self.link.lock:
                st = f.start(pose)
                self.take(f, stream=True)
                self.sync(f)
            if self.lv is not None:
                self.lv["state"] = None  # the page shows the new guidance from the answer, not the last one's state
            self._ev("follow_start", goal=f.name, remaining_m=st["remaining_m"], pose=pose, mission=st.get("mission"))
            if "mission" in st:  # the plan sentence and the first leg are said by the mission, not by the answer
                self.mission_said(st, pose)
            return {"goal": f.name, "route": st["route"], "remaining_m": st["remaining_m"], "mission": st.get("mission"),
                    **({"say": st["say"]} if "mission" in st else {})}
        return None

    def stop(self):
        with self.link.lock:
            f, self.m = self.m, None
            if f is not None:
                self.sync(f, replaced=True)
                self.new_stream()
        if f is not None:
            self._ev("follow_stop")
        if self.lv is not None:
            self.lv["state"] = None

    def update(self, pose):
        f = self.m
        if f is None:
            return {"error": NO_FOLLOW}
        with self.link.lock:
            self.seen(pose)
            st = f.update(pose)
            self.sync(f)
            return st

    def control(self, q, pose, held):
        """찾음 / 없음 / 다음 / 그만 / 몇 개 남았어: answered by the running mission, no model. The mission's state, or
        None when no mission is running or the words are not for it. held: the pose may be wrong (the server's
        pose_hold), so pose is None and the directions from here are not said."""
        m = self.m
        if not isinstance(m, (SearchMission, EvacMission, ReconMission)) or m.arrived:
            return None
        nb = len(getattr(m, "blocks", []))
        with self.link.lock:
            st = m.control(q, pose)  # without a pose: the last trusted one (the block is still taken)
            if st is not None:
                self.sync(m)
        if st is None:
            return None
        if held and st.get("say") and st.get("mission", {}).get("state") not in ENDED:
            # the mission took the words (a block, a find), but the directions from here are not said
            first = "막힌 곳을 기록했습니다" if len(getattr(m, "blocks", [])) > nb else st["answer"].split(". ")[0].rstrip(".")
            st = dict(st, answer=f"{first}. {HOLD_GO}", say=[f"{first}. {HOLD_GO}"])
        self.mission_said(st, pose)
        return st

    def late_report(self, q, at):
        """'찾음' / '없음' said about the target the page showed when the user started speaking, when the mission has
        moved on to another target since: an observation of that target (with the assignment it had then), not a
        record of the current one (6.10). None when the words are for the current target or not a report."""
        m = self.m
        if not at or not isinstance(m, SearchMission) or m.arrived or not at.get("target_id"):
            return None
        n = _norm(q)
        res = "found" if FOUND.fullmatch(n) else "not_found" if NOT_FOUND.fullmatch(n) else None
        cur = m.order[m.i].symbol if m.i < len(m.order) else None
        if res is None or at["target_id"] == cur:
            return None
        eid = at.get("event_id") or f"{self.user}:{uuid.uuid4().hex}"
        rep = self.link.report(at.get("req_id"), eid, at["target_id"], res, assignment_id=at.get("assignment_id"),
                               assignment_revision=at.get("assignment_revision"), mission_id=at.get("mission_id"))
        word = "찾음" if res == "found" else "없음"
        return dict(rep, answer=f"앞서 안내한 {at['target_id']}에 대한 '{word}'으로 기록했습니다. 지금 대상은 {cur}입니다.")

    def at(self):
        """What the user's '찾음' / '없음' would be about now: the search target and its assignment (the page keeps it
        when the user starts speaking and sends it with the words)."""
        m = self.m
        if not isinstance(m, SearchMission) or m.arrived or m.i >= len(m.order):
            return None
        sym = m.order[m.i].symbol
        a = m.__dict__.get("_synced", {}).get("assign", {}).get(sym) or {}
        return {"mission_id": a.get("mission_id"), "target_id": sym, "assignment_id": a.get("assignment_id"),
                "assignment_revision": a.get("revision")}

    # ------------------------------------------------------------ live pose (mapping pipeline)
    def live_post(self, rec):
        """A pose from live/bridge.py: keep it; with an active guidance, update it and queue the announcements."""
        lv = self.live()
        unc = bool(rec.get("uncertain"))
        now = time.time()
        state = "ok" if rec.get("localized") and not unc else f"uncertain:{rec.get('why')}" if unc else "searching"
        gap = now - lv["t"] if "t" in lv else 0
        if state != lv.get("logstate") or gap > 3:
            lv["logstate"] = state
            self._ev("live", state=state, pose=rec.get("pose"), since_loc_s=rec.get("since_loc_s"),
                     gap_s=round(gap, 1) if gap > 3 else None)
        lv.update(t=now, localized=bool(rec.get("localized")), since_loc_s=rec.get("since_loc_s"), uncertain=unc,
                  why=rec.get("why"))
        if not rec.get("localized") or not rec.get("pose"):
            return {"ok": True, "follow": None}
        lv["pose"] = [float(v) for v in rec["pose"]]
        st = None
        if not unc:
            with self.link.lock:
                self.seen(lv["pose"])
        f = self.m
        if f is not None and not f.arrived and unc:
            # the pose may be wrong (live/posecore.py): no turn, reroute or arrival from it; say so once
            if not lv.get("held"):
                lv["held"] = True
                self.say([HOLD_SAY.get(rec.get("why"), HOLD_SAY["jump"])], "hold")
            return {"ok": True, "follow": None, "held": True}
        if lv.get("held") and f is not None and not f.arrived:
            self.say(["위치를 다시 맞췄습니다. 안내를 이어 갑니다."], "resume")
        lv["held"] = False
        if f is not None and not f.arrived:
            st = self.update(tuple(lv["pose"]))
            rr = st.get("route_revision")
            if rr is not None and lv.get("route_rev") not in (None, rr):
                self.new_stream()  # a new route (a block, a detour): what was queued for the old one goes
            lv["route_rev"] = rr
            self.say(st.get("say", []), "follow")
            if st.get("arrived"):
                self._ev("arrived", goal=f.name, pose=lv["pose"])
            if st.get("mission", {}).get("state") in ENDED:
                self._ev("mission_end", mission=st["mission"], pose=lv["pose"])
            lv["state"] = {k: st.get(k) for k in ("next", "remaining_m", "arrived", "goal", "route", "mission")}
        return {"ok": True, "follow": st}

    def live_get(self, after=0):
        lv = self.lv
        if lv is None:
            return {"live": False}
        if "t" not in lv:  # sentences queued (a mission, a stream) but no pose from the pipeline yet
            return {"live": False, "say": [x for x in lv["say"] if x[0] > after], "seq": lv["seq"],
                    "stream": lv.get("stream", 0), "at": self.at()}
        return {"live": True, "age_s": round(time.time() - lv["t"], 1), "localized": lv.get("localized"),
                "uncertain": lv.get("uncertain", False), "why": lv.get("why"),
                "since_loc_s": lv.get("since_loc_s"), "pose": lv.get("pose"), "state": lv.get("state"),
                "say": [x for x in lv["say"] if x[0] > after], "seq": lv["seq"], "stream": lv.get("stream", 0),
                "at": self.at()}

    # ------------------------------------------------------------ notices from the sharing side
    def on_block(self, blk):
        """Another user reported a block: a running evacuation / rally takes it now."""
        if isinstance(self.m, EvacMission) and not self.m.arrived:
            st = self.m.add_block(blk)
            if st is not None:
                self.mission_said(st, None)

    def on_rally(self, by, g):
        """Another user set the rally point g: a rally under way is re-planned, otherwise it is said."""
        self.live()
        f = self.m
        if isinstance(f, RallyMission) and not f.arrived and f.goal and f.goal["name"] != g["name"]:
            f.goals, f.dropped = f._goals(), []
            st = f._replan(f.last, f"{by}님이 재집결 지점을 {josa(g['name'], ('으로', '로'))} 바꿨습니다.")
            self.mission_said(st, None)
        else:
            self.say([f"{by}님이 재집결 지점을 {josa(g['name'], ('으로', '로'))} 정했습니다."], "shared")

    # ------------------------------------------------------------ pushed to the sharing side (under link.lock)
    def seen(self, pose, state="ok"):
        """A trusted pose of the user: kept for the others ('B 어디 있어?', the map); an event when the area changes."""
        sh, idx, f = self.link.shared, self.idx, self.m
        aid = idx.area_of.get(idx._pose_place(pose))
        u = sh.users.get(self.user)
        rec = {"pose": [round(float(v), 2) for v in pose[:3]], "t": round(time.time(), 2), "state": state,
               "area": aid, "area_name": area_name(idx, aid),
               "mission": getattr(f, "name", None) if f is not None and not f.arrived else None}
        sh.users[self.user] = rec
        if u is None or u.get("area") != aid:
            sh.add("user", self.user, area=aid, area_name=rec["area_name"], pose=rec["pose"])

    def sync(self, m, replaced=False):
        """What mission m did since the last call, into the shared state and the team side; the others' missions
        take it."""
        sh, user, idx = self.link.shared, self.user, self.idx
        kind = KIND.get(type(m))
        if kind is None:  # plain guidance: nothing to share but the position
            return
        c = m.__dict__.setdefault("_synced", {"results": 0, "blocks": 0, "notes": {}, "started": False, "ended": False,
                                             "assign": {}, "id": f"{user}-{kind}-{uuid.uuid4().hex[:12]}"})
        # not from the clock: a clock set back would give an id used before, and its reports would be taken as resends
        if not c["started"]:
            c["started"] = True
            sh.add("mission", user, mission=kind, name=getattr(m, "name", None), state="started")
        res = getattr(m, "results", [])
        for r in res[c["results"]:]:
            if kind == "search" and r["result"] in ("found", "not_found", "skipped"):
                a = c["assign"].get(r["symbol"]) or self._assign(c, r["symbol"])
                self.link.report(f"{c['id']}:{r['symbol']}:report", f"{c['id']}:{r['symbol']}", r["symbol"],
                                 r["result"], assignment_id=a.get("assignment_id"),
                                 assignment_revision=a.get("revision"), mission_id=c["id"])
            if kind == "search" and r["result"] in ("found", "not_found"):
                sh.checked[r["symbol"]] = {"result": r["result"], "by": user, "t": round(time.time(), 2)}
                sh.add("checked", user, symbol=r["symbol"], name=r["name"], result=r["result"])
            if kind == "recon":
                self._notes(r["area"], r["notes"], c)
                visit = r.get("visit", r["result"])
                tgt = f"area:{r['area']}"
                a = c["assign"].get(tgt) or self._assign(c, tgt, "recon")
                done = {"ok": "checked", "skipped": "skipped"}.get(visit)
                if done:  # unconfirmed (moved on without saying) or taken by another: no progress to report
                    self.link.report(f"{c['id']}:{tgt}:report", f"{c['id']}:{tgt}", tgt, done,
                                     assignment_id=a.get("assignment_id"), assignment_revision=a.get("revision"),
                                     mission_id=c["id"], text="; ".join(r["notes"]))
                if visit == "ok":  # reconnoitred: the others leave it out (notes alone do not make it done, 6.4)
                    from vlmbaseline.maps.carry import scope  # the places it covers now (6.4: fixed when done)
                    sc = scope(idx, r["area"])
                    sh.areas_done[r["area"]] = {"result": r["result"], "by": user, "t": round(time.time(), 2),
                                                "scope": sc}
                    sh.add("area", user, area=r["area"], name=r["name"], result=r["result"], scope=sc)
        c["results"] = len(res)
        if kind == "recon" and not m.arrived and m.state == "confirm":
            self._notes(m.order[m.i], m.cur_notes, c)
        own = [b for b in getattr(m, "blocks", []) if not b.get("by")]
        for b in own[c["blocks"]:]:
            blk = {"xy": b["xy"], "places": b["places"], "by": user, "t": round(time.time(), 2),
                   "block_id": b.get("block_id"), "status": "active"}
            sh.blocks.append(blk)
            sh.add("block", user, xy=b["xy"], places=len(b["places"]), block_id=b.get("block_id"),
                   area_name=area_name(idx, idx.area_of.get(idx._pose_place((*b["xy"], 0.0)))))
            for e in self.link.others():
                e.on_block(blk)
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
            tgt = cur[1] if cur[0] == "obj" else f"area:{cur[1]}"
            if tgt not in c["assign"]:
                self._assign(c, tgt, "search" if cur[0] == "obj" else "recon")
        if (m.arrived or replaced) and not c["ended"]:
            c["ended"] = True
            sh.add("mission", user, mission=kind, name=getattr(m, "name", None),
                   state=m.state if m.arrived else "stopped")

    def _assign(self, c, sym, kind="search"):
        """The user's assignment of a search target or a recon area ('area:<id>', team side), taken when the mission
        heads to it."""
        a = self.link.assign(f"{c['id']}:{sym}:assign", c["id"], kind, sym)
        rec = {"assignment_id": a.get("assignment_id"), "revision": a.get("revision"), "mission_id": c["id"],
               "status": a["status"]}
        c["assign"][sym] = rec
        return rec

    def _notes(self, aid, notes, c):
        sh = self.link.shared
        n0 = c["notes"].get(aid, 0)
        for text in notes[n0:]:
            sh.notes.setdefault(aid, []).append({"text": text, "by": self.user, "t": round(time.time(), 2)})
            sh.add("note", self.user, area=aid, text=text)
        c["notes"][aid] = max(n0, len(notes))
