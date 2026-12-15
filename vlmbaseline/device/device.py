"""One user's device (design 2.4, 3, 6.10, 6.11): the executor (demo/executor.py) runs here on the device's copy of
the map, and the server only shares and assigns. The device is the executor's link:

  shared   a copy of the scene's shared state (Replica): the executor writes its own changes there, which are queued
           for the server; the other users' part comes back with each sync
  report / assign / block   queued in device.sqlite (store.py) and sent by tick() with their req_id: a queue resent
           after a lost reply or a restart changes nothing on the server
  others() none here: the other users' devices hear of a block or a rally point through the server

It keeps working without the network: questions go to the fixed rules first (spatial/rules.py: evacuate, rally, search,
'거기까지 어떻게 가?', ...), then to the server's model when connected, else to a small model on the device if one is
given; guidance, evacuation and the user's '찾음' / '없음' go on offline and are sent when the network is back.

Assignment time (3, '끊김 중 기한'): the device knows the server's time only from its last sync, carried on its monotonic
clock (the wall clock may be set back): an upper bound of the server's time now is the server_now it heard plus the
monotonic time since it asked, with a drift allowance. A result is reported against its assignment only while that bound
is before the assignment's expiry; after it, or when the device cannot tell (restarted since the last sync), the result
is sent as an observation only and the user is told once; guidance and evacuation go on. Back online, a target taken
back is assigned again if it is free, or said to be another user's.

After a restart the mission comes back from device.sqlite, but no direction is said until a trusted pose arrives; then
the current leg is planned again from that pose (2.4).
"""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

from vlmbaseline.demo.executor import Executor
from vlmbaseline.demo.shared import Shared
from vlmbaseline.device.store import DeviceStore, Pickler, Unpickler
from vlmbaseline.maps.package import carry_blocks, open_index, take_block
from vlmbaseline.spatial.follow import Follower
from vlmbaseline.spatial.mission import ReconMission, SearchMission, apply_rally

DRIFT = 2e-4  # monotonic clock rate error allowed (200 ppm)
SKEW_S = 1.0  # and a fixed margin, s
RENEW_LEFT_S = 300.0  # renew the current target's assignment when less than this is left
SHARED_KINDS = ("checked", "area", "note", "mission")  # the executor's own events the server takes (Shared.apply)

OFFLINE = ("지금은 서버와 연결이 끊겨 이 질문에는 답할 수 없습니다. 대피, 재집결, 수색, 길 안내, '찾음', '없음', "
           "'막혔어' 같은 말은 됩니다.")
RESTARTED = "기기를 다시 켰습니다. 위치를 다시 확인한 뒤 안내를 이어 갑니다."
RESUMED = "위치를 다시 맞췄습니다. 이어서 안내합니다. "
LEASE_SAY = {"expired": "배정 기한이 지나, 이 대상의 결과는 관측으로만 남깁니다. 안내는 계속합니다.",
             "unknown": "배정 기한을 확인할 수 없어, 이 대상의 결과는 관측으로만 남깁니다. 안내는 계속합니다."}
MAP_DIFF = "서버의 지도 판이 이 기기와 달라 팀 배정은 받지 않습니다. 안내와 대피는 이 기기의 지도로 계속합니다."
MAP_NO_SPACE = "저장 공간이 모자라 새 지도를 받지 못했습니다. 지금 지도로 계속합니다."
MAP_LATER = "임무가 끝나면 새 지도로 바꿉니다."
MAP_SWITCHED = "지도를 새 판으로 바꿨습니다. 위치를 다시 확인한 뒤 안내합니다."


class Http:
    """POST JSON to the server; ConnectionError when it cannot be reached (an HTTP error answer is still an answer)."""

    def __init__(self, base, timeout=3.0):
        self.base, self.timeout = base.rstrip("/"), timeout

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, json.dumps(body, ensure_ascii=False).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read())
            except ValueError:
                return {"status": "error", "code": e.code}
        except (OSError, TimeoutError) as e:
            raise ConnectionError(str(e)) from e

    def get_bytes(self, path, params=None):
        url = self.base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise ConnectionError(f"HTTP {e.code}") from e
        except (OSError, TimeoutError) as e:
            raise ConnectionError(str(e)) from e

    def get_json(self, path, params=None):
        return json.loads(self.get_bytes(path, params))


class Lease:
    """The server's time as the device last heard it, carried on the monotonic clock of this boot."""

    def __init__(self):
        self.server_now = self.mono = self.boot = None

    def heard(self, server_now, mono_sent, boot):
        self.server_now, self.mono, self.boot = float(server_now), float(mono_sent), boot

    def server_hi(self, mono, boot):
        """An upper bound of the server's time now, or None when it cannot be told (never heard in this boot)."""
        if self.boot != boot or self.mono is None or mono < self.mono:
            return None
        return self.server_now + (mono - self.mono) * (1 + DRIFT) + SKEW_S

    def state(self, expires_at, mono, boot):
        hi = self.server_hi(mono, boot)
        if hi is None or expires_at is None:
            return "unknown"
        return "ok" if hi < expires_at else "expired"


class Replica(Shared):
    """The device's copy of the scene's shared state. The executor's own events are queued for the server."""

    def __init__(self, scene, version, dev):
        super().__init__(scene, version)
        self.dev = dev

    def add(self, kind, by, **data):
        e = super().add(kind, by, **data)
        if by == self.dev.user and kind in SHARED_KINDS:
            self.dev.queue(f"{self.dev.user}:{uuid.uuid4().hex}", "shared", {"kind": kind, "data": data})
        return e

    def state(self):
        return {k: getattr(self, k) for k in ("seq", "users", "blocks", "checked", "areas_done", "notes", "targets",
                                              "rally")}

    def take(self, sh, me):
        """The server's shared state (Shared.since): the other users' part replaces ours; our own part stays (the
        server may not have it yet)."""
        key = lambda k: int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k  # JSON made area ids text
        self.checked = {**{s: v for s, v in sh["checked"].items() if v.get("by") != me},
                        **{s: v for s, v in self.checked.items() if v.get("by") == me}}
        self.areas_done = {**{key(a): v for a, v in sh["areas_done"].items() if v.get("by") != me},
                           **{a: v for a, v in self.areas_done.items() if v.get("by") == me}}
        notes = {}
        for a, ns in sh["notes"].items():
            notes.setdefault(key(a), []).extend(n for n in ns if n.get("by") != me)
        for a, ns in self.notes.items():
            notes.setdefault(a, []).extend(n for n in ns if n.get("by") == me)
        self.notes = notes
        self.targets = {**{u: tuple(t) for u, t in sh["targets"].items() if u != me},
                        **({me: self.targets[me]} if me in self.targets else {})}
        self.users = {**{u: v for u, v in sh["users"].items() if u != me},
                      **({me: self.users[me]} if me in self.users else {})}


class Device:
    def __init__(self, idx, scene, user, path, transport, token=None, version="", model=None,
                 mono=time.monotonic, boot_id=None, device_gen=None, maps=None):
        self.idx, self.scene, self.user, self.transport, self.token = idx, scene, user, transport, token
        self.model, self.mono, self.device_gen = model, mono, device_gen
        self.boot = boot_id or uuid.uuid4().hex[:8]  # a restart is a new clock domain (6.11)
        self.store = DeviceStore(path)
        self.lock = threading.RLock()  # the executor's link.lock, and the device's own
        self.shared = Replica(scene, version, self)
        self.ex = Executor(idx, scene, user, self)
        from vlmbaseline.spatial.agent import Agent
        self.rules = Agent(None, None, idx)  # fixed rules only (no model)
        self.online, self.map_ok, self.after_seq = False, True, 0
        self.lease, self.expires = Lease(), {}  # assignment_id -> expires_at (server time)
        self.queued, self.sent_blocks, self.told, self.reasked = [], set(), set(), {}
        self.relocalize = False
        self.maps, self.server_map, self.map_told, self.stale_poses = maps, None, set(), 0  # map versions (stage 4)
        self.events = []  # the executor's event log (kept short; the server has the shared events)
        self.refs = {id(idx): ("idx",), **{id(o): ("obj", o.symbol) for o in idx.s.objects},
                     **{id(p): ("place", p.id) for p in idx.s.places}}
        self._restore()
        idx.blocks.prefix = f"{user}-{self.boot}-"  # this device's block ids: apart from the server's and other boots'

    # ------------------------------------------------------------ the executor's link
    def ev(self, kind, **kw):
        self.events.append({"t": round(time.time(), 2), "kind": kind, **kw})
        del self.events[:-500]

    def others(self):
        return []

    def queue(self, req_id, kind, body):
        self.queued.append((req_id, kind, body))

    def report(self, req_id, event_id, target_id, result, **kw):
        """A result: queued, sent by tick(). Against its assignment only while the assignment time is known to be
        left (else an observation only: the server never takes it as progress of an assignment that may be gone)."""
        aid = kw.get("assignment_id")
        st = self.lease_state(aid) if aid else None
        if aid and (st != "ok" or not self.map_ok):
            kw = dict(kw, assignment_id=None, assignment_revision=None)
            kw["text"] = (kw.get("text", "") + f" [기기: 배정 기한 {st}]").strip()
        body = {"event_id": event_id, "target_id": target_id, "result": result, "map_version": self.shared.version,
                "t_obs": round(time.time(), 2), **kw}
        self.queue(req_id or f"report:{event_id}", "report", body)
        return {"status": "queued", "lease": st}

    def assign(self, req_id, mission_id, kind, target_id):
        """The user's assignment of a target, asked now; offline (or another map) none: the results of that target
        are observations only."""
        if not self.online:
            return {"status": "offline"}
        if not self.map_ok:
            return {"status": "map_differs"}
        r = self._post_items([{"req_id": req_id, "kind": "assign",
                               "body": {"mission_id": mission_id, "kind": kind, "target_id": target_id}}])
        if r is None:
            return {"status": "offline"}
        a = r[0]
        if a.get("status") == "ok":
            self.expires[a["assignment_id"]] = a["expires_at"]
        return a

    # ------------------------------------------------------------ what the user says and where the user is
    def ask(self, q, pose=None, history=None, at=None):
        """A question or command: the mission's own words, the fixed rules, the server's model (connected), the
        device's model (if any); the guidance it starts runs here."""
        with self.lock:
            out = self._ask(q, pose, history, at)
            self.commit()
        return out

    def _ask(self, q, pose, history, at):
        ex = self.ex
        late = ex.late_report(q, at)
        if late is not None:
            return {"answer": late["answer"], "by": "mission", "follow": None}
        if pose is not None:
            ex.seen(pose)
        st = ex.control(q, pose, held=False)
        if st is not None:
            return {"answer": st["answer"], "by": "mission", "follow": {"mission": st.get("mission")}}
        r, by = self.rules.ask(q, pose=pose, history=history), "rule"
        if r is None and self.online:
            try:
                a = self.transport.post("/api/ask", {"scene": self.scene, "token": self.token, "user": self.user,
                                                     "q": q, "pose": list(pose) if pose else None,
                                                     "history": history or [], "device": True})
                r, by = ((a["answer"], a["trace"]), "server") if "answer" in a else (None, by)
                if (a.get("command") or {}).get("status") == "ok":
                    self._rally_from(a["trace"])  # the server confirmed the rally point: the same here
            except ConnectionError:
                self.online = False
        if r is None and self.model is not None:
            r, by = self.model.ask(q, pose=pose, history=history), "device_model"
        if r is None:
            return {"answer": OFFLINE, "by": "none", "follow": None}
        ans, trace = r
        if by != "server" and any(isinstance(tr.get("result"), dict) and "proposal" in tr["result"] for tr in trace):
            ans = self._propose_rally(trace) or ans
        follow = ex.start(trace, pose)
        return {"answer": ans, "by": by, "trace": trace, "follow": follow}

    def _propose_rally(self, trace):
        """A rally point set by the rules or the device's model: the server confirms it (the leader's); offline it is
        not set. The answer to say instead, or None when confirmed."""
        tr = next(t for t in trace if isinstance(t.get("result"), dict) and "proposal" in t["result"])
        g = tr["result"]["proposal"]["goal"]
        if self.online and self.map_ok:
            try:
                res = self.transport.post("/api/command", {"scene": self.scene, "token": self.token, "user": self.user,
                                                           "req_id": f"{self.user}:{uuid.uuid4().hex}",
                                                           "kind": "rally_set", "args": {"name": g["name"]},
                                                           "map_version": self.shared.version})
            except ConnectionError:
                self.online, res = False, None
            if res is not None and res.get("status") == "ok":
                apply_rally(self.idx, tr["result"])
                self.shared.rally = {"name": g["name"], "by": self.user, "t": round(time.time(), 2)}
                return None
            if res is not None:
                return f"{res.get('reason', '확정되지 않았습니다')}. 재집결 지점은 그대로입니다."
        return "서버와 연결이 끊겨 재집결 지점을 정할 수 없습니다. 재집결 지점은 그대로입니다."

    def _rally_from(self, trace):
        for tr in trace:
            if tr.get("tool") == "rally" and isinstance(tr.get("result"), dict) and "proposal" in tr["result"]:
                apply_rally(self.idx, tr["result"])

    def pose(self, rec):
        """A pose from the device's localization (live/bridge.py's record). After a restart nothing is said until a
        trusted pose comes; then the current leg is planned from it."""
        with self.lock:
            if rec.get("map_version") and rec["map_version"] != self.shared.version:
                self.stale_poses += 1  # from the localization of another map version (before a switch): not used
                return {"ok": False, "stale_map": rec["map_version"]}
            if self.relocalize:
                trusted = rec.get("localized") and rec.get("pose") and not rec.get("uncertain")
                if not trusted:
                    lv = self.ex.live()
                    lv.update(t=time.time(), localized=bool(rec.get("localized")), uncertain=bool(rec.get("uncertain")))
                    return {"ok": True, "follow": None, "held": True}
                self.relocalize = False
                out = {"ok": True, "follow": self._resume(tuple(float(v) for v in rec["pose"]))}
            else:
                out = self.ex.live_post(rec)
            self._tell_lease()
            self.commit()
        return out

    def _resume(self, pose):
        ex, m = self.ex, self.ex.m
        lv = ex.live()
        lv.update(t=time.time(), localized=True, uncertain=False, pose=list(pose), held=False)
        ex.new_stream()
        with self.lock:
            ex.seen(pose)
        if m is None or m.arrived:
            return None
        leg = m if isinstance(m, Follower) else getattr(m, "f", None)
        if leg is None:  # waiting at a target or an area for the user's word: nothing to plan
            ex.say([RESUMED.strip()], "resume")
            return None
        if leg._plan(pose):
            st = leg._first(pose, RESUMED)
        else:
            leg.no_way = True
            st = leg._state(pose, [leg._no_way_text() + "."])
        lv["route_rev"] = leg.route_revision
        if hasattr(m, "last"):
            m.last = tuple(pose)
        ex.say(st["say"], "resume")
        return st

    # ------------------------------------------------------------ assignment time
    def lease_state(self, aid):
        return self.lease.state(self.expires.get(aid), self.mono(), self.boot)

    def _current(self):
        """(target key, the assignment the executor holds for it) of the mission's current target, or (None, None)."""
        m, t = self.ex.m, self.shared.targets.get(self.user)
        if m is None or t is None:
            return None, None
        key = t[1] if t[0] == "obj" else f"area:{t[1]}"
        return key, m.__dict__.get("_synced", {}).get("assign", {}).get(key)

    def _tell_lease(self):
        key, a = self._current()
        if not a or not a.get("assignment_id"):
            return
        st = self.lease_state(a["assignment_id"])
        if st != "ok" and (key, a["assignment_id"]) not in self.told:
            self.told.add((key, a["assignment_id"]))
            self.ex.say([LEASE_SAY[st]], "lease")

    # ------------------------------------------------------------ server
    def commit(self):
        """The queued items and the state they come from, in one transaction (a restart finds both or neither)."""
        with self.lock:
            for rid, rec in self.idx.blocks.records.items():
                if rid.startswith(f"{self.user}-") and rid not in self.sent_blocks:  # reported here, not yet queued
                    self.queue(f"block:{rid}", "block", rec)
                    self.sent_blocks.add(rid)
            buf = io.BytesIO()
            Pickler(buf, self.refs).dump(self._snapshot())
            with self.store.tx() as db:
                for rid, kind, body in self.queued:
                    self.store.enqueue(db, rid, kind, body)
                self.store.put(db, "state", buf.getvalue())
                self.store.put(db, "version", self.shared.version.encode())  # what the state above is of
                self.store.put(db, "blocks", json.dumps(list(self.idx.blocks.records.values())).encode())
            self.queued = []

    def _snapshot(self):
        lv = self.ex.lv or {}
        return {"m": self.ex.m, "stream": lv.get("stream", 0), "say_seq": lv.get("seq", 0),
                "blocks": self.idx.blocks, "rally_at": getattr(self.idx, "rally_at", None),
                "shared": self.shared.state(), "expires": self.expires, "after_seq": self.after_seq,
                "sent_blocks": self.sent_blocks, "reasked": self.reasked}

    def _restore(self):
        blob = self.store.get("state")
        if blob is None:
            return
        ver = (self.store.get("version") or b"").decode()
        if ver != self.shared.version:  # another map version opened (the last good one): the blocks, found again
            for rec in json.loads(self.store.get("blocks") or b"[]"):  # by segment; the mission is not carried on
                take_block(self.idx, rec, self.shared.version)
            self.ex.say([f"지도 판이 {ver}에서 {self.shared.version}으로 바뀌어, 하던 안내는 이어 가지 않습니다."], "map")
            return
        back = {("idx",): self.idx, **{("obj", o.symbol): o for o in self.idx.s.objects},
                **{("place", p.id): p for p in self.idx.s.places}}
        st = Unpickler(io.BytesIO(blob), back).load()
        self.idx.blocks = st["blocks"]
        self.idx.rally_at = st["rally_at"]
        for k, v in st["shared"].items():
            setattr(self.shared, k, v)
        self.expires, self.after_seq = st["expires"], st["after_seq"]
        self.sent_blocks, self.reasked = st["sent_blocks"], st["reasked"]  # self.told: said again after a restart
        m = st["m"]
        if isinstance(m, SearchMission):
            m.skip = self.shared.skip_obj(self.user)
        elif isinstance(m, ReconMission):
            m.skip, m.notes_of = self.shared.skip_area(self.user), self.shared.notes_of(self.user)
        self.ex.m = m
        lv = self.ex.live()
        lv.update(seq=st["say_seq"], stream=st["stream"])
        self.relocalize = m is not None and not m.arrived
        if self.relocalize:
            self.ex.say([RESTARTED], "restart")

    def _post_items(self, items):
        """Send items now (an assignment asked while the mission heads to a target); their results, or None offline."""
        try:
            t0 = self.mono()
            r = self.transport.post("/api/sync", self._body(items))
        except ConnectionError:
            self.online = False
            return None
        if r.get("status") != "ok":
            return None
        self.lease.heard(r["server_now"], t0, self.boot)
        return r["results"]

    def _body(self, items, after=None):
        return {"scene": self.scene, "token": self.token, "user": self.user, "device_gen": self.device_gen,
                "clock_epoch": self.boot, "items": items, "active_map": self.shared.version, "after_seq": after if after is not None else 1 << 62}

    def tick(self):
        """Send what is queued, hear the server's time, take the shared state, keep the current assignment. True when
        the server answered."""
        items = self.store.pending(100)
        with self.lock:
            body = self._body(items, self.after_seq)
            body["user_state"] = self.shared.users.get(self.user)
            t = self.shared.targets.get(self.user)
            body["target"] = list(t) if t else None
        t0 = self.mono()
        try:
            r = self.transport.post("/api/sync", body)
        except ConnectionError:
            self.online = False
            with self.lock:
                self._tell_lease()
                self.commit()
            return False
        if r.get("status") != "ok":
            return False
        with self.lock:
            self.online = True
            self.lease.heard(r["server_now"], t0, self.boot)
            self.server_map = (r.get("map_current") or {}).get("map_version") or r.get("map_version")
            was_ok, self.map_ok = self.map_ok, r.get("map_version") == self.shared.version
            if was_ok and not self.map_ok and self.maps is None:  # with map versions: said only if it cannot follow
                self.ex.say([MAP_DIFF], "map")
            with self.store.tx() as db:
                for it, res in zip(items, r["results"]):
                    self.store.mark_done(db, it["req_id"], res)
            for a in r["assignments"]:
                if a["state"] == "active":
                    self.expires[a["assignment_id"]] = a["expires_at"]
                else:
                    self.expires.pop(a["assignment_id"], None)
            self._take_blocks(r["blocks"])
            self._take_rally(r.get("rally"))
            self.shared.take(r["shared"], self.user)
            self.after_seq = r["shared"]["seq"]
            self._keep_assignment(r["assignments"])
            self._tell_lease()
            self.commit()
        return True

    def _take_blocks(self, recs):
        """Blocks from the server: a new one closes its places here too (every route here avoids it; a running
        evacuation takes it now); one cleared is open here too."""
        b = self.idx.blocks
        for rec in recs:
            mine = b.records.get(rec["block_id"])
            if mine is None:
                b.add(rec["places"], rec.get("segment"), rec.get("xy"), rec.get("reporter"), rec.get("t_obs"),
                      rec.get("map_version", ""), block_id=rec["block_id"])
                if rec["status"] != "active":
                    b.set_status(rec["block_id"], rec["status"])
                if rec["status"] == "active" and rec.get("reporter") != self.user:
                    blk = {"xy": rec.get("xy"), "places": rec["places"], "by": rec.get("reporter"),
                           "t": round(time.time(), 2), "block_id": rec["block_id"], "status": "active"}
                    self.shared.blocks.append(blk)
                    self.ex.on_block(blk)
            elif mine["status"] != rec["status"]:
                b.set_status(rec["block_id"], rec["status"], rec.get("by"))
                if rec["status"] == "cleared":
                    self.ex.say([f"막혔던 곳({rec['block_id']})이 열렸다고 알려 왔습니다."], "shared")

    def _take_rally(self, g):
        if not g:
            return
        g = dict(g)
        by = g.pop("by", None)
        cur = getattr(self.idx, "rally_at", None)
        if cur is not None and cur.get("name") == g.get("name"):
            return
        self.idx.rally_at = g
        self.shared.rally = {"name": g["name"], "by": by, "t": round(time.time(), 2)}
        if by != self.user:
            self.ex.on_rally(by, g)

    def _keep_assignment(self, server):
        """The current target's assignment after a sync: renewed when little time is left; taken back (expired
        while away) it is asked again if free, or the user hears it is another's (3: '돌아온 사용자에게 알리고 새
        배정')."""
        key, a = self._current()
        if key is None or not a or not self.map_ok:
            return
        cache = self.ex.m.__dict__["_synced"]["assign"]
        row = next((x for x in server if x["assignment_id"] == a.get("assignment_id")), None)
        if row is not None and row["state"] == "active" and row["revision"] == a.get("revision"):
            hi = self.lease.server_hi(self.mono(), self.boot)
            if hi is not None and row["expires_at"] - hi < RENEW_LEFT_S:
                res = self._post_items([{"req_id": f"renew:{row['assignment_id']}:{row['revision']}", "kind": "renew",
                                         "body": {"assignment_id": row["assignment_id"],
                                                  "expected_revision": row["revision"]}}])
                if res and res[0].get("status") == "ok":
                    cache[key] = dict(a, revision=res[0]["revision"])
                    self.expires[row["assignment_id"]] = res[0]["expires_at"]
            return
        if row is not None and row["state"] == "done":
            return
        n = self.reasked[key] = self.reasked.get(key, 0) + 1  # a new request each time this target is asked again
        res = self._post_items([{"req_id": f"{a.get('mission_id')}:{key}:assign:{n}", "kind": "assign",
                                 "body": {"mission_id": a.get("mission_id"), "kind": "search" if not key.startswith(
                                     "area:") else "recon", "target_id": key}}])
        if not res:
            return
        x = res[0]
        if x.get("status") == "ok":
            cache[key] = {"assignment_id": x["assignment_id"], "revision": x["revision"],
                          "mission_id": a.get("mission_id"), "status": "ok"}
            self.expires[x["assignment_id"]] = x["expires_at"]
            self.ex.say(["배정이 회수되었던 대상을 다시 배정받았습니다." if a.get("assignment_id") else
                         "연결이 끊긴 사이 맡은 대상을 팀에 배정받았습니다."], "lease")
        elif x.get("status") == "taken":
            cache[key] = {"assignment_id": None, "revision": None, "mission_id": a.get("mission_id"), "status": "taken"}
            self.ex.say([f"이 대상은 {x.get('owner')}님에게 넘어갔습니다. 결과는 관측으로만 남깁니다."], "lease")

    # ------------------------------------------------------------ map versions (stage 4)
    def update_map(self):
        """Toward the server's current version: fetch it (outside the lock: it may take long), then switch when no
        mission runs. The status: 'same', 'no_space', 'offline', 'bad', 'deferred', 'ok' or 'failed'."""
        ver = self.server_map
        if not ver or ver == self.shared.version or self.maps is None:
            return "same"
        r = self.maps.fetch(ver)
        st = r["status"] if r["status"] != "ok" else self.switch(ver)
        say = {"no_space": MAP_NO_SPACE, "bad": MAP_DIFF, "failed": MAP_DIFF}.get(st)
        if say and (st, ver) not in self.map_told:
            self.map_told.add((st, ver))
            with self.lock:
                self.ex.say([say], "map")
                self.commit()
        return st

    def switch(self, ver):
        """Use the fetched version ver: guidance stops, the blocks and the rally point come over, the localization's
        poses of the old version are dropped from now, and nothing is said until a trusted pose on ver. A running
        mission is finished first (6.8); a version that does not open is not used (the one in use stays)."""
        with self.lock:
            m = self.ex.m
            if m is not None and not m.arrived and not isinstance(m, Follower):
                if ("later", ver) not in self.map_told:
                    self.map_told.add(("later", ver))
                    self.ex.say([MAP_LATER], "map")
                    self.commit()
                return "deferred"
            try:
                idx = open_index(self.maps.path(ver))
            except Exception as e:
                self.ev("map_failed", map_version=ver, error=f"{type(e).__name__}: {e}")
                return "failed"
            carry_blocks(self.idx.blocks, idx, ver)
            g = getattr(self.idx, "rally_at", None)
            if g and ((g["kind"] == "area" and g["ref"] in idx.s.areas) or g.get("ref") in idx.obj):
                idx.rally_at = g
            self.ex.stop()
            self._use(idx, ver)
            self.maps.activate(ver)
            self.ex.say([MAP_SWITCHED], "map")
            self.relocalize = True
            self.map_ok = ver == self.server_map
            self.commit()
            return "ok"

    def _use(self, idx, ver):
        from vlmbaseline.spatial.agent import Agent
        self.idx = self.ex.idx = idx
        self.rules = Agent(None, None, idx)
        if self.model is not None:
            self.model = Agent(self.model.proc, self.model.model, idx)
        self.refs = {id(idx): ("idx",), **{id(o): ("obj", o.symbol) for o in idx.s.objects},
                     **{id(p): ("place", p.id) for p in idx.s.places}}
        self.shared.version = ver
        idx.blocks.prefix = f"{self.user}-{self.boot}-"

    def close(self):
        self.store.close()
