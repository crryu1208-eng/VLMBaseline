"""The team side of the server (design 3rd draft: 3 users, 3 assignments, 6.4 progress / observations / facts,
2.1 commands proposed and confirmed): who is in, which device speaks for whom, who does which target until when, what
was seen, and the commands that change what everyone shares (the rally point). Missions themselves are run by the
executor (one per user); this side only assigns and records (2.4).

    team = Team(Store("state.sqlite"), team_code="1234")
    j = team.join("A", "leader", "1234", join_key="k1")           # token, link_code
    team.link(j["link_code"], "orin-a", req_id="r1")              # device generation 1
    a = team.assign(j["token"], "r2", owner="A", mission_id="m1", kind="search", target_id="O12", scene="lab")
    team.report(j["token"], "r3", event_id="e1", assignment_id=a["assignment_id"], assignment_revision=1,
                target_id="O12", scene="lab", result="found")

Every write takes req_id (Store.once: sent again = the same answer, another body = conflict). Times come from `now`
(a function), so tests can move the clock. Without team_code the team is open (the one-laptop demo): anyone joins,
a user the server has not seen counts as leader.
"""
from __future__ import annotations

import json
import secrets
import time

from vlmbaseline.demo.store import Store

ROLES = ("leader", "member", "observer", "worker")  # worker: the computer that runs the flows (stage 12)
ROLE_KO = {"leader": "지휘자", "member": "대원", "observer": "관찰자"}
POSE_FRESH_S = 3.0  # a pose older than this is not 'now'
CONTACT_S = 120.0  # no heartbeat for this long: contact lost
ASSIGN_TTL_S = 600.0
RESULTS = ("found", "not_found", "not_observable", "skipped", "checked", "note")
DONE = ("found", "not_found", "skipped", "checked")  # results that finish the assigned target (a note does not)


class TeamError(Exception):
    def __init__(self, status, reason):
        super().__init__(reason)
        self.status, self.reason = status, reason

    def result(self):
        return {"status": self.status, "reason": self.reason}


class Team:
    def __init__(self, store: Store | None = None, team_code=None, now=time.time, map_versions=None):
        self.store = store or Store()
        self.team_code, self.now = team_code, now
        self.map_versions = map_versions or {}  # scene -> map version in use (the server's)
        # (scene, map_version, target_id) -> the objects of the current version it means (maps/identity.py), set by
        # the server that has the identities; None = targets are taken as named
        self.translate = None

    # ------------------------------------------------------------ helpers
    def _user(self, db, token):
        row = db.execute("SELECT * FROM users WHERE token=? AND left_t IS NULL", (token,)).fetchone() if token else None
        if row is None:
            if self.team_code is None and token:  # open team: the page's user name stands for the token
                db.execute("INSERT OR IGNORE INTO users (name, role, token, joined_t) VALUES (?,?,?,?)",
                           (token, "leader", token, self.now()))
                return db.execute("SELECT * FROM users WHERE token=?", (token,)).fetchone()
            raise TeamError("unauthorized", "참가증이 없거나 나간 사용자입니다")
        return row

    def user_of(self, token):
        """The user name of a token (None if unknown)."""
        with self.store.tx() as db:
            try:
                return self._user(db, token)["name"]
            except TeamError:
                return None

    def _write(self, req_id, body, fn):
        """fn(db) -> response, applied once (Store.once); a TeamError is answered, nothing written."""
        try:
            with self.store.once(req_id, body) as r:
                if not r.done:
                    r.response = fn(r.db)
                return r.response
        except TeamError as e:
            return e.result()

    def _sweep(self, db):
        """Assignments past their time are taken back: revision up, owner kept for the record (3: 회수)."""
        now = self.now()
        rows = db.execute("SELECT * FROM assignments WHERE status='active' AND expires_at<?", (now,)).fetchall()
        for a in rows:
            db.execute("UPDATE assignments SET status='reclaimed', revision=revision+1, t=? WHERE assignment_id=?",
                       (now, a["assignment_id"]))
            self.store.add_event(db, "assignment", "server", a["scene"], a["map_version"], t=now,
                                 assignment_id=a["assignment_id"], revision=a["revision"] + 1, owner=a["owner"],
                                 target_id=a["target_id"], status="reclaimed")
        return len(rows)

    def sweep(self):
        with self.store.tx() as db:
            return self._sweep(db)

    @staticmethod
    def _assignment(a, now):
        """An assignment row for an answer: its status is 'state' (an answer's own 'status' is the request's)."""
        d = {k: a[k] for k in a.keys() if k != "status"}
        return d | {"state": a["status"], "server_now": round(now, 2)}

    # ------------------------------------------------------------ users and devices (3)
    def join(self, name, role, team_code=None, join_key=None):
        """Name, role and team code -> a token and a link code. join_key makes a resent join safe (no token yet)."""
        name, role = str(name or "").strip()[:20], str(role or "member")
        if self.team_code is not None and team_code != self.team_code:
            return {"status": "rejected", "reason": "팀 암호가 맞지 않습니다"}
        if not name or role not in ROLES:
            return {"status": "rejected", "reason": f"이름과 역할({', '.join(ROLES)})이 필요합니다"}

        def fn(db):
            u = db.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
            if u is not None and u["left_t"] is None:
                raise TeamError("name_taken", f"{name}은(는) 이미 참가한 이름입니다")
            tok, code = secrets.token_hex(16), f"{secrets.randbelow(10**6):06d}"
            db.execute("INSERT OR REPLACE INTO users (name, role, token, join_key, link_code, joined_t, heartbeat_t) "
                       "VALUES (?,?,?,?,?,?,?)", (name, role, tok, join_key, code, self.now(), self.now()))
            self.store.add_event(db, "join", name, role=role)
            return {"status": "ok", "name": name, "role": role, "token": tok, "link_code": code}
        return self._write(f"join:{join_key}" if join_key else None, {"name": name, "role": role}, fn)

    def link(self, link_code, device, req_id=None):
        """A device (Orin, glasses, pose pipeline) speaks for the user of the link code: a new device generation, so
        the poses of the device linked before are dropped from now on (3: 기기 세대)."""
        def fn(db):
            u = db.execute("SELECT * FROM users WHERE link_code=? AND left_t IS NULL", (str(link_code),)).fetchone()
            if u is None:
                raise TeamError("rejected", "연결 코드가 맞지 않습니다")
            d = db.execute("SELECT device_gen FROM devices WHERE user=?", (u["name"],)).fetchone()
            gen = (d["device_gen"] if d else 0) + 1
            db.execute("INSERT INTO devices (user, device_gen, device, linked_t, pose_seq) VALUES (?,?,?,?,0) "
                       "ON CONFLICT(user) DO UPDATE SET device_gen=excluded.device_gen, device=excluded.device, "
                       "linked_t=excluded.linked_t, pose_seq=0", (u["name"], gen, str(device)[:40], self.now()))
            self.store.add_event(db, "device", u["name"], device=str(device)[:40], device_gen=gen)
            return {"status": "ok", "user": u["name"], "device_gen": gen}
        return self._write(req_id, {"link": link_code, "device": device}, fn)

    def leave(self, token, req_id=None):
        def fn(db):
            u = self._user(db, token)
            db.execute("UPDATE users SET left_t=? WHERE name=?", (self.now(), u["name"]))
            self.store.add_event(db, "leave", u["name"])
            return {"status": "ok"}
        return self._write(req_id, {"leave": token}, fn)

    def heartbeat(self, token):
        with self.store.tx() as db:
            try:
                u = self._user(db, token)
            except TeamError as e:
                return e.result()
            db.execute("UPDATE users SET heartbeat_t=? WHERE name=?", (self.now(), u["name"]))
            self._sweep(db)
            return {"status": "ok", "server_now": round(self.now(), 2)}

    def pose(self, token, device_gen, pose_seq, pose, t_obs=None, scene=None, map_version="", localized=True,
             uncertain=False):
        """A pose of the user's device: taken only from the device of the current generation and in order; a pose
        sent again does not make it fresher (3: 수명 따로)."""
        with self.store.tx() as db:
            try:
                u = self._user(db, token)
            except TeamError as e:
                return e.result()
            d = db.execute("SELECT * FROM devices WHERE user=?", (u["name"],)).fetchone()
            if d is None or int(device_gen) != d["device_gen"]:
                return {"status": "stale_device", "reason": "지금 묶인 기기가 아닙니다", "device_gen": d and d["device_gen"]}
            if int(pose_seq) <= (d["pose_seq"] or 0):
                return {"status": "old", "pose_seq": d["pose_seq"]}
            db.execute("UPDATE devices SET pose=?, pose_seq=?, pose_t_obs=?, pose_recv_t=?, map_version=?, localized=?, "
                       "uncertain=? WHERE user=?", (json.dumps([round(float(v), 3) for v in pose]), int(pose_seq),
                                                    t_obs if t_obs is not None else self.now(), self.now(),
                                                    map_version, int(bool(localized)), int(bool(uncertain)), u["name"]))
            db.execute("UPDATE users SET heartbeat_t=? WHERE name=?", (self.now(), u["name"]))
            return {"status": "ok"}

    def users(self):
        """Everyone in the team: role, device generation, pose and how old it is, contact, assignments."""
        now = self.now()
        out = []
        for u in self.store.all("SELECT * FROM users WHERE left_t IS NULL ORDER BY joined_t"):
            d = self.store.one("SELECT * FROM devices WHERE user=?", (u["name"],))
            pose_age = round(now - d["pose_t_obs"], 1) if d and d["pose_t_obs"] else None
            out.append({"name": u["name"], "role": u["role"], "device_gen": d and d["device_gen"],
                        "pose": json.loads(d["pose"]) if d and d["pose"] else None, "pose_age_s": pose_age,
                        "pose_fresh": pose_age is not None and pose_age <= POSE_FRESH_S,
                        "contact": "ok" if now - (u["heartbeat_t"] or 0) <= CONTACT_S else "lost",
                        "assignments": [a["assignment_id"] for a in self.store.all(
                            "SELECT assignment_id FROM assignments WHERE owner=? AND status='active'", (u["name"],))]})
        return out

    # ------------------------------------------------------------ assignments (3)
    def assign(self, token, req_id, owner, mission_id, kind, target_id, scene, map_version=None, ttl_s=ASSIGN_TTL_S):
        """Give a target to a user until a time. A user takes targets for themselves (a mission they started); giving
        one to someone else is the leader's. A target another user holds now is answered 'taken'."""
        map_version = self.map_versions.get(scene, "") if map_version is None else map_version

        def fn(db):
            u = self._user(db, token)
            self._sweep(db)
            if owner != u["name"] and u["role"] != "leader":
                raise TeamError("rejected", "다른 사람에게 배정하는 것은 지휘자만 할 수 있습니다")
            if db.execute("SELECT 1 FROM users WHERE name=? AND left_t IS NULL", (owner,)).fetchone() is None:
                raise TeamError("rejected", f"{owner}은(는) 참가하지 않았습니다")
            cur = db.execute("SELECT * FROM assignments WHERE scene=? AND target_id=? AND status='active'",
                             (scene, target_id)).fetchone()
            if cur is not None and cur["owner"] != owner:
                return {"status": "taken", "owner": cur["owner"], "assignment_id": cur["assignment_id"]}
            if cur is not None:
                return {"status": "ok", **self._assignment(cur, self.now())}
            aid, now = f"a{secrets.token_hex(4)}", self.now()
            db.execute("INSERT INTO assignments VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (aid, 1, owner, mission_id, kind, target_id, scene, map_version, now + ttl_s, "active", now))
            self.store.add_event(db, "assignment", u["name"], scene, map_version, assignment_id=aid, revision=1,
                                 owner=owner, target_id=target_id, mission_kind=kind, status="active")
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (aid,)).fetchone()
            return {"status": "ok", **self._assignment(a, now)}
        return self._write(req_id, {"assign": [owner, mission_id, kind, target_id, scene, map_version]}, fn)

    def renew(self, token, req_id, assignment_id, expected_revision, ttl_s=ASSIGN_TTL_S):
        """The owner keeps the target longer; only for the revision the owner has (one taken back is not revived)."""
        def fn(db):
            u = self._user(db, token)
            self._sweep(db)
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (assignment_id,)).fetchone()
            if a is None or a["owner"] != u["name"]:
                raise TeamError("rejected", "내 배정이 아닙니다")
            if a["revision"] != int(expected_revision) or a["status"] != "active":
                return {"status": "conflict", "reason": "배정이 바뀌었습니다", **self._assignment(a, self.now())}
            db.execute("UPDATE assignments SET revision=revision+1, expires_at=?, t=? WHERE assignment_id=?",
                       (self.now() + ttl_s, self.now(), assignment_id))
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (assignment_id,)).fetchone()
            return {"status": "ok", **self._assignment(a, self.now())}
        return self._write(req_id, {"renew": [assignment_id, expected_revision]}, fn)

    def reassign(self, token, req_id, assignment_id, new_owner, expected_revision, ttl_s=ASSIGN_TTL_S):
        """The leader gives a target (one taken back, or still active) to another user: revision up."""
        def fn(db):
            u = self._user(db, token)
            self._sweep(db)
            if u["role"] != "leader":
                raise TeamError("rejected", "배정을 옮기는 것은 지휘자만 할 수 있습니다")
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (assignment_id,)).fetchone()
            if a is None:
                raise TeamError("rejected", "없는 배정입니다")
            if a["revision"] != int(expected_revision):
                return {"status": "conflict", "reason": "배정이 바뀌었습니다", **self._assignment(a, self.now())}
            if a["status"] not in ("active", "reclaimed"):
                raise TeamError("rejected", f"이미 끝난 배정입니다({a['status']})")
            db.execute("UPDATE assignments SET owner=?, revision=revision+1, status='active', expires_at=?, t=? "
                       "WHERE assignment_id=?", (new_owner, self.now() + ttl_s, self.now(), assignment_id))
            self.store.add_event(db, "assignment", u["name"], a["scene"], a["map_version"],
                                 assignment_id=assignment_id, revision=a["revision"] + 1, owner=new_owner,
                                 target_id=a["target_id"], status="active", previous_owner=a["owner"])
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (assignment_id,)).fetchone()
            return {"status": "ok", **self._assignment(a, self.now())}
        return self._write(req_id, {"reassign": [assignment_id, new_owner, expected_revision]}, fn)

    def assignments(self, owner=None, scene=None):
        with self.store.tx() as db:
            self._sweep(db)
        rows = self.store.all("SELECT * FROM assignments WHERE (? IS NULL OR owner=?) AND (? IS NULL OR scene=?) "
                              "ORDER BY t", (owner, owner, scene, scene))
        now = self.now()
        return [self._assignment(a, now) for a in rows]

    # ------------------------------------------------------------ reports: progress, observations, facts (6.4)
    def report(self, token, req_id, event_id, target_id, scene, result, assignment_id=None, assignment_revision=None,
               mission_id=None, map_version=None, t_obs=None, text="", device_gen=None):
        """What a user saw or did at a target, with the assignment fixed when the user started speaking (6.10).
        The observation is kept once (event_id); the assignment's progress moves only if that assignment is still the
        user's at that revision; a late report (taken back, given to another) stays an observation of its target and
        changes no one's target. Facts are made from the observations: a 'not found' does not make a thing absent."""
        if result not in RESULTS:
            return {"status": "rejected", "reason": f"result must be one of {RESULTS}"}
        map_version = self.map_versions.get(scene, "") if map_version is None else map_version
        body = {"event_id": event_id, "target_id": target_id, "scene": scene, "result": result,
                "assignment": [assignment_id, assignment_revision], "text": text}

        ref, cand = None, None
        cur_v = self.map_versions.get(scene, "")
        if self.translate is not None and map_version and map_version != cur_v and not str(target_id).startswith("area:"):
            # a report made on another version: its object as of then (6.2); one = that object now, several = the
            # object was split since: kept as an observation of the old id with the candidates, no fact changed
            cand = self.translate(scene, map_version, target_id)
            if len(cand) == 1 and cand[0] != target_id:
                ref, target_id = target_id, cand[0]

        def fn(db):
            nonlocal target_id
            u = self._user(db, token)
            self._sweep(db)
            old = db.execute("SELECT * FROM observations WHERE event_id=?", (event_id,)).fetchone()
            if old is not None:  # the same report under another request number (a device resending its queue)
                return {"status": "duplicate", "obs_id": old["obs_id"], "applied": bool(old["applied"]), "why": old["why"]}
            now = self.now()
            a = db.execute("SELECT * FROM assignments WHERE assignment_id=?", (assignment_id,)).fetchone() \
                if assignment_id else None
            why = None
            if assignment_id and a is None:
                why = "no_assignment"
            elif a is not None and (a["owner"] != u["name"] or a["revision"] != int(assignment_revision or -1)):
                why = "assignment_changed"
            elif a is not None and a["status"] != "active":
                why = f"assignment_{a['status']}"
            elif a is not None and a["target_id"] != target_id:
                why = "other_target"
            if cand is not None and len(cand) != 1:
                why = "ambiguous_target" if cand else "target_gone"
            applied = a is not None and why is None
            cur = db.execute(
                "INSERT INTO observations (event_id, observer, device_gen, scene, map_version, target_id, result, text, "
                "t_obs, t_recv, assignment_id, assignment_revision, mission_id, applied, why, ref) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (event_id, u["name"], device_gen, scene, map_version, target_id, result, text,
                 t_obs if t_obs is not None else now, now, assignment_id, assignment_revision, mission_id,
                 int(applied), why, ref))
            obs = cur.lastrowid
            if applied:
                db.execute("INSERT INTO task_progress (assignment_id, revision, target_id, result, text, by, t, obs_id) "
                           "VALUES (?,?,?,?,?,?,?,?)", (assignment_id, a["revision"], target_id, result, text,
                                                        u["name"], now, obs))
                if result in DONE:
                    db.execute("UPDATE assignments SET status='done', t=? WHERE assignment_id=?", (now, assignment_id))
            if cand is not None and len(cand) != 1:  # which object it was is not known: no fact moves
                self.store.add_event(db, "observation", u["name"], scene, map_version, event_id=f"obs:{event_id}",
                                     target_id=target_id, result=result, applied=False, why=why, candidates=cand)
                return {"status": "observation_only", "obs_id": obs, "applied": False, "why": why,
                        "candidates": cand}
            fact = self._fact(db, scene, target_id)
            self.store.add_event(db, "observation", u["name"], scene, map_version, event_id=f"obs:{event_id}",
                                 target_id=target_id, result=result, applied=applied, why=why, fact=fact["state"],
                                 **({"ref": ref} if ref else {}))
            return {"status": "applied" if applied else "observation_only", "obs_id": obs, "applied": applied,
                    "why": why, "fact": fact, **({"ref": ref} if ref else {})}
        return self._write(req_id, body, fn)

    def _fact(self, db, scene, target_id):
        """The state of a target from its observations, the latest of each observer: seen by all = present, not seen
        by all = not_detected (absence is not confirmed by a search), both = needs_check."""
        rows = db.execute("SELECT * FROM observations WHERE scene=? AND target_id=? AND result IN "
                          "('found','not_found') ORDER BY t_obs", (scene, target_id)).fetchall()
        last = {}
        for r in rows:
            last[r["observer"]] = r
        res = {r["result"] for r in last.values()}
        state = "unknown" if not res else "present" if res == {"found"} else \
            "not_detected" if res == {"not_found"} else "needs_check"
        ev = [r["obs_id"] for r in last.values()]
        db.execute("INSERT OR REPLACE INTO facts VALUES (?,?,?,?,?)", (scene, target_id, state, json.dumps(ev), self.now()))
        return {"target_id": target_id, "state": state, "evidence": ev}

    def facts(self, scene):
        return [{"target_id": r["target_id"], "state": r["state"], "evidence": json.loads(r["evidence"])}
                for r in self.store.all("SELECT * FROM facts WHERE scene=?", (scene,))]

    def observations(self, scene=None, target_id=None):
        return [dict(r) for r in self.store.all(
            "SELECT * FROM observations WHERE (? IS NULL OR scene=?) AND (? IS NULL OR target_id=?) ORDER BY obs_id",
            (scene, scene, target_id, target_id))]

    # ------------------------------------------------------------ commands: proposed, then confirmed (2.1)
    def command(self, token, req_id, scene, kind, args=None, map_version=None, expected_revision=None):
        """A command a model or a page proposes; the server checks role, map version and revision and answers a
        CommandResult {status: ok / rejected / conflict / stale_map, revision, reason}.
        rally_set {area_id, name, anchor}: the leader's (an open team: anyone). Recommending a rally point is a
        read, not a command: it changes nothing."""
        args = dict(args or {})
        mv = self.map_versions.get(scene, "")

        def fn(db):
            u = self._user(db, token)
            if map_version is not None and mv and map_version != mv:
                return {"status": "stale_map", "reason": f"지도 판이 다릅니다(서버 {mv})", "map_version": mv}
            if kind in ("rally_set", "rally_clear"):
                if u["role"] != "leader":
                    return {"status": "rejected", "reason": "재집결 지점은 지휘자만 정할 수 있습니다"}
                r = db.execute("SELECT * FROM rally WHERE scene=?", (scene,)).fetchone()
                rev = r["revision"] if r else 0
                if expected_revision is not None and int(expected_revision) != rev:
                    return {"status": "conflict", "revision": rev, "reason": "재집결 지점이 그사이 바뀌었습니다"}
                if kind == "rally_clear":
                    db.execute("UPDATE rally SET area_id=NULL, name=NULL, anchor=NULL, revision=?, by=?, t=? "
                               "WHERE scene=?", (rev + 1, u["name"], self.now(), scene))
                    self.store.add_event(db, "rally", u["name"], scene, mv, name=None, revision=rev + 1)
                    return {"status": "ok", "revision": rev + 1}
                if not args.get("name"):
                    return {"status": "rejected", "reason": "어디를 재집결 지점으로 할지 필요합니다"}
                db.execute("INSERT OR REPLACE INTO rally VALUES (?,?,?,?,?,?,?,?)",
                           (scene, args.get("area_id"), args["name"], json.dumps(args.get("anchor")), mv, rev + 1,
                            u["name"], self.now()))
                self.store.add_event(db, "rally", u["name"], scene, mv, name=args["name"], area_id=args.get("area_id"),
                                     revision=rev + 1)
                return {"status": "ok", "revision": rev + 1, "name": args["name"]}
            if kind == "block_clear":  # the executor opens the passage (spatial/tools.py Blocks.clear) after this
                if u["role"] != "leader":
                    return {"status": "rejected", "reason": "막힌 곳을 푸는 것은 지휘자만 할 수 있습니다(현장 재확인은 지휘자에게 알려 주세요)"}
                self.store.add_event(db, "command", u["name"], scene, mv, command=kind, block_id=args.get("block_id"))
                return {"status": "ok", "block_id": args.get("block_id")}
            return {"status": "rejected", "reason": f"모르는 명령입니다: {kind}"}
        return self._write(req_id, {"command": [scene, kind, args, map_version, expected_revision]}, fn)

    # ------------------------------------------------------------ map versions (4.2, 6.14: publish, roll back)
    def current_map(self, scene):
        r = self.store.one("SELECT * FROM publication WHERE scene=? ORDER BY activation_id DESC LIMIT 1", (scene,))
        return None if r is None else dict(r)

    def activate(self, token, req_id, scene, map_version, kind="publish", expected_activation=None, force=False):
        """The leader makes map_version the scene's current one (kind 'publish', or 'rollback' to an earlier one: a new
        activation too). Refused while assignments of the scene are active (6.8: the first operation switches after
        the team's missions), unless force; 'conflict' when another activation came first."""
        def fn(db):
            u = self._user(db, token)
            self._sweep(db)
            if u["role"] != "leader":
                raise TeamError("rejected", "지도 판을 바꾸는 것은 지휘자만 할 수 있습니다")
            cur = db.execute("SELECT * FROM publication WHERE scene=? ORDER BY activation_id DESC LIMIT 1",
                             (scene,)).fetchone()
            cur_id = cur["activation_id"] if cur else 0
            if expected_activation is not None and int(expected_activation) != cur_id:
                return {"status": "conflict", "activation_id": cur_id, "reason": "그사이 다른 판이 발행되었습니다"}
            n = db.execute("SELECT COUNT(*) FROM assignments WHERE scene=? AND status='active'", (scene,)).fetchone()[0]
            if n and not force:
                return {"status": "rejected", "reason": f"진행 중인 배정이 {n}개 있습니다. 임무가 끝난 뒤 바꿉니다"}
            cutoff = db.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()[0]
            cur2 = db.execute("INSERT INTO publication (scene, map_version, base_activation_id, kind, cutoff_seq, by, t) "
                              "VALUES (?,?,?,?,?,?,?)", (scene, map_version, cur_id or None, kind, cutoff, u["name"],
                                                          self.now()))
            aid = cur2.lastrowid
            self.store.add_event(db, "map_activated", u["name"], scene, map_version, activation_id=aid,
                                 previous=cur["map_version"] if cur else None, how=kind)
            self.map_versions[scene] = map_version
            return {"status": "ok", "activation_id": aid, "map_version": map_version,
                    "previous": cur["map_version"] if cur else None}
        return self._write(req_id, {"activate": [scene, map_version, kind, expected_activation, force]}, fn)

    def set_active_map(self, token, scene, map_version, device_gen=None):
        """The version a user's device really uses now (it may lag behind the published one)."""
        with self.store.tx() as db:
            u = self._user(db, token)
            db.execute("INSERT OR REPLACE INTO active_maps VALUES (?,?,?,?,?)",
                       (u["name"], scene, device_gen, map_version, self.now()))

    def active_maps(self, scene):
        return {r["user"]: dict(r) for r in self.store.all("SELECT * FROM active_maps WHERE scene=?", (scene,))}

    def rally(self, scene):
        r = self.store.one("SELECT * FROM rally WHERE scene=?", (scene,))
        if r is None or r["name"] is None:
            return None
        return {"name": r["name"], "area_id": r["area_id"], "anchor": json.loads(r["anchor"] or "null"),
                "map_version": r["map_version"], "revision": r["revision"], "by": r["by"], "t": r["t"]}
