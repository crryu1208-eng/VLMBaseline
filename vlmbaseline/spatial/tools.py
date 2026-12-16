"""Spatial queries over a scene graph, computed in code (the VLM only picks the query and phrases the answer).

    idx = SpatialIndex(load_export("data/library_merged"))
    idx.count("chair"); idx.nearest("O817", "potted plant"); idx.route("O817", "O834")

Distances are horizontal (x, y). Walking distances follow the 2D floor places of the graph (Dijkstra over
place-place edges); an object is reached through the place it is attached to.
Every tool returns a JSON-serialisable dict; TOOLS holds their function-calling schemas.
"""
from __future__ import annotations

import heapq
import re
import time
from collections import Counter, defaultdict

import numpy as np

from vlmbaseline.scene import Scene
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.names import ALIAS, KO, RELATED
from vlmbaseline.spatial.search import rank


def _bi(s):
    """Two-character pieces of a text without spaces (single characters match too easily)."""
    s = re.sub(r"\s+", "", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)} - _COMMON


_COMMON = {"공간", "구역", "있는", "는곳", "있어", "어디", "가는", "으로", "까지"}  # too common to tell areas apart

# visible states that call for an action (augment/describe_objects.py STATES); other states are normal
ACTIONS = {
    "잎이 시들거나 누렇게 변함": "물 주기 또는 식물 교체",
    "거의 가득 참": "쓰레기통 비우기",
    "넘침": "쓰레기통 바로 비우기",
    "물건이 어지럽게 놓여 있음": "책상 위 정리",
    "어지러움": "선반 정리",
    "위에 물건이 쌓여 있음": "위에 쌓인 물건 정리",
    "이상이 보임": "상태 점검",
    "열림": "닫혀 있어야 하면 닫기",
}

KO_LABEL = {**{v: k for k, v in KO.items()}, **ALIAS}


def action_of(o):
    """The action an object's visible state calls for, or None (states as seen when the scene was recorded)."""
    v = o.vlm or {}
    st = v.get("상태")
    if not st:
        return None
    act = ACTIONS.get(st) or ("상태 점검" if "이상" in st else None)
    if o.label in ("door", "glass door") and st == "열림":
        act = None  # open doors are normal
    if v.get("점검_필요"):
        act = (act + "; " if act else "") + (v.get("점검_이유") or "점검")
    return act
SKIP_LANDMARK = {"book", "paper", "sticky note", "document", "folder", "ceiling light"}
NO_WAY = "막힌 곳 때문에 갈 수 있는 길이 없습니다"
ISLAND = "본 지도와 이어지지 않은 곳이라 안내할 수 없습니다"
# a piece of the place graph apart from the main one and this small is an island (6.13): left out of where the user
# is placed, never a goal; a person decides about it (the gate lists them)
ISLAND_MAX = 10


class Blocks:
    """Blocked passages of one map ('막혔어'), shared by every route computation: SpatialIndex._dijkstra does not
    enter their places, so guidance, search, recon, evacuation, rally and going to another user all avoid them.

    A record: block_id, map_version (as given by the caller), places (closed place ids), segment (the two end xy of
    the blocked stretch, to find it again on another map), xy (the point it was reported at), reporter, t_obs,
    status ('active' | 'recheck' | 'cleared'), revision (the revision of its last change). Every change bumps
    revision; Followers and missions compare it to re-plan. 'recheck' (not confirmed for long) still closes: a block
    ends only when cleared by id (re-check on site, or the leader), and no record is deleted."""

    def __init__(self, prefix=""):
        self.records, self.revision, self._n, self._closed = {}, 0, 0, (-1, frozenset())
        self.prefix = prefix  # of new ids: a device names its blocks apart from the server's and the other devices'

    def add(self, places, segment=None, xy=None, reporter=None, t_obs=None, map_version="", block_id=None):
        """A new block; the same block_id again (a resent report) returns the record as it is."""
        if block_id is not None and block_id in self.records:
            return self.records[block_id]
        self._n += 1
        self.revision += 1
        bid = block_id if block_id is not None else f"{self.prefix}B{self._n}"
        r2 = lambda v: [round(float(v[0]), 2), round(float(v[1]), 2)]
        rec = {"block_id": bid, "map_version": map_version or "", "places": sorted(places),
               "segment": [r2(v) for v in segment] if segment is not None else None,
               "xy": r2(xy) if xy is not None else None, "reporter": reporter,
               "t_obs": float(t_obs) if t_obs is not None else time.time(), "status": "active",
               "revision": self.revision}
        self.records[bid] = rec
        return rec

    def set_status(self, block_id, status, by=None):
        """'cleared' (open again), 'recheck' (still closed, needs a look) or 'active'; KeyError for an unknown id."""
        if status not in ("active", "recheck", "cleared"):
            raise ValueError("status must be active, recheck or cleared")
        rec = self.records[block_id]
        if rec["status"] != status:
            self.revision += 1
            rec.update(status=status, revision=self.revision, **({"by": by} if by else {}))
        return rec

    def clear(self, block_id, by=None):
        return self.set_status(block_id, "cleared", by)

    def reset(self):
        """Forget every block (benchmarks and tests between trials; in the field a block is cleared by id)."""
        self.records = {}
        self.revision += 1

    def active(self):
        return [r for r in self.records.values() if r["status"] != "cleared"]

    def closed_places(self):
        if self._closed[0] != self.revision:
            self._closed = (self.revision, frozenset(p for r in self.active() for p in r["places"]))
        return self._closed[1]

    def find(self, places):
        """The latest record with exactly these places, cleared ones too, or None (a block passed around without
        its id: a cleared one must not come back from an old copy)."""
        ps = sorted(places)
        return next((r for r in reversed(list(self.records.values())) if r["places"] == ps), None)


class SpatialIndex:
    def __init__(self, scene: Scene, encoder=None):
        self.s = scene
        self.encoder = encoder  # search.TextEncoder for free-text search (optional)
        self.obj = {o.symbol: o for o in scene.objects}
        self.place = {p.id: p for p in scene.places}
        self.adj = defaultdict(list)
        for a, b in scene.edges:
            if a in self.place and b in self.place:
                d = float(np.linalg.norm(self.place[a].center[:2] - self.place[b].center[:2]))
                self.adj[a].append((b, d))
                self.adj[b].append((a, d))
        self.on_place = defaultdict(list)
        for o in scene.objects:
            self.on_place[o.place].append(o)
        self.labels = Counter(o.label for o in scene.objects)
        # areas (scene.areas, from attach_areas before building the index): place -> area id
        self.area_of = {p: a for a, r in scene.areas.items() for p in r.get("places", [])}
        self.pose = None  # (x, y, yaw) of the user, set by set_pose(); enables around_me / guide_me
        self.rally_at = None  # the rally point set in the conversation (mission.rally_plan): {'kind', 'ref', 'name'}
        self.blocks = Blocks()  # blocked passages: no route enters their places
        self.islands = self._islands()

    def _islands(self):
        seen, comps = set(), []
        for s in self.adj:
            if s in seen:
                continue
            stack, comp = [s], set()
            while stack:
                u = stack.pop()
                if u not in comp:
                    comp.add(u)
                    stack.extend(v for v, _ in self.adj[u] if v not in comp)
            seen |= comp
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        return frozenset(p for c in comps[1:] if len(c) <= ISLAND_MAX for p in c)

    def set_pose(self, x, y, yaw):
        """User position (m, world) and heading (radians from the world x axis)."""
        self.pose = (float(x), float(y), float(yaw))

    def set_pose_from_keyframe(self, kf):
        self.pose = nav.pose_from_T(kf.world_T_sensor)

    # ---------------------------------------------------------------- helpers
    def _o(self, sym):
        o = self.obj.get(str(sym).strip().upper())
        if o is None:
            raise KeyError(f"no object {sym}")
        return o

    def _match(self, label):
        label = label.strip().lower()
        label = KO_LABEL.get(label, label)  # a Korean name ('안내판') stands for its label ('sign')
        hit = [o for o in self.s.objects if o.label == label]
        if not hit:  # 'plant' also finds 'potted plant', 'cabinet' finds 'filing cabinet'
            hit = [o for o in self.s.objects if label in o.label or o.label in label]
        return hit

    @staticmethod
    def _xy(o):
        return [round(float(o.center[0]), 2), round(float(o.center[1]), 2)]

    def _brief(self, o, ref=None):
        r = {"symbol": o.symbol, "label": o.label, "xy": self._xy(o), "top_z": round(float(o.center[2] + o.size[2] / 2), 2)}
        if o.vlm:
            r["name"] = o.vlm.get("이름")
        if ref is not None:
            r["dist_m"] = round(float(np.linalg.norm(o.center[:2] - ref.center[:2])), 2)
        return r

    def _dijkstra(self, src, closed=None):
        """Walking m and predecessors from place src over the open places: the places of the blocks (or of closed,
        () = ignore the blocks) are never entered; src itself always is (the user may stand in one)."""
        closed = self.blocks.closed_places() if closed is None else closed
        dist, prev, pq = {src: 0.0}, {}, [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in self.adj[u]:
                if v not in closed and d + w < dist.get(v, 1e18):
                    dist[v], prev[v] = d + w, u
                    heapq.heappush(pq, (d + w, v))
        return dist, prev

    def _path(self, prev, a, b):
        path, u = [b], b
        while u != a:
            u = prev[u]
            path.append(u)
        return path[::-1]

    def _no_way(self, src, place, **out):
        """A goal place not reached from src: 'blocked' when the blocks are why (the place is closed, or it is
        reached when they are ignored); never a route through them."""
        if place in self.islands:
            return {**out, "reachable": False, "island": True, "error": ISLAND}
        blocked = place in self.blocks.closed_places() or place in self._dijkstra(src, closed=())[0]
        return {**out, "reachable": False, **({"blocked": True, "error": NO_WAY} if blocked else {})}

    def report_block(self, pose, ahead=None, block_r=1.5, near_m=1.5, reporter=None, map_version="", t_obs=None):
        """'막혔어' from a user: close the blocked passage and return its record, or {'error'} when the spot cannot be
        placed. ahead = (point, places): the route point the user means (a little ahead of them) and the places of
        their route still ahead, in order (Follower.ahead). The anchor is the place nearest the point among the route
        places and their neighbours (one graph edge), never one elsewhere: the nearest place overall can be a
        passage behind a wall. Without a route the anchor
        is the place nearest the user, only within near_m (no guessing a direction). Closed: the open places within
        block_r m walking of the anchor, except the user's own place when the block is ahead on a route."""
        x, y = float(pose[0]), float(pose[1])
        me, closed = self._pose_place(pose), self.blocks.closed_places()
        if ahead is not None:
            point, places = ahead
            # the route places and their graph neighbours (an edge is open floor, never through a wall): in a wide
            # corridor the straightened route the user walks runs between rows of places
            cand = list(dict.fromkeys(list(places) + [v for q in places for v, _ in self.adj[q]]))
            cand = [q for q in cand if q != me and q not in closed]
            if not cand:
                return {"error": "경로 앞에 막을 곳이 없습니다"}
            at = min(cand, key=lambda q: float(np.linalg.norm(self.place[q].center[:2] - point)))
        else:
            ids = [q for q in self.adj if q not in closed]
            c = np.array([self.place[q].center[:2] for q in ids])
            d = np.linalg.norm(c - [x, y], axis=1)
            if not ids or d.min() > near_m:
                return {"error": "막힌 곳의 위치를 정할 수 없습니다. 안내를 받는 중에 말하거나 막힌 곳 바로 앞에서 말해 주세요."}
            at, point = ids[int(d.argmin())], None
        d, _ = self._dijkstra(at)
        shut = {q for q, w in d.items() if w <= block_r} - ({me} if ahead is not None else set())
        on_route = [q for q in (places if ahead is not None else []) if q in shut] or [at]
        seg = [self.place[on_route[0]].center[:2], self.place[on_route[-1]].center[:2]]
        return self.blocks.add(shut, seg, point if point is not None else self.place[at].center[:2], reporter,
                               t_obs, map_version)

    def _pose_place(self, pose=None):
        """Graph place closest to the user (or to pose; only places with edges, so routes exist; not an island)."""
        x, y, _ = pose if pose is not None else self.pose
        ids = [p for p in self.adj if p not in self.islands] or list(self.adj)
        c = np.array([self.place[p].center[:2] for p in ids])
        return ids[int(np.linalg.norm(c - [x, y], axis=1).argmin())]

    def _rel(self, o):
        x, y, yaw = self.pose
        v = o.center[:2] - [x, y]
        a = nav.rel_angle(yaw, v)
        return {"direction": nav.direction_word(a), "clock": nav.clock(a),
                "dist_m": round(float(np.linalg.norm(v)), 1)}

    def _area_brief(self, aid):
        r = self.s.areas.get(aid)
        if r is None:
            return None
        return {"area": aid, "name": r.get("이름"), "kind": r.get("종류")}

    def _area_arg(self, area):
        """Area by id or by name / description text."""
        if not self.s.areas:
            raise ValueError("구역 정보가 없습니다")
        a = str(area).strip()
        if re.fullmatch(r"\d+", a) and int(a) in self.s.areas:
            return int(a)
        exact = [k for k, r in self.s.areas.items() if r.get("이름") == a]
        if len(exact) == 1:
            return exact[0]
        best = self.areas(query=a, k=5)["areas"]
        if not best or best[0]["score"] < 1:
            raise KeyError(f"no area matching {area}")
        tie = [b["name"] for b in best if b["score"] == best[0]["score"]]
        if len(tie) > 1:  # e.g. '열람 공간' fits several areas: do not pick one at random
            raise ValueError(f"'{area}'에 맞는 구역이 여러 개입니다: {', '.join(tie)}. 사용자가 말한 구역 이름 전체로 다시 호출하세요.")
        return best[0]["area"]

    def _need_pose(self):
        if self.pose is None:
            raise ValueError("현재 위치를 모릅니다. 출발 물체의 기호가 필요합니다.")

    # ---------------------------------------------------------------- tools
    def list_labels(self):
        return {"labels": dict(self.labels.most_common())}

    def _related(self, label, hit, brief=False):
        """Objects of the labels related to this one (names.RELATED: 'sign' -> 'sign stand'), not in hit."""
        lab = KO_LABEL.get(label.strip().lower(), label.strip().lower())
        out = {}
        for r in RELATED.get(lab, ()):
            objs = [o for o in self.s.objects if o.label == r and o not in hit]
            if objs:
                out[r] = {"count": len(objs), "objects": [self._brief(o) if brief else o.symbol for o in objs]}
        return {"related": out, "note": "related = other labels worth naming besides; not part of the count"} \
            if out else {}

    def _in_area(self, hit, area):
        """Objects of hit in the area (id or name), the area's name; (hit, None) when no area is given."""
        if area in (None, ""):
            return hit, None
        aid = self._area_arg(area)
        return [o for o in hit if self.area_of.get(o.place) == aid], self.s.areas[aid].get("이름") or f"구역 {aid}"

    def count(self, label, area=None):
        """area (not in the schema: set by the agent for '여기 X 몇 개?' when the user's area is known) = only the
        objects in that area, with the floor's count besides."""
        hit = self._match(label)
        sub, an = self._in_area(hit, area)
        r = {"label": label, "count": len(sub), "matched_labels": sorted({o.label for o in sub}),
             "objects": [o.symbol for o in sub], **self._related(label, hit)}
        if an is not None:
            r.update(area=an, floor_count=len(hit))
        return r

    def find(self, label, area=None):
        hit = self._match(label)
        sub, an = self._in_area(hit, area)
        r = {"label": label, "objects": [self._brief(o) for o in sub], **self._related(label, hit, brief=True)}
        if an is not None:
            r.update(area=an, floor_count=len(hit))
        return r

    def object_info(self, symbol):
        o = self._o(symbol)
        near = sorted((x for x in self.s.objects if x is not o and x.label not in SKIP_LANDMARK),
                      key=lambda x: np.linalg.norm(x.center[:2] - o.center[:2]))[:4]
        r = self._brief(o)
        r.update(size_m=[round(float(v), 2) for v in o.size], area=self._area_brief(self.area_of.get(o.place)),
                 nearby=[self._brief(x, o) for x in near])
        if o.vlm:
            r["description"] = o.vlm
        return r

    def search(self, query, k=5):
        """Objects matching a free-text description (Korean or English)."""
        out = []
        for score, o, parts in rank(self.s.objects, query, self.encoder, int(k)):
            b = self._brief(o)
            if o.vlm:
                b.update(state=o.vlm.get("상태"), uses=o.vlm.get("용도"), summary=o.vlm.get("설명"))
            b["match"] = parts
            out.append(b)
        return {"query": query, "objects": out}

    def inventory(self, label=None):
        """Objects whose visible state calls for an action (cleaning, tidying, repair), with the action, and the
        number of objects per state; states are as seen when the scene was recorded."""
        objs = [o for o in self.s.objects if label is None or o.label == label]
        todo, states, unknown = [], Counter(), 0
        for o in objs:
            v = o.vlm or {}
            st = v.get("상태")
            if not st:
                unknown += 1
                continue
            states[f"{o.label}: {st}"] += 1
            act = action_of(o)
            if act:
                todo.append({"symbol": o.symbol, "label": o.label, "name": v.get("이름"), "state": st, "action": act})
        return {"actionable": todo, "state_counts": dict(states.most_common()), "not_described": unknown,
                "note": "only 'actionable' objects need work; states are as seen when the scene was recorded"}

    def nearest(self, symbol, label, k=1):
        o = self._o(symbol)
        hit = [x for x in self._match(label) if x is not o]
        hit.sort(key=lambda x: np.linalg.norm(x.center[:2] - o.center[:2]))
        return {"from": symbol, "label": label, "nearest": [self._brief(x, o) for x in hit[:int(k)]]}

    def distance(self, a, b):
        oa, ob = self._o(a), self._o(b)
        straight = float(np.linalg.norm(oa.center[:2] - ob.center[:2]))
        dist, _ = self._dijkstra(oa.place)
        walk = dist.get(ob.place)
        return {"a": a, "b": b, "straight_m": round(straight, 2),
                "walking_m": round(walk, 2) if walk is not None else None}

    def extreme(self, kind):
        key = {"largest": lambda o: float(np.prod(o.size)), "highest": lambda o: float(o.center[2] + o.size[2] / 2),
               "lowest": lambda o: -float(o.center[2] - o.size[2] / 2), "smallest": lambda o: -float(np.prod(o.size))}
        if kind not in key:
            raise KeyError(f"kind must be one of {sorted(key)}")
        o = max(self.s.objects, key=key[kind])
        return {"kind": kind, "object": self._brief(o)}

    def route(self, start, goal):
        """Walking route between two objects: length, and the landmarks passed in order."""
        a, b = self._o(start), self._o(goal)
        dist, prev = self._dijkstra(a.place)
        if b.place not in dist:
            return self._no_way(a.place, b.place, start=start, goal=goal)
        path, u = [b.place], b.place
        while u != a.place:
            u = prev[u]
            path.append(u)
        path.reverse()
        pts = np.array([self.place[p].center[:2] for p in path])
        along = np.array([dist[p] for p in path])
        near = []  # objects within 1.5 m of the path, at the distance along the path where they are passed
        for o in self.s.objects:
            if o.symbol in (start, goal) or o.label in SKIP_LANDMARK or o.label == b.label:
                continue
            d = np.linalg.norm(pts - o.center[:2], axis=1)
            if d.min() <= 1.5:
                near.append((float(along[d.argmin()]), -float(np.prod(o.size)), o))
        near.sort(key=lambda t: (t[0], t[1]))
        marks, last = [], -1e9  # at most one landmark per 2 m, the biggest object there
        for k, (a_m, _, o) in enumerate(near):
            if a_m - last < 2.0:
                continue
            group = [t for t in near[k:] if t[0] - a_m < 2.0]
            o = min(group, key=lambda t: t[1])[2]
            marks.append({"symbol": o.symbol, "label": o.label, "after_m": round(a_m, 1)})
            last = a_m
        return {"start": self._brief(a), "goal": self._brief(b), "reachable": True,
                "walking_m": round(dist[b.place], 2),
                "straight_m": round(float(np.linalg.norm(a.center[:2] - b.center[:2])), 2),
                "landmarks": marks[:8]}

    def guide_to(self, start, label=None, area=None):
        """Nearest object of a label from the start object and the walking route to it; or the route to an area."""
        if area is not None and not label:
            a = self._o(start)
            dist, prev = self._dijkstra(a.place)
            aid = self._area_arg(area)
            saved = self.pose
            try:  # same steps as from a pose, with an unknown heading
                self.pose = (float(a.center[0]), float(a.center[1]), None)
                r = self._guide_area(a.place, dist, prev, aid)
            finally:
                self.pose = saved
            return dict(r, start=self._brief(a))
        if not label:
            raise ValueError("label or area is needed")
        n = self.nearest(start, label)["nearest"]
        if not n:
            return {"start": start, "label": label, "error": "no such object"}
        return self.route(start, n[0]["symbol"])

    SIDES = {"앞": {"앞", "왼쪽 앞", "오른쪽 앞"}, "왼쪽": {"왼쪽", "왼쪽 앞", "왼쪽 뒤"},
             "오른쪽": {"오른쪽", "오른쪽 앞", "오른쪽 뒤"}, "뒤": {"뒤", "왼쪽 뒤", "오른쪽 뒤"}}

    def _area_name_at(self, xy):
        if not self.s.areas:
            return None
        ids = list(self.adj)
        c = np.array([self.place[p].center[:2] for p in ids])
        aid = self.area_of.get(ids[int(np.linalg.norm(c - xy, axis=1).argmin())])
        return (self.s.areas.get(aid) or {}).get("이름")

    def _guide_area(self, src, dist, prev, aid):
        x, y, yaw = self.pose
        if self.area_of.get(src) == aid:
            return {"goal_area": self._area_brief(aid), "already_there": True}
        tgt = self._area_target(dist, aid)
        path = self._path(prev, src, tgt)
        pts = np.vstack([[x, y]] + [self.place[p].center[:2] for p in path])
        lm = [(c.symbol, c.label, (c.vlm or {}).get("이름"), c.center[:2], float(np.prod(c.size)))
              for c in self.s.objects if c.label not in SKIP_LANDMARK]
        st, _ = nav.steps(pts, yaw, lm, area_at=self._area_name_at)
        return {"goal_area": self._area_brief(aid), "walking_m": round(float(np.linalg.norm(pts[1] - pts[0])) + dist[tgt], 1),
                "steps": st[:8]}

    def around_me(self, label=None, side=None, k=8, radius=4.0):
        """Objects around the user with direction relative to the heading (앞, 왼쪽, 오른쪽 뒤 ...);
        side (앞 / 왼쪽 / 오른쪽 / 뒤) keeps only the objects on that side."""
        self._need_pose()
        if side and side not in self.SIDES:
            raise ValueError(f"side must be one of {list(self.SIDES)}")
        x, y, _ = self.pose
        objs = self._match(label) if label else [o for o in self.s.objects if o.label not in SKIP_LANDMARK]
        objs = sorted(objs, key=lambda o: np.linalg.norm(o.center[:2] - [x, y]))
        out = []
        for o in objs:
            r = self._rel(o)
            if r["dist_m"] > float(radius) and out:
                break
            if side and r["direction"] not in self.SIDES[side]:
                continue
            b = {"symbol": o.symbol, "label": o.label}
            if o.vlm and o.vlm.get("이름"):
                b["name"] = o.vlm["이름"]
            b.update(r)
            out.append(b)
            if len(out) >= int(k):
                break
        if side and not out:
            return {"side": side, "objects": [], "note": f"{radius} m 안에서 {side}쪽에 있는 물체가 없습니다"}
        return {"objects": out}

    def guide_me(self, label=None, goal=None, area=None):
        """Turn-by-turn directions from the user's pose to an object (goal symbol), the nearest object of a
        label by walking distance, or an area (id or name)."""
        self._need_pose()
        src = self._pose_place()
        dist, prev = self._dijkstra(src)
        if area is not None and not goal and not label:
            return self._guide_area(src, dist, prev, self._area_arg(area))
        if goal:
            o = self._o(goal)
        elif label:
            cand = [c for c in self._match(label) if c.place in dist]
            if not cand:
                full = self._dijkstra(src, closed=())[0] if self.blocks.active() else {}
                if any(c.place in full for c in self._match(label)):  # there were some, before the blocks
                    return {"label": label, "reachable": False, "blocked": True, "error": NO_WAY}
                return {"label": label, "error": "no reachable object with this label"}
            o = min(cand, key=lambda c: dist[c.place])
        else:
            raise ValueError("label or goal is needed")
        if o.place not in dist:
            return self._no_way(src, o.place, goal=o.symbol)
        x, y, yaw = self.pose
        path = self._path(prev, src, o.place)
        pts = np.vstack([[x, y]] + [self.place[p].center[:2] for p in path] + [o.center[:2]])
        lm = [(c.symbol, c.label, (c.vlm or {}).get("이름"), c.center[:2], float(np.prod(c.size)))
              for c in self.s.objects if c is not o and c.label not in SKIP_LANDMARK and c.label != o.label]
        st, h = nav.steps(pts[:-1], yaw, lm, area_at=self._area_name_at)
        walk = float(np.linalg.norm(pts[1] - pts[0])) + dist[o.place]
        g = self._brief(o)
        g.pop("xy", None)
        g.pop("top_z", None)
        g["now"] = self._rel(o)  # where the goal is from the user now
        last = o.center[:2] - pts[-2]
        if h is not None and np.linalg.norm(last) > 0.7:
            g["at_arrival"] = nav.direction_word(nav.rel_angle(h, last))  # side of the goal at the end
        off = float(np.linalg.norm(pts[1] - pts[0]))
        extra = {"off_floor_m": round(off, 1), "warning": "현재 위치가 지도에 있는 바닥에서 멀리 떨어져 있습니다"} \
            if off > 1.5 else {}
        return {"goal": g, "walking_m": round(walk, 1), "steps": st[:8], **extra,
                "note": "steps are turns relative to the user's heading; 'passing' objects are on that side"}

    def search_mission(self, labels, area=None):
        """Building search from the user's pose: the objects of the labels (in the area) in visiting order; the
        demo server then runs it (spatial/mission.py)."""
        from vlmbaseline.spatial.mission import plan
        self._need_pose()
        return plan(self, labels, area)

    def evacuate(self, goal=None):
        """Evacuation guidance from the user's pose: the nearest exit (or of the given goals) by walking; the demo
        server then guides and re-plans around blocked passages (spatial/mission.py EvacMission)."""
        from vlmbaseline.spatial.mission import evac_plan
        self._need_pose()
        return evac_plan(self, goal)

    def recon_mission(self, areas=None):
        """Area reconnaissance from the user's pose: the areas in visiting order; the demo server then guides, says
        what the map has in each area and records the user's notes (spatial/mission.py ReconMission)."""
        from vlmbaseline.spatial.mission import recon_plan
        self._need_pose()
        return recon_plan(self, areas)

    def rally(self, point=None, mode="go"):
        """Rally point: recommend one (mode 'suggest'), remember one ('set') or guide there ('go'); the mode is set
        by the agent from the question (not in the schema). The demo server runs the guidance (mission.RallyMission)."""
        from vlmbaseline.spatial.mission import rally_plan
        if mode not in ("go", "set", "suggest"):
            raise ValueError("mode must be go, set or suggest")
        return rally_plan(self, point, mode)

    def exits(self, area=None):
        """Entrances and passages: exits (door, glass door, elevator, stairs) by area with the state seen when
        recorded and the areas each joins, open ones, passages between areas, nearest exits from the user."""
        from vlmbaseline.spatial.exits import overview
        return overview(self, area)

    def areas(self, query=None, k=20):
        """Areas of the floor (name, kind, one sentence); with a query, the best matching areas first."""
        out = []
        q = _bi(query) if query else None
        for aid, r in self.s.areas.items():
            b = {"area": aid, "name": r.get("이름"), "kind": r.get("종류"), "summary": r.get("설명"),
                 "objects": sum(1 for o in self.s.objects if self.area_of.get(o.place) == aid)}
            if q:
                txt = " ".join([r.get("이름") or "", r.get("종류") or "", r.get("설명") or ""]
                               + list(r.get("특징") or []) + list(r.get("용도") or []))
                name_hit = len(q & _bi(r.get("이름"))) + len(q & _bi(r.get("종류")))
                b["score"] = round(2 * name_hit + len(q & _bi(txt)) / 2, 1)
            out.append(b)
        if q:
            out.sort(key=lambda b: -b["score"])
        return {"areas": out[:int(k)]}

    def area_info(self, area):
        """One area: name, kind, description, uses, notable things, neighbouring areas, objects in it."""
        aid = self._area_arg(area)
        r = self.s.areas[aid]
        objs = [o for o in self.s.objects if self.area_of.get(o.place) == aid and o.label not in SKIP_LANDMARK]
        return {"area": aid, "name": r.get("이름"), "kind": r.get("종류"), "description": r.get("설명"),
                "uses": r.get("용도"), "notable": r.get("특징"),
                "neighbours": [self._area_brief(n) for n in r.get("neighbours", [])],
                "objects": [{"symbol": o.symbol, "label": o.label, "name": (o.vlm or {}).get("이름")} for o in objs[:20]]}

    def where_am_i(self):
        """The area the user is in now, and the closest objects with their direction."""
        self._need_pose()
        aid = self.area_of.get(self._pose_place())
        r = {"area": self.area_info(aid) if aid is not None else None}
        if r["area"]:
            r["area"].pop("objects", None)
        r["around"] = self.around_me(k=4)["objects"]
        return r

    def _area_target(self, dist, aid):
        """The place of an area closest by walking (from a Dijkstra result)."""
        ps = [p for p in self.s.areas[aid].get("places", []) if p in dist]
        if not ps:
            raise ValueError("구역에 갈 수 없습니다" + (" (막힌 곳이 있습니다)" if self.blocks.active() else ""))
        return min(ps, key=dist.get)

    def call(self, name, args):
        fn = {t["function"]["name"]: getattr(self, t["function"]["name"]) for t in TOOLS + POSE_TOOLS}
        if name not in fn:
            return {"error": f"unknown tool {name}; 쓸 수 있는 도구: {', '.join(fn)}"}
        try:
            return fn[name](**args)
        except (KeyError, TypeError, ValueError) as e:
            return {"error": str(e)}


def _t(name, desc, **props):
    req = [k for k, v in props.items() if not v.pop("optional", False)]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
TOOLS = [
    _t("list_labels", "All object labels in the scene with their counts."),
    _t("count", "Number of objects with a label (English label from the scene's label list).",
       label=dict(S, description="English object label, e.g. 'chair'")),
    _t("find", "All objects with a label and their positions.", label=dict(S, description="English object label")),
    _t("search", "Find objects from a free-text description in Korean or English (kind, use, appearance), "
       "e.g. '앉을 수 있는 곳', '음식을 데우는 기계', '주황색 안내판'. Use this for any '... 어디 있어?' question "
       "that has no object symbol. Returns the best matches with symbols and descriptions.",
       query=dict(S, description="description of the object"),
       k={"type": "integer", "description": "how many (default 5)", "optional": True}),
    _t("inventory", "ONLY for task suggestions (cleaning, tidying, repair): objects whose visible state needs work, "
       "with the action. Do not use it to locate objects.",
       label={"type": "string", "description": "only this English label (optional)", "optional": True}),
    _t("object_info", "Label, position, size, room and nearby objects of one object.",
       symbol=dict(S, description="object symbol, e.g. 'O817'")),
    _t("nearest", "Objects of a label closest (horizontal straight-line distance) to a given object.",
       symbol=dict(S, description="reference object symbol"), label=dict(S, description="English label to look for"),
       k={"type": "integer", "description": "how many (default 1)", "optional": True}),
    _t("distance", "Horizontal straight-line and walking distance between two objects.",
       a=dict(S, description="object symbol"), b=dict(S, description="object symbol")),
    _t("extreme", "The largest, smallest, highest (top) or lowest (bottom) object.",
       kind={"type": "string", "enum": ["largest", "smallest", "highest", "lowest"]}),
    _t("guide_to", "Guidance from a start object: to the nearest object of a label (walking route, landmarks passed) "
       "or to an area (turn-by-turn steps). Use for '가장 가까운 X까지 가는 길', 'O12에서 휴게 공간까지'.",
       start=dict(S, description="start object symbol"),
       label={"type": "string", "description": "English label of the goal", "optional": True},
       area={"type": "string", "description": "goal area: id or name / description in Korean", "optional": True}),
    _t("areas", "Areas (zones) of the floor with name, kind and summary, e.g. 복도, 열람 공간, 엘리베이터 앞. With a query "
       "(Korean words of the area such as '휴게', '엘리베이터'), the best matching areas first (score 0 = no word "
       "match: then judge from the names and summaries).",
       query={"type": "string", "description": "description of the area (optional)", "optional": True}),
    _t("area_info", "One area: name, kind, description, uses, notable things, neighbouring areas and objects in it.",
       area=dict(S, description="area id or name")),
    _t("route", "Walking route from one object to another: length and landmarks passed on the way.",
       start=dict(S, description="start object symbol"), goal=dict(S, description="goal object symbol")),
    _t("exits", "Entrances, exits and passages of the floor or of one area: doors, glass doors, elevators by area "
       "with open / closed state and the areas each joins, open doors, passages between areas, and the nearest exits "
       "from the user. Use for '이 층 진입로와 탈출로 알려줘', '출입구 어디 어디 있어?', '사무실 출입구 알려줘', "
       "'열린 문 있어?'. Not for evacuating now (= evacuate).",
       area={"type": "string", "description": "only this area: name in Korean (optional)", "optional": True}),
]

POSE_TOOLS = [
    _t("guide_me", "Guidance from where the user is now (their position and facing direction are known): "
       "turn-by-turn steps (turn, walk m, objects passed on the left / right, area entered). Use for "
       "'여기서 X까지 어떻게 가?', '가장 가까운 X로 안내해줘', '휴게 공간으로 데려다줘' when no start object is given.",
       label={"type": "string", "description": "English label of the goal (nearest by walking)", "optional": True},
       goal={"type": "string", "description": "goal object symbol", "optional": True},
       area={"type": "string", "description": "goal area: id or name / description in Korean", "optional": True}),
    _t("search_mission", "Start a building search mission: visit every object of the given labels (in one area if "
       "given) in the shortest order, guiding the user to each and recording found / not found. Use for '소화기 다 "
       "찾아줘', '이 층 소화기랑 쓰레기통 수색해', '사무실 구역 서류 캐비닛 전부 확인하자'. Not for one object "
       "('가장 가까운 X까지' = guide_me).",
       labels=dict(S, description="English labels, comma-separated, e.g. 'fire extinguisher, trash can'"),
       area={"type": "string", "description": "only this area: id or name in Korean (optional)", "optional": True}),
    _t("evacuate", "Start evacuation / casualty evacuation guidance: from the user to the nearest exit by walking "
       "(elevator, glass door, lobby, stairs), or to the nearest of the given goal; the server guides and, when the "
       "user says the way is blocked, re-plans around it. Use for '대피해야 해', '가장 가까운 출구로 대피', '환자 후송, "
       "엘리베이터까지 데려가', '로비로 대피하자', '여기서 빠져나가야 해'. Not for ordinary guidance without "
       "evacuation (= guide_me).",
       goal={"type": "string", "description": "only when the user named where to go: English label, object symbol "
             "or area name in Korean; leave out for the nearest exit", "optional": True}),
    _t("recon_mission", "Start an area reconnaissance mission: visit the given areas (or every area of the floor) in "
       "the shortest order; at each the server says the exits, safety equipment and objects needing action from the "
       "map, records what the user reports, and writes the report. Use for '원형 복도 정찰하고 보고해', '이 층 "
       "정찰해', '사무실이랑 엘리베이터 앞 둘러보고 보고해'. Not for one question about an area (= area_info).",
       areas={"type": "string", "description": "area names in Korean, comma-separated; leave out for the whole "
              "floor", "optional": True}),
    _t("where_am_i", "The area the user is in now (name, kind, description, neighbouring areas) and the closest "
       "objects with their direction. Use for '여기가 어디야?', '지금 어디쯤이야?'."),
    _t("around_me", "Objects around the user now, with direction relative to where they face (앞, 왼쪽, 오른쪽 뒤, "
       "clock 12 = ahead) and distance. Use for '내 앞에/왼쪽에 뭐 있어?', '근처에 X 있어?'.",
       label={"type": "string", "description": "only this English label (optional)", "optional": True},
       side={"type": "string", "enum": ["앞", "왼쪽", "오른쪽", "뒤"],
             "description": "only objects on this side of the user (optional)", "optional": True}),
    _t("rally", "Rally point of the team (재집결): recommend where to gather, remember the point the user names, or "
       "guide the user there; the server guides and re-plans around blocked passages. Use for '재집결하자', '다시 "
       "모이자', '로비에서 다시 모이자', '재집결 지점은 엘리베이터 앞으로 하자', '어디서 모이는 게 좋아?'. Not for "
       "evacuation (= evacuate).",
       point={"type": "string", "description": "only when the user named the place: area name in Korean, English "
              "label or object symbol", "optional": True}),
]
