"""Guidance while walking: given a goal, feed poses as the user walks and get short Korean announcements.

    f = Follower(idx, goal="O365")            # or label="potted plant", or area="엘리베이터 앞"
    f.start(pose)                              # plans the route from this pose
    for pose in stream:                        # e.g. 2 Hz from the mapping pipeline
        r = f.update(pose)                     # {'say': [...], 'next': {...}, 'remaining_m', 'arrived', ...}

Everything is computed in code (no VLM), so one update takes about a millisecond.
The route is the walking path over the place graph cut into legs (nav.legs); the user's position is projected
on it with progress that only moves forward (a ring corridor must not make the user jump to the other side).
Announcements, each once: the first leg at start, 'N m 앞에서 <turn>' when a corner is ahead, '<turn>' at the
corner, '반대 방향' when walking away from the route, a new route after leaving it, and arrival with the side of
the goal.
Leaving the route: more than off_m from the route line AND the walk to the goal from here (place graph) is more than
detour_m above the best so far, or 2 x detour_m above what is left of the plan (two updates in a row). Walking beside
the line in an open room, or reaching the goal from another side, keeps getting closer and is not leaving.
Blocks (idx.blocks): routes never enter closed places. When the block revision changes, the next update re-plans
if the route ahead is closed now or a clearly shorter way opened (a clearing); with no way left the guidance holds
('no_way' in the state, no route) until the blocks change again. Each new route gets a new route_revision (increasing
over every Follower of the process), in every state, so a server can drop the queued sentences of an older route;
the sentence, the drawn route and remaining_m always come from the same route.
"""
from __future__ import annotations

import itertools
import math
import re

import numpy as np

from vlmbaseline.spatial import nav
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import NO_WAY, SKIP_LANDMARK

SAY_TURN = {"직진": "계속 직진하세요", "왼쪽으로 비스듬히": "왼쪽으로 비스듬히 가세요",
            "오른쪽으로 비스듬히": "오른쪽으로 비스듬히 가세요", "왼쪽으로 돌기": "왼쪽으로 도세요",
            "오른쪽으로 돌기": "오른쪽으로 도세요", "뒤로 돌기": "뒤로 돌아서 가세요"}


def josa(word, pair=("은", "는")):
    """word + particle by the final consonant of its last Korean syllable; a trailing '(O12)' is skipped,
    so '벤치(O223)' takes the particle of '벤치'. pair = (after a consonant, after a vowel); for ('으로', '로')
    a final ㄹ counts as a vowel."""
    base = re.sub(r"\s*\([^)]*\)\s*$", "", word or "").rstrip()
    ch = base[-1:]
    if not ("가" <= ch <= "힣"):
        return f"{word}{pair[0]}({pair[1]})"
    jong = (ord(ch) - 0xAC00) % 28
    cons = jong != 0 and not (pair[1] == "로" and jong == 8)
    return word + (pair[0] if cons else pair[1])


def ko_name(name, label):
    return name or KO.get(label, label)


_ROUTE_REV = itertools.count(1)  # route revisions: one per new route, increasing over all Followers


def _seg_near(a, b, xy, r):
    """Segment a-b passes within r of xy."""
    a, b, xy = np.asarray(a, float), np.asarray(b, float), np.asarray(xy, float)
    v = b - a
    L2 = float(np.dot(v, v))
    t = 0.0 if L2 < 1e-12 else float(np.clip(np.dot(xy - a, v) / L2, 0.0, 1.0))
    return float(np.linalg.norm(a + t * v - xy)) < r


class Follower:
    FINE = ({"min_leg": 0.3, "eps": 0.2, "min_turn": 15.0}, {"min_leg": 0.0, "eps": 0.0, "min_turn": 0.0})

    def __init__(self, idx, goal=None, label=None, area=None, off_m=2.5, detour_m=3.0, ahead_m=6.0, now_m=2.0,
                 arrive_m=1.5, avoid=(), keep_m=0.9, shorter_m=2.0):
        self.idx, self.goal, self.label, self.area = idx, goal, label, area
        self.avoid0 = list(avoid)  # [(xy, r)]: points the straightened legs must not cut through
        self.keep_m = keep_m  # and the report point of every block, by this much
        self.shorter_m = shorter_m  # a way this much shorter, opened by a clearing, is taken
        self.detour_m = detour_m
        self.off_m, self.ahead_m, self.now_m, self.arrive_m = off_m, ahead_m, now_m, arrive_m
        self.arrived = self.no_way = False
        self.reroutes = 0
        self.route_revision = 0
        self.name = goal or label or (f"구역 {area}" if area is not None else "목적지")

    # ------------------------------------------------------------ planning
    def _target(self, dist):
        """(goal place, goal xy, name to say, symbol or None)."""
        idx = self.idx
        if self.area is not None and not self.goal and not self.label:
            aid = idx._area_arg(self.area)
            p = idx._area_target(dist, aid)
            return p, idx.place[p].center[:2], idx.s.areas[aid].get("이름") or f"구역 {aid}", None
        if self.goal:
            o = idx._o(self.goal)
        else:
            cand = [c for c in idx._match(self.label) if c.place in dist]
            if not cand:
                raise ValueError(f"갈 수 있는 {self.label}이(가) 없습니다")
            o = min(cand, key=lambda c: dist[c.place])
            self.goal = o.symbol  # keep the same object after a reroute
        name = ko_name((o.vlm or {}).get("이름"), o.label)
        return o.place, o.center[:2], f"{name}({o.symbol})", o.symbol

    def _walk_now(self, pose):
        """(goal place, walking m from this pose) over the open places, or (None, inf)."""
        src = self.idx._pose_place(pose)
        dist, _ = self.idx._dijkstra(src)
        try:
            gp = self._target(dist)[0]
        except (ValueError, KeyError):
            return None, float("inf")
        if gp not in dist:
            return None, float("inf")
        return gp, float(np.linalg.norm(np.asarray(pose[:2]) - self.idx.place[src].center[:2])) + dist[gp]

    def start(self, pose):
        """Plan from this pose; returns the first update (announces the first leg). ValueError when there is no
        way (the goal unreachable, or closed off by blocks)."""
        if not self._plan(pose):
            raise ValueError(self._no_way_text())
        return self._first(pose)

    def _no_way_text(self):
        return f"{NO_WAY}: {self.name}" if self.idx.blocks.active() else "목적지에 갈 수 있는 길이 없습니다"

    def _plan(self, pose):
        """The route from this pose over the open places (a new route_revision); False when there is none."""
        idx = self.idx
        rev = idx.blocks.revision
        src = idx._pose_place(pose)  # idx.pose is left alone (a question may be answered meanwhile)
        dist, prev = idx._dijkstra(src)
        try:
            gp, gxy, name, sym = self._target(dist)
        except ValueError:
            return False
        self.name, self.sym = name, sym
        if gp not in dist:
            return False
        self.block_rev, self.no_way = rev, False
        self.route_revision = next(_ROUTE_REV)
        self.avoid = self.avoid0 + [(b["xy"], self.keep_m) for b in idx.blocks.active() if b.get("xy")]
        path = idx._path(prev, src, gp)
        pts = np.vstack([[pose[0], pose[1]]] + [idx.place[p].center[:2] for p in path])
        if self.sym is not None:
            pts = np.vstack([pts, gxy])
        self.path = path
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])[1:len(path) + 1]
        self.goal_xy = np.asarray(gxy, float)
        self.to_goal, _ = idx._dijkstra(gp)  # walking distance from every place to the goal (graph is undirected)
        self.goal_extra = float(np.linalg.norm(self.goal_xy - idx.place[gp].center[:2])) if self.sym else 0.0
        lm = [(c.symbol, c.label, (c.vlm or {}).get("이름"), c.center[:2], float(np.prod(c.size)))
              for c in idx.s.objects if c.symbol != self.sym and c.label not in SKIP_LANDMARK]
        body = pts[:-1] if self.sym is not None and len(pts) > 2 else pts
        leg_kw = self._leg_kw(body)
        self.steps, _ = nav.steps(body, pose[2], lm, area_at=idx._area_name_at, leg_kw=leg_kw)
        lg = nav.legs(body, **leg_kw)
        corners = [lg[0][0]] + [b for _, b in lg]
        if self.sym is not None and np.linalg.norm(self.goal_xy - corners[-1]) > 0.3:
            corners.append(self.goal_xy)
        self.line = np.asarray(corners, float)
        seg = np.diff(self.line, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.total = float(self.cum[-1])
        # where each route place is passed, in progress along the line (the line is the straightened place path)
        self.path_s = along * (self.total / max(float(along[-1]), 1e-9)) if len(along) else along
        # corners where a turn is said: the ends of the legs that have a next step
        self.turns = []
        for i in range(1, len(self.steps)):
            t = self.steps[i]["turn"]
            if t != "직진":
                self.turns.append({"s": float(self.cum[i]), "turn": t, "step": i, "said_ahead": False, "said_now": False})
        self.s, self.off_count, self.back_count, self.warned_back = 0.0, 0, 0, False
        self.best = float("inf")
        self.n_updates = 0
        return True

    def _first(self, pose, head=""):
        """The first sentence of a new route (its length, the first leg, a corner right there) as a state."""
        first = self.steps[0] if self.steps else {"turn": "출발", "walk_m": nav.half_m(self.total)}
        text = self._leg_text(first, lead=True)
        if self.turns and self.turns[0]["s"] <= self.now_m + 0.5:  # the first corner is right there: one sentence
            t = self.turns[0]
            t["said_ahead"] = t["said_now"] = True
            text = text[:-1] + ", 그다음 " + self._leg_text(self.steps[t["step"]])
        return self._state(pose, [head + text], started=True)

    # ------------------------------------------------------------ blocks
    def ahead(self, ahead_m=1.5):
        """What '막혔어' points at (SpatialIndex.report_block): the route point ahead_m in front of the user and the
        places of the route still ahead, in order."""
        s = min(self.s + ahead_m, self.total)
        k = int(np.clip(np.searchsorted(self.cum, s) - 1, 0, len(self.seg_len) - 1))
        L = self.seg_len[k]
        p = self.line[k] + (self.line[k + 1] - self.line[k]) * ((s - self.cum[k]) / L if L > 1e-9 else 0.0)
        return p, [q for q, sq in zip(self.path, self.path_s) if sq >= self.s - 0.5]

    def blocked_ahead(self):
        """The route ahead enters a closed place (not the one it started on: the user may stand in one) or passes
        within keep_m of the report point of a block newer than the route."""
        if self.no_way:
            return True
        closed = self.idx.blocks.closed_places()
        if any(q in closed and q != self.path[0] for q in self.ahead()[1]):
            return True
        k0 = int(np.clip(np.searchsorted(self.cum, self.s) - 1, 0, len(self.seg_len) - 1))
        pts = [b["xy"] for b in self.idx.blocks.active() if b.get("xy") and b["revision"] > self.block_rev]
        return any(_seg_near(self.line[k], self.line[k + 1], xy, self.keep_m) for xy in pts
                   for k in range(k0, len(self.seg_len)))

    def on_blocks(self, pose):
        """The blocks changed: a new route (state with 'rerouted') when the one ahead is closed now or a way
        shorter by shorter_m opened; a hold ('no_way') when no way is left; None when the route stays."""
        rev = self.idx.blocks.revision
        if rev == getattr(self, "block_rev", rev):
            return None
        hit = self.blocked_ahead()
        if not hit:
            _, w = self._walk_now(pose)
            if not w < max(0.0, self.total - self.s) - self.shorter_m:
                self.block_rev = rev
                return None
        was_held = self.no_way
        if not self._plan(pose):
            self.no_way, self.block_rev = True, rev
            return self._state(pose, [] if was_held else [f"{NO_WAY}. {self.name}까지 안내를 멈춥니다. "
                                                         "길이 열리면 다시 안내합니다."])
        self.reroutes += 1
        r = self._first(pose, "막힌 곳을 피해 다시 안내합니다. " if hit and not was_held else
                        "길이 열려 다시 안내합니다. " if was_held else "막혔던 길이 열려 더 짧은 길로 안내합니다. ")
        r["rerouted"] = True
        return r

    def _leg_kw(self, body):
        """legs() arguments: the usual straightening, or finer when it would cut through an avoided point (the
        place path goes around a blocked passage, a straightened leg may not)."""
        for kw in ({},) + self.FINE:
            if not self.avoid or not any(_seg_near(a, b, xy, r) for a, b in nav.legs(body, **kw) for xy, r in self.avoid):
                return kw
        return self.FINE[-1]

    # ------------------------------------------------------------ text
    def _leg_text(self, st, lead=False):
        t = st["turn"]
        head = "" if t in ("출발", "직진") else SAY_TURN.get(t, t) + ". "
        if lead:
            head = f"{self.name}까지 약 {nav.half_m(self.total)} m입니다. " + head
        txt = head + f"약 {st['walk_m']:g} m 가세요"
        if st.get("passing"):
            p = st["passing"][0]
            txt += f". {p['side']}에 {josa(ko_name(p.get('name'), p['label']) + '(' + p['symbol'] + ')', ('이', '가'))} 보입니다"
        if st.get("into_area"):
            txt += f". {josa(st['into_area'], ('으로', '로'))} 들어갑니다"
        return txt + "."

    # ------------------------------------------------------------ progress
    def _project(self, xy):
        """(progress along the route, distance from it), searching forward from the last progress only."""
        best = None
        lo = self.s - 3.0
        for i, L in enumerate(self.seg_len):
            if self.cum[i + 1] < lo or L < 1e-9:
                continue
            a, v = self.line[i], self.line[i + 1] - self.line[i]
            t = float(np.clip(np.dot(xy - a, v) / (L * L), 0.0, 1.0))
            s = float(self.cum[i] + t * L)
            if s < lo:
                continue
            d = float(np.linalg.norm(xy - (a + t * v)))
            # prefer near the current progress when two parts of the route are equally close (ring corridor)
            key = d + 0.05 * max(0.0, s - self.s - 4.0)
            if best is None or key < best[0]:
                best = (key, s, d, i)
        if best is None:
            return self.s, float(np.linalg.norm(xy - self.line[-1])), len(self.seg_len) - 1
        return best[1], best[2], best[3]

    def _walk_left(self, pose):
        """Walking distance from this pose to the goal over the place graph (m)."""
        p = self.idx._pose_place(pose)
        if p not in self.to_goal:
            return float("inf")
        return float(np.linalg.norm(np.asarray(pose[:2]) - self.idx.place[p].center[:2])) + self.to_goal[p] + self.goal_extra

    def update(self, pose):
        if self.arrived:
            return self._state(pose, [])
        r = self.on_blocks(pose)
        if r is not None:
            return r
        if self.no_way:  # holding: a way may open from where the user walks to
            if not self._plan(pose):
                return self._state(pose, [])
            self.reroutes += 1
            return dict(self._first(pose, "길이 열려 다시 안내합니다. "), rerouted=True)
        xy = np.asarray(pose[:2], float)
        s, d, i = self._project(xy)
        say = []
        w = self._walk_left(pose)
        self.best = min(self.best, w)
        # off the route only when also getting farther from the goal (or far longer than the plan): beside the
        # line in an open room, or reaching the goal from another side, is fine
        away = w > self.best + self.detour_m or w > max(0.0, self.total - self.s) + 2 * self.detour_m
        if d > self.off_m and away:
            self.off_count += 1
            if self.off_count >= 2:  # two updates in a row (one noisy pose is not enough)
                self.reroutes += 1
                if not self._plan(pose):  # off the route where the blocks leave no way
                    self.no_way = True
                    return self._state(pose, [f"길에서 벗어났습니다. {NO_WAY}. 안내를 멈춥니다."])
                r = self._first(pose, "길에서 벗어났습니다. 새 길로 안내합니다. ")
                r["rerouted"] = True
                return r
        else:
            self.off_count = 0
            self.s = max(self.s, s)
        # walking away from the route direction
        v = self.line[i + 1] - self.line[i]
        rel = abs(nav.rel_angle(pose[2], v)) if np.linalg.norm(v) > 1e-6 else 0.0
        self.n_updates += 1
        self.back_count = self.back_count + 1 if rel > 135 and d <= self.off_m and self.n_updates > 4 else 0
        if self.back_count >= 3 and not self.warned_back:
            self.warned_back = True
            say.append("반대 방향으로 가고 있습니다. 뒤로 돌아 주세요.")
        if rel < 90:
            self.warned_back = False
        # arrival
        to_goal = float(np.linalg.norm(self.goal_xy - xy))
        if (self.total - self.s <= self.arrive_m and to_goal <= self.arrive_m + 1.0) or to_goal <= self.arrive_m * 0.8:
            self.arrived = True
            side = nav.direction_word(nav.rel_angle(pose[2], self.goal_xy - xy)) if to_goal > 0.5 else "바로 앞"
            say.append(f"도착했습니다. {josa(self.name, ('은', '는'))} {side}에 있습니다." if self.sym else
                       f"{self.name}에 도착했습니다.")
            return self._state(pose, say)
        # turns ahead / now
        for t in self.turns:
            gap = t["s"] - self.s
            if gap < -1.0:
                t["said_ahead"] = t["said_now"] = True
                continue
            if gap <= self.now_m and not t["said_now"]:
                t["said_now"] = t["said_ahead"] = True
                nxt = self.steps[t["step"]]
                say.append(self._leg_text(nxt))
            elif gap <= self.ahead_m and not t["said_ahead"]:
                t["said_ahead"] = True
                say.append(f"약 {nav.half_m(gap):g} m 앞에서 {SAY_TURN.get(t['turn'], t['turn'])}.")
            break  # only the next corner
        return self._state(pose, say)

    def _state(self, pose, say, started=False):
        if self.no_way:  # holding: no route to draw, no distance to say
            return {"say": say, "next": None, "progress_m": 0.0, "remaining_m": None, "arrived": False,
                    "goal": getattr(self, "sym", None) or self.name, "route": [], "no_way": True,
                    "route_revision": self.route_revision}
        nxt = next(({"turn": t["turn"], "in_m": round(t["s"] - self.s, 1)} for t in self.turns
                    if t["s"] - self.s > -1.0), None)
        return {"say": say, "next": nxt, "progress_m": round(self.s, 1), "route_revision": self.route_revision,
                "remaining_m": round(max(0.0, self.total - self.s), 1), "arrived": self.arrived,
                "goal": self.sym or self.name, "route": [[round(float(x), 2), round(float(y), 2)] for x, y in self.line],
                **({"started": True} if started else {})}
