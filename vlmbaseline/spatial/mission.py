"""Missions run by code: the model picks the mission and fills the blanks, the steps are fixed here.

Building search ('소화기 다 찾아줘', '사무실 구역 서류 캐비닛 확인해'):

    m = SearchMission(idx, labels=["fire extinguisher"], area=None)
    st = m.start(pose)                 # plans the visiting order, guides to the first object
    st = m.update(pose)                # as the user walks (same as Follower.update); arrival asks to confirm
    st = m.control("찾았어", pose)      # the user's answer: 찾음 / 없음 / 다음 / 그만 / 몇 개 남았어; None = not for the mission

Steps: objects of the labels (in the area, reachable) -> visiting order (nearest first, then 2-opt on walking
distances) -> for each: guidance (Follower) -> arrival -> '찾음' or '없음' from the user (walking on more than
leave_m without an answer = '확인 안 함') -> next -> report. '다음' skips, '그만' ends with a report of what was done.
It has the Follower interface (start, update, arrived, name), so the demo server drives it like a guidance.

Evacuation / casualty evacuation route ('가장 가까운 출구로 대피', '환자 후송, 엘리베이터까지'):

    m = EvacMission(idx, goal=None)    # None = the exits of the map (elevator, glass door, lobby / stairs areas)
    st = m.start(pose)                 # the nearest goal by walking, guided like a Follower
    st = m.control("길이 막혔어", pose)  # closes the passage ahead and re-plans (maybe to another goal)
    st = m.control("다른 출구로 가자", pose)  # leaves this goal out

Rally (재집결) at a set point ('재집결 지점은 로비로 하자', '어디서 모이는 게 좋아?', '재집결하자'):

    rally_plan(idx, "로비", mode="set")      # a proposal; apply_rally(idx, r) makes it the rally point (idx.rally_at)
    rally_plan(idx, None, mode="suggest")    # recommends one: no corridor, at least the median size, the smallest mean
                                             # walk from every place of the floor
    m = RallyMission(idx); m.start(pose)     # guided like an evacuation to the one point ('막혔어' detours)

Area reconnaissance with a report ('원형 복도 정찰하고 보고해', '이 층 정찰해'):

    m = ReconMission(idx, areas=None)  # None = every named area of the floor
    st = m.start(pose)                 # visiting order of the areas, guided to the first
    st = m.control("특이사항, 문이 열려 있어", pose)   # a note for this area; '이상 없음' / '다음' / '그만'

On arrival the facts of the area are said from the map (exits, safety equipment, the most common objects, objects
whose state needs an action); the user adds what differs ('특이사항 ...') or says '이상 없음'. The report (m.report()
['text']) is the map's facts with the user's notes, written by code.

A blocked passage ('막혔어', SpatialIndex.report_block): the anchor is the place of the user's route ahead (or one edge
off it) nearest the route point ahead_m in front of them; the open places within block_r m (walking) of it are closed
in idx.blocks, the one block state of the map: every route (guidance, search, recon, evacuation, rally) avoids them
until the block is cleared by id. When the block revision changes, a running mission re-plans on its next update if its route ahead
is closed now (an evacuation also takes a nearer goal a clearing opened); a target with no way left is skipped
('blocked'), an evacuation / rally with none ends with 'no way'.
Several users on one map (demo server, demo/shared.py): a mission can take what the others did. SearchMission and
ReconMission get skip(symbol or area) -> {'why': 'checked' | 'taken', 'by': user} or None: objects / areas the
others already checked are left out at the start and skipped on the way, and ones another user is heading to now go
last at the start and are skipped when reached in the order while still taken. EvacMission / RallyMission start with
the blocks the others reported (blocks=[{'xy', 'places', 'by'}], taken into idx.blocks unless already there) and take
new ones while running (add_block): the route is re-planned only when it passed the block. ReconMission says the
others' notes on arrival (notes_of(area)).
Everything is code; no model call inside.
"""
from __future__ import annotations

import itertools
import re
import time
from collections import Counter

import numpy as np

from vlmbaseline.spatial.follow import Follower, josa, ko_name
from vlmbaseline.spatial.names import KO

FOUND = re.compile(r"(네|응|예)?(찾았어요?|찾았습니다|찾았다|찾음|있어요|있어|있습니다|있음|있다|확인(했어요?|했습니다|함|완료)?"
                   r"|발견(했어요?|했습니다)?|봤어요?|보여요?|보입니다)")
NOT_FOUND = re.compile(r"(아니요?|아뇨)?(없어요?|없습니다|없음|없다|없는데요?|못찾았어요?|못찾겠어요?|안보여요?|안보입니다)")
SKIP = re.compile(r"(다음|다음으로|다음거|다음꺼|건너뛰어|건너뛰기|건너뛰자|넘어가|넘어가자|패스)(요|줘|줘요|자)?")
CANCEL = re.compile(r"(수색|임무)?(그만|그만해|그만하자|중지|중단|취소|멈춰|끝내|끝내자)(요|줘|줘요|해|해요|하자)?")
STATUS = re.compile(r"몇\s*(개|곳)\s*남|남은\s*(거|곳|것)|진행\s*상황|어디까지\s*했")
BLOCKED = re.compile(r"(앞|길|앞길|여기|이쪽|저쪽|그쪽|통로|복도|문)?(이|가|은|는|쪽|쪽이|쪽은)?"
                     r"(다)?(막혔어요?|막혔습니다|막혔다|막혔네요?|막혔는데요?|막힘|막혀있어요?|막혀있습니다|막혀있음|"
                     r"잠겼어요?|잠겨있어요?|잠김|못지나가요?|못지나갑니다|못가요?|못가겠어요?|지나갈수없어요?|통제(됐어요?|되어있어요?|중이에요?|중|됨)|"
                     r"다른길로(가자|가줘|안내해줘?))")
OTHER_GOAL = re.compile(r"다른(출구|곳|데|대피지점|대피소|엘리베이터|문|목적지)(로|으로)?"
                        r"(가자|가줘|가요|갈래|안내해|안내해줘|안내해주세요|바꿔|바꿔줘)?")
LEFT = re.compile(r"얼마나\s*남|몇\s*(m|미터)\s*남|남은\s*거리|어디로\s*가고")
EXIT_LABELS = ("elevator", "glass door", "stairs", "staircase", "exit sign", "emergency exit")
EXIT_AREA = re.compile(r"출입구|로비|계단|엘리베이터|비상구|현관")
EXIT_NAME = re.compile(r"엘리베이터|승강기|문|계단|출구|비상구|현관")  # an exit object's VLM name, when it has one
RESULT_KO = {"found": "찾음", "not_found": "없음", "skipped": "건너뜀", "unconfirmed": "확인 안 함",
             "by_other": "다른 사용자가 확인", "blocked": "막혀 못 감"}
from vlmbaseline.spatial.follow import _seg_near  # noqa: E402


def _norm(text):
    return re.sub(r"[\s.!,~…]", "", text or "")


def split_labels(labels):
    """'fire extinguisher, trash can' (as the model writes it) or a list -> a list of labels."""
    if isinstance(labels, str):
        return [x.strip() for x in re.split(r"[,/]| and |·", labels) if x.strip()]
    return [str(x).strip() for x in labels if str(x).strip()]


def targets_of(idx, labels, area=None):
    """Objects of the labels (English or Korean names), in the area if given; [] when none."""
    seen, out = set(), []
    aid = idx._area_arg(area) if area not in (None, "") else None
    for l in labels:
        for o in idx._match(l):
            if o.symbol in seen or (aid is not None and idx.area_of.get(o.place) != aid):
                continue
            seen.add(o.symbol)
            out.append(o)
    return out, aid


def order_targets(idx, src, objs):
    """Visiting order from place src: nearest first, then 2-opt (an open path, the start fixed) on walking
    distances. Returns (objects in order, walking m of that order, walking m of plain nearest-first)."""
    d0, _ = idx._dijkstra(src)
    objs = [o for o in objs if o.place in d0]
    if not objs:
        return [], 0.0, 0.0
    dd = [idx._dijkstra(o.place)[0] for o in objs]
    n = len(objs)
    D = np.array([[dd[i].get(objs[j].place, np.inf) for j in range(n)] for i in range(n)])
    s = np.array([d0[o.place] for o in objs])

    def cost(seq):
        return float(s[seq[0]] + sum(D[a, b] for a, b in zip(seq, seq[1:])))

    left, seq = set(range(n)), []
    cur = None
    while left:
        j = min(left, key=lambda k: s[k] if cur is None else D[cur, k])
        seq.append(j)
        left.discard(j)
        cur = j
    greedy = cost(seq)
    better = True
    while better:  # 2-opt: reverse a stretch when it shortens the walk
        better = False
        for i in range(n - 1):
            for k in range(i + 1, n):
                cand = seq[:i] + seq[i:k + 1][::-1] + seq[k + 1:]
                if cost(cand) < cost(seq) - 1e-6:
                    seq, better = cand, True
    return [objs[i] for i in seq], cost(seq), greedy


def best_order_m(idx, src, objs):
    """Shortest visiting walk over all orders (for the benchmark; up to 8 objects)."""
    d0, _ = idx._dijkstra(src)
    dd = {o.symbol: idx._dijkstra(o.place)[0] for o in objs}
    best = np.inf
    for p in itertools.permutations(objs):
        c = d0[p[0].place] + sum(dd[a.symbol][b.place] for a, b in zip(p, p[1:]))
        best = min(best, c)
    return float(best)


def plan(idx, labels, area=None, pose=None, max_targets=20):
    """What search_mission tells the model: the objects in visiting order, or an error."""
    pose = pose or idx.pose
    if pose is None:
        return {"error": "현재 위치를 모릅니다. 사용자에게 어디에 있는지 물어보세요."}
    labels = split_labels(labels)
    objs, aid = targets_of(idx, labels, area)
    if not objs:
        return {"labels": labels, "error": "no object with these labels" + (" in this area" if aid is not None else "")}
    order, walk, _ = order_targets(idx, idx._pose_place(pose), objs)
    if not order:
        return {"labels": labels, "error": "no reachable object with these labels"
                + (" (막힌 곳 때문에 갈 수 없습니다)" if idx.blocks.active() else "")}
    cut = len(objs) - len(order)  # behind blocks (or off the graph)
    more = len(order) - max_targets
    order = order[:max_targets]
    r = {"mission": "search", "labels": labels, "count": len(order), "walking_m": round(walk, 1),
         "targets": [{"symbol": o.symbol, "label": o.label, "name": (o.vlm or {}).get("이름")} for o in order],
         "note": "the server now guides the user to each target in this order and asks to confirm each one"}
    if aid is not None:
        r["area"] = idx.s.areas[aid].get("이름") or aid
    if more > 0:
        r["warning"] = f"대상이 많아 가까운 {max_targets}곳만 수색합니다"
    if cut and idx.blocks.active():
        r["blocked"] = cut
        r["warning"] = (r.get("warning", "") + f" 막힌 곳 때문에 갈 수 없는 {cut}곳은 뺐습니다").strip()
    return r


class SearchMission:
    def __init__(self, idx, labels, area=None, leave_m=4.0, max_targets=20, skip=None, **follow_kw):
        self.idx, self.area, self.leave_m, self.max_targets = idx, area, leave_m, max_targets
        self.skip = skip or (lambda sym: None)
        self.labels = split_labels(labels)
        self.follow_kw = follow_kw
        self.arrived = False  # the whole mission is over (Follower interface)
        self.reroutes = 0
        self.state = "planning"
        self.results = []  # one per target: found / not_found / skipped / unconfirmed
        self.walked_m, self.last = 0.0, None

    # ------------------------------------------------------------ steps
    def start(self, pose):
        objs, aid = targets_of(self.idx, self.labels, self.area)
        self.src_place = self.idx._pose_place(pose)
        why = {o.symbol: (self.skip(o.symbol) or {}).get("why") for o in objs}
        done = [o for o in objs if why[o.symbol] == "checked"]  # checked by another user
        free = [o for o in objs if why[o.symbol] is None]
        taken = [o for o in objs if why[o.symbol] == "taken"]  # another user is heading there: last
        self.order, self.plan_m, self.greedy_m = order_targets(self.idx, self.src_place, free)
        if taken:
            end = self.order[-1].place if self.order else self.src_place
            self.order += order_targets(self.idx, end, taken)[0]
        self.order = self.order[:self.max_targets]
        self.t0 = time.time()
        self.i = 0
        self.last = tuple(pose)
        if not self.order:
            if not done:
                raise ValueError("수색할 물체가 없습니다")
            self.name = "수색"
            self.arrived, self.state, self.f = True, "done", None
            txt = f"찾을 {len(done)}곳은 다른 사용자가 이미 모두 확인했습니다."
            return self._state({"say": [txt], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                                "goal": self.name, "progress_m": 0.0}, started=True)
        kinds = "·".join(dict.fromkeys(ko_name(None, o.label) for o in self.order))
        where = f"{self.idx.s.areas[aid].get('이름') or f'구역 {aid}'}에서 " if aid is not None else ""
        self.name = f"{kinds} 수색 {len(self.order)}곳"
        head = f"{where}{kinds} {len(self.order)}곳을 수색합니다. 걷는 거리는 약 {nav_half(self.plan_m):g} m입니다."
        if done:
            head += f" 다른 사용자가 이미 확인한 {len(done)}곳은 뺐습니다."
        return self._go(pose, head, started=True)

    def _go(self, pose, head="", started=False):
        o = self.order[self.i]
        self.f = Follower(self.idx, goal=o.symbol, **self.follow_kw)
        try:
            st = self.f.start(pose)
        except ValueError:  # closed off by a block since the plan
            self._record("blocked")
            st = self._next(pose, " ".join(x for x in (head, f"{self._cur()}: 막힌 곳 때문에 갈 수 없어 건너뜁니다.") if x))
            return dict(st, started=True) if started else st
        self.state = "going"
        lead = f"{self.i + 1}번째, " if len(self.order) > 1 else ""
        st["say"] = [" ".join(x for x in (head, lead + st["say"][0]) if x)]
        return self._state(st, started=started)

    def _finish(self, pose, why="done"):
        self.arrived, self.state = True, why
        self.f = None
        n = len(self.order)
        done = self.results
        cnt = {k: sum(1 for r in done if r["result"] == k) for k in RESULT_KO}
        parts = [f"{RESULT_KO[k]} {v}" for k, v in cnt.items() if v]
        head = "수색을 마쳤습니다." if why == "done" else "수색을 그만둡니다."
        txt = f"{head} {n}곳 중 " + (", ".join(parts) if parts else "확인한 곳 없음") + "."
        miss = [r["name"] for r in done if r["result"] == "not_found"]
        if miss:
            txt += " 없던 곳: " + ", ".join(miss[:5]) + "."
        if why != "done" and len(done) < n:
            txt += f" 남은 곳 {n - len(done)}곳."
        return self._state({"say": [txt], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                            "goal": self.name, "progress_m": 0.0})

    def _record(self, result, by=None):
        o = self.order[self.i]
        self.results.append({"symbol": o.symbol, "label": o.label,
                             "name": f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})", "result": result,
                             "t_s": round(time.time() - self.t0, 1), **({"by": by} if by else {})})

    def _next(self, pose, say_first):
        self.i += 1
        others = []
        while self.i < len(self.order):  # checked by another user meanwhile, or another user is going there now
            sk = self.skip(self.order[self.i].symbol)
            if not sk:
                break
            self._record("by_other", sk.get("by"))
            others.append(self._cur())
            self.i += 1
        if others:
            say_first = f"{say_first} {len(others)}곳은 다른 사용자가 맡아 건너뜁니다.".strip()
        if self.i >= len(self.order):
            st = self._finish(pose)
            st["say"] = [" ".join([say_first, st["say"][0]]).strip()]
            return st
        st = self._go(pose)
        st["say"] = [" ".join([say_first, "다음은 " + st["say"][0]]).strip()]
        return st

    # ------------------------------------------------------------ Follower interface
    def update(self, pose):
        if self.arrived:
            return self._state({"say": [], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                                "goal": self.name})
        if self.last is not None:
            self.walked_m += float(np.hypot(pose[0] - self.last[0], pose[1] - self.last[1]))
        self.last = tuple(pose)
        if self.state == "going":
            st = self.f.update(pose)
            self.reroutes += bool(st.get("rerouted"))
            if st.get("no_way"):  # a block left no way to this target: the next one
                self._record("blocked")
                return self._next(pose, f"{self._cur()}: 막힌 곳 때문에 갈 수 없어 건너뜁니다.")
            if st["arrived"]:
                self.state, self.at = "confirm", np.asarray(pose[:2], float)
                st["say"] = st["say"] + ["보이면 '찾음', 없으면 '없음'이라고 말해 주세요."]
                st["arrived"] = False
            return self._state(st)
        # waiting for the answer: walking on without one = not confirmed
        if np.linalg.norm(np.asarray(pose[:2]) - self.at) > self.leave_m:
            self._record("unconfirmed")
            return self._next(pose, f"{self._cur()} 확인 없이 지나갔습니다.")
        return self._state({"say": [], **self._last_route()})

    def control(self, text, pose=None):
        """The user's words while the mission runs; a state with 'answer' when they were for the mission, else
        None (an ordinary question: the agent answers it and the mission goes on)."""
        if self.arrived:
            return None
        pose = tuple(pose) if pose else self.last
        n = _norm(text)
        if "?" not in text and CANCEL.fullmatch(n):
            st = self._finish(pose, "cancelled")
            return dict(st, answer=st["say"][0])
        if STATUS.search(text):
            k = len(self.results)
            txt = f"{len(self.order)}곳 중 {k}곳을 확인했고 {len(self.order) - k}곳 남았습니다. 지금은 {self._cur()}"
            txt += "에서 확인을 기다립니다." if self.state == "confirm" else "로 가고 있습니다."
            return self._state({"say": [], **self._last_route()}, answer=txt)
        if "?" in text:
            return None
        if SKIP.fullmatch(n):
            self._record("skipped")
            st = self._next(pose, f"{josa(self._cur(), ('은', '는'))} 건너뜁니다.")
            return dict(st, answer=st["say"][0])
        if self.state == "confirm":
            if NOT_FOUND.fullmatch(n):
                self._record("not_found")
                st = self._next(pose, f"{self._cur()}: 없음으로 기록했습니다.")
                return dict(st, answer=st["say"][0])
            if FOUND.fullmatch(n):
                self._record("found")
                st = self._next(pose, f"{self._cur()}: 찾음으로 기록했습니다.")
                return dict(st, answer=st["say"][0])
        return None

    # ------------------------------------------------------------ state
    def _cur(self):
        """The current target as said: '소화기(O123)'."""
        o = self.order[self.i]
        return f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"

    def _last_route(self):
        if self.f is None:
            return {"arrived": self.arrived, "remaining_m": 0.0, "next": None, "route": [], "goal": self.name}
        return {"arrived": False, "remaining_m": 0.0 if self.state == "confirm" else None, "next": None,
                "route": [[round(float(x), 2), round(float(y), 2)] for x, y in self.f.line], "goal": self.f.name,
                "route_revision": self.f.route_revision}

    def _state(self, st, started=False, answer=None):
        st = dict(st)
        st["mission"] = self.report()
        if started:
            st["started"] = True
        if answer is not None:
            st["answer"] = answer
        return st

    def report(self):
        return {"kind": "search", "name": getattr(self, "name", None), "state": self.state,
                "i": getattr(self, "i", 0), "n": len(getattr(self, "order", [])),
                "targets": [o.symbol for o in getattr(self, "order", [])], "results": list(self.results),
                "plan_m": round(getattr(self, "plan_m", 0.0), 1), "walked_m": round(self.walked_m, 1),
                "elapsed_s": round(time.time() - self.t0, 1) if hasattr(self, "t0") else 0.0}


def nav_half(m):
    from vlmbaseline.spatial import nav
    return nav.half_m(m)


# ================================================================ evacuation
def evac_goals(idx, goal=None):
    """Goals to evacuate to: [{'kind': 'object'|'area', 'ref': symbol|area id, 'name': ...}].
    goal None = the exits of the map; else labels / symbols / area names, comma-separated or a list."""
    out = []
    if goal in (None, "", []):
        for o in idx.s.objects:
            nm = (o.vlm or {}).get("이름")
            if o.label in EXIT_LABELS and (not nm or EXIT_NAME.search(nm)):  # not one the VLM called '벽'
                out.append({"kind": "object", "ref": o.symbol, "name": f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"})
        for aid, r in idx.s.areas.items():
            if EXIT_AREA.search(" ".join([r.get("이름") or "", r.get("종류") or ""])):
                out.append({"kind": "area", "ref": aid, "name": r.get("이름") or f"구역 {aid}"})
        return out
    for g in split_labels(goal):
        if g.upper() in idx.obj:
            o = idx.obj[g.upper()]
            out.append({"kind": "object", "ref": o.symbol, "name": f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"})
            continue
        hit = idx._match(g)
        if hit:
            out += [{"kind": "object", "ref": o.symbol, "name": f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"}
                    for o in hit]
            continue
        aid = idx._area_arg(g)  # KeyError / ValueError when it is no area either
        out.append({"kind": "area", "ref": aid, "name": idx.s.areas[aid].get("이름") or f"구역 {aid}"})
    seen, uniq = set(), []
    for c in out:
        if (c["kind"], c["ref"]) not in seen:
            seen.add((c["kind"], c["ref"]))
            uniq.append(c)
    return uniq


def goal_walk(idx, dist, c):
    """Walking m to a goal from a Dijkstra result (inf when it cannot be reached)."""
    if c["kind"] == "object":
        return dist.get(idx.obj[c["ref"]].place, np.inf)
    ps = [p for p in idx.s.areas[c["ref"]].get("places", []) if p in dist]
    return min((dist[p] for p in ps), default=np.inf)


def nearest_goal(idx, src, goals):
    """(goal, walking m) nearest by walking from place src, or (None, inf)."""
    dist, _ = idx._dijkstra(src)
    best = min(((goal_walk(idx, dist, c), k) for k, c in enumerate(goals)), default=(np.inf, None))
    return (goals[best[1]] if best[1] is not None and np.isfinite(best[0]) else None), best[0]


def evac_plan(idx, goal=None, pose=None):
    """What the evacuate tool tells the model: the goal chosen (nearest by walking) and the other goals."""
    pose = pose or idx.pose
    if pose is None:
        return {"error": "현재 위치를 모릅니다. 사용자에게 어디에 있는지 물어보세요."}
    goals = evac_goals(idx, goal)
    if not goals:
        return {"error": "이 지도에는 출구로 표시된 곳(엘리베이터, 유리문, 로비, 계단)이 없습니다. 어디로 대피할지 "
                         "(물체나 구역 이름) 사용자에게 물어보세요." if goal in (None, "", []) else "no such goal"}
    dist, _ = idx._dijkstra(idx._pose_place(pose))
    walks = sorted(((goal_walk(idx, dist, c), c) for c in goals), key=lambda t: t[0])
    walks = [(w, c) for w, c in walks if np.isfinite(w)]
    if not walks:
        return {"error": "갈 수 있는 대피 지점이 없습니다" + (" (막힌 곳 때문에)" if idx.blocks.active() else "")}
    return {"mission": "evacuate", "goal": walks[0][1]["name"], "walking_m": round(float(walks[0][0]), 1),
            "others": [{"goal": c["name"], "walking_m": round(float(w), 1)} for w, c in walks[1:5]],
            "note": "the server now guides the user there; if the user says the way is blocked it re-plans"}


class EvacMission:
    KIND, WORD, START, OTHER = "evacuate", "대피", "가장 가까운 대피 지점으로 안내합니다.", True

    def __init__(self, idx, goal=None, ahead_m=1.5, block_r=1.5, keep_m=0.9, blocks=None, user=None, **follow_kw):
        self.idx, self.goal_arg, self.ahead_m, self.block_r, self.keep_m = idx, goal, ahead_m, block_r, keep_m
        self.shared_blocks = list(blocks or [])  # reported by other users before this mission
        self.user = user  # the reporter of this mission's blocks
        self.follow_kw = follow_kw
        self.arrived = False
        self.state = "planning"
        self.reroutes = 0  # off the route (Follower)
        self.blocks = []  # the blocks this mission took: {'xy', 'places', 't_s', 'block_id'(, 'by')}
        self.dropped = []  # goals left out ('다른 출구')
        self.goal = None
        self.walked_m, self.last = 0.0, None
        self.f = None

    # ------------------------------------------------------------ steps
    def start(self, pose):
        self.goals = self._goals()
        if not self.goals:
            raise ValueError("대피할 곳이 없습니다")
        self.t0 = time.time()
        self.last = tuple(pose)
        self.name = self.WORD
        for b in self.shared_blocks:
            self._take_block(b, pose)
        st = self._plan(pose)
        if st is None:
            raise ValueError("갈 수 있는 대피 지점이 없습니다")
        self.plan_m = self.f.total
        if self.goal["kind"] == "area" and self.idx.area_of.get(self.idx._pose_place(pose)) == self.goal["ref"]:
            st = self._finish("done", f"이미 {self.WORD} 지점인 {self.goal['name']}에 있습니다.")
            return self._state(st, started=True)
        st["say"] = [self._start_say() + " " + st["say"][0]]
        return self._state(st, started=True)

    def _goals(self):
        return evac_goals(self.idx, self.goal_arg)

    def _start_say(self):
        return self.START

    def _plan(self, pose):
        """Nearest goal from this pose over the open graph and a new Follower to it; None when none is reachable."""
        c, w = nearest_goal(self.idx, self.idx._pose_place(pose), self._left())
        if c is None:
            return None
        self.goal, self.goal_m = c, float(w)
        kw = {"goal": c["ref"]} if c["kind"] == "object" else {"area": c["ref"]}
        self.f = Follower(self.idx, **kw, keep_m=self.keep_m, **self.follow_kw)
        self.name = f"{self.WORD}: {c['name']}"
        self.state = "going"
        return self.f.start(pose)

    def _finish(self, why, text):
        self.arrived, self.state = True, why
        self.f = None
        return self._state({"say": [text], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                            "goal": self.name, "progress_m": 0.0})

    def _summary(self, avoided=True):
        txt = f"걸은 거리 약 {nav_half(self.walked_m):g} m"
        if self.blocks:
            txt += f", 막힌 곳 {len(self.blocks)}곳" + ("을 피했습니다" if avoided else "")
        return txt + "."

    def _left(self):
        return [c for c in self.goals if (c["kind"], c["ref"]) not in self.dropped]

    def _t(self):
        return round(time.time() - self.t0, 1) if hasattr(self, "t0") else 0.0

    def _block(self, pose):
        """'막혔어': close the passage ahead on the route (SpatialIndex.report_block: anchored on the route ahead,
        never on a place off it). False when no spot ahead could be closed."""
        rec = self.idx.report_block(pose, ahead=self.f.ahead(self.ahead_m), block_r=self.block_r, reporter=self.user)
        if "error" in rec:
            return False
        self.blocks.append({"xy": rec["xy"], "places": rec["places"], "t_s": self._t(), "block_id": rec["block_id"]})
        return True

    def _take_block(self, b, pose=None):
        """A block another user reported: into idx.blocks unless it is there already (same id or same places)."""
        rec = self.idx.blocks.records.get(b.get("block_id")) or self.idx.blocks.find(b.get("places", ())) or \
            self.idx.blocks.add(b.get("places", ()), b.get("segment"), b.get("xy"), b.get("by"), b.get("t"),
                                b.get("map_version", ""), b.get("block_id"))
        if rec["status"] == "cleared":  # an old copy of a block cleared since
            return
        self.blocks.append({"xy": list(b.get("xy") or rec["xy"]), "places": rec["places"], "by": b.get("by"),
                            "t_s": self._t(), "block_id": rec["block_id"]})

    def add_block(self, b, pose=None):
        """A block reported by another user while this mission runs: taken; re-planned (with the sentence) only when
        the route ahead passes within block_r of it or through its places, else None."""
        if self.arrived or self.f is None:
            return None
        pose = tuple(pose) if pose else self.last
        self._take_block(b, pose)
        f = self.f
        k0 = int(np.clip(np.searchsorted(f.cum, f.s) - 1, 0, len(f.seg_len) - 1))
        near = any(_seg_near(f.line[k], f.line[k + 1], b["xy"], self.block_r) for k in range(k0, len(f.seg_len)))
        if not near and not f.blocked_ahead():
            f.block_rev = self.idx.blocks.revision  # seen: the route stays
            return None
        who = f"{b['by']}님이 알린 " if b.get("by") else "다른 사용자가 알린 "
        return self._replan(pose, f"{who}막힌 곳을 피해 다시 안내합니다.")

    def _blocks_changed(self, pose):
        """The map's blocks changed (another user's report the server did not pass, a clearing): re-plan when the
        route ahead is closed now or a goal nearer by 2 m opened; None when the route stays."""
        f, rev = self.f, self.idx.blocks.revision
        if f.blocked_ahead():
            return self._replan(pose, "막힌 곳을 피해 다시 안내합니다.")
        c, w = nearest_goal(self.idx, self.idx._pose_place(pose), self._left())
        if c is not None and w < max(0.0, f.total - f.s) - 2.0:
            return self._replan(pose, "막혔던 길이 열려 다시 안내합니다.")
        f.block_rev = rev
        return None

    def _replan(self, pose, head):
        old, old_left = self.goal, self.f.total - self.f.s if self.f else 0.0
        st = self._plan(pose)
        if st is None:
            st = self._finish("no_way", f"{head} 막히지 않은 길로 갈 수 있는 {self.WORD} 지점이 없습니다. 주변 사람에게 도움을 "
                                        f"요청하세요. {self._summary(avoided=False)}")
            return dict(st, answer=st["say"][0])
        change = f"{self.WORD} 지점을 {josa(self.goal['name'], ('으로', '로'))} 바꿉니다. " if self.goal != old else ""
        more = self.f.total - old_left
        extra = f"약 {nav_half(more):g} m 더 걷습니다. " if more >= 1.0 and self.goal == old else ""
        st["say"] = [f"{head} {change}{extra}{st['say'][0]}"]
        return self._state(st, answer=st["say"][0])

    # ------------------------------------------------------------ Follower interface
    def update(self, pose):
        if self.arrived:
            return self._state({"say": [], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                                "goal": self.name})
        if self.last is not None:
            self.walked_m += float(np.hypot(pose[0] - self.last[0], pose[1] - self.last[1]))
        self.last = tuple(pose)
        if self.f.block_rev != self.idx.blocks.revision:  # before the Follower: a nearer goal may be the way now
            st = self._blocks_changed(pose)
            if st is not None:
                return st
        st = self.f.update(pose)
        self.reroutes += bool(st.get("rerouted"))
        if st.get("no_way"):  # the Follower found no way to this goal (off the route): another goal, or no way
            return self._replan(pose, "막힌 곳 때문에 다시 안내합니다.")
        if st["arrived"]:
            arr = st["say"][-1] if st["say"] else ""
            out = self._finish("done", f"{arr} {self.WORD} 안내를 마칩니다. {self._summary()}".strip())
            out["arrived_say"] = arr
            return out
        return self._state(st)

    def control(self, text, pose=None):
        """'막혔어' (re-plan around), '다른 출구로' (another goal), '얼마나 남았어', '그만'; None = not for the mission."""
        if self.arrived:
            return None
        pose = tuple(pose) if pose else self.last
        n = _norm(text)
        if "?" not in text and CANCEL.fullmatch(n):
            st = self._finish("cancelled", f"{self.WORD} 안내를 그만둡니다. {self._summary()}")
            return dict(st, answer=st["say"][0])
        if LEFT.search(text) or STATUS.search(text):
            txt = f"{self.goal['name']}까지 약 {nav_half(max(0.0, self.f.total - self.f.s)):g} m 남았습니다."
            return self._state({"say": [], **self._route()}, answer=txt)
        if "?" in text:
            return None
        if BLOCKED.fullmatch(n):
            if not self._block(pose):
                txt = "막힌 곳의 위치를 정하지 못했습니다. 막힌 곳 바로 앞에서 다시 말해 주세요."
                return self._state({"say": [txt], **self._route()}, answer=txt)
            return self._replan(pose, "막힌 곳을 피해 다시 안내합니다.")
        if OTHER_GOAL.fullmatch(n) and self.OTHER:
            self.dropped.append((self.goal["kind"], self.goal["ref"]))
            return self._replan(pose, f"{josa(self.goal['name'], ('은', '는'))} 빼고 다시 안내합니다.")
        return None

    # ------------------------------------------------------------ state
    def _route(self):
        if self.f is None:
            return {"arrived": self.arrived, "remaining_m": 0.0, "next": None, "route": [], "goal": self.name}
        return {"arrived": False, "remaining_m": round(max(0.0, self.f.total - self.f.s), 1), "next": None,
                "route": [[round(float(x), 2), round(float(y), 2)] for x, y in self.f.line], "goal": self.f.name,
                "route_revision": self.f.route_revision}

    def _state(self, st, started=False, answer=None):
        st = dict(st)
        st["mission"] = self.report()
        if started:
            st["started"] = True
        if answer is not None:
            st["answer"] = answer
        return st

    def report(self):
        return {"kind": self.KIND, "name": self.name if self.goal else None, "state": self.state,
                "goal": self.goal and self.goal["name"], "i": 0, "n": 1,
                "blocks": [{"xy": b["xy"], "places": len(b["places"]), "t_s": b["t_s"]} for b in self.blocks],
                "dropped": [c[1] for c in self.dropped], "plan_m": round(getattr(self, "plan_m", 0.0), 1),
                "walked_m": round(self.walked_m, 1),
                "elapsed_s": round(time.time() - self.t0, 1) if hasattr(self, "t0") else 0.0}


# ================================================================ reconnaissance
EXIT_OBJ = ("door", "glass door", "elevator", "stairs", "staircase", "emergency exit")
SAFETY = ("fire extinguisher", "fire alarm", "first aid kit", "emergency light", "exit sign")
NOTE = re.compile(r"^\s*(특이\s*사항|이상\s*있음|이상\s*있어|보고|메모|기록)\s*[:：,.]?\s*(.*)$", re.S)
NO_ISSUE = re.compile(r"(이상|특이사항)(없음|없어요?|없습니다|무)|확인(완료|했어요?|함)?|됐어|다봤어|다봤습니다")


def area_facts(idx, aid):
    """What the map says about an area: exits, safety equipment, common objects, objects that need an action."""
    from vlmbaseline.spatial.tools import SKIP_LANDMARK, action_of
    objs = [o for o in idx.s.objects if idx.area_of.get(o.place) == aid]

    def nm(o):
        return f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})"

    exits = [o for o in objs if o.label in EXIT_OBJ and (not (o.vlm or {}).get("이름") or EXIT_NAME.search(o.vlm["이름"]))]
    safety = [o for o in objs if o.label in SAFETY]
    common = Counter(KO.get(o.label, o.label) for o in objs if o.label not in SKIP_LANDMARK and o.label not in EXIT_OBJ
                     and o.label not in SAFETY)
    check = [(o, action_of(o)) for o in objs]
    check = [(o, a) for o, a in check if a]
    r = idx.s.areas[aid]
    return {"area": aid, "name": r.get("이름") or f"구역 {aid}", "kind": r.get("종류"),
            "exits": [nm(o) for o in exits], "safety": [nm(o) for o in safety],
            "common": [f"{k} {v}" for k, v in common.most_common(3)],
            "check": [{"object": nm(o), "state": (o.vlm or {}).get("상태"), "action": a} for o, a in check],
            "objects": len(objs)}


def _kinds(names):
    """['문(O1)', '문(O2)', '엘리베이터(O3)'] -> '문 2, 엘리베이터 1'."""
    c = Counter(re.sub(r"\(O\d+\)$", "", n) for n in names)
    return ", ".join(f"{k} {v}" for k, v in c.items())


def facts_text(f):
    """The facts of an area as said on arrival."""
    parts = [f"출입구 {_kinds(f['exits'])}" if f["exits"] else "출입구 없음"]
    if f["safety"]:
        parts.append(f"안전 장비 {_kinds(f['safety'])}")
    if f["common"]:
        parts.append("주요 물체 " + ", ".join(f["common"]))
    if f["check"]:
        parts.append("점검 필요 " + ", ".join(f"{c['object']} {c['state']}" for c in f["check"][:3]))
    return ". ".join(parts) + "."


def recon_areas(idx, areas=None, max_areas=15):
    """Area ids to visit: the named areas given (names or ids, comma-separated or a list), or every area."""
    if areas in (None, "", []):
        return list(idx.s.areas)[:max_areas]
    out = []
    for a in split_labels(areas):
        aid = idx._area_arg(a)  # KeyError / ValueError when it is no area
        if aid not in out:
            out.append(aid)
    return out[:max_areas]


def order_areas(idx, src, aids):
    """Visiting order of areas: each by its place nearest the area's middle, ordered like the search targets."""
    from types import SimpleNamespace
    reps, closed = [], idx.blocks.closed_places()
    for aid in aids:
        ps = [p for p in idx.s.areas[aid].get("places", []) if p in idx.adj and p not in closed]
        if not ps:
            continue
        c = np.mean([idx.place[p].center[:2] for p in ps], axis=0)
        p = min(ps, key=lambda q: float(np.linalg.norm(idx.place[q].center[:2] - c)))
        reps.append(SimpleNamespace(place=p, symbol=aid))
    order, walk, greedy = order_targets(idx, src, reps)
    return [o.symbol for o in order], walk, greedy


def recon_plan(idx, areas=None, pose=None):
    """What recon_mission tells the model: the areas in visiting order and the walk."""
    pose = pose or idx.pose
    if pose is None:
        return {"error": "현재 위치를 모릅니다. 사용자에게 어디에 있는지 물어보세요."}
    if not idx.s.areas:
        return {"error": "구역 정보가 없습니다"}
    aids = recon_areas(idx, areas)
    order, walk, _ = order_areas(idx, idx._pose_place(pose), aids)
    if not order:
        return {"error": "갈 수 있는 구역이 없습니다"}
    return {"mission": "recon", "count": len(order), "walking_m": round(walk, 1),
            "areas": [idx.s.areas[a].get("이름") or f"구역 {a}" for a in order],
            "note": "the server now guides the user to each area, says what the map has there and records the user's "
                    "notes; the report is written by code at the end"}


class ReconMission:
    RESULT_KO = {"ok": "이상 없음", "note": "특이사항", "skipped": "건너뜀", "unconfirmed": "확인 안 함",
                 "by_other": "다른 사용자가 확인", "blocked": "막혀 못 감"}

    def __init__(self, idx, areas=None, leave_m=6.0, skip=None, notes_of=None, **follow_kw):
        self.idx, self.areas_arg, self.leave_m, self.follow_kw = idx, areas, leave_m, follow_kw
        self.skip = skip or (lambda aid: None)
        self.notes_of = notes_of or (lambda aid: [])  # the other users' notes on an area: ['B: 문이 잠겨 있음']
        self.arrived, self.state, self.reroutes = False, "planning", 0
        self.results, self.notes = [], []
        self.walked_m, self.last, self.f = 0.0, None, None

    def start(self, pose):
        aids = recon_areas(self.idx, self.areas_arg)
        self.src_place = self.idx._pose_place(pose)
        why = {a: (self.skip(a) or {}).get("why") for a in aids}
        done = [a for a in aids if why[a] == "checked"]
        self.order, self.plan_m, self.greedy_m = order_areas(self.idx, self.src_place,
                                                             [a for a in aids if why[a] is None])
        taken = [a for a in aids if why[a] == "taken"]
        if taken:  # another user is going there now: last
            self.order += order_areas(self.idx, self.src_place, taken)[0]
        self.t0, self.i, self.last = time.time(), 0, tuple(pose)
        if not self.order:
            if not done:
                raise ValueError("정찰할 구역이 없습니다")
            self.order, self.facts, self.name = [], {}, "정찰"
            self.arrived, self.state, self.f = True, "done", None
            txt = f"정찰할 {len(done)}개 구역은 다른 사용자가 이미 모두 정찰했습니다."
            return self._state({"say": [txt], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                                "goal": self.name, "progress_m": 0.0}, started=True)
        self.facts = {a: area_facts(self.idx, a) for a in self.order}
        self.name = f"정찰 {len(self.order)}개 구역"
        head = f"{len(self.order)}개 구역을 정찰합니다. 걷는 거리는 약 {nav_half(self.plan_m):g} m입니다."
        if done:
            head += f" 다른 사용자가 이미 정찰한 {len(done)}개 구역은 뺐습니다."
        return self._go(pose, head, started=True)

    def _cur(self):
        return self.facts[self.order[self.i]]["name"]

    def _go(self, pose, head="", started=False):
        aid = self.order[self.i]
        lead = f"{self.i + 1}번째, " if len(self.order) > 1 else ""
        if self.idx.area_of.get(self.idx._pose_place(pose)) == aid:  # already in it
            self.f = None
            st = self._arrive(pose, [" ".join(x for x in (head, f"{lead}{self._cur()}입니다.") if x)])
            return self._state(st, started=started)
        self.f = Follower(self.idx, area=aid, **self.follow_kw)
        try:
            st = self.f.start(pose)
        except ValueError:  # closed off by a block since the plan
            self.cur_notes = []
            self._record("blocked")
            st = self._next(pose, " ".join(x for x in (head, f"{self._cur()}: 막힌 곳 때문에 갈 수 없어 건너뜁니다.") if x))
            return dict(st, started=True) if started else st
        self.state = "going"
        st["say"] = [" ".join(x for x in (head, lead + st["say"][0]) if x)]
        return self._state(st, started=started)

    def _arrive(self, pose, say):
        self.state, self.at, self.cur_notes = "confirm", np.asarray(pose[:2], float), []
        f = self.facts[self.order[self.i]]
        ask = ("지도와 다른 점은 '특이사항'으로 시작해 말하고, 없으면 '이상 없음'이라고 말해 주세요." if not self.results
               else "다른 점은 '특이사항', 없으면 '이상 없음'.")
        others = self.notes_of(self.order[self.i])
        seen = f" 다른 사용자 특이사항: {'; '.join(others[:3])}." if others else ""
        say = say + [f"{f['name']}: {facts_text(f)}{seen} {ask}"]
        return {"say": say, "arrived": False, "remaining_m": 0.0, "next": None, **self._route()}

    def _record(self, result, by=None):
        visit = result  # what was done there; 'note' below only says notes were left (6.4: a note is not a visit)
        if getattr(self, "cur_notes", None) and result in ("ok", "skipped", "unconfirmed"):
            result = "note"
        f = self.facts[self.order[self.i]]
        self.results.append({"area": f["area"], "name": f["name"], "result": result, "visit": visit,
                             "notes": list(getattr(self, "cur_notes", []) if result != "by_other" else []),
                             "t_s": round(time.time() - self.t0, 1), **({"by": by} if by else {})})

    def _next(self, pose, say_first):
        self.i += 1
        others = 0
        while self.i < len(self.order):  # reconned by another user meanwhile, or another user is going there now
            sk = self.skip(self.order[self.i])
            if not sk:
                break
            self.cur_notes = []
            self._record("by_other", sk.get("by"))
            others += 1
            self.i += 1
        if others:
            say_first = f"{say_first} {others}개 구역은 다른 사용자가 맡아 건너뜁니다.".strip()
        if self.i >= len(self.order):
            st = self._finish("done")
            st["say"] = [" ".join([say_first, st["say"][0]]).strip()]
            return st
        st = self._go(pose)
        st["say"] = [" ".join([say_first, "다음은 " + st["say"][0]]).strip()] + st["say"][1:]
        return st

    def _finish(self, why):
        self.arrived, self.state, self.f = True, why, None
        cnt = Counter(r["result"] for r in self.results)
        parts = [f"{self.RESULT_KO[k]} {cnt[k]}" for k in self.RESULT_KO if cnt[k]]
        head = "정찰을 마쳤습니다." if why == "done" else "정찰을 그만둡니다."
        txt = f"{head} {len(self.order)}개 구역 중 " + (", ".join(parts) if parts else "확인한 구역 없음") + "."
        notes = [f"{r['name']} - {n}" for r in self.results for n in r["notes"]]
        if notes:
            txt += " 특이사항: " + "; ".join(notes[:3]) + "."
        nchk = sum(len(self.facts[r["area"]]["check"]) for r in self.results)
        if nchk:
            txt += f" 지도상 점검이 필요한 물체 {nchk}개."
        if why != "done" and len(self.results) < len(self.order):
            txt += f" 남은 구역 {len(self.order) - len(self.results)}개."
        return self._state({"say": [txt], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                            "goal": self.name, "progress_m": 0.0})

    def update(self, pose):
        if self.arrived:
            return self._state({"say": [], "arrived": True, "remaining_m": 0.0, "next": None, "route": [],
                                "goal": self.name})
        if self.last is not None:
            self.walked_m += float(np.hypot(pose[0] - self.last[0], pose[1] - self.last[1]))
        self.last = tuple(pose)
        if self.state == "going":
            st = self.f.update(pose)
            self.reroutes += bool(st.get("rerouted"))
            if st.get("no_way"):  # a block left no way to this area: the next one
                self.cur_notes = []
                self._record("blocked")
                return self._next(pose, f"{self._cur()}: 막힌 곳 때문에 갈 수 없어 건너뜁니다.")
            if st["arrived"]:
                return self._state(self._arrive(pose, st["say"]))
            return self._state(st)
        if np.linalg.norm(np.asarray(pose[:2]) - self.at) > self.leave_m:
            self._record("unconfirmed")
            return self._next(pose, f"{self._cur()}: 확인 없이 지나갔습니다.")
        return self._state({"say": [], **self._route()})

    def control(self, text, pose=None):
        if self.arrived:
            return None
        pose = tuple(pose) if pose else self.last
        n = _norm(text)
        if "?" not in text and CANCEL.fullmatch(n):
            st = self._finish("cancelled")
            return dict(st, answer=st["say"][0])
        if STATUS.search(text):
            k = len(self.results)
            txt = f"{len(self.order)}개 구역 중 {k}개를 확인했고 {len(self.order) - k}개 남았습니다. 지금은 {self._cur()}"
            txt += "에서 확인을 기다립니다." if self.state == "confirm" else "로 가고 있습니다."
            return self._state({"say": [], **self._route()}, answer=txt)
        if "?" in text:
            return None
        if SKIP.fullmatch(n):
            said = f"{self._cur()}: 특이사항을 기록했습니다." if getattr(self, "cur_notes", None) and self.state == "confirm" \
                else f"{josa(self._cur(), ('은', '는'))} 넘어갑니다."
            self._record("skipped")
            st = self._next(pose, said)
            return dict(st, answer=st["say"][0])
        if self.state == "confirm":
            m = NOTE.match(text.strip())
            if NO_ISSUE.fullmatch(n):
                self._record("ok")
                st = self._next(pose, f"{self._cur()}: " + ("특이사항을 기록했습니다." if self.cur_notes else "이상 없음으로 기록했습니다."))
                return dict(st, answer=st["say"][0])
            if m and m.group(2).strip(" .,!"):
                self.cur_notes.append(m.group(2).strip(" .,!"))
                txt = "기록했습니다. 더 있으면 '특이사항'으로 말하고, 끝났으면 '다음'이라고 말해 주세요."
                return self._state({"say": [txt], **self._route()}, answer=txt)
        return None

    def _route(self):
        if self.f is None:
            return {"arrived": self.arrived, "remaining_m": 0.0, "next": None, "route": [], "goal": self.name}
        return {"arrived": False, "remaining_m": 0.0 if self.state == "confirm" else round(max(0.0, self.f.total - self.f.s), 1),
                "next": None, "route": [[round(float(x), 2), round(float(y), 2)] for x, y in self.f.line],
                "goal": self.f.name, "route_revision": self.f.route_revision}

    def _state(self, st, started=False, answer=None):
        st = dict(st)
        st["mission"] = self.report()
        if started:
            st["started"] = True
        if answer is not None:
            st["answer"] = answer
        return st

    def report(self):
        order = getattr(self, "order", [])
        facts = getattr(self, "facts", {})
        lines = []
        for r in self.results:
            f = facts[r["area"]]
            line = f"- {f['name']} ({self.RESULT_KO[r['result']]}): {facts_text(f)}"
            if r["notes"]:
                line += " 특이사항: " + "; ".join(r["notes"]) + "."
            lines.append(line)
        return {"kind": "recon", "name": getattr(self, "name", None), "state": self.state,
                "i": getattr(self, "i", 0), "n": len(order),
                "areas": [facts[a]["name"] for a in order] if facts else [], "results": list(self.results),
                "text": "\n".join(lines), "plan_m": round(getattr(self, "plan_m", 0.0), 1),
                "walked_m": round(self.walked_m, 1),
                "elapsed_s": round(time.time() - self.t0, 1) if hasattr(self, "t0") else 0.0}


# ================================================================ rally
def _multi_dijkstra(idx, srcs):
    """Walking m from the nearest of several places to every place (over the open places, as _dijkstra)."""
    import heapq
    closed = idx.blocks.closed_places()
    dist = {p: 0.0 for p in srcs}
    pq = [(0.0, p) for p in srcs]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in idx.adj[u]:
            if v not in closed and d + w < dist.get(v, 1e18):
                dist[v] = d + w
                heapq.heappush(pq, (d + w, v))
    return dist


def rally_rank(idx):
    """Areas to gather in, best first: [{'area', 'name', 'places', 'mean_m', 'max_m', 'ok'}]. ok = not a corridor,
    at least the median size (graph places) and reached from 90 % of the floor; ranked by the mean walk from every
    place of the floor to the area, the ok ones first."""
    places = list(idx.adj)
    size = {a: [p for p in r.get("places", []) if p in idx.adj] for a, r in idx.s.areas.items()}
    med = float(np.median([len(v) for v in size.values() if v])) if any(size.values()) else 0.0
    out = []
    for aid, r in idx.s.areas.items():
        if not size[aid]:
            continue
        d = _multi_dijkstra(idx, size[aid])
        reach = [d[p] for p in places if p in d]
        corridor = "복도" in " ".join([r.get("이름") or "", r.get("종류") or ""])
        out.append({"area": aid, "name": r.get("이름") or f"구역 {aid}", "places": len(size[aid]),
                    "mean_m": round(float(np.mean(reach)), 1), "max_m": round(float(np.max(reach)), 1),
                    "ok": not corridor and len(size[aid]) >= med and len(reach) >= 0.9 * len(places)})
    out.sort(key=lambda r: (not r["ok"], r["mean_m"]))
    return out


def _rally_goal(idx, point, pose=None):
    """The rally point named by the user as a goal dict: the one area whose name has the words ('엘리베이터' ->
    '엘리베이터 앞'), else what evac_goals finds (objects the VLM named as something else dropped; of a label, the
    nearest by walking)."""
    words = str(point).strip()
    areas = [a for a, r in idx.s.areas.items() if words and words in (r.get("이름") or "")]
    if len(areas) == 1:
        return {"kind": "area", "ref": areas[0], "name": idx.s.areas[areas[0]].get("이름")}
    goals = evac_goals(idx, point)
    named = [c for c in goals if c["kind"] != "object" or _named_as(idx.obj[c["ref"]])]
    goals = named or goals
    if not goals:
        raise KeyError(f"no place matching {point}")
    if len(goals) > 1 and pose is not None:
        dist, _ = idx._dijkstra(idx._pose_place(pose))
        goals = sorted(goals, key=lambda c: goal_walk(idx, dist, c))
    return goals[0]


def _named_as(o):
    """The VLM's name of the object fits its label (no name, the label's Korean name in it, or an exit word)."""
    nm = (o.vlm or {}).get("이름")
    return not nm or KO.get(o.label, o.label).split()[-1] in nm or \
        (o.label in EXIT_OBJ + EXIT_LABELS and bool(EXIT_NAME.search(nm)))


def _walk_to(idx, goal, pose):
    if pose is None:
        return None
    dist, _ = idx._dijkstra(idx._pose_place(pose))
    w = goal_walk(idx, dist, goal)
    return round(float(w), 1) if np.isfinite(w) else None


def _at(idx, goal, pose, w):
    return w < 1.0 or (goal["kind"] == "area" and idx.area_of.get(idx._pose_place(pose)) == goal["ref"])


def _from_here(idx, goal, pose, lead):
    """' 지금 위치에서 X까지 걸어서 약 N m입니다.' or ' 지금 그곳에 있습니다.' ('' without a pose)."""
    w = _walk_to(idx, goal, pose)
    if w is None:
        return ""
    return " 지금 그곳에 있습니다." if _at(idx, goal, pose, w) else f" {lead}걸어서 약 {w:g} m입니다."


def rally_plan(idx, point=None, mode="go", pose=None):
    """What the rally tool returns; it changes nothing (design 3rd draft 2.1: a tool recommends or proposes, the
    server confirms). mode 'suggest': recommend rally areas; 'set': a proposal {'kind': 'rally_set', 'goal'} that the
    server confirms (the leader's) and then applies with apply_rally; 'go': guide to the point given, else the one set,
    else the best recommended (a place given or recommended is a goal for this user, not the team's rally point).
    The answer sentence is in 'summary'; 'goal_ref' is the goal for RallyMission."""
    pose = pose or idx.pose
    cur = getattr(idx, "rally_at", None)
    if mode == "suggest":
        rank = rally_rank(idx)
        if not rank:
            return {"error": "구역 정보가 없어 재집결 지점을 추천할 수 없습니다. 모일 곳을 정해 주세요."}
        good = [r for r in rank if r["ok"]][:3] or rank[:3]
        b = good[0]
        txt = (f"재집결 지점으로 {josa(b['name'], ('을', '를'))} 추천합니다. 복도가 아닌 넓은 구역 중 층 어디서나 걸어오기 "
               f"가장 가깝습니다(평균 {b['mean_m']:g} m, 가장 먼 곳에서 {b['max_m']:g} m).")
        if len(good) > 1:
            txt += " 다음 후보는 " + ", ".join(f"{r['name']}(평균 {r['mean_m']:g} m)" for r in good[1:]) + "입니다."
        if cur is None:
            txt += " 아직 정해 둔 재집결 지점은 없습니다."
        elif cur["name"] != b["name"]:
            txt += f" 지금 정해 둔 재집결 지점은 {cur['name']}입니다."
        best = {"kind": "area", "ref": b["area"], "name": b["name"]}
        txt += _from_here(idx, best, pose, f"지금 위치에서 {b['name']}까지 ")
        return {"mode": "suggest", "suggest": good, "rally_point": cur and cur["name"], "summary": txt}
    if mode == "set":
        if point in (None, ""):
            return {"error": "어디를 재집결 지점으로 할지 사용자에게 물어보세요."}
        g = _rally_goal(idx, point, pose)
        txt = f"재집결 지점을 {josa(g['name'], ('으로', '로'))} 정합니다."
        txt += _from_here(idx, g, pose, "지금 위치에서 ")
        return {"mode": "set", "rally_point": g["name"], "proposal": {"kind": "rally_set", "goal": g}, "summary": txt}
    if pose is None:
        return {"error": "현재 위치를 모릅니다. 사용자에게 어디에 있는지 물어보세요."}
    if point not in (None, ""):
        g, how = _rally_goal(idx, point, pose), "given"
    elif cur is not None:
        g, how = cur, "set"
    else:
        rank = rally_rank(idx)
        if not rank:
            return {"error": "구역 정보가 없어 재집결 지점을 정할 수 없습니다. 모일 곳을 말해 주세요."}
        b = ([r for r in rank if r["ok"]] or rank)[0]
        g, how = {"kind": "area", "ref": b["area"], "name": b["name"]}, "suggested"
    w = _walk_to(idx, g, pose)
    if w is None:
        return {"error": f"지금 위치에서 {g['name']}까지 갈 수 있는 길이 없습니다"}
    if _at(idx, g, pose, w):
        txt = f"이미 재집결 지점인 {g['name']}에 있습니다."
    else:
        why = {"given": "", "set": " 정해 둔 재집결 지점입니다.",
               "suggested": " 정해 둔 곳이 없어 층 어디서나 걸어오기 가까운 곳으로 안내합니다."}[how]
        txt = f"재집결 지점 {josa(g['name'], ('으로', '로'))} 이동합니다. 걷는 거리는 약 {w:g} m입니다.{why}"
    return {"mission": "rally", "mode": "go", "goal": g["name"], "goal_ref": g, "walking_m": w, "chosen_by": how,
            "summary": txt, "note": "the server now guides the user there; if the user says the way is blocked it re-plans"}


def apply_rally(idx, result):
    """Make a confirmed rally_set proposal the rally point of this map (the server calls it after the check)."""
    idx.rally_at = dict(result["proposal"]["goal"])
    return idx.rally_at


class RallyMission(EvacMission):
    """Guidance to the rally point (goal_ref of the rally tool, else idx.rally_at), with the detours of the
    evacuation; no other goal to switch to."""
    KIND, WORD, OTHER = "rally", "재집결", False

    def __init__(self, idx, *a, goal_ref=None, **kw):
        self.goal_ref = goal_ref
        super().__init__(idx, *a, **kw)

    def _goals(self):
        g = getattr(self, "goal_ref", None) or getattr(self.idx, "rally_at", None)
        return [g] if g else []

    def _start_say(self):
        return f"재집결 지점 {josa(self.goal['name'], ('으로', '로'))} 안내합니다."
