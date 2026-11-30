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
Everything is code; no model call inside.
"""
from __future__ import annotations

import itertools
import re
import time

import numpy as np

from vlmbaseline.spatial.follow import Follower, josa, ko_name

FOUND = re.compile(r"(네|응|예)?(찾았어요?|찾았습니다|찾았다|찾음|있어요|있어|있습니다|있음|있다|확인(했어요?|했습니다|함|완료)?"
                   r"|발견(했어요?|했습니다)?|봤어요?|보여요?|보입니다)")
NOT_FOUND = re.compile(r"(아니요?|아뇨)?(없어요?|없습니다|없음|없다|없는데요?|못찾았어요?|못찾겠어요?|안보여요?|안보입니다)")
SKIP = re.compile(r"(다음|다음으로|다음거|다음꺼|건너뛰어|건너뛰기|건너뛰자|넘어가|넘어가자|패스)(요|줘|줘요|자)?")
CANCEL = re.compile(r"(수색|임무)?(그만|그만해|그만하자|중지|중단|취소|멈춰|끝내|끝내자)(요|줘|줘요|해|해요|하자)?")
STATUS = re.compile(r"몇\s*(개|곳)\s*남|남은\s*(거|곳|것)|진행\s*상황|어디까지\s*했")
RESULT_KO = {"found": "찾음", "not_found": "없음", "skipped": "건너뜀", "unconfirmed": "확인 안 함"}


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
        return {"labels": labels, "error": "no reachable object with these labels"}
    more = len(order) - max_targets
    order = order[:max_targets]
    r = {"mission": "search", "labels": labels, "count": len(order), "walking_m": round(walk, 1),
         "targets": [{"symbol": o.symbol, "label": o.label, "name": (o.vlm or {}).get("이름")} for o in order],
         "note": "the server now guides the user to each target in this order and asks to confirm each one"}
    if aid is not None:
        r["area"] = idx.s.areas[aid].get("이름") or aid
    if more > 0:
        r["warning"] = f"대상이 많아 가까운 {max_targets}곳만 수색합니다"
    return r


class SearchMission:
    def __init__(self, idx, labels, area=None, leave_m=4.0, max_targets=20, **follow_kw):
        self.idx, self.area, self.leave_m, self.max_targets = idx, area, leave_m, max_targets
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
        self.order, self.plan_m, self.greedy_m = order_targets(self.idx, self.src_place, objs)
        self.order = self.order[:self.max_targets]
        if not self.order:
            raise ValueError("수색할 물체가 없습니다")
        self.t0 = time.time()
        kinds = "·".join(dict.fromkeys(ko_name(None, o.label) for o in self.order))
        where = f"{self.idx.s.areas[aid].get('이름') or f'구역 {aid}'}에서 " if aid is not None else ""
        self.name = f"{kinds} 수색 {len(self.order)}곳"
        self.i = 0
        self.last = tuple(pose)
        head = f"{where}{kinds} {len(self.order)}곳을 수색합니다. 걷는 거리는 약 {nav_half(self.plan_m):g} m입니다."
        return self._go(pose, head, started=True)

    def _go(self, pose, head="", started=False):
        o = self.order[self.i]
        self.f = Follower(self.idx, goal=o.symbol, **self.follow_kw)
        st = self.f.start(pose)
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

    def _record(self, result):
        o = self.order[self.i]
        self.results.append({"symbol": o.symbol, "label": o.label,
                             "name": f"{ko_name((o.vlm or {}).get('이름'), o.label)}({o.symbol})", "result": result,
                             "t_s": round(time.time() - self.t0, 1)})

    def _next(self, pose, say_first):
        self.i += 1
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
                "route": [[round(float(x), 2), round(float(y), 2)] for x, y in self.f.line], "goal": self.f.name}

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
