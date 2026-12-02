"""Conversation plumbing of the agent without a model: scripted turns stand in for generation."""
from pathlib import Path

import pytest

from vlmbaseline.spatial.agent import Agent


class Scripted(Agent):
    def __init__(self, idx, replies):
        self.idx, self.max_steps, self.base, self.replies, self.seen = idx, 5, "sys", list(replies), []

    def _gen(self, msgs, max_new_tokens=384, prefix="", no_tools=False):
        self.seen.append(msgs)
        return self.replies.pop(0)


def call(name, **args):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


@pytest.fixture(scope="module")
def idx():
    root = Path("data") / "lab_03"
    if not root.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    return SpatialIndex(load_export(root))


def two(idx):
    a, b = idx.s.objects[0].symbol, idx.s.objects[-1].symbol
    return a, b, idx.obj[b].label


def test_history_reaches_model(idx):
    a, _, _ = two(idx)
    ag = Scripted(idx, [call("object_info", symbol=a), f"{a} 옆입니다."])
    ag.ask("그 옆에 뭐가 있어?", history=[{"q": "의자 어디 있어?", "a": f"의자 {a}가 있습니다."}])
    texts = [m["content"][0]["text"] for m in ag.seen[0]]
    assert texts[1:4] == ["의자 어디 있어?", f"의자 {a}가 있습니다.", "그 옆에 뭐가 있어?"]


def test_start_from_previous_answer_only_when_pointed_back(idx):
    a, _, lab = two(idx)
    hist = [{"q": "어디 있어?", "a": f"{a}에 있습니다."}]
    ag = Scripted(idx, [call("guide_to", start=a, label=lab), "안내", "안내 (목적지 포함)"])
    _, tr = ag.ask(f"거기서 {lab}까지 가는 길 알려줘.", history=hist)
    assert "error" not in tr[0]["result"]  # '거기서' = the object of the answer before
    ag = Scripted(idx, [call("guide_to", start=a, label=lab), "어디에 계신가요?"])
    _, tr = ag.ask(f"{lab}까지 가는 길 알려줘.", history=hist)
    assert "error" in tr[0]["result"]  # no pointing back: the start was not given by the user


def test_unknown_tool_is_retried(idx):
    lab = idx.s.objects[0].label
    ag = Scripted(idx, [call("labels", label=lab), "1", call("count", label=lab), "답"])
    _, tr = ag.ask(f"{lab}는 몇 개야?")
    assert [t["tool"] for t in tr] == ["labels", "count"]


def test_korean_name_finds_its_label(idx):
    from vlmbaseline.spatial.names import KO
    lab = next(l for l in idx.labels if l in KO)
    assert idx.count(KO[lab])["count"] == idx.labels[lab]
    if "sign" in idx.labels:  # '안내판' = 'sign'; 'sign stand' is named beside it, not counted
        r = idx.count("안내판")
        assert r["matched_labels"] == ["sign"] and r["count"] == idx.labels["sign"]
        assert ("related" in r) == ("sign stand" in idx.labels)


def test_related_said_by_code():
    from vlmbaseline.spatial.agent import Agent
    tr = [{"tool": "count", "args": {"label": "안내판"},
           "result": {"count": 2, "related": {"sign stand": {"count": 3, "objects": ["O1", "O2", "O3"]}}}}]
    assert Agent._with_related("안내판은 2개 있습니다.", tr) == "안내판은 2개 있습니다. 참고로 스탠드 안내판도 3개 있습니다."
    said = "안내판은 2개, 스탠드 안내판은 3개 있습니다."
    assert Agent._with_related(said, tr) == said  # already said: nothing added
    assert Agent._with_related("의자는 18개 있습니다.", [{"tool": "count", "args": {}, "result": {"count": 18}}]) \
        == "의자는 18개 있습니다."


def test_mission_labels_from_the_question(idx):
    from vlmbaseline.spatial.agent import Agent
    ag = Agent.__new__(Agent)
    ag.idx = idx
    labs = [l for l in ("bookshelf", "whiteboard", "fire extinguisher") if l in idx.labels]
    if not labs:
        pytest.skip("labels")
    from vlmbaseline.spatial.names import KO
    a = ag._mission_args(f"{KO[labs[0]]} 다 찾아줘", {"labels": "cabinet"}, {})
    assert a["labels"] == labs[0]
    a = ag._mission_args("의자 다 찾아줘", {"labels": "chair"}, {7: "사무실"})
    assert a["area"] == "사무실"


def test_evac_goal_from_the_question(idx):
    from vlmbaseline.spatial.agent import Agent
    ag = Agent.__new__(Agent)
    ag.idx = idx
    assert ag._evac_args("부상자 후송해야 해. 가장 가까운 출구로 안내해.", {"goal": "exit"}, {}) == {}  # 상자 in 부상자
    assert ag._evac_args("로비로 대피하자", {"goal": "로비"}, {}) == {"goal": "로비"}
    assert ag._evac_args("A 구역으로 대피", {"goal": "x"}, {3: "A 구역"}) == {"goal": "A 구역"}
    if "box" in idx.labels:
        assert ag._evac_args("상자 쪽으로 대피해", {}, {}) == {"goal": "box"}


@pytest.fixture(scope="module")
def aidx():
    root = Path("data") / "lab_03"
    areas = Path("outputs/augmented/lab_03/areas_vlm.json")
    if not root.exists() or not areas.exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import attach_areas, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export(root)
    attach_areas(s, areas)
    return SpatialIndex(s)


def test_rally_args_from_the_question(aidx):
    ag = Agent.__new__(Agent)
    ag.idx = aidx
    assert ag._rally_args("재집결하자", {}, {}) == {"mode": "go"}
    assert ag._rally_args("어디서 모이는 게 좋아?", {}, {}) == {"mode": "suggest"}
    assert ag._rally_args("재집결 지점은 사무실로 하자", {"point": "x"}, {3: "사무실"}) == {"mode": "set", "point": "사무실"}
    assert ag._rally_args("사무실에서 다시 모이자", {}, {3: "사무실"}) == {"mode": "go", "point": "사무실"}
    assert ag._rally_args("재집결 지점 정하자", {}, {}) == {"mode": "suggest"}  # no place said: recommend one


def test_way_to_the_area_said_before(aidx):
    from vlmbaseline.spatial import nav
    pose = nav.pose_from_T(aidx.s.keyframes[100].world_T_sensor)
    here = aidx.area_of.get(aidx._pose_place(pose))
    aid, r = next((a, r) for a, r in aidx.s.areas.items() if a != here and r.get("이름") and
                  not Agent.__new__(Agent)._labels_in(r["이름"] + "은 어떤 곳이야?", {a: r["이름"]}))
    lab = next(iter(aidx.labels))
    ag = Scripted(aidx, [call("guide_me", label=lab), "안내합니다."])
    ans, tr = ag.ask("거기로 가는 길 알려줘.", pose=pose, history=[{"q": f"{r['이름']}은 어떤 곳이야?", "a": "복도입니다."}])
    assert tr[0]["tool"] == "guide_me" and tr[0]["args"] == {"area": r["이름"]}
    assert tr[0]["result"]["goal_area"]["area"] == aid
    assert r["이름"] in ag.seen[0][-1]["content"][0]["text"]  # '거기' explained to the model


def test_here_count_is_the_area(aidx):
    from vlmbaseline.spatial import nav
    if "fire extinguisher" not in aidx.labels:
        pytest.skip("labels")
    pose = nav.pose_from_T(aidx.s.keyframes[100].world_T_sensor)
    here = aidx.area_of.get(aidx._pose_place(pose))
    ag = Scripted(aidx, [call("count", label="fire extinguisher"), "3개 있습니다."])
    ans, tr = ag.ask("여기 소화기 몇 개 있어?", pose=pose)
    n = sum(1 for o in aidx.s.objects if o.label == "fire extinguisher" and aidx.area_of.get(o.place) == here)
    assert tr[0]["result"]["count"] == n and aidx.s.areas[here]["이름"] in ans
    assert f"층 전체 {aidx.labels['fire extinguisher']}개" in ans
    other = next(a for a in aidx.s.areas if a != here)  # a reconnaissance waiting in another area
    ag = Scripted(aidx, [call("count", label="fire extinguisher"), "3개."])
    ans, tr = ag.ask("여기 소화기 몇 개 있어?", pose=pose, here_area=other)
    assert aidx.s.areas[other]["이름"] in ans
    ag = Scripted(aidx, [call("count", label="fire extinguisher"), "3개 있습니다."])
    ans, tr = ag.ask("소화기 몇 개 있어?", pose=pose)  # no '여기': the floor
    assert "area" not in tr[0]["args"]


def test_what_the_map_has_not_is_said_by_code(aidx):
    ag = Agent.__new__(Agent)
    ag.idx = aidx
    missing = next(l for l in ("chair", "table", "lamp", "bench") if not aidx._match(l))
    from vlmbaseline.spatial.names import KO
    assert "없습니다" in ag._absent(f"{KO[missing]} 어디 있어?", {})
    assert "없습니다" in ag._absent("자판기 몇 개 있어?", {})
    assert "없습니다" in ag._absent("지하 주차장까지 어떻게 가?", {})
    have = next(iter(aidx.labels))
    assert ag._absent(f"{KO.get(have, have)} 어디 있어?", {}) is None
    assert ag._absent("앉을 곳 어디 있어?", {}) is None  # a description: the model's search
    assert ag._absent("출입구 어디 어디 있어?", {}) is None  # exits: the tool says what is there
    name = next(r["이름"] for r in aidx.s.areas.values() if r.get("이름"))
    assert ag._absent(f"{name}까지 어떻게 가?", {0: name}) is None
    ans, tr = Scripted(aidx, []).ask("자판기 어디 있어?")
    assert tr == [] and "없습니다" in ans  # no model turn at all


def test_exits_only_for_entrance_questions(aidx):
    ag = Scripted(aidx, [call("exits"), "콘센트는 지도로 알 수 없습니다."])
    ans, tr = ag.ask("콘센트를 쓸 수 있는 자리는 어디야?")
    assert "error" in tr[0]["result"] and "알 수 없습니다" in ans
    ag = Scripted(aidx, [call("exits"), "x"])
    ans, tr = ag.ask("이 층 출입구 알려줘.")
    assert "summary" in tr[0]["result"] and ans == tr[0]["result"]["summary"]
