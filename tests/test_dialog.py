"""Conversation plumbing of the agent without a model: scripted turns stand in for generation."""
from pathlib import Path

import pytest

from vlmbaseline.spatial.agent import Agent


class Scripted(Agent):
    def __init__(self, idx, replies):
        self.idx, self.max_steps, self.base, self.replies, self.seen = idx, 5, "sys", list(replies), []

    def _gen(self, msgs, max_new_tokens=384, prefix=""):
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
