"""Fixed rules (spatial/rules.py) on sentences that are not in the benches: phrasings of the same commands, and
look-alike sentences that mean something else (a rule must leave those to the model)."""
from pathlib import Path

import pytest

from vlmbaseline.spatial import rules

POSE = (29.8, -23.0, 2.29)


@pytest.fixture(scope="module")
def idx():
    root, aug = Path("data") / "lab_03", Path("outputs/augmented/lab_03")
    if not root.exists() or not (aug / "areas_vlm.json").exists():
        pytest.skip("no export data")
    from vlmbaseline.scene import attach_areas, attach_vlm, load_export
    from vlmbaseline.spatial.tools import SpatialIndex
    s = load_export(root)
    attach_vlm(s, aug / "objects_vlm.json")
    attach_areas(s, aug / "areas_vlm.json")
    return SpatialIndex(s)


def name(idx, q, pose=POSE, history=None):
    m = rules.match(idx, q, pose, history)
    return m.name if m else None


@pytest.mark.parametrize("q,want", [
    ("지금 바로 대피해!", "evacuate"),
    ("여기서 빨리 빠져나가자", "evacuate"),
    ("부상자 후송하자", "evacuate"),
    ("전원 재집결.", "rally"),
    ("모일 장소 골라 줘", "rally"),
    ("같이 모이면 좋을 곳 어디야?", "rally"),
    ("소화기 빠짐없이 확인해 줘", "search"),
    ("화이트보드랑 프린터 하나씩 점검해", "search"),
    ("제일 가까운 프린터로 안내해 줘", "guide_nearest"),
    ("지금 제일 가까운 소화기 어딨어?", "nearest_here"),
    # look-alikes: questions about the thing, other missions, no object kind of this map
    ("대피할 때 엘리베이터 타도 돼?", None),
    ("대피 요령 알려줘", None),
    ("사람들 다 모여 있어?", None),
    ("소화기 몇 개 있어?", None),
    ("다 찾아줘", None),
    ("원형 복도 정찰하고 다 확인해 줘", None),
    ("가장 가까운 소화기까지 몇 m야?", None),
    ("출구 어디야?", None),
])
def test_takes_and_leaves(idx, q, want):
    assert name(idx, q) == want


def test_no_search_for_a_kind_not_on_this_map(idx):
    from vlmbaseline.spatial.names import KO
    absent = next(n for l, n in KO.items() if l not in idx.labels and " " not in n)
    assert name(idx, f"{absent} 다 찾아줘") is None


def test_pose_rules_need_a_pose(idx):
    assert name(idx, "여기서 가장 가까운 프린터까지 어떻게 가?", pose=None) is None
    assert name(idx, "재집결하자", pose=None) == "rally"  # its tool says the position is needed


def test_there_takes_the_one_object_of_the_last_answer(idx):
    sym = next(o.symbol for o in idx.s.objects if o.label == "printer")
    h = [{"q": "여기서 가장 가까운 프린터 어디 있어?", "a": f"가장 가까운 프린터는 프린터({sym})입니다."}]
    m = rules.match(idx, "그럼 거기까지 어떻게 가?", POSE, h)
    assert m.name == "go_there" and m.args == {"goal": sym}
    two = [o.symbol for o in idx.s.objects if o.label == "printer"][:2]
    h2 = [{"q": "프린터 어디 있어?", "a": f"{two[0]}, {two[1]}에 있습니다."}]
    assert rules.match(idx, "거기까지 어떻게 가?", POSE, h2) is None  # two objects: which one is for the model to ask
    assert rules.match(idx, "거기 옆에 뭐 있어?", POSE, h) is None


def test_there_after_an_area(idx):
    area = next(r["이름"] for r in idx.s.areas.values() if r.get("이름"))
    h = [{"q": f"{area}은 어떤 곳이야?", "a": f"{area}은 넓은 곳입니다. 문(O1)이 있습니다."}]
    m = rules.match(idx, "거기로 데려다 줘", POSE, h)
    assert m.args == {"area": area}


def test_answers_written_by_code(idx):
    idx.pose = POSE
    res = idx.guide_me(label="printer")
    t = rules.guide_text(res)
    assert res["goal"]["symbol"] in t and "m" in t
    n = rules.nearest_text(res, "printer")
    assert n.startswith("가장 가까운 프린터는") and res["goal"]["symbol"] in n


def test_off_switch(idx, monkeypatch):
    monkeypatch.setattr(rules, "ON", False)
    assert name(idx, "재집결하자") is None


def test_guide_text_always_says_the_first_heading():
    res = {"goal": {"symbol": "O1", "label": "plant", "at_arrival": "오른쪽"}, "walking_m": 15.5,
           "steps": [{"turn": "출발", "walk_m": 14}, {"turn": "직진", "walk_m": 1.5}]}
    t = rules.guide_text(res)
    assert "앞으로 곧장 약 14 m" in t and "계속 곧장 약 1.5 m" in t and "오른쪽에 있습니다" in t and "쪽쪽" not in t
