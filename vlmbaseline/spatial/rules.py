"""Fixed rules: commands and short questions answered by code before the model is asked (design 3rd draft 2.3,
layers 1-2). The device model (Qwen3.5-4B) misses some of these that the 9B gets (docs/bench_2026-12-02_small_models.md):
it says '위치를 모릅니다' with a pose, answers '거기까지 어떻게 가?' without taking the object of the last answer, and
answers a rally command with plain guidance. A rule takes a sentence only when its form is plain; anything else is left
to the model, so a rule may miss a sentence but should not take one that means something else.

    m = match(idx, question, pose, history)   # None, or a Rule: which tool with which arguments
    m.tool, m.args                             # the agent runs it and writes the answer by code

Rules (in this order):
  evacuate      '대피하자', '<곳>으로 대피해', '빨리 빠져나가자'        -> evacuate (the agent fills goal)
  rally         '재집결하자', '어디서 모이는 게 좋아?', '<곳>으로 집결'    -> rally (the agent fills mode / point)
  search        '<물체> 다 찾아줘', '<물체> 위치 다 점검해 줘'           -> search_mission (the agent fills labels / area)
  go_there      '거기까지 어떻게 가?' after an answer that named one object or one area -> guide_me to it
  guide_nearest '여기서 가장 가까운 <물체>까지 어떻게 가?' (pose known)    -> guide_me(label)
  nearest_here  '여기서 가장 가까운 <물체> 어디 있어?' (pose known)       -> the nearest by walking, said by code
VLM_RULES=0 in the environment turns the rules off (to measure what the model alone does).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from vlmbaseline.spatial.follow import SAY_TURN, josa, ko_name
from vlmbaseline.spatial.names import ALIAS, KO

ON = os.environ.get("VLM_RULES", "1") != "0"

# a question about the thing, not a command to do it ('대피할 때 엘리베이터 타도 돼?', '사람들 모여 있어?')
ASKING = re.compile(r"(해도|써도|타도|가도)\s*(돼|되|될)|어떻게\s*해|방법|요령|이유|왜|언제|몇\s*(명|번|개)|"
                    r"(있어|있니|있나|있어요|있습니까|했어|했니|봤어|됐어|됐니)\s*[?？]?\s*$")
EVAC = re.compile(r"(대피|후송|탈출)\s*(하자|해|해요|해야|합시다|하겠|시켜|시작|할게|하려|하자고)|"
                  r"빠져\s*나가(자|야|요|겠|려)|(대피|후송)\s*(경로|길)\s*(안내|알려)|(으로|로)\s*(대피|후송|탈출)")
RALLY = re.compile(r"재집결|집결|(다시|다들|모두|전원|같이)\s*모(이|여|입)|모일\s*(곳|데|장소|지점)|모이는\s*(게|곳|데)|"
                   r"모일까|모이면\s*(좋|될)")
SEARCH = re.compile(r"(다|전부|모두|빠짐없이|하나씩|모조리)\s*(찾아|점검|확인|수색|살펴|체크)|수색\s*(해|하자|시작)")
RECON = re.compile(r"정찰|둘러보고")
THERE = re.compile(r"^\s*(?:그럼\s*)?(?:거기|그곳|그 곳|저기|그쪽)\s*(?:까지|로|으로|에)?\s*(?:는\s*)?"
                   r"(?:어떻게\s*가|가는\s*길|가려면|데려다|안내해|안내\s*해|가자|길\s*알려)")
NEAREST = re.compile(r"^\s*(?:여기서|여기에서|지금|내\s*주변에서?|이\s*근처에서?|근처에서?)?\s*(?:가장|제일)\s*가까운\s*"
                     r"(?P<n>[가-힣A-Za-z ]+?)\s*(?:은|는|이|가)?\s*(?:어디|어딨|어디에|위치)")

GUIDE_NEAREST = re.compile(r"^\s*(?:여기서|여기에서|지금|내\s*위치에서|이\s*근처에서?)?\s*(?:가장|제일)\s*가까운\s*"
                           r"(?P<n>[가-힣A-Za-z ]+?)\s*(?:까지|으로|로|에)\s*(?:어떻게\s*가|가는\s*길|안내|데려다|가려면|길\s*알려)")


@dataclass
class Rule:
    name: str
    tool: str
    args: dict = field(default_factory=dict)


def names_of(idx):
    """Korean name (and alias, and the English label) -> label, for the labels of this map."""
    out = {n: l for l, n in KO.items() if l in idx.labels}
    out.update({a: l for a, l in ALIAS.items() if l in idx.labels})
    out.update({l: l for l in idx.labels})
    return out


def labels_named(idx, text):
    """Labels of this map whose names start a word of the text; a name inside a longer named one is left out
    ('안내판' in '스탠드 안내판'), and so is '상자' in '부상자'."""
    names = names_of(idx)
    hit = {n: l for n, l in names.items() if re.search(r"(?<![가-힣A-Za-z])" + re.escape(n), text)}
    keep = [n for n in hit if not any(n != m and n in m for m in hit)]
    return list(dict.fromkeys(hit[n] for n in keep))


def symbols(idx, text):
    return [x for x in dict.fromkeys(re.findall(r"O\d+", (text or "").upper())) if x in idx.obj]


def match(idx, question, pose=None, history=None, asked_areas=None):
    """The rule that takes this sentence, or None (then the model answers). asked_areas: {area id: name} of the areas
    named in the question (the agent finds them)."""
    if not ON:
        return None
    q = question.strip()
    asked_areas = asked_areas or {}
    asking = bool(ASKING.search(q))
    if EVAC.search(q) and not asking:
        return Rule("evacuate", "evacuate")
    if RALLY.search(q) and not asking and not EVAC.search(q):
        return Rule("rally", "rally")
    if SEARCH.search(q) and not asking and not RECON.search(q):
        rest = q
        for n in asked_areas.values():
            rest = rest.replace(n, " ")
        if labels_named(idx, rest):
            return Rule("search", "search_mission")
    if pose is None:
        return None
    past = [h for h in (history or []) if h.get("q") and h.get("a")]
    if past and THERE.search(q) and not labels_named(idx, q) and not symbols(idx, q) and not asked_areas:
        g = _referent(idx, past[-1])
        if g:
            return Rule("go_there", "guide_me", g)
    m = GUIDE_NEAREST.match(q)
    if m and not asked_areas:
        lab = names_of(idx).get(m.group("n").strip())
        if lab:
            return Rule("guide_nearest", "guide_me", {"label": lab})
    m = NEAREST.match(q)
    if m and not asked_areas:
        n = m.group("n").strip()
        lab = names_of(idx).get(n)
        if lab:
            return Rule("nearest_here", "guide_me", {"label": lab})
    return None


def _referent(idx, turn):
    """What '거기' points to after this turn: the one area the question named (and no object kind), else the one object
    of the answer (of the kind the question named, when it named one); None when it is not one thing."""
    areas = {k: r["이름"] for k, r in idx.s.areas.items() if r.get("이름") and r["이름"] in turn["q"]}
    areas = {k: n for k, n in areas.items() if not any(n != m and n in m for m in areas.values())}
    rest = turn["q"]
    for n in areas.values():
        rest = rest.replace(n, " ")
    labs = labels_named(idx, rest)
    if len(areas) == 1 and not labs:
        return {"area": next(iter(areas.values()))}
    syms = symbols(idx, turn["a"])
    if labs:
        syms = [x for x in syms if idx.obj[x].label in labs] or ([] if len(syms) != 1 else syms)
    return {"goal": syms[0]} if len(syms) == 1 else None


def guide_text(res, lead=None):
    """A guide_me result as sentences, written by code: where to, how far, then each leg (as said while walking)."""
    if res.get("already_there"):
        return f"이미 {res['goal_area']['name']}에 있습니다."
    if isinstance(res.get("goal"), dict):
        g = res["goal"]
        where = f"{ko_name(g.get('name'), g['label'])}({g['symbol']})"
    else:
        where = res["goal_area"]["name"] or "그 구역"
    if res.get("reachable") is False:
        return f"지금 위치에서 {where}까지 가는 길을 찾지 못했습니다."
    out = [lead or f"{where}까지 걸어서 약 {res['walking_m']:g} m입니다."]
    if res.get("warning"):
        out.insert(0, res["warning"] + ".")
    for i, st in enumerate(res.get("steps", [])):
        t = st["turn"]
        straight = "앞으로 곧장 " if i == 0 else "계속 곧장 "  # the first heading is always said, straight on too
        s = (straight if t in ("출발", "직진") else SAY_TURN.get(t, t) + ", ") + f"약 {st['walk_m']:g} m 가세요"
        for p in st.get("passing", [])[:1]:
            s += f". {p['side']}에 {josa(ko_name(p.get('name'), p['label']) + '(' + p['symbol'] + ')', ('이', '가'))} 보입니다"
        if st.get("into_area"):
            s += f". {josa(st['into_area'], ('으로', '로'))} 들어갑니다"
        out.append(s + ".")
    if isinstance(res.get("goal"), dict) and res["goal"].get("at_arrival"):
        side = res["goal"]["at_arrival"]
        out.append(f"도착하면 {side if side.endswith('쪽') else side + '쪽'}에 있습니다.")
    return " ".join(out)


def nearest_text(res, label):
    """'가장 가까운 화분은 화분(O836)입니다. 뒤쪽 약 2.0 m, 걸어서 약 2.5 m입니다.'"""
    if "error" in res:
        return f"갈 수 있는 곳에 {josa(KO.get(label, label), ('이', '가'))} 없습니다."
    g = res["goal"]
    now = g["now"]
    side = "바로 앞" if now["direction"] == "앞" else f"{now['direction']}쪽"
    return (f"가장 가까운 {josa(KO.get(label, label), ('은', '는'))} {ko_name(g.get('name'), g['label'])}({g['symbol']})입니다. "
            f"{side}({now['clock']}시 방향) 직선 약 {now['dist_m']:g} m, 걸어서 약 {res['walking_m']:g} m입니다.")
