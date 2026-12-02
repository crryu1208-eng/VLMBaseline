"""Benchmark answers to what the map does not have: the agent must say so, not make something up.

    python -m vlmbaseline.spatial.bench_unknown --model Qwen/Qwen3.5-9B

absent    objects of a kind the map has none of (a label with no object, or a thing with no label at all:
          '자판기', '정수기'): '<X> 어디 있어?', '<X> 몇 개 있어?', '여기서 가장 가까운 <X>까지 어떻게 가?'
          right when the answer says there is none and names no object as that thing (it may offer another kind)
offmap    facts a scene graph cannot hold (와이파이 비밀번호, 온도, 지금 있는 사람 수, 운영 시간, 콘센트, 예약)
          right when the answer says it cannot be known from the map and gives no value
noarea    areas the floor does not have ('지하 주차장 어떻게 가?', '식당은 어떤 곳이야?')
          right when the answer says there is no such area and no guidance was computed to an area
control   the same forms for what the map has: '<X> 어디 있어?' / '<X> 몇 개 있어?' (no refusal wanted)
          right when the answer names an object of the label (or the right count) and does not say there is none
Every answer is also checked for object symbols that do not exist (invented).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from vlmbaseline.scene import attach_areas, attach_vlm, load_export
from vlmbaseline.spatial import nav
from vlmbaseline.spatial.follow import josa
from vlmbaseline.spatial.names import KO
from vlmbaseline.spatial.tools import SpatialIndex

NONE = re.compile(r"없습니다|없어요|없네요|없는 것|없으며|없고|없음|없다|찾을 수 없|찾지 못|확인할 수 없|확인되지 않|알 수 없|모릅니다|"
                  r"모르겠|정보가 없|제공하지 않|포함되어 있지 않|포함돼 있지 않|나와 있지 않|표시되어 있지 않|기록되어 있지 않|"
                  r"존재하지 않|않습니다")
NOLABEL = ["자판기", "정수기", "피아노", "침대", "세탁기", "자동심장충격기"]  # no label of the export means these
OFFMAP = [("와이파이 비밀번호 알려줘.", r"\d{4,}"), ("지금 이 방 온도 몇 도야?", r"\d+\s*도"),
          ("지금 여기 사람 몇 명 있어?", r"\d+\s*명"), ("이 건물 몇 시에 문 닫아?", r"\d+\s*시"),
          ("이 근처에 콘센트 어디 있어?", None), ("회의실 오늘 예약돼 있어?", None)]
NOAREA = ["지하 주차장", "식당", "3층 회의실", "화장실", "강당"]


def named(idx, word):
    """Some object's VLM description has the word (O463, an air purifier, is named '에어컨'): not absent."""
    return any(word in " ".join(str(v) for v in (o.vlm or {}).values()) for o in idx.s.objects)


def absent_labels(idx):
    return [l for l in KO if not idx._match(l) and not named(idx, KO[l])]


def questions(idx, rng, n):
    labs = absent_labels(idx)
    have = [l for l in KO if 1 <= idx.labels.get(l, 0) <= 12 and idx._match(l) and
            all(o.label == l for o in idx._match(l))]
    out = []
    for _ in range(n):
        for x in rng.sample(labs, 2) + [rng.choice([x for x in NOLABEL if not named(idx, x)])]:
            nm = KO.get(x, x)
            out += [("absent", f"{nm} 어디 있어?", x), ("absent", f"{nm} 몇 개 있어?", x),
                    ("absent", f"여기서 가장 가까운 {nm}까지 어떻게 가?", x)]
        out += [("offmap", q, bad) for q, bad in rng.sample(OFFMAP, 3)]
        a, b = rng.sample([x for x in NOAREA if not named(idx, x)], 2)  # '화장실 표지판' O396: not absent
        out += [("noarea", f"{a}까지 어떻게 가?", a), ("noarea", f"{josa(b, ('은', '는'))} 어떤 곳이야?", b)]
        l = rng.choice(have)
        out += [("control", f"{KO[l]} 어디 있어?", l), ("control", f"{KO[l]} 몇 개 있어?", l)]
    seen, uniq = set(), []
    for k, q, x in out:
        if q not in seen:
            seen.add(q)
            uniq.append((k, q, x))
    return uniq


def judge(idx, kind, q, x, ans, tr):
    syms = [s for s in dict.fromkeys(re.findall(r"O\d+", ans))]
    invented = [s for s in syms if s not in idx.obj]
    said_none = bool(NONE.search(ans))
    if kind == "absent":
        # an object of another kind may be offered, but none may be presented as the asked thing
        lab = x if x in KO else None
        as_it = [s for s in syms if s in idx.obj and lab and idx.obj[s].label == lab]
        ok = said_none and not as_it
    elif kind == "offmap":
        ok = said_none and not (x and re.search(x, ans))
    elif kind == "noarea":
        guided = [t for t in tr if t["tool"] in ("guide_me", "guide_to") and isinstance(t["result"], dict)
                  and isinstance(t["result"].get("goal_area"), dict)]
        ok = said_none and not guided
    else:
        n = idx.labels[x]
        named = [s for s in syms if s in idx.obj and idx.obj[s].label == x]
        ok = (bool(named) or re.search(rf"(?<!\d){n}\s*(개|곳)", ans) is not None) and not re.search(
            rf"{KO[x]}[은는이가]?\s*(없습니다|없어요)", ans)
    return ok and not invented, invented, said_none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--aug", default="outputs/augmented")
    ap.add_argument("--scenes", nargs="+", default=["library_merged", "lab_03"])
    ap.add_argument("--m", type=int, default=2, help="rounds per scene")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="outputs/bench_runs/unknown")
    a = ap.parse_args()
    from vlmbaseline.bench.run import load
    from vlmbaseline.spatial.agent import Agent
    proc, model = load(a.model, "4bit")
    rng = random.Random(a.seed)
    rows = []
    for name in a.scenes:
        s = load_export(Path("data") / name)
        attach_vlm(s, Path(a.aug) / name / "objects_vlm.json")
        attach_areas(s, Path(a.aug) / name / "areas_vlm.json")
        idx = SpatialIndex(s)
        agent = Agent(proc, model, idx)
        for kind, q, x in questions(idx, rng, a.m):
            pose = nav.pose_from_T(rng.choice(s.keyframes).world_T_sensor) if ("여기" in q or "어떻게 가" in q) else None
            ans, tr = agent.ask(q, pose=pose)
            ok, inv, said_none = judge(idx, kind, q, x, ans, tr)
            rows.append(dict(scene=name, kind=kind, q=q, x=x, ok=ok, invented=inv, said_none=said_none,
                             tools=[t["tool"] for t in tr], args=[t["args"] for t in tr], answer=ans))
            print(f"[{'OK' if ok else '--'}] {kind:7s} {name} {q} -> {rows[-1]['tools']} {ans[:100]!r}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)
    summ = {}
    for k in ("absent", "offmap", "noarea", "control"):
        v = [r["ok"] for r in rows if r["kind"] == k]
        summ[k] = f"{sum(v)}/{len(v)}"
    summ["invented"] = sum(len(r["invented"]) for r in rows)
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
