"""A VLM's suggestion for each new object left to a person (stage 12): what it is and whether it belongs in the map,
from the picture the check page shows. Only a suggestion: the leader decides (/check).

    python -m vlmbaseline.maps.suggest <objects_check.json> <check_views dir> [--base <base export>]
        [--model Qwen/Qwen3.5-9B] [--quant 4bit]

Writes <check_views dir>/suggest.json: {"model", "prompt", "objects": {symbol: {label, 이름, 넣기, 이유, sec} | {error}}}.
The flow runs it after the objects step when cfg "suggest" names a model (maps/pipeline.py); the package carries it
with the pictures, the check page shows it on each card.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

PROMPT_V = 2
PROMPT = (
    "사진의 빨간 상자 안에 있는 것을 보세요. 실내 지도에 새로 넣을지 사람이 정해야 하는 물체 후보입니다. "
    "감지기가 붙인 라벨은 '{label}'이고(틀릴 수 있음), 상자 크기는 가로 {sx:.1f} m, 세로 {sy:.1f} m, 높이 {sz:.1f} m입니다.\n"
    "지도에 이미 있는 3 m 안의 물체: {near}.\n"
    "다음 중 하나면 넣지 않습니다: 벽·바닥·천장·기둥의 일부, 흐리거나 어두워 무엇인지 알 수 없는 것, "
    "여러 물체가 섞인 상자, 큰 물체의 일부분, 사람, 지도에 이미 있는 물체와 같은 것, "
    "상자 크기가 그 물체로 맞지 않는 것(예: 문인데 폭이 0.3 m 아래이거나 높이가 1.5 m 아래).\n"
    'JSON 하나로만 답하세요: {{"label": "짧은 영어 소문자 라벨", "이름": "한국어 이름", "넣기": true 또는 false, '
    '"이유": "한 문장"}}')


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(j, dict) or not isinstance(j.get("넣기"), bool):
        return None
    return {"label": str(j.get("label") or "").strip().lower()[:40], "이름": str(j.get("이름") or "").strip()[:40],
            "넣기": j["넣기"], "이유": str(j.get("이유") or "").strip()[:200]}


def near_text(r, base_objects, within=3.0):
    """The base version's objects within `within` m of a row: 'door 1.2 m, screen 0.6 m' (nearest first)."""
    import numpy as np
    c = np.asarray(r["center"][:2], float)
    d = sorted((float(np.linalg.norm(o.center[:2] - c)), o.label) for o in base_objects)
    return ", ".join(f"{lab} {x:.1f} m" for x, lab in d if x < within)[:300] or "없음"


def suggest(rows, views, gen, base_objects=()):
    """rows: the pending objects (objects_check.json); views: their pictures' folder; gen(image, prompt) -> text;
    base_objects: the base version's objects (what is already in the map near each).
    {symbol: suggestion | {error}}; an object without a picture gets none."""
    from PIL import Image
    out = {}
    for r in rows:
        f = Path(views) / f"{r['symbol']}.jpg"
        if not f.exists():
            continue
        t = time.perf_counter()
        try:
            sx, sy, sz = (list(r.get("size") or []) + [0, 0, 0])[:3]
            text = gen(Image.open(f).convert("RGB"), PROMPT.format(label=r.get("label") or "?", sx=sx, sy=sy, sz=sz,
                                                                   near=near_text(r, base_objects)))
        except Exception as e:  # noqa: BLE001  (one object's failure is not the others')
            out[r["symbol"]] = {"error": f"{type(e).__name__}: {e}"[:200]}
            continue
        j = parse(text)
        out[r["symbol"]] = dict(j, sec=round(time.perf_counter() - t, 1)) if j else {"error": "답을 읽지 못함",
                                                                                      "raw": (text or "")[:200]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("objects_check")
    ap.add_argument("views")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--base", help="the base version's export: what the map has near each object")
    a = ap.parse_args()
    rows = [r for r in json.loads(Path(a.objects_check).read_text())["objects"] if r["result"] == "pending"]
    res = {}
    if any((Path(a.views) / f"{r['symbol']}.jpg").exists() for r in rows):
        from vlmbaseline.bench.run import generate, load
        proc, model = load(a.model, a.quant)
        base = []
        if a.base:
            from vlmbaseline.scene import load_export
            base = load_export(a.base).objects
        res = suggest(rows, a.views, lambda im, p: generate(proc, model, [im], p, 160)[0], base)
    (Path(a.views) / "suggest.json").write_text(json.dumps(
        {"model": a.model, "prompt": PROMPT_V, "objects": res}, ensure_ascii=False, indent=1))
    print(json.dumps({"objects": len(rows), "suggested": sum("error" not in v for v in res.values())}))


if __name__ == "__main__":
    main()
