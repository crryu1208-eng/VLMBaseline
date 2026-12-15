"""The 12 agent benches of one run folder as one table (docs/bench_2026-12-02_small_models.md): what the model got right,
missions started for non-mission sentences, and the median time of a question.

    python -m vlmbaseline.bench.agent_score outputs/bench_runs/small/4b_vllm [more run folders ...]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

# bench -> (log, the summary keys whose 'a/b' values add up to the bench's score)
BENCHES = [
    ("질문 답", "qa", ("structured", "natural")),
    ("이어지는 대화", "dialog", ("go_there", "beside", "from_there", "area_go", "other", "switch", "no_start")),
    ("내 위치 기준 질문", "pose", ("guide", "around", "nopose")),
    ("구역", "areas", ("where", "to_name", "to_kind", "list")),
    ("답할 수 없는 질문 거절", "grounding", ("unanswerable",)),
    ("생김새로 찾기", "search", ("agent",)),
    ("지도에 없는 것", "unknown", ("offmap", "control")),
    ("수색 명령", "mission", ("model_mission",)),
    ("대피 명령", "evac", ("model_evac",)),
    ("정찰 명령", "recon", ("model_recon",)),
    ("출입구", "exits", ("model_exits",)),
    ("집결", "rally", ("model_rally",)),
]
MISSIONS = ("mission", "evac", "recon", "exits", "rally")


def frac(v):
    a, b = str(v).split("/")
    return int(a), int(b)


def summary(log):
    """The last JSON line of a bench log (its summary); search prints 'agent: a/b' instead."""
    text = log.read_text(errors="replace") if log.exists() else ""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    m = re.search(r"agent:\s*(\d+/\d+)", text)
    return {"agent": m.group(1)} if m else None


def misfires(run):
    """Non-mission sentences that started a mission, and missions started on the wrong target."""
    run, wrong_start, wrong_target, n = Path(run), 0, 0, 0
    for b in MISSIONS:
        f = run / b / "model.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            r = json.loads(line)
            if r.get("kind") == "not":
                n += 1
                wrong_start += not r.get("ok")  # the bench's mission tool ran for it
            elif not r.get("ok") and r.get("calls"):
                wrong_target += 1  # started, but not with what was said
    return wrong_start, n, wrong_target


def qa_seconds(run):
    s = summary(run / "qa.log") or {}
    return s.get("sec_median")


def score(run):
    run = Path(run)
    rows, tot = [], [0, 0]
    for name, log, keys in BENCHES:
        s = summary(run / f"{log}.log")
        if s is None:
            rows.append((name, None))
            continue
        a = b = 0
        for k in keys:
            if k in s:
                x, y = frac(s[k])
                a, b = a + x, b + y
        rows.append((name, (a, b)))
        tot[0] += a
        tot[1] += b
    return rows, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    res = [score(r) for r in a.runs]
    print("| 벤치 | " + " | ".join(Path(r).name for r in a.runs) + " |")
    print("|---|" + "---|" * len(a.runs))
    for i, (name, _, _) in enumerate(BENCHES):
        cells = [f"{v[0]}/{v[1]}" if (v := rs[0][i][1]) else "-" for rs in res]
        print(f"| {name} | " + " | ".join(cells) + " |")
    m = []
    for rs in res:
        a_, b_ = 0, 0
        for name, v in rs[0]:
            if v and name in ("수색 명령", "대피 명령", "정찰 명령", "출입구", "집결"):
                a_, b_ = a_ + v[0], b_ + v[1]
        m.append(f"{a_}/{b_}")
    print("| 임무 명령 소계 | " + " | ".join(m) + " |")
    print("| **합계** | " + " | ".join(f"**{t[0]}/{t[1]} ({100 * t[0] / max(t[1], 1):.1f}%)**" for _, t in res) + " |")
    print("| 임무 아닌 문장에서 임무 시작 | " + " | ".join(f"{w}/{n}" for w, n, _ in map(misfires, a.runs)) + " |")
    print("| 임무 도구를 틀린 인자로 부름 (오류로 끝난 것 포함) | " + " | ".join(str(t) for _, _, t in map(misfires, a.runs)) + " |")
    print("| 질문 하나 (qa 중앙값) | " + " | ".join(f"{s:g} s" if (s := qa_seconds(Path(r))) else "-" for r in a.runs) + " |")


if __name__ == "__main__":
    main()
