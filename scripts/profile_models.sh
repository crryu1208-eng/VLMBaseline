#!/usr/bin/env bash
# Resource profile per model (docs/resource_2026-12-03.md): idle 20 s, load/prefill/decode speed, then bench_qa (72 questions)
# while vlmbaseline.bench.resmon samples GPU/CPU/RAM/power. Same script on the laptop and on the Orin (tegrastats).
#   scripts/profile_models.sh [out_dir] [model ...]
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}
O=${1:-outputs/bench_runs/prof}; shift || true
MODELS=${*:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B Qwen/Qwen3.5-9B}
mkdir -p "$O"; rm -f "$O/samples.jsonl" "$O/speed.jsonl"
echo idle > "$O/tag"
$PY -m vlmbaseline.bench.resmon "$O/samples.jsonl" --tag-file "$O/tag" --match "vlmbaseline." & SP=$!
trap 'kill $SP 2>/dev/null' EXIT
sleep 20
for M in $MODELS; do
  t=$(basename "$M" | tr 'A-Z' 'a-z')
  echo "$t:speed" > "$O/tag"; echo "[$(date +%T)] $t speed"
  $PY -m vlmbaseline.bench.llm_speed "$M" --out "$O/speed.jsonl" > "$O/speed_$t.log" 2>&1
  echo idle > "$O/tag"; sleep 10
  echo "$t:qa" > "$O/tag"; echo "[$(date +%T)] $t qa"
  $PY -m vlmbaseline.spatial.bench_qa "$M" --out "$O/qa_$t" > "$O/qa_$t.log" 2>&1
  echo idle > "$O/tag"; sleep 10
done
$PY -m vlmbaseline.bench.res_report "$O/samples.jsonl" --questions 72 | tee "$O/report.txt"
echo "[$(date +%T)] all done"
