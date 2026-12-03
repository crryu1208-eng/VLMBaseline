#!/usr/bin/env bash
# The 12 agent benches with a model served by vLLM (Orin runtime candidate, docs/resource_2026-12-03.md 3.5).
# vLLM lives in its own environment (VLLM, default ~/vllm-env); the benches run unchanged through VLM_SERVER.
#   scripts/bench_vllm.sh [served_model] [processor_model] [out_dir]
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}; VLLM=${VLLM:-$HOME/vllm-env}
SERVED=${1:-RedHatAI/Qwen3.5-4B-quantized.w4a16}; M=${2:-Qwen/Qwen3.5-4B}
O=${3:-outputs/bench_runs/small/4b_vllm}; mkdir -p "$O"; rm -f "$O/samples.jsonl"
echo idle > "$O/tag"
$PY -m vlmbaseline.bench.resmon "$O/samples.jsonl" --tag-file "$O/tag" --match vllm & SP=$!
sleep 20
echo serve > "$O/tag"
# max-num-seqs: Qwen3.5 (DeltaNet) needs one state block per sequence; the default 256 does not fit
"$VLLM/bin/vllm" serve "$SERVED" --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs 8 \
  --limit-mm-per-prompt '{"image":0,"video":0}' > "$O/server.log" 2>&1 & VP=$!
trap 'kill $VP $SP 2>/dev/null' EXIT
until curl -sf localhost:8000/v1/models >/dev/null; do sleep 2; kill -0 $VP 2>/dev/null || { echo "server died"; exit 1; }; done
echo "[$(date +%T)] server up"
export VLM_SERVER=http://localhost:8000
run() { name=$1; shift; s=$(date +%s); echo "$name" > "$O/tag"; echo "[$(date +%T)] $name start"
        "$@" > "$O/$name.log" 2>&1; echo "[$(date +%T)] $name exit $? $(( $(date +%s) - s )) s"; }
run qa        $PY -m vlmbaseline.spatial.bench_qa $M --out "$O/qa"
run dialog    $PY -m vlmbaseline.spatial.bench_dialog $M
run pose      $PY -m vlmbaseline.spatial.bench_pose $M
run areas     $PY -m vlmbaseline.spatial.bench_areas $M
run grounding $PY -m vlmbaseline.spatial.bench_grounding $M
run search    $PY -m vlmbaseline.spatial.bench_search --agent $M
run unknown   $PY -m vlmbaseline.spatial.bench_unknown --model $M --out "$O/unknown"
run mission   $PY -m vlmbaseline.spatial.bench_mission --model $M --n 2 --out "$O/mission"
run evac      $PY -m vlmbaseline.spatial.bench_evac --model $M --n 2 --out "$O/evac"
run recon     $PY -m vlmbaseline.spatial.bench_recon --model $M --n 2 --out "$O/recon"
run exits     $PY -m vlmbaseline.spatial.bench_exits --model $M --out "$O/exits"
run rally     $PY -m vlmbaseline.spatial.bench_rally --model $M --n 2 --out "$O/rally"
echo idle > "$O/tag"
$PY -m vlmbaseline.bench.res_report "$O/samples.jsonl" | tee "$O/report.txt"
echo "[$(date +%T)] all done"
