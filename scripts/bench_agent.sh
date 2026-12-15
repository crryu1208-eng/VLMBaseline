#!/usr/bin/env bash
# The 12 agent benches of docs/bench_2026-12-02_small_models.md into one folder; score with
#   python -m vlmbaseline.bench.agent_score <out_dir>
# With VLM_SERVER set the model is the one served there (scripts/bench_vllm.sh), else transformers + bitsandbytes 4bit.
# VLM_RULES=0 turns the fixed rules (spatial/rules.py) off. TAG (optional) is written to <out_dir>/tag per bench
# for vlmbaseline.bench.resmon.
#   scripts/bench_agent.sh <model> <out_dir> [bench ...]
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}
M=$1; O=$2; shift 2
BENCHES=${*:-qa dialog pose areas grounding search unknown mission evac recon exits rally}
mkdir -p "$O"
# these benches write their rows to outputs/bench_<name>.json: keep the ones there and move the new ones into $O
KEEP=$(mktemp -d); cp outputs/bench_{dialog,pose,areas,grounding,search}.json "$KEEP"/ 2>/dev/null
trap 'cp "$KEEP"/*.json outputs/ 2>/dev/null; rm -rf "$KEEP"' EXIT
run() { name=$1; shift; s=$(date +%s); echo "$name" > "$O/tag"; echo "[$(date +%T)] $name start"
        "$@" > "$O/$name.log" 2>&1; echo "[$(date +%T)] $name exit $? $(( $(date +%s) - s )) s"
        [ -f "outputs/bench_$name.json" ] && cp "outputs/bench_$name.json" "$O/"; }
for b in $BENCHES; do case $b in
  qa)        run qa        $PY -m vlmbaseline.spatial.bench_qa "$M" --out "$O/qa" ;;
  dialog)    run dialog    $PY -m vlmbaseline.spatial.bench_dialog "$M" ;;
  pose)      run pose      $PY -m vlmbaseline.spatial.bench_pose "$M" ;;
  areas)     run areas     $PY -m vlmbaseline.spatial.bench_areas "$M" ;;
  grounding) run grounding $PY -m vlmbaseline.spatial.bench_grounding "$M" ;;
  search)    run search    $PY -m vlmbaseline.spatial.bench_search --agent "$M" ;;
  unknown)   run unknown   $PY -m vlmbaseline.spatial.bench_unknown --model "$M" --out "$O/unknown" ;;
  mission)   run mission   $PY -m vlmbaseline.spatial.bench_mission --model "$M" --n 2 --out "$O/mission" ;;
  evac)      run evac      $PY -m vlmbaseline.spatial.bench_evac --model "$M" --n 2 --out "$O/evac" ;;
  recon)     run recon     $PY -m vlmbaseline.spatial.bench_recon --model "$M" --n 2 --out "$O/recon" ;;
  exits)     run exits     $PY -m vlmbaseline.spatial.bench_exits --model "$M" --out "$O/exits" ;;
  rally)     run rally     $PY -m vlmbaseline.spatial.bench_rally --model "$M" --n 2 --out "$O/rally" ;;
esac; done
echo idle > "$O/tag"
