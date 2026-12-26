#!/usr/bin/env bash
# Decision scoring for D3 seed 42 against the paper's arms. Needs the paper's judge running
# (Qwen2.5-7B-Instruct-AWQ, README "vllm serve"; LLM_BASE_URL and LLM_MODEL set).
# True values are the committed ones in results/utility (never re-judged), so D3 is measured on
# the same scale as F, G and D. First re-scores one existing arm F file: if the judge does not
# reproduce the committed regrets, stop, because the comparison would not be like for like.
#   D3_PRED=~/nemotron-d3/outputs/d3_full/candidates_s42 F_PRED=<...>/outputs/sft_candidates \
#       PY=<python> bash scripts/score_d3.sh
# Resumable: scored files that exist are kept. Compare: scripts/compare_d3_f.py
set -euo pipefail
cd "$(dirname "$0")/.."
D3_PRED=${D3_PRED:?folder with D3 <set>_b<n>.jsonl files}
F_PRED=${F_PRED:?folder with arm F <set>_b<n>.jsonl files}
OUT=${OUT:-results/utility_d3}; PY=${PY:-python}; WORKERS=${WORKERS:-32}
JUDGE=${JUDGE:-llm}
[ "$JUDGE" = llm ] && $PY -m wm.llm_client --ping
mkdir -p "$OUT/scored" "$OUT/judge_repeat"
score() {  # set arm pred out
    [ -s "$4" ] && return 0
    [ -s "$3" ] || { echo "missing predictions: $3"; exit 1; }
    $PY -m wm.utility.score score --states "data/eval/$1_branched_states.jsonl" \
        --true-values "results/utility/$1_true_values.jsonl" --pred "$3" --format generic \
        --mode top1 --arm "$2" --judge "$JUDGE" --workers "$WORKERS" --out "$4.tmp"
    mv "$4.tmp" "$4"
}
f=bytesized32_F_top1_b256.jsonl
score bytesized32 F "$F_PRED/bytesized32_b256.jsonl" "$OUT/judge_repeat/$f"
$PY scripts/compare_d3_f.py --check-repeat "results/utility/scored/$f" "$OUT/judge_repeat/$f"
for set in bytesized32 alfworld sciworld sciworld_seen; do
    for n in 32 64 128 256 512 1024; do
        score "$set" D3 "$D3_PRED/${set}_b$n.jsonl" "$OUT/scored/${set}_D3_top1_b$n.jsonl"
    done
done
$PY scripts/compare_d3_f.py --d3 "$OUT/scored" --out "$OUT/d3_vs_f.json"
