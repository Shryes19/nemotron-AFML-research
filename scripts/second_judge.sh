#!/usr/bin/env bash
# One GPU-queue job: re-judge everything at n = 256 with a judge from another model family
# (limitation "the judge, Qwen2.5-7B, is the same family as arm G"). Starts its own vLLM server,
# judges the true values of all 4 sets afresh, scores every arm's existing predictions, stops the
# server. Nothing is retrained. Only ever stops the server it started. docs/SECOND_JUDGE.md.
#
#   bash scripts/second_judge.sh llama     # Llama-3.1-8B-Instruct, AWQ int4 (~6 GB)
#   bash scripts/second_judge.sh gemma     # Gemma 4 E4B-it, official weights, fp8 on load (~8 GB)
#
# Arms scored (missing ones are skipped with a note):
#   G, F, old D (top1, topk, native)  $PRED_ROOT/{generic,sft,jepa}_candidates/<set>_b256.jsonl
#   D3 (seed 42)                      $D3_PRED/<set>_b256.jsonl
#   D2 (every seed)                   D2_RUNS="ARM:ENV:SEED:RUNDIR ..." as in scripts/judge_d2.sh
#                                     (uses RUNDIR/budget_256/candidates_{nn,dec}.jsonl)
# Output: results/utility_<judge>/ (true values + scored/). Resumable: finished files are kept.
# Compare afterwards (CPU): see "compare" in docs/SECOND_JUDGE.md.
set -euo pipefail
cd "$(dirname "$0")/.."
JNAME=${1:?llama or gemma}
case $JNAME in
    llama) MODEL=${MODEL:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}; EXTRA=${EXTRA:-} ;;
    gemma) MODEL=${MODEL:-google/gemma-4-E4B-it}; EXTRA=${EXTRA:---quantization fp8} ;;
    *) echo "unknown judge $JNAME (llama or gemma)"; exit 1 ;;
esac
VLLM_PY=${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python}
PY=${PY:-$VLLM_PY}; PORT=${PORT:-8012}; WORKERS=${WORKERS:-32}; N=${BUDGET:-256}
PRED_ROOT=${PRED_ROOT:-$HOME/nemotron-AFML-research/outputs}
G_DIR=${G_DIR:-results/g_candidates}
D3_PRED=${D3_PRED:-$HOME/nemotron-d3/outputs/d3_full/candidates_s42}
D2_RUNS=${D2_RUNS:-}
SETS="alfworld sciworld sciworld_seen bytesized32"
OUT=results/utility_$JNAME; LOG=outputs/second_judge/$JNAME
mkdir -p "$OUT/scored" "$LOG"
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=$MODEL
# the answer cache is keyed by model name, so Qwen's cached answers are never reused here

if (exec 3<> "/dev/tcp/localhost/$PORT") 2> /dev/null; then echo "port $PORT is in use"; exit 1; fi
# shellcheck disable=SC2086
VLLM_USE_FLASHINFER_SAMPLER=0 setsid "$(dirname "$VLLM_PY")/vllm" serve "$MODEL" --port "$PORT" \
    --host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
    --seed 0 $EXTRA > "$LOG/vllm.log" 2>&1 &
SERVER=$!
trap 'kill -- -$SERVER 2> /dev/null || true; wait $SERVER 2> /dev/null || true' EXIT
for i in $(seq 180); do                 # up to 30 min (first run downloads the weights)
    curl -sf "http://localhost:$PORT/health" > /dev/null && break
    if ! kill -0 $SERVER 2> /dev/null; then
        echo "judge server died:"; tail -n 30 "$LOG/vllm.log"
        grep -qiE "gated|401|403|access to model" "$LOG/vllm.log" && \
            echo "=> the model is gated for this account: accept its licence on huggingface.co and run 'huggingface-cli login'"
        exit 1
    fi
    [ "$i" = 180 ] && { echo "judge server not ready after 30 min"; exit 1; }
    sleep 10
done
$PY -m wm.llm_client --ping

score() {  # set arm format mode pred out
    [ -s "$6" ] && return 0
    [ -s "$5" ] || { echo "note: missing $5, skipped"; return 0; }
    echo "== $1 $2 $4 ($(basename "$6"))"
    $PY -m wm.utility.score score --states "data/eval/$1_branched_states.jsonl" \
        --true-values "$OUT/$1_true_values.jsonl" --pred "$5" --format "$3" --mode "$4" \
        --arm "$2" --judge llm --workers "$WORKERS" --out "$6.tmp"
    mv "$6.tmp" "$6"
}
{
    echo "judge $JNAME = $MODEL, n = $N, started $(date '+%F %T')"
    # 1) true values with this judge (the Qwen ones in results/utility are never touched)
    for s in $SETS; do
        $PY -m wm.utility.score true-values --states "data/eval/${s}_branched_states.jsonl" \
            --out "$OUT/${s}_true_values.jsonl" --judge llm --workers "$WORKERS"
    done
    # 2) paper arms, cheapest first
    for s in $SETS; do score "$s" D jepa native "$PRED_ROOT/jepa_candidates/${s}_b$N.jsonl" "$OUT/scored/${s}_D_native_b$N.jsonl"; done
    for s in $SETS; do score "$s" F generic top1 "$PRED_ROOT/sft_candidates/${s}_b$N.jsonl" "$OUT/scored/${s}_F_top1_b$N.jsonl"; done
    for s in $SETS; do score "$s" G generic top1 "$G_DIR/${s}_b$N.jsonl" "$OUT/scored/${s}_G_top1_b$N.jsonl"; done
    for s in $SETS; do score "$s" D3 generic top1 "$D3_PRED/${s}_b$N.jsonl" "$OUT/scored/${s}_D3_top1_b$N.jsonl"; done
    # 3) D2, every seed; file names as in scripts/judge_d2.sh (SET__ARM-READOUT__sSEED__bN)
    for r in $D2_RUNS; do
        IFS=: read -r arm env seed dir <<< "$r"
        b=$dir/budget_$N
        [ -s "$b/candidates_dec.jsonl" ] || { echo "note: $b has no finished candidates, skipped"; continue; }
        sets=$env; [ "$env" = sciworld ] && sets="sciworld sciworld_seen"
        for s in $sets; do
            score "$s" "$arm-nn" jepa top1 "$b/candidates_nn.jsonl" "$OUT/scored/${s}__$arm-nn__s${seed}__b$N.jsonl"
            score "$s" "$arm-dec" generic top1 "$b/candidates_dec.jsonl" "$OUT/scored/${s}__$arm-dec__s${seed}__b$N.jsonl"
        done
    done
    # 4) old D's longest prompts last
    for s in $SETS; do score "$s" D jepa top1 "$PRED_ROOT/jepa_candidates/${s}_b$N.jsonl" "$OUT/scored/${s}_D_top1_b$N.jsonl"; done
    for s in $SETS; do score "$s" D jepa topk "$PRED_ROOT/jepa_candidates/${s}_b$N.jsonl" "$OUT/scored/${s}_D_topk_b$N.jsonl"; done
    echo "done $(date '+%F %T'): $OUT"
} 2>&1 | tee -a "$LOG/score.log"
