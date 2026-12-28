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
MM0='{"image":0,"audio":0}'   # text-only: vLLM skips the image/audio encoders' memory
case $JNAME in
    llama) ATTEMPTS=("${MODEL:-hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4}|8192|0.85|${EXTRA:-}") ;;
    # Gemma on 12 GB (27-28 Dec): at default batch sizes even the 4-bit copy left no room for the KV
    # cache. The likely cause is vLLM's start-up memory test, which runs a full 8192-token batch through
    # Gemma's 262k-word output layer (~8 GB of logits). Small batches (16 sequences, 2048 tokens per
    # step; long prompts are still read in chunks) and no CUDA graphs bring that peak down. The prompt
    # limit stays 8192 so no prompt is cut. MODEL= / EXTRA= / GPU_UTIL= force one setting.
    gemma) SMALL="--max-num-seqs 16 --max-num-batched-tokens 2048 --enforce-eager"
           if [ -n "${MODEL:-}" ]; then ATTEMPTS=("$MODEL|8192|${GPU_UTIL:-0.86}|${EXTRA:-}")
           else ATTEMPTS=("google/gemma-4-E4B-it|8192|${GPU_UTIL:-0.86}|--quantization fp8 --limit-mm-per-prompt $MM0 $SMALL"
                          "88plug/Gemma4-E4B-it-W4A16|8192|${GPU_UTIL:-0.86}|--limit-mm-per-prompt $MM0 $SMALL"
                          "google/gemma-4-E4B-it|8192|${GPU_UTIL:-0.86}|--quantization fp8 --limit-mm-per-prompt $MM0 --max-num-seqs 8 --max-num-batched-tokens 1024 --enforce-eager"); fi ;;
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
export LLM_BASE_URL=http://localhost:$PORT/v1
# the answer cache is keyed by model name, so Qwen's cached answers are never reused here

if (exec 3<> "/dev/tcp/localhost/$PORT") 2> /dev/null; then echo "port $PORT is in use"; exit 1; fi
SERVER=
stop_server() { [ -n "$SERVER" ] && { kill -- -"$SERVER" 2> /dev/null || true; wait "$SERVER" 2> /dev/null || true; }; SERVER=; }
trap 'rc=$?; stop_server; exit $rc' EXIT      # keep the job's real exit code for the queue log
start_server() {  # model maxlen gpu-util extra -> 0 when healthy
    # shellcheck disable=SC2086
    VLLM_USE_FLASHINFER_SAMPLER=0 setsid "$(dirname "$VLLM_PY")/vllm" serve "$1" --port "$PORT" \
        --host 127.0.0.1 --max-model-len "$2" --gpu-memory-utilization "$3" --enable-prefix-caching \
        --seed 0 $4 > "$LOG/vllm.log" 2>&1 &
    SERVER=$!
    for i in $(seq 180); do             # up to 30 min (first run downloads the weights)
        curl -sf "http://localhost:$PORT/health" > /dev/null && return 0
        if ! kill -0 "$SERVER" 2> /dev/null; then
            echo "judge server died ($1):"; tail -n 15 "$LOG/vllm.log"
            grep -qiE "gated|401|403|access to model" "$LOG/vllm.log" && \
                echo "=> the model is gated for this account: accept its licence on huggingface.co and log in with 'hf auth login'"
            cp "$LOG/vllm.log" "$LOG/vllm_failed_$(echo "$1" | tr / _).log"
            SERVER=; return 1
        fi
        sleep 10
    done
    echo "judge server not ready after 30 min ($1)"; stop_server; return 1
}
# one judge model per results folder: a resumed run must not mix two models' answers
USED=$(cat "$OUT/model.txt" 2> /dev/null || true)
MODEL=
for at in "${ATTEMPTS[@]}"; do
    IFS='|' read -r m len util extra <<< "$at"
    [ -n "$USED" ] && [ "$m" != "$USED" ] && continue
    echo "starting judge $m (max-model-len $len, gpu-memory-utilization $util, $extra)"
    if start_server "$m" "$len" "$util" "$extra"; then MODEL=$m; break; fi
done
[ -n "$MODEL" ] || { echo "no judge model could be started${USED:+ (this folder was made with $USED)}"; exit 1; }
echo "$MODEL" > "$OUT/model.txt"
export LLM_MODEL=$MODEL
$PY -m wm.llm_client --ping

has_set() {  # pred set: does the file hold every state of this set?
    $PY - "$1" "data/eval/$2_branched_states.jsonl" <<'PY'
import json, sys
ids = [{json.loads(x)["id"] for x in open(f, encoding="utf-8") if x.strip()} for f in sys.argv[1:]]
sys.exit(0 if ids[1] <= ids[0] else 1)
PY
}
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
    set -euo pipefail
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
        sets=$env
        if [ "$env" = sciworld ]; then  # older runs (D2 v1) have no sciworld_seen predictions
            if has_set "$b/candidates_nn.jsonl" sciworld_seen; then sets="sciworld sciworld_seen"
            else echo "note: $b has no sciworld_seen predictions, that set skipped"; fi
        fi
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
# pipefail + set -e: a failed scoring step exits non-zero here, and the EXIT trap passes the code on
