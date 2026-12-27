#!/usr/bin/env bash
# Low-copy pilot, judge part (docs/LOWCOPY_PILOT.md). One GPU-queue job, after lowcopy_pilot.sh:
# starts the paper's vLLM server (Qwen2.5-7B-Instruct-AWQ, same settings as judge_d2.sh), runs G's
# generation (the same frozen model), the judge's true values, scores every arm, summarizes, and
# stops the server it started. Resumable: finished files are kept.
#
#   echo "bash $HOME/nemotron-lowcopy/scripts/lowcopy_judge.sh" >> ~/nemotron-shryes/outputs/gpu_queue.txt
set -euo pipefail
cd "$(dirname "$0")/.."
VLLM_PY=${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python}
PY=${PY:-$VLLM_PY}; PORT=${PORT:-8012}; WORKERS=${WORKERS:-32}; JUDGE=${JUDGE:-llm}
ENVS=${ENVS:-"taubench appworld webshop"}; B=${B:-256}
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
SEED=${SEED:-0}; FSEED=$((42 + SEED))
TV=results/utility_lowcopy                       # true values: one judge pass per env, shared
if [ "$B" = 256 ] && [ "$SEED" = 0 ]; then OUT=results/utility_lowcopy      # the pilot
else OUT=results/utility_lowcopy_full/b${B}_s$SEED; fi
FPRED=outputs/sft_candidates; [ "$SEED" = 0 ] || FPRED=outputs/sft_candidates_s$FSEED
LOG=outputs/lowcopy
mkdir -p "$OUT/scored" "$TV" "$LOG" g_candidates

if [ "$JUDGE" = llm ]; then
    if (exec 3<> "/dev/tcp/localhost/$PORT") 2> /dev/null; then echo "port $PORT is in use"; exit 1; fi
    VLLM_USE_FLASHINFER_SAMPLER=0 setsid "$(dirname "$VLLM_PY")/vllm" serve "$LLM_MODEL" --port "$PORT" \
        --host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
        --seed 0 > "$LOG/vllm.log" 2>&1 &
    SERVER=$!
    trap 'kill -- -$SERVER 2> /dev/null || true; wait $SERVER 2> /dev/null || true' EXIT
    for i in $(seq 180); do             # up to 30 min
        curl -sf "http://localhost:$PORT/health" > /dev/null && break
        kill -0 $SERVER 2> /dev/null || { echo "judge server died:"; tail -n 20 "$LOG/vllm.log"; exit 1; }
        [ "$i" = 180 ] && { echo "judge server not ready after 30 min"; exit 1; }
        sleep 10
    done
fi

score() {  # env arm format pred
    local out="$OUT/scored/${1}_${2}_b$B.jsonl"
    [ -s "$out" ] && return 0
    [ -s "$4" ] || { echo "note: $4 missing, $2 not scored"; return 0; }
    echo "== score $1 $2"
    $PY -m wm.utility.score score --states "data/eval/$1_branched_states.jsonl" \
        --true-values "$TV/$1_true_values.jsonl" --pred "$4" --format "$3" --mode top1 --arm "$2" \
        --judge "$JUDGE" --workers "$WORKERS" --out "$out.tmp"
    mv "$out.tmp" "$out"
}
{
    for env in $ENVS; do
        states=data/eval/${env}_branched_states.jsonl
        echo "== $env: G generation"
        [ "$JUDGE" = llm ] && [ ! -s "g_candidates/${env}_b$B.jsonl" ] && $PY rag_dropin/generate_predictions.py --prompts "g_prompts/${env}_b$B.jsonl" \
            --states "$states" --set "$env" --budget "$B" --outdir g_candidates --max-tokens 512 --workers "$WORKERS"
        echo "== $env: true values"
        [ -s "$TV/${env}_true_values.jsonl" ] || $PY -m wm.utility.score true-values --states "$states" \
            --out "$TV/${env}_true_values.jsonl" --judge "$JUDGE" --workers "$WORKERS"
        d2=outputs/d2/lowcopy_${env}_s${SEED}_b$B/budget_$B
        score "$env" D jepa "outputs/jepa_candidates/${env}_b$B.jsonl"     # D and G: one seed
        score "$env" F generic "$FPRED/${env}_b$B.jsonl"
        score "$env" G generic "g_candidates/${env}_b$B.jsonl"
        score "$env" D2-nn jepa "$d2/candidates_nn.jsonl"
        score "$env" D2-dec generic "$d2/candidates_dec.jsonl"
        score "$env" D2-obs_act generic "$d2/candidates_obs_act.jsonl"
        score "$env" control-obs_act_nolatent generic "$d2/candidates_obs_act_nolatent.jsonl"
    done
    STATES=$(for e in $ENVS; do echo "data/eval/${e}_branched_states.jsonl"; done)
    TVS=$(for e in $ENVS; do echo "$TV/${e}_true_values.jsonl"; done)
    $PY -m wm.utility.score summarize --states $STATES --true-values $TVS --scored "$OUT/scored/*.jsonl" --out-dir "$OUT"
    $PY scripts/lowcopy_compare.py --scored "$OUT/scored" --out "$OUT/compare.json"
} 2>&1 | tee -a "$LOG/judge.log"
