#!/usr/bin/env bash
# One GPU-queue job: start the paper's judge, score D2's branched-state predictions, stop the judge.
# Same server, true values and arm F repeat check as scripts/judge_d3.sh (vllm==0.33.0 in README), so
# D2 is on the same scale as G, F, D and D3. Only ever stops the server it started.
# Run from a worktree of its own: the repeat check needs an LLM cache without old judge answers.
#   bash scripts/judge_d2.sh NAME ARM:ENV:SEED:RUNDIR [...]
# e.g. bash scripts/judge_d2.sh check new:bytesized32:0:$HOME/x/outputs/d2/combo_t1_nce1_s0
# Read-outs: nn (nearest neighbour, top-1, as for old D) and dec (light decoder text).
# Every budget_<n> folder that has candidate files is scored; for sciworld the sciworld_seen states
# are scored too when the run has predictions for them. Resumable: scored files are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?name of the output folder}; shift
[ $# -gt 0 ] || { echo "no runs given"; exit 1; }
VLLM_PY=${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python}
F_PRED=${F_PRED:-$HOME/nemotron-AFML-research/outputs/sft_candidates}
PY=${PY:-$VLLM_PY}; PORT=${PORT:-8011}; WORKERS=${WORKERS:-32}; JUDGE=${JUDGE:-llm}
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
OUT=results/utility_d2/$NAME; LOG=outputs/judge_d2/$NAME
mkdir -p "$OUT/scored" "$LOG"
for r in "$@"; do
    IFS=: read -r arm env seed dir <<< "$r"
    ls "$dir"/budget_*/candidates_nn.jsonl > /dev/null 2>&1 || { echo "no candidates in $dir"; exit 1; }
done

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

score() {  # set arm-label format pred out
    [ -s "$5" ] && return 0
    $PY -m wm.utility.score score --states "data/eval/$1_branched_states.jsonl" \
        --true-values "results/utility/$1_true_values.jsonl" --pred "$4" --format "$3" \
        --mode top1 --arm "$2" --judge "$JUDGE" --workers "$WORKERS" --out "$5.tmp"
    mv "$5.tmp" "$5"
}
has_set() {  # pred set: does the file hold every state of this set?
    $PY - "$1" "data/eval/$2_branched_states.jsonl" <<'PY'
import json, sys
ids = [{json.loads(x)["id"] for x in open(f, encoding="utf-8") if x.strip()} for f in sys.argv[1:]]
sys.exit(0 if ids[1] <= ids[0] else 1)
PY
}
{
    if [ "$JUDGE" = llm ]; then
        f=bytesized32_F_top1_b256.jsonl
        score bytesized32 F generic "$F_PRED/bytesized32_b256.jsonl" "$OUT/judge_repeat_$f"
        $PY scripts/compare_d2.py --check-repeat "results/utility/scored/$f" "$OUT/judge_repeat_$f"
    fi
    for r in "$@"; do
        IFS=: read -r arm env seed dir <<< "$r"
        for b in "$dir"/budget_*; do
            n=${b##*_}
            [ -s "$b/candidates_dec.jsonl" ] || { echo "note: $b has no finished candidates, skipped"; continue; }
            sets=$env
            if [ "$env" = sciworld ]; then
                if has_set "$b/candidates_nn.jsonl" sciworld_seen; then sets="sciworld sciworld_seen"
                else echo "note: $b has no sciworld_seen predictions"; fi
            fi
            for s in $sets; do
                score "$s" "$arm-nn" jepa "$b/candidates_nn.jsonl" "$OUT/scored/${s}__$arm-nn__s${seed}__b$n.jsonl"
                score "$s" "$arm-dec" generic "$b/candidates_dec.jsonl" "$OUT/scored/${s}__$arm-dec__s${seed}__b$n.jsonl"
                for x in obs obs_act obs_act_nolatent; do     # observation-reading decoders, if any
                    [ -s "$b/candidates_$x.jsonl" ] || continue
                    score "$s" "$arm-$x" generic "$b/candidates_$x.jsonl" "$OUT/scored/${s}__$arm-${x}__s${seed}__b$n.jsonl"
                done
            done
        done
    done
    $PY scripts/compare_d2.py --scored "$OUT/scored" --out "$OUT/compare.json"
} 2>&1 | tee "$LOG/score.log"
