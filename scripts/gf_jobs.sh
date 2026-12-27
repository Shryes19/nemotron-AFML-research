#!/usr/bin/env bash
# G/F extra seeds + size controls. Each sub-command is ONE GPU-queue job (or a CPU check).
# Run from a worktree of shryes/gf-seeds-size that has .venv-sft, data/ and sft/rows/ (see `check`).
#
#   bash scripts/gf_jobs.sh setup        CPU: link .venv-sft and sft/rows from $SRC (default ~/nemotron-shryes)
#   bash scripts/gf_jobs.sh bnb          CPU: bitsandbytes into ./.bnb (shared .venv-sft untouched)
#   bash scripts/gf_jobs.sh check        CPU: list what the jobs need and what is missing
#   bash scripts/gf_jobs.sh smoke        GPU ~15 min: big F (7B, 4-bit) on 8 rows: memory + s/step
#   bash scripts/gf_jobs.sh fseeds       GPU ~20 h: arm F seeds 43, 44 (3 games x 6 budgets)
#   bash scripts/gf_jobs.sh gen          GPU ~8 h: arm G seeds 43, 44 (shuffled example order), then small G
#   bash scripts/gf_jobs.sh bigf         GPU: big F = Qwen2.5-7B-Instruct + QLoRA, budgets $BIGF_BUDGETS
#   bash scripts/gf_jobs.sh judge        GPU ~2 h: paper's judge scores every new file, then compare_gf.py
#
# Arms written: F_s43 F_s44 (outputs/gf/cand/<arm>/<set>_b<n>.jsonl), G_s43 G_s44, G1.5B, F7B.
# All resumable: finished budgets (done.json) and existing prediction/score files are skipped.
# Seed 42 of F and G is the paper's run and is never re-run or overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
SFT_PY=${SFT_PY:-.venv-sft/bin/python}
VLLM_PY=${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python}
G_PROMPTS=${G_PROMPTS:-$HOME/g_prompts}                  # prepare_g_prompts.py output (paper's G)
[ -d "$G_PROMPTS" ] || G_PROMPTS=/home/saanvi/g_prompts   # where the paper's G run left them
# bitsandbytes (big F only) lives in this worktree's .bnb, so the shared .venv-sft is never changed
export PYTHONPATH=$PWD/.bnb${PYTHONPATH:+:$PYTHONPATH}
F_PRED=${F_PRED:-$HOME/nemotron-AFML-research/outputs/sft_candidates}   # paper's F, for the judge check
BIGF_BUDGETS=${BIGF_BUDGETS:-"256 1024 32 64 128 512"}   # 5.7 s/step in the smoke test, so all 6 fit
BIG_MODEL=Qwen/Qwen2.5-7B-Instruct
SETS="bytesized32 alfworld sciworld sciworld_seen"
BUDGETS="256 32 64 128 512 1024"
PORT=${PORT:-8011}; WORKERS=${WORKERS:-32}
export PATH=$PATH:/usr/lib/wsl/lib          # nvidia-smi on the WSL box
O=outputs/gf; C=$O/cand
mkdir -p "$O" "$C"
stamp() { echo "=== $(date '+%d %b %H:%M') $*"; }

SERVER=""
serve() {   # model log: start vLLM, wait until healthy
    if (exec 3<> "/dev/tcp/localhost/$PORT") 2> /dev/null; then echo "port $PORT is in use"; exit 1; fi
    VLLM_USE_FLASHINFER_SAMPLER=0 setsid "$(dirname "$VLLM_PY")/vllm" serve "$1" --port "$PORT" \
        --host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
        --seed 0 > "$2" 2>&1 &
    SERVER=$!
    for i in $(seq 180); do             # up to 30 min (first start downloads the model)
        curl -sf "http://localhost:$PORT/health" > /dev/null && break
        kill -0 $SERVER 2> /dev/null || { echo "vLLM died:"; tail -n 20 "$2"; exit 1; }
        [ "$i" = 180 ] && { echo "vLLM not ready after 30 min"; exit 1; }
        sleep 10
    done
    export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=$1
}
unserve() { [ -n "$SERVER" ] && { kill -- -$SERVER 2> /dev/null || true; wait $SERVER 2> /dev/null || true; }; SERVER=""; }
trap unserve EXIT

sft() {   # arm env seed out [extra args]
    local arm=$1 env=$2 seed=$3 out=$4; shift 4
    mkdir -p "$out"
    stamp "$arm $env seed $seed"
    PYTHONUNBUFFERED=1 $SFT_PY scripts/train_sft.py --env "$env" --seed "$seed" --arm "$arm" \
        --out "$out" --pred-dir "$C/$arm" "$@" > "$out.log" 2>&1 || { echo "failed, see $out.log"; exit 1; }
}

case ${1:-} in
setup)
    SRC=${SRC:-$HOME/nemotron-shryes}
    [ -e .venv-sft ] || ln -s "$SRC/.venv-sft" .venv-sft
    for e in bytesized32 alfworld sciworld; do
        [ -e "sft/rows/$e.json" ] || { mkdir -p sft/rows; ln -s "$SRC/sft/rows/$e.json" "sft/rows/$e.json"; }
    done
    exec bash "$0" check ;;
bnb)    # CPU: install bitsandbytes into ./.bnb only (no deps; torch comes from .venv-sft)
    $SFT_PY -m pip install --no-deps --target .bnb 'bitsandbytes>=0.45'
    $SFT_PY -c "import bitsandbytes as b; print('bitsandbytes', b.__version__)" ;;
check)
    ok=1
    miss() { echo "MISSING: $*"; ok=0; }
    [ -x "$SFT_PY" ] || miss "$SFT_PY (symlink: ln -s ~/nemotron-shryes/.venv-sft .venv-sft)"
    [ -x "$VLLM_PY" ] || miss "$VLLM_PY"
    for e in bytesized32 alfworld sciworld; do [ -s "sft/rows/$e.json" ] || miss "sft/rows/$e.json"; done
    for s in $SETS; do [ -s "data/eval/${s}_branched_states.jsonl" ] || miss "data/eval/${s}_branched_states.jsonl"; done
    n=$( (ls "$G_PROMPTS"/*_b*.jsonl 2> /dev/null || true) | wc -l)
    [ "$n" = 24 ] && echo "G prompts: $G_PROMPTS (24 files)" || {
        miss "G prompts in $G_PROMPTS (found $n of 24). Candidates on this box:"
        ls -d /home/*/g_prompts* 2> /dev/null || true; }
    [ -s "$F_PRED/bytesized32_b256.jsonl" ] || miss "$F_PRED/bytesized32_b256.jsonl"
    $SFT_PY -c "import bitsandbytes as b; print('bitsandbytes', b.__version__)" 2> /dev/null \
        || miss "bitsandbytes (big F only): bash scripts/gf_jobs.sh bnb"
    df -h "$HOME" | tail -1
    [ $ok = 1 ] && echo "check OK" ;;
smoke)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$O/smoke_mem.txt" &
    MON=$!
    PYTHONUNBUFFERED=1 $SFT_PY scripts/train_sft.py --env bytesized32 --budgets 32 --limit 8 --seed 42 \
        --model "$BIG_MODEL" --load-4bit --arm F7B --min-steps 10 --epochs 0.1 --force \
        --out "$O/smoke_f7b" --pred-dir "$O/smoke_f7b_pred" > "$O/smoke_f7b.log" 2>&1 && rc=0 || rc=$?
    kill $MON 2> /dev/null || true
    echo "exit $rc; peak GPU memory $(sort -n "$O/smoke_mem.txt" | tail -1) MiB"
    grep -E "steps|train_seconds|exact|Error|error" "$O/smoke_f7b.log" | tail -n 15
    $SFT_PY -c "import json;d=json.load(open('$O/smoke_f7b/budget_32/done.json'));print('s/step', round(d['train_seconds']/d['steps'],1))" ;;
fseeds)
    for seed in 43 44; do for env in bytesized32 alfworld sciworld; do
        sft "F_s$seed" "$env" "$seed" "$O/f_s$seed/$env"
    done; done ;;
gen)
    for seed in 43 44; do
        $SFT_PY rag_dropin/shuffle_g_prompts.py --prompts "$G_PROMPTS" --seed $seed --out "$O/g_prompts_s$seed"
    done
    serve Qwen/Qwen2.5-7B-Instruct-AWQ "$O/vllm_g7b.log"          # same server as the paper's G
    for seed in 43 44; do for n in $BUDGETS; do for s in $SETS; do
        $VLLM_PY rag_dropin/generate_predictions.py --prompts "$O/g_prompts_s$seed/${s}_b$n.jsonl" \
            --states "data/eval/${s}_branched_states.jsonl" --set "$s" --budget "$n" \
            --arm "G_s$seed" --outdir "$C/G_s$seed" --workers "$WORKERS"
    done; done; done
    unserve
    serve Qwen/Qwen2.5-1.5B-Instruct "$O/vllm_g15b.log"           # small G: F's model, G's prompts
    for n in $BUDGETS; do for s in $SETS; do
        $VLLM_PY rag_dropin/generate_predictions.py --prompts "$G_PROMPTS/${s}_b$n.jsonl" \
            --states "data/eval/${s}_branched_states.jsonl" --set "$s" --budget "$n" \
            --arm G1.5B --outdir "$C/G1.5B" --workers "$WORKERS"
    done; done ;;
bigf)
    # shellcheck disable=SC2086
    for env in bytesized32 alfworld sciworld; do
        sft F7B "$env" 42 "$O/f7b/$env" --model "$BIG_MODEL" --load-4bit --budgets $BIGF_BUDGETS \
            ${BIGF_MICRO:+--micro-batch $BIGF_MICRO}
    done ;;
judge)
    serve Qwen/Qwen2.5-7B-Instruct-AWQ "$O/vllm_judge.log"
    OUT=results/utility_gf; mkdir -p "$OUT/scored"
    score() {  # set arm pred out
        [ -s "$4" ] && return 0
        $VLLM_PY -m wm.utility.score score --states "data/eval/$1_branched_states.jsonl" \
            --true-values "results/utility/$1_true_values.jsonl" --pred "$3" --format generic \
            --mode top1 --arm "$2" --judge llm --workers "$WORKERS" --out "$4.tmp"
        mv "$4.tmp" "$4"
    }
    f=bytesized32_F_top1_b256.jsonl          # the judge must reproduce the paper's F scores first
    score bytesized32 F "$F_PRED/bytesized32_b256.jsonl" "$OUT/judge_repeat_$f"
    $VLLM_PY scripts/compare_gf.py --check-repeat "results/utility/scored/$f" "$OUT/judge_repeat_$f"
    for arm in F_s43 F_s44 G_s43 G_s44 G1.5B F7B; do for s in $SETS; do for n in 32 64 128 256 512 1024; do
        p="$C/$arm/${s}_b$n.jsonl"
        [ -s "$p" ] && score "$s" "$arm" "$p" "$OUT/scored/${s}_${arm}_top1_b$n.jsonl"
    done; done; done
    unserve
    $VLLM_PY scripts/compare_gf.py --new "$OUT/scored" --out "$OUT/gf.json" --big-f-budgets $BIGF_BUDGETS \
        | tee "$OUT/gf.txt" ;;
*)
    sed -n 2,12p "$0"; exit 1 ;;
esac
