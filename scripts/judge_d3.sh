#!/usr/bin/env bash
# One GPU-queue job: start the paper's judge, score D3 seed 42 (scripts/score_d3.sh), stop the
# judge. Only ever stops the server it started. Run from a worktree of shryes/d3-llm-jepa other
# than ~/nemotron-d3, so its LLM cache starts empty and the arm F repeat check really asks the judge.
# Same server command as README (vllm==0.33.0 pinned there), so scores match the paper's setup.
#   bash scripts/judge_d3.sh          # logs: outputs/judge/{vllm,score}.log, results/utility_d3/
set -euo pipefail
cd "$(dirname "$0")/.."
VLLM_PY=${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python}
export D3_PRED=${D3_PRED:-$HOME/nemotron-d3/outputs/d3_full/candidates_s42}
export F_PRED=${F_PRED:-$HOME/nemotron-AFML-research/outputs/sft_candidates}
export PY=${PY:-$VLLM_PY}
PORT=${PORT:-8011}                      # not vLLM's default 8000, which others on this box may use
export LLM_BASE_URL=http://localhost:$PORT/v1 LLM_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
mkdir -p outputs/judge
[ -x "$VLLM_PY" ] || { echo "no vLLM python at $VLLM_PY"; exit 1; }
for s in bytesized32 alfworld sciworld sciworld_seen; do for n in 32 64 128 256 512 1024; do
    [ -s "$D3_PRED/${s}_b$n.jsonl" ] || { echo "D3 seed 42 not finished: ${s}_b$n.jsonl missing"; exit 1; }
done; done
[ -s "$F_PRED/bytesized32_b256.jsonl" ] || { echo "arm F predictions missing in $F_PRED"; exit 1; }
if (exec 3<> "/dev/tcp/localhost/$PORT") 2> /dev/null; then echo "port $PORT is in use"; exit 1; fi

VLLM_USE_FLASHINFER_SAMPLER=0 setsid "$(dirname "$VLLM_PY")/vllm" serve "$LLM_MODEL" --port "$PORT" \
    --host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.85 --enable-prefix-caching \
    --seed 0 > outputs/judge/vllm.log 2>&1 &
SERVER=$!
trap 'kill -- -$SERVER 2> /dev/null || true; wait $SERVER 2> /dev/null || true' EXIT
for i in $(seq 180); do                 # up to 30 min
    curl -sf "http://localhost:$PORT/health" > /dev/null && break
    kill -0 $SERVER 2> /dev/null || { echo "judge server died:"; tail -n 20 outputs/judge/vllm.log; exit 1; }
    [ "$i" = 180 ] && { echo "judge server not ready after 30 min"; exit 1; }
    sleep 10
done
bash scripts/score_d3.sh 2>&1 | tee outputs/judge/score.log
