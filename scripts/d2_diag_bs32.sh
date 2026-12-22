#!/usr/bin/env bash
# Batch-32 stability diagnostic for D2 (n = 1024, ByteSized32, LayerNorm projector).
# Runs three 600-step pilots one after another. Start with:
#   nohup bash scripts/d2_diag_bs32.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
COMMON=(--pilot --eval-every 100 --env bytesized32 --buffer data/buffers/bytesized32_games.jsonl
        --rows sft/rows/bytesized32.json --budgets 1024 --seed 0 --min-steps 600 --epochs 0
        --grad-checkpointing --proj-norm layer)
LOWLR=(--lr-encoder 2e-5 --lr-heads 2e-4)
run() {  # name, extra args...
    local name=$1; shift
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${COMMON[@]}" "$@" \
        --out "outputs/d2/$name" > "outputs/d2/$name.log" 2>&1
}
run diag_lowlr "${LOWLR[@]}"
run diag_pool --guard-pool-slots
run diag_both --guard-pool-slots "${LOWLR[@]}"
