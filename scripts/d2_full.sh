#!/usr/bin/env bash
# Full D2 runs (24-28 Dec): 3 games x 6 budgets x 3 seeds, held-out fidelity + candidate
# predictions for decision-utility scoring. Settings: all current defaults (64 epochs, LayerNorm,
# pooled guard, SADL, decoder 300 steps for n <= 256 and 2000 above).
# Order: seed 0 for every game first, then seeds 1 and 2. Finished game/seed runs are skipped,
# so the script can simply be started again after a stop. Roughly 1.5-2 h per game per seed.
# Start:   nohup bash scripts/d2_full.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/full_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
while pgrep -f "python scripts/train_d2.py" > /dev/null; do sleep 60; done
run() {  # env heldout-args...
    local env=$1 seed=$2; shift 2
    local out="outputs/d2/full_${env}_s${seed}"
    [ -f "$out/budget_1024/candidates_dec.jsonl" ] && return
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py --env "$env" \
        --buffer "data/buffers/${env}_games.jsonl" --rows "sft/rows/${env}.json" \
        --queries "data/eval/${env}_branched_states.jsonl" \
        --budgets 32 64 128 256 512 1024 --grad-checkpointing --no-checkpoint \
        --seed "$seed" --out "$out" "$@" > "$out.log" 2>&1
}
for seed in 0 1 2; do
    run bytesized32 "$seed" --max-heldout 300
    run alfworld    "$seed" --heldout data/eval/alfworld_heldout_buffer.jsonl
    run sciworld    "$seed" --heldout data/eval/sciworld_heldout_buffer.jsonl
done
