#!/usr/bin/env bash
# DATA-CEILING diagnostic (NOT part of the fair comparison): D2 trained on all ~2,459 spare
# ByteSized32 rows (everything not held out and not a tuning row), 3 seeds, held-out test.
# Question: does D2 pass old D's 48.8% exact when it has more data? About 3 h.
# EPOCHS can be overridden, e.g. EPOCHS=64 nohup bash scripts/d2_ceiling.sh ...
# Start:   nohup bash scripts/d2_ceiling.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/ceiling_* outputs/d2/run3_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
EP=${EPOCHS:-32}
for seed in 0 1 2; do
    out="outputs/d2/ceiling_ep${EP}_s${seed}"
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py --env bytesized32 \
        --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json \
        --grad-checkpointing --all-spare --budgets 0 --epochs "$EP" --max-heldout 300 \
        --no-checkpoint --seed "$seed" --out "$out" > "$out.log" 2>&1
done
