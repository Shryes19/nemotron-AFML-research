#!/usr/bin/env bash
# Step 6: SIGReg-only vs SIGReg + SADL, 3 seeds, ByteSized32, budgets 32 / 256 / 1024.
# Pilot mode (tuning rows only, no decoder). About 1 h 45 min. Start with:
#   nohup bash scripts/d2_step6.sh > /dev/null 2>&1 &
# Summarise with: .venv-sft/bin/python scripts/summarize_d2_pilots.py outputs/d2/step6_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
COMMON=(--pilot --eval-every 100 --env bytesized32 --buffer data/buffers/bytesized32_games.jsonl
        --rows sft/rows/bytesized32.json --budgets 32 256 1024 --grad-checkpointing)
for seed in 0 1 2; do
    for arm in sadl sigreg; do
        extra=(); [ "$arm" = sigreg ] && extra=(--no-sadl)
        out="outputs/d2/step6_${arm}_s${seed}"
        PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${COMMON[@]}" "${extra[@]}" \
            --seed "$seed" --out "$out" > "$out.log" 2>&1
    done
done
