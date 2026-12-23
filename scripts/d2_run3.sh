#!/usr/bin/env bash
# Run 3 (23 Dec): longer JEPA training with the 2000-step decoder, held-out test vs old D.
# Old D on the same 295 held-out rows: exact 26.8% (n = 256), 48.8% (n = 1024).
# 32 vs 64 epochs, n = 256 / 1024, 3 seeds. About 4-5 h.
# Start:   nohup bash scripts/d2_run3.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/run3_* outputs/d2/dec_none_steps2000_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
      --grad-checkpointing --budgets 256 1024 --max-heldout 300 --no-checkpoint --dec-steps 2000)
for seed in 0 1 2; do
    for ep in 32 64; do
        out="outputs/d2/run3_ep${ep}_s${seed}"
        PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" --epochs "$ep" \
            --seed "$seed" --out "$out" > "$out.log" 2>&1
    done
done
