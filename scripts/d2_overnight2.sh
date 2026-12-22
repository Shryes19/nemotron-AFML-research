#!/usr/bin/env bash
# Overnight 2 (22-23 Dec): decoder training length. Decoder size stays SmolLM2-135M; only
# its training steps change (300 = overnight 1 dec_none runs). n = 256 / 1024, 3 seeds. ~4-5 h.
# Start:   nohup bash scripts/d2_overnight2.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/dec_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
      --grad-checkpointing --budgets 256 1024 --max-heldout 300 --no-checkpoint --dec-noise none)
for seed in 0 1 2; do
    for steps in 1000 2000; do
        out="outputs/d2/dec_none_steps${steps}_s${seed}"
        PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" --dec-steps "$steps" \
            --seed "$seed" --out "$out" > "$out.log" 2>&1
    done
done
