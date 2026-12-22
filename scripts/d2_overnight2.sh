#!/usr/bin/env bash
# Overnight 2 (22-23 Dec), about 5-6 h:
#   E. encoder capacity pilots at n = 1024, 3 seeds (baseline = step6_sadl: dim 64, 8 slots, 16 epochs):
#      dim 128 / 16 slots / twice the training (32 epochs)
#   F. decoder training length 1000 / 2000 steps (300 = overnight 1 dec_none runs); decoder size
#      stays SmolLM2-135M. n = 256 / 1024, 3 seeds.
# Start:   nohup bash scripts/d2_overnight2.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_pilots.py outputs/d2/cap_* outputs/d2/step6_sadl_*
#          .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/dec_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
      --grad-checkpointing --budgets 256 1024 --max-heldout 300 --no-checkpoint --dec-noise none)
PILOT=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
       --grad-checkpointing --budgets 1024 --pilot --eval-every 100)
pilot() {  # name seed args...
    local name=$1 seed=$2; shift 2
    local out="outputs/d2/${name}_s${seed}"
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${PILOT[@]}" "$@" \
        --seed "$seed" --out "$out" > "$out.log" 2>&1
}
for seed in 0 1 2; do
    pilot cap_dim128   "$seed" --dim 128
    pilot cap_slots16  "$seed" --slots 16
    pilot cap_epochs32 "$seed" --epochs 32
done
for seed in 0 1 2; do
    for steps in 1000 2000; do
        out="outputs/d2/dec_none_steps${steps}_s${seed}"
        PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" --dec-steps "$steps" \
            --seed "$seed" --out "$out" > "$out.log" 2>&1
    done
done
