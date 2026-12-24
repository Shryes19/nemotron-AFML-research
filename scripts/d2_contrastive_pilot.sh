#!/usr/bin/env bash
# D2 contrastive pilot (25 Dec): InfoNCE weight 0 / 0.1 / 0.5 / 1.0 and triplet (hardest
# in-batch negative) weight 0.5 / 1.0, ByteSized32,
# n = 256 and 1024, seed 0, current defaults (64 epochs). Tuning rows only (pilot mode).
# Waits for any running D2/SFT job first. About 4 h.
# Start:   nohup bash scripts/d2_contrastive_pilot.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_pilots.py outputs/d2/nce_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
while pgrep -f "python scripts/train_(d2|sft).py" > /dev/null; do sleep 60; done
run() {  # name weight kind
    local out="outputs/d2/$1_s0"
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py --pilot --eval-every 256 \
        --env bytesized32 --buffer data/buffers/bytesized32_games.jsonl \
        --rows sft/rows/bytesized32.json --budgets 256 1024 --grad-checkpointing \
        --contrastive-weight "$2" --contrastive-kind "$3" --seed 0 --out "$out" > "$out.log" 2>&1
}
for w in 0 0.1 0.5 1.0; do run "nce_w${w}" "$w" infonce; done
for w in 0.5 1.0; do run "nce_triplet_w${w}" "$w" triplet; done
