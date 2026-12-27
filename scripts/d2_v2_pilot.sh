#!/usr/bin/env bash
# D2 v2 pilot (24 Dec): two changes aimed at the gap to old D / F, ByteSized32, seed 0, n = 256 / 1024.
#   v2_teacher : + NV-Embed teacher loss (old D's frozen 7B space distilled into the trainable
#                encoder through a linear head; cached vectors, budget rows only)
#   v2_full    : + teacher, decoder trained on predicted+true slots (mix), retrieval-augmented
#                decoder (reads the nearest budget next-state text and edits it)
# Compare with full_bytesized32_s0/s1 (same settings otherwise). Pick read-outs on tune_fidelity
# (tuning rows), not on held-out. Writes decision-utility candidates too (--queries).
# Waits until no other D2 job (d2_full.sh / train_d2.py) is running: the 12 GB card fits one.
# About 2.5-3 h.
# Start:   nohup bash scripts/d2_v2_pilot.sh > /dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
while pgrep -f "d2_full.sh|d2_ceiling.sh|python scripts/train_d2.py" > /dev/null; do sleep 60; done
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
      --queries data/eval/bytesized32_branched_states.jsonl --max-heldout 300
      --budgets 256 1024 --grad-checkpointing --no-checkpoint --seed 0)
run() {  # name extra-args...
    local name=$1; shift
    local out="outputs/d2/$name"
    [ -f "$out/budget_1024/candidates_dec.jsonl" ] && return
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" --out "$out" "$@" \
        > "$out.log" 2>&1
}
run v2_teacher_s0 --teacher-weight 1.0
run v2_full_s0    --teacher-weight 1.0 --dec-input mix --dec-retrieve
