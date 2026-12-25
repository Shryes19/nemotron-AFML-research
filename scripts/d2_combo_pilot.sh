#!/usr/bin/env bash
# D2 combo pilot (25 Dec): the two changes that worked, together. ByteSized32, seed 0, n = 256 / 1024.
#   combo_t1_nce1 : NV-Embed teacher 1.0 + InfoNCE 1.0   (v2 pilot: teacher +5..7 held-out at 1024;
#   combo_t1_nce2 : NV-Embed teacher 1.0 + InfoNCE 2.0    contrastive pilot: InfoNCE 1.0 best, +11 tune)
# No retrieval decoder, decoder trained on true slots (defaults). Held-out + tuning-row read-outs and
# decision-utility candidates, as in the v2 pilot. Compare with v2_teacher_s0 and full_bytesized32_*.
# Waits until no other D2 job is running. About 2.5-3 h.
# Start:   nohup bash scripts/d2_combo_pilot.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_v2.py outputs/d2/combo_* outputs/d2/v2_teacher_s0
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
while pgrep -f "d2_full.sh|d2_ceiling.sh|python scripts/train_d2.py" > /dev/null; do sleep 60; done
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl --rows sft/rows/bytesized32.json
      --queries data/eval/bytesized32_branched_states.jsonl --max-heldout 300
      --budgets 256 1024 --grad-checkpointing --no-checkpoint --seed 0
      --teacher-weight 1.0 --contrastive-kind infonce)
run() {  # name extra-args...
    local name=$1; shift
    local out="outputs/d2/$name"
    [ -f "$out/budget_1024/candidates_dec.jsonl" ] && return
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" --out "$out" "$@" \
        > "$out.log" 2>&1
}
run combo_t1_nce1_s0 --contrastive-weight 1.0
run combo_t1_nce2_s0 --contrastive-weight 2.0
