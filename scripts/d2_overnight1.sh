#!/usr/bin/env bash
# Overnight 1 (22 Dec): D2 ablations on ByteSized32, 3 seeds each. About 4-5 hours.
#   A. predictor depth 2 / 6 at n = 256 (depth 4 = step 6 SADL runs)        pilot
#   B. guard strength (SIGReg weight) 0.015 / 0.06 at n = 256 (0.03 = step 6) pilot
#   C. frozen encoder (lr-encoder 0) at n = 256 and 1024                    pilot
#   D. decoder noise matched vs none at n = 256 and 1024 (full runs, decoder trained)
# Start:   nohup bash scripts/d2_overnight1.sh > /dev/null 2>&1 &
# Summary: .venv-sft/bin/python scripts/summarize_d2_pilots.py outputs/d2/ab_* outputs/d2/step6_sadl_*
#          .venv-sft/bin/python scripts/summarize_d2_full.py outputs/d2/dec_*
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d2
BASE=(--env bytesized32 --buffer data/buffers/bytesized32_games.jsonl
      --rows sft/rows/bytesized32.json --grad-checkpointing)
PILOT=(--pilot --eval-every 100)
run() {  # name seed args...
    local name=$1 seed=$2; shift 2
    local out="outputs/d2/${name}_s${seed}"
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_d2.py "${BASE[@]}" "$@" \
        --seed "$seed" --out "$out" > "$out.log" 2>&1
}
for seed in 0 1 2; do
    run ab_depth2  "$seed" "${PILOT[@]}" --budgets 256 --pred-depth 2
    run ab_depth6  "$seed" "${PILOT[@]}" --budgets 256 --pred-depth 6
    run ab_sig015  "$seed" "${PILOT[@]}" --budgets 256 --sigreg-weight 0.015
    run ab_sig060  "$seed" "${PILOT[@]}" --budgets 256 --sigreg-weight 0.06
    run ab_frozen  "$seed" "${PILOT[@]}" --budgets 256 1024 --lr-encoder 0
done
for seed in 0 1 2; do
    run dec_matched "$seed" --budgets 256 1024 --max-heldout 300 --no-checkpoint --dec-noise matched
    run dec_none    "$seed" --budgets 256 1024 --max-heldout 300 --no-checkpoint --dec-noise none
done
