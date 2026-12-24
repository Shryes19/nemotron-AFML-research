#!/usr/bin/env bash
# D3 (LLM-JEPA) pilot: arm F vs F + JEPA loss, identical everything else.
# Scored on 2 held-out TRAINING games (train_sft.py --pilot), never on test sets.
# Grid from the LLM-JEPA paper's search: lambda {0.5, 1, 2} x k {0, 1}; plus F (lambda 0).
# ENV defaults to bytesized32. Waits for any running D2/SFT job first. Roughly 4-6 h.
# Start:   nohup bash scripts/d3_pilot.sh > /dev/null 2>&1 &
# Read:    grep -h "score\]" outputs/d3/pilot_*.log
set -u
cd "$(dirname "$0")/.."
ENV=${ENV:-bytesized32}
mkdir -p outputs/d3
while pgrep -f "python scripts/train_(d2|sft).py" > /dev/null; do sleep 60; done
run() {  # name extra-args...
    local name=$1; shift
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_sft.py --env "$ENV" --pilot \
        --budgets 256 1024 --pilot-steps 320 --out "outputs/d3/pilot_${ENV}_${name}" "$@" \
        > "outputs/d3/pilot_${ENV}_${name}.log" 2>&1
}
# F runs 960 steps: its scores at 320 match D3 step for step, and at 640-960 roughly
# match D3's compute (a D3 step costs about 2-3 F steps), so a D3 gain can't be just extra compute.
run F --pilot-steps 960
for k in 1 0; do
    for lam in 1 0.5 2; do
        run "l${lam}_k${k}" --jepa-lambda "$lam" --jepa-k "$k"
    done
done
