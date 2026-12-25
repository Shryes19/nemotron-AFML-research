#!/usr/bin/env bash
# D3 v2 pilot: contrastive (InfoNCE) JEPA loss. The v1 pilot (plain 1 - cosine, the paper's loss)
# drove every next-observation vector onto one shared direction (pairwise cosine 0.9997+ vs
# F's 0.95), so the loss was met for free and D3 trailed F (0.750 vs 0.762). InfoNCE makes each
# prediction pick its own next observation among others, which a shared direction cannot do.
# Same rows, steps, budgets and held-out TRAINING games as the v1 pilot; arm F's v1 pilot run is
# reused as the baseline (identical settings). Removes outputs/d3/chosen.json so that
# d3_full.sh re-picks over v1 + v2 runs with scripts/d3_pick.py. About 3-4 h.
set -u
cd "$(dirname "$0")/.."
ENV=${ENV:-bytesized32}
mkdir -p outputs/d3
rm -f outputs/d3/chosen.json
while pgrep -f "python scripts/train_(d2|sft).py" > /dev/null; do sleep 60; done
run() {  # name extra-args...
    local name=$1; shift
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_sft.py --env "$ENV" --pilot \
        --budgets 256 1024 --pilot-steps 320 --out "outputs/d3/pilot_${ENV}_${name}" "$@" \
        > "outputs/d3/pilot_${ENV}_${name}.log" 2>&1
}
for lam in 0.1 0.5 1; do   # InfoNCE is ~log(batch) in size, so smaller weights than cosine
    run "nce_l${lam}_k1" --jepa-loss infonce --jepa-tau 0.1 --jepa-lambda "$lam" --jepa-k 1
done
