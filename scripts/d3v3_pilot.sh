#!/usr/bin/env bash
# D3 v3 pilot. v1/v2 per budget (exact, held-out training games, step 320):
#   n=256:  F .675 | cos l0.5 .690 | InfoNCE .650-.670
#   n=1024: F .850 | cos l0.5 .810 | InfoNCE .760-.810
# JEPA helps a little at small n but hurts at n=1024: the JEPA pull on the LAST layer competes
# with that layer's job (predicting words). v3 moves the JEPA vectors to a middle layer (-14 of
# Qwen2.5-1.5B's 28) and tries a smaller weight. Plain cosine (v2's InfoNCE did worse).
# Same rows/steps/budgets/held-out training games; reuses arm F's v1 pilot run. ~2.5 h.
# Removes outputs/d3/chosen.json so d3_full.sh re-picks over v1+v2+v3 (scripts/d3_pick.py).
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
run mid_l0.5_k1 --jepa-lambda 0.5 --jepa-k 1 --jepa-layer -14
run mid_l0.1_k1 --jepa-lambda 0.1 --jepa-k 1 --jepa-layer -14
run l0.1_k1     --jepa-lambda 0.1 --jepa-k 1
