#!/usr/bin/env bash
# Full D3 (LLM-JEPA) runs, after scripts/d3_pilot.sh. Picks lambda/k from the pilot with
# scripts/d3_pick.py (fixed rule, training games only), then trains on exactly F's rows, budgets
# and step rule (configs: 5 epochs, min 20 steps) and writes held-out fidelity + candidate
# predictions for decision scoring. All 3 games.
# Order: D3 seed 42 (pairs with the existing arm F run, seed 42) for every game first, then
# seeds 0 and 1 for D3 AND F, so both arms end with the same 3 seeds {42, 0, 1}.
# Resumable: finished budgets are skipped (done.json). Meant to run from the GPU queue.
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs/d3
PY=.venv-sft/bin/python
[ -f outputs/d3/chosen.json ] || $PY scripts/d3_pick.py outputs/d3 > outputs/d3/pick.log 2>&1 || {
    echo "pick failed, see outputs/d3/pick.log"; exit 1; }
LAM=$($PY -c "import json;print(json.load(open('outputs/d3/chosen.json'))['chosen']['jepa_lambda'])")
K=$($PY -c "import json;print(json.load(open('outputs/d3/chosen.json'))['chosen']['jepa_k'])")
LOSS=$($PY -c "import json;print(json.load(open('outputs/d3/chosen.json'))['chosen'].get('jepa_loss','cos'))")
LAYER=$($PY -c "import json;print(json.load(open('outputs/d3/chosen.json'))['chosen'].get('jepa_layer',-1))")
VIEWS=$($PY -c "import json;print(json.load(open('outputs/d3/chosen.json'))['chosen'].get('jepa_views','bare'))")
echo "D3 full runs with views=$VIEWS layer=$LAYER loss=$LOSS lambda=$LAM k=$K"
run() {  # arm env seed
    local arm=$1 env=$2 seed=$3 extra=()
    local out="outputs/${arm,,}_full/${env}_s${seed}"
    [ "$arm" = D3 ] && extra=(--jepa-lambda "$LAM" --jepa-k "$K" --jepa-loss "$LOSS" --jepa-layer "$LAYER" --jepa-views "$VIEWS")
    mkdir -p "$out"
    PYTHONUNBUFFERED=1 $PY scripts/train_sft.py --env "$env" --seed "$seed" --out "$out" \
        --pred-dir "outputs/${arm,,}_full/candidates_s${seed}" "${extra[@]}" > "$out.log" 2>&1
}
for env in bytesized32 alfworld sciworld; do run D3 "$env" 42; done
# SEED42_ONLY=1 stops here: one D3 seed, paired with the existing F run.
[ "${SEED42_ONLY:-0}" = 1 ] && exit 0
for seed in 0 1; do
    for env in bytesized32 alfworld sciworld; do run D3 "$env" "$seed"; run F "$env" "$seed"; done
done
