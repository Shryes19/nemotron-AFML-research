#!/usr/bin/env bash
# D3 v4 pilot: the two JEPA views built the way the LLM-JEPA authors build them (finetune.py in
# github.com/rbalestr-lab/llm-jepa): each view goes through the chat template on its own and both
# are read at the end-of-turn token, with [PRED] tokens just before it. v1-v3 used bare next-
# observation tokens and read the [PRED] token itself, so they were not the published recipe.
# Two settings, fixed before running: the authors' command-line defaults (lambda 0.1, k 0) and
# the paper's ablation setting (lambda 1, k 1). Reuses arm F's pilot run. ~1.5 h.
# Removes outputs/d3/chosen.json so d3_full.sh re-picks over all D3 pilots (scripts/d3_pick.py).
set -u
cd "$(dirname "$0")/.."
ENV=${ENV:-bytesized32}
mkdir -p outputs/d3
rm -f outputs/d3/chosen.json
run() {  # name extra-args...
    local name=$1; shift
    PYTHONUNBUFFERED=1 .venv-sft/bin/python scripts/train_sft.py --env "$ENV" --pilot \
        --budgets 256 1024 --pilot-steps 320 --out "outputs/d3/pilot_${ENV}_${name}" "$@" \
        > "outputs/d3/pilot_${ENV}_${name}.log" 2>&1 || fail=1
}
fail=0
run chat_l0.1_k0 --jepa-views chat --jepa-lambda 0.1 --jepa-k 0
run chat_l1_k1   --jepa-views chat --jepa-lambda 1 --jepa-k 1
exit $fail
