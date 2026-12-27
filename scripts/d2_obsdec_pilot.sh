#!/usr/bin/env bash
# Pilot (26 Dec): may D2's light decoder read the current observation? One JEPA per budget (teacher 1.0
# + InfoNCE 1.0), then four SmolLM2-135M decoders on the same frozen JEPA:
#   latent (normal D2) | obs = latent + observation | obs_act = latent + observation + action |
#   obs_act_nolatent = observation + action, no JEPA (the control)
# Rule, fixed before any result: pick obs or obs_act by exact match on TUNING rows, averaged over the
# cells here. The JEPA latent earns its place only if the picked version also beats the control there.
# Decision regret on the branched states is reported for all of them but never used to pick.
# Checkpoints are saved, so other decoders can be tried later without training the JEPA again.
#   DONE file per run, so it can be started again after a stop.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv-sft/bin/python}
run() {  # env seed heldout-args...
    local env=$1 seed=$2; shift 2
    local out="outputs/d2/obsdec_${env}_s$seed"
    [ -f "$out/DONE" ] && return
    PYTHONUNBUFFERED=1 "$PY" scripts/train_d2.py --env "$env" \
        --buffer "data/buffers/${env}_games.jsonl" --rows "sft/rows/${env}.json" \
        --queries "data/eval/${env}_branched_states.jsonl" --budgets 256 1024 --grad-checkpointing \
        --teacher-weight 1.0 --contrastive-weight 1.0 --contrastive-kind infonce \
        --extra-decoders obs obs_act obs_act_nolatent --seed "$seed" --out "$out" "$@" > "$out.log" 2>&1
    touch "$out/DONE"
}
mkdir -p outputs/d2
run bytesized32 0 --max-heldout 300
run alfworld    0 --heldout data/eval/alfworld_heldout_buffer.jsonl
