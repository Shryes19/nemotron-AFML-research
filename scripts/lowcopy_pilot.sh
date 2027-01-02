#!/usr/bin/env bash
# Low-copy pilot, GPU part (docs/LOWCOPY_PILOT.md): every arm on tau-bench, AppWorld and WebShop at
# n = 256, seed 0 (B= and SEED= for other budgets and seeds; scripts/lowcopy_full.sh loops them), in the order each arm needs the previous one's outputs. One GPU-queue job; the judge
# part is scripts/lowcopy_judge.sh (a second job). Resumable: finished steps are skipped.
#
#   echo "bash $HOME/nemotron-lowcopy/scripts/lowcopy_pilot.sh" >> ~/nemotron-shryes/outputs/gpu_queue.txt
#
# Per env:
#   1 old D   train_jepa.py, all budgets (cheap; its train_rows fix the rows every arm uses, and
#             its NV-Embed cache is D2's teacher), then D's candidates at n = 256
#   2 rows    sft/rows/<env>.json (F, D2) and g_buffers/<env>_b<n>.jsonl (G), checked against D
#   3 G       stage 1: NV-Embed retrieval -> prompts (stage 2, generation, needs vLLM: judge job)
#   4 F       Qwen2.5-1.5B + LoRA, n = 256, 512-token answers
#   5 D2      best recipe (NV-Embed teacher 1.0 + InfoNCE 1.0) + extra decoders obs_act and
#             obs_act_nolatent (the no-vector control), n = 256, 512-token targets
set -euo pipefail
cd "$(dirname "$0")/.."
ENC_PY=${ENC_PY:-$HOME/nemotron-AFML-research/.venv-enc/bin/python}
SFT_PY=${SFT_PY:-$HOME/nemotron-shryes/.venv-sft/bin/python}
ENVS=${ENVS:-"taubench appworld webshop"}
B=${B:-256}
SEED=${SEED:-0}                   # 0, 1, 2: D2 seed = SEED, F seed = 42 + SEED (F's paper seed is 42)
FSEED=$((42 + SEED))
if [ "$SEED" = 0 ]; then FOUT=""; FPRED=outputs/sft_candidates
else FOUT=_s$FSEED; FPRED=outputs/sft_candidates_s$FSEED; fi
LOG=outputs/lowcopy; mkdir -p "$LOG" outputs/jepa_candidates g_buffers g_prompts sft/rows outputs/d2
export PYTHONUNBUFFERED=1

for env in $ENVS; do
    buf=data/buffers/${env}_games.jsonl held=data/eval/${env}_heldout_buffer.jsonl
    states=data/eval/${env}_branched_states.jsonl
    for f in "$buf" "$held" "$states"; do [ -s "$f" ] || { echo "missing $f (docs/LOWCOPY_PILOT.md, setup)"; exit 1; }; done
    ck=outputs/jepa/${env}_games_steps2000_test-${env}_heldout_buffer_sepact_adm_frozen
    echo "== $env: 1 old D ($(date '+%F %T'))"
    [ -s "$ck/budget_1024.pt" ] || "$ENC_PY" scripts/train_jepa.py --buffer "$buf" --test-buffer "$held" \
        --steps 2000 --real-encoder > "$LOG/${env}_jepa.log" 2>&1
    [ -s "outputs/jepa_candidates/${env}_b$B.jsonl" ] || "$ENC_PY" scripts/jepa_predict_candidates.py \
        --checkpoint "$ck/budget_$B.pt" --buffer "$buf" --queries "$states" \
        --out "outputs/jepa_candidates/${env}_b$B.jsonl" --k 5 --real-encoder > "$LOG/${env}_jepa_cand.log" 2>&1

    echo "== $env: 2 rows"
    [ -s "sft/rows/$env.json" ] || "$ENC_PY" scripts/export_train_rows.py --ckpt-dir "$ck" --buffer "$buf" \
        --out "sft/rows/$env.json" > "$LOG/${env}_rows.log" 2>&1
    [ -s "g_buffers/${env}_b$B.jsonl" ] || "$ENC_PY" rag_dropin/export_g_buffers.py --set "$env" --ckpt-dir "$ck" \
        --buffer "$buf" --out-dir g_buffers --check outputs/jepa_candidates > "$LOG/${env}_gbuf.log" 2>&1

    echo "== $env: 3 G prompts"
    [ -s "g_prompts/${env}_b$B.jsonl" ] || "$ENC_PY" rag_dropin/prepare_g_prompts.py --rows g_buffers \
        --out-dir g_prompts --sets "$env" --budgets "$B" > "$LOG/${env}_gprompts.log" 2>&1

    echo "== $env: 4 F (seed $FSEED, n = $B)"
    [ -s "outputs/sft/$env$FOUT/budget_$B/done.json" ] || "$SFT_PY" scripts/train_sft.py --env "$env" --budgets "$B" \
        --seed "$FSEED" --out "outputs/sft/$env$FOUT" --pred-dir "$FPRED" > "$LOG/${env}_sft$FOUT.log" 2>&1

    echo "== $env: 5 D2 (seed $SEED, n = $B)"
    out=outputs/d2/lowcopy_${env}_s${SEED}_b$B
    mkdir -p "$out"
    [ -f "$out/DONE" ] || { "$SFT_PY" scripts/train_d2.py --env "$env" --buffer "$buf" --rows "sft/rows/$env.json" \
        --heldout "$held" --queries "$states" --budgets "$B" --grad-checkpointing --no-checkpoint \
        --teacher-weight 1.0 --contrastive-weight 1.0 --contrastive-kind infonce \
        --extra-decoders obs_act obs_act_nolatent --max-short-tokens 512 --dec-max-tokens 512 \
        --seed "$SEED" --out "$out" > "$out.log" 2>&1 && touch "$out/DONE" \
        || { echo "D2 FAILED for $env n = $B seed $SEED, see $out.log:"; tail -n 20 "$out.log" || true; }; }
done
echo "== pilot GPU part done ($(date '+%F %T')); next: scripts/lowcopy_judge.sh"
