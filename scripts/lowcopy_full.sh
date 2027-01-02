#!/usr/bin/env bash
# Low-copy full runs (docs/LOWCOPY_PILOT.md): every arm on tau-bench, AppWorld and WebShop at all
# budgets, 3 seeds (D2 seeds 0-2, F seeds 42-44; old D and G have one seed, as in the paper).
# One GPU-queue job, after the pilot's two jobs. Training first (seed 0 for every budget, then
# seeds 1 and 2), then one judge pass per budget and seed. Resumable: finished steps are skipped,
# and the pilot's n = 256 seed-0 outputs are reused.
#
#   echo "bash $HOME/nemotron-lowcopy/scripts/lowcopy_full.sh" >> ~/nemotron-shryes/outputs/gpu_queue.txt
#
# Scores: results/utility_lowcopy_full/b<n>_s<seed>/ (n = 256 seed 0 stays in results/utility_lowcopy).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/lowcopy
exec > >(tee -a outputs/lowcopy/full.log) 2>&1     # the queue runner drops job output
BUDGETS=${BUDGETS:-"32 64 128 256 512 1024"}
SEEDS=${SEEDS:-"0 1 2"}
# the pilot first (n = 256, seed 0, trained and judged), so its read-out is ready early
echo "== pilot: n = 256 seed 0 ($(date '+%F %T'))"
B=256 SEED=0 bash scripts/lowcopy_pilot.sh
B=256 SEED=0 bash scripts/lowcopy_judge.sh
for seed in $SEEDS; do for b in $BUDGETS; do
    echo "== train n = $b seed $seed ($(date '+%F %T'))"
    B=$b SEED=$seed bash scripts/lowcopy_pilot.sh
done; done
for seed in $SEEDS; do for b in $BUDGETS; do
    echo "== judge n = $b seed $seed ($(date '+%F %T'))"
    B=$b SEED=$seed bash scripts/lowcopy_judge.sh
done; done
${VLLM_PY:-$HOME/nemotron-shryes/.venv-vllm/bin/python} scripts/lowcopy_full_compare.py \
    --out results/utility_lowcopy_full/compare_full.json
echo "== low-copy full runs done ($(date '+%F %T'))"
