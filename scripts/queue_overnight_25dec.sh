#!/usr/bin/env bash
# Overnight 25 Dec: set up the D3 worktree and queue, in this order, after the D2 full runs:
#   1) D3 (LLM-JEPA) tests, then the D3 pilot (in ~/nemotron-d3, branch claude/d3-llm-jepa)
#      - if the tests fail, the pilot is skipped and outputs/d3/TESTS_FAILED is written there
#   2) D2 contrastive / triplet pilot (here)
# Then starts the single queue runner (scripts/gpu_queue.sh) if it is not running yet.
# Run once from ~/nemotron-shryes:  bash scripts/queue_overnight_25dec.sh
set -eu
cd "$(dirname "$0")/.."
MAIN=$(pwd)
D3=$(dirname "$MAIN")/nemotron-d3
if [ ! -d "$D3" ]; then
    git fetch -q origin claude/d3-llm-jepa
    git worktree add -q "$D3" FETCH_HEAD
fi
# the worktree shares the GPU box's untracked pieces with the main folder
[ -e "$D3/.venv-sft" ] || ln -s "$MAIN/.venv-sft" "$D3/.venv-sft"
[ -e "$D3/sft/rows" ] || ln -s "$MAIN/sft/rows" "$D3/sft/rows"
mkdir -p "$D3/outputs/d3" outputs
echo "[D3 worktree] $D3 at $(git -C "$D3" log --oneline -1)"
cat >> outputs/gpu_queue.txt <<Q
cd $D3 && if .venv-sft/bin/python -m pytest -q tests/test_sft_llm_jepa.py > outputs/d3/tests.log 2>&1; then bash scripts/d3_pilot.sh; else touch outputs/d3/TESTS_FAILED; fi
cd $MAIN && bash scripts/d2_contrastive_pilot.sh
Q
echo "[queue] now:"; cat outputs/gpu_queue.txt
if ! pgrep -f "bash scripts/gpu_queue.sh" > /dev/null; then
    nohup bash scripts/gpu_queue.sh > /dev/null 2>&1 &
    sleep 2
fi
echo "[runner]"; pgrep -af "bash scripts/gpu_queue.sh"
