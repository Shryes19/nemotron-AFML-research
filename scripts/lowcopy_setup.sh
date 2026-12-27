#!/usr/bin/env bash
# CPU setup for the low-copy pilot on the GPU box (docs/LOWCOPY_PILOT.md). Safe to run while a GPU
# job is going: no GPU use. tau-bench's buffers and branched states are in git; AppWorld's data may
# not be shared publicly unencrypted, so it is rebuilt here from AppWorld's own downloads
# (~35 min, mostly the branched states) and checked against the copy built in the cloud.
#
#   bash scripts/lowcopy_setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
AW_ROOT=${AW_ROOT:-$HOME/appworld}
AW_VENV=${AW_VENV:-$HOME/aw-venv}

if [ ! -x "$AW_VENV/bin/python" ]; then
    if command -v uv > /dev/null; then uv venv -q -p 3.11 "$AW_VENV"
    else python3.11 -m venv "$AW_VENV" || python3 -m venv "$AW_VENV"; fi
fi
PIP="$AW_VENV/bin/python -m pip"; command -v uv > /dev/null && PIP="uv pip --python $AW_VENV/bin/python"
# the exact versions of the cloud build: PyPI appworld 0.1.3.post1 with its data (0.1.0), plus the
# published runs v0.1.3 (scripts/appworld_fetch_outputs.py). Not GitHub main: its data 0.2.0 changes
# the databases, so replays no longer match the published runs.
$PIP install -q "appworld==0.1.3.post1" pyyaml
mkdir -p "$AW_ROOT"
export APPWORLD_ROOT=$AW_ROOT
( cd "$AW_ROOT"
  [ -d "$HOME/.appworld" ] || "$AW_VENV/bin/appworld" install
  [ -d data/tasks ] || "$AW_VENV/bin/appworld" download data
  grep -qx "0.1.0" data/version.txt || { echo "expected AppWorld data 0.1.0 in $AW_ROOT/data"; exit 1; } )
"$AW_VENV/bin/python" scripts/appworld_fetch_outputs.py

PY="$AW_VENV/bin/python"
mkdir -p data/raw data/buffers data/eval outputs
[ -s data/raw/appworld_branch_input.jsonl ] || \
    $PY -m wm.appworld_import --outputs "$AW_ROOT/experiments/outputs" --appworld-root "$AW_ROOT" --out-dir data/raw
[ -s data/buffers/appworld_games.jsonl ] || $PY scripts/lowcopy_buffers.py --env appworld --raw-dir data/raw \
    --out-train data/buffers/appworld_games.jsonl --out-heldout data/eval/appworld_heldout_buffer.jsonl

if [ ! -s data/eval/appworld_branched_states.jsonl ]; then
    export APPWORLD_INDEX=$PWD/data/raw/appworld_index.json PYTHONPATH=$PWD
    for i in 0 1 2; do
        ( cd "$AW_ROOT" && $PY -m wm.branch_states --env appworld --data "$OLDPWD/data/raw/appworld_branch_input.jsonl" \
            --out "$OLDPWD/data/eval/appworld_branched_states.shard$i.jsonl" --k 5 --seed 0 --max-per-type 4 \
            --shard "$i/3" > "$OLDPWD/outputs/appworld_branch_shard$i.log" 2>&1 ) &
    done
    wait
    cat data/eval/appworld_branched_states.shard{0,1,2}.jsonl > data/eval/appworld_branched_states.jsonl
fi

# the cloud build (27 Dec 2026); a mismatch means AppWorld or its outputs changed
md5sum -c - <<'MD5' || echo "WARNING: AppWorld files differ from the cloud build; check before comparing arms"
0342d7f51b8eb5cd3f74d0a875011927  data/buffers/appworld_games.jsonl
5f8100c3a3f54700860142c31f3e2143  data/eval/appworld_heldout_buffer.jsonl
5a08de72909e137e332e1878686c5bbf  data/eval/appworld_branched_states.jsonl
MD5
echo "setup done"
