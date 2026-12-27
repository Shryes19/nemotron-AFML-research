#!/usr/bin/env bash
# Bigger TextWorld pools for the probe-size test: 330 transitions per training game (206 expert, 124 random).
# Never train the arms on these. Run from the repo root in TextWorld's venv, after make_textworld_games.sh.
# One run per game, so a game that has no new transitions left cannot hold up the others. A game still short
# after 300 episodes continues with up to 25 random steps before the expert (instead of 8), up to 1,500 episodes.
#
#   bash scripts/collect_textworld_deep.sh        # JOBS=4 games at a time; delete data/raw/deep to start again
set -euo pipefail
export PYTHONPATH=${PYTHONPATH:-.}
mkdir -p data/raw/deep logs

one() {
    echo "$1" > "data/raw/deep/$1.txt"
    for stage in "8 300" "25 1500"; do
        set -- "$1" $stage
        python -m wm.collect --env textworld --split train --tasks "data/raw/deep/$1.txt" --dedupe --tag "deep-$1" \
            --expert-warmup "$2" --target expert=206,random=124 --seed 1 --max-episodes "$3" \
            --out "data/raw/deep/$1.jsonl" >> "logs/deep_$1.log" 2>&1
    done
    echo "$1 $(wc -l < "data/raw/deep/$1.jsonl") rows"
}
export -f one
tr -d '\r' < splits/textworld_games12.txt | xargs -P "${JOBS:-4}" -I{} bash -c 'set -e; one {}'

for g in $(tr -d '\r' < splits/textworld_games12.txt); do cat "data/raw/deep/$g.jsonl"; done > data/raw/textworld_deep.jsonl
python -m wm.schema data/raw/textworld_deep.jsonl
python -m wm.export_buffers --env textworld --train data/raw/textworld_deep.jsonl --single data/buffers/textworld_deep.jsonl
