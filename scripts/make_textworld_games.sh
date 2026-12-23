#!/usr/bin/env bash
# Make the TextWorld cooking games: 6 families x (2 training + 15 held-out) = 102 games.
# Training seeds end in 001-002 (--split train), held-out seeds in 501-515 (--split test).
# Run from the repo root with TextWorld's venv on PATH:
#   PATH=~/tw-venv/bin:$PATH bash scripts/make_textworld_games.sh
# JOBS = games built at the same time. Every game has its own fixed seed, so JOBS never changes a game.
set -euo pipefail
OUT=${OUT:-data/raw/textworld_games}; HELD=${HELD:-15}; JOBS=${JOBS:-4}; mkdir -p "$OUT"
pids=()
make() {   # family split seed flags...
    local fam=$1 split=$2 seed=$3; shift 3
    while (( $(jobs -rp | wc -l) >= JOBS )); do sleep 0.2; done
    tw-make tw-cooking "$@" --split "$split" --recipe-seed "$seed" --seed "$seed" \
        --output "$OUT/${fam}_s${seed}.z8" --silent -f &
    pids+=($!)
}
family() {  # name base-seed flags...
    local fam=$1 base=$2; shift 2
    for i in 1 2; do make "$fam" train $((base + i)) "$@"; done
    for i in $(seq 1 "$HELD"); do make "$fam" test $((base + 500 + i)) "$@"; done
}
family cook     1000 --recipe 2 --take 2 --go 1 --cook
family cut      2000 --recipe 2 --take 2 --go 1 --cut
family cookcut  3000 --recipe 3 --take 3 --go 1 --cook --cut
family open     4000 --recipe 2 --take 2 --go 6 --open
family nav      5000 --recipe 2 --take 2 --go 9 --open --cook
family full     6000 --recipe 3 --take 3 --go 12 --open --cook --cut
for p in "${pids[@]}"; do wait "$p"; done    # stops with an error if any game failed
echo "$(ls "$OUT"/*.z8 | wc -l) games in $OUT"
