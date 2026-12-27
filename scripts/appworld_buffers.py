"""Training and held-out buffers for AppWorld, in the format every arm reads (docs/SCHEMA.md).

The published runs give ~78k training rows, far more than the other environments (1,440-2,954),
so we sample a pool of the same size class: up to --per-game rows per training scenario, across
all agents, seed-fixed. Doc lookups (apis.api_docs...) are left out as targets: their outputs are
static documentation, not world dynamics (they still appear as the previous output in o_t).
The held-out buffer samples app-call rows from the held-out scenarios for fidelity scoring.

    python scripts/appworld_buffers.py --raw-dir data/raw --out-train data/buffers/appworld_games.jsonl \
        --out-heldout data/eval/appworld_heldout_buffer.jsonl
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wm.export_buffers import to_buffer_row, write_jsonl  # noqa: E402


def sample_per_game(rows, per_game, rng):
    by_game = defaultdict(list)
    for r in rows:
        by_game[r["task_type"]].append(r)
    out = []
    for game in sorted(by_game):
        group = by_game[game]
        rng.shuffle(group)
        out.extend(sorted(group[:per_game], key=lambda r: r["transition_id"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-train", default="data/buffers/appworld_games.jsonl")
    p.add_argument("--out-heldout", default="data/eval/appworld_heldout_buffer.jsonl")
    p.add_argument("--per-game", type=int, default=16)
    p.add_argument("--heldout-per-game", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    def read(name):
        with open(os.path.join(args.raw_dir, name), encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    train = [r for r in read("appworld_train.jsonl") if r["step_kind"] != "doc_lookup"]
    held = [r for r in read("appworld_heldout.jsonl") if r["step_kind"] == "app_call"]
    rng = random.Random(args.seed)
    tr = sample_per_game(train, args.per_game, rng)
    he = sample_per_game(held, args.heldout_per_game, rng)
    write_jsonl(args.out_train, [to_buffer_row(r, game="family") for r in tr])
    write_jsonl(args.out_heldout, [to_buffer_row(r, game="family") for r in he])
    for name, rows in (("train", tr), ("heldout", he)):
        games = len({r["task_type"] for r in rows})
        capped = sum(r["truncated_next"] for r in rows)
        print("%s: %d rows from %d scenarios, %d answers capped" % (name, len(rows), games, capped))


if __name__ == "__main__":
    main()
